"""
stance_policy_nets.py

All policy network architectures for the hierarchical stance agent (μʰⁱ),
value networks, and the μˡᵒ reranker.

Variants
--------
HigherLevelPolicyNet          — V1: MLP, hand-crafted board (256) + stances (7) + AMR feedback (63)
HigherLevelPolicyNetTransformer — V2-orig: transformer over 7 power-tokens, same inputs as V1
HigherLevelPolicyNetCiceroMLP — V2-new: MLP, Cicero board (240) + stances (7) + AMR feedback (63)
HigherLevelPolicyNetTextTransformer  — V3: transformer, hand-crafted board (256) + stances + BART text (7×2048)
HigherLevelPolicyNetCiceroText       — V4: transformer, Cicero board (240) + stances + BART text (7×2048)
LowerLevelPolicy     — μˡᵒ Option A: soft logit masking, additive bias on Cicero's log-probs (trained)
ConstrainedDecoder   — μˡᵒ Option B: rule-based hard-mask, no training, uses frozen Cicero policy

Utility encoders (call once at cache-build time, freeze during training)
-----------------------------------------------------------------------
BartMessageEncoder   — wraps Cicero's BART dialogue model; encodes raw text → (2048,)
CiceroBoardEncoder   — wraps Cicero's base_strategy_model; encodes game → mean-pooled (240,)
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.utils.orders import (
    is_move,
    is_support,
    is_support_hold,
    is_support_move,
    is_convoy,
)
from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

POWER_TO_INDEX: Dict[str, int] = {p: i for i, p in enumerate(POWERS)}
INDEX_TO_POWER: Dict[int, str] = {i: p for i, p in enumerate(POWERS)}

# Network outputs normalised Δα; multiply to recover logit-space shifts.
# logit(1 - 1e-3) ≈ 6.907
DELTA_ALPHA_SCALE: float = math.log((1.0 - 1e-3) / 1e-3)

BART_DIM: int = 2048      # Cicero dialogue BART embedding_size
CICERO_BOARD_DIM: int = 240  # inter_emb_size=120 * 2

_HARD_MASK_VAL: float = -1e9  # forbidden-order sentinel; more negative than LOGIT_MASK_VAL (-1e8)


# ── Debug helper ──────────────────────────────────────────────────────────────

def _tstat(name: str, t: torch.Tensor) -> str:
    if not isinstance(t, torch.Tensor):
        return f"{name}=<non-tensor>"
    return (
        f"{name}:shape={tuple(t.shape)} "
        f"min={t.min().item():.3f} max={t.max().item():.3f} "
        f"mean={t.mean().item():.3f}"
    )


# ── Shared Gaussian mixin ─────────────────────────────────────────────────────

class _StancePolicyMixin:
    """Provides sample() and entropy() for any net whose forward() returns (mu, std)."""

    def sample(self, *args, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, std = self.forward(*args)
        if deterministic:
            return mu, torch.zeros(1, device=mu.device)
        dist = Normal(mu, std)
        action = dist.rsample()
        return action, dist.log_prob(action).sum(dim=-1)

    def entropy(self, *args) -> torch.Tensor:
        mu, std = self.forward(*args)
        return Normal(mu, std).entropy().sum(dim=-1)


# ── Building block ────────────────────────────────────────────────────────────

class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int = 2, dropout: float = 0.0):
        super().__init__()
        layers: List[nn.Module] = []
        if num_layers == 1:
            layers.append(nn.Linear(input_dim, output_dim))
        else:
            layers.append(nn.Linear(input_dim, hidden_dim))
            for _ in range(num_layers - 2):
                layers.extend([nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(hidden_dim, hidden_dim)])
            layers.extend([nn.ReLU(), nn.Dropout(dropout),
                            nn.Linear(hidden_dim, output_dim)])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ═══════════════════════════════════════════════════════════════════════════════
# V1  — original MLP  (board 256 + stances 7 + AMR feedback 63 = 326)
# ═══════════════════════════════════════════════════════════════════════════════

class HigherLevelPolicyNet(_StancePolicyMixin, nn.Module):
    """
    μʰⁱ V1: flat MLP.

    Input: (board_state 256, stances 7, AMR-feedback 63) → concat 326.
    """

    def __init__(self, input_dim: int = 326, hidden_dim: int = 256,
                 num_powers: int = 7, dropout: float = 0.0):
        super().__init__()
        self.input_dim  = input_dim
        self.hidden_dim = hidden_dim
        self.num_powers = num_powers
        self.encoder  = SimpleMLP(input_dim, hidden_dim, hidden_dim, num_layers=2, dropout=dropout)
        self.mu_head  = SimpleMLP(hidden_dim, hidden_dim, num_powers, num_layers=2, dropout=dropout)
        self.log_std  = nn.Parameter(torch.full((num_powers,), -1.0))

    @property
    def enc_dim(self) -> int:
        return self.hidden_dim

    def encode(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)
    ) -> torch.Tensor:                   # (B, hidden_dim)
        x = torch.cat([state_encoding, current_stances, feedback], dim=-1)
        return self.encoder(x)

    def forward(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x   = self.encode(state_encoding, current_stances, feedback)
        mu  = self.mu_head(x)
        log_std = torch.clamp(self.log_std, -2, 2)
        std = torch.exp(log_std).unsqueeze(0).expand(mu.shape[0], -1)
        return mu, std


# ═══════════════════════════════════════════════════════════════════════════════
# V2-orig — transformer over 7 power-tokens, hand-crafted board + AMR feedback
# ═══════════════════════════════════════════════════════════════════════════════

class HigherLevelPolicyNetTransformer(_StancePolicyMixin, nn.Module):
    """
    μʰⁱ V2-orig: transformer, hand-crafted board (256) + AMR feedback (63).

    Token_k = board_proj(s) + stance_emb(α_k) + feedback_emb(f_k).
    Self-attention over 7 power-tokens; mu_head reads each token.
    """

    def __init__(
        self,
        state_dim:    int = 256,
        feedback_dim: int = 9,    # 63 / 7 per-power signals
        d_model:      int = 64,
        nhead:        int = 4,
        num_layers:   int = 2,
        num_powers:   int = 7,
        dropout:      float = 0.0,
    ):
        super().__init__()
        self.d_model    = d_model
        self.num_powers = num_powers
        self.board_proj   = nn.Linear(state_dim, d_model)
        self.stance_emb   = nn.Linear(1, d_model)
        self.feedback_emb = nn.Linear(feedback_dim, d_model)
        # batch_first was added in torch 1.9; container has 1.7 so we transpose manually
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.mu_head = nn.Linear(d_model, 1)
        self.log_std = nn.Parameter(torch.zeros(num_powers))

    @property
    def enc_dim(self) -> int:
        return self.d_model

    def encode(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)
    ) -> torch.Tensor:                   # (B, d_model) — mean-pooled over power tokens
        B = state_encoding.shape[0]
        board_ctx    = self.board_proj(state_encoding)
        tok_stance   = self.stance_emb(current_stances.unsqueeze(-1))
        tok_feedback = self.feedback_emb(feedback.view(B, self.num_powers, -1))
        tokens       = tok_stance + tok_feedback + board_ctx.unsqueeze(1)  # (B, 7, d)
        tokens       = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        return tokens.mean(dim=1)

    def forward(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = state_encoding.shape[0]
        board_ctx    = self.board_proj(state_encoding)
        tok_stance   = self.stance_emb(current_stances.unsqueeze(-1))
        tok_feedback = self.feedback_emb(feedback.view(B, self.num_powers, -1))
        tokens       = tok_stance + tok_feedback + board_ctx.unsqueeze(1)  # (B, 7, d)
        tokens       = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        mu           = self.mu_head(tokens).squeeze(-1)                    # (B, 7)
        log_std      = torch.clamp(self.log_std, -2, 2)
        std          = torch.exp(log_std).unsqueeze(0).expand(B, -1)
        return mu, std


# ═══════════════════════════════════════════════════════════════════════════════
# V2-new — MLP with Cicero board (240) + stances (7) + AMR feedback (63) = 310
# ═══════════════════════════════════════════════════════════════════════════════

class HigherLevelPolicyNetCiceroMLP(_StancePolicyMixin, nn.Module):
    """
    μʰⁱ V2-new: flat MLP, Cicero board encoding instead of hand-crafted features.

    Input: (cicero_board 240, stances 7, AMR-feedback 63) → concat 310.
    Board encoding: mean-pool of Cicero base_strategy_model encode_state output (240-dim).
    """

    def __init__(self, hidden_dim: int = 256, num_powers: int = 7, dropout: float = 0.0,
                 cicero_board_dim: int = CICERO_BOARD_DIM):
        super().__init__()
        input_dim = cicero_board_dim + num_powers + 63
        self.hidden_dim = hidden_dim
        self.num_powers = num_powers
        self.encoder = SimpleMLP(input_dim, hidden_dim, hidden_dim, num_layers=2, dropout=dropout)
        self.mu_head = SimpleMLP(hidden_dim, hidden_dim, num_powers, num_layers=2, dropout=dropout)
        self.log_std = nn.Parameter(torch.full((num_powers,), -1.0))

    @property
    def enc_dim(self) -> int:
        return self.hidden_dim

    def encode(
        self,
        state_encoding:  torch.Tensor,   # (B, 240)  Cicero board
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)   AMR signals
    ) -> torch.Tensor:                   # (B, hidden_dim)
        x = torch.cat([state_encoding, current_stances, feedback], dim=-1)
        return self.encoder(x)

    def forward(
        self,
        state_encoding:  torch.Tensor,   # (B, 240)  Cicero board
        current_stances: torch.Tensor,   # (B, 7)
        feedback:        torch.Tensor,   # (B, 63)   AMR signals
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x   = self.encode(state_encoding, current_stances, feedback)
        mu  = self.mu_head(x)
        log_std = torch.clamp(self.log_std, -2, 2)
        std = torch.exp(log_std).unsqueeze(0).expand(mu.shape[0], -1)
        return mu, std


# ═══════════════════════════════════════════════════════════════════════════════
# V3 — transformer, hand-crafted board (256) + stances + raw BART text (7×2048)
# ═══════════════════════════════════════════════════════════════════════════════

class HigherLevelPolicyNetTextTransformer(_StancePolicyMixin, nn.Module):
    """
    μʰⁱ V3: transformer, BART text embeddings replace AMR hand-crafted features.

    Token_k = board_proj(s) + stance_emb(α_k) + text_proj(bart_emb_k).
    text_embs: (B, 7, 2048) pre-computed BART embeddings, own-power slot = zeros.
    """

    def __init__(
        self,
        state_dim:  int = 256,
        d_model:    int = 64,
        nhead:      int = 4,
        num_layers: int = 2,
        num_powers: int = 7,
        dropout:    float = 0.0,
    ):
        super().__init__()
        self.d_model    = d_model
        self.num_powers = num_powers
        self.board_proj = nn.Linear(state_dim, d_model)
        self.stance_emb = nn.Linear(1, d_model)
        self.text_proj  = nn.Linear(BART_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.mu_head = nn.Linear(d_model, 1)
        self.log_std = nn.Parameter(torch.zeros(num_powers))

    @property
    def enc_dim(self) -> int:
        return self.d_model

    def encode(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        text_embs:       torch.Tensor,   # (B, 7, 2048)
    ) -> torch.Tensor:                   # (B, d_model) — mean-pooled over power tokens
        B = state_encoding.shape[0]
        board_ctx  = self.board_proj(state_encoding)
        tok_stance = self.stance_emb(current_stances.unsqueeze(-1))
        tok_text   = self.text_proj(text_embs)
        tokens     = tok_stance + tok_text + board_ctx.unsqueeze(1)          # (B, 7, d)
        tokens     = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        return tokens.mean(dim=1)

    def forward(
        self,
        state_encoding:  torch.Tensor,   # (B, 256)
        current_stances: torch.Tensor,   # (B, 7)
        text_embs:       torch.Tensor,   # (B, 7, 2048)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = state_encoding.shape[0]
        board_ctx   = self.board_proj(state_encoding)
        tok_stance  = self.stance_emb(current_stances.unsqueeze(-1))
        tok_text    = self.text_proj(text_embs)
        tokens      = tok_stance + tok_text + board_ctx.unsqueeze(1)           # (B, 7, d)
        tokens      = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        mu          = self.mu_head(tokens).squeeze(-1)                         # (B, 7)
        log_std     = torch.clamp(self.log_std, -2, 2)
        std         = torch.exp(log_std).unsqueeze(0).expand(B, -1)
        return mu, std


# ═══════════════════════════════════════════════════════════════════════════════
# V4 — transformer, Cicero board (240) + stances + raw BART text (7×2048)
# ═══════════════════════════════════════════════════════════════════════════════

class HigherLevelPolicyNetCiceroText(_StancePolicyMixin, nn.Module):
    """
    μʰⁱ V4: transformer, Cicero board + BART text embeddings (best of both).

    Token_k = board_proj(cicero_board) + stance_emb(α_k) + text_proj(bart_emb_k).
    """

    def __init__(
        self,
        d_model:          int = 64,
        nhead:            int = 4,
        num_layers:       int = 2,
        num_powers:       int = 7,
        dropout:          float = 0.0,
        cicero_board_dim: int = CICERO_BOARD_DIM,
    ):
        super().__init__()
        self.d_model    = d_model
        self.num_powers = num_powers
        self.board_proj = nn.Linear(cicero_board_dim, d_model)
        self.stance_emb = nn.Linear(1, d_model)
        self.text_proj  = nn.Linear(BART_DIM, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.mu_head = nn.Linear(d_model, 1)
        self.log_std = nn.Parameter(torch.zeros(num_powers))

    @property
    def enc_dim(self) -> int:
        return self.d_model

    def encode(
        self,
        state_encoding:  torch.Tensor,   # (B, 240)  Cicero board
        current_stances: torch.Tensor,   # (B, 7)
        text_embs:       torch.Tensor,   # (B, 7, 2048)
    ) -> torch.Tensor:                   # (B, d_model) — mean-pooled over power tokens
        B = state_encoding.shape[0]
        board_ctx  = self.board_proj(state_encoding)
        tok_stance = self.stance_emb(current_stances.unsqueeze(-1))
        tok_text   = self.text_proj(text_embs)
        tokens     = tok_stance + tok_text + board_ctx.unsqueeze(1)          # (B, 7, d)
        tokens     = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        return tokens.mean(dim=1)

    def forward(
        self,
        state_encoding:  torch.Tensor,   # (B, 240)  Cicero board
        current_stances: torch.Tensor,   # (B, 7)
        text_embs:       torch.Tensor,   # (B, 7, 2048)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = state_encoding.shape[0]
        board_ctx   = self.board_proj(state_encoding)
        tok_stance  = self.stance_emb(current_stances.unsqueeze(-1))
        tok_text    = self.text_proj(text_embs)
        tokens      = tok_stance + tok_text + board_ctx.unsqueeze(1)           # (B, 7, d)
        tokens      = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 7, d)
        mu          = self.mu_head(tokens).squeeze(-1)                         # (B, 7)
        log_std     = torch.clamp(self.log_std, -2, 2)
        std         = torch.exp(log_std).unsqueeze(0).expand(B, -1)
        return mu, std


# ═══════════════════════════════════════════════════════════════════════════════
# Value networks
# ═══════════════════════════════════════════════════════════════════════════════

class ValueNetwork(nn.Module):
    """
    V_ξ: scalar value head sharing the encoder of a given policy net.

    Stores the policy net as a plain Python attribute (not an nn.Module submodule)
    so that state_dict() only contains value_head weights — policy weights are
    saved/loaded via the policy checkpoint as usual.

    Gradient from the value loss flows through policy_net.encode() into the shared
    encoder (standard actor-critic shared-encoder behaviour).
    """

    def __init__(self, policy_net: nn.Module):
        super().__init__()
        # Use __dict__ directly to avoid nn.Module registration.
        self.__dict__['_policy_net'] = policy_net
        self.value_head = nn.Linear(policy_net.enc_dim, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, *args) -> torch.Tensor:
        enc = self._policy_net.encode(*args)   # (B, enc_dim)
        return self.value_head(enc).squeeze(-1)  # (B,)


class ValueNetworkV2(nn.Module):
    """Transformer value net: [CLS] + board_token + 7 stance-tokens → scalar."""

    def __init__(self, state_dim: int = 256, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 2, num_powers: int = 7):
        super().__init__()
        self.d_model    = d_model
        self.num_powers = num_powers
        self.board_proj = nn.Linear(state_dim, d_model)
        self.stance_emb = nn.Linear(1, d_model)
        self.cls_token  = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=d_model * 4, dropout=0.0,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.value_head  = nn.Linear(d_model, 1)

    def forward(
        self,
        state_encoding:  torch.Tensor,
        current_stances: torch.Tensor,
    ) -> torch.Tensor:
        B           = state_encoding.shape[0]
        board_tok   = self.board_proj(state_encoding).unsqueeze(1)      # (B, 1, d)
        stance_toks = self.stance_emb(current_stances.unsqueeze(-1))    # (B, 7, d)
        cls         = self.cls_token.expand(B, -1, -1)
        tokens      = torch.cat([cls, board_tok, stance_toks], dim=1)   # (B, 9, d)
        # torch 1.7 transformer expects (seq, batch, d); transpose in/out
        tokens      = self.transformer(tokens.transpose(0, 1)).transpose(0, 1)  # (B, 9, d)
        return self.value_head(tokens[:, 0, :]).squeeze(-1)


# ═══════════════════════════════════════════════════════════════════════════════
# μˡᵒ reranker
# ═══════════════════════════════════════════════════════════════════════════════

class LowLevelReranker(nn.Module):
    """
    μˡᵒ reranker over Cicero's top-k candidate actions.

    Scores N candidates given (board_state, stance_vector, action_features).
    Returns log-probs over candidates.
    """

    def __init__(self, state_dim: int = 256, stance_dim: int = 7,
                 action_feature_dim: int = 8, hidden_dim: int = 128):
        super().__init__()
        self.scorer = SimpleMLP(
            state_dim + stance_dim + action_feature_dim, hidden_dim, 1, num_layers=2,
        )

    def forward(
        self,
        state_encoding:   torch.Tensor,   # (B, state_dim)
        stance_vector:    torch.Tensor,   # (B, stance_dim)
        action_features:  torch.Tensor,   # (B, N, action_feature_dim)
    ) -> torch.Tensor:
        """Returns log-probabilities over N candidates. Shape: (B, N)."""
        B, N, _ = action_features.shape
        state_exp  = state_encoding.unsqueeze(1).expand(-1, N, -1)
        stance_exp = stance_vector.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([state_exp, stance_exp, action_features], dim=-1)
        scores    = self.scorer(x).squeeze(-1)
        return F.log_softmax(scores, dim=-1)

    def compute_loss(
        self,
        state_encoding:   torch.Tensor,
        stance_vector:    torch.Tensor,
        action_features:  torch.Tensor,
        cicero_log_probs: torch.Tensor,             # (B, N)
        q_bar_j_all:      torch.Tensor,             # (B, N, n_opps)
        q_bar_i_values:   torch.Tensor,             # (B, N)
        alpha_vec:        torch.Tensor,             # (B, n_opps)
        lo_best_idx:      torch.Tensor,             # (B,)
        lambda1: float = 1.0,
        live_opp_mask:    Optional[torch.Tensor] = None,  # (B, n_opps) 0=dead/own
    ) -> torch.Tensor:
        log_probs = self.forward(state_encoding, stance_vector, action_features)
        pi_env    = torch.exp(cicero_log_probs)
        kl_loss   = -(pi_env * log_probs).sum(dim=-1).mean()
        a_hat_env = q_bar_i_values - q_bar_i_values.mean(dim=-1, keepdim=True)
        pg_loss   = -(a_hat_env.detach() * log_probs).sum(dim=-1).mean()
        q_bar_j_committed = q_bar_j_all[torch.arange(q_bar_j_all.size(0)), lo_best_idx]
        if live_opp_mask is not None:
            n_live = live_opp_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            d1 = (((q_bar_j_committed - alpha_vec) ** 2) * live_opp_mask / n_live).sum(dim=-1).mean()
        else:
            d1 = ((q_bar_j_committed - alpha_vec) ** 2).mean(dim=-1).mean()
        return pg_loss + kl_loss + lambda1 * d1


# ═══════════════════════════════════════════════════════════════════════════════
# μˡᵒ policy — Option A: soft logit masking
# ═══════════════════════════════════════════════════════════════════════════════

class LowerLevelPolicy(nn.Module):
    """
    μˡᵒ soft-logit-masking policy over Cicero's top-k candidate actions.

    Implements Option A: additive stance-dependent bias on Cicero's log-probs.
        logit'(a) = cicero_logit(a) + β · f(α, a)
    where f is a small MLP over (stance_vector, action_features).

    β=0 recovers Cicero's exact distribution; the model learns only the
    residual correction needed for stance alignment.

    Convention: action_features[:, :, 0] must be Cicero's log-prob for each
    candidate (same as LowLevelReranker).  Slots 1-7 carry optional extras
    (q_bar_i, alignment cost, …) and are also fed to f.
    """

    def __init__(self, stance_dim: int = 7, action_feature_dim: int = 8,
                 hidden_dim: int = 64):
        super().__init__()
        self.bias_net = SimpleMLP(
            stance_dim + action_feature_dim, hidden_dim, 1, num_layers=2
        )
        # β = exp(log_beta); initialised to 1.0, learnable
        self.log_beta = nn.Parameter(torch.zeros(1))

    @property
    def beta(self) -> torch.Tensor:
        return self.log_beta.exp()

    def forward(
        self,
        stance_vector:   torch.Tensor,   # (B, stance_dim)
        action_features: torch.Tensor,   # (B, N, action_feature_dim)
    ) -> torch.Tensor:
        """Returns log-probabilities over N candidates. Shape: (B, N)."""
        B, N, _ = action_features.shape
        cicero_log_probs = action_features[:, :, 0]                   # (B, N)
        stance_exp = stance_vector.unsqueeze(1).expand(-1, N, -1)
        x = torch.cat([stance_exp, action_features], dim=-1)          # (B, N, stance+feat)
        bias = self.bias_net(x).squeeze(-1)                           # (B, N)
        return F.log_softmax(cicero_log_probs + self.beta * bias, dim=-1)

    def compute_loss(
        self,
        stance_vector:   torch.Tensor,              # (B, stance_dim)
        action_features: torch.Tensor,              # (B, N, action_feature_dim)
        q_bar_j_all:     torch.Tensor,              # (B, N, n_opps)
        q_bar_i_values:  torch.Tensor,              # (B, N)
        alpha_vec:       torch.Tensor,              # (B, n_opps)
        lo_best_idx:     torch.Tensor,              # (B,)
        lambda1: float = 1.0,
        kl_coef: float = 0.1,
        live_opp_mask:   Optional[torch.Tensor] = None,  # (B, n_opps) 0=dead/own
    ) -> torch.Tensor:
        log_probs        = self.forward(stance_vector, action_features)
        cicero_log_probs = action_features[:, :, 0]
        pi_env  = (cicero_log_probs - cicero_log_probs.logsumexp(dim=-1, keepdim=True)).exp()
        kl_loss = -(pi_env * log_probs).sum(dim=-1).mean()
        a_hat   = q_bar_i_values - q_bar_i_values.mean(dim=-1, keepdim=True)
        pg_loss = -(a_hat.detach() * log_probs).sum(dim=-1).mean()
        q_bar_j_committed = q_bar_j_all[torch.arange(q_bar_j_all.size(0)), lo_best_idx]
        if live_opp_mask is not None:
            n_live = live_opp_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            d1 = (((q_bar_j_committed - alpha_vec) ** 2) * live_opp_mask / n_live).sum(dim=-1).mean()
        else:
            d1 = ((q_bar_j_committed - alpha_vec) ** 2).mean(dim=-1).mean()
        return pg_loss + kl_coef * kl_loss + lambda1 * d1


# ═══════════════════════════════════════════════════════════════════════════════
# ConstrainedDecoder — rule-based hard-mask μˡᵒ (no trainable parameters)
# ═══════════════════════════════════════════════════════════════════════════════

class ConstrainedDecoder:
    """
    Stance-conditioned per-step hard-mask wrapper over Cicero's frozen LSTM decoder.

    No trainable parameters.  Applies rule-based hard masks at each decode step:

        α[X] > tau_c  →  "support_only":  set forbidden move orders to _HARD_MASK_VAL
        α[X] < tau_h  →  "attack_only":   set forbidden support/convoy orders to _HARD_MASK_VAL
        otherwise     →  "neutral":       no masking

    Two decode modes
    ----------------
    decode()                 — takes pre-computed stacked_logits; fast (1 model pass),
                               but uses stale logits for steps 1+ when step 0 changes.
    decode_with_resampling() — re-runs the LSTM decoder one step at a time, teacher-forcing
                               previously chosen orders; correct conditioning for all steps,
                               prevents self-bounce/wasted support.  Costs S model passes.

    Usage
    -----
    cd = ConstrainedDecoder(tau_c=0.7, tau_h=0.3)
    loc_power = ConstrainedDecoder._build_loc_power(game)

    # fast (approximate):
    global_order_idxs = cd.decode(stacked_logits, all_cand_idxs, loc_power, stance_goals, our_power)

    # correct (S passes):
    global_order_idxs = cd.decode_with_resampling(
        wrapper, batch, loc_power, stance_goals, our_power, our_power_idx
    )
    """

    def __init__(self, tau_c: float = 0.7, tau_h: float = 0.3):
        self.tau_c = tau_c
        self.tau_h = tau_h

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _build_loc_power(game) -> Dict[str, str]:
        """Map location → owning power from current game state units."""
        state = game.get_state()
        loc_power: Dict[str, str] = {}
        for power, units in state["units"].items():
            for unit in units:
                loc = unit.split()[1]           # "A PAR" → "PAR"; "F BRE/EC" → "BRE/EC"
                loc_power[loc] = power
                if "/" in loc:
                    loc_power[loc.split("/")[0]] = power
        return loc_power

    def _classify_constraints(self, stance_goals: Dict[str, float]) -> Dict[str, str]:
        constraints: Dict[str, str] = {}
        for opp, alpha in stance_goals.items():
            if alpha > self.tau_c:
                constraints[opp] = "support_only"
            elif alpha < self.tau_h:
                constraints[opp] = "attack_only"
            else:
                constraints[opp] = "neutral"
        return constraints

    @staticmethod
    def _get_target_power(order: str, loc_power: Dict[str, str]) -> Optional[str]:
        """
        Return the power most directly affected by this order, or None.

        Move          → power owning the unit at the destination
        Support-move  → power owning the unit at the attack destination
        Support-hold  → power owning the supported unit's location
        Convoy        → power owning the unit at the convoy destination
        Hold / other  → None
        """
        tokens = order.split()
        if is_move(order):
            dest = tokens[3].split("/")[0]
            return loc_power.get(dest)
        if is_support_move(order):
            dest = tokens[6].split("/")[0]      # "A PAR S F MUN - TRI" → tokens[6]="TRI"
            return loc_power.get(dest)
        if is_support_hold(order):
            loc = tokens[4].split("/")[0]       # "A PAR S F MUN" → tokens[4]="MUN"
            return loc_power.get(loc)
        if is_convoy(order):
            dest = tokens[6].split("/")[0]      # "F HOL C A BER - MOS" → tokens[6]="MOS"
            return loc_power.get(dest)
        return None

    def _order_allowed(
        self,
        order: str,
        constraints: Dict[str, str],
        loc_power: Dict[str, str],
    ) -> bool:
        target = self._get_target_power(order, loc_power)
        if target is None or target not in constraints:
            return True
        c = constraints[target]
        if c == "support_only" and is_move(order):
            return False
        if c == "attack_only" and (is_support(order) or is_convoy(order)):
            return False
        return True

    # ── Public API ────────────────────────────────────────────────────────────

    def decode(
        self,
        stacked_logits: torch.Tensor,   # [B, S, C] — Cicero's raw per-step logits
        all_cand_idxs:  torch.Tensor,   # [B, S, C] — ORDER_VOCABULARY indices
        loc_power:      Dict[str, str], # from _build_loc_power(game)
        stance_goals:   Dict[str, float],
        our_power:      str,
    ) -> torch.Tensor:                  # [B, S] global ORDER_VOCABULARY indices
        """
        Per-step constrained decode: mask forbidden orders, resample.

        For each decode step s (= one unit's order), any candidate whose order
        type violates the stance constraint for its target power is set to
        _HARD_MASK_VAL before sampling.  Falls back to Cicero's original
        distribution for steps where all candidates are masked.
        """
        from torch.distributions import Categorical

        constraints = self._classify_constraints(
            {opp: v for opp, v in stance_goals.items() if opp != our_power}
        )
        B, S, C = stacked_logits.shape

        # Fast path: no active constraints — resample from Cicero's original logits
        if not any(c != "neutral" for c in constraints.values()):
            local_idxs = Categorical(logits=stacked_logits.view(B * S, C)).sample().view(B, S)
            return all_cand_idxs.gather(2, local_idxs.unsqueeze(-1)).squeeze(-1)

        masked = stacked_logits.clone()

        for b in range(B):
            for s in range(S):
                for k in range(C):
                    global_idx = all_cand_idxs[b, s, k].item()
                    if global_idx < 0:          # EOS padding — skip
                        continue
                    order = ORDER_VOCABULARY[global_idx]
                    if not self._order_allowed(order, constraints, loc_power):
                        masked[b, s, k] = _HARD_MASK_VAL

        # Resample per step; fall back to original logits if entire step was masked
        result = torch.full((B, S), -1, dtype=torch.long, device=stacked_logits.device)
        for b in range(B):
            for s in range(S):
                logits_s = masked[b, s]
                # Use -1e8+1 (above Cicero's padding sentinel -1e8) so that padding
                # slots don't prevent the fallback from triggering when all valid
                # candidates have been hard-masked to _HARD_MASK_VAL (-1e9).
                if (logits_s > -1e8 + 1.0).any():
                    local_idx = int(Categorical(logits=logits_s).sample().item())
                else:
                    # All valid candidates forbidden — fall back to Cicero's original
                    local_idx = int(Categorical(logits=stacked_logits[b, s]).sample().item())
                    logger.debug("[ConstrainedDecoder] step %d all masked — using Cicero original", s)
                result[b, s] = all_cand_idxs[b, s, local_idx]

        return result

    def decode_with_resampling(
        self,
        wrapper,                        # BaseStrategyModelWrapper
        batch: Dict,                    # feature dict, already on device + dtype-converted
        loc_power:      Dict[str, str],
        stance_goals:   Dict[str, float],
        our_power:      str,
        our_power_idx:  int,            # index of our_power in POWERS list (e.g. 2 for FRANCE)
    ) -> torch.Tensor:                  # [B, S] global ORDER_VOCABULARY indices, on CPU
        """
        Step-by-step constrained decode: re-runs the LSTM decoder at each unit step,
        teacher-forcing all previously chosen constrained orders so that step t's
        logits are conditioned on the actual choices at steps 0..t-1.

        Prevents self-bounce and wasted support when a move at step 0 is masked out
        and the subsequent support order (step 1) would reference that now-changed move.

        Costs S full model forward passes (encoder + decoder for all powers), where S
        is the number of units to order.  Inference-only; no gradient required.
        """
        from torch.distributions import Categorical

        NO_ORDER_ID = -2   # sentinel: do not teacher-force this position

        # First pass: no teacher forcing.  Gives correct logits for step 0
        # (step 0 logits are always independent of previous-step choices).
        with torch.no_grad():
            model_out = wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)
        logits_all = model_out[2]   # [B, 7, S_d, C_d] or [B, S_d, C_d]

        is_all_powers = logits_all.dim() == 4
        if is_all_powers:
            france_logits = logits_all[:, our_power_idx]    # [B, S_d, C_d]
        else:
            france_logits = logits_all                      # [B, S_d, C_d]

        B, S_d, C_d = france_logits.shape
        device = wrapper.device

        all_cand = batch["x_possible_actions"]              # [B, 7, S_max, C_max] or [B, S_max, C_max]
        if is_all_powers:
            france_cands = all_cand[:, our_power_idx, :S_d, :C_d]  # [B, S_d, C_d] on device
        else:
            france_cands = all_cand[:, :S_d, :C_d]

        constraints = self._classify_constraints(
            {opp: v for opp, v in stance_goals.items() if opp != our_power}
        )

        # Fast path: no active constraints
        if not any(c != "neutral" for c in constraints.values()):
            return self.decode(
                france_logits.cpu(), france_cands.cpu(), loc_power, stance_goals, our_power
            )

        # teacher_force tensor: [B, 7, S_d] or [B, S_d]; all NO_ORDER_ID to start
        if is_all_powers:
            tf_orders = torch.full((B, 7, S_d), NO_ORDER_ID, dtype=torch.long, device=device)
        else:
            tf_orders = torch.full((B, S_d), NO_ORDER_ID, dtype=torch.long, device=device)

        result = torch.full((B, S_d), -1, dtype=torch.long)    # output, on CPU
        current_logits = france_logits                          # [B, S_d, C_d] on device

        for step in range(S_d):
            logits_step = current_logits[:, step].float()   # [B, C_d], fp32 for Categorical
            cands_step  = france_cands[:, step]             # [B, C_d] on device

            # Skip if no valid candidates at this step for any batch item
            has_valid = (cands_step >= 0).any(dim=1)        # [B]
            if not has_valid.any():
                break

            # Apply stance mask at this step
            masked_logits = logits_step.clone()
            for b in range(B):
                if not has_valid[b]:
                    continue
                for k in range(C_d):
                    global_idx = cands_step[b, k].item()
                    if global_idx < 0:
                        continue
                    order = ORDER_VOCABULARY[global_idx]
                    if not self._order_allowed(order, constraints, loc_power):
                        masked_logits[b, k] = _HARD_MASK_VAL

            # Sample
            for b in range(B):
                if not has_valid[b]:
                    continue
                logits_b = masked_logits[b]
                if (logits_b > -1e8 + 1.0).any():
                    local_idx = int(Categorical(logits=logits_b).sample().item())
                else:
                    # All valid candidates forbidden — fall back to Cicero's original
                    local_idx = int(Categorical(logits=logits_step[b]).sample().item())
                    logger.debug(
                        "[ConstrainedDecoder.decode_with_resampling] "
                        "step %d batch %d all masked — fallback", step, b
                    )

                global_order = cands_step[b, local_idx].item()
                result[b, step] = global_order

                # Teacher-force this step so the next LSTM step sees our choice
                if global_order >= 0:
                    if is_all_powers:
                        tf_orders[b, our_power_idx, step] = global_order
                    else:
                        tf_orders[b, step] = global_order

            # Re-run the model for the next step, with all chosen orders teacher-forced
            if step < S_d - 1:
                with torch.no_grad():
                    model_out_tf = wrapper.model(
                        **batch, temperature=1.0, top_p=1.0, need_value=False,
                        teacher_force_orders=tf_orders,
                    )
                logits_tf = model_out_tf[2]     # [B, 7, S_d, C_d] or [B, S_d, C_d]
                if is_all_powers:
                    current_logits = logits_tf[:, our_power_idx, :S_d, :C_d]
                else:
                    current_logits = logits_tf[:, :S_d, :C_d]

        return result


# ═══════════════════════════════════════════════════════════════════════════════
# StanceLSTMAdapter — learned post-logit adjustment for Cicero's LSTM decoder
# ═══════════════════════════════════════════════════════════════════════════════

class StanceLSTMAdapter(nn.Module):
    """
    Lightweight stance-conditioning adapter (~300 params) for Cicero's frozen LSTM decoder.

    At each decode step, classifies each candidate order into one of three types
    relative to its target power:
        0 = attack  (move or convoy toward target's territory)
        1 = support (support or convoy for target's unit)
        2 = neutral (hold, or no identifiable target)

    Maps (alpha_toward_target, order_type_one_hot) → scalar logit adjustment via a
    small MLP, then adds the adjustment to Cicero's raw step logits.  Only the adapter
    parameters are trained; Cicero's LSTM stays frozen.

    Usage (inference)
    -----------------
    adapter = StanceLSTMAdapter.load("/path/to/adapter.pt")
    orders  = adapter.decode_with_adapter(
        wrapper, batch, loc_power, stance_goals, our_power, our_power_idx
    )

    Usage (training)
    ----------------
    See finetune_lstm_adapter.py — runs teacher-forced SL on offline game data.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        # 4 features: [alpha_toward_target, is_attack, is_support, is_neutral]
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    # ── Static helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _order_type(order: str) -> int:
        """0=attack, 1=support, 2=neutral."""
        if is_move(order) or is_convoy(order):
            return 0
        if is_support(order):
            return 1
        return 2

    @staticmethod
    def load(path: str, device: torch.device = torch.device("cpu")) -> "StanceLSTMAdapter":
        ckpt = torch.load(path, map_location=device)
        adapter = StanceLSTMAdapter(hidden_dim=ckpt.get("hidden_dim", 64))
        adapter.load_state_dict(ckpt["adapter"])
        adapter.to(device).eval()
        return adapter

    # ── Core step-level adjustment ────────────────────────────────────────────

    def adjust_step_logits(
        self,
        logits_step: torch.Tensor,      # [B, C] Cicero's raw logits for this step
        cands_step:  torch.Tensor,      # [B, C] global ORDER_VOCABULARY indices (CPU)
        stance_goals: Dict[str, float],
        our_power:   str,
        loc_power:   Dict[str, str],
    ) -> torch.Tensor:                  # [B, C] adjusted logits (same device as logits_step)
        B, C = cands_step.shape
        feats = torch.zeros(B, C, 4, dtype=torch.float32)

        for b in range(B):
            for k in range(C):
                gidx = int(cands_step[b, k].item())
                if gidx < 0:
                    continue
                order  = ORDER_VOCABULARY[gidx]
                target = ConstrainedDecoder._get_target_power(order, loc_power)
                alpha  = stance_goals.get(target, 0.5) if (target and target != our_power) else 0.5
                otype  = self._order_type(order)
                feats[b, k] = torch.tensor(
                    [alpha, float(otype == 0), float(otype == 1), float(otype == 2)]
                )

        feats = feats.to(logits_step.device)
        adj   = self.net(feats.view(-1, 4)).view(B, C)
        return logits_step + adj

    # ── Inference decoder ─────────────────────────────────────────────────────

    def decode_with_adapter(
        self,
        wrapper,                        # BaseStrategyModelWrapper (frozen)
        batch:         Dict,            # feature dict on device
        loc_power:     Dict[str, str],
        stance_goals:  Dict[str, float],
        our_power:     str,
        our_power_idx: int,
        greedy:        bool = True,
    ) -> torch.Tensor:                  # [B, S] global ORDER_VOCABULARY indices, CPU
        """
        Decode Cicero's LSTM step-by-step, adding adapter logit adjustments at each step.
        Teacher-forces chosen orders into the next step (same as decode_with_resampling).
        Uses argmax (greedy=True) for eval; Categorical sample for training exploration.
        """
        from torch.distributions import Categorical

        NO_ORDER_ID = -2

        with torch.no_grad():
            model_out  = wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)
        logits_all = model_out[2]

        is_all = logits_all.dim() == 4
        france_logits = logits_all[:, our_power_idx]    if is_all else logits_all
        B, S_d, C_d   = france_logits.shape
        device         = wrapper.device

        all_cand    = batch["x_possible_actions"]
        france_cands = (
            all_cand[:, our_power_idx, :S_d, :C_d] if is_all
            else all_cand[:, :S_d, :C_d]
        )

        tf_orders = (
            torch.full((B, 7, S_d), NO_ORDER_ID, dtype=torch.long, device=device) if is_all
            else torch.full((B, S_d),    NO_ORDER_ID, dtype=torch.long, device=device)
        )
        result         = torch.full((B, S_d), -1, dtype=torch.long)
        current_logits = france_logits

        for step in range(S_d):
            logits_step = current_logits[:, step].float()   # [B, C_d]
            cands_step  = france_cands[:, step]              # [B, C_d]

            has_valid = (cands_step >= 0).any(dim=1)
            if not has_valid.any():
                break

            adj_logits = self.adjust_step_logits(
                logits_step, cands_step.cpu(), stance_goals, our_power, loc_power
            ).to(device)

            for b in range(B):
                if not has_valid[b]:
                    continue
                valid_mask = (cands_step[b] >= 0).to(device)
                masked     = adj_logits[b].masked_fill(~valid_mask, -1e9)
                local_idx  = (
                    int(masked.argmax().item()) if greedy
                    else int(Categorical(logits=masked).sample().item())
                )
                global_order = int(cands_step[b, local_idx].item())
                result[b, step] = global_order
                if global_order >= 0:
                    if is_all:
                        tf_orders[b, our_power_idx, step] = global_order
                    else:
                        tf_orders[b, step] = global_order

            if step < S_d - 1:
                with torch.no_grad():
                    out_tf = wrapper.model(
                        **batch, temperature=1.0, top_p=1.0, need_value=False,
                        teacher_force_orders=tf_orders,
                    )
                logits_tf = out_tf[2]
                current_logits = (
                    logits_tf[:, our_power_idx, :S_d, :C_d] if is_all
                    else logits_tf[:, :S_d, :C_d]
                )

        return result

    def decode_with_adapter_logprob(
        self,
        wrapper,
        batch:         Dict,
        loc_power:     Dict[str, str],
        stance_goals:  Dict[str, float],
        our_power:     str,
        our_power_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Stochastic decode for RL fine-tuning of adapter.net via REINFORCE.

        Samples Categorically at each step (not argmax) and accumulates the
        log-prob of the chosen sequence with gradient through adapter.net.
        Cicero LSTM stays under torch.no_grad throughout.

        Returns:
            result       [B, S] global order indices on CPU
            log_prob_sum [B,]   sum of per-step log-probs (device, grad retained)
        """
        NO_ORDER_ID = -2

        with torch.no_grad():
            model_out  = wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)
        logits_all = model_out[2]

        is_all        = logits_all.dim() == 4
        france_logits = logits_all[:, our_power_idx] if is_all else logits_all
        B, S_d, C_d   = france_logits.shape
        device         = wrapper.device

        all_cand     = batch["x_possible_actions"]
        france_cands = (
            all_cand[:, our_power_idx, :S_d, :C_d] if is_all
            else all_cand[:, :S_d, :C_d]
        )

        tf_orders = (
            torch.full((B, 7, S_d), NO_ORDER_ID, dtype=torch.long, device=device) if is_all
            else torch.full((B, S_d),    NO_ORDER_ID, dtype=torch.long, device=device)
        )
        result        = torch.full((B, S_d), -1, dtype=torch.long)
        log_prob_sum  = torch.zeros(B, device=device)
        current_logits = france_logits

        for step in range(S_d):
            logits_step = current_logits[:, step].float()
            cands_step  = france_cands[:, step]

            has_valid = (cands_step >= 0).any(dim=1)
            if not has_valid.any():
                break

            # Differentiable — adapter.net stays in autograd
            adj_logits = self.adjust_step_logits(
                logits_step, cands_step.cpu(), stance_goals, our_power, loc_power
            ).to(device)

            for b in range(B):
                if not has_valid[b]:
                    continue
                valid_mask = (cands_step[b] >= 0).to(device)
                masked     = adj_logits[b].masked_fill(~valid_mask, -1e9)

                # Sample action detached (REINFORCE: action is not the gradient)
                with torch.no_grad():
                    local_idx = int(Categorical(logits=masked).sample().item())

                global_order = int(cands_step[b, local_idx].item())
                result[b, step] = global_order
                if global_order >= 0:
                    if is_all:
                        tf_orders[b, our_power_idx, step] = global_order
                    else:
                        tf_orders[b, step] = global_order

                # Log-prob of chosen action WITH gradient through adapter.net
                log_p = F.log_softmax(masked, dim=0)[local_idx]
                log_prob_sum[b] = log_prob_sum[b] + log_p

            if step < S_d - 1:
                with torch.no_grad():
                    out_tf = wrapper.model(
                        **batch, temperature=1.0, top_p=1.0, need_value=False,
                        teacher_force_orders=tf_orders,
                    )
                logits_tf = out_tf[2]
                current_logits = (
                    logits_tf[:, our_power_idx, :S_d, :C_d] if is_all
                    else logits_tf[:, :S_d, :C_d]
                )

        return result, log_prob_sum


# ═══════════════════════════════════════════════════════════════════════════════
# Utility encoders  (pre-compute and cache; freeze during training)
# ═══════════════════════════════════════════════════════════════════════════════

class BartMessageEncoder:
    """
    Encodes raw Diplomacy message text via Cicero's BART dialogue model.

    Usage
    -----
    enc = BartMessageEncoder.from_cicero_agent(cicero_agent)
    emb = enc.encode_text("I will support you into Mun.")  # (2048,) float32 cpu
    text_embs = enc.encode_messages_for_power(
        power="GERMANY", all_msgs=curr_msgs, our_power="FRANCE"
    )  # (2048,) — mean of all messages between FRANCE and GERMANY this phase
    """

    def __init__(self, parlai_agent: Any):
        self._agent = parlai_agent
        # keep on CPU for caching — move to device only during encode
        self._model = parlai_agent.model
        self._dict  = parlai_agent.dict
        # freeze
        for p in self._model.parameters():
            p.requires_grad_(False)
        self._model.eval()
        try:
            self._device = next(self._model.parameters()).device
        except StopIteration:
            self._device = torch.device("cpu")

    @classmethod
    def from_cicero_agent(cls, cicero_agent: Any) -> "BartMessageEncoder":
        """Extract BART from a loaded PyBQRE1PAgent."""
        mh = cicero_agent.message_handler
        if mh is None:
            raise RuntimeError(
                "BartMessageEncoder requires a press Cicero agent (message_handler is None). "
                "Load with load_cicero(), not load_nopress_cicero()."
            )
        parlai_agent = mh.model_dialogue.parlai_agent
        return cls(parlai_agent)

    _MAX_BART_TOKENS: int = 2046   # 2048 - 2 for BOS/EOS; exceed → CUDA device-side assert

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        """Returns (2048,) float32 CPU tensor. Empty string → zeros."""
        text = text.strip()
        if not text:
            return torch.zeros(BART_DIM, dtype=torch.float32)
        token_ids = torch.tensor(
            self._dict.txt2vec(text), dtype=torch.long, device=self._device
        ).unsqueeze(0)   # (1, seq_len)
        if token_ids.shape[1] > self._MAX_BART_TOKENS:
            token_ids = token_ids[:, :self._MAX_BART_TOKENS]
        enc_out = self._model.encoder(token_ids)
        if isinstance(enc_out, tuple):
            tensor, mask = enc_out          # (1, seq_len, 2048), (1, seq_len) bool
            lengths  = mask.float().sum(dim=1).clamp(min=1)
            emb      = (tensor * mask.unsqueeze(-1).float()).sum(dim=1) / lengths.unsqueeze(-1)
            emb      = emb[0]               # (2048,)
        else:
            emb = enc_out[0]                # already reduced
        return emb.float().cpu()

    def encode_messages_for_power(
        self,
        power: str,
        all_msgs: List[Dict],
        our_power: str,
    ) -> torch.Tensor:
        """
        Returns (2048,) mean-pooled BART embedding for all messages between
        our_power and `power` this phase.  Zero vector if none.
        """
        relevant = [
            m["message"] for m in all_msgs
            if (m.get("sender") == our_power and m.get("recipient") == power)
            or (m.get("sender") == power    and m.get("recipient") == our_power)
        ]
        if not relevant:
            return torch.zeros(BART_DIM, dtype=torch.float32)
        combined = " [SEP] ".join(relevant)
        return self.encode_text(combined)

    def encode_all_opponents(
        self,
        our_power: str,
        all_msgs: List[Dict],
    ) -> torch.Tensor:
        """
        Returns (7, 2048) tensor in POWER_TO_INDEX order.
        Own-power slot is zeros.
        """
        out = torch.zeros(len(POWERS), BART_DIM, dtype=torch.float32)
        for p in POWERS:
            if p == our_power:
                continue
            out[POWER_TO_INDEX[p]] = self.encode_messages_for_power(p, all_msgs, our_power)
        return out


class CiceroBoardEncoder:
    """
    Encodes a pydipcc.Game via Cicero's base_strategy_model, returning a
    mean-pooled (240,) board representation.

    Usage
    -----
    enc = CiceroBoardEncoder.from_cicero_agent(cicero_agent)
    board_vec = enc.encode(game, agent_power="FRANCE")  # (240,) float32 cpu
    """

    def __init__(self, wrapper: Any):
        self._wrapper = wrapper
        self._feat_enc = wrapper.feature_encoder
        # Use value-model input version (lighter — no order conditioning needed)
        try:
            self._version = wrapper.get_value_input_version()
        except Exception:
            self._version = wrapper.get_policy_input_version()
        self.dim: int = self._probe_dim()

    def _probe_dim(self) -> int:
        """Run a dummy encode on an empty game to measure the actual output dimension."""
        from fairdiplomacy.pydipcc import Game
        from fairdiplomacy.utils.game import game_from_view_of
        from fairdiplomacy.agents.base_strategy_model_wrapper import BaseStrategyModelWrapper
        dummy = Game()
        pov   = game_from_view_of(dummy, "FRANCE")
        batch = self._feat_enc.encode_inputs_state_only([pov], self._version)
        batch = batch.to(self._wrapper.device)
        if getattr(self._wrapper, 'half_precision', False):
            batch = batch.to_half_precision()
        batch = BaseStrategyModelWrapper.add_stuff_to_datafields(
            batch, has_press=False, agent_power="FRANCE"
        )
        with torch.no_grad():
            encoded = self._wrapper._forward_board(batch)
        return encoded.shape[-1]

    @classmethod
    def from_cicero_agent(cls, cicero_agent: Any) -> "CiceroBoardEncoder":
        return cls(cicero_agent.base_strategy_model)

    @torch.no_grad()
    def encode(self, game: Any, agent_power: str) -> torch.Tensor:
        """Returns (dim,) float32 CPU tensor where dim is measured from the model."""
        from fairdiplomacy.utils.game import game_from_view_of
        from fairdiplomacy.agents.base_strategy_model_wrapper import BaseStrategyModelWrapper
        pov   = game_from_view_of(game, agent_power)
        batch = self._feat_enc.encode_inputs_state_only([pov], self._version)
        batch = batch.to(self._wrapper.device)
        # Mirror the normal wrapper path: convert float32 inputs to float16 when
        # the model runs in half-precision (half_precision: true in the agent config).
        # Without this, x_board_state stays float32 while the embedding layer returns
        # float16, causing index_add_() to fail with a scalar-type mismatch.
        if getattr(self._wrapper, 'half_precision', False):
            batch = batch.to_half_precision()
        batch = BaseStrategyModelWrapper.add_stuff_to_datafields(
            batch, has_press=False, agent_power=agent_power
        )
        encoded = self._wrapper._forward_board(batch)   # (1, spatial_size, dim)
        return encoded[0].mean(dim=0).float().cpu()     # (dim,) always float32


# ── Factory ───────────────────────────────────────────────────────────────────

def build_policy_net(model_version: str, **kwargs) -> nn.Module:
    """
    Convenience factory.

    model_version one of: 'v1', 'v2_mlp', 'v2_transformer', 'v3_text', 'v4_cicero_text'
    """
    dropout = kwargs.get("dropout", 0.0)
    if model_version == "v1":
        return HigherLevelPolicyNet(
            input_dim=kwargs.get("input_dim", 326),
            hidden_dim=kwargs.get("hidden_dim", 256),
            dropout=dropout,
        )
    if model_version == "v2_mlp":
        return HigherLevelPolicyNetCiceroMLP(
            hidden_dim=kwargs.get("hidden_dim", 256),
            dropout=dropout,
            cicero_board_dim=kwargs.get("cicero_board_dim", CICERO_BOARD_DIM),
        )
    if model_version == "v2_transformer":
        return HigherLevelPolicyNetTransformer(
            d_model=kwargs.get("d_model", 64),
            nhead=kwargs.get("nhead", 4),
            num_layers=kwargs.get("num_layers", 2),
            dropout=dropout,
        )
    if model_version == "v3_text":
        return HigherLevelPolicyNetTextTransformer(
            d_model=kwargs.get("d_model", 64),
            nhead=kwargs.get("nhead", 4),
            num_layers=kwargs.get("num_layers", 2),
            dropout=dropout,
        )
    if model_version == "v4_cicero_text":
        return HigherLevelPolicyNetCiceroText(
            d_model=kwargs.get("d_model", 64),
            nhead=kwargs.get("nhead", 4),
            num_layers=kwargs.get("num_layers", 2),
            dropout=dropout,
            cicero_board_dim=kwargs.get("cicero_board_dim", CICERO_BOARD_DIM),
        )
    if model_version == "v5_convokit":
        # input_dim = 256 (board) + 7 (stances) + 329 (AMR+convokit) = 592
        from v5_convokit_features import get_v5_input_dim
        return HigherLevelPolicyNet(
            input_dim=get_v5_input_dim(256),
            hidden_dim=kwargs.get("hidden_dim", 256),
            dropout=dropout,
        )
    if model_version == "v5_convokit_no_AMR":
        # input_dim = 256 (board) + 7 (stances) + 266 (convokit only) = 529
        from v5_convokit_features import get_v5_no_amr_input_dim
        return HigherLevelPolicyNet(
            input_dim=get_v5_no_amr_input_dim(256),
            hidden_dim=kwargs.get("hidden_dim", 256),
            dropout=dropout,
        )
    raise ValueError(f"Unknown model_version={model_version!r}. "
                     f"Choose from: v1, v2_mlp, v2_transformer, v3_text, v4_cicero_text, "
                     f"v5_convokit, v5_convokit_no_AMR")


def needs_cicero_board(model_version: str) -> bool:
    return model_version in ("v2_mlp", "v4_cicero_text")


def needs_bart_text(model_version: str) -> bool:
    return model_version in ("v3_text", "v4_cicero_text")


def needs_v5_convokit(model_version: str) -> bool:
    return model_version in ("v5_convokit", "v5_convokit_no_AMR")


def needs_amr(model_version: str) -> bool:
    """True for versions that require AMR language feedback (build_language_feedback)."""
    return model_version in ("v1", "v2_mlp", "v2_transformer", "v5_convokit")
