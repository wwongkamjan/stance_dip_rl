#!/usr/bin/env python3
"""
cicero_lora.py — Stance-conditioned logit adapter for Cicero's LSTM decoder.

Architecture
------------
Cicero is completely frozen (including the LSTM and all scoring layers).
A tiny bilinear adapter (~5 500 params) adds a stance-conditioned per-candidate
logit bias on top of the frozen model's outputs:

    bias_i = feat_proj(cand_feats_i) · stance_proj(stance_vec)

where cand_feats_i ∈ R^166 is Cicero's precomputed order-feature vector for
candidate i (from decoder.order_feats), and stance_vec ∈ R^7 is the stance
goal vector.

Zero-initialised ⟹ identical to the frozen model at training step 0.
No LSTM backward needed — cuDNN eval mode runs stably in fp16.

Usage
-----
    tuner = apply_tuning(wrapper)
    optimizer = torch.optim.Adam(tuner.parameters(), lr=1e-4)

    # in training loop (model runs in eval mode, frozen):
    with torch.no_grad():
        model_out = wrapper.model(**batch, teacher_force_orders=tf_orders, ...)
    logits_frozen = model_out[2]   # [1, 7, S, C] or [1, S, C]

    stance_vec = torch.tensor([stance_goals[p] for p in POWERS_ORDER], ...)
    for step, human_idx in step_human_local.items():
        cand_ids   = batch["x_possible_actions"][0, our_idx, step]
        cand_feats = tuner.get_cand_feats(cand_ids)           # [C, 166]
        bias       = tuner.adapter(stance_vec, cand_feats)    # [C]
        adjusted   = logits_frozen[0, our_idx, step] + bias
        loss       = F.cross_entropy(adjusted.unsqueeze(0), target)

    loss.backward()   # gradients flow only through adapter (~5 500 params)

    # save / load
    save_tuner(tuner, "tuner.pt")
    tuner = load_tuner(wrapper, "tuner.pt")
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


POWERS_ORDER = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]


# ---------------------------------------------------------------------------
# Bilinear stance-conditioned logit adapter
# ---------------------------------------------------------------------------

class StanceLogitAdapter(nn.Module):
    """
    Per-candidate logit bias: bias_i = feat_proj(cand_feats_i) · stance_proj(stance_vec).

    Both projections are zeros-initialised so bias=0 at the start of training
    (frozen Cicero behaviour unchanged).
    """

    def __init__(self, stance_dim: int = 7, feat_dim: int = 166, hidden_dim: int = 32):
        super().__init__()
        # stance_proj: Xavier random init so s = W_s @ stance_vec ≠ 0 at t=0.
        # feat_proj: zeros init so bias = (f · s).sum() = 0 at t=0.
        # Gradient of bias w.r.t. feat_proj.weight = s ⊗ cand_feats ≠ 0 immediately.
        # Once feat_proj updates (f ≠ 0), stance_proj also gets gradient.
        self.stance_proj = nn.Linear(stance_dim, hidden_dim, bias=True)
        self.feat_proj   = nn.Linear(feat_dim,   hidden_dim, bias=False)
        nn.init.xavier_uniform_(self.stance_proj.weight)
        nn.init.zeros_(self.stance_proj.bias)
        nn.init.zeros_(self.feat_proj.weight)

    def forward(self, stance_vec: torch.Tensor, cand_feats: torch.Tensor) -> torch.Tensor:
        """
        stance_vec : [stance_dim]    fp32
        cand_feats : [C, feat_dim]   fp16 or fp32
        returns    : [C]             fp32 logit bias
        """
        s = self.stance_proj(stance_vec.float())    # [hidden_dim]
        f = self.feat_proj(cand_feats.float())      # [C, hidden_dim]
        return (f * s).sum(-1)                      # [C]


# ---------------------------------------------------------------------------
# Tuner: adapter + non-trainable reference to decoder.order_feats
# ---------------------------------------------------------------------------

class CiceroLSTMTuner(nn.Module):
    """
    Trainable wrapper — only StanceLogitAdapter has parameters (~5 500).

    Cicero is fully frozen (LSTM runs in eval mode, cuDNN fp16 stable).
    _order_feats is a non-persistent buffer: not saved in state_dict, not a
    parameter — just a reference for fast cand_feats lookup.
    """

    def __init__(self, decoder, stance_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        feat_dim = decoder.order_feats.shape[-1]   # 166
        self.adapter = StanceLogitAdapter(stance_dim, feat_dim, hidden_dim)
        self.register_buffer("_order_feats", decoder.order_feats, persistent=False)
        self._pending_stance: Optional[torch.Tensor] = None

    def get_cand_feats(self, cand_ids: torch.Tensor) -> torch.Tensor:
        """Return order_feats rows for cand_ids; clamp padding (negative) to row 0."""
        return self._order_feats[cand_ids.long().clamp(min=0)]   # [C, feat_dim] fp16

    # ------------------------------------------------------------------
    # Compatibility API used by run_bots_with_stance_training.py
    # ------------------------------------------------------------------

    def set_stance(self, stance_goals: Dict[str, float], powers_order: List[str]) -> None:
        """Store stance vector for use with adjust_logits_for_power."""
        self._pending_stance = torch.tensor(
            [stance_goals.get(p, 0.5) for p in powers_order],
            dtype=torch.float32,
        )

    def clear_stance(self) -> None:
        self._pending_stance = None

    def adjust_logits_for_power(
        self,
        logits_all: torch.Tensor,     # [1, 7, S, C] or [1, S, C]
        cand_ids_all: torch.Tensor,   # same leading shape as logits_all
        our_idx: int,
        is_all: bool,
    ) -> torch.Tensor:
        """
        Apply adapter bias to one power's logits using the stored stance.

        Call after set_stance() and after getting logits from wrapper.model().
        Returns a new tensor with the bias added; other powers are unchanged.

        If no stance is set, returns logits_all unmodified.
        """
        if self._pending_stance is None:
            return logits_all

        our_logits = logits_all[:, our_idx] if is_all else logits_all  # [1, S, C]
        our_cands  = cand_ids_all[:, our_idx] if is_all else cand_ids_all
        _, S, C = our_logits.shape

        dev         = our_logits.device
        adapter_dev = next(self.adapter.parameters()).device
        stance_vec  = self._pending_stance.to(adapter_dev)

        # Build per-step logits without in-place ops so gradient flows through adapter.
        # cands may have a larger last dim than logits (x_possible_actions is padded to a
        # fixed vocab-max size while the model only outputs C logits per step), so slice.
        per_step = []
        for step in range(S):
            cands = our_cands[0, step][:C]   # [C] — trim to match logits width
            if (cands < 0).all():
                # Pad remaining steps with original logits (no grad needed)
                for s2 in range(step, S):
                    per_step.append(our_logits[0, s2].float())
                break
            feats = self.get_cand_feats(cands).to(adapter_dev)      # [C, feat_dim]
            bias  = self.adapter(stance_vec, feats).to(dev)         # [C] fp32 with grad
            per_step.append(our_logits[0, step].float() + bias)     # [C] fp32 with grad
        else:
            # Loop completed without break — all steps had valid candidates
            pass

        adjusted = torch.stack(per_step, dim=0).unsqueeze(0)        # [1, S, C] fp32

        if is_all:
            parts = []
            for i in range(logits_all.shape[1]):
                if i == our_idx:
                    parts.append(adjusted)
                else:
                    parts.append(logits_all[:, i].float())
            return torch.stack(parts, dim=1)   # [1, 7, S, C] fp32
        return adjusted   # [1, S, C] fp32

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Top-level helpers
# ---------------------------------------------------------------------------

def apply_tuning(wrapper, stance_dim: int = 7, hidden_dim: int = 32) -> CiceroLSTMTuner:
    """
    Freeze all Cicero weights and return a CiceroLSTMTuner ready to train.

    The model stays in eval mode throughout training (cuDNN fp16 stable, no NaN).
    No hooks are installed; no LSTM backward is needed.
    """
    # Freeze everything in Cicero
    for p in wrapper.model.parameters():
        p.requires_grad_(False)

    # Locate the LSTM decoder
    model   = wrapper.model
    decoder = getattr(model, "policy_decoder", None)
    if decoder is None:
        decoder = getattr(getattr(model, "model", model), "policy_decoder", None)
    if decoder is None or not hasattr(decoder, "lstm"):
        raise RuntimeError(
            "Could not find LSTMBaseStrategyModelDecoder. "
            "Is this model using the LSTM decoder (not TransfDecoder)?"
        )

    return CiceroLSTMTuner(decoder, stance_dim=stance_dim, hidden_dim=hidden_dim)


def save_tuner(tuner: CiceroLSTMTuner, path: str, **meta) -> None:
    torch.save({"tuner": tuner.state_dict(), **meta}, path)


def load_tuner(wrapper, path: str) -> CiceroLSTMTuner:
    ckpt  = torch.load(path, map_location="cpu")
    tuner = apply_tuning(wrapper)
    tuner.load_state_dict(ckpt["tuner"])
    # Move adapter to the same device as the decoder
    _dec_dev = tuner._order_feats.device
    tuner.adapter.to(_dec_dev)
    return tuner


# ---------------------------------------------------------------------------
# ft_lora_2: fine-tune decoder scoring layers + stance adapter, LSTM detached
# ---------------------------------------------------------------------------

class CiceroDecoderTuner(nn.Module):
    """
    Fine-tunes Cicero's LSTM decoder scoring layers + stance adapter (~40K params).

    Unlike CiceroLSTMTuner (which keeps all Cicero weights frozen), this module
    unfreezes the three scoring layers that produce per-candidate logits:
        order_decoder_w   Linear(feat_dim, lstm_size)  ~35K params
        order_decoder_b   Linear(feat_dim, 1)           ~183 params
        power_lin         Linear(7, power_emb_size)     ~480 params

    The LSTM stays in eval mode (cuDNN fp16 stable, no NaN). A detach hook on the
    LSTM output cuts the backward graph right after the LSTM so gradients never
    enter it. The scoring layers still receive gradient because their contribution
    to logits is: logit_i = cand_emb_i · detached_lstm_out + scorer_bias_i, and
    d/d(order_decoder_w) depends on cand_feats (not lstm_out).

    Stance conditioning is added via StanceLogitAdapter (bilinear, ~6K params).

    Total trainable: ~40K params.
    """

    def __init__(self, decoder, stance_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        feat_dim = decoder.order_feats.shape[-1]

        # Register and unfreeze scoring layers (same objects as inside decoder)
        if hasattr(decoder, "order_decoder_w"):
            self.order_decoder_w = decoder.order_decoder_w
            self.order_decoder_b = decoder.order_decoder_b
            self.order_decoder_w.requires_grad_(True)
            self.order_decoder_b.requires_grad_(True)
        else:
            self.order_decoder_w = None
            self.order_decoder_b = None

        if getattr(decoder, "power_lin", None) is not None:
            self.power_lin = decoder.power_lin
            self.power_lin.requires_grad_(True)
        else:
            self.power_lin = None

        # Stance adapter
        self.adapter = StanceLogitAdapter(stance_dim, feat_dim, hidden_dim)

        # Non-trainable order_feats reference
        self.register_buffer("_order_feats", decoder.order_feats, persistent=False)
        self._pending_stance: Optional[torch.Tensor] = None

        # Detach hook: cuts backward after LSTM so cuDNN eval mode is safe
        self._hook_handle = decoder.lstm.register_forward_hook(
            lambda m, inp, out: (out[0].detach(), (out[1][0].detach(), out[1][1].detach()))
        )

    def get_cand_feats(self, cand_ids: torch.Tensor) -> torch.Tensor:
        return self._order_feats[cand_ids.long().clamp(min=0)]

    def set_stance(self, stance_goals: Dict[str, float], powers_order: List[str]) -> None:
        self._pending_stance = torch.tensor(
            [stance_goals.get(p, 0.5) for p in powers_order], dtype=torch.float32
        )

    def clear_stance(self) -> None:
        self._pending_stance = None

    def adjust_logits_for_power(
        self,
        logits_all: torch.Tensor,
        cand_ids_all: torch.Tensor,
        our_idx: int,
        is_all: bool,
    ) -> torch.Tensor:
        """Same interface as CiceroLSTMTuner for inference compatibility."""
        if self._pending_stance is None:
            return logits_all
        our_logits = logits_all[:, our_idx] if is_all else logits_all
        our_cands  = cand_ids_all[:, our_idx] if is_all else cand_ids_all
        _, S, C    = our_logits.shape
        dev         = our_logits.device
        adapter_dev = next(self.adapter.parameters()).device
        stance_vec  = self._pending_stance.to(adapter_dev)
        per_step = []
        for step in range(S):
            cands = our_cands[0, step][:C]
            if (cands < 0).all():
                for s2 in range(step, S):
                    per_step.append(our_logits[0, s2].float())
                break
            feats = self.get_cand_feats(cands).to(adapter_dev)
            bias  = self.adapter(stance_vec, feats).to(dev)
            per_step.append(our_logits[0, step].float() + bias)
        else:
            pass
        adjusted = torch.stack(per_step, dim=0).unsqueeze(0)
        if is_all:
            parts = [
                adjusted if i == our_idx else logits_all[:, i].float()
                for i in range(logits_all.shape[1])
            ]
            return torch.stack(parts, dim=1)
        return adjusted

    def remove_hooks(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())


def apply_decoder_tuning(wrapper, stance_dim: int = 7, hidden_dim: int = 32) -> CiceroDecoderTuner:
    """
    Freeze all Cicero weights except the three scoring layers; install LSTM detach
    hook; build CiceroDecoderTuner (~40K trainable params).

    The LSTM stays in eval mode throughout training — the detach hook prevents
    backward from entering it, so cuDNN fp16 NaN is impossible.
    """
    # Freeze everything first
    for p in wrapper.model.parameters():
        p.requires_grad_(False)

    # Locate the LSTM decoder
    model   = wrapper.model
    decoder = getattr(model, "policy_decoder", None)
    if decoder is None:
        decoder = getattr(getattr(model, "model", model), "policy_decoder", None)
    if decoder is None or not hasattr(decoder, "lstm"):
        raise RuntimeError(
            "Could not find LSTMBaseStrategyModelDecoder. "
            "Is this model using the LSTM decoder (not TransfDecoder)?"
        )

    tuner = CiceroDecoderTuner(decoder, stance_dim=stance_dim, hidden_dim=hidden_dim)
    _dec_dev = tuner._order_feats.device
    tuner.adapter.to(_dec_dev)
    return tuner


def save_decoder_tuner(tuner: CiceroDecoderTuner, path: str, **meta) -> None:
    torch.save({"tuner": tuner.state_dict(), **meta}, path)


def load_decoder_tuner(wrapper, path: str) -> CiceroDecoderTuner:
    ckpt  = torch.load(path, map_location="cpu")
    tuner = apply_decoder_tuning(wrapper)
    tuner.load_state_dict(ckpt["tuner"])
    _dec_dev = tuner._order_feats.device
    tuner.adapter.to(_dec_dev)
    return tuner


# ---------------------------------------------------------------------------
# ft_lstm: full LSTM fine-tuning (no cuDNN, fp32, avoids NaN)
# ---------------------------------------------------------------------------

class _SafeFP32LSTM(nn.Module):
    """
    Drop-in replacement for decoder.lstm that avoids cuDNN fp16 training-mode NaN.

    Strategy: run the wrapped LSTM in fp32 with cuDNN *disabled*.  Without cuDNN,
    PyTorch uses its own LSTM kernel which is NaN-safe in both forward and backward,
    regardless of dtype or training mode.

    Interface is identical to nn.LSTM so it is a transparent replacement inside
    LSTMBaseStrategyModelDecoder:
        output, (h_n, c_n) = self.lstm(x, hx)   # x,hx fp16 in → fp16 out

    Gradient chain:
        loss → fp16 logits → .half() backward (grad stays fp32) →
        non-cuDNN fp32 LSTM backward → LSTM parameter gradients ✓

    Capture mode (for two-pass training):
        Set _capture_mode=True before pass-1 (no_grad) forward.
        Each forward call appends (x32_cpu, hx32_cpu) to _inputs_captured.
        These detached CPU tensors are used to re-run the LSTM in pass-2 with grad.
    """

    def __init__(self, lstm_module: nn.Module):
        super().__init__()
        self.lstm = lstm_module
        self.lstm.float()          # cast weights to fp32
        self.lstm.train()          # training mode (needed for backward)
        self.lstm.requires_grad_(True)
        self._capture_mode: bool = False
        self._inputs_captured: list = []  # list of (x32_cpu, hx32_cpu or None)

    def flatten_parameters(self):
        pass  # no-op: cuDNN is disabled, so no contiguous packing needed

    def forward(self, x, hx=None):
        # Sanitize upstream fp16 NaN (encoder overflow with autograd active).
        # torch.nan_to_num requires PyTorch >= 1.8; use torch.where for 1.7 compat.
        def _sanitize(t):
            t32 = t.float()
            return torch.where(torch.isfinite(t32), t32, torch.zeros_like(t32))
        x32 = _sanitize(x)
        if hx is not None:
            hx32 = (_sanitize(hx[0]), _sanitize(hx[1]))
        else:
            hx32 = None
        # Capture detached CPU copies for pass-2 re-run (no overhead when disabled).
        if self._capture_mode:
            cap_hx = (
                (hx32[0].detach().cpu(), hx32[1].detach().cpu())
                if hx32 is not None else None
            )
            self._inputs_captured.append((x32.detach().cpu(), cap_hx))
        # Disable cuDNN so PyTorch uses its NaN-safe native LSTM kernel.
        was = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        try:
            out, (h_n, c_n) = self.lstm(x32, hx32)
        finally:
            torch.backends.cudnn.enabled = was
        # Cast back to fp16 (downstream scoring layers expect fp16).
        return (
            out.clamp(-65000, 65000).half(),
            (h_n.clamp(-65000, 65000).half(), c_n.clamp(-65000, 65000).half()),
        )


class CiceroFullTuner(nn.Module):
    """
    Full fine-tuning: LSTM + scoring layers (order_decoder_w/b, power_lin) + stance adapter.

    Two-pass training avoids fp16 autograd NaN:
      Pass 1 – no_grad forward using the original fp16 decoder.lstm (stable, identical to
               frozen eval).  A forward hook on _orig_lstm_ref captures per-step LSTM inputs
               for our power.
      Pass 2 – re-runs captured inputs through _fp32_lstm (fp32 deepcopy, cuDNN disabled).
               Proxy scoring computed entirely in fp32 (weight.float()) → no fp16 overflow
               → safe CE loss backward.

    decoder.lstm is NOT replaced — original fp16 LSTM remains for stable pass-1 forward.

    Trainable params: _fp32_lstm (~700K) + order_decoder_w/b (~35K) + power_lin (~480) + adapter (~6K).
    """

    def __init__(self, decoder, stance_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        feat_dim = decoder.order_feats.shape[-1]

        # Keep decoder.lstm untouched — original fp16 LSTM for stable pass-1 forward.
        # Store in a plain list (not an nn.Module attribute) so PyTorch does NOT register it
        # as a submodule — otherwise trainable.train() would put it in training mode → NaN.
        self._lstm_ref_list = [decoder.lstm]

        # Separate fp32 LSTM copy for pass-2 gradient training.
        # Registered as a submodule → params appear in self.parameters().
        self._fp32_lstm = copy.deepcopy(decoder.lstm)
        self._fp32_lstm.float()
        self._fp32_lstm.train()
        self._fp32_lstm.requires_grad_(True)

        # Fp32 deepcopies of scoring layers for pass-2 proxy scoring.
        # The originals remain fp16 and frozen for the stable pass-1 fp16 forward.
        # Storing fp16 originals as registered submodules then calling requires_grad_(True)
        # causes the optimizer to apply fp32 gradients to fp16 weights → fp16 overflow
        # → NaN params after the first epoch.  Fp32 copies sidestep this entirely.
        if hasattr(decoder, "order_decoder_w"):
            self.order_decoder_w = copy.deepcopy(decoder.order_decoder_w).float()
            self.order_decoder_b = copy.deepcopy(decoder.order_decoder_b).float()
        else:
            self.order_decoder_w = None
            self.order_decoder_b = None

        if getattr(decoder, "power_lin", None) is not None:
            self.power_lin = copy.deepcopy(decoder.power_lin).float()
        else:
            self.power_lin = None

        # Frozen cand_embedding — gradient flows to _fp32_lstm via lstm_out.
        self._cand_embedding = getattr(decoder, "cand_embedding", None)

        # Stance adapter (post-hoc logit bias).
        self.adapter = StanceLogitAdapter(stance_dim, feat_dim, hidden_dim)

        # Non-trainable order_feats reference.
        self.register_buffer("_order_feats", decoder.order_feats, persistent=False)
        self._pending_stance: Optional[torch.Tensor] = None

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep the original fp16 LSTM in eval mode regardless of the outer train() call.
        # It runs only inside torch.no_grad() pass-1 forward; cuDNN fp16 needs eval mode.
        if self._lstm_ref_list:
            self._lstm_ref_list[0].eval()
        return self

    def get_cand_feats(self, cand_ids: torch.Tensor) -> torch.Tensor:
        return self._order_feats[cand_ids.long().clamp(min=0)]

    def run_pass1(
        self,
        wrapper,
        batch: dict,
        our_idx: int,
    ) -> Optional[List]:
        """
        Pass-1 (no_grad): run fp16 Cicero forward, hook captures per-step LSTM inputs
        for our power.  Returns a list of (x_cpu, hx_cpu|None) tuples, or None on NaN.
        """
        all_cand = batch.get("x_possible_actions")
        if all_cand is None:
            return None

        is_all = (all_cand.dim() == 4)
        if is_all:
            power_has_orders = [(all_cand[0, i, 0, 0] >= 0).item() for i in range(7)]
            if not power_has_orders[our_idx]:
                return None
            our_batch_idx = sum(1 for i in range(our_idx) if power_has_orders[i])
        else:
            our_batch_idx = 0

        inputs_gpu: List = []
        nan_flag = [False]

        def _hook(module, inputs, output):
            if not torch.isfinite(output[0]).all():
                nan_flag[0] = True
                return
            if nan_flag[0]:
                return
            x_all = inputs[0]
            hx_all = inputs[1] if len(inputs) > 1 else None
            x_our = x_all[our_batch_idx:our_batch_idx + 1].float().detach().clone()
            if hx_all is not None:
                h = hx_all[0][:, our_batch_idx:our_batch_idx + 1, :].float().detach().clone()
                c = hx_all[1][:, our_batch_idx:our_batch_idx + 1, :].float().detach().clone()
                hx_our: Optional[Tuple] = (h, c)
            else:
                hx_our = None
            inputs_gpu.append((x_our, hx_our))

        handle = self._lstm_ref_list[0].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)
        finally:
            handle.remove()

        if nan_flag[0] or not inputs_gpu:
            return None

        result = []
        for x_g, hx_g in inputs_gpu:
            x_c = x_g.cpu()
            hx_c = (hx_g[0].cpu(), hx_g[1].cpu()) if hx_g is not None else None
            result.append((x_c, hx_c))
        return result

    def run_pass2(
        self,
        inputs_captured_cpu: List,
        cand_ids_all: torch.Tensor,
        our_idx: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """
        Pass-2: re-run fp32 LSTM from captured inputs, compute proxy logits per step.
        Returns [1, S_cap, C_max] float32 (invalid positions filled with -1e9).
        Call inside torch.enable_grad() for PPO; torch.no_grad() for greedy rollout.
        Stance from self._pending_stance (set via set_stance before calling).
        """
        if not inputs_captured_cpu:
            return None

        is_all = (cand_ids_all.dim() == 4)
        cands_our = cand_ids_all[:, our_idx] if is_all else cand_ids_all  # [1, S, C]
        S_max = cands_our.shape[1]
        C_max = cands_our.shape[2]

        x_seq = torch.cat([cap[0] for cap in inputs_captured_cpu], dim=1).to(device)
        cap0_hx = inputs_captured_cpu[0][1]
        hx_init = (
            (cap0_hx[0].to(device), cap0_hx[1].to(device))
            if cap0_hx is not None else None
        )

        was_cudnn = torch.backends.cudnn.enabled
        torch.backends.cudnn.enabled = False
        try:
            out_all, _ = self._fp32_lstm(x_seq, hx_init)  # [1, S_cap, lstm_size]
        finally:
            torch.backends.cudnn.enabled = was_cudnn

        S_cap = out_all.shape[1]

        if self._pending_stance is not None:
            stance_vec = self._pending_stance.to(device)
        else:
            stance_vec = torch.full((7,), 0.5, dtype=torch.float32, device=device)

        proxy_all = torch.full((1, S_cap, C_max), -1e9, dtype=torch.float32, device=device)

        for step in range(min(S_cap, S_max)):
            out_col = out_all[:, step:step + 1, :].squeeze(1).unsqueeze(2)  # [1, lstm_size, 1]
            cand_ids_s = cands_our[0, step].to(device)  # [C_max]
            valid_mask = cand_ids_s >= 0
            if not valid_mask.any():
                continue
            num_valid = int(valid_mask.sum().item())
            cand_ids_v = cand_ids_s[:num_valid]
            cand_feats = self._order_feats[cand_ids_v.long().clamp(0)].float()

            proxy_s = out_col.new_zeros(num_valid)

            if self._cand_embedding is not None:
                with torch.no_grad():
                    cand_emb = self._cand_embedding(cand_ids_v.long().clamp(0))
                proxy_s = proxy_s + torch.bmm(
                    cand_emb.float().unsqueeze(0), out_col
                ).squeeze(-1).squeeze(0)

            if self.order_decoder_w is not None:
                W = self.order_decoder_w.weight.float()
                bw = self.order_decoder_w.bias
                ow = F.linear(cand_feats, W, bw.float() if bw is not None else None)
                Wb = self.order_decoder_b.weight.float()
                bb = self.order_decoder_b.bias
                ob = F.linear(cand_feats, Wb, bb.float() if bb is not None else None)
                order_w = torch.cat([ow, ob], dim=-1).unsqueeze(0)
                out_ones = torch.cat([out_col, out_col.new_ones(1, 1, 1)], dim=1)
                proxy_s = proxy_s + torch.bmm(order_w, out_ones).squeeze(-1).squeeze(0)

            proxy_s = proxy_s + self.adapter(stance_vec, cand_feats).to(proxy_s.device)
            proxy_all[0, step, :num_valid] = proxy_s

        return proxy_all

    def set_stance(self, stance_goals: Dict[str, float], powers_order: List[str]) -> None:
        self._pending_stance = torch.tensor(
            [stance_goals.get(p, 0.5) for p in powers_order], dtype=torch.float32
        )

    def clear_stance(self) -> None:
        self._pending_stance = None

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def apply_full_tuning(wrapper, stance_dim: int = 7, hidden_dim: int = 32) -> CiceroFullTuner:
    """
    Freeze all Cicero weights; unfreeze LSTM (via separate fp32 copy) + scoring layers;
    return CiceroFullTuner.  decoder.lstm is NOT replaced — original fp16 LSTM stays for
    stable pass-1 forward.
    """
    for p in wrapper.model.parameters():
        p.requires_grad_(False)

    model   = wrapper.model
    decoder = getattr(model, "policy_decoder", None)
    if decoder is None:
        decoder = getattr(getattr(model, "model", model), "policy_decoder", None)
    if decoder is None or not hasattr(decoder, "lstm"):
        raise RuntimeError(
            "Could not find LSTMBaseStrategyModelDecoder. "
            "Is this model using the LSTM decoder (not TransfDecoder)?"
        )

    tuner = CiceroFullTuner(decoder, stance_dim=stance_dim, hidden_dim=hidden_dim)
    _dec_dev = tuner._order_feats.device
    tuner.adapter.to(_dec_dev)
    return tuner


def save_full_tuner(tuner: CiceroFullTuner, path: str, **meta) -> None:
    torch.save({"tuner": tuner.state_dict(), **meta}, path)


def load_full_tuner(wrapper, path: str) -> CiceroFullTuner:
    ckpt  = torch.load(path, map_location="cpu")
    tuner = apply_full_tuning(wrapper)
    tuner.load_state_dict(ckpt["tuner"])
    _dec_dev = tuner._order_feats.device
    tuner.adapter.to(_dec_dev)
    return tuner
