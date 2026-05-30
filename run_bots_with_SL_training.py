"""
run_bots_with_SL_training.py

Supervised (imitation) learning for mu^hi from human-annotated Diplomacy games.

Each game JSON (pholus/data/games/old_games/) contains:
  stance_history  : {phase: {human_power: {opponent: int 1-5}}}
  order_history   : {phase: {power: [order_str]}}
  message_history : {phase: [{sender, recipient, message, ...}]}
  state_history   : {phase: {units, centers, ...}}
  is_bot          : {power: {target: bool}}  is_bot[p][p]=False means p is human

The SL objective trains mu^hi to imitate observed stance shifts:
    L_SL = -log pi_theta(delta_alpha* | s, alpha, lang)
where delta_alpha* = logit(alpha_next) - logit(alpha_cur).

SLExample keys (always present)
    phase       : str
    power       : str
    game_id     : str
    state       : Tensor (256,)   hand-crafted board features
    stances     : Tensor (7,)     alpha per power (POWER_TO_INDEX order, own=0)
    feedback    : Tensor (63,)    AMR language feedback (7 × 9)
    delta_alpha : Tensor (7,)     logit-space stance shifts, own slot = 0
    alpha_cur   : dict {opp: float}
    alpha_next  : dict {opp: float}

Optional extra fields (present when encoders are supplied at cache-build time)
    state_cicero : Tensor (240,)   mean-pooled Cicero board encoding   [v2_mlp, v4]
    text_bart    : Tensor (7,2048) per-opponent BART message embeddings [v3_text, v4]

Model versions
    v1             — MLP, hand-crafted board (256) + AMR (63)
    v2_mlp         — MLP, Cicero board (240)        + AMR (63)
    v2_transformer — transformer, hand-crafted board + AMR (63)
    v3_text        — transformer, hand-crafted board + BART text (7×2048)
    v4_cicero_text — transformer, Cicero board       + BART text (7×2048)
"""

import glob
import json
import logging
import math
import os
import random
import re
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

sys.path.insert(0, "fairdiplomacy_external")
from run_bots_with_stance_training import (
    POWERS,
    POWER_TO_INDEX,
    build_language_feedback,
    extract_board_state_features,
)
from fairdiplomacy.pydipcc import Game
from fairdiplomacy.agents.player import Player
from stance_policy_nets import (
    HigherLevelPolicyNet,
    LowerLevelPolicy,
    BartMessageEncoder,
    CiceroBoardEncoder,
    build_policy_net,
    needs_cicero_board,
    needs_bart_text,
    needs_v5_convokit,
    needs_amr,
    DELTA_ALPHA_SCALE,
    BART_DIM,
    CICERO_BOARD_DIM,
)
from v5_convokit_features import (
    build_v5_cache_for_all_games,
    load_feature_table,
    lookup_v5_feedback,
    LANG_DIM_V5,
    LANG_DIM_V5_COMBINED,
    ConvokitPipeline,
)

logger = logging.getLogger("stance_sl")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ── Stance helpers ─────────────────────────────────────────────────────────────

def stance_to_alpha(stance_1_to_5: int) -> float:
    return (int(stance_1_to_5) - 1) / 4.0


def alpha_to_logit(alpha: float, eps: float = 1e-3) -> float:
    alpha = max(eps, min(1.0 - eps, alpha))
    return math.log(alpha / (1.0 - alpha))


def _sigmoid(x: float) -> float:
    """Numerically stable sigmoid, maps logit-space stance → alpha ∈ (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _game_sort_key(path: str) -> int:
    """Numeric sort key from filenames like game_123.json → 123."""
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else float("inf")


# ── Batch assembly helper ─────────────────────────────────────────────────────

def _make_batch(
    batch: List[Dict],
    model_version: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (states, stances, third, targets, opp_mask) tensors on `device`.
    `third` is feedback (B,63) for v1/v2_mlp/v2_transformer, or text_embs (B,7,2048) for v3/v4.
    `states` is hand-crafted (B,256) or Cicero board (B,240) depending on version.
    """
    stances = torch.stack([ex["stances"]     for ex in batch]).to(device)
    targets = torch.stack([ex["delta_alpha"] for ex in batch]).to(device) / DELTA_ALPHA_SCALE

    opp_mask = torch.ones(len(batch), 7, dtype=torch.float32, device=device)
    for b_idx, ex in enumerate(batch):
        own_idx = POWER_TO_INDEX.get(ex["power"])
        if own_idx is not None:
            opp_mask[b_idx, own_idx] = 0.0

    if needs_cicero_board(model_version):
        states = torch.stack([ex["state_cicero"] for ex in batch]).to(device)
    else:
        states = torch.stack([ex["state"] for ex in batch]).to(device)

    if needs_bart_text(model_version):
        third = torch.stack([ex["text_bart"] for ex in batch]).to(device)
    else:
        third = torch.stack([ex["feedback"] for ex in batch]).to(device)

    return states, stances, third, targets, opp_mask


# ── Offline game iterator ─────────────────────────────────────────────────────

def iter_offline_game(
    path: str,
    bart_encoder: Optional[BartMessageEncoder] = None,
    cicero_board_encoder: Optional[CiceroBoardEncoder] = None,
    v5_feature_table: Optional[Dict] = None,
    skip_amr: bool = False,
    include_game: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Replay one annotated game; yield one SLExample per movement phase per
    human-controlled power.

    If `bart_encoder` is provided, adds `text_bart` (7, 2048) to each example.
    If `cicero_board_encoder` is provided, adds `state_cicero` (240,) to each example.
    Both are optional — omit when building cache for v1/v2_transformer.

    If `include_game` is True, each example also contains:
        "dipcc_game"   — the pydipcc.Game object at the current movement phase
                         (valid only until the next iteration; use immediately)
        "human_orders" — List[str] of ground-truth orders for this (phase, power)
    """
    with open(path) as f:
        g = json.load(f)

    game_id = os.path.basename(path)
    is_bot  = g.get("is_bot", {})
    human_powers = [p for p, bots in is_bot.items() if not bots.get(p, True)]
    if not human_powers:
        logger.warning("%s: no human-controlled powers found, skipping", game_id)
        return

    stance_history  = g.get("stance_history",  {})
    order_history   = g.get("order_history",   {})
    message_history = g.get("message_history", {})

    all_phases      = list(order_history.keys())
    movement_phases = [ph for ph in all_phases if ph.endswith("M")]

    dipcc_game        = Game()
    phase_history_log: List[Dict[str, Any]] = []

    for ph in all_phases:
        # Fast-forward dipcc through any intermediate phases (retreats/adjustments)
        # that are missing from order_history so it stays in sync with the JSON.
        while (dipcc_game.get_current_phase() != "COMPLETED" and
               dipcc_game.get_current_phase() != ph):
            skip_ph = dipcc_game.get_current_phase()
            for pw2, ords2 in order_history.get(skip_ph, {}).items():
                try:
                    dipcc_game.set_orders(pw2, ords2)
                except Exception:
                    pass
            dipcc_game.process()

        if dipcc_game.get_current_phase() == "COMPLETED":
            break

        is_movement = ph.endswith("M")

        if is_movement:
            move_idx  = movement_phases.index(ph)
            ph_msgs_raw = message_history.get(ph, [])

            for power in human_powers:
                if power not in stance_history.get(ph, {}):
                    continue

                alpha_cur_raw = stance_history[ph][power]
                alpha_cur  = {opp: stance_to_alpha(v) for opp, v in alpha_cur_raw.items()}

                if move_idx + 1 < len(movement_phases):
                    next_ph        = movement_phases[move_idx + 1]
                    alpha_next_raw = stance_history.get(next_ph, {}).get(power, alpha_cur_raw)
                else:
                    alpha_next_raw = alpha_cur_raw
                alpha_next = {opp: stance_to_alpha(v) for opp, v in alpha_next_raw.items()}

                # ── Hand-crafted board features (256) ──────────────────────────
                try:
                    board_features = extract_board_state_features(
                        dipcc_game, power, stance_row=alpha_cur
                    )
                except Exception as exc:
                    logger.warning("%s %s %s: board features failed: %s",
                                   game_id, ph, power, exc)
                    continue

                stances_t = torch.tensor(
                    [alpha_cur.get(p, 0.0) if p != power else 0.0 for p in POWERS],
                    dtype=torch.float32,
                )

                # ── Language feedback: skip entirely for v3/v4 which use BART text ──
                curr_msgs = [
                    {"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]}
                    for m in ph_msgs_raw
                    if isinstance(m, dict) and "sender" in m
                    and (m["sender"] == power or m["recipient"] == power)
                ]
                if bart_encoder is not None:
                    # v3/v4: no feedback; text_bart key added below
                    feedback_t = torch.zeros(63, dtype=torch.float32)
                elif skip_amr:
                    # v5_convokit_no_AMR: convokit only — drop the 63-dim AMR slot
                    if v5_feature_table is not None:
                        try:
                            v5_t = lookup_v5_feedback(
                                v5_feature_table, game_id, ph, power
                            ).view(-1)
                        except Exception as exc:
                            logger.warning("%s %s %s: lookup_v5_feedback failed: %s",
                                           game_id, ph, power, exc)
                            v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                    else:
                        v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                    feedback_t = v5_t                        # (266,)
                else:
                    try:
                        amr_t = build_language_feedback(
                            power, phase_history_log, curr_msgs
                        ).view(-1)
                    except Exception as exc:
                        logger.warning("%s %s %s: build_language_feedback failed: %s",
                                       game_id, ph, power, exc)
                        amr_t = torch.zeros(63, dtype=torch.float32)
                    if v5_feature_table is not None:
                        try:
                            v5_t = lookup_v5_feedback(
                                v5_feature_table, game_id, ph, power
                            ).view(-1)
                        except Exception as exc:
                            logger.warning("%s %s %s: lookup_v5_feedback failed: %s",
                                           game_id, ph, power, exc)
                            v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                        feedback_t = torch.cat([amr_t, v5_t])   # (329,)
                    else:
                        feedback_t = amr_t                       # (63,)

                # ── delta_alpha target ────────────────────────────────────────
                delta_alpha = torch.zeros(7, dtype=torch.float32)
                for opp, a_cur in alpha_cur.items():
                    if opp == power or opp not in POWER_TO_INDEX:
                        continue
                    a_nxt = alpha_next.get(opp, a_cur)
                    delta_alpha[POWER_TO_INDEX[opp]] = (
                        alpha_to_logit(a_nxt) - alpha_to_logit(a_cur)
                    )

                ex: Dict[str, Any] = {
                    "phase":       ph,
                    "power":       power,
                    "game_id":     game_id,
                    "state":       board_features.detach(),
                    "stances":     stances_t,
                    "feedback":    feedback_t.detach(),
                    "delta_alpha": delta_alpha,
                    "alpha_cur":   alpha_cur,
                    "alpha_next":  alpha_next,
                }

                # ── Optional: Cicero board encoding (240) ─────────────────────
                if cicero_board_encoder is not None:
                    try:
                        ex["state_cicero"] = cicero_board_encoder.encode(dipcc_game, power)
                    except Exception as exc:
                        logger.warning("%s %s %s: cicero board encode failed: %s",
                                       game_id, ph, power, exc)
                        ex["state_cicero"] = torch.zeros(240, dtype=torch.float32)

                # ── Optional: BART message embeddings (7, 2048) ───────────────
                if bart_encoder is not None:
                    all_ph_msgs = [
                        {"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]}
                        for m in ph_msgs_raw
                        if isinstance(m, dict) and "sender" in m
                    ]
                    try:
                        ex["text_bart"] = bart_encoder.encode_all_opponents(power, all_ph_msgs)
                    except Exception as exc:
                        logger.warning("%s %s %s: bart encode failed: %s",
                                       game_id, ph, power, exc)
                        ex["text_bart"] = torch.zeros(7, 2048, dtype=torch.float32)

                if include_game:
                    ex["dipcc_game"]   = dipcc_game
                    ex["human_orders"] = order_history.get(ph, {}).get(power, [])

                yield ex

        # ── Advance pydipcc ───────────────────────────────────────────────────
        for pw, ords in order_history.get(ph, {}).items():
            try:
                dipcc_game.set_orders(pw, ords)
            except Exception:
                pass
        dipcc_game.process()

        hist = dipcc_game.get_phase_history()
        if hist:
            pd = hist[-1]
            alpha_snap: Dict[str, float] = {}
            for hp in human_powers:
                for opp, v in stance_history.get(ph, {}).get(hp, {}).items():
                    alpha_snap[opp] = stance_to_alpha(v)
            phase_history_log.append({
                "name":     pd.name,
                "messages": [
                    {"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]}
                    for m in pd.messages.values()
                ],
                "orders": dict(pd.orders) if pd.orders else {},
                "state":  dict(pd.state)  if pd.state  else {},
                "alpha":  alpha_snap,
            })


# ── Dataset split ─────────────────────────────────────────────────────────────

def split_dataset(
    examples: List[Dict[str, Any]],
    val_frac:  float = 0.1,
    test_frac: float = 0.1,
    seed:      int   = 0,
) -> Tuple[List, List, List]:
    """Split by game_id to avoid leakage. Returns (train, valid, test)."""
    game_ids = list(dict.fromkeys(ex["game_id"] for ex in examples))
    rng = random.Random(seed)
    rng.shuffle(game_ids)

    n       = len(game_ids)
    n_test  = max(1, round(n * test_frac))
    n_val   = max(1, round(n * val_frac))
    test_ids  = set(game_ids[:n_test])
    valid_ids = set(game_ids[n_test : n_test + n_val])

    train = [ex for ex in examples if ex["game_id"] not in test_ids and ex["game_id"] not in valid_ids]
    valid = [ex for ex in examples if ex["game_id"] in valid_ids]
    test  = [ex for ex in examples if ex["game_id"] in test_ids]

    logger.info(
        "Split: %d train / %d valid / %d test  (%d / %d / %d games, seed=%d)",
        len(train), len(valid), len(test),
        len(game_ids) - n_test - n_val, n_val, n_test, seed,
    )
    return train, valid, test


# ── SL training loop ──────────────────────────────────────────────────────────

def _eval_loss(
    policy_net:    nn.Module,
    dataset:       List[Dict[str, Any]],
    model_version: str,
    batch_size:    int,
    device:        torch.device,
) -> float:
    policy_net.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            states, stances, third, targets, opp_mask = _make_batch(batch, model_version, device)
            mu, std = policy_net(states, stances, third)
            nll  = -Normal(mu, std).log_prob(targets)
            loss = (nll * opp_mask).sum(dim=-1).mean()
            total += loss.item()
            n     += 1
    policy_net.train()
    return total / max(n, 1)


def train_sl(
    policy_net:    nn.Module,
    dataset:       List[Dict[str, Any]],
    model_version: str   = "v1",
    num_epochs:    int   = 20,
    batch_size:    int   = 32,
    learning_rate: float = 1e-4,
    weight_decay:  float = 1e-3,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
    valid_dataset: Optional[List[Dict[str, Any]]] = None,
    test_dataset:  Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Train mu^hi via behaviour cloning on human stance-shift annotations.

    Loss: NLL of observed delta_alpha* under the policy Gaussian, masked to
    opponent slots only (own-power slot is always 0).

    Returns a dict with "epoch_losses", "val_losses", and optionally "test_loss".
    """
    if not dataset:
        raise ValueError("Empty SL dataset — check game_dir and only_changed_phases flag.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy_net = policy_net.to(device)
    optimizer  = optim.Adam(policy_net.parameters(), lr=learning_rate, weight_decay=weight_decay)

    logs: Dict[str, Any] = {"epoch_losses": [], "val_losses": []}

    for epoch in range(num_epochs):
        random.shuffle(dataset)
        epoch_losses = []

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            states, stances, third, targets, opp_mask = _make_batch(batch, model_version, device)

            mu, std = policy_net(states, stances, third)
            nll  = -Normal(mu, std).log_prob(targets)
            loss = (nll * opp_mask).sum(dim=-1).mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_train = sum(epoch_losses) / max(len(epoch_losses), 1)
        logs["epoch_losses"].append(avg_train)

        val_str = ""
        if valid_dataset:
            avg_val = _eval_loss(policy_net, valid_dataset, model_version, batch_size, device)
            logs["val_losses"].append(avg_val)
            val_str = f"  val_loss={avg_val:.4f}"

        logger.info(
            "[SL epoch %d/%d] train_loss=%.4f%s  batches=%d  examples=%d",
            epoch + 1, num_epochs, avg_train, val_str, len(epoch_losses), len(dataset),
        )

        if checkpoint_path:
            os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
            core = policy_net.module if isinstance(policy_net, nn.DataParallel) else policy_net
            torch.save(
                {
                    "policy_net":    core.state_dict(),
                    "model_version": model_version,
                    "epoch":         epoch,
                    "train_loss":    avg_train,
                    "val_loss":      logs["val_losses"][-1] if logs["val_losses"] else None,
                },
                checkpoint_path,
            )

    if test_dataset:
        test_loss = _eval_loss(policy_net, test_dataset, model_version, batch_size, device)
        logs["test_loss"] = test_loss
        logger.info("[SL] test_loss=%.4f  examples=%d", test_loss, len(test_dataset))

    return logs


# ── New-format game iterator (new_games_2/) ───────────────────────────────────

def iter_new_format_game(
    path: str,
    bart_encoder: Optional[BartMessageEncoder] = None,
    cicero_board_encoder: Optional[CiceroBoardEncoder] = None,
    v5_feature_table: Optional[Dict] = None,
    skip_amr: bool = False,
    include_game: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Replay one game from new_games_2/ format and yield SLExamples.

    Differences from the old format:
      - `g["phases"]` is a list; each entry has `name`, `orders`, `state`,
        `stance_vectors`, `messages` (and `logs`, `results`).
      - All 7 powers may have stance data (no `is_bot` field).
      - `stance_vectors[power][opp]` is a **logit-space** float (not 1–5 int).
        alpha = sigmoid(logit).
      - delta_alpha is computed as a raw logit-space difference
        (stance_next_logit - stance_cur_logit), matching the α → logit(α) target
        used during training.
    """
    with open(path) as f:
        g = json.load(f)

    game_id = g.get("id", os.path.basename(path))
    phases  = g.get("phases", [])
    if not phases:
        logger.warning("%s: no phases found, skipping", game_id)
        return

    # Collect only movement phases for next-phase delta lookup
    movement_phases = [p for p in phases if p["name"].endswith("M")]
    mv_names        = [p["name"] for p in movement_phases]

    dipcc_game: Game            = Game()
    phase_history_log: List[Dict] = []

    phases_by_name = {p["name"]: p for p in phases}

    for phase in phases:
        ph = phase["name"]

        while (dipcc_game.get_current_phase() != "COMPLETED" and
               dipcc_game.get_current_phase() != ph):
            skip_ph   = dipcc_game.get_current_phase()
            skip_data = phases_by_name.get(skip_ph, {})
            for pw2, ords2 in (skip_data.get("orders") or {}).items():
                try:
                    dipcc_game.set_orders(pw2, ords2)
                except Exception:
                    pass
            dipcc_game.process()

        if dipcc_game.get_current_phase() == "COMPLETED":
            break

        is_movement = ph.endswith("M")

        if is_movement:
            mv_idx         = mv_names.index(ph)
            stance_cur_all = phase.get("stance_vectors") or {}
            ph_msgs_raw    = phase.get("messages") or []

            if mv_idx + 1 < len(movement_phases):
                stance_next_all = movement_phases[mv_idx + 1].get("stance_vectors") or {}
            else:
                stance_next_all = stance_cur_all

            for power in POWERS:
                stance_cur_raw = stance_cur_all.get(power)
                if not stance_cur_raw:
                    continue

                # Convert logit-space values → probabilities for board/stances tensors
                alpha_cur = {
                    opp: _sigmoid(v)
                    for opp, v in stance_cur_raw.items()
                    if opp != power
                }

                stance_next_raw = stance_next_all.get(power, stance_cur_raw)
                alpha_next = {
                    opp: _sigmoid(v)
                    for opp, v in stance_next_raw.items()
                    if opp != power
                }

                # ── Hand-crafted board features (256) ─────────────────────────
                try:
                    board_features = extract_board_state_features(
                        dipcc_game, power, stance_row=alpha_cur
                    )
                except Exception as exc:
                    logger.warning("%s %s %s: board features failed: %s",
                                   game_id, ph, power, exc)
                    continue

                stances_t = torch.tensor(
                    [alpha_cur.get(p, 0.0) if p != power else 0.0 for p in POWERS],
                    dtype=torch.float32,
                )

                # ── Language feedback: skip entirely for v3/v4 which use BART text ──
                curr_msgs = []
                for m in ph_msgs_raw:
                    if not isinstance(m, dict):
                        continue
                    sender    = m.get("sender") or m.get("from")
                    recipient = m.get("recipient") or m.get("to")
                    message   = m.get("message") or m.get("body") or ""
                    if sender and recipient and (sender == power or recipient == power):
                        curr_msgs.append({"sender": sender, "recipient": recipient,
                                          "message": message})
                if bart_encoder is not None:
                    # v3/v4: no feedback; text_bart key added below
                    feedback_t = torch.zeros(63, dtype=torch.float32)
                elif skip_amr:
                    # v5_convokit_no_AMR: convokit only — drop the 63-dim AMR slot
                    if v5_feature_table is not None:
                        try:
                            v5_t = lookup_v5_feedback(
                                v5_feature_table, game_id, ph, power
                            ).view(-1)
                        except Exception as exc:
                            logger.warning("%s %s %s: lookup_v5_feedback failed: %s",
                                           game_id, ph, power, exc)
                            v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                    else:
                        v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                    feedback_t = v5_t                        # (266,)
                else:
                    try:
                        amr_t = build_language_feedback(
                            power, phase_history_log, curr_msgs
                        ).view(-1)
                    except Exception as exc:
                        logger.warning("%s %s %s: build_language_feedback failed: %s",
                                       game_id, ph, power, exc)
                        amr_t = torch.zeros(63, dtype=torch.float32)
                    if v5_feature_table is not None:
                        try:
                            v5_t = lookup_v5_feedback(
                                v5_feature_table, game_id, ph, power
                            ).view(-1)
                        except Exception as exc:
                            logger.warning("%s %s %s: lookup_v5_feedback failed: %s",
                                           game_id, ph, power, exc)
                            v5_t = torch.zeros(LANG_DIM_V5, dtype=torch.float32)
                        feedback_t = torch.cat([amr_t, v5_t])   # (329,)
                    else:
                        feedback_t = amr_t                       # (63,)

                # ── delta_alpha target (logit-space diff) ─────────────────────
                # New format stores values already in logit space, so the shift is
                # simply stance_next_logit - stance_cur_logit (no logit() call).
                delta_alpha = torch.zeros(7, dtype=torch.float32)
                for opp in POWERS:
                    if opp == power or opp not in POWER_TO_INDEX:
                        continue
                    cur_logit  = stance_cur_raw.get(opp, 0.0)
                    next_logit = stance_next_raw.get(opp, cur_logit)
                    delta_alpha[POWER_TO_INDEX[opp]] = next_logit - cur_logit

                ex: Dict[str, Any] = {
                    "phase":       ph,
                    "power":       power,
                    "game_id":     game_id,
                    "state":       board_features.detach(),
                    "stances":     stances_t,
                    "feedback":    feedback_t.detach(),
                    "delta_alpha": delta_alpha,
                    "alpha_cur":   alpha_cur,
                    "alpha_next":  alpha_next,
                }

                # ── Optional: Cicero board encoding (240) ─────────────────────
                if cicero_board_encoder is not None:
                    try:
                        ex["state_cicero"] = cicero_board_encoder.encode(dipcc_game, power)
                    except Exception as exc:
                        logger.warning("%s %s %s: cicero board encode failed: %s",
                                       game_id, ph, power, exc)
                        ex["state_cicero"] = torch.zeros(240, dtype=torch.float32)

                # ── Optional: BART message embeddings (7, 2048) ───────────────
                if bart_encoder is not None:
                    all_ph_msgs = []
                    for m in ph_msgs_raw:
                        if not isinstance(m, dict):
                            continue
                        sender    = m.get("sender") or m.get("from")
                        recipient = m.get("recipient") or m.get("to")
                        message   = m.get("message") or m.get("body") or ""
                        if sender and recipient:
                            all_ph_msgs.append({"sender": sender, "recipient": recipient,
                                                "message": message})
                    try:
                        ex["text_bart"] = bart_encoder.encode_all_opponents(power, all_ph_msgs)
                    except Exception as exc:
                        logger.warning("%s %s %s: bart encode failed: %s",
                                       game_id, ph, power, exc)
                        ex["text_bart"] = torch.zeros(7, 2048, dtype=torch.float32)

                if include_game:
                    ex["dipcc_game"]   = dipcc_game
                    ex["human_orders"] = (phase.get("orders") or {}).get(power, [])

                yield ex

        # ── Advance pydipcc ───────────────────────────────────────────────────
        for pw, ords in (phase.get("orders") or {}).items():
            try:
                dipcc_game.set_orders(pw, ords)
            except Exception:
                pass
        dipcc_game.process()

        hist = dipcc_game.get_phase_history()
        if hist:
            pd = hist[-1]
            phase_history_log.append({
                "name":     pd.name,
                "messages": [
                    {"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]}
                    for m in pd.messages.values()
                ],
                "orders": dict(pd.orders) if pd.orders else {},
                "state":  dict(pd.state)  if pd.state  else {},
                "alpha":  {},
            })


# ── μˡᵒ SFT: data collection ─────────────────────────────────────────────────

def iter_offline_game_for_lo(
    path: str,
    cicero_agent,
    lo_n_pool: int = 16,
) -> Iterator[Dict[str, Any]]:
    """
    Replay one annotated game and collect action pool data for μˡᵒ SFT.

    For each (movement_phase, human_power):
      - Calls Cicero's plausible-orders policy to get the top-(K-1) candidate actions
      - Always appends the human's actual action as the final pool entry if not
        already present, guaranteeing every phase yields a training example
      - human_idx always points to the human's action in the pool

    action_features[:, 0] = Cicero log-prob; slots 1-7 = 0 (matching RL exactly).
    The appended human action gets a near-zero Cicero log-prob (log 1e-6) when
    Cicero did not rank it in the top K, so BC pulls toward it while KL does not.
    Positions beyond the actual pool size are padded with -1e9 (softmax → ~0).
    """
    from fairdiplomacy.utils.game import game_from_view_of

    with open(path) as f:
        g = json.load(f)

    game_id      = os.path.basename(path)
    is_bot       = g.get("is_bot", {})
    human_powers = [p for p, bots in is_bot.items() if not bots.get(p, True)]
    if not human_powers:
        return

    stance_history = g.get("stance_history", {})
    order_history  = g.get("order_history",  {})
    all_phases     = list(order_history.keys())

    dipcc_game = Game()

    for ph in all_phases:
        while (dipcc_game.get_current_phase() != "COMPLETED" and
               dipcc_game.get_current_phase() != ph):
            skip_ph = dipcc_game.get_current_phase()
            for pw2, ords2 in order_history.get(skip_ph, {}).items():
                try:
                    dipcc_game.set_orders(pw2, ords2)
                except Exception:
                    pass
            dipcc_game.process()

        if dipcc_game.get_current_phase() == "COMPLETED":
            break

        if ph.endswith("M"):
            for power in human_powers:
                if power not in stance_history.get(ph, {}):
                    continue

                alpha_cur = {
                    opp: stance_to_alpha(v)
                    for opp, v in stance_history[ph][power].items()
                }
                stance_vec = torch.tensor(
                    [alpha_cur.get(p, 0.0) if p != power else 0.0 for p in POWERS],
                    dtype=torch.float32,
                )

                human_orders_list = order_history.get(ph, {}).get(power, [])
                if not human_orders_list:
                    continue
                human_orders = frozenset(human_orders_list)

                try:
                    pview     = game_from_view_of(dipcc_game, power)
                    _player   = Player(cicero_agent, power)
                    bp_policy = cicero_agent.get_plausible_orders_policy(
                        pview, agent_power=power, agent_state=_player.state
                    )
                    power_pol = bp_policy.get(power, {})
                except Exception as exc:
                    logger.warning("lo_sft %s %s %s: policy call failed: %s",
                                   game_id, ph, power, exc)
                    continue

                # Reserve one slot for the human's action; take top-(K-1) from Cicero
                pool = sorted(power_pol.items(), key=lambda kv: -kv[1])[:lo_n_pool - 1]

                # Check if human's action already appears in Cicero's pool
                human_idx = None
                for ki, (action_tuple, _) in enumerate(pool):
                    if frozenset(action_tuple) == human_orders:
                        human_idx = ki
                        break

                human_in_cicero_pool = human_idx is not None
                if not human_in_cicero_pool:
                    # Append human's action with a near-zero Cicero prob.
                    # BC still pulls toward it; KL assigns it negligible weight.
                    pool.append((tuple(sorted(human_orders_list)), 1e-6))
                    human_idx = len(pool) - 1

                # action_features[k, 0] = Cicero log-prob; all other slots = 0
                action_feats = torch.zeros(lo_n_pool, 8)
                for ki, (_, p) in enumerate(pool):
                    action_feats[ki, 0] = math.log(max(float(p), 1e-10))
                if len(pool) < lo_n_pool:
                    action_feats[len(pool):, 0] = -1e9   # padding → softmax ≈ 0

                pool_lines = "\n".join(
                    f"    [{ki}]{'*' if ki == human_idx else ' '} "
                    f"logit={action_feats[ki,0]:.3f}  {list(action_tuple)}"
                    for ki, (action_tuple, _) in enumerate(pool)
                )
                logger.info(
                    "lo_sft %s %s %s  pool=%d  human_in_pool=%s  human_idx=%d"
                    "  human_logit=%.3f\n%s",
                    game_id, ph, power, len(pool), human_in_cicero_pool,
                    human_idx, action_feats[human_idx, 0].item(), pool_lines,
                )

                yield {
                    "game_id":            game_id,
                    "phase":              ph,
                    "power":              power,
                    "stance_vector":      stance_vec,           # (7,)
                    "action_features":    action_feats,         # (lo_n_pool, 8)
                    "human_idx":          human_idx,            # int
                    "human_in_cicero_pool": human_in_cicero_pool,  # bool: diagnostic
                }

        # Advance game
        for pw, ords in order_history.get(ph, {}).items():
            try:
                dipcc_game.set_orders(pw, ords)
            except Exception:
                pass
        dipcc_game.process()


# ── μˡᵒ SFT: new-format game data collection ─────────────────────────────────

def iter_new_format_game_for_lo(
    path: str,
    cicero_agent,
    lo_n_pool: int = 16,
) -> Iterator[Dict[str, Any]]:
    """
    Like iter_offline_game_for_lo but reads new_games_2/ format.

    No is_bot filter — all powers with stance data are used as training examples.
    Observed orders from phase["orders"] serve as the target (human) action.
    Stances come from phase["stance_vectors"] in logit-space.
    """
    from fairdiplomacy.utils.game import game_from_view_of

    with open(path) as f:
        g = json.load(f)

    game_id = g.get("id", os.path.basename(path))
    phases  = g.get("phases", [])
    if not phases:
        return

    dipcc_game = Game()
    phases_by_name = {p["name"]: p for p in phases}

    for phase in phases:
        ph = phase["name"]

        while (dipcc_game.get_current_phase() != "COMPLETED" and
               dipcc_game.get_current_phase() != ph):
            skip_ph   = dipcc_game.get_current_phase()
            skip_data = phases_by_name.get(skip_ph, {})
            for pw2, ords2 in (skip_data.get("orders") or {}).items():
                try:
                    dipcc_game.set_orders(pw2, ords2)
                except Exception:
                    pass
            dipcc_game.process()

        if dipcc_game.get_current_phase() == "COMPLETED":
            break

        if ph.endswith("M"):
            stance_cur_all = phase.get("stance_vectors") or {}
            orders_all     = phase.get("orders") or {}

            for power in POWERS:
                stance_cur_raw = stance_cur_all.get(power)
                if not stance_cur_raw:
                    continue

                human_orders_list = orders_all.get(power, [])
                if not human_orders_list:
                    continue
                human_orders = frozenset(human_orders_list)

                alpha_cur = {
                    opp: _sigmoid(v)
                    for opp, v in stance_cur_raw.items()
                    if opp != power
                }
                stance_vec = torch.tensor(
                    [alpha_cur.get(p, 0.0) if p != power else 0.0 for p in POWERS],
                    dtype=torch.float32,
                )

                try:
                    pview     = game_from_view_of(dipcc_game, power)
                    _player   = Player(cicero_agent, power)
                    bp_policy = cicero_agent.get_plausible_orders_policy(
                        pview, agent_power=power, agent_state=_player.state
                    )
                    power_pol = bp_policy.get(power, {})
                except Exception as exc:
                    logger.warning("lo_sft_new %s %s %s: policy call failed: %s",
                                   game_id, ph, power, exc)
                    continue

                pool = sorted(power_pol.items(), key=lambda kv: -kv[1])[:lo_n_pool - 1]

                human_idx = None
                for ki, (action_tuple, _) in enumerate(pool):
                    if frozenset(action_tuple) == human_orders:
                        human_idx = ki
                        break

                human_in_cicero_pool = human_idx is not None
                if not human_in_cicero_pool:
                    pool.append((tuple(sorted(human_orders_list)), 1e-6))
                    human_idx = len(pool) - 1

                action_feats = torch.zeros(lo_n_pool, 8)
                for ki, (_, p) in enumerate(pool):
                    action_feats[ki, 0] = math.log(max(float(p), 1e-10))
                if len(pool) < lo_n_pool:
                    action_feats[len(pool):, 0] = -1e9

                pool_lines = "\n".join(
                    f"    [{ki}]{'*' if ki == human_idx else ' '} "
                    f"logit={action_feats[ki,0]:.3f}  {list(action_tuple)}"
                    for ki, (action_tuple, _) in enumerate(pool)
                )
                logger.info(
                    "lo_sft_new %s %s %s  pool=%d  human_in_pool=%s  human_idx=%d"
                    "  human_logit=%.3f\n%s",
                    game_id, ph, power, len(pool), human_in_cicero_pool,
                    human_idx, action_feats[human_idx, 0].item(), pool_lines,
                )

                yield {
                    "game_id":              game_id,
                    "phase":                ph,
                    "power":                power,
                    "stance_vector":        stance_vec,
                    "action_features":      action_feats,
                    "human_idx":            human_idx,
                    "human_in_cicero_pool": human_in_cicero_pool,
                }

        for pw, ords in (phase.get("orders") or {}).items():
            try:
                dipcc_game.set_orders(pw, ords)
            except Exception:
                pass
        dipcc_game.process()


# ── μˡᵒ SFT: loss and training loop ──────────────────────────────────────────

def _lo_sft_loss(
    lo_net:       nn.Module,
    stance_vecs:  torch.Tensor,   # (B, 7)
    action_feats: torch.Tensor,   # (B, N, 8)
    human_idxs:   torch.Tensor,   # (B,)  long
    kl_weight:    float = 0.5,
) -> torch.Tensor:
    """
    BC + KL-from-Cicero loss for μˡᵒ SFT.

    BC  : -log π_lo(a_human | stance, pool)   — imitate human choices
    KL  : KL(π_Cicero || π_lo)                — regularise toward Cicero
    """
    log_probs   = lo_net(stance_vecs, action_feats)                     # (B, N)
    bc_loss     = F.nll_loss(log_probs, human_idxs)

    cicero_lp   = action_feats[:, :, 0]                                 # (B, N)
    pi_cicero   = F.log_softmax(cicero_lp, dim=-1).exp()
    kl_loss     = -(pi_cicero * log_probs).sum(dim=-1).mean()

    return bc_loss + kl_weight * kl_loss


def train_sl_lo(
    lo_net:          nn.Module,
    dataset:         List[Dict[str, Any]],
    num_epochs:      int   = 20,
    batch_size:      int   = 64,
    learning_rate:   float = 1e-3,
    kl_weight:       float = 0.5,
    device:          Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
    valid_dataset:   Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    SFT training for μˡᵒ (LowerLevelPolicy) via behavioural-cloning + KL loss.

    Each example in `dataset` must have:
        stance_vector:    Tensor (7,)
        action_features:  Tensor (N, 8)  — Cicero log-probs in slot 0
        human_idx:        int            — pool index of human's action

    The checkpoint is saved with key "lo_reranker" so it can be loaded directly
    by Phase 3 RL training (run_bots_with_stance_training.py line ~1969).
    """
    if not dataset:
        raise ValueError("Empty μˡᵒ SFT dataset — check game_dir and cicero agent.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lo_net    = lo_net.to(device)
    optimizer = optim.Adam(lo_net.parameters(), lr=learning_rate)
    logs: Dict[str, Any] = {"epoch_losses": [], "val_losses": []}

    def _eval_lo(net: nn.Module, ds: List[Dict]) -> float:
        net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(ds), batch_size):
                b  = ds[i : i + batch_size]
                sv = torch.stack([x["stance_vector"]   for x in b]).to(device)
                af = torch.stack([x["action_features"] for x in b]).to(device)
                hi = torch.tensor([x["human_idx"] for x in b], dtype=torch.long, device=device)
                total += _lo_sft_loss(net, sv, af, hi, kl_weight).item()
                n     += 1
        net.train()
        return total / max(n, 1)

    for epoch in range(num_epochs):
        random.shuffle(dataset)
        epoch_losses = []

        for i in range(0, len(dataset), batch_size):
            b  = dataset[i : i + batch_size]
            sv = torch.stack([x["stance_vector"]   for x in b]).to(device)
            af = torch.stack([x["action_features"] for x in b]).to(device)
            hi = torch.tensor([x["human_idx"] for x in b], dtype=torch.long, device=device)

            loss = _lo_sft_loss(lo_net, sv, af, hi, kl_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lo_net.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(loss.item())

        avg_train = sum(epoch_losses) / max(len(epoch_losses), 1)
        logs["epoch_losses"].append(avg_train)

        val_str = ""
        if valid_dataset:
            avg_val = _eval_lo(lo_net, valid_dataset)
            logs["val_losses"].append(avg_val)
            val_str = f"  val_loss={avg_val:.4f}"

        logger.info(
            "[lo-SL epoch %d/%d] train_loss=%.4f%s  n=%d",
            epoch + 1, num_epochs, avg_train, val_str, len(dataset),
        )

        if checkpoint_path:
            os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
            core = lo_net.module if isinstance(lo_net, nn.DataParallel) else lo_net
            torch.save(
                {
                    "lo_reranker": core.state_dict(),
                    "epoch":       epoch,
                    "train_loss":  avg_train,
                    "val_loss":    logs["val_losses"][-1] if logs["val_losses"] else None,
                },
                checkpoint_path,
            )
            logger.info("[lo-SL] checkpoint saved → %s", checkpoint_path)

    return logs


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="SL pre-training for mu^hi from annotated games")
    parser.add_argument("--game_dir",  default=None,
                        help="Directory of old-format annotated games. Omit to use only --new_game_dir.")
    parser.add_argument("--out_dir",   default="fairdiplomacy_external/out/stance_train",
                        help="Root output dir; checkpoint saved to <out_dir>/SL/<model_version>/sl_policy.pt")
    parser.add_argument("--model_version", default="v1",
                        choices=["v1", "v2_mlp", "v2_transformer", "v3_text", "v4_cicero_text",
                                 "v5_convokit", "v5_convokit_no_AMR"],
                        help="Policy network variant to train")
    parser.add_argument("--num_epochs",  type=int,   default=30)
    parser.add_argument("--batch_size",  type=int,   default=32)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--weight_decay",type=float, default=1e-3,
                        help="Adam weight decay (L2 regularisation)")
    parser.add_argument("--dropout",     type=float, default=0.3,
                        help="Dropout rate in policy net (0 = disabled)")
    parser.add_argument("--val_frac",    type=float, default=0.2)
    parser.add_argument("--test_frac",   type=float, default=0.2)
    parser.add_argument("--seed",        type=int,   default=12)
    parser.add_argument("--all_phases",  action="store_true",
                        help="Train on all phases, not just stance-changed ones")
    parser.add_argument("--v5_pipeline_path", default=None,
                        help="Path to a saved ConvokitPipeline (.pkl).  "
                             "If not supplied for v5_convokit, the pipeline is built from scratch.")
    parser.add_argument("--v5_table_path", default=None,
                        help="Path to a saved v5 feature table (.pkl).  "
                             "If not supplied for v5_convokit, the pipeline is built from scratch.")
    # ── μˡᵒ SFT flags ─────────────────────────────────────────────────────────
    parser.add_argument("--no_train_hi", dest="train_hi", action="store_false",
                        help="Skip μʰⁱ training; run μˡᵒ-only (requires --train_lo).")
    parser.set_defaults(train_hi=True)
    parser.add_argument("--train_lo", action="store_true",
                        help="Also run SFT for μˡᵒ (LowerLevelPolicy) via BC + KL loss")
    parser.add_argument("--lo_n_pool",    type=int,   default=16,
                        help="Pool size K: top-K Cicero actions used for μˡᵒ examples")
    parser.add_argument("--lo_epochs",    type=int,   default=20,
                        help="Training epochs for μˡᵒ SFT")
    parser.add_argument("--lo_batch",     type=int,   default=64,
                        help="Batch size for μˡᵒ SFT")
    parser.add_argument("--lo_lr",        type=float, default=1e-3,
                        help="Learning rate for μˡᵒ SFT optimizer")
    parser.add_argument("--lo_kl_weight", type=float, default=0.5,
                        help="KL regularisation weight (KL(Cicero||μˡᵒ)) in μˡᵒ SFT loss")
    # ── new_games_2/ format ────────────────────────────────────────────────────
    parser.add_argument("--new_game_dir", default=None,
                        help="Directory containing new-format games (new_games_2/all_games/). "
                             "Examples are merged with --game_dir examples before training.")
    parser.add_argument("--new_game_limit", type=int, default=100,
                        help="Max number of new-format game files to load (default 100)")
    parser.add_argument("--new_chunk_size", type=int, default=5,
                        help="Number of new-format games to cache+train on per chunk (default 5)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mv     = args.model_version

    # ── Derive paths (needed by both μʰⁱ and μˡᵒ blocks) ────────────────────
    paths = sorted(glob.glob(os.path.join(args.game_dir, "*.json"))) if args.game_dir else []
    if paths:
        logger.info("Found %d old-format game files in %s", len(paths), args.game_dir)

    new_paths: List[str] = []
    if args.new_game_dir:
        new_paths = sorted(glob.glob(os.path.join(args.new_game_dir, "*.json")),
                           key=_game_sort_key)
        new_paths = new_paths[: args.new_game_limit]
        logger.info("[new_games] %d files in %s (limit=%d, chunk=%d)",
                    len(new_paths), args.new_game_dir, args.new_game_limit, args.new_chunk_size)

    ckpt_dir       = os.path.join(args.out_dir, "SL", mv)
    ckpt_path      = os.path.join(ckpt_dir, "sl_policy.pt")
    game_cache_dir = os.path.join(ckpt_dir, "game_cache")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(game_cache_dir, exist_ok=True)
    logger.info("[paths] checkpoint → %s", ckpt_path)

    # ── Optionally load heavy models for cache-building ─────────────────────────
    bart_encoder:         Optional[BartMessageEncoder]  = None
    cicero_board_encoder: Optional[CiceroBoardEncoder]  = None
    _nopress_agent = None   # kept alive so μˡᵒ can reuse it without double-loading

    if args.train_hi and needs_bart_text(mv):
        logger.info("[init] Loading Cicero press agent for BART encoder...")
        from run_bots_with_stance_training import load_cicero
        _press_agent = load_cicero()
        bart_encoder = BartMessageEncoder.from_cicero_agent(_press_agent)
        logger.info("[init] BART encoder ready (embedding_size=2048)")

    if args.train_hi and needs_cicero_board(mv):
        logger.info("[init] Loading Cicero no-press agent for board encoder...")
        from run_bots_with_stance_training import load_nopress_cicero
        _nopress_agent = load_nopress_cicero()
        cicero_board_encoder = CiceroBoardEncoder.from_cicero_agent(_nopress_agent)
        logger.info("[init] Cicero board encoder ready (dim=%d)", cicero_board_encoder.dim)

    # ── v5: build or load convokit feature table ──────────────────────────────
    v5_feature_table: Optional[Dict] = None
    if args.train_hi and needs_v5_convokit(mv):
        _all_paths  = sorted(glob.glob(os.path.join(args.game_dir, "*.json"))) if args.game_dir else []
        if args.new_game_dir:
            # Cap corpus at V5_CORPUS_LIMIT games to avoid OOM (40k games killed RAM)
            _V5_CORPUS_LIMIT = args.new_game_limit or 100  # keep corpus same size as training set to avoid OOM in TextParser
            _new_paths_all  = sorted(glob.glob(os.path.join(args.new_game_dir, "*.json")),
                                     key=_game_sort_key)
            _new_paths = _new_paths_all[:_V5_CORPUS_LIMIT]
            _all_paths = _all_paths + _new_paths
            logger.info("[v5] corpus: %d old-format + %d new-format (capped from %d) = %d total",
                        len(_all_paths) - len(_new_paths), len(_new_paths),
                        len(_new_paths_all), len(_all_paths))
        _v5_ckpt_dir = os.path.join(args.out_dir, "SL", mv)
        os.makedirs(_v5_ckpt_dir, exist_ok=True)
        _default_pipeline_path = os.path.join(_v5_ckpt_dir, "v5_pipeline.pkl")
        _default_table_path    = os.path.join(_v5_ckpt_dir, "v5_feature_table.pkl")
        _pipeline_path = args.v5_pipeline_path or _default_pipeline_path
        _table_path    = args.v5_table_path    or _default_table_path

        if os.path.exists(_table_path) and os.path.exists(_pipeline_path):
            logger.info("[v5] Loading pre-built feature table from %s", _table_path)
            v5_feature_table = load_feature_table(_table_path)
        else:
            logger.info("[v5] Building convokit feature table from %d games …", len(_all_paths))
            _, v5_feature_table = build_v5_cache_for_all_games(
                game_paths         = _all_paths,
                pipeline_save_path = _pipeline_path,
                table_save_path    = _table_path,
            )
        logger.info("[v5] Feature table ready (%d entries)", len(v5_feature_table))

    # ── μʰⁱ: old-format game cache + training ────────────────────────────────
    all_examples: List[dict] = []
    for game_idx, path in enumerate(paths if args.train_hi else []):
        game_id         = os.path.basename(path)
        game_cache_path = os.path.join(game_cache_dir, f"game_{game_idx}.pt")

        if os.path.exists(game_cache_path):
            logger.info("[%d/%d] %s: loading cache", game_idx + 1, len(paths), game_id)
            examples = torch.load(game_cache_path)
            # Validate cached feature dimensions; stale caches from old code may have
            # wrong state_cicero (256-dim hand-crafted instead of 240-dim Cicero board)
            # or missing text_bart.  Delete and rebuild if anything is wrong.
            stale = False
            if examples and needs_cicero_board(mv):
                sc = examples[0].get("state_cicero")
                expected_dim = cicero_board_encoder.dim
                if sc is None or sc.shape[0] != expected_dim:
                    stale = True
                    logger.warning("[%d/%d] %s: stale cache — state_cicero shape %s, expected (%d,) — rebuilding",
                                   game_idx + 1, len(paths), game_id,
                                   tuple(sc.shape) if sc is not None else "missing", expected_dim)
                elif sc.abs().max().item() < 1e-6:
                    # All-zero board encoding signals a silent half_precision dtype failure
                    # during a previous cache build; treat as stale and rebuild.
                    stale = True
                    logger.warning("[%d/%d] %s: stale cache — state_cicero is all-zeros (half_precision bug?) — rebuilding",
                                   game_idx + 1, len(paths), game_id)
            if examples and needs_bart_text(mv):
                tb = examples[0].get("text_bart")
                if tb is None or tb.shape != (7, BART_DIM):
                    stale = True
                    logger.warning("[%d/%d] %s: stale cache — text_bart shape %s, expected (7,%d) — rebuilding",
                                   game_idx + 1, len(paths), game_id,
                                   tuple(tb.shape) if tb is not None else "missing", BART_DIM)
            if examples and needs_v5_convokit(mv):
                fb = examples[0].get("feedback")
                if fb is None or fb.shape[0] != LANG_DIM_V5:
                    stale = True
                    logger.warning("[%d/%d] %s: stale cache — feedback shape %s, expected (%d,) — rebuilding",
                                   game_idx + 1, len(paths), game_id,
                                   tuple(fb.shape) if fb is not None else "missing", LANG_DIM_V5)
            if stale:
                os.remove(game_cache_path)
                examples = None  # fall through to rebuild
        else:
            examples = None

        if examples is None:
            examples = []
            try:
                for ex in iter_offline_game(
                    path,
                    bart_encoder=bart_encoder,
                    cicero_board_encoder=cicero_board_encoder,
                    v5_feature_table=v5_feature_table if needs_v5_convokit(mv) else None,
                    skip_amr=not needs_amr(mv),
                ):
                    examples.append(ex)
            except Exception as exc:
                logger.warning("[%d/%d] Skipping %s: %s", game_idx + 1, len(paths), game_id, exc)
                continue

            if not args.all_phases:
                examples = [ex for ex in examples if ex["delta_alpha"].abs().max().item() > 1e-4]

            torch.save(examples, game_cache_path)
            logger.info("[%d/%d] %s: cached %d examples → %s",
                        game_idx + 1, len(paths), game_id, len(examples), game_cache_path)

        all_examples.extend(examples)

    # Capture board_dim; defer freeing heavy models until after new-format game caches are built
    board_dim = cicero_board_encoder.dim if cicero_board_encoder is not None else CICERO_BOARD_DIM

    if args.train_hi:
        # ── Build policy net ──────────────────────────────────────────────────
        policy_net = build_policy_net(mv, hidden_dim=256, dropout=args.dropout,
                                      cicero_board_dim=board_dim).to(device)

        # Resume from existing checkpoint if present
        if os.path.exists(ckpt_path):
            try:
                _ckpt = torch.load(ckpt_path, map_location=device)
                _core = policy_net.module if isinstance(policy_net, nn.DataParallel) else policy_net
                _core.load_state_dict(_ckpt["policy_net"])
                logger.info("[init] Resumed weights from %s (epoch %s)",
                            ckpt_path, _ckpt.get("epoch", "?"))
            except Exception as _exc:
                logger.warning("[init] Could not load checkpoint: %s — training from scratch", _exc)

        # ── Train on old-format games (if any) ───────────────────────────────
        if all_examples:
            logger.info("[SL] %d old-format examples; running train_sl", len(all_examples))
            train_data, valid_data, test_data = split_dataset(
                all_examples, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed,
            )
            logs = train_sl(
                policy_net,
                train_data,
                model_version=mv,
                num_epochs=args.num_epochs,
                batch_size=args.batch_size,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                device=device,
                checkpoint_path=ckpt_path,
                valid_dataset=valid_data,
                test_dataset=test_data,
            )
            final_train = logs["epoch_losses"][-1]
            final_val   = logs["val_losses"][-1] if logs["val_losses"] else float("nan")
            final_test  = logs.get("test_loss",  float("nan"))
            print(f"[old-games] SL done  model={mv}  seed={args.seed}")
            print(f"  train_loss={final_train:.4f}  val_loss={final_val:.4f}  test_loss={final_test:.4f}")
            print(f"  Checkpoint: {ckpt_path}")
        else:
            logger.info("[SL] No old-format examples — skipping old-game train_sl")

    # ── New-format games: incremental chunk training ──────────────────────────
    if args.train_hi and new_paths:

        new_cache_dir = os.path.join(ckpt_dir, "new_game_cache")
        os.makedirs(new_cache_dir, exist_ok=True)

        progress_path = os.path.join(new_cache_dir, "progress.json")
        if os.path.exists(progress_path):
            with open(progress_path) as _pf:
                progress = json.load(_pf)
            logger.info("[new_games] resuming: %d/%d games already done",
                        progress["next_game_idx"], len(new_paths))
        else:
            progress = {"next_game_idx": 0, "trained_game_ids": []}

        start_idx  = progress["next_game_idx"]
        chunk_buf: List[Dict] = []
        chunk_ids: List[str]  = []

        for ng_idx in range(start_idx, len(new_paths)):
            ng_path       = new_paths[ng_idx]
            ng_id         = os.path.basename(ng_path)
            ng_cache_path = os.path.join(new_cache_dir, f"new_game_{ng_idx}.pt")

            # ── Load from cache or compute ────────────────────────────────────
            if os.path.exists(ng_cache_path):
                ng_exs = torch.load(ng_cache_path)
                logger.info("[new_games %d/%d] %s: loaded cache (%d examples)",
                            ng_idx + 1, len(new_paths), ng_id, len(ng_exs))
            else:
                ng_exs = []
                try:
                    for ex in iter_new_format_game(
                        ng_path,
                        bart_encoder=bart_encoder if needs_bart_text(mv) else None,
                        cicero_board_encoder=cicero_board_encoder if needs_cicero_board(mv) else None,
                        v5_feature_table=v5_feature_table if needs_v5_convokit(mv) else None,
                        skip_amr=not needs_amr(mv),
                    ):
                        ng_exs.append(ex)
                    if not args.all_phases:
                        ng_exs = [ex for ex in ng_exs
                                  if ex["delta_alpha"].abs().max().item() > 1e-4]
                except Exception as exc:
                    logger.warning("[new_games %d/%d] skipping %s: %s",
                                   ng_idx + 1, len(new_paths), ng_id, exc)
                torch.save(ng_exs, ng_cache_path)
                logger.info("[new_games %d/%d] %s: cached %d examples → %s",
                            ng_idx + 1, len(new_paths), ng_id, len(ng_exs), ng_cache_path)

            chunk_buf.extend(ng_exs)
            chunk_ids.append(ng_id)

            is_last_game  = (ng_idx == len(new_paths) - 1)
            chunk_full    = (len(chunk_ids) >= args.new_chunk_size)

            if chunk_full or is_last_game:
                # ── Train on this chunk ───────────────────────────────────────
                if chunk_buf:
                    logger.info(
                        "[new_games] training chunk (games %d–%d, %d games, %d examples)…",
                        ng_idx - len(chunk_ids) + 2, ng_idx + 1,
                        len(chunk_ids), len(chunk_buf),
                    )
                    train_sl(
                        policy_net, chunk_buf,
                        model_version=mv,
                        num_epochs=args.num_epochs,
                        batch_size=args.batch_size,
                        learning_rate=args.lr,
                        weight_decay=args.weight_decay,
                        device=device,
                        checkpoint_path=ckpt_path,
                    )
                else:
                    logger.info("[new_games] chunk games %d–%d had no examples, skipping train",
                                ng_idx - len(chunk_ids) + 2, ng_idx + 1)

                # ── Save progress ─────────────────────────────────────────────
                progress["next_game_idx"]   = ng_idx + 1
                progress["trained_game_ids"].extend(chunk_ids)
                with open(progress_path, "w") as _pf:
                    json.dump(progress, _pf, indent=2)
                logger.info(
                    "[new_games] progress saved: %d/%d games done → %s",
                    ng_idx + 1, len(new_paths), progress_path,
                )

                chunk_buf = []
                chunk_ids = []

        logger.info(
            "[new_games] incremental training complete: %d/%d games",
            min(progress["next_game_idx"], len(new_paths)), len(new_paths),
        )
        print(f"[new_games] done. Checkpoint: {ckpt_path}")

    # Free heavy encoder models now that all game caches are built
    bart_encoder         = None
    cicero_board_encoder = None

    # ── μˡᵒ SFT (optional, --train_lo) ──────────────────────────────────────
    if args.train_lo:
        if _nopress_agent is not None:
            # Reuse the agent already loaded for board encoding — avoids double-loading the
            # base_strategy_model singleton which would raise an AssertionError.
            _lo_cicero = _nopress_agent
            logger.info("[lo-SFT] Reusing Cicero no-press agent loaded for board encoder")
        else:
            logger.info("[lo-SFT] Loading Cicero no-press agent for action pool collection...")
            from run_bots_with_stance_training import load_nopress_cicero as _load_np
            _lo_cicero = _load_np()
            logger.info("[lo-SFT] Cicero agent ready")

        lo_ckpt_dir  = os.path.join(args.out_dir, "SL", "lo")
        lo_ckpt_path = os.path.join(lo_ckpt_dir, "lo_policy.pt")
        lo_cache_dir = os.path.join(lo_ckpt_dir, "lo_cache")
        os.makedirs(lo_ckpt_dir,  exist_ok=True)
        os.makedirs(lo_cache_dir, exist_ok=True)
        logger.info("[lo-SFT] checkpoint → %s", lo_ckpt_path)

        def _resize_pool(exs: List[Dict], n: int) -> List[Dict]:
            """Truncate or pad action_features to pool size n, preserving human_idx."""
            out = []
            for ex in exs:
                af = ex["action_features"]   # (K, 8)
                hi = ex["human_idx"]
                k  = af.shape[0]
                if k == n:
                    out.append(ex)
                elif k > n:
                    # Keep top-(n-1) Cicero actions + human's action in the last slot.
                    if hi < n - 1:
                        af2 = af[:n].clone()
                        hi2 = hi
                    else:
                        # Human action is outside top-(n-1); move it into slot n-1.
                        af2 = af[:n].clone()
                        af2[n - 1] = af[hi]
                        hi2 = n - 1
                    out.append({**ex, "action_features": af2, "human_idx": hi2})
                else:  # k < n — pad with -1e9 (softmax → ~0)
                    pad = torch.full((n - k, af.shape[1]), -1e9)
                    out.append({**ex, "action_features": torch.cat([af, pad], dim=0)})
            return out

        def _load_or_resize(cache_path: str, n: int, cache_dir: str,
                            prefix: str, idx: int) -> Optional[List[Dict]]:
            """Load exact-size cache, or find a larger-pool cache and downsize it."""
            if os.path.exists(cache_path):
                return torch.load(cache_path)
            # Collect candidate cache files: new-style _pN.pt and legacy (no suffix).
            import glob
            candidates: List[tuple] = []  # (cached_n, path)
            for alt in glob.glob(os.path.join(cache_dir, f"{prefix}_{idx}_p*.pt")):
                try:
                    candidates.append((int(alt.rsplit("_p", 1)[1][:-3]), alt))
                except ValueError:
                    pass
            legacy = os.path.join(cache_dir, f"{prefix}_{idx}.pt")
            if os.path.exists(legacy):
                candidates.append((None, legacy))   # size unknown until loaded
            for cached_n, alt in sorted(candidates, key=lambda t: t[0] or 0):
                raw = torch.load(alt)
                if not raw:
                    continue
                actual_n = raw[0]["action_features"].shape[0]
                if actual_n > n:
                    lo_exs = _resize_pool(raw, n)
                    torch.save(lo_exs, cache_path)
                    logger.info("  [lo-SFT] resized pool %d→%d from %s",
                                actual_n, n, os.path.basename(alt))
                    return lo_exs
            return None

        # Collect or load per-game action-pool data (cached per game file)
        lo_all: List[Dict] = []

        # Old-format games
        for game_idx, path in enumerate(paths):
            lo_cache_path = os.path.join(lo_cache_dir, f"old_{game_idx}_p{args.lo_n_pool}.pt")
            lo_exs = _load_or_resize(lo_cache_path, args.lo_n_pool, lo_cache_dir, "old", game_idx)
            if lo_exs is not None:
                logger.info("[lo-SFT old %d/%d] loaded %d cached examples",
                            game_idx + 1, len(paths), len(lo_exs))
            else:
                lo_exs = []
                try:
                    for lo_ex in iter_offline_game_for_lo(path, _lo_cicero, args.lo_n_pool):
                        lo_exs.append(lo_ex)
                except Exception as exc:
                    logger.warning("[lo-SFT old %d/%d] skipping %s: %s",
                                   game_idx + 1, len(paths), os.path.basename(path), exc)
                    continue
                torch.save(lo_exs, lo_cache_path)
                logger.info("[lo-SFT old %d/%d] %s: cached %d examples",
                            game_idx + 1, len(paths), os.path.basename(path), len(lo_exs))
            lo_all.extend(lo_exs)

        # New-format games (same limited set used for μʰⁱ training)
        _lo_new_paths = new_paths if args.new_game_dir else []
        for game_idx, path in enumerate(_lo_new_paths):
            lo_cache_path = os.path.join(lo_cache_dir, f"new_{game_idx}_p{args.lo_n_pool}.pt")
            lo_exs = _load_or_resize(lo_cache_path, args.lo_n_pool, lo_cache_dir, "new", game_idx)
            if lo_exs is not None:
                logger.info("[lo-SFT new %d/%d] loaded %d cached examples",
                            game_idx + 1, len(_lo_new_paths), len(lo_exs))
            else:
                lo_exs = []
                try:
                    for lo_ex in iter_new_format_game_for_lo(path, _lo_cicero, args.lo_n_pool):
                        lo_exs.append(lo_ex)
                except Exception as exc:
                    logger.warning("[lo-SFT new %d/%d] skipping %s: %s",
                                   game_idx + 1, len(_lo_new_paths), os.path.basename(path), exc)
                    continue
                torch.save(lo_exs, lo_cache_path)
                logger.info("[lo-SFT new %d/%d] %s: cached %d examples",
                            game_idx + 1, len(_lo_new_paths), os.path.basename(path), len(lo_exs))
            lo_all.extend(lo_exs)

        _lo_cicero = None   # free GPU memory before training
        logger.info("[lo-SFT] total examples: %d old + new  (pool_size=%d)",
                    len(lo_all), args.lo_n_pool)

        # Split by game_id (same split as μʰⁱ for comparability)
        lo_train, lo_valid, _ = split_dataset(
            lo_all, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
        )

        # Instantiate μˡᵒ with the same hyperparameters used in Phase 3 RL
        lo_net = LowerLevelPolicy(stance_dim=7, action_feature_dim=8, hidden_dim=64).to(device)

        lo_logs = train_sl_lo(
            lo_net,
            lo_train,
            num_epochs=args.lo_epochs,
            batch_size=args.lo_batch,
            learning_rate=args.lo_lr,
            kl_weight=args.lo_kl_weight,
            device=device,
            checkpoint_path=lo_ckpt_path,
            valid_dataset=lo_valid if lo_valid else None,
        )

        lo_final_train = lo_logs["epoch_losses"][-1]
        lo_final_val   = lo_logs["val_losses"][-1] if lo_logs["val_losses"] else float("nan")
        print(f"\nμˡᵒ SFT training complete  kl_weight={args.lo_kl_weight}")
        print(f"  final train_loss = {lo_final_train:.4f}")
        print(f"  final val_loss   = {lo_final_val:.4f}")
        print(f"  Checkpoint: {lo_ckpt_path}")
        print(f"  Load into Phase 3 RL via: ckpt['lo_reranker'] in run_phase3_train.py")
