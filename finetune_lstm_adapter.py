#!/usr/bin/env python3
"""
finetune_lstm_adapter.py — SL fine-tuning of StanceLSTMAdapter.

Trains a lightweight stance adapter (~300 params) on offline
(game, phase, power, stance, human_orders) tuples.
Cicero's LSTM decoder stays completely frozen.

Training signal: teacher-forced cross-entropy — at each decode step s,
the adapter adjusts Cicero's logits and is penalised for not assigning
the highest probability to the human's order at that step.

Usage (run inside apptainer container):
    python fairdiplomacy_external/finetune_lstm_adapter.py \
        --game_dir /path/to/annotated_games \
        --split train \
        --out_path fairdiplomacy_external/out/stance_train/lstm_adapter.pt \
        --n_epochs 10 \
        --lr 1e-3

Then pass --lstm_adapter_path to run_phase3_train.py or eval_sl_models.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

sys.path.insert(0, "fairdiplomacy_external")

from run_bots_with_SL_training import stance_to_alpha as _s2a, iter_new_format_game
from run_bots_with_stance_training import (
    POWERS, POWER_TO_INDEX, _make_cicero_batch, _decode_idxs_to_order_list,
)
from stance_policy_nets import StanceLSTMAdapter, ConstrainedDecoder
from cicero_lora import (
    apply_tuning, apply_decoder_tuning, apply_full_tuning,
    POWERS_ORDER as _LORA_POWERS,
)

logger = logging.getLogger("finetune_lstm")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

try:
    from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY, ORDER_VOCABULARY_TO_IDX
except ImportError:
    ORDER_VOCABULARY = []
    ORDER_VOCABULARY_TO_IDX = {}

# Diagnostic counters reset each epoch.
import collections as _collections
_diag: dict = _collections.defaultdict(int)


# ---------------------------------------------------------------------------
# Game file helpers
# ---------------------------------------------------------------------------

def _game_sort_key(p: str) -> str:
    return os.path.basename(p)


def load_game_paths(game_dir: str, split: str, n_games: Optional[int]) -> List[str]:
    split_file = os.path.join(game_dir, f"{split}.txt")
    if os.path.exists(split_file):
        with open(split_file) as f:
            ids = [l.strip() for l in f if l.strip()]
        paths = [os.path.join(game_dir, gid)
                 for gid in ids if os.path.exists(os.path.join(game_dir, gid))]
    else:
        paths = sorted(glob.glob(os.path.join(game_dir, "*.json")), key=_game_sort_key)
    if n_games:
        paths = paths[:n_games]
    logger.info("Loaded %d game paths (%s split)", len(paths), split)
    return paths


# ---------------------------------------------------------------------------
# One training step: teacher-forced cross-entropy over LSTM decode steps
# ---------------------------------------------------------------------------

def adapter_loss_for_triple(
    adapter:       StanceLSTMAdapter,
    wrapper,                               # frozen BaseStrategyModelWrapper
    dipcc_game,                            # dipcc Game at the current phase
    power:         str,
    stance_goals:  Dict[str, float],       # {opp: alpha} from mu^hi / ground truth
    human_orders:  List[str],              # ground-truth orders for this power
    device:        torch.device,
    use_press:     bool = True,
) -> Optional[torch.Tensor]:
    """
    Run Cicero's LSTM step by step with teacher forcing on human orders.
    At each step:
      1. Apply adapter logit adjustment.
      2. Find the human order's local index in the candidate set.
      3. Compute cross-entropy loss.

    Returns mean loss over decode steps, or None if no valid steps found.
    """
    from fairdiplomacy.utils.game import game_from_view_of

    pov         = game_from_view_of(dipcc_game, power)
    our_idx     = POWER_TO_INDEX[power]
    loc_power   = ConstrainedDecoder._build_loc_power(pov)

    # Map human order strings → global vocab indices
    human_global = {ORDER_VOCABULARY_TO_IDX.get(o): o for o in human_orders
                    if ORDER_VOCABULARY_TO_IDX.get(o) is not None}

    try:
        batch = _make_cicero_batch(wrapper, pov, has_press=use_press, agent_power=power)
    except Exception as e:
        logger.debug("[ft] batch build failed for %s: %s", power, e)
        return None

    # Initial forward (no teacher forcing) → logits for step 0
    with torch.no_grad():
        model_out  = wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)
    logits_all = model_out[2]

    is_all = logits_all.dim() == 4
    france_logits = logits_all[:, our_idx]    if is_all else logits_all    # [1, S, C]
    _, S_d, C_d   = france_logits.shape

    all_cand = batch["x_possible_actions"]
    france_cands = (
        all_cand[:, our_idx, :S_d, :C_d] if is_all
        else all_cand[:, :S_d, :C_d]
    )  # [1, S, C]

    NO_ORDER_ID = -2
    tf_orders = (
        torch.full((1, 7, S_d), NO_ORDER_ID, dtype=torch.long, device=device) if is_all
        else torch.full((1, S_d), NO_ORDER_ID, dtype=torch.long, device=device)
    )

    step_losses: List[torch.Tensor] = []
    current_logits = france_logits

    for step in range(S_d):
        logits_step = current_logits[0, step].float()  # [C]
        cands_step  = france_cands[0, step]             # [C] on device

        valid_mask = (cands_step >= 0)
        if not valid_mask.any():
            break

        # Find human order at this step
        human_local_idx: Optional[int] = None
        for k in range(C_d):
            gidx = int(cands_step[k].item())
            if gidx in human_global:
                human_local_idx = k
                break

        if human_local_idx is None:
            # Human order not in candidates — teacher-force Cicero's top-1, skip loss
            chosen_global = int(cands_step[logits_step.argmax()].item())
        else:
            chosen_global = int(cands_step[human_local_idx].item())

        # Apply adapter (differentiable path through adapter.net)
        adj_logits = adapter.adjust_step_logits(
            logits_step.unsqueeze(0),
            cands_step.cpu().unsqueeze(0),
            stance_goals, power, loc_power,
        )[0]  # [C]

        if human_local_idx is not None:
            masked = adj_logits.masked_fill(~valid_mask.to(adj_logits.device), -1e9)
            loss   = F.cross_entropy(
                masked.unsqueeze(0),
                torch.tensor([human_local_idx], device=adj_logits.device),
            )
            step_losses.append(loss)

        # Teacher-force chosen order for next step
        if chosen_global >= 0:
            if is_all:
                tf_orders[0, our_idx, step] = chosen_global
            else:
                tf_orders[0, step] = chosen_global

        if step < S_d - 1:
            with torch.no_grad():
                out_tf = wrapper.model(
                    **batch, temperature=1.0, top_p=1.0, need_value=False,
                    teacher_force_orders=tf_orders,
                )
            logits_tf = out_tf[2]
            current_logits = (
                logits_tf[:, our_idx, :S_d, :C_d] if is_all
                else logits_tf[:, :S_d, :C_d]
            )

    if not step_losses:
        return None
    return torch.stack(step_losses).mean()


# ---------------------------------------------------------------------------
# Loss for CiceroLSTMTuner — frozen Cicero + learnable logit adapter
# ---------------------------------------------------------------------------

def tuner_loss_for_triple(
    tuner,                                 # CiceroLSTMTuner (adapter only, Cicero frozen)
    wrapper,                               # BaseStrategyModelWrapper (eval mode)
    dipcc_game,
    power:         str,
    stance_goals:  Dict[str, float],
    human_orders:  List[str],
    device:        torch.device,
    use_press:     bool = True,
) -> Optional[torch.Tensor]:
    """
    Stance-conditioned CE loss via frozen Cicero + learnable logit adapter.

    Cicero runs in eval mode (cuDNN fp16 stable, no NaN).
    Gradients flow only through StanceLogitAdapter (~5 500 params).
    """
    from fairdiplomacy.utils.game import game_from_view_of

    pov     = game_from_view_of(dipcc_game, power)
    our_idx = POWER_TO_INDEX[power]

    human_global = {ORDER_VOCABULARY_TO_IDX.get(o): o for o in human_orders
                    if ORDER_VOCABULARY_TO_IDX.get(o) is not None}

    try:
        batch = _make_cicero_batch(wrapper, pov, has_press=use_press, agent_power=power)
    except Exception as e:
        logger.debug("[tuner] batch build failed for %s: %s", power, e)
        return None

    all_cand = batch["x_possible_actions"]
    is_all   = (all_cand.dim() == 4)   # [1, 7, S_max, C_max] vs [1, S_max, C_max]
    if is_all:
        S_max, C_max = all_cand.shape[2], all_cand.shape[3]
    else:
        S_max, C_max = all_cand.shape[1], all_cand.shape[2]

    # Build teacher-force tensor: first valid candidate per (power, step),
    # overridden by human order for our power when present.
    NO_ORDER_ID = -2
    cand_device = all_cand.device
    tf_orders = (
        torch.full((1, 7, S_max), NO_ORDER_ID, dtype=torch.long, device=cand_device)
        if is_all else
        torch.full((1, S_max),    NO_ORDER_ID, dtype=torch.long, device=cand_device)
    )

    step_human_local: Dict[int, int] = {}
    n_powers = 7 if is_all else 1
    for pidx in range(n_powers):
        real_pidx = pidx if is_all else our_idx
        for step in range(S_max):
            cands = all_cand[0, real_pidx, step] if is_all else all_cand[0, step]
            if int(cands[0].item()) < 0:
                break
            fill_gid = int(cands[0].item())
            if real_pidx == our_idx:
                for k in range(C_max):
                    gidx = int(cands[k].item())
                    if gidx < 0:
                        break
                    if gidx in human_global:
                        step_human_local[step] = k
                        fill_gid = gidx
                        break
            if is_all:
                tf_orders[0, real_pidx, step] = fill_gid
            else:
                tf_orders[0, step] = fill_gid

    if not step_human_local:
        return None

    # Frozen forward in eval mode — cuDNN fp16 stable, no NaN
    with torch.no_grad():
        model_out = wrapper.model(
            **batch, temperature=1.0, top_p=1.0, need_value=False,
            teacher_force_orders=tf_orders,
        )
    logits_all = model_out[2]   # detached

    our_logits = logits_all[:, our_idx] if is_all else logits_all   # [1, S_d, C_d]
    _, S_d, C_d = our_logits.shape
    our_cands = all_cand[:, our_idx, :S_d, :C_d] if is_all else all_cand[:, :S_d, :C_d]

    stance_vec = torch.tensor(
        [stance_goals.get(p, 0.5) for p in _LORA_POWERS],
        dtype=torch.float32, device=device,
    )

    step_losses: List[torch.Tensor] = []

    for step, human_local_idx in step_human_local.items():
        if step >= S_d:
            continue
        cands_step = our_cands[0, step]                     # [C_d] global order IDs
        valid_mask = cands_step >= 0

        logits_step = our_logits[0, step].float()           # [C_d] frozen, no grad
        cand_feats  = tuner.get_cand_feats(cands_step)      # [C_d, 166] fp16
        bias        = tuner.adapter(stance_vec, cand_feats) # [C_d] fp32, has grad

        adjusted = (logits_step + bias).masked_fill(~valid_mask.to(device), -1e9)
        loss = F.cross_entropy(
            adjusted.unsqueeze(0),
            torch.tensor([human_local_idx], device=device),
        )
        if torch.isfinite(loss):
            step_losses.append(loss)

    if not step_losses:
        return None
    return torch.stack(step_losses).mean()


# ---------------------------------------------------------------------------
# Loss for CiceroDecoderTuner (ft_lora_2) — scoring layers unfrozen, LSTM detached
# ---------------------------------------------------------------------------

def ft_lora2_loss_for_triple(
    tuner,                                 # CiceroDecoderTuner
    wrapper,                               # BaseStrategyModelWrapper (eval mode)
    dipcc_game,
    power:         str,
    stance_goals:  Dict[str, float],
    human_orders:  List[str],
    device:        torch.device,
    use_press:     bool = True,
) -> Optional[torch.Tensor]:
    """
    CE loss with decoder scoring layers unfrozen + stance adapter.

    LSTM runs in eval mode (cuDNN fp16 stable).  A detach hook installed by
    apply_decoder_tuning() cuts the backward graph right after the LSTM, so
    gradients flow only through:
        order_decoder_w  (via cand_emb · detached_lstm_out)
        order_decoder_b  (via scalar cand_feats bias)
        power_lin        (via power embedding)
        StanceLogitAdapter

    No GradScaler — scoring layers stay fp16, adapter is fp32.
    """
    from fairdiplomacy.utils.game import game_from_view_of

    pov     = game_from_view_of(dipcc_game, power)
    our_idx = POWER_TO_INDEX[power]

    human_global = {ORDER_VOCABULARY_TO_IDX.get(o): o for o in human_orders
                    if ORDER_VOCABULARY_TO_IDX.get(o) is not None}

    try:
        batch = _make_cicero_batch(wrapper, pov, has_press=use_press, agent_power=power)
    except Exception as e:
        logger.debug("[ft_lora2] batch build failed for %s: %s", power, e)
        return None

    all_cand = batch["x_possible_actions"]
    is_all   = (all_cand.dim() == 4)
    if is_all:
        S_max, C_max = all_cand.shape[2], all_cand.shape[3]
    else:
        S_max, C_max = all_cand.shape[1], all_cand.shape[2]

    NO_ORDER_ID = -2
    cand_device = all_cand.device
    tf_orders = (
        torch.full((1, 7, S_max), NO_ORDER_ID, dtype=torch.long, device=cand_device)
        if is_all else
        torch.full((1, S_max),    NO_ORDER_ID, dtype=torch.long, device=cand_device)
    )

    step_human_local: Dict[int, int] = {}
    n_powers = 7 if is_all else 1
    for pidx in range(n_powers):
        real_pidx = pidx if is_all else our_idx
        for step in range(S_max):
            cands = all_cand[0, real_pidx, step] if is_all else all_cand[0, step]
            if int(cands[0].item()) < 0:
                break
            fill_gid = int(cands[0].item())
            if real_pidx == our_idx:
                for k in range(C_max):
                    gidx = int(cands[k].item())
                    if gidx < 0:
                        break
                    if gidx in human_global:
                        step_human_local[step] = k
                        fill_gid = gidx
                        break
            if is_all:
                tf_orders[0, real_pidx, step] = fill_gid
            else:
                tf_orders[0, step] = fill_gid

    if not step_human_local:
        return None

    # Forward WITH gradient — LSTM output is detached by hook inside the model
    model_out = wrapper.model(
        **batch, temperature=1.0, top_p=1.0, need_value=False,
        teacher_force_orders=tf_orders,
    )
    logits_all = model_out[2]   # has grad through scoring layers (not LSTM)

    our_logits = logits_all[:, our_idx] if is_all else logits_all
    _, S_d, C_d = our_logits.shape
    our_cands = all_cand[:, our_idx, :S_d, :C_d] if is_all else all_cand[:, :S_d, :C_d]

    stance_vec = torch.tensor(
        [stance_goals.get(p, 0.5) for p in _LORA_POWERS],
        dtype=torch.float32, device=device,
    )

    step_losses: List[torch.Tensor] = []

    for step, human_local_idx in step_human_local.items():
        if step >= S_d:
            continue
        cands_step = our_cands[0, step]
        valid_mask = cands_step >= 0

        logits_step = our_logits[0, step].float()            # grad through scoring layers
        cand_feats  = tuner.get_cand_feats(cands_step)       # [C, feat_dim] fp16
        bias        = tuner.adapter(stance_vec, cand_feats)  # [C] fp32 with grad

        adjusted = (logits_step + bias).masked_fill(~valid_mask.to(device), -1e9)
        loss = F.cross_entropy(
            adjusted.unsqueeze(0),
            torch.tensor([human_local_idx], device=device),
        )
        if torch.isfinite(loss):
            step_losses.append(loss)

    if not step_losses:
        return None
    return torch.stack(step_losses).mean()


# ---------------------------------------------------------------------------
# Loss for CiceroFullTuner (ft_lstm) — two-pass: capture + fp32 proxy scoring
# ---------------------------------------------------------------------------

def ft_lstm_loss_for_triple(
    tuner,                                 # CiceroFullTuner
    wrapper,                               # BaseStrategyModelWrapper
    dipcc_game,
    power:         str,
    stance_goals:  Dict[str, float],
    human_orders:  List[str],
    device:        torch.device,
    use_press:     bool = True,
) -> Optional[torch.Tensor]:
    """
    Two-pass training for CiceroFullTuner (LSTM + scoring layers + adapter).

    Pass 1 (no_grad, original fp16 decoder.lstm):
      - Forward hook on tuner._orig_lstm_ref captures per-step LSTM inputs for our power.
      - Run teacher-forced model forward to build tf_orders and identify human-labeled steps.
      - Original fp16 LSTM runs exactly as in frozen eval → no overflow, no NaN.

    Pass 2 (with grad, fp32 LSTM):
      - Re-run captured inputs through tuner._fp32_lstm (fp32 deepcopy, cuDNN disabled).
      - Proxy logits computed entirely in fp32:
            primary = cand_emb(detached) @ lstm_out      [LSTM gradient]
            feat    = order_decoder_w.weight.float() @   [scoring + LSTM gradient]
                      cat(lstm_out, 1.0)
            bias    = adapter(stance_vec, feats)         [adapter gradient]
      - CE loss on steps with human labels → safe backward.
    """
    from fairdiplomacy.utils.game import game_from_view_of

    pov     = game_from_view_of(dipcc_game, power)
    our_idx = POWER_TO_INDEX[power]

    human_global = {ORDER_VOCABULARY_TO_IDX.get(o): o for o in human_orders
                    if ORDER_VOCABULARY_TO_IDX.get(o) is not None}

    if not human_global:
        _diag["no_human_global"] += 1
        return None

    try:
        batch = _make_cicero_batch(wrapper, pov, has_press=use_press, agent_power=power)
    except Exception as e:
        logger.debug("[ft_lstm] batch build failed for %s: %s", power, e)
        _diag["batch_fail"] += 1
        return None

    all_cand = batch["x_possible_actions"]
    is_all   = (all_cand.dim() == 4)
    if is_all:
        S_max, C_max = all_cand.shape[2], all_cand.shape[3]
        # _forward_all_powers packs only powers that have valid candidates.
        # our_batch_idx = number of powers before our_idx that have orders.
        power_has_orders = [(all_cand[0, i, 0, 0] >= 0).item() for i in range(7)]
        if not power_has_orders[our_idx]:
            _diag["no_power_orders"] += 1
            return None
        our_batch_idx = sum(1 for i in range(our_idx) if power_has_orders[i])
    else:
        S_max, C_max = all_cand.shape[1], all_cand.shape[2]
        our_batch_idx = 0

    NO_ORDER_ID = -2
    cand_device = all_cand.device
    tf_orders = (
        torch.full((1, 7, S_max), NO_ORDER_ID, dtype=torch.long, device=cand_device)
        if is_all else
        torch.full((1, S_max),    NO_ORDER_ID, dtype=torch.long, device=cand_device)
    )

    step_human_local: Dict[int, int] = {}
    n_powers = 7 if is_all else 1
    for pidx in range(n_powers):
        real_pidx = pidx if is_all else our_idx
        for step in range(S_max):
            cands = all_cand[0, real_pidx, step] if is_all else all_cand[0, step]
            if int(cands[0].item()) < 0:
                break
            fill_gid = int(cands[0].item())
            if real_pidx == our_idx:
                for k in range(C_max):
                    gidx = int(cands[k].item())
                    if gidx < 0:
                        break
                    if gidx in human_global:
                        step_human_local[step] = k
                        fill_gid = gidx
                        break
            if is_all:
                tf_orders[0, real_pidx, step] = fill_gid
            else:
                tf_orders[0, step] = fill_gid

    if not step_human_local:
        _diag["no_human_local"] += 1
        return None

    # ------ Pass 1: no_grad forward with original fp16 LSTM (stable, normal inference) ------
    # Run standard Cicero inference (no teacher forcing) so the LSTM sees its natural
    # decoding trajectory.  Teacher forcing causes NaN for some game states because
    # forced embeddings can produce extreme LSTM inputs → fp16 overflow → NaN logits.
    # The captured LSTM inputs are still valid training signal for pass-2.
    inputs_captured_gpu = []
    nan_in_lstm = [False]  # flag: set if LSTM output goes NaN (skip this example)

    def _capture_hook(module, inputs, output):
        # Stop collecting if LSTM output went NaN — subsequent inputs are garbage.
        lstm_out = output[0]  # [B, 1, lstm_size]
        if not torch.isfinite(lstm_out[:, :, :]).all():
            nan_in_lstm[0] = True
            return
        if nan_in_lstm[0]:
            return
        # inputs[0]: [packed_B, 1, input_size] (batch_first, one step at a time)
        # inputs[1]: (h, c) — hidden state BEFORE this step
        x_all  = inputs[0]
        hx_all = inputs[1] if len(inputs) > 1 else None
        x_our  = x_all[our_batch_idx:our_batch_idx + 1].float().detach().clone()
        if hx_all is not None:
            h_our  = hx_all[0][:, our_batch_idx:our_batch_idx + 1, :].float().detach().clone()
            c_our  = hx_all[1][:, our_batch_idx:our_batch_idx + 1, :].float().detach().clone()
            hx_our = (h_our, c_our)
        else:
            hx_our = None
        inputs_captured_gpu.append((x_our, hx_our))

    hook_handle = tuner._lstm_ref_list[0].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            wrapper.model(
                **batch, temperature=1.0, top_p=1.0, need_value=False,
            )
    finally:
        hook_handle.remove()

    # Move captured inputs to CPU after the forward is fully complete (stream synced).
    inputs_captured = []
    for x_gpu, hx_gpu in inputs_captured_gpu:
        x_cpu = x_gpu.cpu()
        if hx_gpu is not None:
            hx_cpu = (hx_gpu[0].cpu(), hx_gpu[1].cpu())
        else:
            hx_cpu = None
        inputs_captured.append((x_cpu, hx_cpu))

    if nan_in_lstm[0]:
        _diag["nan_lstm"] += 1
        return None

    if not inputs_captured:
        logger.debug("[ft_lstm] no LSTM calls captured for %s", power)
        _diag["no_captures"] += 1
        return None

    # ------ Pass 2: fp32 LSTM re-run for our power (full BPTT) + proxy scoring ------
    # Stack all per-step inputs into one sequence for full BPTT.
    x_seq = torch.cat(
        [cap[0] for cap in inputs_captured], dim=1
    ).to(device)              # [1, S_cap, input_size]

    cap0_hx = inputs_captured[0][1]
    if cap0_hx is None:
        hx_init = None
    else:
        h0 = cap0_hx[0].to(device)   # [layers, 1, lstm_size]
        c0 = cap0_hx[1].to(device)
        hx_init = (h0, c0)

    was_cudnn = torch.backends.cudnn.enabled
    torch.backends.cudnn.enabled = False
    try:
        out_all_fp32, _ = tuner._fp32_lstm(x_seq, hx_init)  # [1, S_cap, lstm_size]
    finally:
        torch.backends.cudnn.enabled = was_cudnn

    stance_vec = torch.tensor(
        [stance_goals.get(p2, 0.5) for p2 in _LORA_POWERS],
        dtype=torch.float32, device=device,
    )

    step_losses: List[torch.Tensor] = []

    S_cap = out_all_fp32.shape[1]
    for step, human_local_idx in step_human_local.items():
        if step >= S_cap:
            _diag["step_too_large"] += 1
            continue

        out_s   = out_all_fp32[:, step:step + 1, :]    # [1, 1, lstm_size]
        out_col = out_s.squeeze(1).unsqueeze(2)          # [1, lstm_size, 1]

        if is_all:
            cand_ids_s = all_cand[0, our_idx, step]
        else:
            cand_ids_s = all_cand[0, step]
        cand_ids_s = cand_ids_s.to(device)
        num_valid  = int((cand_ids_s >= 0).sum().item())
        if num_valid == 0:
            _diag["num_valid_zero"] += 1
            continue
        cand_ids_v = cand_ids_s[:num_valid]
        cand_feats = tuner._order_feats[cand_ids_v.long().clamp(0)].float()  # [C, feat_dim]

        proxy = out_col.new_zeros(num_valid)

        # Primary term: cand_emb (detached) @ lstm_out → LSTM gets gradient via lstm_out
        if tuner._cand_embedding is not None:
            with torch.no_grad():
                cand_emb = tuner._cand_embedding(cand_ids_v.long().clamp(0))
            primary = torch.bmm(cand_emb.float().unsqueeze(0), out_col).squeeze(-1).squeeze(0)
            proxy = proxy + primary

        # Featurized term: mirrors decoder's order_decoder_w / order_decoder_b scoring
        if tuner.order_decoder_w is not None:
            W  = tuner.order_decoder_w.weight.float()
            bw = tuner.order_decoder_w.bias
            ow = F.linear(cand_feats, W, bw.float() if bw is not None else None)  # [C, lstm_size]

            Wb = tuner.order_decoder_b.weight.float()
            bb = tuner.order_decoder_b.bias
            ob = F.linear(cand_feats, Wb, bb.float() if bb is not None else None) # [C, 1]

            order_w  = torch.cat([ow, ob], dim=-1).unsqueeze(0)              # [1, C, lstm_size+1]
            out_ones = torch.cat([out_col, out_col.new_ones(1, 1, 1)], dim=1)  # [1, lstm_size+1, 1]
            feat_scores = torch.bmm(order_w, out_ones).squeeze(-1).squeeze(0)  # [C]
            proxy = proxy + feat_scores

        bias  = tuner.adapter(stance_vec, cand_feats)
        proxy = proxy + bias.to(proxy.device)

        valid_mask = cand_ids_v >= 0
        proxy = proxy.masked_fill(~valid_mask, -1e9)
        if human_local_idx >= num_valid:
            _diag["human_oob"] += 1
            continue
        loss_s = F.cross_entropy(
            proxy.unsqueeze(0),
            torch.tensor([human_local_idx], device=proxy.device),
        )
        if torch.isfinite(loss_s):
            step_losses.append(loss_s)
        else:
            _diag["loss_nan"] += 1

    if not step_losses:
        _diag["no_step_losses"] += 1
        if _diag["no_step_losses"] <= 3:  # log a few examples for diagnosis
            logger.info("[ft_lstm] no_step_losses debug: S_cap=%d max_step=%s "
                        "step_human_local_steps=%s",
                        S_cap, max(step_human_local.keys()) if step_human_local else None,
                        sorted(step_human_local.keys()))
        return None
    _diag["ok"] += 1
    return torch.stack(step_losses).mean()


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def _patch_categorical_for_nan() -> None:
    """
    Monkey-patch Categorical.sample to clamp NaN/Inf probs to uniform BEFORE
    torch.multinomial is called.  Without this patch, Cicero's fp16 LSTM can
    produce NaN logits for certain game states, which causes a CUDA device-side
    assert inside the multinomial kernel — corrupting the CUDA context and
    killing the process.  The patch intercepts at the Python level so the
    CUDA kernel never receives NaN values.
    """
    import torch.distributions.categorical as _cat_mod

    _orig = _cat_mod.Categorical.sample

    def _safe_sample(self, sample_shape=torch.Size()):
        if not isinstance(sample_shape, torch.Size):
            sample_shape = torch.Size(sample_shape)
        probs_2d = self.probs.reshape(-1, self._num_events)
        if not torch.isfinite(probs_2d).all():
            probs_2d = probs_2d.clone()
            probs_2d[~torch.isfinite(probs_2d)] = 0.0
            row_sums = probs_2d.sum(dim=-1, keepdim=True)
            all_zero = (row_sums == 0).expand_as(probs_2d)
            probs_2d[all_zero] = 1.0  # fall back to uniform for fully-NaN rows
            row_sums = probs_2d.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            probs_2d = probs_2d / row_sums
        samples_2d = torch.multinomial(probs_2d, sample_shape.numel(), True).T
        return samples_2d.reshape(self._extended_shape(sample_shape))

    _cat_mod.Categorical.sample = _safe_sample
    logger.info("Patched Categorical.sample to handle NaN logits (fp16 LSTM safety).")


def train_lstm_adapter(args: argparse.Namespace) -> None:
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_tuner = getattr(args, "use_tuner", False)
    ft_lora_2 = getattr(args, "ft_lora_2", False)
    ft_lstm   = getattr(args, "ft_lstm",   False)
    mode      = ("CiceroFullTuner(ft_lstm)"    if ft_lstm
                 else "CiceroDecoderTuner(ft_lora_2)" if ft_lora_2
                 else "CiceroLSTMTuner" if use_tuner
                 else "StanceLSTMAdapter")
    logger.info("Training %s on %s", mode, device)
    logger.info("ORDER_VOCABULARY_TO_IDX size: %d", len(ORDER_VOCABULARY_TO_IDX))
    _patch_categorical_for_nan()

    game_paths = load_game_paths(args.game_dir, args.split, args.n_games)

    logger.info("Loading Cicero agent (frozen)...")
    from run_bots_with_stance_training import load_cicero
    cicero_agent = load_cicero()
    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model

    if ft_lstm:
        # Two-pass: pass-1 no_grad captures LSTM inputs; pass-2 re-runs fp32 LSTM
        # + proxy scoring (no fp16 overflow NaN), trains LSTM + scoring + adapter.
        wrapper.model.eval()    # keeps encoder/frozen parts in eval throughout
        trainable = apply_full_tuning(wrapper)
        loss_fn   = ft_lstm_loss_for_triple
    elif ft_lora_2:
        # Unfreeze scoring layers; LSTM stays in eval mode with detach hook.
        # No cuDNN NaN possible — backward never enters the LSTM.
        wrapper.model.eval()
        trainable = apply_decoder_tuning(wrapper)
        loss_fn   = ft_lora2_loss_for_triple
    elif use_tuner:
        # Freeze all Cicero params; build stance logit adapter (~6K params).
        # Cicero runs in eval mode (cuDNN fp16 stable) — no LSTM backward needed.
        wrapper.model.eval()
        trainable = apply_tuning(wrapper)
        trainable.adapter.to(device)   # adapter starts on CPU; move to match decoder
        loss_fn   = tuner_loss_for_triple
    else:
        for p in wrapper.model.parameters():
            p.requires_grad_(False)
        trainable = StanceLSTMAdapter(hidden_dim=args.hidden_dim).to(device)
        loss_fn   = adapter_loss_for_triple

    optimizer = optim.Adam(trainable.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_epochs, eta_min=args.lr * 0.1)

    logger.info("Trainable params: %d", sum(p.numel() for p in trainable.parameters()))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)

    best_loss = float("inf")

    for epoch in range(1, args.n_epochs + 1):
        epoch_loss, n_steps = 0.0, 0
        accum_count = 0
        _diag.clear()
        trainable.train()
        random.shuffle(game_paths)
        optimizer.zero_grad()

        for path in game_paths:
            for ex in iter_new_format_game(path, skip_amr=True, include_game=True):
                dipcc_game   = ex["dipcc_game"]
                power        = ex["power"]
                stance_goals = ex["alpha_next"]
                human_orders = ex["human_orders"]

                if not human_orders:
                    continue

                loss = loss_fn(
                    trainable, wrapper, dipcc_game,
                    power, stance_goals, human_orders,
                    device, use_press=(not args.no_press),
                )
                if loss is not None:
                    (loss / args.accum_steps).backward()
                    accum_count += 1
                    epoch_loss  += float(loss.item())
                    n_steps     += 1

                    if accum_count % args.accum_steps == 0:
                        nn.utils.clip_grad_norm_(trainable.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad()

        if accum_count % args.accum_steps != 0:
            nn.utils.clip_grad_norm_(trainable.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        scheduler.step()

        avg = epoch_loss / max(n_steps, 1)
        logger.info("[Epoch %d/%d] loss=%.4f  n_steps=%d  diag=%s",
                    epoch, args.n_epochs, avg, n_steps, dict(_diag))

        if ft_lstm or ft_lora_2 or use_tuner:
            ckpt = {"tuner": trainable.state_dict(), "epoch": epoch, "loss": avg}
        else:
            ckpt = {"adapter": trainable.state_dict(), "hidden_dim": args.hidden_dim,
                    "epoch": epoch, "loss": avg}
        torch.save(ckpt, args.out_path)

        if avg < best_loss:
            best_loss = avg
            best_path = args.out_path.replace(".pt", "_best.pt")
            torch.save(ckpt, best_path)
            logger.info("  → new best (%.4f) saved to %s", best_loss, best_path)

    logger.info("Done. Saved to %s", args.out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SL fine-tuning of StanceLSTMAdapter on offline Diplomacy games"
    )
    p.add_argument("--game_dir",   required=True,
                   help="Directory of game JSON files")
    p.add_argument("--split",      default="train",
                   help="Split (train/val/test). Reads <game_dir>/<split>.txt if present.")
    p.add_argument("--n_games",    type=int, default=None,
                   help="Limit to first N games (debug)")
    p.add_argument("--out_path",   required=True,
                   help="Output .pt path for adapter checkpoint")
    p.add_argument("--n_epochs",   type=int, default=10)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=64,
                   help="Hidden dim of adapter MLP (default 64 → ~300 params, ignored when --use_tuner)")
    p.add_argument("--use_tuner", action="store_true", default=False,
                   help="Train CiceroLSTMTuner (frozen Cicero + stance logit adapter, ~6K params) "
                        "instead of StanceLSTMAdapter (~300 params). "
                        "Checkpoint saved as {\"tuner\": state_dict} for use with --lstm_lora_path.")
    p.add_argument("--ft_lora_2", action="store_true", default=False,
                   help="Train CiceroDecoderTuner (unfrozen scoring layers + stance adapter, ~40K params). "
                        "LSTM stays in eval mode; a detach hook prevents LSTM backward (avoids cuDNN NaN). "
                        "Checkpoint saved as {\"tuner\": state_dict} for use with --lstm_lora_path.")
    p.add_argument("--ft_lstm", action="store_true", default=False,
                   help="Train CiceroFullTuner (fp32 LSTM fully unfrozen + scoring layers + adapter, ~2M params). "
                        "fp16↔fp32 dtype-bridge hooks allow cuDNN fp32 training-mode backward without NaN. "
                        "Checkpoint saved as {\"tuner\": state_dict} for use with --lstm_lora_path.")
    p.add_argument("--accum_steps", type=int, default=16,
                   help="Gradient accumulation steps before optimizer update (default 16)")
    p.add_argument("--no_press",   action="store_true", default=False,
                   help="Build Cicero batch without press features")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    train_lstm_adapter(args)
