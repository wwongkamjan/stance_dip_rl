"""
eval_sl_models.py — Standalone SL evaluation for mu^hi models.

Evaluates v1, v4_cicero_text, v5_convokit_no_AMR on old-format games.
Logs NLL loss + detailed per-game/phase/power/opponent stance predictions.

Usage (run inside apptainer container on a GPU node when evaluating v4_cicero_text):
    python fairdiplomacy_external/eval_sl_models.py \
        --game_dir /path/to/annotated_games \
        --out_dir  fairdiplomacy_external/out/stance_train/SL \
        --log_csv  fairdiplomacy_external/out/eval_sl_detail.csv
"""

import argparse
import glob
import logging
import math
import os
import sys
import csv
import json
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributions import Normal

sys.path.insert(0, "fairdiplomacy_external")

from run_bots_with_SL_training import (
    iter_offline_game,
    _make_batch,
    _eval_loss,
    stance_to_alpha,
    alpha_to_logit,
    _sigmoid,
    _game_sort_key,
)
from run_bots_with_stance_training import POWERS, POWER_TO_INDEX
from stance_policy_nets import (
    build_policy_net,
    needs_cicero_board,
    needs_bart_text,
    needs_v5_convokit,
    needs_amr,
    BartMessageEncoder,
    CiceroBoardEncoder,
    DELTA_ALPHA_SCALE,
)
from v5_convokit_features import (
    build_v5_cache_for_all_games,
    load_feature_table,
    lookup_v5_feedback,
    LANG_DIM_V5,
)

logger = logging.getLogger("eval_sl")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

INDEX_TO_POWER = {v: k for k, v in POWER_TO_INDEX.items()}

_ALL_POWERS_LIST = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

def _conflict_cols(model_prefix: str) -> List[str]:
    cols = []
    for m in ["human", "cicero", model_prefix]:
        for p in _ALL_POWERS_LIST:
            cols.append(f"{m}_allied_conflict_{p}")
            cols.append(f"{m}_hostile_conflict_{p}")
    return cols

LO_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "lo_chosen",
    "cicero_lp", "lo_lp",
    "human_in_pool", "cicero_prob_human", "lo_prob_human",
    "lo_agrees_cicero", "lo_agrees_human", "cicero_agrees_human",
] + _conflict_cols("lo")

CD_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "cd_chosen",
    "cd_agrees_cicero", "cd_agrees_human", "cicero_agrees_human",
] + _conflict_cols("cd")

CD2_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "cd2_chosen",
    "n_pool", "n_allowed",
    "cd2_agrees_cicero", "cd2_agrees_human", "cicero_agrees_human",
] + _conflict_cols("cd2")

LSTM_FT_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "lstm_ft_chosen",
    "lstm_ft_agrees_cicero", "lstm_ft_agrees_human", "cicero_agrees_human",
] + _conflict_cols("ft")

LSTM_LORA_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "cicero_lstm_chosen", "lstm_ft_chosen",
    "lstm_ft_agrees_cicero", "lstm_ft_agrees_human", "cicero_agrees_human",
] + _conflict_cols("ft") + [
    f"cicero_lstm_allied_conflict_{p}"  for p in _ALL_POWERS_LIST
] + [
    f"cicero_lstm_hostile_conflict_{p}" for p in _ALL_POWERS_LIST
]

FULL_TUNER_CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "cicero_top1", "full_tuner_chosen",
    "full_tuner_agrees_cicero", "full_tuner_agrees_human", "cicero_agrees_human",
] + _conflict_cols("ft")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _unit_territories(game_state: dict, power: str) -> set:
    """Set of territory names (coast-stripped) occupied by power's units."""
    result = set()
    for unit in game_state.get("units", {}).get(power, []):
        # e.g. "A PAR", "F STP/NC" → "PAR", "STP"
        result.add(unit.split()[-1].split("/")[0])
    return result


def _orders_engage_territory(orders: List[str], territories: set) -> bool:
    """True if any order's destination is in territories (finds last '-' token)."""
    for order in orders:
        parts = order.split()
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] == "-":
                dest = parts[i + 1].split("/")[0]
                if dest in territories:
                    return True
                break
    return False


def _orders_support_power(orders: List[str], unit_locs: set) -> bool:
    """True if any order is a support (S) order for a unit currently in unit_locs.

    Order format: UNIT_TYPE LOC S UNIT_TYPE SUPPORTED_LOC [- DEST]
    e.g. "A PAR S A MUN" or "A PAR S A MUN - BUR"
    """
    for order in orders:
        parts = order.split()
        if len(parts) >= 5 and parts[2] == "S":
            supported_loc = parts[4].split("/")[0]
            if supported_loc in unit_locs:
                return True
    return False


def _per_opp_conflict(
    orders: List[str],
    power: str,
    true_alpha: Dict[str, float],
    game_state: dict,
) -> Dict[str, Dict[str, int]]:
    """
    Per-opponent conflict split into allied and hostile columns.
      allied (alpha >= 0.5): allied_conflict=1 if you move toward / attack their territory
      hostile (alpha < 0.5): hostile_conflict=1 if you give a support order to their unit
    Returns {"allied": {P: 0/1}, "hostile": {P: 0/1}}.
    Both are 0 for the power itself and for eliminated opponents (no units).
    """
    allied: Dict[str, int] = {}
    hostile: Dict[str, int] = {}
    for opp in _ALL_POWERS_LIST:
        if opp == power:
            allied[opp] = hostile[opp] = 0
            continue
        opp_units = _unit_territories(game_state, opp)
        if not opp_units:
            allied[opp] = hostile[opp] = 0
            continue
        alpha = true_alpha.get(opp, 0.5)
        if alpha >= 0.5:  # allied — conflict if you attack them
            allied[opp]  = int(_orders_engage_territory(orders, opp_units))
            hostile[opp] = 0
        else:             # hostile — conflict if you support them
            allied[opp]  = 0
            hostile[opp] = int(_orders_support_power(orders, opp_units))
    return {"allied": allied, "hostile": hostile}


def _to_true_alpha(stance_raw: dict) -> Dict[str, float]:
    """Convert raw stance dict (1-5 integers) to alpha dict (0-1 floats)."""
    out: Dict[str, float] = {}
    for opp, v in stance_raw.items():
        try:
            out[opp] = stance_to_alpha(int(v))
        except (TypeError, ValueError):
            out[opp] = 0.5
    return out


def _build_next_M_map(all_phases: List[str]) -> Dict[str, str]:
    """Map each movement phase to the next movement phase in the game."""
    m_phases = [p for p in all_phases if p.endswith("M")]
    return {m_phases[i]: m_phases[i + 1] for i in range(len(m_phases) - 1)}


_ZERO_CONFLICT = {"allied": {p: 0 for p in _ALL_POWERS_LIST},
                  "hostile": {p: 0 for p in _ALL_POWERS_LIST}}

def load_human_stance_lookup(game_paths: List[str]) -> Dict:
    """
    Build a lookup from real human annotations (stance_history, integer 1-5).
        (game_id, current_movement_phase, power, opponent) → alpha at CURRENT phase

    Only includes human-controlled powers (is_bot[p][p] == False).
    Converts 1-5 → [0,1] with stance_to_alpha = (v-1)/4.0.
    """
    from run_bots_with_SL_training import stance_to_alpha as _s2a
    lookup: Dict = {}
    for path in game_paths:
        with open(path) as f:
            g = json.load(f)
        game_id = os.path.basename(path)
        sh = g.get("stance_history", {})
        if not sh:
            continue
        is_bot = g.get("is_bot", {})
        human_powers = {p for p, bots in is_bot.items() if not bots.get(p, True)}
        for ph, per_power in sh.items():
            if not ph.endswith("M"):
                continue
            for power, opps in per_power.items():
                if power not in human_powers:
                    continue
                lookup[(game_id, ph, power)] = {
                    opp: _s2a(v) for opp, v in opps.items()
                }
    logger.info("Loaded human stance lookup (stance_history 1-5): %d entries from %d games",
                len(lookup), len(game_paths))
    return lookup


def load_cicero_stance_lookup(game_paths: List[str]) -> Dict:
    """
    Heuristic baseline from action_based_stance_history (NOT human ground truth).
    Used only for the cicero_stance_pred column in eval_detailed — kept separate so
    the distinction is explicit.
    """
    lookup: Dict = {}
    for path in game_paths:
        with open(path) as f:
            g = json.load(f)
        game_id = os.path.basename(path)
        absh = g.get("action_based_stance_history", {})
        if not absh:
            continue
        movement_phases = [ph for ph in absh if ph.endswith("M")]
        for i, ph in enumerate(movement_phases):
            next_ph = movement_phases[i + 1] if i + 1 < len(movement_phases) else ph
            next_data = absh.get(next_ph, {})
            for power, opps in next_data.items():
                for opp, alpha in opps.items():
                    lookup[(game_id, ph, power, opp)] = _sigmoid(float(alpha))
    logger.info("Loaded CiceroStance heuristic lookup (next-phase): %d entries from %d games",
                len(lookup), len(game_paths))
    return lookup

def build_avg_stance_lookup_from_games(game_paths: List[str]) -> Dict:
    """
    Average alpha_next per (phase, power, opponent) across all provided games.
    Used for the stance_avg baseline — groups by (current_movement_phase, power, opp)
    and averages the observed alpha at the *next* movement phase.
    """
    from run_bots_with_SL_training import stance_to_alpha as _s2a
    accum: Dict = {}
    for path in game_paths:
        with open(path) as f:
            g = json.load(f)
        sh = g.get("stance_history", {})
        if not sh:
            continue
        is_bot = g.get("is_bot", {})
        human_powers = {p for p, bots in is_bot.items() if not bots.get(p, True)}
        movement_phases = sorted(ph for ph in sh if ph.endswith("M"))
        for i, ph in enumerate(movement_phases[:-1]):
            next_ph = movement_phases[i + 1]
            for power in human_powers:
                next_opps = sh.get(next_ph, {}).get(power, {})
                for opp, v in next_opps.items():
                    accum.setdefault((ph, power, opp), []).append(_s2a(v))
    avg_lookup = {k: sum(vs) / len(vs) for k, vs in accum.items()}
    logger.info("Built avg stance lookup: %d (phase,power,opp) entries from %d games",
                len(avg_lookup), len(game_paths))
    return avg_lookup


def build_baseline_examples_from_games(game_paths: List[str]) -> List[Dict]:
    """
    Build lightweight examples (game_id, phase, power, alpha_cur, alpha_next)
    directly from game JSONs — no model features needed. Used for baselines.
    """
    from run_bots_with_SL_training import stance_to_alpha as _s2a
    examples = []
    for path in game_paths:
        with open(path) as f:
            g = json.load(f)
        game_id = os.path.basename(path)
        sh = g.get("stance_history", {})
        if not sh:
            continue
        is_bot = g.get("is_bot", {})
        human_powers = {p for p, bots in is_bot.items() if not bots.get(p, True)}
        movement_phases = sorted(ph for ph in sh if ph.endswith("M"))
        for i, ph in enumerate(movement_phases[:-1]):
            next_ph = movement_phases[i + 1]
            for power in human_powers:
                cur_opps  = sh.get(ph, {}).get(power, {})
                next_opps = sh.get(next_ph, {}).get(power, {})
                if not cur_opps or not next_opps:
                    continue
                examples.append({
                    "game_id":    game_id,
                    "phase":      ph,
                    "power":      power,
                    "alpha_cur":  {opp: _s2a(v) for opp, v in cur_opps.items()},
                    "alpha_next": {opp: _s2a(v) for opp, v in next_opps.items()},
                })
    logger.info("Built %d baseline examples from %d games", len(examples), len(game_paths))
    return examples


def eval_stance_baseline(
    baseline_name: str,
    examples: List[Dict],
    csv_writer: Any,
    cicero_stance_lookup: Optional[Dict] = None,
    avg_stance_lookup: Optional[Dict] = None,
) -> None:
    """
    Write per-opponent CSV rows for stance_flat (always 0.5) or stance_avg baselines.
    No probabilistic model — pred_std and step_nll are left blank.
    """
    _EPS = 1e-6
    for ex in examples:
        power   = ex["power"]
        own_idx = POWER_TO_INDEX.get(power)
        alpha_cur  = ex.get("alpha_cur", {})
        alpha_next = ex.get("alpha_next", {})
        phase   = ex["phase"]
        game_id = ex["game_id"]

        for opp_idx in range(7):
            if opp_idx == own_idx:
                continue
            opp = INDEX_TO_POWER.get(opp_idx)
            if opp is None:
                continue

            a_cur  = alpha_cur.get(opp)
            a_next = alpha_next.get(opp)
            if a_cur is None or a_next is None:
                continue

            if baseline_name == "stance_flat":
                a_next_pred = 0.5
            else:  # stance_avg
                a_next_pred = (avg_stance_lookup or {}).get((phase, power, opp), 0.5)

            # Clamp to avoid logit overflow at exact 0/1
            a_next_pred_c = min(max(a_next_pred, _EPS), 1.0 - _EPS)
            a_cur_c       = min(max(a_cur, _EPS), 1.0 - _EPS)
            a_next_c      = min(max(a_next, _EPS), 1.0 - _EPS)

            logit_cur    = alpha_to_logit(a_cur_c)
            delta_pred   = (alpha_to_logit(a_next_pred_c) - logit_cur) / DELTA_ALPHA_SCALE
            delta_actual = (alpha_to_logit(a_next_c)      - logit_cur) / DELTA_ALPHA_SCALE
            err_alpha    = abs(a_next_pred - a_next)
            direction_ok = int((delta_pred >= 0) == (delta_actual >= 0))

            cicero_alpha = None
            if cicero_stance_lookup is not None:
                cicero_alpha = cicero_stance_lookup.get((game_id, phase, power, opp))

            csv_writer.writerow({
                "model":              baseline_name,
                "game_id":            game_id,
                "phase":              phase,
                "power":              power,
                "opponent":           opp,
                "alpha_cur":          f"{a_cur:.4f}",
                "alpha_next":         f"{a_next:.4f}",
                "alpha_next_pred":    f"{a_next_pred:.4f}",
                "cicero_stance_pred": f"{cicero_alpha:.4f}" if cicero_alpha is not None else "",
                "delta_actual":       f"{delta_actual:.4f}",
                "delta_pred":         f"{delta_pred:.4f}",
                "pred_std":           "",
                "err_alpha":          f"{err_alpha:.4f}",
                "direction_ok":       direction_ok,
                "step_nll":           "",
            })


def load_checkpoint(ckpt_path: str, model_version: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device)
    sd   = ckpt["policy_net"]
    # Infer cicero_board_dim from the saved weights so old checkpoints (224-dim)
    # load correctly even if the current default (CICERO_BOARD_DIM=240) differs.
    kwargs: Dict = {}
    if "board_proj.weight" in sd:
        kwargs["cicero_board_dim"] = sd["board_proj.weight"].shape[1]
    net = build_policy_net(model_version, **kwargs)
    net.load_state_dict(sd)
    net.to(device).eval()
    epoch = ckpt.get("epoch", "?")
    logger.info("Loaded %s checkpoint (epoch %s) from %s", model_version, epoch, ckpt_path)
    return net


def load_examples_from_cache(
    cache_dir: str,
    n_games: int,
    keep_game_ids: Optional[set] = None,
) -> List[Dict]:
    examples = []
    for i in range(n_games):
        p = os.path.join(cache_dir, f"game_{i}.pt")
        if os.path.exists(p):
            for ex in torch.load(p):
                if keep_game_ids is None or ex.get("game_id") in keep_game_ids:
                    examples.append(ex)
    logger.info("Loaded %d examples from cache (%s)", len(examples), cache_dir)
    return examples


def build_examples(
    game_paths: List[str],
    model_version: str,
    bart_encoder:         Optional[BartMessageEncoder]  = None,
    cicero_board_encoder: Optional[CiceroBoardEncoder]  = None,
    v5_feature_table:     Optional[Dict]               = None,
) -> List[Dict]:
    examples = []
    skip_amr = not needs_amr(model_version)
    for path in game_paths:
        for ex in iter_offline_game(
            path,
            bart_encoder=bart_encoder,
            cicero_board_encoder=cicero_board_encoder,
            v5_feature_table=v5_feature_table,
            skip_amr=skip_amr,
        ):
            examples.append(ex)
    logger.info("Built %d examples from %d games for %s", len(examples), len(game_paths), model_version)
    return examples


# ── Detailed per-example evaluation ──────────────────────────────────────────

def eval_detailed(
    net:                   nn.Module,
    examples:              List[Dict],
    model_version:         str,
    device:                torch.device,
    csv_writer:            Optional[Any] = None,
    cicero_stance_lookup:  Optional[Dict] = None,
    csv_label:             Optional[str] = None,
) -> float:
    """
    Evaluate net on examples; log per-opponent predictions vs actuals.
    Returns mean NLL (same as _eval_loss).
    """
    net.eval()
    total_nll, n_batches = 0.0, 0
    batch_size = 128

    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            states, stances, third, targets, opp_mask = _make_batch(batch, model_version, device)
            mu, std = net(states, stances, third)
            nll  = -Normal(mu, std).log_prob(targets)
            loss = (nll * opp_mask).sum(dim=-1).mean()
            total_nll += loss.item()
            n_batches += 1

            if csv_writer is not None:
                mu_np  = mu.cpu().numpy()
                std_np = std.cpu().numpy()
                for b_idx, ex in enumerate(batch):
                    power    = ex["power"]
                    own_idx  = POWER_TO_INDEX.get(power)
                    alpha_cur  = ex.get("alpha_cur",  {})
                    alpha_next = ex.get("alpha_next", {})

                    for opp_idx in range(7):
                        if opp_idx == own_idx:
                            continue
                        opp = INDEX_TO_POWER.get(opp_idx)
                        if opp is None:
                            continue

                        a_cur  = alpha_cur.get(opp)
                        a_next = alpha_next.get(opp)
                        if a_cur is None or a_next is None:
                            continue

                        delta_pred   = float(mu_np[b_idx, opp_idx])
                        pred_std     = float(std_np[b_idx, opp_idx])
                        delta_actual = float(targets[b_idx, opp_idx].item())

                        logit_cur       = alpha_to_logit(a_cur)
                        a_next_pred     = _sigmoid(logit_cur + delta_pred * DELTA_ALPHA_SCALE)
                        err_alpha       = abs(a_next_pred - a_next)
                        direction_ok    = int((delta_pred >= 0) == (delta_actual >= 0))
                        step_nll        = float(nll[b_idx, opp_idx].item())

                        cicero_alpha = None
                        if cicero_stance_lookup is not None:
                            cicero_alpha = cicero_stance_lookup.get(
                                (ex["game_id"], ex["phase"], power, opp)
                            )

                        csv_writer.writerow({
                            "model":               csv_label or model_version,
                            "game_id":             ex["game_id"],
                            "phase":               ex["phase"],
                            "power":               power,
                            "opponent":            opp,
                            "alpha_cur":           f"{a_cur:.4f}",
                            "alpha_next":          f"{a_next:.4f}",
                            "alpha_next_pred":     f"{a_next_pred:.4f}",
                            "cicero_stance_pred":  f"{cicero_alpha:.4f}" if cicero_alpha is not None else "",
                            "delta_actual":        f"{delta_actual:.4f}",
                            "delta_pred":          f"{delta_pred:.4f}",
                            "pred_std":            f"{pred_std:.4f}",
                            "err_alpha":           f"{err_alpha:.4f}",
                            "direction_ok":        direction_ok,
                            "step_nll":            f"{step_nll:.4f}",
                        })

    net.train()
    return total_nll / max(n_batches, 1)


# ── lo policy evaluation ──────────────────────────────────────────────────────

def load_lo_reranker(ckpt_path: str, device: torch.device):
    from stance_policy_nets import LowerLevelPolicy
    ckpt = torch.load(ckpt_path, map_location=device)
    lo = LowerLevelPolicy(stance_dim=7, action_feature_dim=8, hidden_dim=64)
    sd = ckpt["lo_reranker"] if "lo_reranker" in ckpt else ckpt
    lo.load_state_dict(sd)
    lo.to(device).eval()
    logger.info("lo_reranker loaded from %s", ckpt_path)
    return lo


def eval_lo_policy(
    lo_reranker,
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    top_k: int = 10,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    For each movement phase in each game:
      1. Get Cicero's BP top-k actions
      2. Pick with lo_reranker (argmax) and Cicero top-1 (argmax)
      3. Compare both to the human ground-truth orders

    Returns aggregate agreement rates.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of

    totals = {"lo_cicero": 0, "lo_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LO_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history  = g.get("order_history", {})
            sh             = g.get("stance_history", {})
            is_bot         = g.get("is_bot", {})
            human_powers   = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases     = list(order_history.keys())
            _next_M_map    = _build_next_M_map(all_phases)

            from run_bots_with_SL_training import stance_to_alpha as _s2a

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw = sh.get(ph, {}).get(power)
                        if stance_raw is None:
                            continue
                        human_orders = orders_by_power.get(power, [])
                        if not human_orders:
                            continue

                        # Use μ^hi predicted stance (α_next) to condition μ^lo
                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue  # skip if no prediction available

                        try:
                            player = Player(cicero_agent, power)
                            pov = game_from_view_of(dipcc_game, power)
                            bp = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])[:top_k]
                        except Exception as e:
                            logger.warning("[lo_eval] %s %s %s: BP policy failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue

                        cicero_top1 = list(pool[0][0])
                        cicero_lp   = float(pool[0][1])

                        _lo_centers = dipcc_game.get_state().get("centers", {})
                        _lo_dead    = {p for p in POWERS if p != power and not _lo_centers.get(p)}
                        stance_b = torch.tensor(
                            [0.0 if p == power else 0.5 if p in _lo_dead else pred_stance.get(p, 0.5)
                             for p in POWERS],
                            dtype=torch.float32,
                        ).unsqueeze(0).to(device)
                        n_pool = len(pool)
                        action_feats = torch.zeros(1, n_pool, 8, dtype=torch.float32, device=device)
                        for k, (_, lp) in enumerate(pool):
                            action_feats[0, k, 0] = math.log(max(float(lp), 1e-10))

                        with torch.no_grad():
                            lo_log_probs = lo_reranker(stance_b, action_feats)
                            lo_idx = int(lo_log_probs[0].argmax().item())

                        lo_chosen = list(pool[lo_idx][0])
                        lo_lp     = float(pool[lo_idx][1])

                        # Find human orders in the pool; record Cicero's BP prob and lo's prob
                        human_fs = frozenset(human_orders)
                        human_pool_idx = next(
                            (k for k, (act, _) in enumerate(pool) if frozenset(act) == human_fs),
                            None,
                        )
                        human_in_pool      = int(human_pool_idx is not None)
                        cicero_prob_human  = float(pool[human_pool_idx][1]) if human_pool_idx is not None else 0.0
                        lo_prob_human      = float(lo_log_probs[0, human_pool_idx].exp().item()) if human_pool_idx is not None else 0.0

                        lo_agrees_cicero    = int(frozenset(lo_chosen)  == frozenset(cicero_top1))
                        lo_agrees_human     = int(frozenset(lo_chosen)  == human_fs)
                        cicero_agrees_human = int(frozenset(cicero_top1) == human_fs)

                        totals["lo_cicero"]    += lo_agrees_cicero
                        totals["lo_human"]     += lo_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs           = dipcc_game.get_state()
                        _next_ph      = _next_M_map.get(ph)
                        _next_sr      = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha   = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc  = _per_opp_conflict(human_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc  = _per_opp_conflict(cicero_top1,  power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _loc = _per_opp_conflict(lo_chosen,    power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":             game_id,
                            "phase":               ph,
                            "power":               power,
                            "human_orders":        ";".join(sorted(human_orders)),
                            "cicero_top1":         ";".join(sorted(cicero_top1)),
                            "lo_chosen":           ";".join(sorted(lo_chosen)),
                            "cicero_lp":           f"{cicero_lp:.4f}",
                            "lo_lp":               f"{lo_lp:.4f}",
                            "human_in_pool":       human_in_pool,
                            "cicero_prob_human":   f"{cicero_prob_human:.4f}",
                            "lo_prob_human":       f"{lo_prob_human:.4f}",
                            "lo_agrees_cicero":    lo_agrees_cicero,
                            "lo_agrees_human":     lo_agrees_human,
                            "cicero_agrees_human": cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":  _hc["allied"][p]  for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}": _hc["hostile"][p] for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":  _cc["allied"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}": _cc["hostile"][p] for p in _ALL_POWERS_LIST},
                            **{f"lo_allied_conflict_{p}":  _loc["allied"][p]  for p in _ALL_POWERS_LIST},
                            **{f"lo_hostile_conflict_{p}": _loc["hostile"][p] for p in _ALL_POWERS_LIST},
                        })

                # Advance dipcc game
                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "lo_agrees_cicero":    totals["lo_cicero"]    / n,
        "lo_agrees_human":     totals["lo_human"]     / n,
        "cicero_agrees_human": totals["cicero_human"] / n,
        "n":                   totals["n"],
    }
    logger.info(
        "[lo_eval] n=%d  lo_vs_cicero=%.3f  lo_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["lo_agrees_cicero"], rates["lo_agrees_human"], rates["cicero_agrees_human"],
    )
    return rates


# ── hi-policy stance prediction lookup ───────────────────────────────────────

def build_stance_pred_lookup(
    net: nn.Module,
    examples: List[Dict],
    model_version: str,
    device: torch.device,
) -> Dict:
    """
    Run the hi policy net over examples and return a lookup:
        (game_id, phase, power) → {opp: alpha_next_pred}

    Used to attach stance_pred to lo/CD eval CSV rows.
    """
    lookup: Dict = {}
    batch_size = 128
    net.eval()
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start: start + batch_size]
            states, stances, third, _targets, _mask = _make_batch(batch, model_version, device)
            mu, _ = net(states, stances, third)
            mu_np = mu.cpu().numpy()
            for b_idx, ex in enumerate(batch):
                power   = ex["power"]
                own_idx = POWER_TO_INDEX.get(power)
                alpha_cur = ex.get("alpha_cur", {})
                preds: Dict[str, float] = {}
                for opp_idx in range(7):
                    if opp_idx == own_idx:
                        continue
                    opp = INDEX_TO_POWER.get(opp_idx)
                    if opp is None:
                        continue
                    a_cur = alpha_cur.get(opp)
                    if a_cur is None:
                        continue
                    delta_pred = float(mu_np[b_idx, opp_idx])
                    preds[opp] = _sigmoid(alpha_to_logit(a_cur) + delta_pred * DELTA_ALPHA_SCALE)
                lookup[(ex["game_id"], ex["phase"], power)] = preds
    net.train()
    return lookup


def _fmt_stance(d: Optional[Dict[str, float]]) -> str:
    if not d:
        return ""
    return ";".join(f"{p}:{v:.3f}" for p, v in sorted(d.items()))


# ── constrained decoding evaluation ──────────────────────────────────────────

def eval_cd_policy(
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    For each movement phase in each game, run decode_with_resampling (stance-conditioned
    constrained decoding over Cicero's LSTM decoder) and compare to Cicero top-1 and human.

    No lo_reranker required — compares stance-based CD vs vanilla Cicero vs human.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of
    from run_bots_with_stance_training import _make_cicero_batch, _decode_idxs_to_order_list
    from stance_policy_nets import ConstrainedDecoder

    cd = ConstrainedDecoder()
    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model

    totals = {"cd_cicero": 0, "cd_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CD_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history  = g.get("order_history", {})
            sh             = g.get("stance_history", {})
            is_bot         = g.get("is_bot", {})
            human_powers   = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases     = list(order_history.keys())
            _next_M_map    = _build_next_M_map(all_phases)

            from run_bots_with_SL_training import stance_to_alpha as _s2a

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw = sh.get(ph, {}).get(power)
                        if stance_raw is None:
                            continue
                        human_orders = orders_by_power.get(power, [])
                        if not human_orders:
                            continue

                        # Use μ^hi predicted stance (α_next) to condition constrained decoder
                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue  # skip if no prediction available

                        # Cicero top-1 from BP policy (for comparison baseline)
                        try:
                            player = Player(cicero_agent, power)
                            pov = game_from_view_of(dipcc_game, power)
                            bp = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])
                        except Exception as e:
                            logger.warning("[cd_eval] %s %s %s: BP policy failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue

                        cicero_top1 = list(pool[0][0])

                        # Constrained decoding via Cicero's LSTM decoder
                        try:
                            _cd_centers  = dipcc_game.get_state().get("centers", {})
                            _cd_dead     = {p for p in POWERS if p != power and not _cd_centers.get(p)}
                            _cd_stance   = {opp: (0.5 if opp in _cd_dead else v) for opp, v in pred_stance.items()}
                            pov = game_from_view_of(dipcc_game, power)
                            loc_power_map = ConstrainedDecoder._build_loc_power(pov)
                            cd_batch = _make_cicero_batch(wrapper, pov, has_press=True, agent_power=power)
                            cd_idxs  = cd.decode_with_resampling(
                                wrapper, cd_batch, loc_power_map,
                                _cd_stance, power, POWER_TO_INDEX[power],
                            )
                            cd_orders = _decode_idxs_to_order_list(cd_idxs[0])
                        except Exception as e:
                            logger.warning("[cd_eval] %s %s %s: CD failed: %s — using cicero_top1", game_id, ph, power, e)
                            cd_orders = cicero_top1

                        human_fs            = frozenset(human_orders)
                        cd_agrees_cicero    = int(frozenset(cd_orders)  == frozenset(cicero_top1))
                        cd_agrees_human     = int(frozenset(cd_orders)  == human_fs)
                        cicero_agrees_human = int(frozenset(cicero_top1) == human_fs)

                        totals["cd_cicero"]    += cd_agrees_cicero
                        totals["cd_human"]     += cd_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs           = dipcc_game.get_state()
                        _next_ph      = _next_M_map.get(ph)
                        _next_sr      = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha   = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc  = _per_opp_conflict(human_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc  = _per_opp_conflict(cicero_top1,  power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cdc = _per_opp_conflict(cd_orders,    power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":             game_id,
                            "phase":               ph,
                            "power":               power,
                            "human_orders":        ";".join(sorted(human_orders)),
                            "cicero_top1":         ";".join(sorted(cicero_top1)),
                            "cd_chosen":           ";".join(sorted(cd_orders)),
                            "cd_agrees_cicero":    cd_agrees_cicero,
                            "cd_agrees_human":     cd_agrees_human,
                            "cicero_agrees_human": cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":  _hc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}": _hc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":  _cc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}": _cc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cd_allied_conflict_{p}":  _cdc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cd_hostile_conflict_{p}": _cdc["hostile"][p]  for p in _ALL_POWERS_LIST},
                        })

                # Advance dipcc game
                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "cd_agrees_cicero":    totals["cd_cicero"]    / n,
        "cd_agrees_human":     totals["cd_human"]     / n,
        "cicero_agrees_human": totals["cicero_human"] / n,
        "n":                   totals["n"],
    }
    logger.info(
        "[cd_eval] n=%d  cd_vs_cicero=%.3f  cd_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["cd_agrees_cicero"], rates["cd_agrees_human"], rates["cicero_agrees_human"],
    )
    return rates


def eval_cd2_policy(
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    top_k: int = 10,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    CD2: apply stance constraints as a hard filter on the BP top-k pool, pick the
    highest-prob allowed candidate.  No LSTM re-decode — directly comparable to lo eval.

    Uses μ^hi predicted stance (stance_pred_lookup) as the constraint input.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of
    from stance_policy_nets import ConstrainedDecoder

    cd = ConstrainedDecoder()
    totals = {"cd2_cicero": 0, "cd2_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CD2_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history  = g.get("order_history", {})
            sh             = g.get("stance_history", {})
            is_bot         = g.get("is_bot", {})
            human_powers   = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases     = list(order_history.keys())
            _next_M_map    = _build_next_M_map(all_phases)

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw = sh.get(ph, {}).get(power)
                        if stance_raw is None:
                            continue
                        human_orders = orders_by_power.get(power, [])
                        if not human_orders:
                            continue

                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue

                        try:
                            player = Player(cicero_agent, power)
                            pov = game_from_view_of(dipcc_game, power)
                            bp = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])[:top_k]
                        except Exception as e:
                            logger.warning("[cd2_eval] %s %s %s: BP policy failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue

                        cicero_top1 = list(pool[0][0])

                        # Hard-filter pool by stance constraints, pick highest-prob allowed
                        _cd2_centers = dipcc_game.get_state().get("centers", {})
                        _cd2_dead    = {p for p in POWERS if p != power and not _cd2_centers.get(p)}
                        constraints = cd._classify_constraints(
                            {opp: (0.5 if opp in _cd2_dead else v)
                             for opp, v in pred_stance.items() if opp != power}
                        )
                        loc_power = ConstrainedDecoder._build_loc_power(
                            game_from_view_of(dipcc_game, power)
                        )
                        allowed = [
                            (ords, lp) for ords, lp in pool
                            if all(cd._order_allowed(o, constraints, loc_power) for o in ords)
                        ]
                        cd2_orders = list((allowed or pool)[0][0])

                        human_fs             = frozenset(human_orders)
                        cd2_agrees_cicero    = int(frozenset(cd2_orders) == frozenset(cicero_top1))
                        cd2_agrees_human     = int(frozenset(cd2_orders) == human_fs)
                        cicero_agrees_human  = int(frozenset(cicero_top1) == human_fs)

                        totals["cd2_cicero"]   += cd2_agrees_cicero
                        totals["cd2_human"]    += cd2_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs           = dipcc_game.get_state()
                        _next_ph      = _next_M_map.get(ph)
                        _next_sr      = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha   = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc   = _per_opp_conflict(human_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc   = _per_opp_conflict(cicero_top1,  power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cd2c = _per_opp_conflict(cd2_orders,   power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":            game_id,
                            "phase":              ph,
                            "power":              power,
                            "human_orders":       ";".join(sorted(human_orders)),
                            "cicero_top1":        ";".join(sorted(cicero_top1)),
                            "cd2_chosen":         ";".join(sorted(cd2_orders)),
                            "n_pool":             len(pool),
                            "n_allowed":          len(allowed),
                            "cd2_agrees_cicero":  cd2_agrees_cicero,
                            "cd2_agrees_human":   cd2_agrees_human,
                            "cicero_agrees_human": cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":  _hc["allied"][p]    for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}": _hc["hostile"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":  _cc["allied"][p]    for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}": _cc["hostile"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cd2_allied_conflict_{p}":  _cd2c["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cd2_hostile_conflict_{p}": _cd2c["hostile"][p]  for p in _ALL_POWERS_LIST},
                        })

                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "cd2_agrees_cicero":   totals["cd2_cicero"]   / n,
        "cd2_agrees_human":    totals["cd2_human"]    / n,
        "cicero_agrees_human": totals["cicero_human"] / n,
        "n":                   totals["n"],
    }
    logger.info(
        "[cd2_eval] n=%d  cd2_vs_cicero=%.3f  cd2_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["cd2_agrees_cicero"], rates["cd2_agrees_human"], rates["cicero_agrees_human"],
    )
    return rates


def eval_lstm_ft_policy(
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    adapter_path: str,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Eval using StanceLSTMAdapter: Cicero LSTM + learned logit adjustments, greedy decode.
    Uses μ^hi predicted stance (stance_pred_lookup) as conditioning input.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of
    from run_bots_with_stance_training import _make_cicero_batch, _decode_idxs_to_order_list
    from stance_policy_nets import StanceLSTMAdapter, ConstrainedDecoder

    adapter = StanceLSTMAdapter.load(adapter_path, device)
    adapter.eval()
    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model

    totals = {"ft_cicero": 0, "ft_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LSTM_FT_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history  = g.get("order_history", {})
            sh             = g.get("stance_history", {})
            is_bot         = g.get("is_bot", {})
            human_powers   = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases     = list(order_history.keys())
            _next_M_map    = _build_next_M_map(all_phases)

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw   = sh.get(ph, {}).get(power)
                        human_orders = orders_by_power.get(power, [])
                        if stance_raw is None or not human_orders:
                            continue

                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue

                        # Cicero top-1 baseline
                        try:
                            player = Player(cicero_agent, power)
                            pov    = game_from_view_of(dipcc_game, power)
                            bp     = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])
                        except Exception as e:
                            logger.warning("[lstm_ft_eval] %s %s %s: BP failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue
                        cicero_top1 = list(pool[0][0])

                        # LSTM adapter decode — conflict uses next movement phase's stance
                        try:
                            _ft_centers   = dipcc_game.get_state().get("centers", {})
                            _ft_dead      = {p for p in POWERS if p != power and not _ft_centers.get(p)}
                            _ft_stance    = {opp: (0.5 if opp in _ft_dead else v) for opp, v in pred_stance.items()}
                            pov       = game_from_view_of(dipcc_game, power)
                            loc_power = ConstrainedDecoder._build_loc_power(pov)
                            cd_batch  = _make_cicero_batch(wrapper, pov, has_press=True, agent_power=power)
                            idxs      = adapter.decode_with_adapter(
                                wrapper, cd_batch, loc_power,
                                _ft_stance, power, POWER_TO_INDEX[power],
                                greedy=True,
                            )
                            ft_orders = _decode_idxs_to_order_list(idxs[0])
                        except Exception as e:
                            logger.warning("[lstm_ft_eval] %s %s %s: adapter decode failed: %s — using cicero_top1", game_id, ph, power, e)
                            ft_orders = cicero_top1

                        human_fs              = frozenset(human_orders)
                        ft_agrees_cicero      = int(frozenset(ft_orders) == frozenset(cicero_top1))
                        ft_agrees_human       = int(frozenset(ft_orders) == human_fs)
                        cicero_agrees_human   = int(frozenset(cicero_top1) == human_fs)

                        totals["ft_cicero"]    += ft_agrees_cicero
                        totals["ft_human"]     += ft_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs           = dipcc_game.get_state()
                        _next_ph      = _next_M_map.get(ph)
                        _next_sr      = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha   = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc  = _per_opp_conflict(human_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc  = _per_opp_conflict(cicero_top1,  power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _ftc = _per_opp_conflict(ft_orders,    power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":               game_id,
                            "phase":                 ph,
                            "power":                 power,
                            "human_orders":          ";".join(sorted(human_orders)),
                            "cicero_top1":           ";".join(sorted(cicero_top1)),
                            "lstm_ft_chosen":        ";".join(sorted(ft_orders)),
                            "lstm_ft_agrees_cicero": ft_agrees_cicero,
                            "lstm_ft_agrees_human":  ft_agrees_human,
                            "cicero_agrees_human":   cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":  _hc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}": _hc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":  _cc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}": _cc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"ft_allied_conflict_{p}":  _ftc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"ft_hostile_conflict_{p}": _ftc["hostile"][p]  for p in _ALL_POWERS_LIST},
                        })

                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "lstm_ft_agrees_cicero": totals["ft_cicero"]    / n,
        "lstm_ft_agrees_human":  totals["ft_human"]     / n,
        "cicero_agrees_human":   totals["cicero_human"] / n,
        "n":                     totals["n"],
    }
    logger.info(
        "[lstm_ft_eval] n=%d  ft_vs_cicero=%.3f  ft_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["lstm_ft_agrees_cicero"], rates["lstm_ft_agrees_human"],
        rates["cicero_agrees_human"],
    )
    return rates


# ── LSTM LoRA (CiceroLSTMTuner) eval ─────────────────────────────────────────

def eval_lstm_lora_policy(
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    lora_path: str,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Eval using CiceroLSTMTuner (LoRA): frozen Cicero LSTM + stance-conditioned logit adapter.
    Uses μ^hi predicted stance (stance_pred_lookup) as conditioning input.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of
    from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY
    from run_bots_with_stance_training import _make_cicero_batch, POWER_TO_INDEX
    from cicero_lora import load_tuner, POWERS_ORDER as _LORA_POWERS

    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model
    tuner = load_tuner(wrapper, lora_path)
    tuner.eval()

    totals = {"ft_cicero": 0, "ft_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=LSTM_LORA_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history = g.get("order_history", {})
            sh            = g.get("stance_history", {})
            is_bot        = g.get("is_bot", {})
            human_powers  = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases    = list(order_history.keys())
            _next_M_map   = _build_next_M_map(all_phases)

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw   = sh.get(ph, {}).get(power)
                        human_orders = orders_by_power.get(power, [])
                        if stance_raw is None or not human_orders:
                            continue

                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue

                        # Cicero top-1 baseline
                        try:
                            player = Player(cicero_agent, power)
                            pov    = game_from_view_of(dipcc_game, power)
                            bp     = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])
                        except Exception as e:
                            logger.warning("[lora_eval] %s %s %s: BP failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue
                        cicero_top1 = list(pool[0][0])

                        # LoRA decode
                        try:
                            centers   = dipcc_game.get_state().get("centers", {})
                            dead_opps = {p for p in POWERS if p != power and not centers.get(p)}
                            stance_input = {
                                p: (0.5 if p in dead_opps else float(pred_stance.get(p, 0.5)))
                                for p in _LORA_POWERS
                            }
                            pov   = game_from_view_of(dipcc_game, power)
                            batch = _make_cicero_batch(wrapper, pov, has_press=True, agent_power=power)
                            our_idx = POWER_TO_INDEX[power]
                            with torch.no_grad():
                                model_out = wrapper.model(
                                    **batch, temperature=1.0, top_p=1.0, need_value=False,
                                )
                            is_all = model_out[2].dim() == 4
                            tuner.set_stance(stance_input, _LORA_POWERS)
                            lora_logits_all = tuner.adjust_logits_for_power(
                                model_out[2], batch["x_possible_actions"], our_idx, is_all,
                            )
                            tuner.clear_stance()
                            lora_logits = lora_logits_all[:, our_idx] if is_all else lora_logits_all
                            _, S_l, C_l = lora_logits.shape
                            cands_all = batch["x_possible_actions"]
                            cands_p = (
                                cands_all[:, our_idx, :S_l, :C_l] if is_all
                                else cands_all[:, :S_l, :C_l]
                            )
                            lora_chosen = []
                            for _s in range(S_l):
                                _lg = lora_logits[0, _s]
                                _cs = cands_p[0, _s]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                lora_chosen.append(
                                    int(_cs[int(_lg.masked_fill(~_vm, -1e9).argmax().item())].item())
                                )
                            ft_orders = [
                                ORDER_VOCABULARY[g] for g in lora_chosen
                                if 0 <= g < len(ORDER_VOCABULARY)
                            ]

                            # Base Cicero LSTM greedy decode (no adapter)
                            lstm_raw_logits = (
                                model_out[2][:, our_idx] if is_all else model_out[2]
                            )  # [1, S, C]
                            _, S_b, C_b = lstm_raw_logits.shape
                            cands_p_base = (
                                cands_all[:, our_idx, :S_b, :C_b] if is_all
                                else cands_all[:, :S_b, :C_b]
                            )
                            lstm_base_ids = []
                            for _s in range(S_b):
                                _lg = lstm_raw_logits[0, _s]
                                _cs = cands_p_base[0, _s]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                lstm_base_ids.append(
                                    int(_cs[int(_lg.masked_fill(~_vm, -1e9).argmax().item())].item())
                                )
                            cicero_lstm_orders = [
                                ORDER_VOCABULARY[g] for g in lstm_base_ids
                                if 0 <= g < len(ORDER_VOCABULARY)
                            ]
                        except Exception as e:
                            tuner.clear_stance()
                            logger.warning("[lora_eval] %s %s %s: lora decode failed: %s — using cicero_top1",
                                           game_id, ph, power, e)
                            ft_orders = cicero_top1
                            cicero_lstm_orders = cicero_top1

                        human_fs            = frozenset(human_orders)
                        ft_agrees_cicero    = int(frozenset(ft_orders) == frozenset(cicero_top1))
                        ft_agrees_human     = int(frozenset(ft_orders) == human_fs)
                        cicero_agrees_human = int(frozenset(cicero_top1) == human_fs)

                        totals["ft_cicero"]    += ft_agrees_cicero
                        totals["ft_human"]     += ft_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs           = dipcc_game.get_state()
                        _next_ph      = _next_M_map.get(ph)
                        _next_sr      = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha   = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc  = _per_opp_conflict(human_orders,      power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc  = _per_opp_conflict(cicero_top1,        power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _ftc = _per_opp_conflict(ft_orders,          power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _lc  = _per_opp_conflict(cicero_lstm_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":               game_id,
                            "phase":                 ph,
                            "power":                 power,
                            "human_orders":          ";".join(sorted(human_orders)),
                            "cicero_top1":           ";".join(sorted(cicero_top1)),
                            "cicero_lstm_chosen":    ";".join(sorted(cicero_lstm_orders)),
                            "lstm_ft_chosen":        ";".join(sorted(ft_orders)),
                            "lstm_ft_agrees_cicero": ft_agrees_cicero,
                            "lstm_ft_agrees_human":  ft_agrees_human,
                            "cicero_agrees_human":   cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":        _hc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}":       _hc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":       _cc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}":      _cc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"ft_allied_conflict_{p}":           _ftc["allied"][p]  for p in _ALL_POWERS_LIST},
                            **{f"ft_hostile_conflict_{p}":          _ftc["hostile"][p] for p in _ALL_POWERS_LIST},
                            **{f"cicero_lstm_allied_conflict_{p}":  _lc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_lstm_hostile_conflict_{p}": _lc["hostile"][p]  for p in _ALL_POWERS_LIST},
                        })

                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "lstm_ft_agrees_cicero": totals["ft_cicero"]    / n,
        "lstm_ft_agrees_human":  totals["ft_human"]     / n,
        "cicero_agrees_human":   totals["cicero_human"] / n,
        "n":                     totals["n"],
    }
    logger.info(
        "[lora_eval] n=%d  ft_vs_cicero=%.3f  ft_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["lstm_ft_agrees_cicero"], rates["lstm_ft_agrees_human"],
        rates["cicero_agrees_human"],
    )
    return rates


# ── CiceroFullTuner eval ─────────────────────────────────────────────────────

def eval_full_tuner_policy(
    cicero_agent: Any,
    game_paths: List[str],
    csv_path: str,
    full_tuner_path: str,
    device: torch.device = torch.device("cpu"),
    stance_pred_lookup: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    Eval using CiceroFullTuner: pass-1 (fp16 no_grad forward to capture LSTM inputs)
    then pass-2 (fp32 LSTM + stance adapter, greedy decode).
    Uses μ^hi predicted stance (stance_pred_lookup) as conditioning input.
    """
    from fairdiplomacy.pydipcc import Game
    from fairdiplomacy.agents.player import Player
    from fairdiplomacy.utils.game import game_from_view_of
    from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY
    from run_bots_with_stance_training import _make_cicero_batch, POWER_TO_INDEX
    from cicero_lora import load_full_tuner, POWERS_ORDER as _FT_POWERS

    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model
    tuner = load_full_tuner(wrapper, full_tuner_path)
    tuner.to(device).eval()

    totals = {"ft_cicero": 0, "ft_human": 0, "cicero_human": 0, "n": 0}

    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FULL_TUNER_CSV_FIELDS)
        writer.writeheader()

        for path in game_paths:
            with open(path) as f:
                g = json.load(f)
            game_id = os.path.basename(path)

            order_history = g.get("order_history", {})
            sh            = g.get("stance_history", {})
            is_bot        = g.get("is_bot", {})
            human_powers  = {p for p, bots in is_bot.items() if not bots.get(p, True)}
            all_phases    = list(order_history.keys())
            _next_M_map   = _build_next_M_map(all_phases)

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

                orders_by_power = order_history.get(ph, {})

                if ph.endswith("M") and ph in sh:
                    for power in human_powers:
                        stance_raw   = sh.get(ph, {}).get(power)
                        human_orders = orders_by_power.get(power, [])
                        if stance_raw is None or not human_orders:
                            continue

                        pred_stance = (
                            stance_pred_lookup.get((game_id, ph, power))
                            if stance_pred_lookup else None
                        )
                        if pred_stance is None:
                            continue

                        # Cicero BP top-1 baseline
                        try:
                            player = Player(cicero_agent, power)
                            pov    = game_from_view_of(dipcc_game, power)
                            bp     = cicero_agent.get_plausible_orders_policy(
                                pov, agent_power=power, agent_state=player.state
                            )
                            pool = sorted(bp.get(power, {}).items(), key=lambda kv: -kv[1])
                        except Exception as e:
                            logger.warning("[full_tuner_eval] %s %s %s: BP failed: %s", game_id, ph, power, e)
                            pool = []

                        if not pool:
                            continue
                        cicero_top1 = list(pool[0][0])

                        # FullTuner two-pass greedy decode
                        try:
                            centers   = dipcc_game.get_state().get("centers", {})
                            dead_opps = {p for p in POWERS if p != power and not centers.get(p)}
                            stance_input = {
                                p: (0.5 if p in dead_opps else float(pred_stance.get(p, 0.5)))
                                for p in _FT_POWERS
                            }
                            our_idx = POWER_TO_INDEX[power]
                            pov     = game_from_view_of(dipcc_game, power)
                            batch   = _make_cicero_batch(wrapper, pov, has_press=True, agent_power=power)

                            tuner.set_stance(stance_input, _FT_POWERS)
                            inputs_cpu = tuner.run_pass1(wrapper, batch, our_idx)
                            if inputs_cpu is None:
                                tuner.clear_stance()
                                ft_orders = cicero_top1
                            else:
                                with torch.no_grad():
                                    proxy = tuner.run_pass2(
                                        inputs_cpu,
                                        batch["x_possible_actions"],
                                        our_idx,
                                        device,
                                    )
                                tuner.clear_stance()

                                if proxy is None:
                                    ft_orders = cicero_top1
                                else:
                                    is_all = (batch["x_possible_actions"].dim() == 4)
                                    cands_all = batch["x_possible_actions"]
                                    _, S_p, C_p = proxy.shape
                                    cands_p = (
                                        cands_all[:, our_idx, :S_p, :C_p] if is_all
                                        else cands_all[:, :S_p, :C_p]
                                    )
                                    chosen_ids = []
                                    for _s in range(S_p):
                                        _lg = proxy[0, _s]
                                        _cs = cands_p[0, _s]
                                        _vm = _cs >= 0
                                        if not _vm.any():
                                            break
                                        chosen_ids.append(
                                            int(_cs[int(_lg.masked_fill(~_vm, -1e9).argmax().item())].item())
                                        )
                                    ft_orders = [
                                        ORDER_VOCABULARY[g] for g in chosen_ids
                                        if 0 <= g < len(ORDER_VOCABULARY)
                                    ] or cicero_top1
                        except Exception as e:
                            tuner.clear_stance()
                            logger.warning("[full_tuner_eval] %s %s %s: decode failed: %s — using cicero_top1",
                                           game_id, ph, power, e)
                            ft_orders = cicero_top1

                        human_fs              = frozenset(human_orders)
                        ft_agrees_cicero      = int(frozenset(ft_orders) == frozenset(cicero_top1))
                        ft_agrees_human       = int(frozenset(ft_orders) == human_fs)
                        cicero_agrees_human   = int(frozenset(cicero_top1) == human_fs)

                        totals["ft_cicero"]    += ft_agrees_cicero
                        totals["ft_human"]     += ft_agrees_human
                        totals["cicero_human"] += cicero_agrees_human
                        totals["n"]            += 1

                        _gs         = dipcc_game.get_state()
                        _next_ph    = _next_M_map.get(ph)
                        _next_sr    = sh.get(_next_ph, {}).get(power) if _next_ph else None
                        _next_alpha = _to_true_alpha(_next_sr) if _next_sr else _ZERO_CONFLICT
                        _hc  = _per_opp_conflict(human_orders, power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _cc  = _per_opp_conflict(cicero_top1,  power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT
                        _ftc = _per_opp_conflict(ft_orders,    power, _next_alpha, _gs) if _next_sr else _ZERO_CONFLICT

                        writer.writerow({
                            "game_id":                  game_id,
                            "phase":                    ph,
                            "power":                    power,
                            "human_orders":             ";".join(sorted(human_orders)),
                            "cicero_top1":              ";".join(sorted(cicero_top1)),
                            "full_tuner_chosen":        ";".join(sorted(ft_orders)),
                            "full_tuner_agrees_cicero": ft_agrees_cicero,
                            "full_tuner_agrees_human":  ft_agrees_human,
                            "cicero_agrees_human":      cicero_agrees_human,
                            **{f"human_allied_conflict_{p}":  _hc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"human_hostile_conflict_{p}": _hc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"cicero_allied_conflict_{p}":  _cc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"cicero_hostile_conflict_{p}": _cc["hostile"][p]  for p in _ALL_POWERS_LIST},
                            **{f"ft_allied_conflict_{p}":  _ftc["allied"][p]   for p in _ALL_POWERS_LIST},
                            **{f"ft_hostile_conflict_{p}": _ftc["hostile"][p]  for p in _ALL_POWERS_LIST},
                        })

                for pw, ords in orders_by_power.items():
                    try:
                        dipcc_game.set_orders(pw, ords)
                    except Exception:
                        pass
                    dipcc_game.process()
                if dipcc_game.get_current_phase() == "COMPLETED":
                    break

    n = max(totals["n"], 1)
    rates = {
        "full_tuner_agrees_cicero": totals["ft_cicero"]    / n,
        "full_tuner_agrees_human":  totals["ft_human"]     / n,
        "cicero_agrees_human":      totals["cicero_human"] / n,
        "n":                        totals["n"],
    }
    logger.info(
        "[full_tuner_eval] n=%d  ft_vs_cicero=%.3f  ft_vs_human=%.3f  cicero_vs_human=%.3f",
        totals["n"], rates["full_tuner_agrees_cicero"], rates["full_tuner_agrees_human"],
        rates["cicero_agrees_human"],
    )
    return rates


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game_dir",  required=True,
                        help="Directory of old-format game JSONs (24 games)")
    parser.add_argument("--out_dir",   default="fairdiplomacy_external/out/stance_train/SL",
                        help="Root SL output dir (contains v1/, v4_cicero_text/, etc.)")
    parser.add_argument("--log_csv",   default="fairdiplomacy_external/out/eval_sl_detail.csv",
                        help="Path for per-opponent detail CSV")
    parser.add_argument("--model_versions", nargs="+",
                        default=["v1", "v4_cicero_text", "v5_convokit_no_AMR"],
                        help="SL model versions to evaluate; checkpoint at {out_dir}/{mv}/sl_policy.pt")
    parser.add_argument("--rl_out_dir", default=None,
                        help="Root RL output dir (parent of RL_v1/, RL_v4_cicero_text/, etc.). "
                             "Defaults to the parent of --out_dir.")
    parser.add_argument("--rl_models", nargs="*", default=[],
                        help="RL checkpoints to evaluate, as model_version:exp_name pairs "
                             "(e.g. v1:fullexp4-press-v1). Checkpoint resolved as "
                             "{rl_out_dir}/RL_{mv}/{exp_name}.pt")
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all",
                        help="Which split to evaluate (uses same seed/fracs as SL training)")
    parser.add_argument("--seed",      type=int,   default=12,  help="Split seed (match training)")
    parser.add_argument("--val_frac",  type=float, default=0.2, help="Val fraction (match training)")
    parser.add_argument("--test_frac", type=float, default=0.2, help="Test fraction (match training)")
    parser.add_argument("--game_ids",  nargs="+",  default=None,
                        help="Explicit game filenames to eval, e.g. AIGame_1.json AIGame_3.json "
                             "(overrides --split)")
    parser.add_argument("--lo_ckpt",  default=None,
                        help="Path to lo_reranker checkpoint (key 'lo_reranker' in .pt). "
                             "If set, runs lo policy eval and writes --lo_csv.")
    parser.add_argument("--lo_csv",   default=None,
                        help="Output CSV for lo policy eval (default: --log_csv with _lo suffix)")
    parser.add_argument("--lo_top_k", type=int, default=10,
                        help="Number of Cicero BP candidates to pass to lo_reranker (default: 10)")
    parser.add_argument("--lstm_adapter_path", default=None,
                        help="Path to StanceLSTMAdapter .pt checkpoint (from finetune_lstm_adapter.py). "
                             "If set, runs lstm_ft eval for each RL checkpoint that has no lo_reranker.")
    parser.add_argument("--lstm_lora_path", default=None,
                        help="Path to CiceroLSTMTuner .pt checkpoint (from finetune_lstm_adapter.py "
                             "--use_tuner). If set, runs lora eval for each RL checkpoint that has no "
                             "lo_reranker.")
    parser.add_argument("--lstm_full_tuner_path", default=None,
                        help="Path to CiceroFullTuner _full_tuner.pt checkpoint. "
                             "If set, runs full_tuner eval. Auto-detected for RL checkpoints "
                             "whose label contains 'ft_full' (looks for <ckpt>_full_tuner.pt).")
    args = parser.parse_args()

    rl_out_dir = args.rl_out_dir or os.path.dirname(args.out_dir.rstrip("/"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Match training script: plain lexicographic sort (not numeric) so split is reproducible
    all_game_paths = sorted(glob.glob(os.path.join(args.game_dir, "*.json")))
    logger.info("Found %d game files in %s", len(all_game_paths), args.game_dir)

    if args.game_ids:
        # Explicit list overrides --split
        keep = set(args.game_ids)
        logger.info("--game_ids override: %d games: %s", len(keep), sorted(keep))
    else:
        # Reproduce the same train/val/test split as SL training (same lexicographic sort + seed)
        game_ids = [os.path.basename(p) for p in all_game_paths]
        rng = random.Random(args.seed)
        rng.shuffle(game_ids)
        n        = len(game_ids)
        n_test   = max(1, round(n * args.test_frac))
        n_val    = max(1, round(n * args.val_frac))
        test_ids  = set(game_ids[:n_test])
        valid_ids = set(game_ids[n_test : n_test + n_val])
        train_ids = set(game_ids[n_test + n_val:])

        if args.split == "test":
            keep = test_ids
        elif args.split == "val":
            keep = valid_ids
        elif args.split == "train":
            keep = train_ids
        else:
            keep = set(game_ids)

        logger.info("Split=%s (seed=%d) → %d/%d games: %s",
                    args.split, args.seed, len(keep), len(all_game_paths), sorted(keep))

    game_paths = [p for p in all_game_paths if os.path.basename(p) in keep]

    os.makedirs(os.path.dirname(args.log_csv), exist_ok=True)
    csv_fields = [
        "model", "game_id", "phase", "power", "opponent",
        "alpha_cur", "alpha_next", "alpha_next_pred", "cicero_stance_pred",
        "delta_actual", "delta_pred", "pred_std",
        "err_alpha", "direction_ok", "step_nll",
    ]

    # Build lookups from ALL games so cached examples can always look up.
    # cicero_stance_lookup: heuristic action_based_stance_history (used for cicero_stance_pred column)
    # human_stance_lookup:  real annotations from stance_history 1-5 (used in lo/cd policy evals)
    cicero_stance_lookup = load_cicero_stance_lookup(all_game_paths)
    human_stance_lookup  = load_human_stance_lookup(all_game_paths)

    # Baselines: avg lookup uses all 24 games; baseline examples use the eval subset (game_paths)
    logger.info("Building stance baselines from games...")
    avg_stance_lookup   = build_avg_stance_lookup_from_games(all_game_paths)
    baseline_examples   = build_baseline_examples_from_games(game_paths)

    # Build a unified list of (label, model_version, ckpt_path, cache_dir) for all checkpoints.
    # cache_dir is used for SL caches; RL entries fall back to the SL cache for the same mv.
    eval_targets: List[Tuple[str, str, str, str]] = []
    for mv in args.model_versions:
        eval_targets.append((
            mv,
            mv,
            os.path.join(args.out_dir, mv, "sl_policy.pt"),
            os.path.join(args.out_dir, mv, "game_cache"),
        ))
    for rl_spec in args.rl_models:
        if ":" in rl_spec:
            mv, exp_name = rl_spec.split(":", 1)
        else:
            mv, exp_name = "v1", rl_spec
        ckpt_path = os.path.join(rl_out_dir, f"RL_{mv}", f"{exp_name}.pt")
        if not os.path.exists(ckpt_path):
            backup = os.path.join(rl_out_dir, f"RL_{mv}", "backup_v5", f"{exp_name}.pt")
            if os.path.exists(backup):
                ckpt_path = backup
        # Reuse the SL game_cache for the same model_version when available
        cache_dir = os.path.join(args.out_dir, mv, "game_cache")
        logger.info("RL model %s  →  %s  (cache: %s)", f"rl:{exp_name}", ckpt_path, cache_dir)
        eval_targets.append((f"rl:{exp_name}", mv, ckpt_path, cache_dir))

    results: Dict[str, float] = {}
    # RL checkpoints split by whether they contain lo_reranker — collected during hi eval loop
    lo_ckpt_candidates: List[Tuple[str, str]] = []  # (label, ckpt_path) — have lo_reranker
    cd_ckpt_candidates: List[Tuple[str, str]] = []  # (label, ckpt_path) — no lo_reranker → use CD
    ckpt_pred_lookups: Dict[str, Dict] = {}  # label → {(game_id, phase, power): pred_stance_dict}

    with open(args.log_csv, "w", newline="") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=csv_fields)
        writer.writeheader()

        for label, mv, ckpt_path, cache_dir in eval_targets:

            if not os.path.exists(ckpt_path):
                logger.warning("Checkpoint not found for %s: %s — skipping", label, ckpt_path)
                continue

            # For RL checkpoints: peek for lo_reranker to decide lo eval vs CD eval
            if label.startswith("rl:"):
                _ckpt_keys = torch.load(ckpt_path, map_location="cpu").keys()
                if "lo_reranker" in _ckpt_keys:
                    lo_ckpt_candidates.append((label, ckpt_path))
                    logger.info("[%s] lo_reranker found — will run lo eval", label)
                else:
                    cd_ckpt_candidates.append((label, ckpt_path))
                    logger.info("[%s] no lo_reranker — will run constrained decoding eval", label)

            net = load_checkpoint(ckpt_path, mv, device)

            # ── Load or build examples ────────────────────────────────────────
            cached_pts = sorted(glob.glob(os.path.join(cache_dir, "game_*.pt")))
            keep_ids = None if args.split == "all" else keep
            if cached_pts:
                examples = load_examples_from_cache(cache_dir, len(cached_pts), keep_game_ids=keep_ids)
            else:
                logger.info("[%s] No cache found — building from game JSONs", label)

                bart_encoder:         Optional[BartMessageEncoder]  = None
                cicero_board_encoder: Optional[CiceroBoardEncoder]  = None
                v5_feature_table:     Optional[Dict]               = None

                if needs_bart_text(mv):
                    logger.info("[%s] Loading Cicero press agent for BART encoder...", label)
                    from run_bots_with_stance_training import load_cicero
                    _press = load_cicero()
                    bart_encoder = BartMessageEncoder.from_cicero_agent(_press)
                    logger.info("[%s] BART encoder ready", label)

                if needs_cicero_board(mv):
                    logger.info("[%s] Loading Cicero no-press agent for board encoder...", label)
                    from run_bots_with_stance_training import load_nopress_cicero
                    _nopress = load_nopress_cicero()
                    cicero_board_encoder = CiceroBoardEncoder.from_cicero_agent(_nopress)
                    logger.info("[%s] Cicero board encoder ready (dim=%d)", label, cicero_board_encoder.dim)

                if needs_v5_convokit(mv):
                    logger.info("[%s] Building v5 feature table from old games...", label)
                    tmp_pipeline = f"/tmp/eval_{mv}_pipeline.pkl"
                    tmp_table    = f"/tmp/eval_{mv}_table.pkl"
                    _, v5_feature_table = build_v5_cache_for_all_games(
                        game_paths=game_paths,
                        pipeline_save_path=tmp_pipeline,
                        table_save_path=tmp_table,
                    )
                    logger.info("[%s] v5 feature table ready (%d entries)", label, len(v5_feature_table))

                examples = build_examples(
                    game_paths, mv,
                    bart_encoder=bart_encoder,
                    cicero_board_encoder=cicero_board_encoder,
                    v5_feature_table=v5_feature_table,
                )

                # Free heavy models before next iteration
                bart_encoder         = None
                cicero_board_encoder = None

            if not examples:
                logger.warning("[%s] No examples — skipping", label)
                continue

            logger.info("[%s] Evaluating %d examples...", label, len(examples))
            nll = eval_detailed(net, examples, mv, device,
                                csv_writer=writer,
                                cicero_stance_lookup=cicero_stance_lookup,
                                csv_label=label)
            results[label] = nll
            logger.info("[%s] mean NLL = %.4f", label, nll)
            csv_fh.flush()

            # Build μ^hi stance prediction lookup for lo/CD eval (RL checkpoints only)
            if label.startswith("rl:"):
                logger.info("[%s] Building stance_pred lookup (μ^hi) for lo/CD eval...", label)
                ckpt_pred_lookups[label] = build_stance_pred_lookup(net, examples, mv, device)

        # ── Baseline evals (stance_flat and stance_avg) ───────────────────────
        for bname in ("stance_flat", "stance_avg"):
            if not baseline_examples:
                logger.warning("No baseline examples — skipping %s", bname)
                continue
            logger.info("Running baseline: %s (%d examples)", bname, len(baseline_examples))
            eval_stance_baseline(
                bname, baseline_examples, writer,
                cicero_stance_lookup=cicero_stance_lookup,
                avg_stance_lookup=avg_stance_lookup,
            )
            csv_fh.flush()

    # ── lo policy eval ────────────────────────────────────────────────────────
    # Explicit --lo_ckpt overrides auto-detection; otherwise use all RL checkpoints
    # that were found to contain lo_reranker during the hi eval loop.
    if args.lo_ckpt:
        lo_eval_list = [("lo_explicit", args.lo_ckpt)]
    else:
        lo_eval_list = lo_ckpt_candidates

    lo_results: Dict[str, Dict] = {}
    cicero_agent = None  # load lazily once

    for lo_label, lo_ckpt_path in lo_eval_list:
        lo_csv = args.lo_csv or args.log_csv.replace(".csv", f"_lo_{lo_label}.csv")
        logger.info("[lo_eval:%s] Loading lo_reranker from %s", lo_label, lo_ckpt_path)
        lo_model = load_lo_reranker(lo_ckpt_path, device)

        if cicero_agent is None:
            logger.info("Loading Cicero press agent for lo eval BP policy...")
            from run_bots_with_stance_training import load_cicero
            cicero_agent = load_cicero()

        logger.info("[lo_eval:%s] Running on %d games → %s", lo_label, len(game_paths), lo_csv)
        lo_results[lo_label] = eval_lo_policy(
            lo_reranker=lo_model,
            cicero_agent=cicero_agent,
            game_paths=game_paths,
            csv_path=lo_csv,
            top_k=args.lo_top_k,
            device=device,
            stance_pred_lookup=ckpt_pred_lookups.get(lo_label),
        )

    # ── constrained decoding eval (cd1 — RL checkpoints without lo_reranker) ──────────
    cd_results: Dict[str, Dict] = {}

    for cd_label, _cd_ckpt_path in cd_ckpt_candidates:
        cd_csv = args.log_csv.replace(".csv", f"_cd_{cd_label}.csv")

        if cicero_agent is None:
            logger.info("Loading Cicero press agent for CD eval...")
            from run_bots_with_stance_training import load_cicero
            cicero_agent = load_cicero()

        logger.info("[cd_eval:%s] Running on %d games → %s", cd_label, len(game_paths), cd_csv)
        cd_results[cd_label] = eval_cd_policy(
            cicero_agent=cicero_agent,
            game_paths=game_paths,
            csv_path=cd_csv,
            device=device,
            stance_pred_lookup=ckpt_pred_lookups.get(cd_label),
        )

    # ── constrained decoding 2 eval (cd2 — BP-pool filter, same candidates as cd1) ──
    cd2_results: Dict[str, Dict] = {}

    for cd2_label, _cd2_ckpt_path in cd_ckpt_candidates:
        cd2_csv = args.log_csv.replace(".csv", f"_cd2_{cd2_label}.csv")

        if cicero_agent is None:
            logger.info("Loading Cicero press agent for CD2 eval...")
            from run_bots_with_stance_training import load_cicero
            cicero_agent = load_cicero()

        logger.info("[cd2_eval:%s] Running on %d games → %s", cd2_label, len(game_paths), cd2_csv)
        cd2_results[cd2_label] = eval_cd2_policy(
            cicero_agent=cicero_agent,
            game_paths=game_paths,
            csv_path=cd2_csv,
            top_k=args.lo_top_k,
            device=device,
            stance_pred_lookup=ckpt_pred_lookups.get(cd2_label),
        )

    # ── LSTM fine-tuned adapter eval ───────────────────────────────────────────
    lstm_ft_results: Dict[str, Dict] = {}

    if args.lstm_adapter_path:
        # Run for each RL checkpoint that had no lo_reranker (same set as cd1/cd2).
        # Fall back to a single "standalone" run (no stance conditioning) if none exist.
        ft_targets = cd_ckpt_candidates if cd_ckpt_candidates else [("standalone", None)]
        for ft_label, _ in ft_targets:
            ft_csv = args.log_csv.replace(".csv", f"_lstm_ft_{ft_label}.csv")

            if cicero_agent is None:
                logger.info("Loading Cicero press agent for lstm_ft eval...")
                from run_bots_with_stance_training import load_cicero
                cicero_agent = load_cicero()

            pred_lookup = ckpt_pred_lookups.get(ft_label) if ft_label != "standalone" else None
            logger.info("[lstm_ft_eval:%s] Running on %d games → %s", ft_label, len(game_paths), ft_csv)
            lstm_ft_results[ft_label] = eval_lstm_ft_policy(
                cicero_agent=cicero_agent,
                game_paths=game_paths,
                csv_path=ft_csv,
                adapter_path=args.lstm_adapter_path,
                device=device,
                stance_pred_lookup=pred_lookup,
            )

    # ── LSTM LoRA (CiceroLSTMTuner) eval ──────────────────────────────────────
    # Each RL run that fine-tunes the lora saves tuner weights as <ckpt>_lora.pt.
    # Only eval a CD checkpoint if its paired _lora.pt exists (or --lstm_lora_path
    # is given as an explicit override for standalone SL-trained lora).
    lora_results: Dict[str, Dict] = {}

    for lora_label, lora_ckpt_path in cd_ckpt_candidates:
        # Only eval checkpoints whose label contains "lora" (i.e. lora-ft runs).
        if "lora" not in lora_label:
            continue
        # Find paired _lora.pt: try direct path, then strip _best suffix as fallback.
        lora_pt = None
        if lora_ckpt_path:
            candidate = lora_ckpt_path.replace(".pt", "_lora.pt")
            if os.path.exists(candidate):
                lora_pt = candidate
            else:
                fallback = lora_ckpt_path.replace("_best.pt", "_lora.pt")
                if fallback != candidate and os.path.exists(fallback):
                    lora_pt = fallback
        if not lora_pt:
            logger.warning("[lora_eval:%s] no _lora.pt found, skipping", lora_label)
            continue

        lora_csv = args.log_csv.replace(".csv", f"_lora_{lora_label}.csv")

        if cicero_agent is None:
            logger.info("Loading Cicero press agent for lora eval...")
            from run_bots_with_stance_training import load_cicero
            cicero_agent = load_cicero()

        logger.info("[lora_eval:%s] lora_pt=%s → %s", lora_label, lora_pt, lora_csv)
        lora_results[lora_label] = eval_lstm_lora_policy(
            cicero_agent=cicero_agent,
            game_paths=game_paths,
            csv_path=lora_csv,
            lora_path=lora_pt,
            device=device,
            stance_pred_lookup=ckpt_pred_lookups.get(lora_label),
        )

    # ── CiceroFullTuner eval ───────────────────────────────────────────────────
    # Auto-detect <ckpt>_full_tuner.pt for RL checkpoints whose label contains
    # "ft_full". --lstm_full_tuner_path overrides for a standalone run.
    full_tuner_results: Dict[str, Dict] = {}

    if args.lstm_full_tuner_path:
        full_tuner_targets = [("standalone", args.lstm_full_tuner_path)]
    else:
        full_tuner_targets = []
        for ft_label, ft_ckpt_path in cd_ckpt_candidates:
            if "ft_full" not in ft_label:
                continue
            full_tuner_pt = None
            if ft_ckpt_path:
                candidate = ft_ckpt_path.replace(".pt", "_full_tuner.pt")
                if os.path.exists(candidate):
                    full_tuner_pt = candidate
                else:
                    fallback = ft_ckpt_path.replace("_best.pt", "_full_tuner.pt")
                    if fallback != candidate and os.path.exists(fallback):
                        full_tuner_pt = fallback
            if not full_tuner_pt:
                logger.warning("[full_tuner_eval:%s] no _full_tuner.pt found, skipping", ft_label)
                continue
            full_tuner_targets.append((ft_label, full_tuner_pt))

    for ft_label, ft_pt in full_tuner_targets:
        ft_csv = args.log_csv.replace(".csv", f"_full_tuner_{ft_label}.csv")

        if cicero_agent is None:
            logger.info("Loading Cicero press agent for full_tuner eval...")
            from run_bots_with_stance_training import load_cicero
            cicero_agent = load_cicero()

        pred_lookup = ckpt_pred_lookups.get(ft_label) if ft_label != "standalone" else None
        logger.info("[full_tuner_eval:%s] ft_pt=%s → %s", ft_label, ft_pt, ft_csv)
        full_tuner_results[ft_label] = eval_full_tuner_policy(
            cicero_agent=cicero_agent,
            game_paths=game_paths,
            csv_path=ft_csv,
            full_tuner_path=ft_pt,
            device=device,
            stance_pred_lookup=pred_lookup,
        )

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("SL + RL Eval Summary (mean NLL on old-format games)")
    print("=" * 50)
    for label, nll in results.items():
        print(f"  {label:40s}  NLL = {nll:.4f}")
    print(f"\nDetailed CSV: {args.log_csv}")
    print("  Baselines included: stance_flat (α_pred=0.5 always), "
          "stance_avg (per-(phase,power,opp) mean across all 24 games)")

    if lo_results:
        print("\n" + "=" * 50)
        print("lo policy Eval Summary")
        print("=" * 50)
        for lo_label, rates in lo_results.items():
            print(f"\n  [{lo_label}]  n={rates['n']}")
            print(f"    lo  agrees cicero:   {rates['lo_agrees_cicero']:.3f}")
            print(f"    lo  agrees human:    {rates['lo_agrees_human']:.3f}")
            print(f"    cicero agrees human: {rates['cicero_agrees_human']:.3f}")

    if cd_results:
        print("\n" + "=" * 50)
        print("Constrained Decoding (cd1 — LSTM re-decode) Eval Summary")
        print("=" * 50)
        for cd_label, rates in cd_results.items():
            print(f"\n  [{cd_label}]  n={rates['n']}")
            print(f"    cd  agrees cicero:   {rates['cd_agrees_cicero']:.3f}")
            print(f"    cd  agrees human:    {rates['cd_agrees_human']:.3f}")
            print(f"    cicero agrees human: {rates['cicero_agrees_human']:.3f}")

    if cd2_results:
        print("\n" + "=" * 50)
        print("Constrained Decoding 2 (cd2 — BP-pool filter) Eval Summary")
        print("=" * 50)
        for cd2_label, rates in cd2_results.items():
            print(f"\n  [{cd2_label}]  n={rates['n']}")
            print(f"    cd2 agrees cicero:   {rates['cd2_agrees_cicero']:.3f}")
            print(f"    cd2 agrees human:    {rates['cd2_agrees_human']:.3f}")
            print(f"    cicero agrees human: {rates['cicero_agrees_human']:.3f}")

    if lstm_ft_results:
        print("\n" + "=" * 50)
        print("LSTM Fine-tuned Adapter Eval Summary")
        print("=" * 50)
        for ft_label, rates in lstm_ft_results.items():
            print(f"\n  [{ft_label}]  n={rates['n']}")
            print(f"    ft   agrees cicero:  {rates['lstm_ft_agrees_cicero']:.3f}")
            print(f"    ft   agrees human:   {rates['lstm_ft_agrees_human']:.3f}")
            print(f"    cicero agrees human: {rates['cicero_agrees_human']:.3f}")

    if lora_results:
        print("\n" + "=" * 50)
        print("LSTM LoRA (CiceroLSTMTuner) Eval Summary")
        print("=" * 50)
        for lora_label, rates in lora_results.items():
            print(f"\n  [{lora_label}]  n={rates['n']}")
            print(f"    lora agrees cicero:  {rates['lstm_ft_agrees_cicero']:.3f}")
            print(f"    lora agrees human:   {rates['lstm_ft_agrees_human']:.3f}")
            print(f"    cicero agrees human: {rates['cicero_agrees_human']:.3f}")

    if full_tuner_results:
        print("\n" + "=" * 50)
        print("CiceroFullTuner Eval Summary")
        print("=" * 50)
        for ft_label, rates in full_tuner_results.items():
            print(f"\n  [{ft_label}]  n={rates['n']}")
            print(f"    full_tuner agrees cicero:  {rates['full_tuner_agrees_cicero']:.3f}")
            print(f"    full_tuner agrees human:   {rates['full_tuner_agrees_human']:.3f}")
            print(f"    cicero agrees human:       {rates['cicero_agrees_human']:.3f}")


if __name__ == "__main__":
    main()
