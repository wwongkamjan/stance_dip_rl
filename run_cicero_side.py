#!/usr/bin/env python3
"""
run_cicero_side.py  —  runs INSIDE the apptainer container.

Game loop for the LLM baseline evaluation:
  - RL powers  → HierarchicalStanceBot loaded from checkpoint (hi + lo policy).
  - LLM powers → file-based IPC: write state JSON, poll for orders JSON.

Two evaluation scenarios (controlled by --rl-powers / --llm-powers):
  A) 1 RL vs 6 LLMs : --rl-powers FRANCE  (FRANCE = our agent, rest = LLM)
  B) 1 LLM vs 6 RLs : --llm-powers FRANCE (FRANCE = LLM,        rest = our agent)

Usage (inside container):
  python run_cicero_side.py \
      --shared-dir /tmp/llm_game \
      --rl-powers FRANCE \
      --checkpoint /path/to/rl_checkpoint.pt \
      --max-phases 35 \
      --timeout 60 \
      --top-k 10 \
      --log-dir /diplomacy_cicero/fairdiplomacy_external/out/llm_eval
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("cicero_side")

# ---------------------------------------------------------------------------
# Imports that live inside the container
# ---------------------------------------------------------------------------
import torch
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.pydipcc import Game
from fairdiplomacy.agents.player import Player
from fairdiplomacy.utils.game import game_from_view_of

from cicero_baseline_bots import (
    simulate_cicero_orders_for_all_powers,
    rollout_value_for_power,
)

from run_bots_with_stance_training import (
    load_cicero,
    load_nopress_cicero,
    HierarchicalStanceBot,
)
from stance_policy_nets import (
    build_policy_net,
    needs_cicero_board,
    needs_v5_convokit,
    CiceroBoardEncoder,
    ValueNetwork,
    LowerLevelPolicy,
)
from v5_convokit_features import ConvokitPipeline

from llm_game_utils import (
    game_state_to_text,
    write_json_atomic,
    poll_for_file,
    compute_d1_proxy,
    alpha_to_language,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_STANCE_KWARGS = {
    "invasion_coef": 0.1,
    "conflict_coef": 0.05,
    "invasive_support_coef": 0.1,
    "conflict_support_coef": 0.05,
    "friendly_coef": 0.1,
    "unrealized_coef": 0.05,
    "discount_factor": 0.9,
    "random_betrayal": False,
}


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoint_bots(
    rl_powers: List[str],
    cicero_agent: Any,
    checkpoint_path: str,
    device: str = "cpu",
    goal_interval: int = 3,
    v5_pipeline_path: Optional[str] = None,
    lstm_adapter_path: Optional[str] = None,
) -> Dict[str, HierarchicalStanceBot]:
    """
    Load one HierarchicalStanceBot per RL power from a training checkpoint.
    Handles 279→326 weight transplant automatically.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    model_version = ckpt.get("model_version", "v1")
    logger.info("Loading checkpoint model_version=%s from %s", model_version, checkpoint_path)

    v5_pipeline = None
    if needs_v5_convokit(model_version):
        if not v5_pipeline_path or not os.path.exists(v5_pipeline_path):
            raise FileNotFoundError(
                f"{model_version} requires a pre-fitted convokit pipeline; "
                f"pass --v5-pipeline-path. (looked for: {v5_pipeline_path!r})"
            )
        v5_pipeline = ConvokitPipeline.load(v5_pipeline_path)
        logger.info("v5 convokit pipeline loaded from %s", v5_pipeline_path)

    if needs_cicero_board(model_version):
        board_enc = CiceroBoardEncoder.from_cicero_agent(cicero_agent)
        board_dim = board_enc.dim
    else:
        board_dim = 240

    policy_net = build_policy_net(model_version, dropout=0.0, cicero_board_dim=board_dim)
    try:
        policy_net.load_state_dict(ckpt["policy_net"])
        logger.info("policy_net loaded directly")
    except RuntimeError:
        old_sd = ckpt["policy_net"]
        new_sd = policy_net.state_dict()
        for k in new_sd:
            if k in old_sd and new_sd[k].shape == old_sd[k].shape:
                new_sd[k].copy_(old_sd[k])
            elif k == "encoder.net.0.weight" and k in old_sd:
                new_sd[k][:, : old_sd[k].shape[1]].copy_(old_sd[k])
        policy_net.load_state_dict(new_sd)
        logger.info("policy_net loaded via 279→326 weight transplant")
    policy_net.eval()

    value_net = ValueNetwork(policy_net)
    try:
        value_net.load_state_dict(ckpt["value_net"])
        logger.info("value_net loaded")
    except Exception as e:
        logger.warning("value_net load failed (%s), using random init", e)
    value_net.eval()

    lo_reranker: Optional[LowerLevelPolicy] = None
    if "lo_reranker" in ckpt:
        lo_reranker = LowerLevelPolicy(stance_dim=7, action_feature_dim=8, hidden_dim=64)
        lo_reranker.load_state_dict(ckpt["lo_reranker"])
        lo_reranker.eval()
        logger.info("lo_reranker loaded")

    # Detect which mu^lo mode was used during training.
    # cd2 takes precedence if saved; otherwise fall back to inferring cd1 from absence of lo_reranker.
    constrained_decoding2 = ckpt.get("config", {}).get("constrained_decoding2", False)
    constrained_decoding  = (not constrained_decoding2) and (lo_reranker is None)
    if constrained_decoding2:
        logger.info("checkpoint has constrained_decoding2=True — using cd2 (BP-pool filter) for a* selection")
    elif constrained_decoding:
        logger.info("No lo_reranker in checkpoint — enabling constrained decoding (cd1) for a* selection")

    # Load optional LSTM adapter (--lstm_adapter_path)
    lstm_adapter = None
    if lstm_adapter_path and os.path.exists(lstm_adapter_path):
        from stance_policy_nets import StanceLSTMAdapter
        lstm_adapter = StanceLSTMAdapter.load(lstm_adapter_path)
        logger.info("StanceLSTMAdapter loaded from %s", lstm_adapter_path)

    bots: Dict[str, HierarchicalStanceBot] = {}
    for power in rl_powers:
        bots[power] = HierarchicalStanceBot(
            power_name=power,
            cicero_agent=cicero_agent,
            policy_net=policy_net,
            value_net=value_net,
            lo_reranker=lo_reranker,
            train_mode=False,
            goal_interval=goal_interval,
            stance_kwargs=DEFAULT_STANCE_KWARGS,
            model_version=model_version,
            v5_pipeline=v5_pipeline,
            constrained_decoding=constrained_decoding,
            constrained_decoding2=constrained_decoding2,
            lstm_adapter=lstm_adapter,
        )
    logger.info("RL bots instantiated for: %s", rl_powers)
    return bots


# ---------------------------------------------------------------------------
# Top-K candidate extraction (for mode C)
# ---------------------------------------------------------------------------

def get_top_k_candidates(
    cicero_agent: Any,
    game: Game,
    power: str,
    k: int = 10,
    return_full_policy: bool = False,
) -> Any:
    """
    Return Cicero's top-k action candidates for `power`.
    Each entry: {"orders": [str, ...], "log_prob": float, "rank": int}

    If return_full_policy=True, returns (top_k_list, bp_policy_dict) where
    bp_policy_dict maps every power → {action_tuple: prob}. Use this to avoid
    redundant Cicero searches when you need multiple powers' pools.
    """
    pov = game_from_view_of(game, power)
    player = Player(cicero_agent, power)
    bp_policy = cicero_agent.get_plausible_orders_policy(
        pov, agent_power=power, agent_state=player.state
    )
    policy_for_power = bp_policy.get(power, {})
    top_k = sorted(policy_for_power.items(), key=lambda kv: -kv[1])[:k]
    top_k_list = [
        {
            "orders": list(action_tuple),
            "log_prob": math.log(max(float(prob), 1e-10)),
            "rank": i,
        }
        for i, (action_tuple, prob) in enumerate(top_k)
    ]
    if return_full_policy:
        return top_k_list, bp_policy
    return top_k_list


# ---------------------------------------------------------------------------
# IPC helpers
# ---------------------------------------------------------------------------

def write_state_for_power(
    game: Game,
    llm_power: str,
    target_stance: Dict[str, float],
    top_k: List[Dict],
    shared_dir: str,
) -> str:
    """
    Serialize game state for one LLM-controlled power and write to shared dir.

    target_stance : LLM's own stance goal from previous phase (μ^hi output).
                    First phase: neutral (0.5 for all opponents).
    Returns the path written.
    """
    phase = game.get_current_phase()
    state_data = {
        "phase": phase,
        "llm_power": llm_power,
        "board_text": game_state_to_text(game, llm_power, target_stance),
        "target_stance": target_stance,
        "top_k_candidates": top_k,
        "game_json": game.to_json(),
    }
    path = os.path.join(shared_dir, f"state_{phase}_{llm_power}.json")
    write_json_atomic(path, state_data)
    logger.info("[IPC] Wrote state → %s", path)
    return path


def wait_for_llm_orders(
    phase: str,
    power: str,
    shared_dir: str,
    timeout: float,
    fallback_orders: Optional[List[str]] = None,
) -> Tuple[Dict, bool]:
    """
    Poll for orders from LLM agent. Returns (orders_data, used_fallback).
    orders_data is a dict with at least {"orders": [...]}; may also contain "target_stance".
    On timeout falls back to fallback_orders (Cicero top-1).
    """
    path = os.path.join(shared_dir, f"orders_{phase}_{power}.json")
    found = poll_for_file(path, timeout=timeout)

    if found:
        try:
            with open(path) as f:
                data = json.load(f)
            os.remove(path)
            orders = data.get("orders", [])
            logger.info("[IPC] Got LLM orders for %s: %s", power, orders)
            return data, False      # return full dict so caller can read target_stance too
        except Exception as e:
            logger.warning("[IPC] Failed to read orders for %s: %s", power, e)

    fb = fallback_orders or []
    logger.warning("[IPC] Timeout/error for %s — using fallback (%d orders)", power, len(fb))
    return {"orders": fb}, True   # keep same dict shape as successful path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_sos(game: Game) -> Dict[str, float]:
    centers = game.get_state().get("centers", {})
    total_sq = sum(len(v) ** 2 for v in centers.values()) or 1
    return {p: len(centers.get(p, [])) ** 2 / total_sq for p in POWERS}


def compute_d1_rollout(
    game: Game,
    orders: List[str],
    our_power: str,
    stance_row: Dict[str, float],
    cicero_agent: Any,
    rollout_horizon: int = 3,
) -> float:
    """
    Rollout-based d1: |alpha_primary - Q_j_rollout|.
    Computed BEFORE game.process() on a game clone.
    """
    others = [p for p in POWERS if p != our_power]
    if not others:
        return 0.0
    primary = others[0]
    alpha = stance_row.get(primary, 0.5)
    forced = {our_power: orders}
    q_j = rollout_value_for_power(
        game, cicero_agent, primary,
        forced_orders=forced, horizon=rollout_horizon,
    )
    return abs(alpha - q_j)


# ---------------------------------------------------------------------------
# Order validation & random fallback
# ---------------------------------------------------------------------------

def _random_valid_orders(game: Game, power: str) -> List[str]:
    """
    Pick one random legal order per unit for `power` (mirrors RandomBot).
    Uses get_units() + get_all_possible_orders() on a power-view game.
    """
    pov = game_from_view_of(game, power)
    all_possible = pov.get_all_possible_orders()
    units = pov.get_units().get(power, [])
    chosen = []
    for unit_str in units:
        # unit_str: "A VIE" → loc "VIE",  "F STP/SC" → loc "STP/SC"
        loc = unit_str.split(" ", 1)[1] if " " in unit_str else ""
        options = all_possible.get(loc, [])
        if options:
            chosen.append(random.choice(options))
    return chosen


def validate_and_fix_orders(
    orders: List[str],
    power: str,
    game: Game,
) -> Tuple[List[str], str]:
    """
    Validate LLM orders against the legal order set for `power`.

    For each invalid order, attempt to match the unit location and substitute
    a random legal order for that unit. Fill any uncovered units with random
    legal orders. Falls back to fully random if no orders were received.

    Returns:
        (fixed_orders, status)  where status is one of:
            "valid"  — all orders were legal, nothing changed
            "fixed"  — some orders replaced with random legal orders
            "random" — fully random (no orders received or all unmatched)
    """
    pov = game_from_view_of(game, power)
    all_possible = pov.get_all_possible_orders()   # Dict[loc, List[order_str]]
    units = pov.get_units().get(power, [])

    if not units:
        return [], "valid"

    # Map: loc → list of legal orders  (loc = "VIE" or "STP/SC")
    loc_to_orders: Dict[str, List[str]] = {}
    for unit_str in units:
        loc = unit_str.split(" ", 1)[1] if " " in unit_str else ""
        loc_to_orders[loc] = all_possible.get(loc, [])

    # Flat set of all legal order strings for this power
    valid_set: set = {o for opts in loc_to_orders.values() for o in opts}

    # Fully random fallback when LLM sent nothing
    if not orders:
        fixed = [random.choice(opts) for opts in loc_to_orders.values() if opts]
        logger.warning("[validate] %s: no orders received — using fully random orders", power)
        return fixed, "random"

    # Validate per-order and track which unit locs are covered
    fixed: List[str] = []
    invalid_count = 0
    covered_locs: set = set()

    for order in orders:
        order = order.strip()
        if order in valid_set:
            fixed.append(order)
            # Mark unit loc as covered ("A VIE - GAL" → loc "VIE")
            parts = order.split()
            if len(parts) >= 2:
                covered_locs.add(parts[1])
                covered_locs.add(parts[1].split("/")[0])
        else:
            invalid_count += 1
            # Try to infer unit loc from order token (token 1 = unit location)
            parts = order.split()
            matched = False
            if len(parts) >= 2:
                for try_loc in [parts[1], parts[1].split("/")[0]]:
                    if try_loc in loc_to_orders and loc_to_orders[try_loc]:
                        replacement = random.choice(loc_to_orders[try_loc])
                        fixed.append(replacement)
                        covered_locs.add(try_loc)
                        covered_locs.add(try_loc.split("/")[0])
                        matched = True
                        logger.info(
                            "[validate] %s: invalid order %r → random replacement %r",
                            power, order, replacement,
                        )
                        break
            if not matched:
                logger.warning(
                    "[validate] %s: invalid order %r — could not match to any unit loc, skipping",
                    power, order,
                )

    # Fill orders for units that had no valid order submitted
    for loc, opts in loc_to_orders.items():
        if loc not in covered_locs and loc.split("/")[0] not in covered_locs and opts:
            replacement = random.choice(opts)
            fixed.append(replacement)
            covered_locs.add(loc)
            covered_locs.add(loc.split("/")[0])
            invalid_count += 1
            logger.info(
                "[validate] %s: no order for unit at %s — filling with random %r",
                power, loc, replacement,
            )

    if invalid_count == 0:
        status = "valid"
    else:
        logger.warning(
            "[validate] %s: %d order(s) invalid/missing — substituted random legal orders",
            power, invalid_count,
        )
        status = "fixed"

    return fixed, status


# ---------------------------------------------------------------------------
# Main game loop
# ---------------------------------------------------------------------------

def run_game(args: argparse.Namespace) -> Dict:
    os.makedirs(args.shared_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    # Clean stale IPC files from any previous run so the LLM agent doesn't
    # pick them up and have path collisions in its processed-set.
    for _stale in Path(args.shared_dir).glob("state_*.json"):
        try:
            _stale.unlink()
        except OSError:
            pass
    for _stale in Path(args.shared_dir).glob("orders_*.json"):
        try:
            _stale.unlink()
        except OSError:
            pass
    _done_path = Path(args.shared_dir) / "done.json"
    if _done_path.exists():
        _done_path.unlink()
    logger.info("[IPC] Cleaned stale files from %s", args.shared_dir)

    # Resolve which powers are RL vs LLM vs Cicero
    # Scenario A: --rl-powers FRANCE          → 1 RL vs 6 LLMs
    # Scenario B: --llm-powers FRANCE         → 1 LLM vs 6 RLs
    # Scenario C: --rl-powers FRANCE --cicero-only → 1 RL vs 6 plain Ciceros
    rl_powers: List[str] = [p.upper() for p in args.rl_powers]
    if args.cicero_only:
        llm_powers: List[str] = []   # all non-RL powers fall through to simulate_cicero
    elif args.llm_powers:
        llm_powers = [p.upper() for p in args.llm_powers]
    else:
        llm_powers = [p for p in POWERS if p not in rl_powers]
    cicero_powers = [p for p in POWERS if p not in rl_powers and p not in llm_powers]
    logger.info("RL powers:     %s", rl_powers)
    logger.info("LLM powers:    %s", llm_powers)
    logger.info("Cicero powers: %s", cicero_powers)

    # Load Cicero
    logger.info("Loading Cicero agent...")
    cicero_agent = load_nopress_cicero() if args.small_cicero else load_cicero()
    logger.info("Cicero loaded.")

    agent_bots: Dict[str, HierarchicalStanceBot] = {}
    all_agent_powers = rl_powers
    if all_agent_powers:
        if not os.path.exists(args.checkpoint):
            logger.error("Checkpoint not found: %s", args.checkpoint)
            sys.exit(1)
        agent_bots = load_checkpoint_bots(
            all_agent_powers, cicero_agent, args.checkpoint,
            goal_interval=args.goal_interval,
            v5_pipeline_path=args.v5_pipeline_path,
            lstm_adapter_path=getattr(args, "lstm_adapter_path", None),
        )

    # LLM's own target stances (μ^hi output); initialised to neutral on first phase
    _llm_target_stances: Dict[str, Dict[str, float]] = {}

    # Game
    dipcc_game = Game()
    dipcc_game.set_metadata("phase_minutes", "1")

    phase_logs: List[Dict] = []
    game_id = f"llm_eval_{int(time.time())}"
    for bot in agent_bots.values():
        bot.game_id = game_id

    for phase_idx in range(args.max_phases):
        phase = dipcc_game.get_current_phase()
        if phase == "COMPLETED":
            break

        logger.info("=" * 50)
        logger.info("Phase %d: %s", phase_idx, phase)

        forced_orders: Dict[str, List[str]] = {}
        phase_log: Dict = {"phase": phase, "orders": {}, "metrics": {}, "fallbacks": []}

        if phase.endswith("M"):
            # ------------------------------------------------------------------
            # 1. Get top-K candidates and immediately write the state file for
            #    each LLM power.  Writing as soon as each power's top-k is ready
            #    (rather than after all powers are done) lets the LLM agent start
            #    processing the first power while Cicero computes the rest.
            # ------------------------------------------------------------------
            target_stances: Dict[str, Dict[str, float]] = {}
            top_k_per_power: Dict[str, List[Dict]] = {}

            # Shared Cicero BP policy computed once per phase from the first LLM (or RL)
            # power's POV — bp_policy contains all 7 powers' action distributions.
            # This avoids redundant Cicero searches in every bot's choose_orders call.
            _shared_bp_policy: Optional[Dict] = None
            _shared_pools: Dict[str, List] = {}  # power → sorted [(action, prob), ...]

            for power in llm_powers:
                # Use LLM's own target from last phase; fall back to neutral on first phase
                target_stances[power] = _llm_target_stances.get(
                    power, {p: 0.5 for p in POWERS if p != power}
                )
                logger.info(
                    "[stance] %s target → %s",
                    power,
                    "  ".join(
                        f"{opp}={v:.2f}({alpha_to_language(v)})"
                        for opp, v in sorted(target_stances[power].items())
                    ),
                )
                try:
                    top_k, _full_policy = get_top_k_candidates(
                        cicero_agent, dipcc_game, power, args.top_k,
                        return_full_policy=True,
                    )
                    top_k_per_power[power] = top_k
                    if _shared_bp_policy is None:
                        _shared_bp_policy = _full_policy
                    logger.info(
                        "[top-k] %s: %d candidates (best log-prob=%.2f)",
                        power,
                        len(top_k_per_power[power]),
                        top_k_per_power[power][0]["log_prob"] if top_k_per_power[power] else float("nan"),
                    )
                except Exception as e:
                    logger.warning("[top-k] Failed for %s: %s", power, e)
                    top_k_per_power[power] = []
                # Write state file immediately so LLM can start in parallel
                write_state_for_power(
                    dipcc_game, power,
                    target_stance=target_stances[power],
                    top_k=top_k_per_power[power],
                    shared_dir=args.shared_dir,
                )

            # If no LLM powers computed the shared policy yet, compute it now from
            # the first RL power so all RL bots can share it.
            if _shared_bp_policy is None and rl_powers:
                try:
                    _, _shared_bp_policy = get_top_k_candidates(
                        cicero_agent, dipcc_game, rl_powers[0], args.top_k,
                        return_full_policy=True,
                    )
                    logger.info("[shared-pool] Computed from %s POV for all RL bots", rl_powers[0])
                except Exception as e:
                    logger.warning("[shared-pool] Failed to compute shared policy: %s", e)

            # Build per-power sorted candidate pools from the shared policy.
            if _shared_bp_policy is not None:
                for p in POWERS:
                    _shared_pools[p] = sorted(
                        _shared_bp_policy.get(p, {}).items(), key=lambda kv: -kv[1]
                    )

            # ------------------------------------------------------------------
            # 3. Run agent bots for RL powers while LLM is computing.
            #    Pass the pre-computed pool so bots skip their own Cicero search.
            # ------------------------------------------------------------------
            agent_stances: Dict[str, Dict[str, float]] = {}
            for power in rl_powers:
                bot = agent_bots[power]
                try:
                    result = bot.choose_orders(
                        game_from_view_of(dipcc_game, power), [],
                        precomputed_pool=_shared_pools.get(power),
                    )
                    agent_stances[power] = dict(bot._current_stance_goal)
                    forced_orders[power] = list(result.chosen_orders)
                    logger.info("[orders] RL %s → %s", power, forced_orders[power])
                    logger.info(
                        "[stance] RL %s target → %s",
                        power,
                        "  ".join(
                            f"{opp}={v:.2f}({alpha_to_language(v)})"
                            for opp, v in sorted(agent_stances[power].items())
                        ),
                    )
                except Exception as e:
                    logger.warning("[orders] agent bot failed for %s: %s", power, e)
                    forced_orders[power] = []
                    agent_stances[power] = {p: 0.5 for p in POWERS if p != power}

            # Derive Cicero's top-1 for each RL power from the shared pool —
            # no additional Cicero search needed.
            cicero_rl_orders: Dict[str, List[str]] = {}
            for power in rl_powers:
                pool = _shared_pools.get(power, [])
                if pool:
                    cicero_rl_orders[power] = list(pool[0][0])
                    logger.info("[cicero-for-rl] %s top-1: %s (shared pool)", power, cicero_rl_orders[power])
                else:
                    cicero_rl_orders[power] = []
                    logger.warning("[cicero-for-rl] %s: empty pool", power)

            # ------------------------------------------------------------------
            # 4. Poll for LLM orders (with timeout → fallback to Cicero top-1)
            # ------------------------------------------------------------------
            llm_d1: Dict[str, float] = {}
            for power in llm_powers:
                fallback = (
                    top_k_per_power[power][0]["orders"]
                    if top_k_per_power[power]
                    else []
                )
                orders_data, used_fallback = wait_for_llm_orders(
                    phase, power, args.shared_dir, args.timeout, fallback
                )
                orders = orders_data.get("orders", [])
                if used_fallback:
                    phase_log["fallbacks"].append(power)
                    logger.warning(
                        "[orders] %s timed out — using Cicero top-1 fallback: %s",
                        power, fallback,
                    )
                else:
                    logger.info("[orders] %s raw LLM orders: %s", power, orders)

                # Persist LLM's updated target stance if provided (μ^hi output)
                if "target_stance" in orders_data:
                    new_target = {
                        p: float(orders_data["target_stance"].get(p, target_stances[power].get(p, 0.5)))
                        for p in POWERS if p != power
                    }
                    _llm_target_stances[power] = new_target
                    logger.info(
                        "[stance] %s new target → %s",
                        power,
                        "  ".join(
                            f"{opp}={v:.2f}({alpha_to_language(v)})"
                            for opp, v in sorted(new_target.items())
                        ),
                    )
                else:
                    # No stance update from LLM — carry forward current target
                    _llm_target_stances[power] = target_stances[power]

                # Validate and fix any illegal orders with random legal substitutes
                orders_before = list(orders)
                orders, val_status = validate_and_fix_orders(orders, power, dipcc_game)
                if val_status == "valid":
                    logger.info("[validate] %s: all %d orders legal ✓", power, len(orders))
                else:
                    phase_log["fallbacks"].append(f"{power}:{val_status}")
                    logger.info(
                        "[validate] %s: status=%s  before=%s  after=%s",
                        power, val_status, orders_before, orders,
                    )

                forced_orders[power] = orders
                logger.info("[orders] %s final orders → %s", power, orders)

                # Compute d1 before game.process()
                if args.d1_mode == "rollout":
                    try:
                        d1 = compute_d1_rollout(
                            dipcc_game, orders, power, target_stances[power],
                            cicero_agent, rollout_horizon=args.rollout_horizon,
                        )
                        logger.info("[d1] %s rollout d1=%.4f", power, d1)
                    except Exception as e:
                        logger.warning("[d1] rollout failed for %s (%s) — using proxy", power, e)
                        d1 = compute_d1_proxy(orders, target_stances[power], dipcc_game, power)
                        logger.info("[d1] %s proxy d1=%.4f", power, d1)
                else:
                    d1 = compute_d1_proxy(orders, target_stances[power], dipcc_game, power)
                    logger.info("[d1] %s proxy d1=%.4f", power, d1)

                llm_d1[power] = round(d1, 4)

            # d1 for RL powers: agent's stance target vs agent's own orders.
            rl_d1: Dict[str, float] = {}
            for power in rl_powers:
                stance_row = agent_stances.get(power, {p: 0.5 for p in POWERS if p != power})
                rl_orders = forced_orders.get(power, [])
                if args.d1_mode == "rollout":
                    try:
                        d1 = compute_d1_rollout(
                            dipcc_game, rl_orders, power, stance_row,
                            cicero_agent, rollout_horizon=args.rollout_horizon,
                        )
                        logger.info("[d1] %s (RL) rollout d1=%.4f", power, d1)
                    except Exception as e:
                        logger.warning("[d1] rollout failed for %s (RL) (%s) — using proxy", power, e)
                        d1 = compute_d1_proxy(rl_orders, stance_row, dipcc_game, power)
                        logger.info("[d1] %s (RL) proxy d1=%.4f", power, d1)
                else:
                    try:
                        d1 = compute_d1_proxy(rl_orders, stance_row, dipcc_game, power)
                    except Exception:
                        d1 = 0.0
                    logger.info("[d1] %s (RL) proxy d1=%.4f", power, d1)
                rl_d1[power] = round(d1, 4)

            phase_log["metrics"]["d1_llm"] = llm_d1
            phase_log["metrics"]["d1_rl"] = rl_d1

        # ------------------------------------------------------------------
        # 5. Fill remaining powers with Cicero, set all orders, process
        # ------------------------------------------------------------------
        cicero_filled = [p for p in POWERS if p not in forced_orders]
        if cicero_filled:
            logger.info("[cicero-fill] Filling %d powers with Cicero defaults: %s", len(cicero_filled), cicero_filled)
        all_orders = simulate_cicero_orders_for_all_powers(
            dipcc_game, cicero_agent, forced_orders=forced_orders
        )
        for p, orders in all_orders.items():
            dipcc_game.set_orders(p, orders)
            phase_log["orders"][p] = list(orders)
            if p in cicero_filled:
                logger.info("[cicero-fill] %s: %s", p, list(orders))

        # d1_cicero: Cicero's counterfactual orders vs our agent's stance goal,
        # computed only for RL power slots (where the comparison matters).
        # Uses the same d1_mode (rollout/proxy) as d1_rl.
        if phase.endswith("M") and rl_powers:
            cicero_d1: Dict[str, float] = {}
            for power in rl_powers:
                stance_row = agent_stances.get(power, {p: 0.5 for p in POWERS if p != power})
                c_orders = cicero_rl_orders.get(power, [])
                if args.d1_mode == "rollout":
                    try:
                        d1 = compute_d1_rollout(
                            dipcc_game, c_orders, power, stance_row,
                            cicero_agent, rollout_horizon=args.rollout_horizon,
                        )
                        logger.info("[d1] %s (Cicero@RL-slot) rollout d1=%.4f", power, d1)
                    except Exception as e:
                        logger.warning("[d1] rollout failed for %s (Cicero@RL-slot) (%s) — using proxy", power, e)
                        d1 = compute_d1_proxy(c_orders, stance_row, dipcc_game, power)
                        logger.info("[d1] %s (Cicero@RL-slot) proxy d1=%.4f", power, d1)
                else:
                    d1 = compute_d1_proxy(c_orders, stance_row, dipcc_game, power)
                    logger.info("[d1] %s (Cicero@RL-slot) proxy d1=%.4f", power, d1)
                cicero_d1[power] = round(d1, 4)
            phase_log["metrics"]["d1_cicero"] = cicero_d1
            logger.info(
                "[d1 summary] RL: %s | Cicero@RL-slot: %s | LLM: %s",
                " ".join(f"{p}={rl_d1.get(p, 0):.4f}" for p in rl_powers),
                " ".join(f"{p}={cicero_d1[p]:.4f}" for p in rl_powers),
                " ".join(f"{p}={v:.4f}" for p, v in llm_d1.items()) or "—",
            )

        logger.info("[process] Running game.process() for phase %s", phase)
        dipcc_game.process()

        # ------------------------------------------------------------------
        # 6. Record SoS after process
        # ------------------------------------------------------------------
        sos = compute_sos(dipcc_game)
        phase_log["metrics"]["sos"] = {p: round(v, 4) for p, v in sos.items()}
        centers_now = dipcc_game.get_state().get("centers", {})
        logger.info(
            "[SoS]  %s",
            "  ".join(f"{p}={v:.3f}" for p, v in sos.items()),
        )
        logger.info(
            "[SCs]  %s",
            "  ".join(f"{p}={len(centers_now.get(p, []))}" for p in POWERS),
        )
        if phase_log["fallbacks"]:
            logger.info("[fallbacks] %s", phase_log["fallbacks"])

        phase_logs.append(phase_log)

    # ------------------------------------------------------------------
    # Done: write signal file + save results
    # ------------------------------------------------------------------
    write_json_atomic(os.path.join(args.shared_dir, "done.json"), {"game_id": game_id})
    final_centers = dipcc_game.get_state().get("centers", {})
    logger.info("=" * 60)
    logger.info("GAME COMPLETE — %s", game_id)
    logger.info(
        "Final SCs: %s",
        "  ".join(f"{p}={len(final_centers.get(p, []))}" for p in POWERS),
    )
    total_fallbacks = sum(len(pl.get("fallbacks", [])) for pl in phase_logs)
    logger.info("Total fallback events across all phases: %d", total_fallbacks)
    logger.info("Results file → %s/%s.json", args.log_dir, game_id)
    logger.info("=" * 60)

    final_state = json.loads(dipcc_game.to_json())
    results = {
        "game_id": game_id,
        "rl_powers": rl_powers,
        "llm_powers": llm_powers,
        "cicero_powers": cicero_powers,
        "checkpoint": args.checkpoint,
        "max_phases": args.max_phases,
        "timeout": args.timeout,
        "phase_logs": phase_logs,
        "final_game": final_state,
    }

    result_path = os.path.join(args.log_dir, f"{game_id}.json")
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", result_path)
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cicero game loop side for LLM baseline evaluation"
    )
    # IPC
    p.add_argument("--shared-dir", required=True,
                   help="Directory for state/orders JSON files (shared with LLM process)")
    # Power assignment
    p.add_argument("--rl-powers", nargs="+", default=[],
                   metavar="POWER",
                   help="Powers played by RL agent (HierarchicalStanceBot). "
                        "All others become LLM-controlled. "
                        "Mutually exclusive with --llm-powers.")
    p.add_argument("--llm-powers", nargs="+", default=None,
                   metavar="POWER",
                   help="Explicit list of LLM-controlled powers. "
                        "If omitted, all non-RL powers are LLM-controlled.")
    p.add_argument("--cicero-only", action="store_true", default=False,
                   help="All non-RL powers use plain Cicero (no LLM IPC). "
                        "Scenario C: our RL agent vs 6 Cicero opponents.")
    # Checkpoint
    p.add_argument("--checkpoint", default="",
                   help="Path to RL checkpoint (.pt) for HierarchicalStanceBot")
    p.add_argument("--v5-pipeline-path", default=None,
                   help="Path to pre-fitted ConvokitPipeline (.pkl) required for v5_convokit* models")
    p.add_argument("--lstm-adapter-path", default=None,
                   help="Path to StanceLSTMAdapter checkpoint (.pt) — overrides cd1/cd2 for mu^lo")
    p.add_argument("--goal-interval", type=int, default=3,
                   help="μ^hi update interval (phases)")
    # Game settings
    p.add_argument("--max-phases", type=int, default=35)
    p.add_argument("--small-cicero", action="store_true", default=True,
                   help="Use small Cicero model (faster)")
    # LLM IPC
    p.add_argument("--timeout", type=float, default=60.0,
                   help="Seconds to wait for LLM orders before fallback")
    p.add_argument("--top-k", type=int, default=10,
                   help="Number of Cicero candidates to export (mode C)")
    # Metrics
    p.add_argument("--d1-mode", choices=["proxy", "rollout"], default="proxy",
                   help="d1 computation: 'proxy' (fast, no rollout) or 'rollout' (accurate)")
    p.add_argument("--rollout-horizon", type=int, default=1,
                   help="Rollout depth for d1 in rollout mode")
    # Output
    p.add_argument("--log-dir", default="./llm_eval_logs")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    run_game(args)
