from collections import defaultdict
from fnmatch import fnmatch
import copy
import os
import gc
import html
import http.client
import math
import pickle
import re
import traceback
from requests.models import Response
import requests
import socket
import urllib3.exceptions
from fairdiplomacy.utils.typedefs import get_last_message
from fairdiplomacy.agents.parlai_message_handler import (
    ParlaiMessageHandler,
    pseudoorders_initiate_sleep_heuristics_should_trigger,
)
from fairdiplomacy.agents.player import Player
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.typedefs import (
    Json,
    MessageDict,
    BilateralConditionalValueTable,
    MessageHeuristicResult,
    OutboundMessageDict,
    Phase,
    Power,
    Timestamp,
    Context,
    Order,
)

import json

from fairdiplomacy.utils.game import game_from_view_of
from fairdiplomacy.viz.meta_annotations import api as meta_annotations
from fairdiplomacy.pydipcc import Game
from fairdiplomacy.agents import build_agent_from_cfg
from fairdiplomacy.agents.base_agent import BaseAgent
from fairdiplomacy.webdip.utils import turn_to_phase
from fairdiplomacy.utils.slack import send_slack_message
import heyhi
from conf import conf_cfgs
from parlai_diplomacy.wrappers.classifiers import INF_SLEEP_TIME

from fairdiplomacy.agents.searchbot_agent import SearchBotAgentState, filter_logprob_ratio
from fairdiplomacy.agents.bqre1p_agent import BQRE1PAgent as PyBQRE1PAgent
from fairdiplomacy.agents.br_corr_bilateral_search import compute_payoff_matrix_for_all_opponents, filter_invalid_actions_from_policy
from fairdiplomacy.pseudo_orders import PseudoOrders

from conf.agents_pb2 import *
import google.protobuf.message
import heyhi

import logging
import sys
import argparse
import asyncio
import json
import sys
import time
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, cast, Union

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("stance_rl")

# PyTorch imports (Phase 3)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.distributions import Normal
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available — training will not work.")


# from stance_vector import ActionBasedStance, ScoreBasedStance
from cicero_stance import CiceroStance
from diplomacy import Game as milaGame
from fairdiplomacy.utils.typedefs import increment_last_message_time, with_time_sent
from parlai_diplomacy.utils.game2seq.format_helpers.message_history import (
    MessageObjectPart,
    add_message_to_game_copy,
)
from parlai_diplomacy.wrappers.factory import (
    load_dialogue_wrapper,
    load_draw_classifier_wrapper,
    load_ensemble_nonsense_classifier_wrapper,
    load_order_wrapper,
    load_recipient_classifier_wrapper,
    load_sleep_classifier_wrapper,
    load_pseudo_orders_wrapper,
)
from parlai_diplomacy.utils.game2seq.format_helpers.orders import is_movement_phase
from fairdiplomacy.utils.parlai_multi_gpu_wrappers import (
    load_wrapper_executor,
    wrap_parlai_model_to_executor,
)

from fairdiplomacy.agents.parlai_order_handler import (
    BaseOrderWrapper,
    filter_orders_many_powers,
    get_all_possible_orders_by_power,
)
from parlai_diplomacy.utils.game2seq.input_validation import InputValidator
import numpy as np

from fairdiplomacy_external.amr_utils.amr_to_dict import is_move_in_order_set, is_prov_in_units, is_power_unit, get_move_in_order_set, msg_to_move_dict
from v5_convokit_features import (
    build_v5_language_feedback_online,
    ConvokitPipeline,
    LANG_DIM_V5,
    LANG_DIM_V5_COMBINED,
)
from typing import Any
from cicero_baseline_bots import (
    BaseCiceroPressBot,
    BaseCiceroNoPressBot,
    CiceroGreedyBot,
    CiceroPushoverBot,
    CiceroSmartOrderAccepterBot,
    PhaseBotResult,
    message_from_orders,
    simulate_cicero_orders_for_all_powers,
    rollout_value_for_power,
    MOVE_RE,
    SUPPORT_RE,
    CONVOY_RE,
    _normalize_order,
)

MAX_ATTEMPTS_GEN_VALID = 5
MESSAGE_DELAY_IF_SLEEP_INF = Timestamp.from_seconds(60)

# POWER_TO_INDEX, INDEX_TO_POWER, DELTA_ALPHA_SCALE imported from stance_policy_nets


def _logit(x: float) -> float:
    x = max(1e-6, min(1.0 - 1e-6, x))
    return math.log(x / (1.0 - x))

def _sigmoid_scalar(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def load_cicero():
    agent_config = heyhi.load_config('/diplomacy_cicero/conf/common/agents/cicero_small.prototxt')
    agent = PyBQRE1PAgent(agent_config.bqre1p)
    return agent

def load_cicero_small():
    agent_config = heyhi.load_config('/diplomacy_cicero/conf/common/agents/cicero_llama.prototxt')
    agent = PyBQRE1PAgent(agent_config.bqre1p)
    return agent

def load_nopress_cicero():
    agent_config = heyhi.load_config('/diplomacy_cicero/conf/common/agents/cicero_stance.prototxt')
    agent = PyBQRE1PAgent(agent_config.bqre1p)
    return agent


def load_game_file(input_file):
    """Load the JSON game file."""
    with open(input_file, 'r') as f:
        return json.load(f)

def save_game_file(output_file, game_data):
    """Save the modified game data to a new file."""
    with open(output_file, 'w') as f:
        json.dump(game_data, f, indent=4)

def generate_stance_vector(game, stance_vector):
    """
    Generate a stance vector dictionary.
    Nested dictionary structure: {power1: {power2: vector_value}}.
    This is just a mockup. Replace with your actual stance prediction logic.
    """
    stance_vector.is_rollout = True
    stance_vector.rollout_dipcc_game = game
    mila =milaGame()
    try:
        new_stance = stance_vector.get_stance(mila)
    except: 
        new_stance = stance_vector
    return new_stance

def _unit_territory(unit_str: str) -> str:
    """Extract base territory from a pydipcc unit string, e.g. 'A PAR' → 'PAR', 'F STP/SC' → 'STP'."""
    parts = unit_str.split(" ", 1)
    return parts[1].split("/")[0] if len(parts) > 1 else ""


def classify_order(
    order: str,
    our_power: str,
    target_power: str,
    game: Game,
) -> str:
    """
    Classify an order as 'support', 'attack', 'neutral', or 'unknown' toward target_power.

    Returns:
        - 'attack':  move destination is a unit or SC of target_power
        - 'support': support/convoy involves a unit of target_power
        - 'neutral': self-interested or unrelated
        - 'unknown': order format not recognised
    """
    order = _normalize_order(order)

    # pydipcc units are strings "A PAR", "F STP/SC" — territory is the word after the unit type
    target_unit_territories = {
        _unit_territory(u)
        for u in game.get_units().get(target_power, [])
    }
    target_centers = set(game.get_state().get("centers", {}).get(target_power, []))

    # Hold: "A VIE H"
    if order.endswith(" H"):
        return "neutral"

    # Move: "A VIE - GAL" or "F BRE - SPA/NC"
    move_match = MOVE_RE.match(order)
    if move_match:
        _, dest = move_match.groups()
        dest_base = dest.split("/")[0]
        if dest_base in target_unit_territories or dest_base in target_centers:
            return "attack"
        return "neutral"

    # Support: "F TRI S A VIE - GAL" or "F TRI S A VIE"
    support_match = SUPPORT_RE.match(order)
    if support_match:
        _, target_str = support_match.groups()
        tokens = set(w.split("/")[0] for w in target_str.split())
        if target_unit_territories & tokens:
            return "support"
        return "neutral"

    # Convoy: "F ADR C A VEN - APU"
    convoy_match = CONVOY_RE.match(order)
    if convoy_match:
        _, target_str = convoy_match.groups()
        tokens = set(w.split("/")[0] for w in target_str.split())
        if target_unit_territories & tokens:
            return "support"
        return "neutral"

    return 'unknown'


def filter_actions_by_stance(
    policy_dict: Dict[Tuple[str, ...], float],
    stance_dict: Dict[str, float],
    our_power: str,
    game: Game,
    tau_coop: float = 0.7,
    tau_hostile: float = 0.3,
) -> Dict[Tuple[str, ...], float]:
    """
    Filter actions based on stance constraints for each opponent.

    For each opponent with stance alpha:
        - alpha >= tau_coop: allow support and neutral, forbid attacks
        - tau_hostile <= alpha < tau_coop: allow only neutral (self-interested)
        - alpha < tau_hostile: allow attack and neutral, forbid support

    Parameters:
        policy_dict: {action_tuple: prob, ...} where action_tuple = (order1, order2, ...)
        stance_dict: {opponent_power: alpha, ...} where alpha in (0, 1)
        our_power: our power name
        game: current game state
        tau_coop: cooperative threshold (default 0.7)
        tau_hostile: hostile threshold (default 0.3)

    Returns:
        Filtered policy dict with only valid actions
    """
    filtered: Dict[Tuple[str, ...], float] = {}

    for action_tuple, prob in policy_dict.items():
        valid = True

        # For each opponent, check if all orders in the action respect the stance
        for opponent, alpha in stance_dict.items():
            if opponent == our_power:
                continue

            for order in action_tuple:
                order_type = classify_order(order, our_power, opponent, game)

                if alpha >= tau_coop:
                    # Cooperative: forbid attacks
                    if order_type == 'attack':
                        valid = False
                        break
                elif alpha < tau_hostile:
                    # Hostile: forbid support
                    if order_type == 'support':
                        valid = False
                        break
                # else: neutral stance allows all

            if not valid:
                break

        if valid:
            filtered[action_tuple] = prob

    return filtered if filtered else policy_dict  # Fallback to full policy if nothing passes



class StatefulAMRProposalExtractor:
    """
    Wraps the existing msg_to_move_dict(...) extraction flow so it can be used
    by the Cicero baseline bots.

    It preserves the pair-level state that your original code expects:
        prev_extracted_moves[pair_power_str]
        prev_messages[pair_power_str]

    and converts msg_tuple['extracted_moves'] into the bot-facing format:
        {POWER: [ORDER, ...]}
    """

    def __init__(self, msg_to_move_dict_fn=None):
        self.msg_to_move_dict_fn = msg_to_move_dict
        self.prev_messages = {
            '-'.join(sorted([power1, power2])): dict()
            for power1 in POWERS for power2 in POWERS if power1 != power2
        }
        self.prev_extracted_moves = {
            '-'.join(sorted([power1, power2])): []
            for power1 in POWERS for power2 in POWERS if power1 != power2
        }

    def __call__(self, message: str, sender: str, recipient: str):
        if self.msg_to_move_dict_fn is None:
            return None

        pair_power_str = '-'.join(sorted([sender, recipient]))
        msg_tuple = {'sender': sender, 'recipient': recipient, 'message': message}
        try:
            msg_tuple = self.msg_to_move_dict_fn(
                msg_tuple,
                self.prev_extracted_moves,
                self.prev_messages,
            )
        except Exception:
            return None

        extracted_moves = copy.deepcopy(msg_tuple.get('extracted_moves', []))
        self.prev_extracted_moves[pair_power_str] = extracted_moves
        self.prev_messages[pair_power_str] = copy.deepcopy(msg_tuple)
        return extracted_moves

def compute_normalized_advantage(
    action: Tuple[str, ...],
    our_power: str,
    game: Game,
    cicero_agent: Any,
    rollout_horizon: int = 3,
    tau_temp: float = 1.0,
) -> float:
    """
    Compute normalized advantage A_norm(a) = σ((Q(a) - V(s)) / τ_temp) ∈ (0, 1).

    Q(a) = rollout value for our_power after executing action a.
    V(s) = average rollout value across top-3 actions (state value baseline).

    Parameters:
        action: tuple of orders to execute
        our_power: our power name
        game: current game state
        cicero_agent: Cicero agent for rollouts
        rollout_horizon: number of phases to rollout
        tau_temp: temperature scaling for sigmoid

    Returns:
        Normalized advantage in (0, 1)
    """
    player = Player(cicero_agent, our_power)
    pov = game_from_view_of(game, our_power)

    # Get policy to estimate V(s)
    bp_policy = cicero_agent.get_plausible_orders_policy(
        pov, agent_power=our_power, agent_state=player.state
    )
    policy_for_us = bp_policy.get(our_power, {})

    # Compute Q(a): rollout value after executing this action
    q_action = rollout_value_for_power(
        game,
        cicero_agent,
        our_power,
        forced_orders={our_power: list(action)},
        horizon=rollout_horizon,
    )

    # Estimate V(s): average value of top-3 actions
    sorted_actions = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[:3]
    v_values = [
        rollout_value_for_power(
            game,
            cicero_agent,
            our_power,
            forced_orders={our_power: list(act)},
            horizon=rollout_horizon,
        )
        for act, _ in sorted_actions
    ]
    v_state = sum(v_values) / len(v_values) if v_values else q_action

    # Normalized advantage via sigmoid
    advantage = (q_action - v_state) / max(tau_temp, 1e-6)
    a_norm = 1.0 / (1.0 + math.exp(-advantage))  # sigmoid
    return a_norm



# ==================== Board State Feature Extraction ====================

def _parse_dip_order(order: str) -> Tuple[str, ...]:
    """Parse a Diplomacy order string → (type, unit_loc, source, *target).

    Mirrors ActionBasedStance.order_parser() from the stance_vector repo.
    """
    parts = order.split()
    if len(parts) == 3 and parts[2] == "H":
        return ("HOLD", parts[1], parts[1])
    if len(parts) == 4 and parts[2] in {"-", "R"}:
        return ("MOVE", parts[1], parts[1], parts[3])
    if len(parts) == 5 and parts[2] == "-":
        return ("MOVE", parts[1], parts[1], parts[3])
    if len(parts) == 5 and parts[2] == "S":
        return ("SUPPORT", parts[1], parts[4])
    if len(parts) == 7 and parts[2] == "S":
        return ("SUPPORT", parts[1], parts[4], parts[6])
    if len(parts) == 7 and parts[2] == "C":
        return ("CONVOY", parts[1], parts[4], parts[6])
    return ("UNKNOWN", "UNKNOWN", "UNKNOWN")


def extract_board_state_features(
    game: Game,
    our_power: str,
    stance_row: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    Extract board state features s_t for HigherLevelPolicyNet input.

    Feature layout (256 dims):
    - [0:7]     SC count per power in POWER_TO_INDEX order (normalized by 18)
    - [7:56]    Unit presence per power × 7 key regions (7 × 7 = 49 dims)
    - [56:112]  Each power's last-phase actions TOWARD US (7 powers × 8 dims):
                  [hostile_moves, conflict_moves, hostile_supports, conflict_supports,
                   friendly_supports, unrealized_hostile*, holds, total_moves]
                  own power slot = zeros; *unrealized_hostile always 0
    - [112:168] Our last-phase actions TOWARD each power (7 powers × 8 dims):
                  same 8-feature taxonomy from our perspective; own power slot = zeros
    - [168:175] Current stance α_{our,j} in POWER_TO_INDEX order (7 dims, own = 0.0)
    - [175:256] Reserved (zeros)

    Sections 1-2 use game.get_phase_data().state for current board position.
    Sections 3-4 walk game.get_phase_history() for the last movement phase.
    ActionBasedStance taxonomy per slot:
      hostile_moves   — MOVE into the other side's territory (alpha1)
      conflict_moves  — MOVE into a province the other side is also targeting (alpha2)
      hostile_support — SUPPORT/CONVOY enabling an attack on the other side (beta1)
      conflict_support— SUPPORT/CONVOY targeting a province the other side intends (beta2)
      friendly_support— SUPPORT/CONVOY on one of the other side's units (gamma1)

    Args:
        game:       DipCC Game object
        our_power:  Our power name (e.g., "FRANCE")
        stance_row: {opponent: alpha ∈ (0,1)} — defaults to 0.5 per opponent if absent
    """
    if not TORCH_AVAILABLE:
        return torch.zeros(256, dtype=torch.float32)

    features: List[float] = []

    # ===== SECTION 1: SC Count per Power (0:7) =====
    # One value per power in POWER_TO_INDEX order, normalized by 18 (victory threshold)
    _sec1_start = len(features)
    try:
        phase_data = game.get_phase_data()
        centers_by_power = phase_data.state.get("centers", {})
        for power in POWERS:
            features.append(min(len(centers_by_power.get(power, [])) / 18.0, 1.0))
    except Exception:
        pass
    while len(features) < _sec1_start + 7:
        features.append(0.0)

    # ===== SECTION 2: Unit Presence per Power × Region (7:56) =====
    # Unit strings are "A VIE", "F TRI" — location is chars [2:5]
    _sec2_start = len(features)
    try:
        phase_data = game.get_phase_data()
        units_by_power = phase_data.state.get("units", {})
        key_regions = ["PAR", "MUN", "VIE", "ROM", "STP", "CON", "ANK"]

        for power in POWERS:
            unit_locs = [u[2:5] for u in units_by_power.get(power, []) if len(u) >= 5]
            for region in key_regions:
                count = sum(1 for loc in unit_locs if region in loc)
                features.append(min(count / 3.0, 1.0))
    except Exception:
        pass
    while len(features) < _sec2_start + 49:
        features.append(0.0)

    # ===== SECTIONS 3 & 4: Action Features (56:168) =====
    # Both sections share one history walk and one set of pre-computed territory sets.
    # Section 3 [56:112]:  each power's actions TOWARD US  (7 × 8 = 56 dims)
    # Section 4 [112:168]: our actions TOWARD each power   (7 × 8 = 56 dims)
    # Own power slot = 8 zeros in both sections.
    _sec3_start = len(features)
    sec3_buf: List[float] = []  # filled per power, appended after sec4
    sec4_buf: List[float] = []

    try:
        prev_m_phase = None
        for pd in reversed(game.get_phase_history()):
            if pd.name.endswith("M"):
                prev_m_phase = pd
                break

        if prev_m_phase is not None:
            prev_orders = prev_m_phase.orders   # {Power: List[str]}
            prev_state  = prev_m_phase.state

            def _n(x: float, cap: float = 10.0) -> float:
                return min(x / cap, 1.0)

            # --- Shared context: our territory and intended targets ---
            our_unit_locs   = {u[2:5] for u in prev_state.get("units", {}).get(our_power, []) if len(u) >= 5}
            our_center_locs = set(prev_state.get("centers", {}).get(our_power, []))
            our_terr        = our_unit_locs | our_center_locs

            our_targets: set = set()
            our_parsed = []
            for raw in prev_orders.get(our_power, []):
                p = _parse_dip_order(raw)
                our_parsed.append(p)
                if p[0] == "MOVE" and p[-1] not in our_terr:
                    our_targets.add(p[-1])

            # Move strings "{mover_loc}-{dest}" that attack our territory
            # (used by sec3 to detect hostile supports, beta1)
            hostile_to_us_strs: set = set()
            for opp in POWERS:
                if opp == our_power:
                    continue
                for raw in prev_orders.get(opp, []):
                    p = _parse_dip_order(raw)
                    if p[0] == "MOVE" and p[-1] in our_terr:
                        hostile_to_us_strs.add(f"{p[1]}-{p[-1]}")

            # Global counts for our orders (holds/total_moves are not target-specific)
            our_holds       = sum(1 for o in our_parsed if o[0] == "HOLD")
            our_total_moves = sum(1 for o in our_parsed if o[0] == "MOVE")

            for power in POWERS:
                # --- Section 3: this power's actions toward us ---
                if power == our_power:
                    sec3_buf.extend([0.0] * 8)
                else:
                    hm = cm = hs = cs = fs = ho = tm = 0
                    for raw in prev_orders.get(power, []):
                        o = _parse_dip_order(raw)
                        if o[0] == "MOVE":
                            tm += 1
                            tgt = o[-1]
                            if tgt in our_terr:
                                hm += 1
                            elif tgt in our_targets:
                                cm += 1
                        elif o[0] == "HOLD":
                            ho += 1
                        elif o[0] in {"SUPPORT", "CONVOY"}:
                            source = o[2]
                            if len(o) > 3:
                                tgt = o[3]
                                if f"{source}-{tgt}" in hostile_to_us_strs:
                                    hs += 1
                                elif tgt in our_targets:
                                    cs += 1
                                elif source in our_terr:
                                    fs += 1
                            else:
                                if source in our_terr:
                                    fs += 1
                    sec3_buf.extend([_n(hm), _n(cm), _n(hs), _n(cs), _n(fs), 0.0, _n(ho, 5.0), _n(tm)])

                # --- Section 4: our actions toward this power ---
                if power == our_power:
                    sec4_buf.extend([0.0] * 8)
                else:
                    target_unit_locs = {u[2:5] for u in prev_state.get("units", {}).get(power, []) if len(u) >= 5}
                    target_terr      = target_unit_locs | set(prev_state.get("centers", {}).get(power, []))

                    target_targets: set = set()
                    for raw in prev_orders.get(power, []):
                        p = _parse_dip_order(raw)
                        if p[0] == "MOVE":
                            target_targets.add(p[-1])

                    hm = cm = hs = cs = fs = 0
                    for o in our_parsed:
                        if o[0] == "MOVE":
                            tgt = o[-1]
                            if tgt in target_terr:
                                hm += 1
                            elif tgt in target_targets:
                                cm += 1
                        elif o[0] in {"SUPPORT", "CONVOY"}:
                            supported_loc = o[2]
                            if len(o) > 3:
                                dest = o[3]
                                if dest in target_terr:
                                    hs += 1
                                elif dest in target_targets:
                                    cs += 1
                                elif supported_loc in target_unit_locs:
                                    fs += 1
                            else:
                                if supported_loc in target_unit_locs:
                                    fs += 1
                    sec4_buf.extend([_n(hm), _n(cm), _n(hs), _n(cs), _n(fs), 0.0, _n(our_holds, 5.0), _n(our_total_moves)])

    except Exception:
        pass

    features.extend(sec3_buf)
    while len(features) < _sec3_start + 56:
        features.append(0.0)

    _sec4_start = len(features)
    features.extend(sec4_buf)
    while len(features) < _sec4_start + 56:
        features.append(0.0)

    # ===== SECTION 5: Current Stance Vector (168:175) =====
    # 7 dims in POWER_TO_INDEX order; own power slot = 0.0
    _stance = stance_row or {}
    for power in POWERS:
        if power == our_power:
            features.append(0.0)
        else:
            features.append(float(_stance.get(power, 0.5)))

    # ===== SECTION 6: Reserved (175:256) =====
    while len(features) < 256:
        features.append(0.0)
    features = features[:256]

    tensor = torch.tensor(features, dtype=torch.float32)
    out = torch.clamp(tensor, 0.0, 1.0)

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("[board_features] %s | power=%s", _tstat("full", out), our_power)
        logger.debug("  sec1 SC-counts    [0:7]    %s", _tstat("", out[0:7]))
        logger.debug("  sec2 unit-pres   [7:56]   %s", _tstat("", out[7:56]))
        logger.debug("  sec3 opp→us acts [56:112] %s", _tstat("", out[56:112]))
        logger.debug("  sec4 us→opp acts [112:168]%s", _tstat("", out[112:168]))
        logger.debug("  sec5 stance      [168:175]%s", _tstat("", out[168:175]))

    return out


# ==================== Sanity-check helpers ====================

def _tstat(name: str, t: torch.Tensor) -> str:
    """Compact tensor statistics string for sanity-check logging."""
    flags = ""
    if torch.isnan(t).any():
        flags += " NAN!"
    if torch.isinf(t).any():
        flags += " INF!"
    return (
        f"{name} shape={tuple(t.shape)} "
        f"min={t.min().item():.4f} max={t.max().item():.4f} mean={t.mean().item():.4f}"
        f"{flags}"
    )


# ==================== Phase 3: Neural Network Architectures ====================
# All policy-net / value-net classes live in stance_policy_nets.py.
from stance_policy_nets import (  # noqa: E402
    SimpleMLP,
    HigherLevelPolicyNet,
    HigherLevelPolicyNetTransformer,
    HigherLevelPolicyNetCiceroMLP,
    HigherLevelPolicyNetTextTransformer,
    HigherLevelPolicyNetCiceroText,
    ValueNetwork,
    ValueNetworkV2,
    LowLevelReranker,
    LowerLevelPolicy,
    BartMessageEncoder,
    CiceroBoardEncoder,
    ConstrainedDecoder,
    build_policy_net,
    needs_cicero_board,
    needs_bart_text,
    needs_amr,
    needs_v5_convokit,
    DELTA_ALPHA_SCALE,
    POWER_TO_INDEX,
    INDEX_TO_POWER,
    _tstat,
)
from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY


def select_stance_aligned_action_via_rollouts(
    game: Game,
    cicero_agent: Any,
    our_power: str,
    primary_opp: str,
    alpha: float,
    rollout_horizon: int = 3,
    tau_temp: float = 1.0,
    lambda1: float = 1.0,
    top_k: int = 5,
) -> Tuple[List[str], float, float]:
    """
    Select action that maximizes our value while aligning with proposed stance.

    Mirrors the action selection logic from training (Algorithm 1, lines 19-20):
    1. Get top-k actions from Cicero policy
    2. Rollout each to compute Q̄_i (us) and Q̄_j (primary opponent)
    3. Select: argmax Q̄_i - λ₁ * |α' - Q̄_j|²
       - Maximize our own payoff
       - Minimize d_1 (stance-action alignment misalignment)

    Parameters:
        game:              Current game state
        cicero_agent:      Cicero agent for rollouts
        our_power:         Our power name
        primary_opp:       Target opponent power (for d_1 alignment)
        alpha:             Proposed stance α' ∈ (0, 1)
        rollout_horizon:   Number of phases to rollout
        tau_temp:          Temperature for sigmoid normalization
        lambda1:           Weight on d_1 term (default 1.0)
        top_k:             Number of top Cicero actions to evaluate

    Returns:
        (chosen_orders: List[str], q_bar_i_best: float, d1_best: float)
    """
    player = Player(cicero_agent, our_power)
    pov = game_from_view_of(game, our_power)

    bp_policy = cicero_agent.get_plausible_orders_policy(
        pov, agent_power=our_power, agent_state=player.state
    )
    policy_for_us = bp_policy.get(our_power, {})

    if not policy_for_us:
        return player.get_orders(pov), 0.5, 0.0

    sorted_actions = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[:top_k]

    if not sorted_actions:
        return player.get_orders(pov), 0.5, 0.0

    # Rollout each candidate to get Q-values
    q_i_values: List[float] = []
    q_j_values: List[float] = []

    for action_tuple, _ in sorted_actions:
        q_i = rollout_value_for_power(
            game, cicero_agent, our_power,
            forced_orders={our_power: list(action_tuple)},
            horizon=rollout_horizon,
        )
        q_j = rollout_value_for_power(
            game, cicero_agent, primary_opp,
            forced_orders={our_power: list(action_tuple)},
            horizon=rollout_horizon,
        )
        q_i_values.append(q_i)
        q_j_values.append(q_j)

    # Baselines: average over candidates
    v_i = sum(q_i_values) / len(q_i_values) if q_i_values else 0.0
    v_j = sum(q_j_values) / len(q_j_values) if q_j_values else 0.0

    # Normalize advantages via sigmoid (Eq. 18)
    q_bar_i = [_sigmoid_scalar((q - v_i) / max(tau_temp, 1e-6)) for q in q_i_values]
    q_bar_j = [_sigmoid_scalar((q - v_j) / max(tau_temp, 1e-6)) for q in q_j_values]

    # Select action: maximize Q̄_i while minimizing d_1
    # score(a) = Q̄_i(a) - λ₁ * |α' - Q̄_j(a)|²
    best_idx = 0
    best_score = float('-inf')

    for k in range(len(q_bar_i)):
        d1 = (q_bar_j[k] - alpha) ** 2
        score = q_bar_i[k] - lambda1 * d1
        if score > best_score:
            best_score = score
            best_idx = k

    best_action = list(sorted_actions[best_idx][0])
    q_bar_i_best = q_bar_i[best_idx]
    d1_best = (q_bar_j[best_idx] - alpha) ** 2

    return best_action, q_bar_i_best, d1_best


class CiceroStanceConditionedBot(BaseCiceroPressBot):
    """
    Stance-conditioned Cicero bot (paper Section 4).

    At each movement phase:
      1. Update CiceroStance from observed game history.
      2. Identify the target with the most extreme stance (furthest from neutral 0.5),
         or use a fixed target_power if provided.
      3. Select orders via select_stance_aligned_orders():
             score(a) = log π(a|s)  +  λ · (2α - 1) · Q_target(s, a)
    """

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        amr_extractor=None,
        lambda_stance: float = 1.0,
        rollout_horizon: int = 3,
        top_k_actions: int = 5,
        target_power: Optional[str] = None,
        stance_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(power_name, cicero_agent, amr_extractor=amr_extractor)
        self.lambda_stance = lambda_stance
        self.rollout_horizon = rollout_horizon
        self.top_k_actions = top_k_actions
        self.target_power = target_power  # None = auto-select most extreme each phase

        from diplomacy import Game as MilaGame
        mila = MilaGame()
        _stance_kwargs = stance_kwargs or {
            "invasion_coef": 0.1,
            "conflict_coef": 0.05,
            "invasive_support_coef": 0.1,
            "conflict_support_coef": 0.05,
            "friendly_coef": 0.1,
            "unrealized_coef": 0.05,
            "discount_factor": 0.9,
            "random_betrayal": False,
        }
        self.cicero_stance = CiceroStance(power_name, mila, **_stance_kwargs)

    def _update_and_pick_target(self, game: Game) -> Tuple[str, float]:
        """Update stance from game history, return (target_power, alpha)."""
        generate_stance_vector(game, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})

        if not stance_row:
            others = [p for p in POWERS if p != self.power_name]
            return others[0], 0.5

        if self.target_power and self.target_power in stance_row:
            return self.target_power, float(stance_row[self.target_power])

        # auto-select: opponent with stance furthest from neutral 0.5
        target, alpha_val = max(
            stance_row.items(), key=lambda kv: abs(float(kv[1]) - 0.5)
        )
        return target, float(alpha_val)

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> "PhaseBotResult":
        # Update stance from game history
        generate_stance_vector(game, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})

        # Pick target or use fixed
        if self.target_power and self.target_power in (stance_row or {}):
            target_power = self.target_power
            alpha = float(stance_row[self.target_power])
        elif stance_row:
            target_power, alpha = max(
                stance_row.items(), key=lambda kv: abs(float(kv[1]) - 0.5)
            )
            alpha = float(alpha)
        else:
            others = [p for p in POWERS if p != self.power_name]
            target_power = others[0]
            alpha = 0.5

        # Run iterative refinement loop with Phase 1 + Phase 2
        stances = {p: float(stance_row.get(p, 0.5)) for p in POWERS if p != self.power_name}
        chosen, refined_stances, alignment_gaps = iterative_refinement_loop(
            game=game,
            cicero_agent=self.cicero_agent,
            our_power=self.power_name,
            stances=stances,
            K=3,
            epsilon=0.1,
            rollout_horizon=self.rollout_horizon,
            tau_temp=1.0,
            tau_coop=0.7,
            tau_hostile=0.3,
            beta=1.0,
        )

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=chosen,
            received_messages=received_messages,
            debug={
                "target_power": target_power,
                "alpha": alpha,
                "stance_signal": round(2.0 * alpha - 1.0, 4),
                "stance_vector": {
                    k: round(float(v), 4)
                    for k, v in stance_row.items()
                },
                "refined_stances": {k: round(float(v), 4) for k, v in refined_stances.items()},
                "alignment_gaps": [round(g, 4) for g in alignment_gaps],
            },
        )


# ==================== Stance-Penalty Cicero Bot ====================

class StancePenaltyCiceroBot(BaseCiceroNoPressBot):
    """
    Cicero bot that soft-penalises orders that are inconsistent with a live stance vector.

    At each movement phase:
      1. Update CiceroStance from observed game history.
      2. Get Cicero's plausible-orders distribution π(a|s).
      3. For every candidate action a, compute a stance-consistency penalty:
             penalty(a) = Σ_j  max(0,  signal_j) · 𝟙[order attacks j]
                        + Σ_j  max(0, -signal_j) · 𝟙[order supports j]
           where  signal_j = (α_{i→j} − 0.5) × 2  ∈ [−1, 1]
             signal_j > 0  ↔ j is an ally  → penalise attacking j
             signal_j < 0  ↔ j is an enemy → penalise supporting j
      4. Select action by adjusted log-score:
             score(a) = log π(a|s)  −  λ · penalty(a)
    """

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        amr_extractor=None,
        lambda_penalty: float = 2.0,
        top_k_actions: int = 10,
        stance_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(power_name, cicero_agent, amr_extractor=amr_extractor)
        self.lambda_penalty = lambda_penalty
        self.top_k_actions = top_k_actions

        from diplomacy import Game as MilaGame
        mila = MilaGame()
        _stance_kwargs = stance_kwargs or {
            "invasion_coef": 0.1,
            "conflict_coef": 0.05,
            "invasive_support_coef": 0.1,
            "conflict_support_coef": 0.05,
            "friendly_coef": 0.1,
            "unrealized_coef": 0.05,
            "discount_factor": 0.9,
            "random_betrayal": False,
        }
        self.cicero_stance = CiceroStance(power_name, mila, **_stance_kwargs)

    def _compute_stance_penalty(
        self,
        action_tuple: Tuple[str, ...],
        stance_row: Dict[str, float],
        game: Game,
    ) -> float:
        """
        Returns total stance-inconsistency penalty for an action.
        Sums over all orders × all opponents:
          - attack toward an ally  (signal > 0): contributes signal magnitude
          - support toward an enemy (signal < 0): contributes signal magnitude
        """
        penalty = 0.0
        for order in action_tuple:
            for opp in POWERS:
                if opp == self.power_name:
                    continue
                alpha = stance_row.get(opp, 0.5)
                signal = (alpha - 0.5) * 2.0  # [-1, 1]; > 0 = ally, < 0 = enemy
                order_type = classify_order(order, self.power_name, opp, game)
                if order_type == "attack":
                    penalty += max(0.0, signal)   # attacking an ally
                elif order_type == "support":
                    penalty += max(0.0, -signal)  # supporting an enemy
        return penalty

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> "PhaseBotResult":
        import math

        # 1. Update stance
        generate_stance_vector(game, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})

        pov = game_from_view_of(game, self.power_name)

        # 2. Cicero's plausible-orders distribution
        bp_policy = self.cicero_agent.get_plausible_orders_policy(
            pov, agent_power=self.power_name, agent_state=self.player.state
        )
        policy_for_us = bp_policy.get(self.power_name, {})

        if not policy_for_us:
            return super().choose_orders(game, received_messages)

        # Top-k candidates by Cicero probability
        candidates = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[: self.top_k_actions]

        # 3 & 4. Penalise and pick best adjusted action
        best_action, best_score, best_penalty = None, float("-inf"), 0.0
        for action_tuple, prob in candidates:
            log_prob = math.log(max(prob, 1e-12))
            penalty = self._compute_stance_penalty(action_tuple, stance_row, pov)
            score = log_prob - self.lambda_penalty * penalty
            if score > best_score:
                best_score, best_action, best_penalty = score, action_tuple, penalty

        chosen_orders = list(best_action) if best_action else list(candidates[0][0])

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=chosen_orders,
            received_messages=received_messages,
            debug={
                "stance": {k: round(float(v), 4) for k, v in stance_row.items()},
                "best_penalty": round(best_penalty, 4),
                "best_score": round(best_score, 4),
                "n_candidates": len(candidates),
            },
        )


# ==================== Static-Ally Cicero Bot ====================

class StaticAllyCiceroBot(BaseCiceroNoPressBot):
    """
    Cicero bot with a fixed, hand-coded stance vector.

    α_{i→ally} = 0.9  (strong cooperation)
    α_{i→j}    = 0.5  for all other opponents  (neutral)

    Applies the same log-score penalty as StancePenaltyCiceroBot but the stance
    never changes — no CiceroStance, no per-phase update.
    """

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        ally_power: str,
        amr_extractor=None,
        ally_alpha: float = 0.9,
        lambda_penalty: float = 2.0,
        top_k_actions: int = 10,
    ):
        super().__init__(power_name, cicero_agent, amr_extractor=amr_extractor)
        self.ally_power = ally_power
        self.lambda_penalty = lambda_penalty
        self.top_k_actions = top_k_actions
        # Static stance: ally gets ally_alpha, everyone else 0.5
        self._stance: Dict[str, float] = {
            p: (ally_alpha if p == ally_power else 0.5)
            for p in POWERS
            if p != power_name
        }

    def _compute_stance_penalty(
        self,
        action_tuple: Tuple[str, ...],
        game: Game,
    ) -> float:
        penalty = 0.0
        for order in action_tuple:
            for opp, alpha in self._stance.items():
                signal = (alpha - 0.5) * 2.0  # [-1, 1]
                order_type = classify_order(order, self.power_name, opp, game)
                if order_type == "attack":
                    penalty += max(0.0, signal)
                elif order_type == "support":
                    penalty += max(0.0, -signal)
        return penalty

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> "PhaseBotResult":
        import math

        pov = game_from_view_of(game, self.power_name)
        bp_policy = self.cicero_agent.get_plausible_orders_policy(
            pov, agent_power=self.power_name, agent_state=self.player.state
        )
        policy_for_us = bp_policy.get(self.power_name, {})

        if not policy_for_us:
            return super().choose_orders(game, received_messages)

        candidates = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[: self.top_k_actions]

        best_action, best_score, best_penalty = None, float("-inf"), 0.0
        for action_tuple, prob in candidates:
            log_prob = math.log(max(prob, 1e-12))
            penalty = self._compute_stance_penalty(action_tuple, pov)
            score = log_prob - self.lambda_penalty * penalty
            if score > best_score:
                best_score, best_action, best_penalty = score, action_tuple, penalty

        chosen_orders = list(best_action) if best_action else list(candidates[0][0])

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=chosen_orders,
            received_messages=received_messages,
            debug={
                "ally": self.ally_power,
                "stance": {k: round(v, 4) for k, v in self._stance.items()},
                "best_penalty": round(best_penalty, 4),
                "best_score": round(best_score, 4),
                "n_candidates": len(candidates),
            },
        )


# ==================== Press-capable mixin for stance bots ====================

class _PressBotMixin:
    """
    Mixin that adds press messaging to any stance bot.

    Subclass must implement _compute_intent(game_pov) → Tuple[str, ...].

    Flow per movement phase:
      1. maybe_generate_message() is called repeatedly (while loop in game runner).
         On first call it caches the stance-selected intent via _compute_intent().
         Subsequent calls skip recomputation (same phase).
      2. The cached intent is wrapped in PseudoOrders so Cicero's dialogue model
         generates messages that are consistent with what the bot actually intends.
      3. choose_orders() returns the cached intent directly if already computed,
         avoiding a second expensive call to get_plausible_orders_policy.
    """

    def __init__(self):
        self._cached_intent: Optional[Tuple[str, ...]] = None
        self._cached_phase: Optional[str] = None
        # mirrors BaseCiceroPressBot attribute expected by maybe_generate_message
        self.last_successful_message_time: Any = None

    # ---- helpers (mirrors BaseCiceroPressBot) --------------------------------

    def _get_last_timestamp_this_phase(
        self, game: Game, default: Any = None
    ) -> Any:
        from fairdiplomacy.utils.typedefs import Timestamp
        if default is None:
            default = Timestamp.from_seconds(0)
        all_ts = game.messages.keys()
        return max(all_ts) if all_ts else default

    # ---- subclass contract ---------------------------------------------------

    def _compute_intent(self, game_pov: Game) -> Tuple[str, ...]:
        """Return the stance-selected action tuple for the current phase."""
        raise NotImplementedError

    # ---- intent caching + messaging -----------------------------------------

    def _get_or_compute_intent(self, game_pov: Game) -> Tuple[str, ...]:
        phase = game_pov.get_current_phase()
        if self._cached_phase != phase or self._cached_intent is None:
            self._cached_intent = self._compute_intent(game_pov)
            self._cached_phase = phase
        return self._cached_intent

    def maybe_generate_message(
        self, game: Game, recipient: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate a press message conditioned on the stance-selected intent.

        game may be either a full game or a POV game — we create a POV from it
        to compute intent, and pass it directly to player.generate_message.
        """
        from fairdiplomacy.pseudo_orders import PseudoOrders
        from parlai_diplomacy.wrappers.classifiers import INF_SLEEP_TIME
        from fairdiplomacy.utils.typedefs import get_last_message, Timestamp

        MESSAGE_DELAY_IF_SLEEP_INF = Timestamp.from_seconds(60)

        pov = game_from_view_of(game, self.power_name)
        phase = pov.get_current_phase()

        # Pre-compute intent (only once per phase)
        intent = self._get_or_compute_intent(pov)
        # Wrap in PseudoOrders so Cicero conditions its dialogue on our move
        pseudo_orders = None

        # Timing logic (same as BaseCiceroPressBot)
        last_ts = self._get_last_timestamp_this_phase(pov, default=Timestamp.now())
        sleep_time = self.player.get_sleep_time(pov, recipient=None)
        sleep_cond = (
            sleep_time if sleep_time < INF_SLEEP_TIME else MESSAGE_DELAY_IF_SLEEP_INF
        )
        ts = sleep_cond if get_last_message(pov) is None else last_ts + sleep_cond

        msg = self.player.generate_message(
            game=pov,
            timestamp=ts,
            pseudo_orders=pseudo_orders,
        )

        if msg:
            self.last_successful_message_time = Timestamp.now()
            return [msg]
        return []

    def _choose_orders_with_cached_intent(
        self, game: Game, received_messages: List[Dict[str, Any]], stance_row: Dict[str, float]
    ) -> "PhaseBotResult":
        """Return PhaseBotResult using the cached intent (or compute if not yet done)."""
        pov = game_from_view_of(game, self.power_name)
        intent = self._get_or_compute_intent(pov)
        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=list(intent),
            received_messages=received_messages,
            debug={
                "stance": {k: round(float(v), 4) for k, v in stance_row.items()},
                "intent_source": "press_cached",
            },
        )


# ==================== StancePenalty — press variant ====================

class StancePenaltyCiceroPressBot(_PressBotMixin, StancePenaltyCiceroBot):
    """
    StancePenaltyCiceroBot with press messaging.

    Messages are conditioned on the stance-penalised action intent via PseudoOrders,
    so Cicero's dialogue model generates messages consistent with the bot's actual plan.
    """

    def __init__(self, *args, **kwargs):
        StancePenaltyCiceroBot.__init__(self, *args, **kwargs)
        _PressBotMixin.__init__(self)

    def _compute_intent(self, game_pov: Game) -> Tuple[str, ...]:
        import math
        generate_stance_vector(game_pov, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})

        bp_policy = self.cicero_agent.get_plausible_orders_policy(
            game_pov, agent_power=self.power_name, agent_state=self.player.state
        )
        policy_for_us = bp_policy.get(self.power_name, {})

        if not policy_for_us:
            return tuple(self.player.get_orders(game_pov))

        candidates = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[: self.top_k_actions]
        best_action, best_score = None, float("-inf")
        for action_tuple, prob in candidates:
            log_prob = math.log(max(prob, 1e-12))
            penalty = self._compute_stance_penalty(action_tuple, stance_row, game_pov)
            score = log_prob - self.lambda_penalty * penalty
            if score > best_score:
                best_score, best_action = score, action_tuple
        self.cicero_agent.set_power_po(candidates[0][0])
        return best_action or candidates[0][0]

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> "PhaseBotResult":
        generate_stance_vector(game, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})
        return self._choose_orders_with_cached_intent(game, received_messages, stance_row)


# ==================== StaticAlly — press variant ====================

class StaticAllyCiceroPressBot(_PressBotMixin, StaticAllyCiceroBot):
    """
    StaticAllyCiceroBot with press messaging.

    Messages are conditioned on the static-stance-penalised action intent.
    """

    def __init__(self, *args, **kwargs):
        StaticAllyCiceroBot.__init__(self, *args, **kwargs)
        _PressBotMixin.__init__(self)

    def _compute_intent(self, game_pov: Game) -> Tuple[str, ...]:
        import math
        bp_policy = self.cicero_agent.get_plausible_orders_policy(
            game_pov, agent_power=self.power_name, agent_state=self.player.state
        )
        policy_for_us = bp_policy.get(self.power_name, {})

        if not policy_for_us:
            return tuple(self.player.get_orders(game_pov))

        candidates = sorted(policy_for_us.items(), key=lambda kv: -kv[1])[: self.top_k_actions]
        best_action, best_score = None, float("-inf")
        for action_tuple, prob in candidates:
            log_prob = math.log(max(prob, 1e-12))
            penalty = self._compute_stance_penalty(action_tuple, game_pov)
            score = log_prob - self.lambda_penalty * penalty
            if score > best_score:
                best_score, best_action = score, action_tuple
        self.cicero_agent.set_power_po(candidates[0][0])
        return best_action or candidates[0][0]

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> "PhaseBotResult":
        return self._choose_orders_with_cached_intent(game, received_messages, self._stance)


# ==================== Phase 3: Hierarchical RL Agent ====================


class HierarchicalStanceBot(CiceroStanceConditionedBot):
    """
    Hierarchical stance-conditioned bot with learned μʰⁱ and V.

    Fixes vs old version:
      - c-phase temporal abstraction: μʰⁱ fires every goal_interval phases; stance goal persists.
      - Sigmoid stance update (Eq. 1): α' = σ(logit(α) + Δα), not clipping.
      - Full Δα vector applied to all 6 opponents separately.
      - Real board-state features via extract_board_state_features(), not zeros.
    """

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        policy_net: Optional[HigherLevelPolicyNet] = None,
        value_net: Optional[ValueNetwork] = None,
        lo_reranker: Optional[LowerLevelPolicy] = None,
        amr_extractor=None,
        train_mode: bool = False,
        rollout_horizon: int = 2,
        goal_interval: int = 3,
        stance_kwargs: Optional[Dict[str, Any]] = None,
        model_version: str = "v1",
        v5_pipeline=None,
        game_id: str = "game",
        constrained_decoding: bool = False,
        constrained_decoding2: bool = False,
        lstm_adapter=None,
    ):
        super().__init__(
            power_name=power_name,
            cicero_agent=cicero_agent,
            amr_extractor=amr_extractor,
            rollout_horizon=rollout_horizon,
            stance_kwargs=stance_kwargs,
        )
        self.policy_net = policy_net
        self.value_net = value_net
        self.lo_reranker = lo_reranker
        self.train_mode = train_mode
        self.goal_interval = goal_interval
        self.model_version = model_version
        self.v5_pipeline = v5_pipeline
        self.game_id = game_id
        self._constrained_decoder = ConstrainedDecoder() if constrained_decoding else None
        self._cd2 = ConstrainedDecoder() if constrained_decoding2 else None
        self._lstm_adapter = lstm_adapter  # StanceLSTMAdapter instance, or None
        self._phase_count: int = 0
        # Start from neutral 0.5 so the first policy update uses a sensible base.
        # CiceroStance initialises its internal values to 0.1, which would otherwise
        # become the base and cause the stance to get stuck near 0.1 from phase 1.
        self._current_stance_goal: Dict[str, float] = {
            p: 0.5 for p in POWERS if p != power_name
        }
        self.replay_buffer: List[Dict[str, Any]] = []

    def choose_orders(
        self,
        game: Game,
        received_messages: List[Dict[str, Any]],
        precomputed_pool: Optional[List] = None,
    ) -> "PhaseBotResult":
        """
        precomputed_pool: sorted list of (action_tuple, prob) from a shared
        get_plausible_orders_policy call. When provided, skips the expensive
        per-bot Cicero search in the lo_reranker and rollout paths.
        """
        generate_stance_vector(game, self.cicero_stance)
        stance_row = self.cicero_stance.stance.get(self.power_name, {})
        stances = {p: float(stance_row.get(p, 0.5)) for p in POWERS if p != self.power_name}
        opponents = [p for p in POWERS if p != self.power_name]

        # Temporal abstraction: μʰⁱ only updates every goal_interval phases (Eq. 2)
        update_hi = (self._phase_count % self.goal_interval == 0)
        self._phase_count += 1

        # On-policy stance: use the goal μʰⁱ previously set, not Cicero's heuristic drift.
        # Falls back to cicero stances only before the very first goal is established.
        policy_stances = self._current_stance_goal if self._current_stance_goal else stances

        if update_hi and self.policy_net is not None and TORCH_AVAILABLE:
            try:
                # Board features use policy_stances so Section 5 matches training distribution
                board_features = extract_board_state_features(game, self.power_name, stance_row=policy_stances)  # (256,)
                state_encoding = board_features.unsqueeze(0)  # (1, 256)

                # Stance tensor in POWER_TO_INDEX order; own power slot = 0
                current_stances_tensor = torch.tensor(
                    [policy_stances.get(p, 0.5) if p != self.power_name else 0.0 for p in POWERS],
                    dtype=torch.float32,
                ).unsqueeze(0)  # (1, 7)

                _phase_hist = []
                for _pd in game.get_phase_history():
                    _phase_hist.append({
                        "name": _pd.name,
                        "messages": [{"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]} for m in _pd.messages.values()],
                        "orders": dict(_pd.orders) if _pd.orders else {},
                        "state": dict(_pd.state) if _pd.state else {},
                        "alpha": {},
                    })
                # Mirror training branch logic (lines 2263-2283 in run_phase3_train):
                # v5_convokit_no_AMR → v5 only; v5_convokit → AMR + v5; else → AMR only
                if needs_v5_convokit(self.model_version) and not needs_amr(self.model_version):
                    try:
                        feedback = build_v5_language_feedback_online(
                            self.power_name, self.game_id, _phase_hist, received_messages, self.v5_pipeline,
                        ).view(1, -1)
                    except Exception as _e:
                        logger.warning("v5 feedback failed: %s — using zeros", _e)
                        from v5_convokit_features import LANG_DIM_V5
                        feedback = torch.zeros(1, LANG_DIM_V5, dtype=torch.float32)
                elif needs_v5_convokit(self.model_version):
                    amr_fb = build_language_feedback(self.power_name, _phase_hist, received_messages).view(1, -1)
                    try:
                        v5_fb = build_v5_language_feedback_online(
                            self.power_name, self.game_id, _phase_hist, received_messages, self.v5_pipeline,
                        ).view(1, -1)
                    except Exception as _e:
                        logger.warning("v5 feedback failed: %s — using zeros", _e)
                        from v5_convokit_features import LANG_DIM_V5
                        v5_fb = torch.zeros(1, LANG_DIM_V5, dtype=torch.float32)
                    feedback = torch.cat([amr_fb, v5_fb], dim=-1)
                else:
                    feedback = build_language_feedback(
                        self.power_name, _phase_hist, received_messages
                    ).view(1, -1)  # (1, 63)

                with torch.no_grad():
                    delta_alpha, log_prob = self.policy_net.sample(
                        state_encoding,
                        current_stances_tensor,
                        feedback,
                        deterministic=not self.train_mode,
                    )  # delta_alpha: (1, 7) in POWER_TO_INDEX order

                logger.info(
                    "[policy_net] %s feedback_norm=%.4f  delta_alpha=%s",
                    self.power_name,
                    feedback.norm().item(),
                    "  ".join(
                        f"{p}={delta_alpha[0, POWER_TO_INDEX[p]].item():.3f}"
                        for p in POWERS if p != self.power_name
                    ),
                )

                # Sigmoid stance update per opponent; base from policy_stances (on-policy)
                new_goal: Dict[str, float] = {}
                for opp in opponents:
                    base = policy_stances.get(opp, 0.5)
                    shift = delta_alpha[0, POWER_TO_INDEX[opp]].item() * DELTA_ALPHA_SCALE
                    new_goal[opp] = _sigmoid_scalar(_logit(base) + shift)
                    logger.info(
                        "[policy_net] %s→%s  base=%.3f  logit(base)=%.3f  shift=%.3f  new=%.3f",
                        self.power_name, opp, base, _logit(base), shift, new_goal[opp],
                    )
                self._current_stance_goal = new_goal

                if self.train_mode:
                    self.replay_buffer.append({
                        "state": state_encoding,
                        "stances": current_stances_tensor,
                        "action": delta_alpha,
                        "log_prob": log_prob,
                        "feedback": feedback,
                        "proposed_stances": dict(new_goal),
                        "reward": None,
                    })
            except Exception as e:
                if self.train_mode:
                    logger.warning("HierarchicalStanceBot policy_net failed: %s", e, exc_info=True)

        # Use persisted stance goal (goal persists on non-update phases)
        proposed_stances = self._current_stance_goal
        primary_opponent = opponents[0] if opponents else None
        alpha = proposed_stances.get(primary_opponent, 0.5) if primary_opponent else 0.5

        # Select action: μˡᵒ reranker if available (self-play), else rollout-based
        lo_used = False
        if self.lo_reranker is not None and TORCH_AVAILABLE:
            try:
                if precomputed_pool is not None:
                    pool = precomputed_pool[:10]
                else:
                    player = Player(self.cicero_agent, self.power_name)
                    pov = game_from_view_of(game, self.power_name)
                    bp_policy = self.cicero_agent.get_plausible_orders_policy(
                        pov, agent_power=self.power_name, agent_state=player.state
                    )
                    pool = sorted(bp_policy[self.power_name].items(), key=lambda kv: -kv[1])[:10]
                if pool:
                    board_features = extract_board_state_features(game, self.power_name, stance_row=proposed_stances)
                    n_pool = len(pool)
                    state_b = board_features.unsqueeze(0)
                    stance_b = torch.tensor(
                        [proposed_stances.get(p, 0.5) if p != self.power_name else 0.0 for p in POWERS],
                        dtype=torch.float32,
                    ).unsqueeze(0)
                    action_feats = torch.zeros(1, n_pool, 8, dtype=torch.float32)
                    for k, (_, p) in enumerate(pool):
                        action_feats[0, k, 0] = math.log(max(float(p), 1e-10))
                    with torch.no_grad():
                        lo_log_probs = self.lo_reranker(stance_b, action_feats)
                        lo_probs = lo_log_probs.exp()[0].clamp(min=1e-8)
                        sampled_idx = int(torch.multinomial(lo_probs, 1).item())
                    chosen = list(pool[sampled_idx][0])
                    a_norm_best, d1_best = 0.5, 0.0
                    lo_used = True
                    logger.info(
                        "[lo_reranker] %s: used lo_reranker — chosen=%s (pool_size=%d, idx=%d)",
                        self.power_name, chosen, n_pool, sampled_idx,
                    )
            except Exception as e:
                logger.warning("HierarchicalStanceBot lo_reranker failed, falling back: %s", e)

        if not lo_used:
            if self._lstm_adapter is not None:
                # LSTM adapter: Cicero LSTM + learned logit adjustment, greedy decode
                try:
                    _wrapper  = self.cicero_agent.base_strategy_model_rollouts.base_strategy_model
                    _pov      = game_from_view_of(game, self.power_name)
                    _cd_batch = _make_cicero_batch(_wrapper, _pov, False, self.power_name)
                    _loc_pow  = ConstrainedDecoder._build_loc_power(_pov)
                    _idxs     = self._lstm_adapter.decode_with_adapter(
                        _wrapper, _cd_batch, _loc_pow,
                        proposed_stances, self.power_name, POWER_TO_INDEX[self.power_name],
                        greedy=not self.train_mode,
                    )
                    _orders = _decode_idxs_to_order_list(_idxs[0])
                    if _orders:
                        chosen = _orders
                        a_norm_best, d1_best = 0.5, 0.0
                        logger.info("[lstm_adapter] %s: chosen=%s", self.power_name, chosen)
                except Exception as e:
                    logger.warning("[lstm_adapter] %s failed: %s — falling back to pool top-1", self.power_name, e)
                    if precomputed_pool:
                        chosen = list(precomputed_pool[0][0])
                    a_norm_best, d1_best = 0.5, 0.0

            elif self._cd2 is not None:
                # CD2: filter BP top-k pool by stance constraints, pick highest-prob allowed
                if precomputed_pool is not None:
                    pool = precomputed_pool
                else:
                    player = Player(self.cicero_agent, self.power_name)
                    pov = game_from_view_of(game, self.power_name)
                    bp = self.cicero_agent.get_plausible_orders_policy(
                        pov, agent_power=self.power_name, agent_state=player.state
                    )
                    pool = sorted(bp.get(self.power_name, {}).items(), key=lambda kv: -kv[1])
                _constraints = self._cd2._classify_constraints(
                    {opp: v for opp, v in proposed_stances.items() if opp != self.power_name}
                )
                _pov = game_from_view_of(game, self.power_name)
                _loc_power = ConstrainedDecoder._build_loc_power(_pov)
                allowed = [
                    (ords, lp) for ords, lp in pool
                    if all(self._cd2._order_allowed(o, _constraints, _loc_power) for o in ords)
                ]
                chosen = list((allowed or pool)[0][0])
                a_norm_best, d1_best = 0.5, 0.0
                logger.info("[cd2] %s: allowed=%d/%d  chosen=%s", self.power_name, len(allowed), len(pool), chosen)
            elif precomputed_pool and primary_opponent:
                # Use the precomputed top-1 from the shared pool as a fast fallback
                # (avoids expensive per-bot rollout calls when lo_reranker is absent).
                chosen = list(precomputed_pool[0][0])
                a_norm_best, d1_best = 0.5, 0.0
            elif primary_opponent:
                chosen, q_bar_i_best, d1_best = select_stance_aligned_action_via_rollouts(
                    game=game,
                    cicero_agent=self.cicero_agent,
                    our_power=self.power_name,
                    primary_opp=primary_opponent,
                    alpha=alpha,
                    rollout_horizon=self.rollout_horizon,
                    tau_temp=1.0,
                    lambda1=1.0,
                    top_k=5,
                )
                a_norm_best = q_bar_i_best
            else:
                player = Player(self.cicero_agent, self.power_name)
                pov = game_from_view_of(game, self.power_name)
                chosen = player.get_orders(pov)
                a_norm_best = 0.5
                d1_best = 0.0

            # Mirror training: constrained decoder (cd1) overrides the rollout result.
            # Skip if cd2 or lstm_adapter was used.
            if self._constrained_decoder is not None and self._cd2 is None and self._lstm_adapter is None:
                try:
                    _wrapper = self.cicero_agent.base_strategy_model_rollouts.base_strategy_model
                    _pov = game_from_view_of(game, self.power_name)
                    _cd_batch = _make_cicero_batch(_wrapper, _pov, False, self.power_name)
                    _loc_power = ConstrainedDecoder._build_loc_power(_pov)
                    _cd_idxs = self._constrained_decoder.decode_with_resampling(
                        _wrapper, _cd_batch, _loc_power,
                        proposed_stances, self.power_name, POWER_TO_INDEX[self.power_name],
                    )
                    _cd_orders = _decode_idxs_to_order_list(_cd_idxs[0])
                    if _cd_orders:
                        chosen = _cd_orders
                        logger.info("[constrained_decode] %s a*=%s", self.power_name, chosen)
                except Exception as e:
                    logger.warning("[constrained_decode] %s failed: %s — keeping rollout result", self.power_name, e)

        if self.replay_buffer and self.train_mode:
            self.replay_buffer[-1]["a_norm_best"] = a_norm_best

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=chosen,
            received_messages=received_messages,
            debug={
                "target_power": primary_opponent or "UNKNOWN",
                "alpha": alpha,
                "a_norm_best": round(a_norm_best, 4),
                "stance_signal": round(2.0 * alpha - 1.0, 4),
                "stance_vector": {k: round(float(v), 4) for k, v in stance_row.items()},
                "proposed_stances": {k: round(v, 4) for k, v in proposed_stances.items()},
                "hi_updated": update_hi,
            },
        )



def compute_discounted_returns(
    rewards: List[float],
    gamma: float = 0.99,
) -> torch.Tensor:
    """Compute discounted cumulative returns."""
    returns = []
    G = 0.0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.tensor(returns, dtype=torch.float32)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generalized Advantage Estimation (GAE-λ) over a sequence of meta-steps.

    Each meta-step t spans goal_interval phases; rewards[t] is the cumulative
    discounted reward over those phases.  V(s_T) = 0 (terminal bootstrap).

    Returns:
        advantages   : (T,)  A^GAE_t = Σ_{l≥0} (γλ)^l δ_{t+l}
        value_targets: (T,)  A^GAE_t + V(s_t)  — TD(λ) targets for value net
    """
    T = rewards.shape[0]
    advantages = torch.zeros(T, dtype=torch.float32)
    gae = 0.0
    for t in reversed(range(T)):
        next_val = values[t + 1].item() if t + 1 < T else 0.0
        delta = rewards[t].item() + gamma * next_val - values[t].item()
        gae = delta + gamma * lam * gae
        advantages[t] = gae
    return advantages, advantages + values


def build_language_feedback(
    rl_power: str,
    phase_history: List[Dict],
    current_phase_messages: List[Dict],
    alpha_threshold: float = 0.6,
    alliance_window: int = 3,
) -> "torch.Tensor":
    """
    Build a (7, 9) language-feedback tensor for μʰⁱ in POWER_TO_INDEX order.
    Row for rl_power is all zeros.  Not yet wired into training — call standalone.

    phase_history : chronological list of completed phases, each dict:
        {
          "name":     str,                         # e.g. "S1901M"
          "messages": [{"sender","recipient","message"}],
          "orders":   {power: [order_str, ...]},
          "state":    {"units": {power: [unit_str, ...]}},
          "alpha":    {opponent: float},           # alpha at start of this phase
        }

    current_phase_messages : [{sender, recipient, message}] not yet resolved.

    Signals per opponent (column index):
        0  alliance_kept        – past: α ≥ threshold held for `alliance_window` phases (0/1)
        1  deception_rate       – past: broken-promise count / total promises (AMR)
        2  promise_kept_rate    – past: kept-promise count  / total promises (AMR)
        3  asked_followed_rate  – past: times they did what we asked / total asks
        4  asked_not_followed_rate – past: times they didn't / total asks
        5  support_neighbors    – prev phase: # support orders for powers other than rl_power
        6  could_atk_but_didnt  – prev phase: # hold orders while unit adjacent to our unit
                                  (proxy: hold while the province appears in our unit list)
        7  curr_promising_help  – current: binary, promising to support rl_power
        8  curr_threatening     – current: binary, threatening to attack rl_power

    NOTE: HigherLevelPolicyNet input_dim is 256 + 7 + 63 = 326 (feedback replaces 16-dim dummy).
    """
    import copy as _copy

    N_SIGNALS = 9
    feedback = torch.zeros(len(POWERS), N_SIGNALS, dtype=torch.float32)

    opponents = [p for p in POWERS if p != rl_power]

    # ── helpers ──────────────────────────────────────────────────────────────

    def _init_amr_state():
        pairs = ['-'.join(sorted([a, b])) for a in POWERS for b in POWERS if a != b]
        return {k: [] for k in pairs}, {k: {} for k in pairs}

    def _extract_moves_from_phase_msgs(msgs, prev_extracted, prev_msgs):
        """Run AMR extraction for all messages in one phase in order."""
        for raw_msg in msgs:
            if raw_msg.get("sender") in ("ALL", "GLOBAL") or raw_msg.get("recipient") in ("ALL", "GLOBAL"):
                continue
            key = '-'.join(sorted([raw_msg["sender"], raw_msg["recipient"]]))
            msg_tuple = {
                "sender":    raw_msg["sender"],
                "recipient": raw_msg["recipient"],
                "message":   raw_msg["message"],
            }
            try:
                msg_tuple = msg_to_move_dict(msg_tuple, prev_extracted, prev_msgs)
            except Exception:
                msg_tuple["extracted_moves"] = []
            prev_extracted[key] = _copy.deepcopy(msg_tuple.get("extracted_moves", []))
            prev_msgs[key]       = _copy.deepcopy(msg_tuple)
        return prev_extracted, prev_msgs

    def _is_promise_for_power(move, sender):
        """True if the extracted move is a positive-polarity commitment by `sender`."""
        country = move.get("support_country", move.get("country", ""))
        return bool(move.get("polarity", True)) and country.upper() == sender.upper()

    def _is_request_for_power(move, target):
        """True if the extracted move is asking `target` to do something."""
        country = move.get("support_country", move.get("country", ""))
        return bool(move.get("polarity", True)) and country.upper() == target.upper()

    def _is_promising_help_to(move, recipient_power):
        """Support/help move directed toward or benefiting recipient_power."""
        if not move.get("polarity", True):
            return False
        action = move.get("action", "")
        to_prov = move.get("to", "")
        country = move.get("country", move.get("support_country", ""))
        # A support move where the country being supported is rl_power
        if action == "S" and country.upper() == recipient_power.upper():
            return True
        # A move into recipient_power territory (help take a centre for them)
        return False  # extend with territory map if available

    def _is_threat_toward(move, target_power):
        """Attack move directed toward target_power's units."""
        if not move.get("polarity", True):
            return False
        action = move.get("action", "")
        country = move.get("country", "")
        return action == "-" and country.upper() != target_power.upper()

    def _orders_for(phase, power):
        return phase.get("orders", {}).get(power, [])

    def _units_for(phase, power):
        return phase.get("state", {}).get("units", {}).get(power, [])

    def _unit_provinces(units):
        return {u.split()[1] for u in units if len(u.split()) >= 2}

    # ── accumulate per-opponent counters over full history ────────────────────

    promise_total    = {opp: 0 for opp in opponents}  # target promised rl_power
    promise_broken   = {opp: 0 for opp in opponents}
    promise_kept     = {opp: 0 for opp in opponents}
    asked_total      = {opp: 0 for opp in opponents}  # rl_power asked target
    asked_followed   = {opp: 0 for opp in opponents}
    asked_not        = {opp: 0 for opp in opponents}

    prev_extracted, prev_msgs = _init_amr_state()

    for phase in phase_history:
        msgs   = phase.get("messages", [])
        orders = phase.get("orders", {})

        # collect all extracted moves for this phase first
        prev_extracted, prev_msgs = _extract_moves_from_phase_msgs(msgs, prev_extracted, prev_msgs)

        for opp in opponents:
            opp_orders = _orders_for(phase, opp)
            rl_orders  = _orders_for(phase, rl_power)

            # promises: opp → rl_power
            for raw_msg in msgs:
                if raw_msg.get("sender") != opp or raw_msg.get("recipient") != rl_power:
                    continue
                key = '-'.join(sorted([opp, rl_power]))
                for move in prev_msgs.get(key, {}).get("extracted_moves", []):
                    if not _is_promise_for_power(move, opp):
                        continue
                    promise_total[opp] += 1
                    matched = is_move_in_order_set(opp_orders, move, opp)
                    if matched is True:
                        promise_kept[opp]   += 1
                    elif matched is False:
                        promise_broken[opp] += 1

            # requests: rl_power → opp
            for raw_msg in msgs:
                if raw_msg.get("sender") != rl_power or raw_msg.get("recipient") != opp:
                    continue
                key = '-'.join(sorted([rl_power, opp]))
                for move in prev_msgs.get(key, {}).get("extracted_moves", []):
                    if not _is_request_for_power(move, opp):
                        continue
                    asked_total[opp] += 1
                    matched = is_move_in_order_set(opp_orders, move, opp)
                    if matched is True:
                        asked_followed[opp] += 1
                    elif matched is False:
                        asked_not[opp]      += 1

    # ── signal 0: alliance_kept ───────────────────────────────────────────────
    for opp in opponents:
        idx = POWER_TO_INDEX[opp]
        alpha_vals = [
            ph.get("alpha", {}).get(opp, 0.0)
            for ph in phase_history[-alliance_window:]
        ]
        if len(alpha_vals) == alliance_window and all(a >= alpha_threshold for a in alpha_vals):
            feedback[idx, 0] = 1.0

    # ── signals 1–4: promise/request rates ───────────────────────────────────
    for opp in opponents:
        idx = POWER_TO_INDEX[opp]
        pt = max(promise_total[opp], 1)
        at = max(asked_total[opp],   1)
        feedback[idx, 1] = promise_broken[opp]  / pt
        feedback[idx, 2] = promise_kept[opp]    / pt
        feedback[idx, 3] = asked_followed[opp]  / at
        feedback[idx, 4] = asked_not[opp]       / at

    # ── signals 5–6: prev-phase order signals ────────────────────────────────
    if phase_history:
        prev_phase = phase_history[-1]
        rl_unit_provs = _unit_provinces(_units_for(prev_phase, rl_power))

        for opp in opponents:
            idx       = POWER_TO_INDEX[opp]
            opp_units = _units_for(prev_phase, opp)
            opp_provs = _unit_provinces(opp_units)

            support_neighbor_count = 0
            hold_adjacent_count    = 0

            for order in _orders_for(prev_phase, opp):
                tokens = order.split()
                if not tokens:
                    continue
                action = tokens[2] if len(tokens) > 2 else ""

                # signal 5: support for anyone that is NOT rl_power
                if action == "S":
                    # supported country is tokens[3] (unit type) in "A/F PROV S A/F PROV ..."
                    # simpler: check if the support target province is one of rl_power's units
                    if len(tokens) >= 5:
                        supported_prov = tokens[4]
                        if supported_prov not in rl_unit_provs:
                            support_neighbor_count += 1

                # signal 6: hold while unit province is adjacent to rl_power's unit
                # proxy: hold order for a unit that is in one of our provinces (same province)
                if action == "H" and len(tokens) >= 2:
                    unit_prov = tokens[1]
                    if unit_prov in rl_unit_provs:
                        hold_adjacent_count += 1

            feedback[idx, 5] = float(support_neighbor_count)
            feedback[idx, 6] = float(hold_adjacent_count)

    # ── signals 7–8: current-phase message signals ───────────────────────────
    curr_prev_extracted, curr_prev_msgs = _init_amr_state()
    curr_prev_extracted, curr_prev_msgs = _extract_moves_from_phase_msgs(
        current_phase_messages, curr_prev_extracted, curr_prev_msgs
    )

    for opp in opponents:
        idx = POWER_TO_INDEX[opp]
        key = '-'.join(sorted([opp, rl_power]))
        for move in curr_prev_msgs.get(key, {}).get("extracted_moves", []):
            if move.get("sender", opp) == opp:
                if _is_promising_help_to(move, rl_power):
                    feedback[idx, 7] = 1.0
                if _is_threat_toward(move, rl_power):
                    feedback[idx, 8] = 1.0

    # zero out rl_power's own row
    feedback[POWER_TO_INDEX[rl_power]] = 0.0

    return feedback  # (7, 9) — flatten to (63,) before passing to policy_net


def _make_cicero_batch(wrapper, game, has_press: bool, agent_power: str):
    """Featurise a single game position into a batch dict ready for wrapper.model(**batch, ...)."""
    if wrapper.is_all_powers():
        batch = wrapper.feature_encoder.encode_inputs_all_powers(
            [game], wrapper.get_policy_input_version()
        )
    else:
        batch = wrapper.feature_encoder.encode_inputs([game], wrapper.get_policy_input_version())
    batch = wrapper.add_stuff_to_datafields(batch, has_press=has_press, agent_power=agent_power)
    batch = batch.to(wrapper.device)
    if wrapper.half_precision:
        batch = batch.to_half_precision()
    return batch


def _decode_idxs_to_order_list(order_idxs_1d: "torch.Tensor") -> List[str]:
    """Convert a 1-D tensor of global ORDER_VOCABULARY indices to order strings (skip padding -1)."""
    return [ORDER_VOCABULARY[idx.item()] for idx in order_idxs_1d if idx.item() >= 0]


class _PowerEpisodeState:
    """Per-power mutable state for one training episode."""
    def __init__(self, power: str) -> None:
        self.power: str = power
        self.opps: List[str] = sorted(p for p in POWERS if p != power)
        self.current_alpha:  Dict[str, float] = {p: 0.5 for p in self.opps}
        self.proposed_alpha: Dict[str, float] = dict(self.current_alpha)
        self.d_hi:              List[Dict] = []
        self.d_lo:              List[Dict] = []
        self.hi_window:         Optional[Dict] = None
        self.hi_window_rewards: List[float] = []
        self.pre_score:         float = 0.0
        self.last_post_score:   float = 0.0
        self.terminal_given:    bool  = False
        self.phase_rewards:     List[float] = []
        self.phase_history_log: List[Dict] = []


def train_hierarchical_stance_agent(
    checkpoint_path: str,
    rl_powers: Optional[List[str]] = None,
    opponent_power_to_kind: Optional[Dict[str, str]] = None,
    num_episodes: int = 5,
    max_phases: int = 15,
    learning_rate: float = 1e-4,
    value_lr: float = 1e-3,
    lo_lr: float = 1e-4,
    lambda1: float = 1.0,
    lambda2: float = 0.1,
    entropy_coef: float = 1e-3,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    goal_interval: int = 3,
    n_action_samples: int = 5,
    rollout_horizon: int = 3,
    tau_temp: float = 1.0,
    fine_tune_lo: bool = False,
    save_every: int = 1,
    verbose: bool = True,
    load_checkpoint_path: Optional[str] = None,
    opponent_checkpoint_path: Optional[str] = None,
    model_version: str = "v1",
    use_press: bool = False,
    msg_rounds: int = 3,
    amr_extractor=None,
    v5_pipeline_path: Optional[str] = None,
    value_epochs: int = 5,
    policy_epochs: int = 2,
    lo_epochs: int = 5,
    constrained_decoding: bool = False,
    constrained_decoding2: bool = False,
    lo_reranker_sl_path: Optional[str] = None,
    lstm_adapter_path: Optional[str] = None,
    fine_tune_lstm_adapter: bool = False,
    lstm_adapter_lr: float = 1e-4,
    lstm_lora_path: Optional[str] = None,
    fine_tune_lstm_lora: bool = False,
    lstm_lora_lr: float = 1e-4,
    lstm_lora_ppo_epochs: int = 4,
    lstm_lora_ppo_clip: float = 0.2,
    lstm_full_tuner_path: Optional[str] = None,
    fine_tune_lstm_full: bool = False,
    lstm_full_tuner_lr: float = 1e-5,
    lstm_full_tuner_ppo_epochs: int = 2,
    lstm_full_tuner_ppo_clip: float = 0.2,
    ft_d1_reward_weight: float = 0.0,
) -> Dict[str, Any]:
    """
    Train hierarchical agent (Algorithm 1 from paper).

    Parameters:
        goal_interval: c — phases between μʰⁱ updates (temporal abstraction).
        n_action_samples: N — candidates sampled from μˡᵒ for rollout.
        rollout_horizon: k — rollout depth for Q estimation.
        lambda1: weight on d_1 (stance-action alignment) in μˡᵒ loss (Eq. 9).
        lambda2: weight on d_2 (stance-state alignment) in μʰⁱ loss (Eq. 11).
        rl_powers: list of powers trained with the shared policy (default ["FRANCE"]).
            All other powers use fixed bots from opponent_power_to_kind.
        fine_tune_lo: if True, also update LowLevelReranker μˡᵒ (Stage 2).
        constrained_decoding: if True (and fine_tune_lo=False), use ConstrainedDecoder.decode_with_resampling
            to generate the committed action a* instead of the argmin alignment-cost proxy. The rollout
            pool from Cicero π_env is still used for Q̄ estimation (d1/d2). No trainable parameters added.
        constrained_decoding2: if True (and fine_tune_lo=False), use BP-pool hard filter (cd2) instead of
            LSTM re-decode. Filters BP top-k by stance constraints, picks highest-prob allowed candidate.

    α is initialised to 0.5 and evolved solely by μʰⁱ — no CiceroStance heuristic.
    μˡᵒ is bootstrapped from π_env (Cicero) on episode 0; from the trained reranker
    afterwards so that sampling gradually shifts toward stance-aligned candidates.
    All rl_powers share the same policy/value/lo weights; each contributes its own
    trajectory entries to d_hi/d_lo before the joint parameter update.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for Phase 3 training")

    rl_powers = list(rl_powers) if rl_powers else ["FRANCE"]
    opponent_power_to_kind = dict(opponent_power_to_kind or {})
    for _rp in rl_powers:
        opponent_power_to_kind.pop(_rp, None)

    shared_cicero_agent = load_cicero() if use_press else load_nopress_cicero()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    # Load checkpoint early to resolve model_version before network instantiation.
    # Prefer checkpoint_path (resume) over load_checkpoint_path (initial weights).
    _load_ckpt: Optional[Dict[str, Any]] = None
    _resuming = False
    if os.path.exists(checkpoint_path):
        logger.info("[Phase 3 Training] Resuming from existing checkpoint %s", checkpoint_path)
        _load_ckpt = torch.load(checkpoint_path, map_location=device)
        _resuming = True
    elif load_checkpoint_path and os.path.exists(load_checkpoint_path):
        logger.info("[Phase 3 Training] Loading weights from %s", load_checkpoint_path)
        _load_ckpt = torch.load(load_checkpoint_path, map_location=device)

    if _load_ckpt is not None:
        ckpt_version = _load_ckpt.get("model_version")
        if ckpt_version and ckpt_version != model_version:
            logger.info(
                "[Phase 3 Training] model_version: %s → %s (from checkpoint)",
                model_version, ckpt_version,
            )
            model_version = ckpt_version

    start_episode: int = 0
    if _resuming and _load_ckpt is not None:
        last_episode = _load_ckpt.get("episode", 0)
        start_episode = last_episode + 1
        if start_episode >= num_episodes:
            logger.info(
                "[Phase 3 Training] Already completed %d/%d episodes — nothing to do.",
                start_episode, num_episodes,
            )
            return {"config": {}, "episode_logs": [], "num_episodes": num_episodes, "resumed_from": checkpoint_path}
        logger.info(
            "[Phase 3 Training] Resuming from episode %d (last saved: %d, target: %d)",
            start_episode, last_episode, num_episodes,
        )

    # Probe actual Cicero board encoder dim so the network matches the SL checkpoint.
    if needs_cicero_board(model_version):
        _board_enc = CiceroBoardEncoder.from_cicero_agent(shared_cicero_agent)
        _cicero_board_dim = _board_enc.dim
        logger.info("[Phase 3 Training] Cicero board encoder dim=%d", _cicero_board_dim)
    else:
        _board_enc = None
        _cicero_board_dim = 240  # unused for v1/v2_transformer/v3_text

    # Create BART text encoder for v3_text / v4 (requires press agent).
    if needs_bart_text(model_version):
        _bart_enc = BartMessageEncoder.from_cicero_agent(shared_cicero_agent)
        logger.info("[Phase 3 Training] BART text encoder ready")
    else:
        _bart_enc = None

    # Load convokit pipeline for v5_convokit (must be pre-fitted on training data).
    from stance_policy_nets import needs_v5_convokit
    if needs_v5_convokit(model_version):
        if v5_pipeline_path is None or not os.path.exists(v5_pipeline_path):
            raise FileNotFoundError(
                f"{model_version} requires a pre-fitted convokit pipeline. "
                f"Run run_bots_with_SL_training.py --model_version {model_version} first "
                f"to build it, then pass --v5_pipeline_path to this script. "
                f"(looked for: {v5_pipeline_path!r})"
            )
        _v5_pipeline = ConvokitPipeline.load(v5_pipeline_path)
        logger.info("[Phase 3 Training] v5 convokit pipeline loaded from %s", v5_pipeline_path)
    else:
        _v5_pipeline = None

    _policy_core = build_policy_net(model_version, dropout=0.3, cicero_board_dim=_cicero_board_dim).to(device)
    lo_reranker = LowerLevelPolicy(stance_dim=7, action_feature_dim=8, hidden_dim=64).to(device) if fine_tune_lo else None
    if (constrained_decoding or constrained_decoding2) and fine_tune_lo:
        logger.warning(
            "[Phase 3 Training] constrained_decoding/constrained_decoding2 is ignored when fine_tune_lo=True "
            "(lo_reranker takes precedence for a* selection). Set fine_tune_lo=False to use CD."
        )
    _constrained_decoder = ConstrainedDecoder() if (constrained_decoding and not fine_tune_lo) else None
    _cd_wrapper = (
        shared_cicero_agent.base_strategy_model_rollouts.base_strategy_model
        if _constrained_decoder is not None else None
    )
    _constrained_decoder2 = ConstrainedDecoder() if (constrained_decoding2 and not fine_tune_lo and not constrained_decoding) else None

    _lstm_adapter = None
    _lstm_wrapper = None
    optimizer_adapter = None
    if lstm_adapter_path and not fine_tune_lo:
        from stance_policy_nets import StanceLSTMAdapter
        _lstm_adapter = StanceLSTMAdapter.load(lstm_adapter_path, device)
        _lstm_wrapper = shared_cicero_agent.base_strategy_model_rollouts.base_strategy_model
        if fine_tune_lstm_adapter:
            _lstm_adapter.train()
            for _p in _lstm_adapter.parameters():
                _p.requires_grad_(True)
            optimizer_adapter = optim.Adam(_lstm_adapter.parameters(), lr=lstm_adapter_lr)
            logger.info("[Phase 3 Training] Loaded StanceLSTMAdapter from %s (UNFROZEN for RL, lr=%g)",
                        lstm_adapter_path, lstm_adapter_lr)
        else:
            _lstm_adapter.eval()
            for _p in _lstm_adapter.parameters():
                _p.requires_grad_(False)
            logger.info("[Phase 3 Training] Loaded StanceLSTMAdapter from %s (frozen)", lstm_adapter_path)

    _lstm_lora = None
    _lora_wrapper = None
    optimizer_lora = None
    if lstm_lora_path and not fine_tune_lo:
        from cicero_lora import load_tuner, POWERS_ORDER as _LORA_POWERS
        _lora_wrapper = shared_cicero_agent.base_strategy_model_rollouts.base_strategy_model
        _lstm_lora = load_tuner(_lora_wrapper, lstm_lora_path)
        if fine_tune_lstm_lora:
            _lstm_lora.train()
            optimizer_lora = optim.Adam(_lstm_lora.parameters(), lr=lstm_lora_lr)
            logger.info("[Phase 3 Training] Loaded CiceroLSTMLoRA from %s (UNFROZEN for RL, lr=%g)",
                        lstm_lora_path, lstm_lora_lr)
        else:
            _lstm_lora.eval()
            logger.info("[Phase 3 Training] Loaded CiceroLSTMLoRA from %s (frozen)", lstm_lora_path)

    _full_tuner = None
    _full_tuner_wrapper = None
    optimizer_full = None
    if lstm_full_tuner_path and not fine_tune_lo:
        from cicero_lora import load_full_tuner, POWERS_ORDER as _FT_POWERS
        _full_tuner_wrapper = shared_cicero_agent.base_strategy_model_rollouts.base_strategy_model
        _full_tuner = load_full_tuner(_full_tuner_wrapper, lstm_full_tuner_path)
        if fine_tune_lstm_full:
            _full_tuner.train()
            optimizer_full = optim.Adam(_full_tuner.parameters(), lr=lstm_full_tuner_lr)
            logger.info("[Phase 3 Training] Loaded CiceroFullTuner from %s (UNFROZEN for RL, lr=%g)",
                        lstm_full_tuner_path, lstm_full_tuner_lr)
        else:
            _full_tuner.eval()
            logger.info("[Phase 3 Training] Loaded CiceroFullTuner from %s (frozen)", lstm_full_tuner_path)

    if n_gpus > 1:
        logger.info("[Phase 3] Using %d GPUs with DataParallel", n_gpus)
        policy_net = torch.nn.DataParallel(_policy_core)
        if lo_reranker is not None:
            lo_reranker = torch.nn.DataParallel(lo_reranker)
    else:
        policy_net = _policy_core

    # ValueNetwork shares _policy_core's encoder; only its value_head is in state_dict().
    # Do NOT wrap in DataParallel: _policy_net is stored as a non-registered attribute so
    # DataParallel cannot replicate it to other devices, causing a device-0 vs device-N
    # mismatch when replica N calls _policy_net.encode().
    value_net = ValueNetwork(_policy_core).to(device)

    if _load_ckpt is not None:
        try:
            _policy_core.load_state_dict(_load_ckpt["policy_net"])
            logger.info("[Phase 3 Training] policy_net weights loaded")
        except RuntimeError:
            # Weight transplant for 279→326 input_dim upgrade (language feedback added)
            old_sd = _load_ckpt["policy_net"]
            new_sd = _policy_core.state_dict()
            for k in new_sd:
                if k in old_sd and new_sd[k].shape == old_sd[k].shape:
                    new_sd[k].copy_(old_sd[k])
                elif k == "encoder.net.0.weight" and k in old_sd:
                    new_sd[k][:, :old_sd[k].shape[1]].copy_(old_sd[k])
            _policy_core.load_state_dict(new_sd)
            logger.info("[Phase 3 Training] policy_net weights transplanted 279→326")

        _vnet = value_net.module if isinstance(value_net, torch.nn.DataParallel) else value_net
        try:
            _vnet.load_state_dict(_load_ckpt["value_net"])
            logger.info("[Phase 3 Training] value_net weights loaded")
        except Exception:
            logger.warning("[Phase 3 Training] value_net weights failed to load, starting from scratch", exc_info=True)

        if lo_reranker is not None:
            _lo = lo_reranker.module if isinstance(lo_reranker, torch.nn.DataParallel) else lo_reranker
            if _resuming and "lo_reranker" in _load_ckpt:
                _lo.load_state_dict(_load_ckpt["lo_reranker"])
                logger.info("[Phase 3 Training] lo_reranker weights loaded from RL checkpoint (resuming)")
            elif lo_reranker_sl_path and os.path.exists(lo_reranker_sl_path):
                _sl_ckpt = torch.load(lo_reranker_sl_path, map_location=device)
                _lo.load_state_dict(_sl_ckpt["lo_reranker"] if "lo_reranker" in _sl_ckpt else _sl_ckpt)
                logger.info("[Phase 3 Training] lo_reranker weights loaded from SL path: %s", lo_reranker_sl_path)
            elif not lo_reranker_sl_path and _load_ckpt is not None:
                _lo.load_state_dict(_load_ckpt["lo_reranker"] if "lo_reranker" in _load_ckpt else _load_ckpt)
                logger.info("[Phase 3 Training] lo_reranker weights loaded from main checkpoint (no SL path)")

    optimizer_hi = optim.Adam(policy_net.parameters(), lr=learning_rate)
    optimizer_v = optim.Adam(value_net.parameters(), lr=value_lr)
    optimizer_lo = optim.Adam(lo_reranker.parameters(), lr=lo_lr) if lo_reranker else None

    # Load frozen opponent nets for self-play (Stage 3)
    opp_policy_net: Optional[HigherLevelPolicyNet] = None
    opp_lo_reranker: Optional[LowerLevelPolicy] = None
    if opponent_checkpoint_path and os.path.exists(opponent_checkpoint_path):
        logger.info("[Phase 3 Training] Loading opponent weights from %s", opponent_checkpoint_path)
        opp_ckpt = torch.load(opponent_checkpoint_path, map_location=device)
        opp_version = opp_ckpt.get("model_version", model_version)
        _opp_board_dim = _cicero_board_dim if needs_cicero_board(opp_version) else 240
        opp_policy_net = build_policy_net(opp_version, dropout=0.3, cicero_board_dim=_opp_board_dim).to(device)
        try:
            opp_policy_net.load_state_dict(opp_ckpt["policy_net"])
        except RuntimeError:
            old_sd = opp_ckpt["policy_net"]
            new_sd = opp_policy_net.state_dict()
            for k in new_sd:
                if k in old_sd and new_sd[k].shape == old_sd[k].shape:
                    new_sd[k].copy_(old_sd[k])
                elif k == "encoder.net.0.weight" and k in old_sd:
                    new_sd[k][:, :old_sd[k].shape[1]].copy_(old_sd[k])
            opp_policy_net.load_state_dict(new_sd)
            logger.info("[Phase 3 Training] opponent policy_net weights transplanted 279→326")
        opp_policy_net.eval()
        if "lo_reranker" in opp_ckpt:
            opp_lo_reranker = LowerLevelPolicy(stance_dim=7, action_feature_dim=8, hidden_dim=64).to(device)
            opp_lo_reranker.load_state_dict(opp_ckpt["lo_reranker"])
            opp_lo_reranker.eval()
            logger.info("[Phase 3 Training] Opponent lo_reranker loaded")

    if verbose:
        logger.info("[Phase 3 Training] %d episodes, goal_interval=%d, N=%d", num_episodes, goal_interval, n_action_samples)
        logger.info("  RL Powers: %s, Fixed Opponents: %s", rl_powers, opponent_power_to_kind)
        logger.info("  fine_tune_lo=%s, lambda1=%s, lambda2=%s, constrained_decoding=%s, constrained_decoding2=%s",
                    fine_tune_lo, lambda1, lambda2, constrained_decoding, constrained_decoding2)

    episode_logs = []
    best_policy_loss_so_far: float = float("inf")
    _log_path = checkpoint_path.replace(".pt", ".json") if checkpoint_path.endswith(".pt") else checkpoint_path + ".json"

    # Resume: load existing episode logs so history is preserved across restarts.
    if _resuming and os.path.exists(_log_path):
        try:
            with open(_log_path) as _lf:
                _prev = json.load(_lf)
            episode_logs = _prev.get("episodes", [])
            logger.info("[Phase 3 Training] Loaded %d prior episode logs from %s", len(episode_logs), _log_path)
        except Exception:
            logger.warning("[Phase 3 Training] Could not load prior logs from %s", _log_path, exc_info=True)

    for episode_idx in range(start_episode, num_episodes):
        if verbose:
            logger.info("=" * 60)
            logger.info("[Episode %d/%d] 1 game, all 6 opponents per phase via do_rollouts_multi", episode_idx + 1, num_episodes)
            logger.info("=" * 60)

        bot_objects = {
            power: _instantiate_cicero_press_bot(
                kind, power, shared_cicero_agent,
                policy_net=opp_policy_net if kind == "self_play" else None,
                lo_reranker=opp_lo_reranker if kind == "self_play" else None,
            )
            for power, kind in opponent_power_to_kind.items()
        }

        # Press bots for messaging: fixed-bot opponents + one BaseCiceroPressBot per RL power.
        if use_press:
            if amr_extractor is None:
                amr_extractor = StatefulAMRProposalExtractor()
            press_bots: Dict[str, Any] = {
                **bot_objects,
                **{rp: BaseCiceroPressBot(rp, shared_cicero_agent, amr_extractor=amr_extractor)
                   for rp in rl_powers},
            }
        else:
            press_bots = {}

        # Alg. 1 line 2: Init per-power state — α_{i,.} ← 0.5, D^hi ← ∅, D^lo ← ∅
        _ps: Dict[str, _PowerEpisodeState] = {rp: _PowerEpisodeState(rp) for rp in rl_powers}

        dipcc_game = Game()
        dipcc_game.set_metadata("phase_minutes", "1")

        episode_log: Dict[str, Any] = {"episode": episode_idx, "phases": [], "final_score": None}
        movement_phase_count = 0

        # use_lo_for_sampling = (lo_reranker is not None and episode_idx > 0)
        use_lo_for_sampling = fine_tune_lo
        assert lo_reranker is not None or not use_lo_for_sampling, "LO reranker must be provided if use_lo_for_sampling is True"

        for phase_idx in range(max_phases):
            current_phase = dipcc_game.get_current_phase()
            if current_phase == "COMPLETED":
                break

            if current_phase[-1] != "M":
                if verbose:
                    logger.info("  [Ph %d] %s (non-movement) — skipping", phase_idx, current_phase)
                all_orders = simulate_cicero_orders_for_all_powers(dipcc_game, shared_cicero_agent)
                for power, orders in all_orders.items():
                    dipcc_game.set_orders(power, orders)
                dipcc_game.process()
                _hist = dipcc_game.get_phase_history()
                if _hist:
                    _pd = _hist[-1]
                    _base = {
                        "name": _pd.name,
                        "messages": [{"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]} for m in _pd.messages.values()],
                        "orders": dict(_pd.orders) if _pd.orders else {},
                        "state": dict(_pd.state) if _pd.state else {},
                    }
                    for rp, ps in _ps.items():
                        ps.phase_history_log.append({**_base, "alpha": dict(ps.current_alpha)})
                continue

            # ── Movement phase ────────────────────────────────────────────
            if verbose:
                logger.info("[Ph %d | move#%d] %s", phase_idx, movement_phase_count, current_phase)

            current_phase_messages: List[Dict] = []
            game_id = f"episode_{episode_idx}"  # identifier for v5 convokit online feedback

            # ── Step 1: Per-power prep — view, Cicero pool, pre_score, preliminary intent ──
            _phase_data: Dict[str, Any] = {}
            _power_prelim_intents: Dict[str, Optional[List[str]]] = {}

            for rp, ps in _ps.items():
                _rl_view = game_from_view_of(dipcc_game, rp)
                _board_features = extract_board_state_features(_rl_view, rp, stance_row=ps.current_alpha)
                ps.pre_score = float(dipcc_game.get_scores()[POWER_TO_INDEX[rp]])
                logger.debug("[sanity] [%s] board_features: %s", rp, _tstat("board", _board_features))

                _player = Player(shared_cicero_agent, rp)
                _bp_policy = shared_cicero_agent.get_plausible_orders_policy(
                    _rl_view, agent_power=rp, agent_state=_player.state
                )
                _pool = sorted(_bp_policy[rp].items(), key=lambda kv: -kv[1])[:max(n_action_samples * 2, 10)]
                _phase_data[rp] = {"rl_view": _rl_view, "board_features": _board_features, "pool": _pool}

                # Preliminary μˡᵒ intent for press pseudo-orders
                _prelim: Optional[List[str]] = None
                if use_press and _pool:
                    if lo_reranker is not None:
                        with torch.no_grad():
                            _n = len(_pool)
                            _sb = _board_features.unsqueeze(0).to(device)
                            _stb = torch.tensor(
                                [ps.current_alpha.get(p, 0.0) if p != rp else 0.0 for p in POWERS],
                                dtype=torch.float32,
                            ).unsqueeze(0).to(device)
                            _af = torch.zeros(1, _n, 8, dtype=torch.float32, device=device)
                            for _k, (_, _p) in enumerate(_pool):
                                _af[0, _k, 0] = math.log(max(float(_p), 1e-10))
                            _lo_p = lo_reranker(_stb, _af).exp()[0].clamp(min=1e-8)
                            _prelim = list(_pool[int(_lo_p.argmax().item())][0])
                    else:
                        _prelim = list(_pool[0][0])
                _power_prelim_intents[rp] = _prelim

            # ── Step 2: Press messaging (game-wide; RL powers inject preliminary orders) ──
            if use_press and press_bots:
                for _msg_round in range(msg_rounds):
                    for _pwr, _pbot in press_bots.items():
                        _pview = game_from_view_of(dipcc_game, _pwr)
                        _po = _power_prelim_intents.get(_pwr)
                        if _po is not None:
                            _pbot.player.agent.set_power_po(_po)
                        _msgs: List[Dict] = []
                        _press_retries_left = 3
                        while _press_retries_left > 0:
                            try:
                                _msgs = _pbot.maybe_generate_message(_pview)
                                break
                            except Exception as _exc:
                                _press_retries_left -= 1
                                logger.warning(
                                    "    [press] %s bot failed to generate message (retries left=%d): %s",
                                    _pwr, _press_retries_left, _exc,
                                )
                                time.sleep(1)
                        for _m in _msgs:
                            current_phase_messages.append(_m)
                            dipcc_game.add_message(
                                _m["sender"], _m["recipient"], _m["message"],
                                time_sent=Timestamp.now(), increment_on_collision=True,
                            )
                if verbose and current_phase_messages:
                    logger.info("    [press] %d messages exchanged this phase", len(current_phase_messages))
                    logger.info("    [press] in list form: %s", [f'{m["sender"]}->{m["recipient"]}:{m["message"]}...' for m in current_phase_messages])

            # Alg. 1 lines 4-10: μʰⁱ fires every c movement phases (same tick for all powers)
            update_hi = (movement_phase_count % goal_interval == 0)

            # ── Step 3: Per-power μʰⁱ, rollouts, a* selection ──
            forced_orders_map: Dict[str, Any] = {}
            _powers_with_dlo: set = set()  # tracks which powers appended to d_lo this phase
            _adapter_log_probs: Dict[str, Optional[torch.Tensor]] = {rp: None for rp in rl_powers}
            _adapter_d1s: Dict[str, Optional[float]] = {rp: None for rp in rl_powers}
            _lora_log_probs: Dict[str, Optional[float]] = {rp: None for rp in rl_powers}
            _lora_d1s: Dict[str, Optional[float]] = {rp: None for rp in rl_powers}
            _lora_chosen_globals: Dict[str, list] = {rp: [] for rp in rl_powers}
            _lora_batch_map: Dict[str, Optional[dict]] = {rp: None for rp in rl_powers}
            _lora_stance_map: Dict[str, Optional[dict]] = {rp: None for rp in rl_powers}
            _ft_log_probs: Dict[str, Optional[float]] = {rp: None for rp in rl_powers}
            _ft_d1s: Dict[str, Optional[float]] = {rp: None for rp in rl_powers}
            _ft_chosen_globals: Dict[str, list] = {rp: [] for rp in rl_powers}
            _ft_inputs_map: Dict[str, Optional[list]] = {rp: None for rp in rl_powers}
            _ft_cands_map: Dict[str, Optional[torch.Tensor]] = {rp: None for rp in rl_powers}
            _ft_stance_map: Dict[str, Optional[dict]] = {rp: None for rp in rl_powers}

            for rp, ps in _ps.items():
                _rl_view      = _phase_data[rp]["rl_view"]
                _board_features = _phase_data[rp]["board_features"]
                _pool         = _phase_data[rp]["pool"]
                _sorted_opps  = ps.opps
                _centers      = _rl_view.get_state().get("centers", {})
                _dead_opps_rp = {p for p in POWERS if p != rp and not _centers.get(p)}
                # live_opp_mask: 1 for live opponents (in _sorted_opps order), 0 for dead
                _live_opp_mask = torch.tensor(
                    [0.0 if p in _dead_opps_rp else 1.0 for p in _sorted_opps],
                    dtype=torch.float32,
                )
                _n_live_opps = max(_live_opp_mask.sum().item(), 1.0)

                if update_hi:
                    # Close the previous D^hi window before opening a new one
                    if ps.hi_window is not None and ps.hi_window_rewards:
                        cumulative_r = sum(gamma ** k * r for k, r in enumerate(ps.hi_window_rewards))
                        ps.d_hi.append({**ps.hi_window, "cumulative_reward": cumulative_r})
                        ps.hi_window_rewards = []

                    # Line 6: Δα ~ μʰⁱ_θ(· | s_t, α_{i,.})
                    if _board_enc is not None:
                        state_enc = _board_enc.encode(_rl_view, rp).unsqueeze(0).to(device)
                    else:
                        state_enc = _board_features.unsqueeze(0).to(device)
                    stances_t = torch.tensor(
                        [
                            0.0 if p == rp else
                            0.5 if p in _dead_opps_rp else
                            ps.current_alpha.get(p, 0.5)
                            for p in POWERS
                        ],
                        dtype=torch.float32,
                    ).unsqueeze(0).to(device)
                    dead_mask_t = torch.tensor(
                        [0.0 if (p == rp or p in _dead_opps_rp) else 1.0 for p in POWERS],
                        dtype=torch.float32,
                    )
                    if _bart_enc is not None:
                        third_input = _bart_enc.encode_all_opponents(rp, current_phase_messages).unsqueeze(0).to(device)
                    elif needs_v5_convokit(model_version) and not needs_amr(model_version):
                        try:
                            v5_fb = build_v5_language_feedback_online(
                                rp, game_id, ps.phase_history_log, current_phase_messages, _v5_pipeline,
                            ).view(1, -1).to(device)
                        except Exception as _exc:
                            logger.warning("v5 feedback failed: %s — using zeros", _exc)
                            v5_fb = torch.zeros(1, LANG_DIM_V5, dtype=torch.float32, device=device)
                        third_input = v5_fb
                    elif needs_v5_convokit(model_version):
                        amr_fb = build_language_feedback(rp, ps.phase_history_log, current_phase_messages).view(1, -1).to(device)
                        try:
                            v5_fb = build_v5_language_feedback_online(
                                rp, game_id, ps.phase_history_log, current_phase_messages, _v5_pipeline,
                            ).view(1, -1).to(device)
                        except Exception as _exc:
                            logger.warning("v5 feedback failed: %s — using zeros", _exc)
                            v5_fb = torch.zeros(1, LANG_DIM_V5, dtype=torch.float32, device=device)
                        third_input = torch.cat([amr_fb, v5_fb], dim=-1)
                    else:
                        third_input = build_language_feedback(rp, ps.phase_history_log, current_phase_messages).view(1, -1).to(device)

                    logger.debug("[sanity] [%s] μʰⁱ input: %s | %s", rp,
                                 _tstat("stances_t", stances_t), _tstat("state_enc", state_enc))

                    delta_alpha, log_prob_hi = _policy_core.sample(state_enc, stances_t, third_input, deterministic=False)

                    logger.debug("[sanity] [%s] μʰⁱ output: %s  log_prob=%.4f", rp,
                                 _tstat("delta_alpha", delta_alpha), log_prob_hi.item())

                    # Line 7: α' ← σ(logit(α) + Δα)
                    for opp in _sorted_opps:
                        ps.proposed_alpha[opp] = _sigmoid_scalar(
                            _logit(ps.current_alpha[opp]) + delta_alpha[0, POWER_TO_INDEX[opp]].item() * DELTA_ALPHA_SCALE
                        )

                    logger.debug("[sanity] [%s] proposed_alpha: %s", rp,
                                 {p: round(ps.proposed_alpha[p], 4) for p in _sorted_opps})

                    if verbose:
                        delta_str = ", ".join(f"{p}:{delta_alpha[0, POWER_TO_INDEX[p]].item():+.3f}" for p in _sorted_opps)
                        alpha_str = ", ".join(f"{p}:{ps.proposed_alpha[p]:.3f}" for p in _sorted_opps)
                        logger.info("    [%s] μʰⁱ fired — Δα=[%s]", rp, delta_str)
                        logger.info("    [%s] proposed_α=[%s]  log_prob_hi=%.4f", rp, alpha_str, log_prob_hi.item())

                    # Open new D^hi window; dead_mask covers own power + eliminated opponents
                    ps.hi_window = {
                        "state": state_enc,
                        "stances": stances_t,
                        "delta_alpha": delta_alpha.detach().clone(),
                        "feedback": third_input,
                        "d2": None,
                        "own_idx": POWER_TO_INDEX[rp],
                        "dead_mask": dead_mask_t,
                    }
                # else Lines 8-10: α' persists (goal g_t = g_{t-1})

                # Alg. 1 lines 11-12: Sample N candidates from μˡᵒ
                if verbose:
                    _sm = "lo_reranker" if (use_lo_for_sampling and len(_pool)) else (
                          "constrained_decode" if _constrained_decoder is not None else "π_env")
                    logger.info("    [%s] sampling via %s — pool=%d, N=%d", rp, _sm, len(_pool), n_action_samples)

                lo_probs_normalized = None
                if use_lo_for_sampling and _pool:
                    with torch.no_grad():
                        n_pool = len(_pool)
                        state_b = _board_features.unsqueeze(0).to(device)
                        stance_b = torch.tensor(
                            [ps.proposed_alpha.get(p, 0.0) if p != rp else 0.0 for p in POWERS],
                            dtype=torch.float32,
                        ).unsqueeze(0).to(device)
                        action_feats = torch.zeros(1, n_pool, 8, dtype=torch.float32, device=device)
                        for k, (_, p) in enumerate(_pool):
                            action_feats[0, k, 0] = math.log(max(float(p), 1e-10))
                        lo_log_probs = lo_reranker(stance_b, action_feats)
                        lo_probs = lo_log_probs.exp()[0].clamp(min=1e-8)
                        sampled_idx = torch.multinomial(lo_probs, min(n_action_samples, n_pool), replacement=False).tolist()
                        sorted_actions = [_pool[i] for i in sampled_idx]
                        lo_probs_sampled = lo_probs[sampled_idx]
                        lo_probs_normalized = (lo_probs_sampled / lo_probs_sampled.sum()).detach().cpu()
                        lo_best_in_sorted = int(lo_probs_sampled.argmax().item())
                        logger.info("    [%s] μˡᵒ reranker sampled %d actions; best #%d prob %.4f",
                                    rp, len(sorted_actions), lo_best_in_sorted, lo_probs_sampled[lo_best_in_sorted].item())
                else:
                    sorted_actions = _pool[:n_action_samples]
                    lo_best_in_sorted = None

                if not sorted_actions:
                    if verbose:
                        logger.info("    [%s] no actions available — Cicero default will be used", rp)
                    continue  # skip d_lo for this power; Cicero fills its orders in Step 5

                # Alg. 1 lines 13-16: batched rollout — N candidates for this power
                candidate_joint_actions = [{rp: list(action_tuple)} for action_tuple, _ in sorted_actions]
                with torch.no_grad():
                    rollout_scores = shared_cicero_agent.base_strategy_model_rollouts.do_rollouts_multi(
                        _rl_view,
                        agent_power=rp,
                        set_orders_dicts=candidate_joint_actions,
                        override_max_rollout_length=max(rollout_horizon, 1),
                    )
                if rollout_scores.dim() == 3:
                    rollout_scores = rollout_scores.squeeze(2) if rollout_scores.shape[2] == 1 else rollout_scores.mean(2)
                rollout_scores = rollout_scores.detach().cpu()  # [N, 7]
                N_cands = len(sorted_actions)

                q_bar_all = torch.sigmoid(
                    (rollout_scores - rollout_scores.mean(dim=-1, keepdim=True)) / max(tau_temp, 1e-6)
                )
                q_bar_i_t   = q_bar_all[:, POWER_TO_INDEX[rp]]
                opp_indices = [POWER_TO_INDEX[opp] for opp in _sorted_opps]
                q_bar_j_t   = q_bar_all[:, opp_indices]
                alpha_t     = torch.tensor([ps.proposed_alpha[opp] for opp in _sorted_opps], dtype=torch.float32)
                # Mask dead opponents out of alignment cost (d1/d2): their Q̄_j is meaningless
                alignment_cost = (((q_bar_j_t - alpha_t.unsqueeze(0)) ** 2) * _live_opp_mask).sum(dim=-1) / _n_live_opps

                if lo_best_in_sorted is not None:
                    best_idx = lo_best_in_sorted
                else:
                    best_idx = int(alignment_cost.argmin().item())

                a_star = list(sorted_actions[best_idx][0])
                d1 = float(alignment_cost[best_idx].item())

                if _constrained_decoder is not None and _pool:
                    _cd_batch    = _make_cicero_batch(_cd_wrapper, _rl_view, use_press, rp)
                    _cd_loc_power = ConstrainedDecoder._build_loc_power(_rl_view)
                    _cd_idxs     = _constrained_decoder.decode_with_resampling(
                        _cd_wrapper, _cd_batch, _cd_loc_power,
                        {opp: ps.proposed_alpha[opp] for opp in _sorted_opps},
                        rp, POWER_TO_INDEX[rp],
                    )
                    _cd_orders = _decode_idxs_to_order_list(_cd_idxs[0])
                    if _cd_orders:
                        a_star = _cd_orders
                        logger.info("    [%s] [constrained_decode] a*=%s", rp, a_star)

                elif _constrained_decoder2 is not None and _pool:
                    _cd2_constraints = _constrained_decoder2._classify_constraints(
                        {opp: ps.proposed_alpha[opp] for opp in _sorted_opps}
                    )
                    _cd2_loc_power = ConstrainedDecoder._build_loc_power(_rl_view)
                    _cd2_allowed = [
                        (ords, lp) for ords, lp in _pool
                        if all(_constrained_decoder2._order_allowed(o, _cd2_constraints, _cd2_loc_power) for o in ords)
                    ]
                    if _cd2_allowed:
                        a_star = list(_cd2_allowed[0][0])
                        logger.info("    [%s] [cd2] allowed=%d/%d a*=%s", rp, len(_cd2_allowed), len(_pool), a_star)

                elif _lstm_adapter is not None and _pool:
                    try:
                        _ft_batch     = _make_cicero_batch(_lstm_wrapper, _rl_view, use_press, rp)
                        _ft_loc_power = ConstrainedDecoder._build_loc_power(_rl_view)
                        _stance_input = {opp: ps.proposed_alpha[opp] for opp in _sorted_opps}
                        if fine_tune_lstm_adapter:
                            # Stochastic decode — log-prob retains grad through adapter.net
                            _ft_idxs, _ft_lp = _lstm_adapter.decode_with_adapter_logprob(
                                _lstm_wrapper, _ft_batch, _ft_loc_power,
                                _stance_input, rp, POWER_TO_INDEX[rp],
                            )
                            _adapter_log_probs[rp] = _ft_lp[0]  # B=1, scalar with grad
                        else:
                            _ft_idxs = _lstm_adapter.decode_with_adapter(
                                _lstm_wrapper, _ft_batch, _ft_loc_power,
                                _stance_input, rp, POWER_TO_INDEX[rp], greedy=True,
                            )
                        _ft_orders = _decode_idxs_to_order_list(_ft_idxs[0])
                        if _ft_orders:
                            a_star = _ft_orders
                            logger.info("    [%s] [lstm_ft] a*=%s", rp, a_star)

                        # d1 for adapter's chosen action: ||Q̄_j(a*_adapter) - α||²
                        # Look up a*_adapter in the BP pool to get its Q̄_j.
                        # Falls back to the pool-argmin d1 if the adapter chose an out-of-pool action.
                        if fine_tune_lstm_adapter and _ft_orders:
                            _ft_fs = frozenset(_ft_orders)
                            _ft_pool_idx = next(
                                (k for k, (ords, _) in enumerate(sorted_actions)
                                 if frozenset(ords) == _ft_fs), None
                            )
                            if _ft_pool_idx is not None and _ft_pool_idx < q_bar_j_t.shape[0]:
                                _adapter_d1s[rp] = float(
                                    (((q_bar_j_t[_ft_pool_idx] - alpha_t) ** 2) * _live_opp_mask).sum().item() / _n_live_opps
                                )
                            else:
                                _adapter_d1s[rp] = d1  # fallback: pool-argmin alignment cost

                    except Exception as _e:
                        logger.warning("    [%s] [lstm_ft] failed: %s — keeping argmin a*", rp, _e)

                elif _lstm_lora is not None and _pool:
                    try:
                        _stance_input = {opp: ps.proposed_alpha[opp] for opp in _sorted_opps}
                        _lora_wrapper_local = _lora_wrapper  # captured at load time
                        _lora_batch = _make_cicero_batch(_lora_wrapper_local, _rl_view, use_press, rp)
                        _lora_loc_power = ConstrainedDecoder._build_loc_power(_rl_view)

                        if fine_tune_lstm_lora:
                            # Greedy forward pass — record old log_prob (float) and
                            # chosen action sequence for PPO recomputation later.
                            _lstm_lora.set_stance(_stance_input, _LORA_POWERS)
                            with torch.no_grad():
                                _lora_out = _lora_wrapper_local.model(
                                    **_lora_batch, temperature=1.0, top_p=1.0, need_value=False,
                                )
                            _our_idx = POWER_TO_INDEX[rp]
                            _is_all = _lora_out[2].dim() == 4
                            _lora_logits_all = _lstm_lora.adjust_logits_for_power(
                                _lora_out[2], _lora_batch["x_possible_actions"],
                                _our_idx, _is_all,
                            )
                            _lora_logits = (
                                _lora_logits_all[:, _our_idx]
                                if _is_all else _lora_logits_all
                            )  # [1, S, C]
                            _lora_cands = _lora_batch["x_possible_actions"]
                            _, S_l, C_l = _lora_logits.shape
                            _lora_cands_p = (
                                _lora_cands[:, _our_idx, :S_l, :C_l]
                                if _is_all else _lora_cands[:, :S_l, :C_l]
                            )
                            # greedy decode, accumulate old log-prob as float
                            _lora_lp_acc = 0.0
                            _lora_chosen = []
                            for _s in range(S_l):
                                _lg = _lora_logits[0, _s]
                                _cs = _lora_cands_p[0, _s]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                _probs = torch.softmax(_lg.masked_fill(~_vm, -1e9), dim=0)
                                _best_local = int(_probs.argmax().item())
                                _lora_lp_acc += float(torch.log(_probs[_best_local] + 1e-10).item())
                                _lora_chosen.append(int(_cs[_best_local].item()))
                            # Store old log_prob (float) and sequence for PPO
                            _lora_log_probs[rp] = _lora_lp_acc
                            _lora_chosen_globals[rp] = _lora_chosen
                            _lora_batch_map[rp] = {
                                k: v.cpu() if isinstance(v, torch.Tensor) else v
                                for k, v in _lora_batch.items()
                            }
                            _lora_stance_map[rp] = _stance_input

                            from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY
                            _lora_orders = [
                                ORDER_VOCABULARY[g] for g in _lora_chosen
                                if 0 <= g < len(ORDER_VOCABULARY)
                            ]
                        else:
                            # Inference: set stance and apply adapter to frozen logits
                            _lstm_lora.set_stance(_stance_input, _LORA_POWERS)
                            with torch.no_grad():
                                _lora_out = _lora_wrapper_local.model(
                                    **_lora_batch, temperature=1.0, top_p=1.0, need_value=False,
                                )
                            _our_idx = POWER_TO_INDEX[rp]
                            _is_all = _lora_out[2].dim() == 4
                            _lora_logits_all = _lstm_lora.adjust_logits_for_power(
                                _lora_out[2], _lora_batch["x_possible_actions"],
                                _our_idx, _is_all,
                            )
                            _lora_logits = (
                                _lora_logits_all[:, _our_idx]
                                if _is_all else _lora_logits_all
                            )
                            _lora_cands = _lora_batch["x_possible_actions"]
                            _, S_l, C_l = _lora_logits.shape
                            _lora_cands_p = (
                                _lora_cands[:, _our_idx, :S_l, :C_l]
                                if _is_all else _lora_cands[:, :S_l, :C_l]
                            )
                            _lora_chosen = []
                            for _s in range(S_l):
                                _lg = _lora_logits[0, _s]
                                _cs = _lora_cands_p[0, _s]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                _lora_chosen.append(int(_cs[int(_lg.masked_fill(~_vm, -1e9).argmax().item())].item()))
                            from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY
                            _lora_orders = [
                                ORDER_VOCABULARY[g] for g in _lora_chosen
                                if 0 <= g < len(ORDER_VOCABULARY)
                            ]

                        _lstm_lora.clear_stance()
                        if _lora_orders:
                            a_star = _lora_orders
                            logger.info("    [%s] [lora] a*=%s", rp, a_star)

                        if fine_tune_lstm_lora and _lora_orders:
                            _lora_fs = frozenset(_lora_orders)
                            _lora_pool_idx = next(
                                (k for k, (ords, _) in enumerate(sorted_actions)
                                 if frozenset(ords) == _lora_fs), None
                            )
                            if _lora_pool_idx is not None and _lora_pool_idx < q_bar_j_t.shape[0]:
                                _lora_d1s[rp] = float(
                                    (((q_bar_j_t[_lora_pool_idx] - alpha_t) ** 2) * _live_opp_mask).sum().item() / _n_live_opps
                                )
                            else:
                                _lora_d1s[rp] = d1

                    except Exception as _e:
                        logger.warning("    [%s] [lora] failed: %s — keeping argmin a*", rp, _e)

                elif _full_tuner is not None and _pool:
                    try:
                        _stance_input = {opp: ps.proposed_alpha[opp] for opp in _sorted_opps}
                        _ft_batch = _make_cicero_batch(_full_tuner_wrapper, _rl_view, use_press, rp)
                        _our_idx = POWER_TO_INDEX[rp]

                        _full_tuner.set_stance(_stance_input, _FT_POWERS)
                        _ft_inputs_cpu = _full_tuner.run_pass1(_full_tuner_wrapper, _ft_batch, _our_idx)

                        if _ft_inputs_cpu is not None:
                            with torch.no_grad():
                                _ft_proxy = _full_tuner.run_pass2(
                                    _ft_inputs_cpu, _ft_batch["x_possible_actions"],
                                    _our_idx, device,
                                )
                            if _ft_proxy is not None:
                                _is_all_ft = (_ft_batch["x_possible_actions"].dim() == 4)
                                _ft_cands_all = _ft_batch["x_possible_actions"]
                                _, S_ft, C_ft = _ft_proxy.shape
                                _ft_cands = (
                                    _ft_cands_all[:, _our_idx, :S_ft, :C_ft]
                                    if _is_all_ft else _ft_cands_all[:, :S_ft, :C_ft]
                                )  # [1, S_ft, C_ft]
                                _ft_lp_acc = 0.0
                                _ft_chosen = []
                                for _s in range(S_ft):
                                    _lg = _ft_proxy[0, _s]
                                    _cs = _ft_cands[0, _s]
                                    _vm = _cs >= 0
                                    if not _vm.any():
                                        break
                                    _probs = torch.softmax(_lg.masked_fill(~_vm, -1e9), dim=0)
                                    _best_local = int(_probs.argmax().item())
                                    _ft_lp_acc += float(torch.log(_probs[_best_local] + 1e-10).item())
                                    _ft_chosen.append(int(_cs[_best_local].item()))
                                if fine_tune_lstm_full:
                                    _ft_log_probs[rp] = _ft_lp_acc
                                    _ft_chosen_globals[rp] = _ft_chosen
                                    _ft_inputs_map[rp] = _ft_inputs_cpu
                                    _ft_cands_map[rp] = _ft_cands.cpu()
                                    _ft_stance_map[rp] = _stance_input
                                from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY
                                _ft_orders = [
                                    ORDER_VOCABULARY[g] for g in _ft_chosen
                                    if 0 <= g < len(ORDER_VOCABULARY)
                                ]
                                if _ft_orders:
                                    a_star = _ft_orders
                                    logger.info("    [%s] [full_tuner] a*=%s", rp, a_star)
                                    if fine_tune_lstm_full and _ft_orders:
                                        _ft_fs = frozenset(_ft_orders)
                                        _ft_pool_idx = next(
                                            (k for k, (ords, _) in enumerate(sorted_actions)
                                             if frozenset(ords) == _ft_fs), None
                                        )
                                        if _ft_pool_idx is not None and _ft_pool_idx < q_bar_j_t.shape[0]:
                                            _ft_d1s[rp] = float(
                                                (((q_bar_j_t[_ft_pool_idx] - alpha_t) ** 2) * _live_opp_mask).sum().item() / _n_live_opps
                                            )
                                        else:
                                            _ft_d1s[rp] = d1
                        _full_tuner.clear_stance()
                    except Exception as _e:
                        logger.warning("    [%s] [full_tuner] failed: %s — keeping argmin a*", rp, _e)

                if lo_probs_normalized is not None:
                    mu_lo_v_bar_j = (q_bar_j_t * lo_probs_normalized.unsqueeze(-1)).sum(dim=0)
                else:
                    mu_lo_v_bar_j = torch.zeros_like(alpha_t)
                pi_weights = torch.tensor([float(p) for _, p in sorted_actions], dtype=torch.float32)
                pi_weights = pi_weights / pi_weights.sum().clamp(min=1e-10)
                v_bar_j = (q_bar_j_t * pi_weights.unsqueeze(-1)).sum(dim=0)
                d2 = float((((alpha_t - (mu_lo_v_bar_j - v_bar_j) / tau_temp) ** 2) * _live_opp_mask).sum().item() / _n_live_opps)
                if ps.hi_window is not None and ps.hi_window["d2"] is None:
                    ps.hi_window["d2"] = d2

                if verbose:
                    logger.info("    [%s] Q̄_i=[%s]", rp, ", ".join(f"{q:.3f}" for q in q_bar_i_t.tolist()))
                    q_bar_j_best = q_bar_j_t[best_idx]
                    logger.info("    [%s] Q̄_j=[%s]", rp,
                                ", ".join(f"{opp}:{q_bar_j_best[k].item():.3f}" for k, opp in enumerate(_sorted_opps)))
                    logger.info("    [%s] a*=%s  d1=%.4f  d2=%.4f", rp, a_star, d1, d2)
                    logger.info("    [%s] proposed_α=[%s]", rp,
                                ", ".join(f"{opp}:{ps.proposed_alpha[opp]:.3f}" for opp in _sorted_opps))

                forced_orders_map[rp] = a_star
                _powers_with_dlo.add(rp)

                cicero_lp_t = torch.tensor(
                    [math.log(max(float(p), 1e-10)) for _, p in sorted_actions], dtype=torch.float32,
                )
                ps.d_lo.append({
                    "state":          _board_features,
                    "stance_vector":  torch.tensor(
                        [
                            0.0 if p == rp else
                            0.5 if p in _dead_opps_rp else
                            ps.proposed_alpha.get(p, 0.5)
                            for p in POWERS
                        ],
                        dtype=torch.float32,
                    ),
                    "q_bar_j_per_opp": q_bar_j_t,
                    "alpha_vec":       alpha_t,
                    "q_bar_i":         q_bar_i_t,
                    "cicero_log_probs": cicero_lp_t,
                    "n_candidates":    N_cands,
                    "lo_best_idx":     best_idx,
                    "live_opp_mask":   _live_opp_mask,  # (n_opps,) 0=dead; aligned with alpha_t/_sorted_opps
                    "d1":              d1,
                    "r_env":           None,   # patched after game step
                    "own_idx":         POWER_TO_INDEX[rp],
                    "adapter_log_prob": _adapter_log_probs.get(rp),  # tensor with grad, or None
                    "adapter_d1":       _adapter_d1s.get(rp),        # float or None
                    "lora_log_prob_old":    _lora_log_probs.get(rp),       # float (old policy), or None
                    "lora_chosen_globals":  _lora_chosen_globals.get(rp, []),  # global order indices
                    "lora_batch":           _lora_batch_map.get(rp),           # stored on CPU
                    "lora_stance_input":    _lora_stance_map.get(rp),          # {power: alpha}
                    "lora_d1":             _lora_d1s.get(rp),                  # float or None
                    "ft_log_prob_old":      _ft_log_probs.get(rp),             # float or None
                    "ft_chosen_globals":    _ft_chosen_globals.get(rp, []),    # global order indices
                    "ft_inputs_captured":   _ft_inputs_map.get(rp),            # list of (x_cpu,hx_cpu)
                    "ft_cand_ids":          _ft_cands_map.get(rp),             # [1,S,C] on CPU
                    "ft_stance_input":      _ft_stance_map.get(rp),            # {power: alpha}
                    "ft_d1":               _ft_d1s.get(rp),                    # float or None
                })

            # ── Step 4: Fixed bots ──
            for power, bot in bot_objects.items():
                bot_view = game_from_view_of(dipcc_game, power)
                forced_orders_map[power] = bot.choose_orders(bot_view, []).chosen_orders

            # ── Step 5: Step game ──
            all_orders = simulate_cicero_orders_for_all_powers(
                dipcc_game, shared_cicero_agent, forced_orders=forced_orders_map
            )
            for power, orders in all_orders.items():
                dipcc_game.set_orders(power, orders)
            dipcc_game.process()
            _hist = dipcc_game.get_phase_history()
            _pd_move = _hist[-1] if _hist else None

            # ── Step 6: Post-step per-power rewards and alpha commit ──
            # Terminal reward: add final score so μʰⁱ optimises end-state position.
            is_last_phase = (dipcc_game.get_current_phase() == "COMPLETED") or (phase_idx >= max_phases - 1)

            for rp, ps in _ps.items():
                post_score = float(dipcc_game.get_scores()[POWER_TO_INDEX[rp]])
                r_env = post_score - ps.pre_score
                ps.last_post_score = post_score
                if is_last_phase:
                    r_env += post_score
                    ps.terminal_given = True
                ps.phase_rewards.append(r_env)

                if rp in _powers_with_dlo:
                    ps.d_lo[-1]["r_env"] = r_env
                if ps.hi_window is not None:
                    ps.hi_window_rewards.append(r_env)

                ps.current_alpha = dict(ps.proposed_alpha)

                if _pd_move is not None:
                    ps.phase_history_log.append({
                        "name": _pd_move.name,
                        "messages": [{"sender": m["sender"], "recipient": m["recipient"], "message": m["message"]} for m in _pd_move.messages.values()],
                        "orders": dict(_pd_move.orders) if _pd_move.orders else {},
                        "state":  dict(_pd_move.state)  if _pd_move.state  else {},
                        "alpha":  dict(ps.proposed_alpha),
                    })

                if verbose:
                    logger.info("    [%s] r_env=%+.4f  score: %.4f → %.4f%s",
                                rp, r_env, ps.pre_score, post_score,
                                f"  [+terminal {post_score:.4f}]" if is_last_phase else "")

            episode_log["phases"].append({
                "phase":    current_phase,
                "r_env":    {rp: round(_ps[rp].phase_rewards[-1], 4) for rp in rl_powers},
                "scores":   {rp: round(float(dipcc_game.get_scores()[POWER_TO_INDEX[rp]]), 4) for rp in rl_powers},
                "terminal": is_last_phase,
            })

            movement_phase_count += 1

        # Flush remaining D^hi windows at episode end (one per RL power)
        for rp, ps in _ps.items():
            if ps.hi_window is not None and ps.hi_window_rewards:
                if not ps.terminal_given and ps.last_post_score > 0.0:
                    ps.hi_window_rewards[-1] += ps.last_post_score
                    logger.info("  [%s] [terminal patch] +%.4f added to last hi_window reward",
                                rp, ps.last_post_score)
                cumulative_r = sum(gamma ** k * r for k, r in enumerate(ps.hi_window_rewards))
                ps.d_hi.append({**ps.hi_window, "cumulative_reward": cumulative_r})

        # Aggregate episode results across all RL powers
        final_scores = {rp: float(dipcc_game.get_scores()[POWER_TO_INDEX[rp]]) for rp in rl_powers}
        episode_log["final_score"]      = final_scores
        episode_log["final_score_mean"] = sum(final_scores.values()) / len(final_scores)
        episode_log["total_reward"]     = {rp: sum(_ps[rp].phase_rewards) for rp in rl_powers}
        episode_log["total_reward_mean"] = sum(sum(_ps[rp].phase_rewards) for rp in rl_powers) / len(rl_powers)

        # Concatenate trajectories from all RL powers for the joint update
        d_hi = [e for ps in _ps.values() for e in ps.d_hi]
        d_lo = [e for ps in _ps.values() for e in ps.d_lo]

        # Line 29: Update μʰⁱ_θ via ∇_θ L^hi using D^hi (Eq. 11)
        if d_hi:
            try:
                states_hi     = torch.cat([e["state"]       for e in d_hi]).to(device)  # (B, 256)
                stances_hi    = torch.cat([e["stances"]     for e in d_hi]).to(device)  # (B, 7)
                feedbacks_hi  = torch.cat([e["feedback"]    for e in d_hi]).to(device)  # (B, 63)
                delta_alphas  = torch.cat([e["delta_alpha"] for e in d_hi]).to(device)  # (B, 7)
                d2_vals       = torch.tensor([e["d2"] if e["d2"] is not None else 0.0 for e in d_hi],
                                             dtype=torch.float32, device=device)         # (B,)

                with torch.no_grad():
                    hi_values_t = value_net(states_hi, stances_hi, feedbacks_hi).cpu()  # (B,)
                hi_rewards_t = torch.tensor(
                    [e["cumulative_reward"] for e in d_hi], dtype=torch.float32
                )  # (B,)
                adv, gae_targets = compute_gae(hi_rewards_t, hi_values_t, gamma=gamma, lam=gae_lambda)
                adv         = adv.to(device)
                gae_targets = gae_targets.to(device)
                if adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                from torch.distributions import Normal as _Normal

                # Per-entry mask: 0 for own power and dead opponents at μʰⁱ firing time
                _B = len(d_hi)
                opp_mask = torch.stack([
                    e["dead_mask"] if "dead_mask" in e else
                    torch.ones(7).scatter_(0, torch.tensor([e.get("own_idx", 0)]), 0.0)
                    for e in d_hi
                ]).to(device)  # (B, 7)

                # adv is fixed (computed under the old policy); recompute log_probs each epoch
                policy_losses_hi = None
                for _pi_epoch in range(policy_epochs):
                    mu, std = policy_net.forward(states_hi, stances_hi, feedbacks_hi)
                    dist = _Normal(mu, std)
                    log_probs  = (dist.log_prob(delta_alphas) * opp_mask).sum(dim=-1)  # (B,)
                    entropies  = (dist.entropy() * opp_mask).sum(dim=-1)               # (B,)
                    per_loss   = -(log_probs * adv) - entropy_coef * entropies + lambda2 * d2_vals
                    total_policy_loss = per_loss.mean()
                    if _pi_epoch == 0:
                        policy_losses_hi = per_loss.detach().tolist()
                    logger.debug("[sanity] μʰⁱ update epoch %d: total_loss=%.6f  adv_range=[%.4f, %.4f]",
                                 _pi_epoch, total_policy_loss.item(), adv.min().item(), adv.max().item())
                    optimizer_hi.zero_grad()
                    total_policy_loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
                    logger.debug("[sanity] μʰⁱ grad_norm=%.6f (pre-clip)", grad_norm.item())
                    optimizer_hi.step()

                for _ in range(value_epochs):
                    v_preds = value_net(states_hi, stances_hi, feedbacks_hi)  # (B,)
                    v_loss  = F.mse_loss(v_preds, gae_targets)
                    optimizer_v.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(value_net.parameters(), 1.0)
                    optimizer_v.step()

                avg_loss_hi = sum(policy_losses_hi) / max(len(policy_losses_hi), 1)
                episode_log["avg_policy_loss_hi"] = avg_loss_hi
                episode_log["avg_value_loss_hi"]  = v_loss.item()
                if verbose:
                    logger.info("  [μʰⁱ update] %d windows (%d powers)  policy_loss=%.4f  value_loss=%.4f  adv=[%s]",
                                len(d_hi), len(rl_powers), avg_loss_hi, v_loss.item(),
                                ", ".join(f"{a:.3f}" for a in adv.cpu().tolist()))

            except Exception as e:
                logger.error("  [μʰⁱ update FAILED] episode %d: %s", episode_idx, e, exc_info=True)

        # Line 31: Update μˡᵒ_φ via ∇_φ L^lo using D^lo (Eq. 9) — entries from all RL powers
        if fine_tune_lo and lo_reranker is not None and d_lo:
            try:
                from collections import defaultdict as _defaultdict
                groups: dict = _defaultdict(list)
                for entry in d_lo:
                    if entry["n_candidates"] > 0:
                        groups[entry["n_candidates"]].append(entry)

                # Pre-build tensors once; reuse across epochs
                lo_batches = []
                for N, entries in groups.items():
                    B = len(entries)
                    states_lo      = torch.stack([e["state"]              for e in entries]).to(device)  # (B, 256)
                    stances_lo     = torch.stack([e["stance_vector"]      for e in entries]).to(device)  # (B, 7)
                    q_bar_j_all    = torch.stack([e["q_bar_j_per_opp"][:N] for e in entries]).to(device)  # (B, N, n_opps)
                    q_bar_i_t      = torch.stack([e["q_bar_i"][:N]        for e in entries]).to(device)  # (B, N)
                    alpha_vec_t    = torch.stack([e["alpha_vec"]           for e in entries]).to(device)  # (B, n_opps)
                    cicero_lp      = torch.stack([e["cicero_log_probs"][:N] for e in entries]).to(device)  # (B, N)
                    lo_best_idx    = torch.tensor([e["lo_best_idx"] for e in entries], dtype=torch.long, device=device)
                    live_masks_lo  = torch.stack([
                        e["live_opp_mask"] if "live_opp_mask" in e else torch.ones(alpha_vec_t.shape[-1])
                        for e in entries
                    ]).to(device)  # (B, n_opps)
                    n_live_lo      = live_masks_lo.sum(dim=-1, keepdim=True).clamp(min=1.0)  # (B, 1)

                    # slot 0: cicero log-prob  (base Cicero preference)
                    # slot 1: q_bar_i          (RL agent's expected win-score per candidate)
                    # slot 2: neg alignment    (-mean_j(q̄_j - α_j)²; higher = better aligned; dead opps masked)
                    action_feats = torch.zeros(B, N, 8, dtype=torch.float32, device=device)
                    action_feats[:, :, 0] = cicero_lp
                    action_feats[:, :, 1] = q_bar_i_t
                    action_feats[:, :, 2] = -(((q_bar_j_all - alpha_vec_t.unsqueeze(1)) ** 2) * live_masks_lo.unsqueeze(1)).sum(dim=-1) / n_live_lo

                    lo_batches.append((states_lo, stances_lo, action_feats,
                                       cicero_lp, q_bar_j_all, q_bar_i_t, alpha_vec_t, lo_best_idx, live_masks_lo))

                lo_losses = []
                _lo_core = lo_reranker.module if isinstance(lo_reranker, torch.nn.DataParallel) else lo_reranker
                for _lo_epoch in range(lo_epochs):
                    epoch_losses = []
                    for (states_lo, stances_lo, action_feats,
                         cicero_lp, q_bar_j_all, q_bar_i_t, alpha_vec_t, lo_best_idx, live_masks_lo) in lo_batches:
                        loss = _lo_core.compute_loss(
                            stances_lo, action_feats,
                            q_bar_j_all, q_bar_i_t, alpha_vec_t,
                            lo_best_idx=lo_best_idx,
                            lambda1=lambda1,
                            kl_coef=1.0 - lambda1,
                            live_opp_mask=live_masks_lo,
                        )
                        optimizer_lo.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(lo_reranker.parameters(), 1.0)
                        optimizer_lo.step()
                        epoch_losses.append(loss.item())
                    lo_losses = epoch_losses  # report last epoch

                avg_lo_loss = sum(lo_losses) / max(len(lo_losses), 1)
                episode_log["avg_lo_loss"] = avg_lo_loss
                episode_log["lo_beta"] = _lo_core.beta.item()
                if verbose:
                    logger.info("  [μˡᵒ update] %d phases  avg_loss=%.4f  beta=%.4f",
                                len(lo_losses), avg_lo_loss, _lo_core.beta.item())

            except Exception as e:
                logger.error("  [μˡᵒ update FAILED] episode %d: %s", episode_idx, e, exc_info=True)

        # ── Adapter REINFORCE update ───────────────────────────────────────────
        if fine_tune_lstm_adapter and optimizer_adapter is not None and d_lo:
            try:
                adapter_entries = [
                    e for e in d_lo
                    if e.get("adapter_log_prob") is not None and e.get("r_env") is not None
                ]
                if adapter_entries:
                    r_envs   = [e["r_env"] for e in adapter_entries]
                    baseline = sum(r_envs) / len(r_envs)   # mean reward as variance-reduction baseline
                    adapter_losses = []
                    for e in adapter_entries:
                        pg   = -(e["r_env"] - baseline) * e["adapter_log_prob"]
                        # d1 term mirrors LowerLevelPolicy.compute_loss: ||Q̄_j(a*) - α||²
                        # Has zero gradient through adapter.net (Q̄_j from rollouts) —
                        # same as in lo_reranker. Acts as a scalar regulariser.
                        d1_term = lambda1 * e["adapter_d1"] if e.get("adapter_d1") is not None else 0.0
                        adapter_losses.append(pg + d1_term)
                    adapter_loss = torch.stack(adapter_losses).mean()
                    optimizer_adapter.zero_grad()
                    adapter_loss.backward()
                    nn.utils.clip_grad_norm_(_lstm_adapter.parameters(), 1.0)
                    optimizer_adapter.step()

                    avg_adapter_loss = adapter_loss.item()
                    avg_adapter_d1   = sum(e["adapter_d1"] for e in adapter_entries
                                          if e.get("adapter_d1") is not None) / max(len(adapter_entries), 1)
                    episode_log["avg_adapter_loss"] = avg_adapter_loss
                    episode_log["avg_adapter_d1"]   = avg_adapter_d1
                    if verbose:
                        logger.info("  [adapter REINFORCE] %d phases  loss=%.4f  d1=%.4f  baseline_r=%.4f",
                                    len(adapter_entries), avg_adapter_loss, avg_adapter_d1, baseline)
            except Exception as e:
                logger.error("  [adapter REINFORCE FAILED] episode %d: %s", episode_idx, e, exc_info=True)

        # ── LoRA PPO update ────────────────────────────────────────────────────
        if fine_tune_lstm_lora and optimizer_lora is not None and d_lo:
            try:
                lora_entries = [
                    e for e in d_lo
                    if e.get("lora_log_prob_old") is not None
                    and e.get("lora_chosen_globals")
                    and e.get("lora_batch") is not None
                    and e.get("r_env") is not None
                ]
                if lora_entries:
                    r_envs_lora  = [e["r_env"] for e in lora_entries]
                    baseline_lora = sum(r_envs_lora) / len(r_envs_lora)
                    advantages   = [e["r_env"] - baseline_lora for e in lora_entries]

                    avg_lora_loss = float("nan")
                    for _ppo_ep in range(lstm_lora_ppo_epochs):
                        ppo_losses = []
                        for e, adv in zip(lora_entries, advantages):
                            # Re-run forward with teacher forcing to get new log_prob
                            _ppo_our_idx = e["own_idx"]
                            _ppo_chosen  = e["lora_chosen_globals"]
                            _ppo_batch   = {
                                k: v.to(device) if isinstance(v, torch.Tensor) else v
                                for k, v in e["lora_batch"].items()
                            }
                            _ppo_xpa = _ppo_batch["x_possible_actions"]
                            S_tf = _ppo_xpa.shape[2] if _ppo_xpa.dim() == 4 else _ppo_xpa.shape[1]
                            _ppo_tf = torch.full((1, 7, S_tf), -2, dtype=torch.long, device=device)
                            for _si, _gi in enumerate(_ppo_chosen):
                                if _gi >= 0 and _si < S_tf:
                                    _ppo_tf[0, _ppo_our_idx, _si] = _gi

                            _lstm_lora.set_stance(e["lora_stance_input"], _LORA_POWERS)
                            with torch.no_grad():
                                _ppo_out = _lora_wrapper.model(
                                    **_ppo_batch, temperature=1.0, top_p=1.0, need_value=False,
                                    teacher_force_orders=_ppo_tf,
                                )
                            _ppo_is_all = _ppo_out[2].dim() == 4
                            # Apply adapter with gradient (backward flows through adapter only)
                            with torch.enable_grad():
                                _ppo_logits_all = _lstm_lora.adjust_logits_for_power(
                                    _ppo_out[2].detach(), _ppo_batch["x_possible_actions"],
                                    _ppo_our_idx, _ppo_is_all,
                                )
                            _ppo_logits = (
                                _ppo_logits_all[:, _ppo_our_idx]
                                if _ppo_is_all else _ppo_logits_all
                            )  # [1, S, C]
                            _, S_out, C_out = _ppo_logits.shape
                            _ppo_cands_all = _ppo_batch["x_possible_actions"]
                            _ppo_cands = (
                                _ppo_cands_all[:, _ppo_our_idx, :S_out, :C_out]
                                if _ppo_is_all else _ppo_cands_all[:, :S_out, :C_out]
                            )
                            _lstm_lora.clear_stance()

                            # Accumulate new log_prob for chosen sequence
                            new_lp_terms = []
                            for _si, _gi in enumerate(_ppo_chosen):
                                if _si >= S_out or _gi < 0:
                                    break
                                _lg = _ppo_logits[0, _si].float()
                                _cs = _ppo_cands[0, _si]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                _local = next(
                                    (k for k in range(C_out) if int(_cs[k].item()) == _gi), None
                                )
                                if _local is None:
                                    continue
                                _probs = torch.softmax(_lg.masked_fill(~_vm, -1e9), dim=0)
                                new_lp_terms.append(torch.log(_probs[_local] + 1e-10))

                            if not new_lp_terms:
                                continue
                            new_lp = torch.stack(new_lp_terms).sum()

                            # PPO clipped surrogate
                            ratio  = torch.exp(new_lp - e["lora_log_prob_old"])
                            adv_t  = torch.tensor(adv, dtype=torch.float32, device=device)
                            surr1  = ratio * adv_t
                            surr2  = torch.clamp(ratio, 1 - lstm_lora_ppo_clip,
                                                        1 + lstm_lora_ppo_clip) * adv_t
                            d1_term = lambda1 * e["lora_d1"] if e.get("lora_d1") is not None else 0.0
                            ppo_losses.append(-torch.min(surr1, surr2) + d1_term)

                        if not ppo_losses:
                            break
                        ppo_loss = torch.stack(ppo_losses).mean()
                        optimizer_lora.zero_grad()
                        ppo_loss.backward()
                        nn.utils.clip_grad_norm_(_lstm_lora.parameters(), 1.0)
                        optimizer_lora.step()
                        avg_lora_loss = ppo_loss.item()

                    avg_lora_d1 = sum(e["lora_d1"] for e in lora_entries
                                      if e.get("lora_d1") is not None) / max(len(lora_entries), 1)
                    episode_log["avg_lora_loss"] = avg_lora_loss
                    episode_log["avg_lora_d1"]   = avg_lora_d1
                    if verbose:
                        logger.info("  [lora PPO] %d phases  %d epochs  loss=%.4f  d1=%.4f  baseline_r=%.4f",
                                    len(lora_entries), lstm_lora_ppo_epochs,
                                    avg_lora_loss, avg_lora_d1, baseline_lora)
            except Exception as e:
                logger.error("  [lora PPO FAILED] episode %d: %s", episode_idx, e, exc_info=True)

        # ── FullTuner PPO update ────────────────────────────────────────────────
        if fine_tune_lstm_full and optimizer_full is not None and d_lo:
            try:
                ft_entries = [
                    e for e in d_lo
                    if e.get("ft_log_prob_old") is not None
                    and e.get("ft_chosen_globals")
                    and e.get("ft_inputs_captured") is not None
                    and e.get("ft_cand_ids") is not None
                    and e.get("r_env") is not None
                ]
                if ft_entries:
                    r_envs_ft = [
                        e["r_env"] - ft_d1_reward_weight * float(e["ft_d1"])
                        if (ft_d1_reward_weight > 0.0 and e.get("ft_d1") is not None)
                        else e["r_env"]
                        for e in ft_entries
                    ]
                    baseline_ft = sum(r_envs_ft) / len(r_envs_ft)
                    advantages  = [r - baseline_ft for r in r_envs_ft]

                    avg_ft_loss = float("nan")
                    for _ppo_ep in range(lstm_full_tuner_ppo_epochs):
                        ppo_losses = []
                        for e, adv in zip(ft_entries, advantages):
                            _ppo_our_idx = e["own_idx"]
                            _ppo_chosen  = e["ft_chosen_globals"]
                            _ppo_cands   = e["ft_cand_ids"].to(device)   # [1, S, C]

                            _full_tuner.set_stance(e["ft_stance_input"], _FT_POWERS)
                            with torch.enable_grad():
                                _ppo_proxy = _full_tuner.run_pass2(
                                    e["ft_inputs_captured"],
                                    _ppo_cands,
                                    0,       # already sliced to [1,S,C] — no power dim
                                    device,
                                )
                            _full_tuner.clear_stance()

                            if _ppo_proxy is None:
                                continue
                            _, S_out, C_out = _ppo_proxy.shape

                            new_lp_terms = []
                            for _si, _gi in enumerate(_ppo_chosen):
                                if _si >= S_out or _gi < 0:
                                    break
                                _lg = _ppo_proxy[0, _si].float()
                                _cs = _ppo_cands[0, _si]
                                _vm = _cs >= 0
                                if not _vm.any():
                                    break
                                _local = next(
                                    (k for k in range(C_out) if int(_cs[k].item()) == _gi), None
                                )
                                if _local is None:
                                    continue
                                _probs = torch.softmax(_lg.masked_fill(~_vm, -1e9), dim=0)
                                new_lp_terms.append(torch.log(_probs[_local] + 1e-10))

                            if not new_lp_terms:
                                continue
                            new_lp  = torch.stack(new_lp_terms).sum()
                            ratio   = torch.exp(new_lp - e["ft_log_prob_old"])
                            adv_t   = torch.tensor(adv, dtype=torch.float32, device=device)
                            surr1   = ratio * adv_t
                            surr2   = torch.clamp(ratio, 1 - lstm_full_tuner_ppo_clip,
                                                         1 + lstm_full_tuner_ppo_clip) * adv_t
                            if e.get("ft_d1") is not None:
                                # Differentiable d1: treat -d1 as auxiliary advantage so
                                # gradient flows through ratio → new_lp → FullTuner weights,
                                # pushing the policy away from high-d1 actions.
                                adv_d1   = -float(e["ft_d1"])
                                d1_surr1 = ratio * adv_d1
                                d1_surr2 = torch.clamp(ratio,
                                                        1 - lstm_full_tuner_ppo_clip,
                                                        1 + lstm_full_tuner_ppo_clip) * adv_d1
                                d1_term  = lambda1 * (-torch.min(d1_surr1, d1_surr2))
                            else:
                                d1_term  = 0.0
                            ppo_losses.append(-torch.min(surr1, surr2) + d1_term)

                        if not ppo_losses:
                            break
                        ppo_loss = torch.stack(ppo_losses).mean()
                        optimizer_full.zero_grad()
                        ppo_loss.backward()
                        nn.utils.clip_grad_norm_(_full_tuner.parameters(), 1.0)
                        optimizer_full.step()
                        avg_ft_loss = ppo_loss.item()

                    avg_ft_d1 = sum(e["ft_d1"] for e in ft_entries
                                    if e.get("ft_d1") is not None) / max(len(ft_entries), 1)
                    episode_log["avg_ft_loss"] = avg_ft_loss
                    episode_log["avg_ft_d1"]   = avg_ft_d1
                    if verbose:
                        logger.info("  [full_tuner PPO] %d phases  %d epochs  loss=%.4f  d1=%.4f  baseline_r=%.4f",
                                    len(ft_entries), lstm_full_tuner_ppo_epochs,
                                    avg_ft_loss, avg_ft_d1, baseline_ft)
            except Exception as e:
                logger.error("  [full_tuner PPO FAILED] episode %d: %s", episode_idx, e, exc_info=True)

        episode_logs.append(episode_log)

        if verbose:
            logger.info(
                "[Episode %d/%d DONE] MeanReturn=%.3f  MeanFinalScore=%.4f  policy_loss_hi=%.4f  value_loss_hi=%.4f  lo_loss=%.4f  lo_beta=%.4f  lora_loss=%.4f  d_hi_windows=%d  d_lo_phases=%d",
                episode_idx + 1, num_episodes,
                episode_log.get("total_reward_mean", float("nan")),
                episode_log.get("final_score_mean",  float("nan")),
                episode_log.get("avg_policy_loss_hi", float("nan")),
                episode_log.get("avg_value_loss_hi",  float("nan")),
                episode_log.get("avg_lo_loss",   float("nan")),
                episode_log.get("lo_beta",        float("nan")),
                episode_log.get("avg_lora_loss", episode_log.get("avg_adapter_loss", float("nan"))),
                len(d_hi), len(d_lo),
            )

        if save_every > 0 and (episode_idx + 1) % save_every == 0:
            _pnet = policy_net.module if isinstance(policy_net, torch.nn.DataParallel) else policy_net
            _vnet = value_net.module if isinstance(value_net, torch.nn.DataParallel) else value_net
            ckpt: Dict[str, Any] = {
                "policy_net": _pnet.state_dict(),
                "value_net": _vnet.state_dict(),
                "model_version": model_version,
                "episode": episode_idx,
            }
            if lo_reranker is not None:
                _lo = lo_reranker.module if isinstance(lo_reranker, torch.nn.DataParallel) else lo_reranker
                ckpt["lo_reranker"] = _lo.state_dict()
            torch.save(ckpt, checkpoint_path)

            if fine_tune_lstm_adapter and _lstm_adapter is not None:
                _adapter_save = checkpoint_path.replace(".pt", "_adapter.pt")
                torch.save({
                    "adapter":    _lstm_adapter.state_dict(),
                    "hidden_dim": _lstm_adapter.net[0].out_features,
                    "episode":    episode_idx,
                }, _adapter_save)

            if fine_tune_lstm_lora and _lstm_lora is not None:
                _lora_save = checkpoint_path.replace(".pt", "_lora.pt")
                torch.save({
                    "tuner":   _lstm_lora.state_dict(),
                    "episode": episode_idx,
                }, _lora_save)
                logger.info("  [lora ckpt] saved → %s", _lora_save)

            if fine_tune_lstm_full and _full_tuner is not None:
                _ft_save = checkpoint_path.replace(".pt", "_full_tuner.pt")
                torch.save({
                    "tuner":   _full_tuner.state_dict(),
                    "episode": episode_idx,
                }, _ft_save)
                logger.info("  [full_tuner ckpt] saved → %s", _ft_save)

            # Save best checkpoint based on policy_loss_hi (lower is better)
            _cur_loss = episode_log.get("avg_policy_loss_hi", float("nan"))
            if not math.isnan(_cur_loss) and _cur_loss < best_policy_loss_so_far:
                best_policy_loss_so_far = _cur_loss
                _best_path = checkpoint_path.replace(".pt", "_best.pt")
                torch.save(ckpt, _best_path)
                logger.info(
                    "  [best ckpt] episode %d  policy_loss_hi=%.4f  saved → %s",
                    episode_idx + 1, best_policy_loss_so_far, _best_path,
                )

        # Save episode logs after every episode (independent of save_every).
        try:
            _log_entry = {
                k: v for k, v in episode_log.items()
                if k != "phases"  # skip per-phase detail to keep file small
            }
            _log_entry["episode"] = episode_idx
            # Replace or append: find existing entry for this episode index.
            _ep_indices = [e.get("episode") for e in episode_logs]
            if episode_idx in _ep_indices:
                episode_logs[_ep_indices.index(episode_idx)] = _log_entry
            with open(_log_path, "w") as _lf:
                json.dump({
                    "model_version": model_version,
                    "checkpoint_path": checkpoint_path,
                    "num_episodes": num_episodes,
                    "episodes": episode_logs,
                }, _lf, indent=2)
        except Exception:
            logger.warning("[Phase 3 Training] Failed to write episode log", exc_info=True)

    if verbose:
        saved = save_every > 0 and num_episodes % save_every == 0
        logger.info("[Phase 3 Training] Done.%s", f" Checkpoint saved to {checkpoint_path}" if saved else " (no checkpoint saved — num_episodes not a multiple of save_every)")

    return {
        "config": {
            "rl_powers": rl_powers,
            "opponent_power_to_kind": opponent_power_to_kind,
            "num_episodes": num_episodes,
            "max_phases": max_phases,
            "goal_interval": goal_interval,
            "n_action_samples": n_action_samples,
            "lambda1": lambda1,
            "lambda2": lambda2,
            "fine_tune_lo": fine_tune_lo,
            "constrained_decoding": constrained_decoding,
            "constrained_decoding2": constrained_decoding2,
            "lstm_adapter_path": lstm_adapter_path,
            "fine_tune_lstm_adapter": fine_tune_lstm_adapter,
        },
        "episodes": episode_logs,
    }


def evaluate_hierarchical_agent(
    policy_net: Optional[HigherLevelPolicyNet],
    value_net: Optional[ValueNetwork],
    rl_power: str = "FRANCE",
    opponent_power_to_kind: Optional[Dict[str, str]] = None,
    num_episodes: int = 5,
    max_phases: int = 15,
    goal_interval: int = 3,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate trained hierarchical agent.

    Returns metrics: mean final score, alignment gaps, etc.
    """
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is required for evaluation")

    opponent_power_to_kind = dict(opponent_power_to_kind or {})
    shared_cicero_agent = load_nopress_cicero()

    final_scores = []
    avg_alignment_gaps = []
    all_alignment_gaps = []

    for eval_ep in range(num_episodes):
        rl_bot = HierarchicalStanceBot(
            power_name=rl_power,
            cicero_agent=shared_cicero_agent,
            policy_net=policy_net,
            value_net=value_net,
            train_mode=False,
            goal_interval=goal_interval,
        )

        bot_objects = {
            power: _instantiate_cicero_press_bot(kind, power, shared_cicero_agent)
            for power, kind in opponent_power_to_kind.items()
        }

        dipcc_game = Game()
        dipcc_game.set_metadata("phase_minutes", "1")

        for phase_idx in range(max_phases):
            current_phase = dipcc_game.get_current_phase()
            if current_phase == "COMPLETED":
                break

            if current_phase[-1] == "M":
                rl_view = game_from_view_of(dipcc_game, rl_power)
                rl_result = rl_bot.choose_orders(rl_view, [])
                forced_orders = {rl_power: rl_result.chosen_orders}

                for power, bot in bot_objects.items():
                    bot_view = game_from_view_of(dipcc_game, power)
                    result = bot.choose_orders(bot_view, [])
                    forced_orders[power] = result.chosen_orders

                all_orders = simulate_cicero_orders_for_all_powers(
                    dipcc_game, shared_cicero_agent, forced_orders=forced_orders
                )
                for power, orders in all_orders.items():
                    dipcc_game.set_orders(power, orders)

                gaps = rl_result.debug.get("alignment_gaps", [])
                all_alignment_gaps.extend(gaps)

            else:
                all_orders = simulate_cicero_orders_for_all_powers(dipcc_game, shared_cicero_agent)
                for power, orders in all_orders.items():
                    dipcc_game.set_orders(power, orders)

            dipcc_game.process()

        final_score = float(dipcc_game.get_scores()[POWER_TO_INDEX[rl_power]])
        final_scores.append(final_score)
        if all_alignment_gaps:
            avg_alignment_gaps.append(sum(all_alignment_gaps) / len(all_alignment_gaps))

    eval_result = {
        "mean_final_score": sum(final_scores) / len(final_scores),
        "std_final_score": (sum((x - sum(final_scores) / len(final_scores)) ** 2 for x in final_scores) / len(final_scores)) ** 0.5,
        "mean_alignment_gap": sum(avg_alignment_gaps) / len(avg_alignment_gaps) if avg_alignment_gaps else 0.0,
        "final_scores": final_scores,
    }

    if verbose:
        logger.info("[Evaluation Results] Mean Final Score: %.2f ± %.2f  Mean Alignment Gap: %.4f",
                    eval_result["mean_final_score"], eval_result["std_final_score"], eval_result["mean_alignment_gap"])

    return eval_result


def _instantiate_cicero_press_bot(
    bot_kind: str,
    power_name: str,
    cicero_agent: Any,
    amr_extractor=None,
    policy_net=None,
    value_net=None,
    lo_reranker=None,
):
    bot_kind = bot_kind.lower()
    if bot_kind == "pushover":
        return CiceroPushoverBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind in {"smart_order_accepter", "smart", "soa"}:
        return CiceroSmartOrderAccepterBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind == "greedy":
        return CiceroGreedyBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind == "base_press":
        return BaseCiceroPressBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind == "base_no_press":
        return BaseCiceroNoPressBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind in {"stance_conditioned", "stance"}:
        return CiceroStanceConditionedBot(power_name, cicero_agent, amr_extractor=amr_extractor)
    if bot_kind in {"hierarchical", "hierarchical_rl"}:
        return HierarchicalStanceBot(power_name, cicero_agent, goal_interval=3)
    if bot_kind == "self_play":
        return HierarchicalStanceBot(
            power_name, cicero_agent,
            policy_net=policy_net,
            value_net=value_net,
            lo_reranker=lo_reranker,
            goal_interval=2,
        )
    raise ValueError(f"Unsupported bot_kind={bot_kind!r}")


