from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fairdiplomacy.agents.player import Player
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.pydipcc import Game
from fairdiplomacy.utils.game import game_from_view_of
from parlai_diplomacy.wrappers.classifiers import INF_SLEEP_TIME
from fairdiplomacy.utils.typedefs import (
    get_last_message,
    Timestamp,
)
import copy


ProposalExtractor = Callable[[str, str, str], Optional[Dict[str, List[str]]]]
MESSAGE_DELAY_IF_SLEEP_INF = Timestamp.from_seconds(60)

@dataclass
class ProposalDecision:
    sender: str
    recipient: str
    message: str
    proposal_orders: Dict[str, List[str]] = field(default_factory=dict)
    accepted: bool = False
    reason: str = ""
    base_orders: List[str] = field(default_factory=list)
    final_orders: List[str] = field(default_factory=list)
    base_score: Optional[float] = None
    proposal_score: Optional[float] = None
    shared_orders_used: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class PhaseBotResult:
    power: str
    chosen_orders: List[str]
    sent_messages: List[Dict[str, Any]] = field(default_factory=list)
    received_messages: List[Dict[str, Any]] = field(default_factory=list)
    proposal_decisions: List[ProposalDecision] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


ORDER_LINE_RE = re.compile(r"^\s*([AF]\s+[A-Z]{3}(?:/[A-Z]{2})?\s+.+?)\s*$")
PROPOSE_BLOCK_RE = re.compile(r"(?:PROPOSED\s+ORDERS?|ORDERS?|PLAN)\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
MOVE_RE = re.compile(r"^([AF]\s+[A-Z]{3}(?:/[A-Z]{2})?)\s+-\s+([A-Z]{3}(?:/[A-Z]{2})?)$")
SUPPORT_RE = re.compile(r"^([AF]\s+[A-Z]{3}(?:/[A-Z]{2})?)\s+S\s+(.+)$")
CONVOY_RE = re.compile(r"^([AF]\s+[A-Z]{3}(?:/[A-Z]{2})?)\s+C\s+(.+)$")


def _normalize_order(order: str) -> str:
    return re.sub(r"\s+", " ", order.strip().upper())


def _top_policy_action(policy_for_power: Dict[Tuple[str, ...], float]) -> List[str]:
    if not policy_for_power:
        return []
    action = max(policy_for_power, key=policy_for_power.get)
    return [_normalize_order(o) for o in action]


def _all_possible_orders_for_power(game: Game, power: str) -> set[str]:
    possible = game.get_all_possible_orders()
    power_locs = [loc.upper() for loc in game.get_orderable_locations().get(power, [])]
    valid: set[str] = set()
    for loc in power_locs:
        for order in possible.get(loc, []):
            valid.add(_normalize_order(order))
    return valid


def _orders_valid_for_power(game: Game, power: str, orders: Sequence[str]) -> bool:
    valid = _all_possible_orders_for_power(game, power)
    if not orders:
        return False
    return all(_normalize_order(o) in valid for o in orders)


def _extract_structured_orders_block(message: str) -> List[str]:
    match = PROPOSE_BLOCK_RE.search(message)
    text = match.group(1) if match else message
    found: List[str] = []
    for line in text.splitlines():
        m = ORDER_LINE_RE.match(line)
        if m:
            found.append(_normalize_order(m.group(1)))
    if found:
        return found
    parts = [p.strip() for p in re.split(r"[;|]", text) if p.strip()]
    inline: List[str] = []
    for part in parts:
        if ORDER_LINE_RE.match(part):
            inline.append(_normalize_order(part))
    return inline


def extract_proposal_from_message_amr(
    message: str,
    sender: str,
    recipient: str,
    game: Game,
    amr_extractor: Optional[ProposalExtractor] = None,
) -> Optional[Dict[str, List[str]]]:
    """
    AMR-first proposal extractor.

    Expected AMR output:
        {"AUSTRIA": ["A VIE - GAL"], "ITALY": ["A VEN S A VIE - GAL"]}

    Fallback:
    - looks for explicit order blocks
    - assumes bare structured orders target the recipient
    """
    if amr_extractor is not None:
        try:
            parsed = amr_extractor(message, sender, recipient)
            if parsed:
                return {p: [_normalize_order(o) for o in orders] for p, orders in parsed.items() if orders}
        except Exception:
            pass

    structured_orders = _extract_structured_orders_block(message)
    if structured_orders:
        return {recipient: structured_orders}
    return None


def message_from_orders(sender: str, recipient: str, orders: Sequence[str]) -> str:
    body = "\n".join(_normalize_order(o) for o in orders)
    return f"I'm submitting following orders for {recipient}.\nPROPOSED ORDERS:\n{body}"


def simulate_cicero_orders_for_all_powers(
    game: Game,
    cicero_agent: Any,
    forced_orders: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    forced_orders = forced_orders or {}
    chosen: Dict[str, List[str]] = {}
    print('rollout at phase', game.get_current_phase())
    for power in POWERS:
        player = Player(cicero_agent, power)
        pov = game_from_view_of(game, power)
        try:
            chosen[power] = player.get_orders(pov)
        except Exception as e:
            print(f"Error getting orders for power {power} in rollout: {e}")
            chosen[power] = []
        if power in forced_orders and forced_orders[power]:
            forced_orders = replace_forced_orders_in_base(chosen, forced_orders)
            chosen[power] = [_normalize_order(o) for o in forced_orders[power]]
            print(f'forcing orders for power {power}: from {chosen[power]} to {forced_orders[power]}')
    return chosen

def replace_forced_orders_in_base(base_orders: Dict[str, List[str]], forced_orders: Dict[str, List[str]]) -> Dict[str, List[str]]:
    result = copy.deepcopy(base_orders)
    for power, orders in forced_orders.items():
        list_removed_moves = []
        if orders:
            for move in orders:
                #if it is the same unit, replace the order
                m = MOVE_RE.match(move)
                m = SUPPORT_RE.match(move) if not m else m
                m = CONVOY_RE.match(move) if not m else m
                # print(f"checking move {move} for power {power}")
                # print(f"move match: {m}")
                if m:
                    unit = m.group(1)
                    list_removed_moves.append(unit)
                    # print(f'adding {unit} to list_removed_moves')
            result[power] = [o for o in base_orders.get(power, []) if not any(o.startswith(unit) for unit in list_removed_moves)]
            result[power].extend(orders)
            # print(f"after processing {power}, result is {result[power]}")

    return result

def rollout_value_for_power(
    game: Game,
    cicero_agent: Any,
    power: str,
    forced_orders: Optional[Dict[str, List[str]]] = None,
    horizon: int = 4,
) -> float:
    """
    Lightweight rollout proxy.
    Score = Sum of Squares (SoS) share for `power` after `horizon` process() calls.
    SoS = (power's centers)^2 / sum((each power's centers)^2)
    """
    rollout = game.clone_n_times(1)[0]
    for i in range(max(1, horizon)):
        if rollout.get_current_phase() == "COMPLETED":
            break
        if i > 0:
            forced_orders = None
        phase_orders = simulate_cicero_orders_for_all_powers(rollout, cicero_agent, forced_orders)
        for p, orders in phase_orders.items():
            rollout.set_orders(p, orders)
        rollout.process()

    centers = rollout.get_state().get("centers", {})
    my_count = len(centers.get(power, []))
    sum_of_squares = sum(len(scs) ** 2 for scs in centers.values())

    if sum_of_squares == 0:
        return 0.0
    return float(my_count ** 2) / float(sum_of_squares)

# def get_value_for_power(
#     game: Game,
#     cicero_agent: Any,
#     power: str,
#     base_orders: Dict[str, List[str]],
#     forced_orders: Optional[Dict[str, List[str]]] = None,
# ) -> float:
#     """
#     Lightweight rollout proxy.
#     Score = owned supply centers after `horizon` process() calls.
#     """
#     if forced_orders:
#         replaced_forced_orders = replace_forced_orders_in_base(base_orders, forced_orders)
#     else:
#         replaced_forced_orders = base_orders

#     cicero_player = Player(cicero_agent, power)
#     game_view_of_power = game_from_view_of(game, power)
#     bp_policy = cicero_agent.get_plausible_orders_policy(
#                     game_view_of_power, agent_power=power, agent_state=cicero_player.state
#                 )
#     search_result = cicero_player.agent.run_best_response_against_correlated_bilateral_search(game=game_view_of_power, agent_power=power,bp_policy=bp_policy, agent_state=cicero_player.state)
#     policy = search_result.get_population_policy()[power]
#     policy = filter_logprob_ratio(
#                             {a: math.log(p) for a, p in policy.items()}, 0.1
#                         )
#     value_to_me  = search_result.value_to_me
#     msg['recipient_policy'] = { str(a) : value_to_me[recipient_power, a].get_avg() for a in recipient_policy}
    
    


def _support_requests_for_move(game: Game, our_power: str, move_order: str) -> List[Tuple[str, str]]:
    """
    Returns candidate (helper_power, helper_support_order) pairs for our move order.
    Looks for valid support-hold / support-move orders in other powers' order spaces.
    """
    move_order = _normalize_order(move_order)
    m = MOVE_RE.match(move_order)
    if not m:
        return []

    candidates: List[Tuple[str, str]] = []
    all_possible = game.get_all_possible_orders()
    orderable_locations = game.get_orderable_locations()

    support_suffix = f" S {move_order}"
    convoy_suffix = f" C {move_order}"
    for helper_power in POWERS:
        if helper_power == our_power:
            continue
        for loc in orderable_locations.get(helper_power, []):
            for order in all_possible.get(loc, []):
                norm = _normalize_order(order)
                if norm.endswith(support_suffix):
                    candidates.append((helper_power, norm))
                if convoy_suffix in norm:
                    candidates.append((helper_power, norm))
    return candidates


def _cooperative_requests_from_orders(game: Game, our_power: str, orders: Sequence[str]) -> List[Dict[str, str]]:
    requests: List[Dict[str, str]] = []
    for order in orders:
        norm = _normalize_order(order)
        if CONVOY_RE.match(norm):
            requests.append({
                "kind": "convoy_already_in_our_action",
                "recipient": our_power,
                "requested_order": norm,
                "anchor_order": norm,
            })
            continue
        if SUPPORT_RE.match(norm):
            requests.append({
                "kind": "support_already_in_our_action",
                "recipient": our_power,
                "requested_order": norm,
                "anchor_order": norm,
            })
            continue
        for helper_power, helper_order in _support_requests_for_move(game, our_power, norm):
            requests.append({
                "kind": "request_external_support",
                "recipient": helper_power,
                "requested_order": helper_order,
                "anchor_order": norm,
            })
    return requests

class BaseCiceroNoPressBot:
    def __init__(self, power_name: str, cicero_agent: Any, amr_extractor: Optional[ProposalExtractor] = None):
        self.power_name = power_name
        self.cicero_agent = cicero_agent
        self.amr_extractor = amr_extractor
        self.player = Player(self.cicero_agent, self.power_name)

    def get_base_orders(self, game: Game) -> List[str]:
        pov = game_from_view_of(game, self.power_name)
        base_orders = self.player.get_orders(pov)
        return base_orders

    def maybe_generate_message(self, game: Game, recipient: Optional[str] = None) -> List[Dict[str, Any]]:
        """     
        call CICERO to generate message (reference from generate_message_for_approval function - webdip_api.py)
        """
        return []

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        final_orders = self.get_base_orders(game)
        decisions: List[ProposalDecision] = []
        base_orders = final_orders
        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=final_orders,
            received_messages=received_messages,
            proposal_decisions=decisions,
            debug={"base_orders": base_orders},
        )

        return self.get_base_orders(game)

class BaseCiceroPressBot(BaseCiceroNoPressBot):
    def get_last_timestamp_this_phase(
        self, game, default: Timestamp = Timestamp.from_seconds(0)
    ) -> Timestamp:
        """
        Looks for most recent message in this phase and returns its timestamp, returning default otherwise
        """
        all_timestamps = game.messages.keys()
        return max(all_timestamps) if len(all_timestamps) > 0 else default

    def maybe_generate_message(self, game: Game, recipient: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        call CICERO to generate message (reference from generate_message_for_approval function - webdip_api.py)
        pseudo_orders: optional PseudoOrders to condition message on (e.g. μˡᵒ intent for RL agent).
        """

        # timestamp condition
        last_timestamp_this_phase = self.get_last_timestamp_this_phase(game, default=Timestamp.now())
        sleep_time = self.player.get_sleep_time(game, recipient=None)

        sleep_time_for_conditioning = (
            sleep_time if sleep_time < INF_SLEEP_TIME else MESSAGE_DELAY_IF_SLEEP_INF
        )

        if get_last_message(game) is None:
            timestamp_for_conditioning = sleep_time_for_conditioning
        else:
            timestamp_for_conditioning = last_timestamp_this_phase + sleep_time_for_conditioning
        pseudo_orders = None
        msg = self.player.generate_message(
            game=game,
            timestamp=timestamp_for_conditioning,
            pseudo_orders=pseudo_orders,
        )

        self.last_successful_message_time = Timestamp.now()
        if msg:
            return [msg]
        else:
            return []

class CiceroPushoverBot(BaseCiceroNoPressBot):
    """
    Mirrors the baseline repo more closely:
    - start from Cicero top action
    - inspect received proposals in reverse order
    - adopt the latest valid proposal targeting this power
    """

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        base_orders = self.get_base_orders(game)
        final_orders = list(base_orders)
        decisions: List[ProposalDecision] = []

        for msg in reversed(received_messages):
            extracted = extract_proposal_from_message_amr(msg["message"], msg["sender"], msg["recipient"], game, self.amr_extractor)
            if not extracted or self.power_name not in extracted:
                continue

            proposed_orders = [_normalize_order(o) for o in extracted[self.power_name]]
            decision = ProposalDecision(
                sender=msg["sender"],
                recipient=msg["recipient"],
                message=msg["message"],
                proposal_orders={self.power_name: proposed_orders},
                base_orders=list(base_orders),
            )
            if _orders_valid_for_power(game, self.power_name, proposed_orders):
                final_orders = list(proposed_orders)
                decision.accepted = True
                decision.reason = "pushover_accept_latest_valid_proposal"
                decision.final_orders = list(final_orders)
                decisions.append(decision)
                break
            decision.accepted = False
            decision.reason = "proposal_invalid_for_current_phase"
            decision.final_orders = list(final_orders)
            decisions.append(decision)

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=final_orders,
            received_messages=received_messages,
            proposal_decisions=decisions,
            debug={"base_orders": base_orders},
        )


class CiceroSmartOrderAccepterBot(BaseCiceroNoPressBot):
    """
    Closer to the original SOA bot:
    - evaluate all valid proposals plus self/base orders
    - allow AMR output to include shared orders for other powers
    - select the proposal with best rollout value
    """

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        amr_extractor: Optional[ProposalExtractor] = None,
        accept_epsilon: float = 0.0,
        rollout_horizon: int = 3,
    ):
        super().__init__(power_name, cicero_agent, amr_extractor=amr_extractor)
        self.accept_epsilon = accept_epsilon
        self.rollout_horizon = rollout_horizon

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        base_orders = self.get_base_orders(game)
        base_score = rollout_value_for_power(game, self.cicero_agent, self.power_name, {self.power_name: base_orders}, self.rollout_horizon)

        candidate_orders: Dict[str, List[str]] = {self.power_name: list(base_orders)}
        shared_orders_by_sender: Dict[str, Dict[str, List[str]]] = {self.power_name: {}}
        msg_lookup: Dict[str, Dict[str, Any]] = {
            self.power_name: {
                "sender": self.power_name,
                "recipient": self.power_name,
                "message": "<self_base_orders>",
            }
        }

        for idx, msg in enumerate(received_messages):
            extracted = extract_proposal_from_message_amr(msg["message"], msg["sender"], msg["recipient"], game, self.amr_extractor)
            if not extracted:
                continue
            if self.power_name not in extracted:
                continue
            proposed_orders = [_normalize_order(o) for o in extracted[self.power_name]]
            if not _orders_valid_for_power(game, self.power_name, proposed_orders):
                continue
            key = f"{msg['sender']}#{idx}"
            candidate_orders[key] = proposed_orders
            shared_orders_by_sender[key] = {
                p: [_normalize_order(o) for o in orders]
                for p, orders in extracted.items()
                if p != self.power_name and orders and _orders_valid_for_power(game, p, orders)
            }
            msg_lookup[key] = msg

        best_key = self.power_name
        best_score = base_score
        best_orders = list(base_orders)
        decisions: List[ProposalDecision] = []

        for key, proposed_orders in candidate_orders.items():
            shared = dict(shared_orders_by_sender.get(key, {}))
            forced = {self.power_name: proposed_orders, **shared}
            proposal_score = rollout_value_for_power(game, self.cicero_agent, self.power_name, forced, self.rollout_horizon)
            lookup = msg_lookup[key]
            decision = ProposalDecision(
                sender=lookup["sender"],
                recipient=lookup["recipient"],
                message=lookup["message"],
                proposal_orders={self.power_name: proposed_orders},
                base_orders=list(base_orders),
                base_score=base_score,
                proposal_score=proposal_score,
                shared_orders_used=shared,
            )
            if key == self.power_name:
                decision.accepted = True
                decision.reason = "self_base_orders"
                decision.final_orders = list(base_orders)
            elif proposal_score + self.accept_epsilon >= best_score:
                best_key = key
                best_score = proposal_score
                best_orders = list(proposed_orders)
                decision.accepted = True
                decision.reason = "best_rollout_so_far"
                decision.final_orders = list(best_orders)
            else:
                decision.accepted = False
                decision.reason = "proposal_rollout_not_best"
                decision.final_orders = list(best_orders)
            decisions.append(decision)

        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=best_orders,
            received_messages=received_messages,
            proposal_decisions=decisions,
            debug={
                "base_orders": base_orders,
                "base_score": base_score,
                "best_sender_key": best_key,
                "best_score": best_score,
            },
        )


class CiceroLSTMLoRABot(BaseCiceroPressBot):
    """
    LoRA-tuned Cicero bot for evaluation.

    Uses a CiceroLSTMTuner adapter to shift order logits according to a fixed
    stance vector, then greedily decodes the adjusted logits.  Falls back to
    vanilla Cicero orders if LoRA inference fails.

    For press games it re-uses BaseCiceroPressBot.maybe_generate_message so
    the messaging behaviour is identical to the untuned Cicero press baseline.
    """

    _POWERS_ORDER = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]
    _POWER_TO_IDX = {p: i for i, p in enumerate(_POWERS_ORDER)}

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        lora_wrapper: Any,
        lora_tuner: Any,
        default_stance: Optional[Dict[str, float]] = None,
        use_press: bool = False,
    ):
        super().__init__(power_name, cicero_agent)
        self.lora_wrapper = lora_wrapper
        self.lora_tuner = lora_tuner
        self.use_press = use_press
        opponents = [p for p in self._POWERS_ORDER if p != power_name]
        self.default_stance = default_stance if default_stance is not None else {p: 0.5 for p in opponents}

    def _get_lora_orders(self, game: Game) -> List[str]:
        import torch
        from run_bots_with_stance_training import _make_cicero_batch, POWER_TO_INDEX
        from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY

        pov = game_from_view_of(game, self.power_name)
        batch = _make_cicero_batch(self.lora_wrapper, pov, self.use_press, self.power_name)

        self.lora_tuner.set_stance(self.default_stance, self._POWERS_ORDER)
        with torch.no_grad():
            out = self.lora_wrapper.model(**batch, temperature=1.0, top_p=1.0, need_value=False)

        our_idx = POWER_TO_INDEX[self.power_name]
        is_all = out[2].dim() == 4
        logits_all = self.lora_tuner.adjust_logits_for_power(
            out[2], batch["x_possible_actions"], our_idx, is_all
        )
        logits = logits_all[:, our_idx] if is_all else logits_all  # [1, S, C]
        cands = batch["x_possible_actions"]
        _, S, C = logits.shape
        cands_p = cands[:, our_idx, :S, :C] if is_all else cands[:, :S, :C]

        chosen = []
        for s in range(S):
            lg = logits[0, s]
            cs = cands_p[0, s]
            vm = cs >= 0
            if not vm.any():
                break
            chosen.append(int(cs[int(lg.masked_fill(~vm, -1e9).argmax().item())].item()))

        self.lora_tuner.clear_stance()
        orders = []
        for g in chosen:
            if 0 <= g < len(ORDER_VOCABULARY):
                orders.extend(ORDER_VOCABULARY[g].split(";"))
        return orders

    def get_base_orders(self, game: Game) -> List[str]:
        return self._get_lora_orders(game)

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        final_orders = self.get_base_orders(game)
        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=final_orders,
            received_messages=received_messages,
            debug={"mode": "lora"},
        )


class CiceroFullTunerBot(BaseCiceroPressBot):
    """
    Full-tuner Cicero bot for evaluation.

    Uses a CiceroFullTuner (two-pass fp32 LSTM + scoring layers + stance adapter)
    to produce stance-conditioned orders.  Falls back to vanilla Cicero orders if
    the two-pass inference fails (e.g. NaN on pass-1).

    Messaging behaviour is identical to the untuned Cicero press baseline via
    BaseCiceroPressBot.maybe_generate_message.
    """

    _POWERS_ORDER = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

    def __init__(
        self,
        power_name: str,
        cicero_agent: Any,
        full_tuner_wrapper: Any,
        full_tuner: Any,
        default_stance: Optional[Dict[str, float]] = None,
        use_press: bool = False,
    ):
        super().__init__(power_name, cicero_agent)
        self.full_tuner_wrapper = full_tuner_wrapper
        self.full_tuner = full_tuner
        self.use_press = use_press
        opponents = [p for p in self._POWERS_ORDER if p != power_name]
        self.default_stance = default_stance if default_stance is not None else {p: 0.5 for p in opponents}

    def _get_full_tuner_orders(self, game: Game) -> List[str]:
        import torch
        from run_bots_with_stance_training import _make_cicero_batch, POWER_TO_INDEX
        from fairdiplomacy.utils.order_idxs import ORDER_VOCABULARY

        pov = game_from_view_of(game, self.power_name)
        batch = _make_cicero_batch(self.full_tuner_wrapper, pov, self.use_press, self.power_name)
        our_idx = POWER_TO_INDEX[self.power_name]
        device = self.full_tuner._order_feats.device

        self.full_tuner.set_stance(self.default_stance, self._POWERS_ORDER)
        with torch.no_grad():
            inputs = self.full_tuner.run_pass1(self.full_tuner_wrapper, batch, our_idx)
        if inputs is None:
            self.full_tuner.clear_stance()
            return []

        with torch.no_grad():
            logits = self.full_tuner.run_pass2(inputs, batch["x_possible_actions"], our_idx, device)
        self.full_tuner.clear_stance()

        if logits is None:
            return []

        cands = batch["x_possible_actions"]
        is_all = cands.dim() == 4
        cands_p = cands[:, our_idx] if is_all else cands  # [1, S, C]
        _, S, C = logits.shape

        chosen = []
        for s in range(S):
            lg = logits[0, s]
            cs = cands_p[0, s]
            vm = cs >= 0
            if not vm.any():
                break
            chosen.append(int(cs[int(lg.masked_fill(~vm, -1e9).argmax().item())].item()))

        orders = []
        for g in chosen:
            if 0 <= g < len(ORDER_VOCABULARY):
                orders.extend(ORDER_VOCABULARY[g].split(";"))
        return orders

    def get_base_orders(self, game: Game) -> List[str]:
        return self._get_full_tuner_orders(game)

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        final_orders = self.get_base_orders(game)
        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=final_orders,
            received_messages=received_messages,
            debug={"mode": "full_tuner"},
        )


class CiceroGreedyBot(BaseCiceroNoPressBot):
    """
    Greedy Cicero wrapper:
    - take Cicero top action as intent
    - search whether our top action could be strengthened by another power's support
    - generate proposal messages asking for that exact support order
    """

    def choose_orders(self, game: Game, received_messages: List[Dict[str, Any]]) -> PhaseBotResult:
        orders = self.get_base_orders(game)
        requests = _cooperative_requests_from_orders(game, self.power_name, orders)
        greedy_intent = {
            "orders": list(orders),
            "cooperative_requests": requests,
            "contains_external_support_request": any(r["kind"] == "request_external_support" for r in requests),
        }
        return PhaseBotResult(
            power=self.power_name,
            chosen_orders=orders,
            received_messages=received_messages,
            debug={"greedy_intent": greedy_intent},
        )

    def maybe_generate_message(self, game: Game, recipient: Optional[str] = None) -> List[Dict[str, Any]]:
        orders = self.get_base_orders(game)
        requests = _cooperative_requests_from_orders(game, self.power_name, orders)
        messages: List[Dict[str, Any]] = []
        for req in requests:
            if req["kind"] != "request_external_support":
                continue
            if recipient is not None and req["recipient"] != recipient:
                continue
            body = [
                f"My greedy intent is centered on: {req['anchor_order']}",
                f"To maximize value this turn, I want you to play:",
                "PROPOSED ORDERS:",
                req["requested_order"],
            ]
            messages.append(
                {
                    "sender": self.power_name,
                    "recipient": req["recipient"],
                    "message": "\n".join(body),
                }
            )
        return messages
