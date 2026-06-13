"""
No-press head-to-head evaluation framework.

Supported agents (all PyTorch, all run inside Cicero Docker):
  searchbot       -- SearchBotAgent with blueprint.pt
  diplodocus_high -- BQRE1PAgent, Diplodocus high-compute variant
  diplodocus_low  -- BQRE1PAgent, Diplodocus low-compute variant
  cicero_nopress  -- BQRE1PAgent, Cicero RL model without parlai (no-press safe)
  cicero          -- BQRE1PAgent, full Cicero (requires parlai; use for press games only)

NOTE: DipNet (diplomacy_research library) uses TensorFlow 1.13 and is incompatible
with this PyTorch container.  It cannot be loaded here.

Usage (head-to-head SoS matrix entry):
    python -c "
    from run_bots import run_headtohead
    result = run_headtohead('FRANCE', 'cicero_nopress', 'diplodocus_high', n_games=3)
    print(result)
    "

For the full SoS matrix, loop over (focal_kind, opponent_kind) pairs and average
sos_share across n_games.
"""

import json
import logging
import random
from types import SimpleNamespace
from typing import Dict, List, Optional, Any, Tuple

import heyhi
from fairdiplomacy.agents.bqre1p_agent import BQRE1PAgent as PyBQRE1PAgent
from fairdiplomacy.agents.searchbot_agent import SearchBotAgent
from fairdiplomacy.agents.player import Player
from fairdiplomacy.models.consts import POWERS
from fairdiplomacy.pydipcc import Game
from fairdiplomacy.utils.game import game_from_view_of

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Agent config paths (resolved inside Cicero Docker at /diplomacy_cicero)
# ---------------------------------------------------------------------------
_AGENT_CONF_DIR = "/diplomacy_cicero/conf/common/agents"

_CONF = {
    "searchbot":       f"{_AGENT_CONF_DIR}/searchbot.prototxt",
    "diplodocus_high": f"{_AGENT_CONF_DIR}/diplodocus_high.prototxt",
    "diplodocus_low":  f"{_AGENT_CONF_DIR}/diplodocus_low.prototxt",
    "cicero_nopress":  f"{_AGENT_CONF_DIR}/cicero_nopress.prototxt",
    "cicero":          f"{_AGENT_CONF_DIR}/cicero_small.prototxt",  # press games only; requires parlai
}

# Cache so each kind is loaded at most once per process.
_AGENT_CACHE: Dict[str, Any] = {}


def load_agent(kind: str) -> Any:
    """Return a (possibly cached) agent instance for *kind*."""
    kind = kind.lower()
    if kind not in _CONF:
        raise ValueError(f"Unknown agent kind {kind!r}. Choose from: {list(_CONF)}")
    if kind in _AGENT_CACHE:
        return _AGENT_CACHE[kind]

    cfg = heyhi.load_config(_CONF[kind])
    if kind == "searchbot":
        agent = SearchBotAgent(cfg.searchbot)
    else:
        agent = PyBQRE1PAgent(cfg.bqre1p)

    _AGENT_CACHE[kind] = agent
    logger.info("Loaded agent: %s", kind)
    return agent


def load_cicero():
    return load_agent("cicero")


def load_diplodocus_high():
    return load_agent("diplodocus_high")


def load_diplodocus_low():
    return load_agent("diplodocus_low")


def load_cicero_nopress():
    return load_agent("cicero_nopress")


def load_searchbot():
    return load_agent("searchbot")


def make_stance_penalty_bot(
    power_name: str,
    lambda_penalty: float = 2.0,
    top_k_actions: int = 10,
    stance_kwargs=None,
    use_press: bool = False,
):
    """Return a StancePenaltyCicero(Press)Bot for *power_name*."""
    from run_bots_with_stance_training import StancePenaltyCiceroBot, StancePenaltyCiceroPressBot
    agent =  load_agent("cicero")if use_press else load_agent("cicero_nopress")
    cls = StancePenaltyCiceroPressBot if use_press else StancePenaltyCiceroBot
    return cls(
        power_name=power_name,
        cicero_agent=agent,
        lambda_penalty=lambda_penalty,
        top_k_actions=top_k_actions,
        stance_kwargs=stance_kwargs,
    )


def make_static_ally_bot(
    power_name: str,
    ally_power: str = "GERMANY",
    ally_alpha: float = 0.9,
    lambda_penalty: float = 2.0,
    top_k_actions: int = 10,
    use_press: bool = False,
):
    """Return a StaticAllyCicero(Press)Bot: treats one fixed power as a strong ally."""
    from run_bots_with_stance_training import StaticAllyCiceroBot, StaticAllyCiceroPressBot
    agent =  load_agent("cicero")if use_press else load_agent("cicero_nopress")
    cls = StaticAllyCiceroPressBot if use_press else StaticAllyCiceroBot
    return cls(
        power_name=power_name,
        cicero_agent=agent,
        ally_power=ally_power,
        ally_alpha=ally_alpha,
        lambda_penalty=lambda_penalty,
        top_k_actions=top_k_actions,
    )


class RandomBot:
    """Selects uniformly at random from the legal orders at each phase."""

    def __init__(self, power_name: str):
        self.power_name = power_name

    def choose_orders(self, game: Game, received_messages: list) -> SimpleNamespace:
        pov = game_from_view_of(game, self.power_name)
        all_possible = pov.get_all_possible_orders()
        units = pov.get_units().get(self.power_name, [])
        chosen = []
        for unit_str in units:
            # pydipcc unit strings: "A VIE" → loc "VIE", "F STP/SC" → loc "STP/SC"
            loc = unit_str.split(" ", 1)[1] if " " in unit_str else ""
            options = all_possible.get(loc, [])
            if options:
                chosen.append(random.choice(options))
        return SimpleNamespace(chosen_orders=chosen)


# ---------------------------------------------------------------------------
# LSTM LoRA bot
# ---------------------------------------------------------------------------

_DEFAULT_LORA_PATH = (
    "/diplomacy_cicero/fairdiplomacy_external"
    "/out/stance_train/RL_v5_convokit_no_AMR"
    "/fullexp5-press-v5_convokit_no_AMR-lora-ft_lora_lora.pt"
)

# Cache (use_press, lora_path) → (cicero_agent, lora_wrapper, lora_tuner)
_LORA_COMPONENT_CACHE: Dict[Tuple[bool, str], Any] = {}


def _load_lora_components(lora_path: str, use_press: bool):
    """Load and cache Cicero agent + wrapper + LoRA tuner for inference."""
    cache_key = (use_press, lora_path)
    if cache_key in _LORA_COMPONENT_CACHE:
        return _LORA_COMPONENT_CACHE[cache_key]

    from cicero_lora import load_tuner

    kind = "cicero" if use_press else "cicero_nopress"
    cicero_agent = load_agent(kind)
    lora_wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model
    lora_tuner = load_tuner(lora_wrapper, lora_path)
    lora_tuner.eval()
    logger.info("Loaded LSTM LoRA tuner from %s (use_press=%s)", lora_path, use_press)

    _LORA_COMPONENT_CACHE[cache_key] = (cicero_agent, lora_wrapper, lora_tuner)
    return _LORA_COMPONENT_CACHE[cache_key]


def make_lstm_lora_bot(
    power_name: str,
    lora_path: str = _DEFAULT_LORA_PATH,
    use_press: bool = False,
    default_stance: Optional[Dict[str, float]] = None,
    **_,
) -> Any:
    """Return a CiceroLSTMLoRABot for *power_name*, sharing cached model components."""
    from cicero_baseline_bots import CiceroLSTMLoRABot

    cicero_agent, lora_wrapper, lora_tuner = _load_lora_components(lora_path, use_press)
    return CiceroLSTMLoRABot(
        power_name=power_name,
        cicero_agent=cicero_agent,
        lora_wrapper=lora_wrapper,
        lora_tuner=lora_tuner,
        default_stance=default_stance,
        use_press=use_press,
    )


# ---------------------------------------------------------------------------
# LSTM full-tuner bot
# ---------------------------------------------------------------------------

_DEFAULT_FULL_TUNER_PATH = (
    "/diplomacy_cicero/fairdiplomacy_external"
    "/out/stance_train/RL_v5_convokit_no_AMR"
    "/fullexp5-press-v5_convokit_no_AMR-full-ft_full_full_tuner.pt"
)

# Cache (use_press, full_tuner_path) → (cicero_agent, wrapper, full_tuner)
_FULL_TUNER_COMPONENT_CACHE: Dict[Tuple[bool, str], Any] = {}


def _load_full_tuner_components(full_tuner_path: str, use_press: bool):
    """Load and cache Cicero agent + wrapper + CiceroFullTuner for inference."""
    cache_key = (use_press, full_tuner_path)
    if cache_key in _FULL_TUNER_COMPONENT_CACHE:
        return _FULL_TUNER_COMPONENT_CACHE[cache_key]

    from cicero_lora import load_full_tuner

    kind = "cicero" if use_press else "cicero_nopress"
    cicero_agent = load_agent(kind)
    wrapper = cicero_agent.base_strategy_model_rollouts.base_strategy_model
    full_tuner = load_full_tuner(wrapper, full_tuner_path)
    full_tuner.eval()
    logger.info("Loaded LSTM full tuner from %s (use_press=%s)", full_tuner_path, use_press)

    _FULL_TUNER_COMPONENT_CACHE[cache_key] = (cicero_agent, wrapper, full_tuner)
    return _FULL_TUNER_COMPONENT_CACHE[cache_key]


def make_lstm_full_tuner_bot(
    power_name: str,
    full_tuner_path: str = _DEFAULT_FULL_TUNER_PATH,
    use_press: bool = False,
    default_stance: Optional[Dict[str, float]] = None,
    **_,
) -> Any:
    """Return a CiceroFullTunerBot for *power_name*, sharing cached model components."""
    from cicero_baseline_bots import CiceroFullTunerBot

    cicero_agent, wrapper, full_tuner = _load_full_tuner_components(full_tuner_path, use_press)
    return CiceroFullTunerBot(
        power_name=power_name,
        cicero_agent=cicero_agent,
        full_tuner_wrapper=wrapper,
        full_tuner=full_tuner,
        default_stance=default_stance,
        use_press=use_press,
    )


# Bot-wrapper kinds: need per-power instantiation and use choose_orders() interface.
# Callables must accept (power_name, **kwargs) so that run_group_eval can forward
# use_press=True to the stance bots.  RandomBot has no press variant, so its lambda
# silently ignores extra kwargs.
_BOT_MAKERS: Dict[str, Any] = {
    "random":         lambda power, **_: RandomBot(power),
    "stance_penalty": make_stance_penalty_bot,
    "static_ally":    make_static_ally_bot,
    "lstm_lora":      make_lstm_lora_bot,
    "lstm_ft":        make_lstm_full_tuner_bot,
}


def _build_power_to_agent(
    focal_power: str,
    focal_kind: str,
    opponent_kind: str,
) -> Dict[str, Any]:
    """
    Return {power: agent_or_bot} for all 7 powers.
    Raw-agent kinds share a single instance; bot-wrapper kinds get one per power
    since they carry per-power state (stance vector, phase counter, etc.).
    """
    result: Dict[str, Any] = {}
    for p in POWERS:
        kind = focal_kind if p == focal_power else opponent_kind
        if kind in _BOT_MAKERS:
            result[p] = _BOT_MAKERS[kind](p)
        else:
            result[p] = load_agent(kind)
    return result


# ---------------------------------------------------------------------------
# Game simulation
# ---------------------------------------------------------------------------

def _normalize_order(order: str) -> str:
    import re
    return re.sub(r"\s+", " ", order.strip().upper())


def simulate_orders_all_powers(
    game: Game,
    power_to_agent: Dict[str, Any],
) -> Dict[str, List[str]]:
    """
    Get orders from each power's assigned agent or bot wrapper.
    Bot wrappers (have a choose_orders method) are called directly;
    raw agents go through Player.get_orders.
    *power_to_agent* must cover all 7 powers.
    """
    chosen: Dict[str, List[str]] = {}
    for power in POWERS:
        agent_or_bot = power_to_agent[power]
        if hasattr(agent_or_bot, "choose_orders"):
            result = agent_or_bot.choose_orders(game, [])
            chosen[power] = [_normalize_order(o) for o in result.chosen_orders]
        else:
            pov = game_from_view_of(game, power)
            player = Player(agent_or_bot, power)
            chosen[power] = [_normalize_order(o) for o in player.get_orders(pov)]
    return chosen


def compute_sos_share(centers: Dict[str, List[str]], power: str) -> float:
    """
    Sum-of-Squares share: SC_power^2 / sum_j(SC_j^2).
    Returns 0 if no centers exist (game ended with solo).
    """
    my_count = len(centers.get(power, []))
    total = sum(len(v) ** 2 for v in centers.values())
    if total == 0:
        return 0.0
    return float(my_count ** 2) / float(total)


def run_nopress_game(
    power_to_agent: Dict[str, Any],
    max_phases: int = 40,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run a single no-press Diplomacy game with agents assigned per power.

    Returns a dict with:
      - "centers": {power: [sc, ...]} at game end
      - "sos":     {power: float} SoS share for each power
      - "phases":  int, number of phases played
      - "winner":  str or None (power with 18+ SC, else None)
      - "game_json": full game JSON string
    """
    game = Game()
    game.set_metadata("phase_minutes", "0")  # no time limit for offline play

    phase_count = 0
    for _ in range(max_phases):
        phase = game.get_current_phase()
        if phase == "COMPLETED":
            break
        if verbose:
            logger.info("[Phase] %s", phase)

        orders = simulate_orders_all_powers(game, power_to_agent)
        for power, power_orders in orders.items():
            game.set_orders(power, power_orders)
        game.process()
        phase_count += 1

    state = game.get_state()
    centers = state.get("centers", {})

    winner = None
    for power, scs in centers.items():
        if len(scs) >= 18:
            winner = power
            break

    sos = {p: compute_sos_share(centers, p) for p in POWERS}

    return {
        "centers": {p: list(v) for p, v in centers.items()},
        "sos": sos,
        "phases": phase_count,
        "winner": winner,
        "game_json": game.to_json(),
    }


def _run_press_messaging_phase(
    game: Game,
    power_to_agent: Dict[str, Any],
    players: Dict[str, Any],
    phase_minutes: int = 5,
    max_msg_per_phase: int = 60,
    verbose: bool = False,
) -> int:
    """
    Simulate the messaging window for one movement phase.

    Runs a while loop with a 30-second simulated clock tick.  Each tick every
    press-capable agent gets one chance to speak:
      - Bots with maybe_generate_message: called directly (intent-conditioned).
      - Raw press agents (cicero): called via player.generate_message.
    Stops when a full tick produces no messages, the simulated clock passes
    phase_minutes, or max_msg_per_phase messages have been sent.

    Returns the total number of messages generated.
    """
    from fairdiplomacy.utils.typedefs import Timestamp

    TICK_S       = 30.0
    phase_end_s  = phase_minutes * 60.0
    sim_clock_s  = 0.0
    total_msgs   = 0

    while sim_clock_s < phase_end_s and total_msgs < max_msg_per_phase:
        spoke_this_tick = False

        for power, agent in power_to_agent.items():
            pov = game_from_view_of(game, power)
            try:
                if hasattr(agent, "maybe_generate_message"):
                    msgs = agent.maybe_generate_message(pov)
                elif power in players:
                    msg = players[power].generate_message(
                        game=pov,
                        timestamp=Timestamp.from_seconds(sim_clock_s),
                        pseudo_orders=None,
                    )
                    msgs = [msg] if msg else []
                else:
                    continue

                for m in (msgs or []):
                    game.add_message(
                        m["sender"], m["recipient"], m["message"],
                        time_sent=Timestamp.from_seconds(sim_clock_s),
                        increment_on_collision=True,
                    )
                    total_msgs      += 1
                    spoke_this_tick  = True
                    if verbose:
                        logger.info("  [press t=%ds] %s→%s: %s",
                                    int(sim_clock_s), m["sender"], m["recipient"],
                                    m["message"][:60].replace("\n", " "))
            except Exception:
                pass

        if not spoke_this_tick:
            break   # all agents silent — no need to keep ticking

        sim_clock_s += TICK_S

    return total_msgs


def run_press_game(
    power_to_agent: Dict[str, Any],
    max_phases: int = 40,
    phase_minutes: int = 5,
    max_msg_per_phase: int = 60,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run a single full-press Diplomacy game with a timed messaging window.

    Each movement phase runs a simulated *phase_minutes*-minute clock
    (30-second ticks) during which press-capable agents exchange messages.
    Stance press bots condition their messages on their stance-selected intent.
    Raw press agents (cicero) use plain Cicero messaging.

    Returns the same dict as run_nopress_game.
    """
    game = Game(is_full_press=True)
    game.set_metadata("phase_minutes", str(phase_minutes))

    # Pre-build Player wrappers for raw agents (no choose_orders — e.g. cicero)
    players = {p: Player(agent, p) for p, agent in power_to_agent.items()
               if not hasattr(agent, "choose_orders")}

    phase_count = 0
    for _ in range(max_phases):
        phase = game.get_current_phase()
        if phase == "COMPLETED":
            break
        if verbose:
            logger.info("[Phase] %s", phase)

        if phase.endswith("M"):
            n_msgs = _run_press_messaging_phase(
                game, power_to_agent, players,
                phase_minutes=phase_minutes,
                max_msg_per_phase=max_msg_per_phase,
                verbose=verbose,
            )
            if verbose:
                logger.info("  [press] %d messages this phase", n_msgs)

        orders = simulate_orders_all_powers(game, power_to_agent)
        for power, power_orders in orders.items():
            game.set_orders(power, power_orders)
        game.process()
        phase_count += 1

    state = game.get_state()
    centers = state.get("centers", {})

    winner = None
    for power, scs in centers.items():
        if len(scs) >= 18:
            winner = power
            break

    sos = {p: compute_sos_share(centers, p) for p in POWERS}

    return {
        "centers": {p: list(v) for p, v in centers.items()},
        "sos": sos,
        "phases": phase_count,
        "winner": winner,
        "game_json": game.to_json(),
    }


def run_headtohead(
    focal_power: str,
    focal_kind: str,
    opponent_kind: str,
    n_games: int = 10,
    max_phases: int = 40,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run *n_games* of no-press Diplomacy where *focal_power* uses *focal_kind*
    and all other 6 powers use *opponent_kind*.

    Returns aggregated stats:
      - "mean_sos":    mean SoS share for focal_power across games
      - "mean_centers": mean final SC count for focal_power
      - "win_rate":    fraction of games where focal_power won (18+ SC)
      - "games":       list of per-game result dicts (centers, sos, phases, winner)
    """
    results = []
    for i in range(n_games):
        power_to_agent = _build_power_to_agent(focal_power, focal_kind, opponent_kind)
        logger.info(
            "[Game %d/%d] focal=%s(%s) vs %s",
            i + 1, n_games, focal_power, focal_kind, opponent_kind,
        )
        result = run_nopress_game(power_to_agent, max_phases=max_phases, verbose=verbose)
        results.append({
            "centers": result["centers"],
            "sos":     result["sos"],
            "phases":  result["phases"],
            "winner":  result["winner"],
        })

    focal_sos     = [r["sos"].get(focal_power, 0.0) for r in results]
    focal_centers = [len(r["centers"].get(focal_power, [])) for r in results]
    wins          = [1 if r["winner"] == focal_power else 0 for r in results]

    return {
        "focal_power":   focal_power,
        "focal_kind":    focal_kind,
        "opponent_kind": opponent_kind,
        "n_games":       n_games,
        "mean_sos":      sum(focal_sos) / n_games,
        "mean_centers":  sum(focal_centers) / n_games,
        "win_rate":      sum(wins) / n_games,
        "games":         results,
    }


# ---------------------------------------------------------------------------
# SoS matrix runner
# ---------------------------------------------------------------------------

def run_sos_matrix(
    agent_kinds: List[str],
    focal_kind: str,
    focal_power: str = "FRANCE",
    n_games_per_pair: int = 10,
    max_phases: int = 40,
    output_path: Optional[str] = None,
    intermediate_output_dir: Optional[str] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Run a full head-to-head SoS matrix.

    *agent_kinds*: list of agent names (rows & columns of the matrix).
    The diagonal entry is self-play (focal uses same kind as opponents).

    Entry [r][c] = mean SoS share when focal_power uses r against 6 copies of c.

    If *output_path* is given, saves the result as JSON.
    If *intermediate_output_dir* is given, saves each matchup result as a separate JSON
    in that directory (useful for checkpointing if GPU runs out of memory).
    """
    import os
    matrix: Dict[str, Dict[str, float]] = {r: {} for r in agent_kinds}
    if focal_kind not in matrix:
        matrix[focal_kind] = {}

    if intermediate_output_dir:
        os.makedirs(intermediate_output_dir, exist_ok=True)

    for opponent_kind in agent_kinds:
        if focal_kind == opponent_kind:
            matrix[focal_kind][opponent_kind] = None
            logger.info("=== %s vs %s — skipped (same type) ===", focal_kind, opponent_kind)
            continue
        logger.info(
            "=== %s (focal) vs %s (opponents) ===", focal_kind, opponent_kind
        )
        result = run_headtohead(
            focal_power=focal_power,
            focal_kind=focal_kind,
            opponent_kind=opponent_kind,
            n_games=n_games_per_pair,
            max_phases=max_phases,
            verbose=verbose,
        )
        matrix[focal_kind][opponent_kind] = result["mean_sos"]
        logger.info(
            "  mean SoS = %.4f  (centers=%.1f, wins=%d/%d)",
            result["mean_sos"],
            result["mean_centers"],
            int(result["win_rate"] * n_games_per_pair),
            n_games_per_pair,
        )

        # Save intermediate result for this matchup
        if intermediate_output_dir:
            matchup_result = {
                "focal_power": focal_power,
                "focal_kind": focal_kind,
                "opponent_kind": opponent_kind,
                "mean_sos": result["mean_sos"],
                "mean_centers": result["mean_centers"],
                "win_rate": result["win_rate"],
                "full_result": result,
            }
            matchup_path = os.path.join(
                intermediate_output_dir,
                f"{focal_kind}_vs_{opponent_kind}.json"
            )
            with open(matchup_path, "w") as f:
                json.dump(matchup_result, f, indent=2)
            logger.info("  Intermediate result saved to %s", matchup_path)

    output = {"focal_power": focal_power, "matrix": matrix}
    if output_path:
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Matrix saved to %s", output_path)

    return output


# ---------------------------------------------------------------------------
# Population groups
# ---------------------------------------------------------------------------
GROUPS_NOPRESS: Dict[str, List[str]] = {
    "weak": ["random"],
    "med":  ["searchbot", "diplodocus_high"],
    "str":  ["cicero_nopress"],
}

GROUPS_PRESS: Dict[str, List[str]] = {
    "str":  ["cicero"],   # full press Cicero
}

# Backwards-compatible alias
GROUPS = GROUPS_NOPRESS


def _assign_opponents(
    focal_power: str,
    group_kinds: List[str],
) -> Dict[str, str]:
    """
    Distribute the 6 opponent power slots evenly across group_kinds by cycling.
    E.g. med = [searchbot, diplodocus_high] → alternating 3 each.
    """
    opponents = [p for p in POWERS if p != focal_power]
    return {opp: group_kinds[i % len(group_kinds)] for i, opp in enumerate(opponents)}


def run_group_eval(
    focal_kind: str,
    focal_power: str = "FRANCE",
    n_games_per_group: int = 5,
    max_phases: int = 40,
    output_path: Optional[str] = None,
    intermediate_output_dir: Optional[str] = None,
    verbose: bool = False,
    use_press: bool = False,
    phase_minutes: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate *focal_kind* against each population group.

    For each group the 6 opponent slots are filled by cycling through the
    group's member kinds (e.g. med={searchbot,diplodocus_high} → 3 each).
    Fresh bot instances are created per game so stance state resets.

    use_press=True: uses GROUPS_PRESS (strong group = cicero) and runs a
    full-press game with a simulated *phase_minutes*-minute messaging window.
    use_press=False (default): uses GROUPS_NOPRESS (strong group = cicero_nopress)
    and runs a standard no-press game.

    Returns:
      {group_name: {"mean_sos": float, "mean_centers": float,
                    "win_rate": float, "group_kinds": [...], "games": [...]}}
    """
    import os
    if intermediate_output_dir:
        os.makedirs(intermediate_output_dir, exist_ok=True)

    groups = GROUPS_PRESS if use_press else GROUPS_NOPRESS

    all_results: Dict[str, Any] = {}

    for group_name, group_kinds in groups.items():
        # Resume: if the whole group is already done, load and skip.
        if intermediate_output_dir:
            group_path = os.path.join(intermediate_output_dir, f"{focal_kind}_vs_{group_name}_press{use_press}.json")
            if os.path.exists(group_path):
                with open(group_path) as _f:
                    _cached = json.load(_f)
                all_results[group_name] = {k: v for k, v in _cached.items()
                                           if k not in ("focal_kind", "focal_power")}
                logger.info("=== [skip] %s vs group:%s — loaded from %s ===",
                            focal_kind, group_name, group_path)
                continue

        logger.info("=== %s vs group:%s %s [%s] ===",
                    focal_kind, group_name, group_kinds, "press" if use_press else "nopress")
        opp_assignment = _assign_opponents(focal_power, group_kinds)

        game_results = []
        for i in range(n_games_per_group):
            # Resume: if this individual game is already done, load and skip.
            game_path = None
            if intermediate_output_dir:
                game_path = os.path.join(
                    intermediate_output_dir,
                    f"{focal_kind}_vs_{group_name}_game_{i}.json",
                )
                if os.path.exists(game_path):
                    with open(game_path) as _f:
                        _gr = json.load(_f)
                    game_results.append(_gr)
                    logger.info(
                        "  [%s game %d/%d] loaded cached — SoS=%.4f  centers=%d",
                        group_name, i + 1, n_games_per_group,
                        _gr["sos"].get(focal_power, 0.0),
                        len(_gr["centers"].get(focal_power, [])),
                    )
                    continue

            # Build fresh per-power agents for this game
            power_to_agent: Dict[str, Any] = {}
            for p in POWERS:
                kind = focal_kind if p == focal_power else opp_assignment[p]
                if kind in _BOT_MAKERS:
                    power_to_agent[p] = _BOT_MAKERS[kind](p, use_press=use_press)
                else:
                    power_to_agent[p] = load_agent(kind)

            if use_press:
                result = run_press_game(power_to_agent, max_phases=max_phases,
                                        phase_minutes=phase_minutes, verbose=verbose)
            else:
                result = run_nopress_game(power_to_agent, max_phases=max_phases, verbose=verbose)

            game_result = {
                "centers": result["centers"],
                "sos":     result["sos"],
                "phases":  result["phases"],
                "winner":  result["winner"],
            }
            game_results.append(game_result)

            # Save this game immediately so a preemption doesn't lose it.
            if game_path:
                with open(game_path, "w") as _f:
                    json.dump(game_result, _f, indent=2)

            logger.info(
                "  [%s game %d/%d] SoS=%.4f  centers=%d",
                group_name, i + 1, n_games_per_group,
                result["sos"].get(focal_power, 0.0),
                len(result["centers"].get(focal_power, [])),
            )

        focal_sos     = [r["sos"].get(focal_power, 0.0) for r in game_results]
        focal_centers = [len(r["centers"].get(focal_power, [])) for r in game_results]
        wins          = [1 if r["winner"] == focal_power else 0 for r in game_results]

        group_summary = {
            "group_kinds":   group_kinds,
            "opp_assignment": opp_assignment,
            "n_games":       n_games_per_group,
            "mean_sos":      sum(focal_sos)     / n_games_per_group,
            "mean_centers":  sum(focal_centers) / n_games_per_group,
            "win_rate":      sum(wins)          / n_games_per_group,
            "games":         game_results,
        }
        all_results[group_name] = group_summary
        logger.info(
            "  → mean SoS=%.4f  centers=%.1f  wins=%d/%d",
            group_summary["mean_sos"], group_summary["mean_centers"],
            sum(wins), n_games_per_group,
        )

        if intermediate_output_dir:
            with open(group_path, "w") as _f:
                json.dump({"focal_kind": focal_kind, "focal_power": focal_power, **group_summary}, _f, indent=2)

    output = {"focal_kind": focal_kind, "focal_power": focal_power, "groups": all_results}
    if output_path:
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info("Group eval saved to %s", output_path)

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse, os

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="No-press Diplomacy evaluation")
    parser.add_argument("--run-type", choices=["h2h", "group"], default="h2h",
                        help="h2h: full pairwise SoS matrix; group: focal vs weak/med/str populations")
    parser.add_argument("--focal", default="stance_penalty",
                        help="Focal agent kind (used by --run-type group)")
    parser.add_argument("--focal-power", default="FRANCE")
    parser.add_argument("--n-games", type=int, default=3,
                        help="Games per pair (h2h) or per group (group)")
    parser.add_argument("--max-phases", type=int, default=15)
    parser.add_argument("--output", default=None,
                        help="Path to save JSON result")
    parser.add_argument("--intermediate-dir", default=None,
                        help="Directory for per-matchup intermediate JSONs")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--press", action="store_true",
                        help="Press mode: strong group uses cicero (press); runs full-press game with messaging")
    parser.add_argument("--phase-minutes", type=int, default=5,
                        help="Messaging rounds per movement phase (only used with --press)")
    args = parser.parse_args()

    OUT_BASE = "/diplomacy_cicero/fairdiplomacy_external/out"

    if args.run_type == "h2h":
        AGENTS = ["random", "searchbot", "diplodocus_high", "cicero_nopress",
                  "static_ally", "stance_penalty"]
        out = args.output or os.path.join(OUT_BASE, "sos_matrix.json")
        idir = args.intermediate_dir or os.path.join(OUT_BASE, "sos_matrix_intermediate")

        result = run_sos_matrix(
            agent_kinds=AGENTS,
            focal_kind=args.focal,
            focal_power=args.focal_power,
            n_games_per_pair=args.n_games,
            max_phases=args.max_phases,
            output_path=out,
            intermediate_output_dir=idir,
            verbose=args.verbose,
        )

        print("\n=== SoS Results ===")
        header = f"{'focal':>18}" + "".join(f"{c:>18}" for c in AGENTS)
        print(header)
        fk = args.focal
        fk_row = result["matrix"].get(fk, {})
        row = f"{fk:>18}"
        for c in AGENTS:
            val = fk_row.get(c)
            row += f"{'---':>18}" if val is None else f"{val:>18.4f}"
        print(row)

    else:  # group
        out = args.output or os.path.join(OUT_BASE, f"group_eval_{args.focal}.json")
        idir = args.intermediate_dir or os.path.join(OUT_BASE, f"group_eval_{args.focal}_intermediate")

        result = run_group_eval(
            focal_kind=args.focal,
            focal_power=args.focal_power,
            n_games_per_group=args.n_games,
            max_phases=args.max_phases,
            output_path=out,
            intermediate_output_dir=idir,
            verbose=args.verbose,
            use_press=args.press,
            phase_minutes=args.phase_minutes,
        )

        print(f"\n=== Group Eval: {args.focal} as {args.focal_power} ===")
        print(f"{'group':>10}  {'mean_sos':>10}  {'mean_centers':>14}  {'win_rate':>10}  opponents")
        for gname, gs in result["groups"].items():
            kinds_str = "+".join(gs["group_kinds"])
            print(f"{gname:>10}  {gs['mean_sos']:>10.4f}  {gs['mean_centers']:>14.1f}"
                  f"  {gs['win_rate']:>10.3f}  {kinds_str}")
