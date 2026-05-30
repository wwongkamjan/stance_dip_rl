"""
llm_game_utils.py

Shared utilities for the LLM baseline:
  - alpha_to_language  : translate α ∈ (0,1) to natural language
  - game_state_to_text : pydipcc.Game → natural-language string for LLM prompts
  - write_json_atomic  : safe IPC file write
  - poll_for_file      : blocking poll with timeout
  - compute_d1_proxy   : fast stance-action alignment gap (no rollout)

Used by both run_cicero_side.py (inside apptainer) and run_llm_agent.py (outside).
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

POWERS: List[str] = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

# α threshold → natural-language label (checked top-to-bottom)
_ALPHA_LABELS: List[Tuple[float, str]] = [
    (0.80, "close ally"),
    (0.65, "ally"),
    (0.45, "neutral"),
    (0.30, "wary"),
    (0.15, "hostile"),
    (0.00, "enemy"),
]


def alpha_to_language(alpha: float) -> str:
    for threshold, label in _ALPHA_LABELS:
        if alpha >= threshold:
            return label
    return "enemy"


def game_state_to_text(
    game,
    llm_power: str,
    stance_vector: Dict[str, float],
) -> str:
    """
    Converts pydipcc.Game to a compact natural-language string.
    Does NOT include legal_orders to save LLM tokens.

    Args:
        game:          pydipcc.Game object
        llm_power:     the power the LLM is playing
        stance_vector: {opponent_power: alpha} for llm_power's relationships
    """
    state = game.get_state()
    units: Dict[str, List[str]] = state.get("units", {})
    centers: Dict[str, List[str]] = state.get("centers", {})
    phase: str = game.get_current_phase()

    lines: List[str] = [f"Phase: {phase}", ""]

    # Supply center summary
    sc_parts = []
    for p in POWERS:
        n = len(centers.get(p, []))
        tag = " (YOU)" if p == llm_power else ""
        sc_parts.append(f"{p}{tag}: {n}")
    lines.append("Supply centers — " + ", ".join(sc_parts))
    lines.append("")

    # Units per power
    lines.append("Units on the board:")
    for p in POWERS:
        p_units = units.get(p, [])
        tag = " (YOU)" if p == llm_power else ""
        unit_str = ", ".join(p_units) if p_units else "none"
        lines.append(f"  {p}{tag}: {unit_str}")
    lines.append("")

    # Stance targets
    if stance_vector:
        lines.append(f"Your stance targets as {llm_power}:")
        for opp in POWERS:
            if opp == llm_power:
                continue
            alpha = stance_vector.get(opp, 0.5)
            label = alpha_to_language(alpha)
            lines.append(f'  {opp}: {alpha:.2f} → "{label}"')

    return "\n".join(lines)


def write_json_atomic(path: str, data: dict) -> None:
    """Write JSON via a temp file then atomic rename to avoid partial reads."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def poll_for_file(path: str, timeout: float, interval: float = 0.5) -> bool:
    """Busy-wait until `path` exists. Returns True if found within timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return True
        time.sleep(interval)
    return False


def compute_d1_proxy(
    orders: List[str],
    stance_vector: Dict[str, float],
    game,
    our_power: str,
) -> float:
    """
    Fast stance-action alignment gap (no rollout needed).

    For each order toward opponent j:
      signal_j = (α_j - 0.5) * 2   ∈ [-1, 1]
      attacking an ally (signal > 0): penalty += signal
      supporting an enemy (signal < 0): penalty += |signal|

    Returns sum of penalty terms (lower = better aligned).
    """
    from run_bots_with_stance_training import classify_order  # available inside container

    total = 0.0
    for order in orders:
        for opp in POWERS:
            if opp == our_power:
                continue
            alpha = stance_vector.get(opp, 0.5)
            signal = (alpha - 0.5) * 2.0
            try:
                otype = classify_order(order, our_power, opp, game)
            except Exception:
                continue
            if otype == "attack":
                total += max(0.0, signal)
            elif otype == "support":
                total += max(0.0, -signal)
    return total
