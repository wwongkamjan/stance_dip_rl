#!/usr/bin/env python3
"""
eval_llm_models.py — Offline LLM evaluation on historical Diplomacy games.

Runs OUTSIDE the apptainer container. No Cicero / PyTorch dependency.

For each movement phase where human stance annotations (stance_history 1-5) exist,
calls an LLM via OpenRouter to:
  1. Predict alpha_next (stance targets for next phase)  — LLM mu^hi analogue
  2. Select final orders                                 — LLM mu^lo analogue

Metrics per row:
  llm_agrees_human  : 1 if LLM order set == human order set (exact match)
  stance_mae        : mean |llm_alpha - human_alpha| across opponents
  stance_parsed     : 1 if a stance JSON was successfully parsed from the response

Usage:
    export OPENROUTER_API_KEY=sk-or-...
    python fairdiplomacy_external/eval_llm_models.py \
        --game_dir /path/to/old_games \
        --split test \
        --model openai/gpt-4o \
        --mode zero_shot \
        --log_csv /path/to/llm_eval_gpt4o.csv

OpenRouter model ids (examples):
    openai/gpt-4o
    openai/gpt-4-turbo
    anthropic/claude-opus-4
    anthropic/claude-sonnet-4-5
    meta-llama/llama-3.1-8b-instruct
    mistralai/mistral-7b-instruct
    google/gemini-pro-1.5
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import math
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("eval_llm")

POWERS = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

EVAL_MODELS = [
    "google/gemini-3.1-pro-preview",
    "anthropic/claude-sonnet-4.6",
    "openai/gpt-5.4",
]

CSV_FIELDS = [
    "game_id", "phase", "power",
    "human_orders", "llm_orders",
    "llm_agrees_human",
    "stance_human", "stance_llm",
    "stance_mae", "stance_parsed",
    "model", "mode",
]


# ---------------------------------------------------------------------------
# Stance helpers
# ---------------------------------------------------------------------------

def stance_to_alpha(v: int) -> float:
    """Convert integer 1-5 annotation to [0, 1]."""
    return (v - 1) / 4.0


def alpha_to_language(alpha: float) -> str:
    for threshold, label in [
        (0.80, "close ally"), (0.65, "ally"), (0.45, "neutral"),
        (0.30, "wary"), (0.15, "hostile"), (0.00, "enemy"),
    ]:
        if alpha >= threshold:
            return label
    return "enemy"


_STANCE_GUIDE = """
Stance interpretation guide:
  >= 0.80  close ally  — support them, never attack
  0.65-0.79  ally      — generally cooperative
  0.45-0.64  neutral   — self-interested, opportunistic
  0.30-0.44  wary      — avoid cooperation
  0.15-0.29  hostile   — compete aggressively
  < 0.15  enemy        — attack when possible
"""

_SYSTEM_TMPL = (
    "You are playing the board game Diplomacy as {power}. "
    "Your goal is to expand your supply centers and eventually control 18. "
    "You must issue orders that respect your current stance targets while playing strategically. "
    "Stance is a number from 0 (enemy) to 1 (close ally) describing your relationship with each power."
)


# ---------------------------------------------------------------------------
# Board text builder (from game JSON — no Cicero needed)
# ---------------------------------------------------------------------------

def build_board_text(g: Dict, ph: str) -> str:
    """Build a human-readable board description for phase ph from game JSON."""
    state = g.get("state_history", {}).get(ph, {})
    order_history = g.get("order_history", {})
    phases = list(g.get("state_history", {}).keys())

    # Previous phase orders for context
    prev_orders_text = ""
    ph_idx = phases.index(ph) if ph in phases else -1
    if ph_idx > 0:
        prev_ph = phases[ph_idx - 1]
        prev_orders = order_history.get(prev_ph, {})
        if prev_orders:
            lines = [f"  {pw}: {', '.join(ords)}"
                     for pw, ords in sorted(prev_orders.items()) if ords]
            if lines:
                prev_orders_text = f"\nPrevious phase ({prev_ph}) orders:\n" + "\n".join(lines)

    units = state.get("units", {})
    units_lines = [
        f"  {pw}: {', '.join(units[pw])}"
        for pw in POWERS if units.get(pw)
    ]

    centers = state.get("centers", {})
    center_lines = [
        f"  {pw}: {len(centers[pw])} SC — {', '.join(sorted(centers[pw]))}"
        for pw in POWERS if centers.get(pw)
    ]

    parts = [f"=== Phase: {ph} ==="]
    if units_lines:
        parts.append("Units:\n" + "\n".join(units_lines))
    if center_lines:
        parts.append("Supply centers:\n" + "\n".join(center_lines))
    if prev_orders_text:
        parts.append(prev_orders_text)

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

def _fmt_stance_block(label: str, stance: Dict[str, float]) -> str:
    lines = [f"{label}:"]
    for opp in sorted(stance):
        a = stance[opp]
        lines.append(f'  {opp}: {a:.2f} -> "{alpha_to_language(a)}"')
    return "\n".join(lines)


def _stance_output_fmt(power: str) -> str:
    others = [p for p in POWERS if p != power]
    return json.dumps({p: 0.5 for p in others}, separators=(", ", ": "))


def build_prompt_zero_shot(
    power: str,
    board_text: str,
    observed_stance: Dict[str, float],
) -> Tuple[str, str]:
    system = _SYSTEM_TMPL.format(power=power)
    user = (
        f"{board_text}\n\n"
        f"{_STANCE_GUIDE}\n"
        f"{_fmt_stance_block('Your current stance toward each power', observed_stance)}\n\n"
        "STEP 1 — Update your stance targets for next phase.\n"
        f"Output a JSON object with keys for each opponent, values in [0,1], e.g.:\n"
        f"{_stance_output_fmt(power)}\n\n"
        "STEP 2 — Select orders for this phase.\n"
        'Output a JSON array of order strings, e.g.: ["A PAR - BUR", "F BRE - MAO"]\n\n'
        "Output STEP 1 first, then STEP 2, nothing else."
    )
    return system, user


def build_prompt_chain_of_thought(
    power: str,
    board_text: str,
    observed_stance: Dict[str, float],
) -> Tuple[str, str]:
    system = _SYSTEM_TMPL.format(power=power)
    user = (
        f"{board_text}\n\n"
        f"{_STANCE_GUIDE}\n"
        f"{_fmt_stance_block('Your current stance toward each power', observed_stance)}\n\n"
        "Think step by step:\n"
        "1. How has the game evolved — who is threatening you, who could be an ally?\n"
        "2. Should you adjust any stance targets up or down? Why?\n"
        "3. Which orders best advance your position while matching your updated stances?\n\n"
        "After reasoning, output on the final two lines:\n"
        f"STANCE: {{JSON object, e.g. {_stance_output_fmt(power)}}}\n"
        'ORDERS: ["A PAR - BUR", "F BRE - MAO"]\n'
    )
    return system, user


# ---------------------------------------------------------------------------
# Response parsers
# ---------------------------------------------------------------------------

def parse_stance(text: str, power: str) -> Optional[Dict[str, float]]:
    """Extract stance dict from LLM response. Returns {opponent: alpha} or None."""
    # STANCE: {...} tag first (chain_of_thought)
    tagged = re.search(r"STANCE\s*:\s*(\{[^{}]*\})", text, re.IGNORECASE)
    if tagged:
        try:
            val = json.loads(tagged.group(1))
            if isinstance(val, dict):
                return {k: float(v) for k, v in val.items()
                        if k != power and isinstance(v, (int, float))}
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: first {...} block where all values are floats in [0, 1]
    for m in re.finditer(r"\{([^{}]*)\}", text, re.DOTALL):
        try:
            val = json.loads("{" + m.group(1) + "}")
            if isinstance(val, dict) and val:
                floats = {k: float(v) for k, v in val.items()}
                if all(0.0 <= v <= 1.0 for v in floats.values()):
                    return {k: v for k, v in floats.items() if k != power}
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def parse_orders_zero_shot(text: str) -> Optional[List[str]]:
    """Extract a JSON array of orders from anywhere in the response."""
    try:
        val = json.loads(text)
        if isinstance(val, list):
            return [str(o).strip() for o in val]
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[([^\[\]]*)\]", text, re.DOTALL)
    if match:
        try:
            val = json.loads(f"[{match.group(1)}]")
            if isinstance(val, list):
                return [str(o).strip() for o in val]
        except json.JSONDecodeError:
            pass
    return None


def parse_orders_cot(text: str) -> Optional[List[str]]:
    """Extract orders from chain-of-thought response (ORDERS: tag or last [...])."""
    tagged = re.search(r"ORDERS\s*:\s*(\[[^\[\]]*\])", text, re.IGNORECASE)
    if tagged:
        try:
            val = json.loads(tagged.group(1))
            if isinstance(val, list):
                return [str(o).strip() for o in val]
        except json.JSONDecodeError:
            pass
    # Last [...] block — reasoning comes before the answer
    for m in reversed(list(re.finditer(r"\[([^\[\]]*)\]", text, re.DOTALL))):
        try:
            val = json.loads(f"[{m.group(1)}]")
            if isinstance(val, list) and val:
                return [str(o).strip() for o in val]
        except json.JSONDecodeError:
            continue
    return None


def parse_response(
    text: str,
    mode: str,
    power: str,
) -> Tuple[Optional[Dict[str, float]], Optional[List[str]]]:
    stance = parse_stance(text, power)
    orders = parse_orders_cot(text) if mode == "chain_of_thought" else parse_orders_zero_shot(text)
    return stance, orders


# ---------------------------------------------------------------------------
# OpenRouter API call
# ---------------------------------------------------------------------------

def call_openrouter(
    model: str,
    system: str,
    user: str,
    api_key: str,
    temperature: float = 0.3,
) -> str:
    import openai  # type: ignore
    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={"X-Title": "eval_llm_diplomacy"},
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=temperature,
        max_tokens=600,
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Game file helpers (mirrors eval_sl_models.py)
# ---------------------------------------------------------------------------

def _game_sort_key(path: str) -> str:
    return os.path.basename(path)


def load_game_paths(game_dir: str, split: str, n_games: Optional[int]) -> List[str]:
    split_file = os.path.join(game_dir, f"{split}.txt")
    if os.path.exists(split_file):
        with open(split_file) as f:
            ids = [l.strip() for l in f if l.strip()]
        paths = [
            os.path.join(game_dir, gid)
            for gid in ids
            if os.path.exists(os.path.join(game_dir, gid))
        ]
    else:
        paths = sorted(glob.glob(os.path.join(game_dir, "*.json")), key=_game_sort_key)
    if n_games:
        paths = paths[:n_games]
    logger.info("Loaded %d game paths (%s split)", len(paths), split)
    return paths


# ---------------------------------------------------------------------------
# Main eval loop
# ---------------------------------------------------------------------------

def _csv_path(base_csv: str, model: str, mode: str) -> str:
    """Derive a per-model/mode CSV path, e.g. eval.csv → eval_gpt-5.4_zero_shot.csv."""
    root, ext = os.path.splitext(base_csv)
    model_slug = model.replace("/", "_")
    return f"{root}_{model_slug}_{mode}{ext}"


def eval_llm(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        logger.error("No API key. Pass --api-key or set OPENROUTER_API_KEY env var.")
        sys.exit(1)

    game_paths = load_game_paths(args.game_dir, args.split, args.n_games)
    os.makedirs(os.path.dirname(os.path.abspath(args.log_csv)), exist_ok=True)

    for model in args.model:
        for mode in args.mode:
            log_csv = _csv_path(args.log_csv, model, mode)
            logger.info("=== model=%s mode=%s  →  %s ===", model, mode, log_csv)
            totals: Dict = {"llm_human": 0, "stance_mae_sum": 0.0, "stance_parsed": 0, "n": 0}

            with open(log_csv, "w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                writer.writeheader()

                for path in game_paths:
                    with open(path) as f:
                        g = json.load(f)
                    game_id = os.path.basename(path)

                    sh             = g.get("stance_history", {})
                    order_history  = g.get("order_history", {})
                    is_bot         = g.get("is_bot", {})
                    human_powers   = {p for p, bots in is_bot.items() if not bots.get(p, True)}
                    phases_ordered = list(g.get("state_history", {}).keys())

                    for ph in phases_ordered:
                        if not ph.endswith("M") or ph not in sh:
                            continue

                        orders_by_power = order_history.get(ph, {})
                        board_text = build_board_text(g, ph)

                        for power in human_powers:
                            stance_raw = sh.get(ph, {}).get(power)
                            if stance_raw is None:
                                continue
                            human_orders = orders_by_power.get(power, [])
                            if not human_orders:
                                continue

                            # Ground truth stance (1-5 -> [0, 1])
                            human_stance = {opp: stance_to_alpha(v) for opp, v in stance_raw.items()}

                            # Build prompt
                            if mode == "chain_of_thought":
                                system, user = build_prompt_chain_of_thought(power, board_text, human_stance)
                            else:
                                system, user = build_prompt_zero_shot(power, board_text, human_stance)

                            # Call LLM with retries
                            raw_response: Optional[str] = None
                            llm_stance:   Optional[Dict[str, float]] = None
                            llm_orders:   Optional[List[str]] = None

                            for attempt in range(1, args.max_retries + 1):
                                try:
                                    raw_response = call_openrouter(
                                        model=model,
                                        system=system,
                                        user=user,
                                        api_key=api_key,
                                        temperature=args.temperature,
                                    )
                                except Exception as e:
                                    logger.warning(
                                        "[llm] %s %s %s attempt %d: API error: %s",
                                        game_id, ph, power, attempt, e,
                                    )
                                    if attempt < args.max_retries:
                                        time.sleep(2 ** attempt)
                                    continue

                                llm_stance, llm_orders = parse_response(raw_response, mode, power)
                                if llm_orders is not None:
                                    break
                                logger.warning(
                                    "[llm] %s %s %s attempt %d/%d: could not parse orders — retrying",
                                    game_id, ph, power, attempt, args.max_retries,
                                )

                            if llm_orders is None:
                                logger.warning("[llm] %s %s %s: all attempts failed — skipping row", game_id, ph, power)
                                continue

                            # Metrics
                            llm_agrees_human = int(frozenset(llm_orders) == frozenset(human_orders))
                            stance_parsed    = int(llm_stance is not None)

                            if llm_stance and human_stance:
                                common = set(human_stance) & set(llm_stance)
                                stance_mae = (
                                    sum(abs(llm_stance[o] - human_stance[o]) for o in common) / len(common)
                                    if common else float("nan")
                                )
                            else:
                                stance_mae = float("nan")

                            totals["llm_human"]     += llm_agrees_human
                            totals["stance_parsed"] += stance_parsed
                            totals["n"]             += 1
                            if not math.isnan(stance_mae):
                                totals["stance_mae_sum"] += stance_mae

                            writer.writerow({
                                "game_id":          game_id,
                                "phase":            ph,
                                "power":            power,
                                "human_orders":     ";".join(sorted(human_orders)),
                                "llm_orders":       ";".join(sorted(llm_orders)),
                                "llm_agrees_human": llm_agrees_human,
                                "stance_human":     json.dumps({k: round(v, 4) for k, v in sorted(human_stance.items())}),
                                "stance_llm":       json.dumps({k: round(v, 4) for k, v in sorted(llm_stance.items())}) if llm_stance else "",
                                "stance_mae":       f"{stance_mae:.4f}" if not math.isnan(stance_mae) else "",
                                "stance_parsed":    stance_parsed,
                                "model":            model,
                                "mode":             mode,
                            })
                            fh.flush()

                            logger.info(
                                "[%s %s %s] model=%s mode=%s agrees_human=%d stance_parsed=%d mae=%s",
                                game_id, ph, power, model, mode,
                                llm_agrees_human, stance_parsed,
                                f"{stance_mae:.3f}" if not math.isnan(stance_mae) else "N/A",
                            )

            n = max(totals["n"], 1)
            n_stance = max(totals["stance_parsed"], 1)
            print("\n" + "=" * 55)
            print(f"LLM Eval Summary   model={model}   mode={mode}")
            print("=" * 55)
            print(f"  n phases evaluated  : {totals['n']}")
            print(f"  llm_agrees_human    : {totals['llm_human'] / n:.3f}")
            print(f"  stance_parsed       : {totals['stance_parsed'] / n:.3f}")
            print(f"  stance_mae (mean)   : {totals['stance_mae_sum'] / n_stance:.4f}")
            print(f"\nDetailed CSV: {log_csv}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Offline LLM evaluation on historical Diplomacy games via OpenRouter"
    )
    p.add_argument("--game_dir",    required=True,
                   help="Directory containing game JSON files (same as eval_sl_models.py --game_dir)")
    p.add_argument("--split",       default="test",
                   help="Split name (test/val/train). Reads <game_dir>/<split>.txt if present.")
    p.add_argument("--n_games",     type=int, default=None,
                   help="Limit to first N games (useful for quick smoke tests)")
    p.add_argument("--log_csv",     required=True,
                   help="Output CSV path, e.g. out/llm_eval_gpt4o.csv")
    p.add_argument("--model",       nargs="+", default=EVAL_MODELS,
                   help="OpenRouter model id(s). Defaults to all models in EVAL_MODELS.")
    p.add_argument("--mode",        nargs="+", choices=["zero_shot", "chain_of_thought"],
                   default=["zero_shot", "chain_of_thought"],
                   help="Prompt mode(s) to run. Defaults to both.")
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--max_retries", type=int,   default=3,
                   help="API call retries before skipping a row")
    p.add_argument("--api_key",     default=None,
                   help="OpenRouter API key. Falls back to OPENROUTER_API_KEY env var.")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    eval_llm(args)
