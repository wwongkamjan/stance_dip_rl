#!/usr/bin/env python3
"""
run_llm_agent.py  —  runs OUTSIDE the apptainer container.

Polls the shared directory for game state files written by run_cicero_side.py,
calls a frontier LLM API (Gemini / Claude / OpenAI) to select orders, and
writes the response back to the shared directory.

Three prompt modes (--mode):
  zero_shot      : single-turn prompt, output JSON array of orders.
  chain_of_thought: ask LLM to reason step by step before outputting orders.
  cicero_filter  : show Cicero top-K candidates, ask LLM to pick one by index.

Supported providers (--provider):
  openai   : GPT-4o, GPT-4-turbo, etc.   (pip install openai)
  claude   : Claude 3.x, etc.            (pip install anthropic)
  gemini   : Gemini 1.5-Pro, etc.        (pip install google-generativeai)
  llama    : Llama 3.x local inference    (pip install transformers accelerate)
             --model  meta-llama/Meta-Llama-3.1-8B-Instruct  (HF id or local path)
             --hf-token  <token>  (only needed to download gated models)

Usage (outside container):
  python run_llm_agent.py \
      --shared-dir /tmp/llm_game \
      --provider claude \
      --model claude-opus-4-7 \
      --mode cicero_filter \
      --llm-powers ENGLAND GERMANY ITALY RUSSIA TURKEY AUSTRIA
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("llm_agent")

POWERS = ["AUSTRIA", "ENGLAND", "FRANCE", "GERMANY", "ITALY", "RUSSIA", "TURKEY"]

# alpha_to_language is duplicated here so run_llm_agent.py has no container dependency
def alpha_to_language(alpha: float) -> str:
    for threshold, label in [(0.80, "close ally"), (0.65, "ally"), (0.45, "neutral"),
                              (0.30, "wary"), (0.15, "hostile"), (0.00, "enemy")]:
        if alpha >= threshold:
            return label
    return "enemy"

# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------

_SYSTEM_TMPL = (
    "You are playing the board game Diplomacy as {power}. "
    "Your goal is to expand your supply centers and eventually control 18. "
    "You must issue orders that respect your current stance targets while playing strategically. "
    "Stance is a number from 0 (enemy) to 1 (close ally) describing your relationship with each power."
)

_STANCE_GUIDE = """
Stance interpretation guide:
  ≥ 0.80  close ally  — support them, never attack
  0.65–0.79  ally      — generally cooperative
  0.45–0.64  neutral   — self-interested, opportunistic
  0.30–0.44  wary      — avoid cooperation
  0.15–0.29  hostile   — compete aggressively
  < 0.15  enemy        — attack when possible
"""


def _format_candidates(candidates: List[Dict]) -> str:
    if not candidates:
        return "(no candidates available)"
    lines = []
    for c in candidates:
        orders_str = ", ".join(c["orders"]) if c["orders"] else "(no orders)"
        lines.append(f"  [{c['rank']}] {orders_str}  (log-prob {c['log_prob']:.2f})")
    return "\n".join(lines)


def _format_stance_block(label: str, stance: Dict[str, float]) -> str:
    lines = [f"{label}:"]
    for opp, alpha in sorted(stance.items()):
        label_str = alpha_to_language(alpha)
        lines.append(f'  {opp}: {alpha:.2f} → "{label_str}"')
    return "\n".join(lines)


def _stance_output_format(power: str) -> str:
    others = [p for p in POWERS if p != power]
    example = {p: 0.5 for p in others}
    return json.dumps(example, separators=(", ", ": "))


def build_prompt_zero_shot(state: Dict) -> Tuple[str, str]:
    power = state["llm_power"]
    system = _SYSTEM_TMPL.format(power=power)
    user = (
        f"{state['board_text']}\n\n"
        f"{_STANCE_GUIDE}\n"
        f"{_format_stance_block('Observed stance (from game history)', state.get('observed_stance', {}))}\n\n"
        f"{_format_stance_block('Your current stance targets', state.get('target_stance', {}))}\n\n"
        "STEP 1 — Update your stance targets for next phase.\n"
        f"Output a JSON object with keys for each opponent, values in [0,1], e.g.:\n"
        f"{_stance_output_format(power)}\n\n"
        "STEP 2 — Select orders that implement these stances.\n"
        'Output a JSON array of order strings, e.g.: ["A PAR - BUR", "F BRE - MAO"]\n\n'
        "Output STEP 1 first, then STEP 2, nothing else."
    )
    return system, user


def build_prompt_chain_of_thought(state: Dict) -> Tuple[str, str]:
    power = state["llm_power"]
    system = _SYSTEM_TMPL.format(power=power)
    user = (
        f"{state['board_text']}\n\n"
        f"{_STANCE_GUIDE}\n"
        f"{_format_stance_block('Observed stance (from game history)', state.get('observed_stance', {}))}\n\n"
        f"{_format_stance_block('Your current stance targets', state.get('target_stance', {}))}\n\n"
        "Think step by step:\n"
        "1. How has the game evolved — who is threatening you, who could be an ally?\n"
        "2. Should you adjust any stance targets up or down? Why?\n"
        "3. Which orders best advance your position while matching your updated stances?\n\n"
        "After reasoning, output on the final two lines:\n"
        f"STANCE: {{JSON object, e.g. {_stance_output_format(power)}}}\n"
        'ORDERS: ["A PAR - BUR", "F BRE - MAO"]\n'
    )
    return system, user


def build_prompt_cicero_filter(state: Dict) -> Tuple[str, str]:
    """LLM updates stance then picks one Cicero candidate by index."""
    power = state["llm_power"]
    candidates = state.get("top_k_candidates", [])
    system = _SYSTEM_TMPL.format(power=power)
    cand_str = _format_candidates(candidates)
    user = (
        f"{state['board_text']}\n\n"
        f"{_STANCE_GUIDE}\n"
        f"{_format_stance_block('Observed stance (from game history)', state.get('observed_stance', {}))}\n\n"
        f"{_format_stance_block('Your current stance targets', state.get('target_stance', {}))}\n\n"
        f"Your AI advisor (Cicero) suggests {len(candidates)} candidate move sets:\n\n"
        f"{cand_str}\n\n"
        "STEP 1 — Update your stance targets for next phase.\n"
        f"Output a JSON object, e.g.: {_stance_output_format(power)}\n\n"
        "STEP 2 — Choose the candidate that best fits your updated stances.\n"
        "Reply with ONLY the integer index (e.g. 0, 1, 2).\n\n"
        "Output STEP 1 first, then STEP 2, nothing else."
    )
    return system, user


# ---------------------------------------------------------------------------
# LLM API clients
# ---------------------------------------------------------------------------

def call_openai(
    model: str,
    system: str,
    user: str,
    api_key: str,
    temperature: float = 0.3,
) -> str:
    import openai  # type: ignore
    client = openai.OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
        max_tokens=512,
    )
    return resp.choices[0].message.content.strip()


def call_claude(
    model: str,
    system: str,
    user: str,
    api_key: str,
    temperature: float = 0.3,
) -> str:
    import anthropic  # type: ignore
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        temperature=temperature,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    return resp.content[0].text.strip()


def call_gemini(
    model: str,
    system: str,
    user: str,
    api_key: str,
    temperature: float = 0.3,
) -> str:
    import google.generativeai as genai  # type: ignore
    genai.configure(api_key=api_key)
    gmodel = genai.GenerativeModel(
        model_name=model,
        system_instruction=system,
        generation_config=genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=512,
        ),
    )
    resp = gmodel.generate_content(user)
    return resp.text.strip()


# ---------------------------------------------------------------------------
# Llama local inference (transformers)
# ---------------------------------------------------------------------------

# Module-level cache: model_name → (tokenizer, model)
_llama_cache: Dict[str, Any] = {}


def _load_llama(model_name: str, hf_token: Optional[str] = None) -> Any:
    """Load tokenizer + model once, cache for subsequent calls."""
    if model_name in _llama_cache:
        return _llama_cache[model_name]

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM  # type: ignore

    logger.info("[llama] Loading model %r (first call — may take a minute)...", model_name)
    kwargs: Dict[str, Any] = {
        "torch_dtype": torch.float16,
        "device_map": "auto",
    }
    if hf_token:
        kwargs["token"] = hf_token

    tokenizer = AutoTokenizer.from_pretrained(model_name, **({"token": hf_token} if hf_token else {}))
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    logger.info("[llama] Model %r loaded.", model_name)

    _llama_cache[model_name] = (tokenizer, model)
    return tokenizer, model


def call_llama(
    model: str,
    system: str,
    user: str,
    temperature: float = 0.3,
    hf_token: Optional[str] = None,
) -> str:
    import torch
    tokenizer, llm = _load_llama(model, hf_token)

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    # apply_chat_template handles Llama 3.x <|begin_of_text|> / <|eot_id|> format
    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(llm.device)

    with torch.no_grad():
        output_ids = llm.generate(
            input_ids,
            max_new_tokens=512,
            temperature=max(temperature, 1e-2),  # transformers rejects 0.0
            do_sample=temperature > 0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens
    new_tokens = output_ids[0][input_ids.shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def call_llm(
    provider: str,
    model: str,
    system: str,
    user: str,
    api_key: str,
    temperature: float = 0.3,
    hf_token: Optional[str] = None,
) -> str:
    if provider == "openai":
        return call_openai(model, system, user, api_key, temperature)
    elif provider == "claude":
        return call_claude(model, system, user, api_key, temperature)
    elif provider == "gemini":
        return call_gemini(model, system, user, api_key, temperature)
    elif provider == "llama":
        return call_llama(model, system, user, temperature, hf_token)
    else:
        raise ValueError(f"Unknown provider: {provider!r}")


# ---------------------------------------------------------------------------
# Order parsing from LLM response
# ---------------------------------------------------------------------------

def parse_orders_zero_shot(text: str) -> Optional[List[str]]:
    """Extract a JSON array from anywhere in the text."""
    # Try strict JSON parse first
    try:
        val = json.loads(text)
        if isinstance(val, list):
            return [str(o).strip() for o in val]
    except json.JSONDecodeError:
        pass
    # Fallback: find the first [...] block
    match = re.search(r"\[([^\[\]]*)\]", text, re.DOTALL)
    if match:
        try:
            val = json.loads(f"[{match.group(1)}]")
            if isinstance(val, list):
                return [str(o).strip() for o in val]
        except json.JSONDecodeError:
            pass
    return None


def parse_orders_chain_of_thought(text: str) -> Optional[List[str]]:
    """Extract the LAST JSON array in the response (reasoning comes first)."""
    matches = list(re.finditer(r"\[([^\[\]]*)\]", text, re.DOTALL))
    for m in reversed(matches):
        try:
            val = json.loads(f"[{m.group(1)}]")
            if isinstance(val, list) and val:
                return [str(o).strip() for o in val]
        except json.JSONDecodeError:
            continue
    return None


def parse_orders_cicero_filter(
    text: str,
    candidates: List[Dict],
) -> Optional[List[str]]:
    """
    Extract a 0-based integer index from the response and return that candidate's orders.
    Falls back to index 0 (Cicero top-1) if parsing fails.
    """
    if not candidates:
        return None
    # Find the first integer in the response
    match = re.search(r"\b(\d+)\b", text)
    if match:
        idx = int(match.group(1))
        if 0 <= idx < len(candidates):
            return candidates[idx]["orders"]
        else:
            logger.warning("LLM returned out-of-range index %d (max %d), using 0", idx, len(candidates) - 1)
    else:
        logger.warning("Could not parse index from: %r — using candidate 0", text[:200])
    return candidates[0]["orders"]


def parse_target_stance(text: str, power: str) -> Optional[Dict[str, float]]:
    """
    Extract the first JSON object from the response that looks like a stance dict
    ({opponent: float, ...}).  Returns None if not found or malformed.
    """
    # Try tagged line first: "STANCE: {...}"
    tagged = re.search(r"STANCE\s*:\s*(\{[^{}]*\})", text, re.IGNORECASE)
    if tagged:
        try:
            val = json.loads(tagged.group(1))
            if isinstance(val, dict):
                return {k: float(v) for k, v in val.items() if k != power}
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: first {...} block whose values are all floats in [0, 1]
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


def parse_orders(
    text: str,
    mode: str,
    candidates: Optional[List[Dict]] = None,
) -> Optional[List[str]]:
    if mode == "zero_shot":
        return parse_orders_zero_shot(text)
    elif mode == "chain_of_thought":
        return parse_orders_chain_of_thought(text)
    elif mode == "cicero_filter":
        return parse_orders_cicero_filter(text, candidates or [])
    return None


# ---------------------------------------------------------------------------
# IPC helpers (no container dependency needed here)
# ---------------------------------------------------------------------------

def write_json_atomic(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def scan_for_state_files(shared_dir: str) -> List[str]:
    """Return all state_*.json files in shared_dir (not .tmp files)."""
    try:
        return [
            os.path.join(shared_dir, fn)
            for fn in os.listdir(shared_dir)
            if fn.startswith("state_") and fn.endswith(".json") and not fn.endswith(".tmp")
        ]
    except FileNotFoundError:
        return []


def is_game_done(shared_dir: str) -> bool:
    return os.path.exists(os.path.join(shared_dir, "done.json"))


# ---------------------------------------------------------------------------
# Per-power processing
# ---------------------------------------------------------------------------

def process_state_file(
    path: str,
    provider: str,
    model: str,
    api_key: str,
    mode: str,
    temperature: float,
    shared_dir: str,
    power_filter: Optional[List[str]],
    hf_token: Optional[str] = None,
) -> bool:
    """
    Read one state file, call LLM, write orders file.
    Returns True on success.
    """
    try:
        with open(path) as f:
            state = json.load(f)
    except Exception as e:
        logger.warning("Failed to read state file %s: %s", path, e)
        return False

    power = state.get("llm_power", "UNKNOWN")

    # Skip if this power is not in our filter
    if power_filter and power not in power_filter:
        return False

    phase = state.get("phase", "UNKNOWN")
    candidates = state.get("top_k_candidates", [])

    logger.info("Processing state for %s phase=%s mode=%s", power, phase, mode)
    logger.info(
        "[stance] %s observed=%s  target=%s",
        power,
        {k: f"{v:.2f}" for k, v in state.get("observed_stance", {}).items()},
        {k: f"{v:.2f}" for k, v in state.get("target_stance", {}).items()},
    )

    # Build prompt
    if mode == "zero_shot":
        system, user = build_prompt_zero_shot(state)
    elif mode == "chain_of_thought":
        system, user = build_prompt_chain_of_thought(state)
    else:  # cicero_filter
        system, user = build_prompt_cicero_filter(state)

    # Call LLM with up to 3 retries (API error or unparseable response both trigger retry)
    MAX_RETRIES = 3
    raw_response: Optional[str] = None
    orders: Optional[List[str]] = None
    new_target_stance: Optional[Dict[str, float]] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw_response = call_llm(provider, model, system, user, api_key, temperature, hf_token)
            logger.info("[llm] %s attempt %d/%d response: %r", power, attempt, MAX_RETRIES, raw_response[:300])
        except Exception as e:
            logger.warning("[llm] %s attempt %d/%d API error: %s", power, attempt, MAX_RETRIES, e)
            if attempt == MAX_RETRIES:
                logger.error("[llm] %s all %d attempts failed — skipping", power, MAX_RETRIES)
                return False
            continue

        # Parse stance update (μ^hi output)
        new_target_stance = parse_target_stance(raw_response, power)
        if new_target_stance:
            logger.info(
                "[stance] %s attempt %d: updated target → %s",
                power, attempt,
                {k: f"{v:.2f}({alpha_to_language(v)})" for k, v in sorted(new_target_stance.items())},
            )
        else:
            logger.warning(
                "[stance] %s attempt %d: could not parse stance — Cicero side will carry forward current target",
                power, attempt,
            )

        # Parse orders (μ^lo output)
        orders = parse_orders(raw_response, mode, candidates)
        if orders is not None:
            logger.info("[orders] %s attempt %d: parsed %s", power, attempt, orders)
            break  # success

        logger.warning(
            "[orders] %s attempt %d/%d: could not parse orders — retrying",
            power, attempt, MAX_RETRIES,
        )

    if orders is None:
        logger.warning("[orders] %s all %d attempts unparseable — falling back to candidate 0", power, MAX_RETRIES)
        orders = candidates[0]["orders"] if candidates else []

    logger.info("[orders] %s final → %s", power, orders)

    # Remove state file before writing orders (prevents re-processing on restart)
    try:
        os.remove(path)
    except FileNotFoundError:
        pass

    # Write orders + stance update
    orders_path = os.path.join(shared_dir, f"orders_{phase}_{power}.json")
    payload: Dict = {
        "phase": phase,
        "llm_power": power,
        "orders": orders,
        "raw_response": raw_response,
        "mode": mode,
        "provider": provider,
        "model": model,
    }
    if new_target_stance:
        payload["target_stance"] = new_target_stance
    write_json_atomic(orders_path, payload)
    logger.info("[IPC] Wrote orders → %s", orders_path)
    return True


# ---------------------------------------------------------------------------
# Main polling loop
# ---------------------------------------------------------------------------

def run_agent(args: argparse.Namespace) -> None:
    if args.provider == "llama":
        api_key = ""
        hf_token = args.hf_token or os.environ.get("HF_TOKEN") or None
        if hf_token:
            logger.info("[llama] HF token set (gated model access enabled)")
    else:
        api_key = args.api_key or os.environ.get(_API_KEY_ENV[args.provider], "")
        hf_token = None
        if not api_key:
            logger.error(
                "No API key. Pass --api-key or set env var %s", _API_KEY_ENV[args.provider]
            )
            sys.exit(1)

    power_filter = [p.upper() for p in args.llm_powers] if args.llm_powers else None
    logger.info(
        "LLM agent started | provider=%s model=%s mode=%s powers=%s",
        args.provider, args.model, args.mode,
        power_filter or "all",
    )
    logger.info("Polling shared dir: %s", args.shared_dir)

    processed: set = set()
    idle_streak = 0

    # Process up to one file per Diplomacy power in parallel.
    with ThreadPoolExecutor(max_workers=len(POWERS)) as executor:
        pending: Dict[str, "Future[bool]"] = {}  # path → in-flight future

        while True:
            # Collect completed futures and update processed set.
            for path in [p for p, f in list(pending.items()) if f.done()]:
                f = pending.pop(path)
                try:
                    success = f.result()
                except Exception as e:
                    logger.warning("Unexpected error processing %s: %s", path, e)
                    success = False
                if success:
                    processed.add(path)

            if is_game_done(args.shared_dir) and not pending:
                logger.info("Game done signal received. Exiting.")
                break

            state_files = scan_for_state_files(args.shared_dir)
            new_files = [p for p in state_files if p not in processed and p not in pending]

            if new_files:
                idle_streak = 0
                for path in new_files:
                    future = executor.submit(
                        process_state_file,
                        path,
                        provider=args.provider,
                        model=args.model,
                        api_key=api_key,
                        mode=args.mode,
                        temperature=args.temperature,
                        shared_dir=args.shared_dir,
                        power_filter=power_filter,
                        hf_token=hf_token,
                    )
                    pending[path] = future
            else:
                idle_streak += 1
                if idle_streak % 10 == 0:
                    logger.debug("Idle, waiting for state files... (%ds)", idle_streak)
                time.sleep(args.poll_interval)


# ---------------------------------------------------------------------------
# API key env var lookup
# ---------------------------------------------------------------------------
_API_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "claude": "ANTHROPIC_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    # "llama" has no API key — uses local model weights
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LLM agent side for Diplomacy baseline evaluation"
    )
    # IPC
    p.add_argument("--shared-dir", required=True,
                   help="Shared directory (same as run_cicero_side.py)")
    # LLM config
    p.add_argument("--provider", required=True,
                   choices=["openai", "claude", "gemini", "llama"],
                   help="LLM provider")
    p.add_argument("--model", required=True,
                   help="Model name or path. e.g. gpt-4o / claude-opus-4-7 / gemini-1.5-pro / "
                        "meta-llama/Meta-Llama-3.1-8B-Instruct / meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--api-key", default=None,
                   help="API key for cloud providers. Falls back to env var "
                        "(OPENAI_API_KEY / ANTHROPIC_API_KEY / GOOGLE_API_KEY). Not used for llama.")
    p.add_argument("--hf-token", default=None,
                   help="HuggingFace token for downloading gated Llama models. "
                        "Falls back to HF_TOKEN env var.")
    p.add_argument("--mode", choices=["zero_shot", "chain_of_thought", "cicero_filter"],
                   default="cicero_filter",
                   help="Prompt mode")
    p.add_argument("--temperature", type=float, default=0.3)
    # Power filter
    p.add_argument("--llm-powers", nargs="+", default=None,
                   metavar="POWER",
                   help="Only handle these powers (default: all powers that have state files)")
    # Polling
    p.add_argument("--poll-interval", type=float, default=0.5,
                   help="Seconds between polls when no state files are found")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    run_agent(args)
