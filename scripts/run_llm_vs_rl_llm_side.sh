#!/usr/bin/env bash
# ────────────────────────────────────────────────────────────────────────────
# run_llm_vs_rl_llm_side.sh — Terminal B for LLM vs RL evaluation
#
# Runs OUTSIDE the apptainer container (any machine with API access).
# Polls the shared IPC directory for game states written by Terminal A,
# calls the specified frontier LLM, and writes orders back.
#
# Start run_llm_vs_rl_cicero_side.sh (Terminal A) first, then run this script.
#
# Usage:
#   bash scripts/run_llm_vs_rl_llm_side.sh
#
#   # OpenAI with chain-of-thought:
#   PROVIDER=openai MODEL=gpt-4o MODE=chain_of_thought \
#     bash scripts/run_llm_vs_rl_llm_side.sh
#
#   # Gemini:
#   PROVIDER=gemini MODEL=gemini-1.5-pro \
#     bash scripts/run_llm_vs_rl_llm_side.sh
#
#   # Local Llama via HuggingFace:
#   PROVIDER=llama MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct \
#     bash scripts/run_llm_vs_rl_llm_side.sh
#
# Environment variables
#   PROVIDER       [claude]          LLM provider: openai | claude | gemini | llama
#   MODEL          [claude-opus-4-7] Provider model ID or HF model path
#   MODE           [cicero_filter]   Prompt mode: zero_shot | chain_of_thought | cicero_filter
#   API_KEY        []                API key (falls back to provider's standard env var)
#   HF_TOKEN       []                HuggingFace token (required for gated Llama models)
#   TEMPERATURE    [0.3]             Sampling temperature
#   LLM_POWERS     []                Space-separated powers this process handles
#                                    (blank = all LLM-controlled powers in IPC dir)
#   POLL_INTERVAL  [0.5]             Seconds to sleep when no state files are present
#   IPC_DIR        [see below]       Path to IPC directory (must match Terminal A's)
#   WORK           [see below]       Working directory (used to derive IPC_DIR default)
# ────────────────────────────────────────────────────────────────────────────

WORK=${WORK:-/path/to/working_dir}
IPC_DIR="${IPC_DIR:-$WORK/friction_cicero/llm_eval_ipc}"

# ── LLM settings ───────────────────────────────────────────────────────────
PROVIDER="${PROVIDER:-claude}"
MODEL="${MODEL:-claude-opus-4-7}"
MODE="${MODE:-cicero_filter}"
API_KEY="${API_KEY:-}"
HF_TOKEN="${HF_TOKEN:-}"
TEMPERATURE="${TEMPERATURE:-0.3}"
LLM_POWERS="${LLM_POWERS:-}"
POLL_INTERVAL="${POLL_INTERVAL:-0.5}"

# Optional: activate a virtualenv that has anthropic/openai/google-generativeai installed
# source /path/to/venv/bin/activate

SCRIPT_DIR="$WORK/friction_cicero/fairdiplomacy_external"

# ── Build command ──────────────────────────────────────────────────────────
LLM_POWERS_ARGS=""
if [ -n "$LLM_POWERS" ]; then
    LLM_POWERS_ARGS="--llm-powers $LLM_POWERS"
fi

API_KEY_ARG=""
[ -n "$API_KEY" ]   && API_KEY_ARG="--api-key $API_KEY"

HF_TOKEN_ARG=""
[ -n "$HF_TOKEN" ]  && HF_TOKEN_ARG="--hf-token $HF_TOKEN"

echo "=== LLM vs RL Eval — LLM Side ==="
echo "Provider     : $PROVIDER"
echo "Model        : $MODEL"
echo "Mode         : $MODE"
echo "Powers       : ${LLM_POWERS:-<all from IPC dir>}"
echo "IPC dir      : $IPC_DIR"
echo ""
echo "Waiting for Terminal A to start writing state files..."
echo ""

# Wait until Terminal A creates the IPC directory
while [ ! -d "$IPC_DIR" ]; do
    sleep 1
done

python "$SCRIPT_DIR/run_llm_agent.py" \
    --shared-dir    "$IPC_DIR" \
    --provider      "$PROVIDER" \
    --model         "$MODEL" \
    --mode          "$MODE" \
    --temperature   "$TEMPERATURE" \
    --poll-interval "$POLL_INTERVAL" \
    $API_KEY_ARG \
    $HF_TOKEN_ARG \
    $LLM_POWERS_ARGS
