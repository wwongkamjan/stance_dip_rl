#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_eval_llm.sh — SLURM launcher for offline LLM evaluation
#
# Runs eval_llm_models.py OUTSIDE the apptainer container.
# No GPU required — submits to a CPU partition or small memory node.
# Uses OpenRouter as a unified API gateway for all LLM providers.
#
# Usage:
#   export OPENROUTER_API_KEY=sk-or-...
#   sbatch scripts/sbatch_eval_llm.sh
#
#   # Single model, chain-of-thought:
#   MODEL=anthropic/claude-opus-4 MODE=chain_of_thought sbatch scripts/sbatch_eval_llm.sh
#
#   # Llama, limit to 20 games:
#   MODEL=meta-llama/llama-3.1-8b-instruct N_GAMES=20 sbatch scripts/sbatch_eval_llm.sh
#
# Environment variables
#   MODEL        []          OpenRouter model ID (default: eval all EVAL_MODELS)
#   SPLIT        [test]      Data split: test | val | train | all
#   N_GAMES      []          Limit to first N games (blank = all)
#   TEMPERATURE  [0.3]       LLM sampling temperature
#   MAX_RETRIES  [3]         Max retries per LLM call
#   API_KEY      []          OpenRouter API key (falls back to $OPENROUTER_API_KEY)
#   GAME_DIR     [see below] Host path to annotated games directory
#   OUT_DIR      [see below] Output directory for CSV files
#
# Output:
#   <OUT_DIR>/eval.csv    Per-row columns: llm_agrees_human, stance_mae, stance_parsed
#
# Prerequisite:
#   A Python venv with requests/openai/anthropic installed.
#   Set VENV_PATH below or activate your environment before calling sbatch.
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=eval_llm_models
#SBATCH --output=logs/eval_llm_out.%j
#SBATCH --error=logs/eval_llm_err.%j
#SBATCH --time=4:00:00
#SBATCH --mem=8GB
# No GPU needed — remove the gres line or change to a CPU partition:
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
WORK=${WORK:-/path/to/working_dir}
SCRIPT_DIR="$WORK/friction_cicero/fairdiplomacy_external"
PHOLUS_DIR=${PHOLUS_DIR:-/path/to/annotated_games}   # host path (not inside container)

# Optional: activate a virtualenv that has requests/openai/etc installed
# VENV_PATH=${VENV_PATH:-}
# [ -n "$VENV_PATH" ] && source "$VENV_PATH/bin/activate"

# ── Eval settings ──────────────────────────────────────────────────────────
MODEL="${MODEL:-}"
SPLIT="${SPLIT:-test}"
N_GAMES="${N_GAMES:-}"
TEMPERATURE="${TEMPERATURE:-0.3}"
MAX_RETRIES="${MAX_RETRIES:-3}"
API_KEY="${API_KEY:-}"
GAME_DIR="${GAME_DIR:-$PHOLUS_DIR}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/out/llm_eval}"
mkdir -p "$OUT_DIR"

# ── Build optional args ────────────────────────────────────────────────────
MODEL_ARG="";   [ -n "$MODEL" ]   && MODEL_ARG="--model $MODEL"
N_GAMES_ARG=""; [ -n "$N_GAMES" ] && N_GAMES_ARG="--n_games $N_GAMES"
API_KEY_ARG=""; [ -n "$API_KEY" ] && API_KEY_ARG="--api_key $API_KEY"

echo "=== Offline LLM Eval ==="
echo "Model(s)   : ${MODEL:-<all EVAL_MODELS>}"
echo "Split      : $SPLIT"
echo "Game dir   : $GAME_DIR"
echo "Output dir : $OUT_DIR"
echo ""

python "$SCRIPT_DIR/eval_llm_models.py" \
    --game_dir    "$GAME_DIR" \
    --split       "$SPLIT" \
    --temperature "$TEMPERATURE" \
    --max_retries "$MAX_RETRIES" \
    --log_csv     "$OUT_DIR/eval.csv" \
    $MODEL_ARG \
    $N_GAMES_ARG \
    $API_KEY_ARG
