#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_eval_sl.sh — SLURM launcher for offline SL evaluation
#
# Evaluates stance prediction (NLL, MAE, direction accuracy) and order
# agreement for μ^hi and μ^lo models on held-out annotated games.
# Runs eval_sl_models.py inside the apptainer container.
#
# Usage:
#   sbatch scripts/sbatch_eval_sl.sh
#
#   # Evaluate specific RL checkpoints with adapter auto-detection:
#   RL_MODELS="v5_convokit_no_AMR:fullexp5-press-v5_convokit_no_AMR-lora-ft_lora \
#              v5_convokit_no_AMR:fullexp5-press-v5_convokit_no_AMR-full-ft_full" \
#     sbatch scripts/sbatch_eval_sl.sh
#
# Environment variables
#   MODEL_VERSIONS  [v4_cicero_text v5_convokit_no_AMR]
#                       Space-separated SL model versions to evaluate
#   RL_MODELS       []  Space-separated "mv:exp_name" pairs for RL checkpoints.
#                       Checkpoint resolved as out/stance_train/RL_<mv>/<exp_name>.pt.
#                       For checkpoints labelled "ft_full", the full_tuner is
#                       auto-detected at <ckpt>_full_tuner.pt.
#                       For checkpoints labelled "lora" or "ft_lora", the LoRA
#                       adapter is auto-detected at <ckpt>_lora.pt.
#   SPLIT           [test]  Evaluation split: train | val | test | all
#   LOG_CSV         [out/sl_eval/eval_detail.csv]  Output CSV path (inside container)
#   GAME_DIR        [/pholus/data/games/old_games]  Annotated games (inside container)
#   OUT_DIR         [fairdiplomacy_external/out/stance_train/SL]  SL checkpoint root
#   RL_OUT_DIR      [fairdiplomacy_external/out/stance_train]     RL checkpoint root
#
# Output CSV columns: model, game_id, phase, power, opponent,
#   alpha_cur, alpha_next, alpha_next_pred, delta_actual, delta_pred,
#   err_alpha, direction_ok, step_nll (+ per-power conflict columns)
#
# Paths to configure:
#   CICERO_REPO, WORK, SIF, DATA_DIR  — see sbatch_stance_train.sh header
#   PHOLUS_DIR  — host path to annotated games directory (mounted at /pholus)
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=eval_sl_models
#SBATCH --output=logs/eval_sl_out.%j
#SBATCH --error=logs/eval_sl_err.%j
#SBATCH --time=8:00:00
#SBATCH --mem=80GB
#SBATCH --gres=gpu:rtxa5000:2
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}
PHOLUS_DIR=${PHOLUS_DIR:-}   # host path to annotated games dir; mounted at /pholus

export CUDA_VISIBLE_DEVICES=0,1

# ── Eval settings ──────────────────────────────────────────────────────────
MODEL_VERSIONS=${MODEL_VERSIONS:-"v4_cicero_text v5_convokit_no_AMR"}
RL_MODELS=${RL_MODELS:-}
SPLIT=${SPLIT:-test}
GAME_DIR=${GAME_DIR:-/pholus/data/games/old_games}
OUT_DIR=${OUT_DIR:-fairdiplomacy_external/out/stance_train/SL}
RL_OUT_DIR=${RL_OUT_DIR:-fairdiplomacy_external/out/stance_train}
LOG_CSV=${LOG_CSV:-/diplomacy_cicero/fairdiplomacy_external/out/sl_eval/eval_detail.csv}

# Build --rl_models args (each pair is a separate token)
RL_MODELS_ARGS=""
if [ -n "$RL_MODELS" ]; then
    RL_MODELS_ARGS="--rl_models $RL_MODELS"
fi

GAME_COMMAND="python fairdiplomacy_external/eval_sl_models.py \
  --game_dir   $GAME_DIR \
  --out_dir    $OUT_DIR \
  --rl_out_dir $RL_OUT_DIR \
  --log_csv    $LOG_CSV \
  --split      $SPLIT \
  --model_versions $MODEL_VERSIONS \
  $RL_MODELS_ARGS"
  # full_tuner eval auto-detects <rl_ckpt>_full_tuner.pt for labels containing "ft_full"
  # lora eval auto-detects <rl_ckpt>_lora.pt for labels containing "lora"

cd "$CICERO_REPO"

PHOLUS_BIND=""
if [ -n "$PHOLUS_DIR" ]; then
    PHOLUS_BIND="--bind $PHOLUS_DIR:/pholus"
fi

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  $PHOLUS_BIND \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND"
