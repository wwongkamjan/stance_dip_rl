#!/bin/bash
# ────────────────────────────────────────────────────────────────────────────
# sbatch_stance_train.sh — SLURM launcher for stance RL training
#
# Usage (all env vars optional; defaults shown in square brackets):
#
#   STAGE=5 MODEL_VERSION=v5_convokit_no_AMR \
#     sbatch scripts/sbatch_stance_train.sh
#
# With LSTM full-tuner + d1 reward:
#   LSTM_FULL_TUNER_PATH=fairdiplomacy_external/out/stance_train/lstm_full_tuner_best.pt \
#   FINE_TUNE_FULL=1 GOAL_INTERVAL=1 MODEL_VERSION=v5_convokit_no_AMR STAGE=5 \
#     sbatch scripts/sbatch_stance_train.sh
#
# Environment variables
#   STAGE                [5]      Training stage: 1 | 4 | 5 | 6
#   MODEL_VERSION        [v1]     Policy net variant (see README)
#   GOAL_INTERVAL        [2]      Phases between μ^hi goal updates
#   EXP_NAME             []       Override auto-generated experiment name
#   LSTM_ADAPTER_PATH    []       Path to StanceLSTMAdapter .pt
#   FINE_TUNE_ADAPTER    []       Set to "1" to RL-fine-tune the adapter
#   LSTM_LORA_PATH       []       Path to CiceroLSTMTuner .pt
#   FINE_TUNE_LORA       []       Set to "1" to RL-fine-tune LSTM tuner
#   LSTM_FULL_TUNER_PATH []       Path to CiceroFullTuner .pt
#   FINE_TUNE_FULL       []       Set to "1" to RL-fine-tune full tuner
#   FT_D1_REWARD_WEIGHT  []       Weight of -d1 penalty added to reward (e.g. "1.0")
#   V5_PIPELINE          [auto]   Path to pre-fitted ConvokitPipeline .pkl
#                                 Required for v5_convokit* models. Defaults to
#                                 fairdiplomacy_external/out/stance_train/SL/<MODEL_VERSION>/v5_pipeline.pkl
#
# Paths to configure (edit to match your cluster layout):
#   CICERO_REPO   — path to cloned diplomacy_cicero repo
#   WORK          — parent of your friction_cicero working directory
#   SIF           — path to the Cicero apptainer .sif image
#   DATA_DIR      — host path to mount at /data (meta_diplomacy_dataset)
#   LOG_DIR       — where SLURM stdout/stderr are written
# ────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=stance_rl
#SBATCH --output=logs/stance_rl_out.%j
#SBATCH --error=logs/stance_rl_err.%j
#SBATCH --time=24:00:00
#SBATCH --mem=80GB
#SBATCH --gres=gpu:rtxa5000:2
# Edit partition/account/qos for your cluster:
#SBATCH --qos=scavenger
#SBATCH --partition=scavenger
#SBATCH --account=scavenger

# ── Cluster-specific paths ─────────────────────────────────────────────────
# Set these to match your cluster layout, or export them before calling sbatch.
CICERO_REPO=${CICERO_REPO:-/path/to/diplomacy_cicero}
WORK=${WORK:-/path/to/working_dir}          # parent of friction_cicero/
SIF=${SIF:-$CICERO_REPO/diplomacy_cicero_latest.sif}
DATA_DIR=${DATA_DIR:-/path/to/meta_diplomacy_dataset/data}

export CUDA_VISIBLE_DEVICES=0,1

# ── Training env vars (set via environment before sbatch) ──────────────────
STAGE=${STAGE:-5}
MODEL_VERSION=${MODEL_VERSION:-v1}
GOAL_INTERVAL=${GOAL_INTERVAL:-2}
EXP_NAME=${EXP_NAME:-}
LSTM_ADAPTER_PATH=${LSTM_ADAPTER_PATH:-}
FINE_TUNE_ADAPTER=${FINE_TUNE_ADAPTER:-}
LSTM_LORA_PATH=${LSTM_LORA_PATH:-}
FINE_TUNE_LORA=${FINE_TUNE_LORA:-}
LSTM_FULL_TUNER_PATH=${LSTM_FULL_TUNER_PATH:-}
FINE_TUNE_FULL=${FINE_TUNE_FULL:-}
FT_D1_REWARD_WEIGHT=${FT_D1_REWARD_WEIGHT:-}

# Auto-detect v5 pipeline path from SL output directory if not set explicitly.
# Override with V5_PIPELINE=<path> if your pipeline lives elsewhere.
if [ -z "${V5_PIPELINE:-}" ]; then
    V5_PIPELINE="fairdiplomacy_external/out/stance_train/SL/${MODEL_VERSION}/v5_pipeline.pkl"
fi

GAME_COMMAND="python fairdiplomacy_external/run_phase3_train.py \
    --stage $STAGE \
    --model_version $MODEL_VERSION \
    --goal_interval $GOAL_INTERVAL \
    --rl_powers FRANCE ENGLAND GERMANY \
    --v5_pipeline_path $V5_PIPELINE \
    ${EXP_NAME:+--exp_name $EXP_NAME} \
    ${LSTM_ADAPTER_PATH:+--lstm_adapter_path $LSTM_ADAPTER_PATH} \
    ${FINE_TUNE_ADAPTER:+--fine_tune_lstm_adapter} \
    ${LSTM_LORA_PATH:+--lstm_lora_path $LSTM_LORA_PATH} \
    ${FINE_TUNE_LORA:+--fine_tune_lstm_lora} \
    ${LSTM_FULL_TUNER_PATH:+--lstm_full_tuner_path $LSTM_FULL_TUNER_PATH} \
    ${FINE_TUNE_FULL:+--fine_tune_lstm_full} \
    ${FT_D1_REWARD_WEIGHT:+--ft_d1_reward_weight $FT_D1_REWARD_WEIGHT}"

# Other μ^lo options (uncomment one to use):
#   ${GAME_COMMAND} --constrained_decoding        # cd1: ConstrainedDecoder
#   ${GAME_COMMAND} --constrained_decoding2       # cd2: BP-pool hard filter
#   ${GAME_COMMAND} --fine_tune_lo                # soft MLP reranker
#   ${GAME_COMMAND} --lo_reranker_sl_path fairdiplomacy_external/out/stance_train/SL/lo/lo_reranker.pt

cd "$CICERO_REPO"

apptainer run --nv \
  --bind "$DATA_DIR":/data \
  --bind "$WORK/friction_cicero/fairdiplomacy_external":/diplomacy_cicero/fairdiplomacy_external \
  --bind "$WORK/friction_cicero/logs":/diplomacy_cicero/logs \
  --bind "$WORK/friction_cicero/fairdiplomacy/agents":/diplomacy_cicero/fairdiplomacy/agents \
  --bind "$CICERO_REPO/agents":/diplomacy_cicero/conf/common/agents \
  --bind "$CICERO_REPO/gpt2":/usr/local/lib/python3.7/site-packages/data/gpt2 \
  --bind "$CICERO_REPO/models":/diplomacy_cicero/models \
  --pwd /diplomacy_cicero \
  "$SIF" \
  bash -c "$GAME_COMMAND"
