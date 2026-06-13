# Stance-Conditioned Diplomacy Agent — Training & Evaluation

This directory contains code for training and evaluating a hierarchical stance-conditioned agent that plays the board game Diplomacy. The agent extends [Cicero](https://github.com/facebookresearch/diplomacy_cicero) with a learned relationship model that tracks how allied or hostile each opponent is (their *stance*) and uses that signal to guide both high-level strategy and low-level order selection.

## License

This directory is licensed under **AGPLv3**, separately from the rest of the repository (which uses MIT). This is because it incorporates parts of the [diplomacy](https://github.com/diplomacy/diplomacy) library (board rendering, order formatting for webdiplomacy.net), which is itself AGPLv3. See [LICENSE](LICENSE).

---

## Overview

The agent is hierarchical:

- **μ^hi (high-level policy):** at each movement phase, predicts target stances *α\_next ∈ [0,1]* for every opponent — 1 = full ally, 0 = full enemy — given the current board state, current stances, and recent message history.
- **μ^lo (low-level policy):** given the stance targets, selects or re-ranks the orders proposed by Cicero's underlying search.

Training proceeds in two stages:

1. **Supervised Learning (SL):** μ^hi is pre-trained to imitate stance shifts observed in human-annotated games. Optionally, a lightweight μ^lo adapter is trained by supervised imitation of human orders.
2. **Reinforcement Learning (RL):** μ^hi (and optionally μ^lo) are fine-tuned via REINFORCE/PPO in self-play against Cicero opponents. The reward is the final supply-centre count.

---

## Directory Structure

```
fairdiplomacy_external/
├── run_phase3_train.py          # Entry point: RL training (Stage 1 / 4 / 5 / 6)
├── run_bots_with_SL_training.py # Entry point: SL pre-training for μ^hi (+ optional μ^lo)
├── finetune_lstm_adapter.py     # Entry point: SL fine-tuning of μ^lo LSTM adapters
├── eval_sl_models.py            # Entry point: offline evaluation of all stance models
├── eval_llm_models.py           # Entry point: LLM comparison evaluation (no Cicero needed)
│
├── run_bots_with_stance_training.py  # Core RL training loop (imported by run_phase3_train)
├── stance_policy_nets.py        # All network architectures (μ^hi variants, μ^lo, encoders)
├── cicero_lora.py               # μ^lo LSTM adapter / tuner implementations
├── cicero_stance.py             # Action-based stance heuristic (baseline)
├── cicero_baseline_bots.py      # Bot wrappers used as opponents during training
├── v5_convokit_features.py      # Convokit dialogue features (v5 model variant)
│
├── amr_utils/                   # AMR-based move extraction from natural-language messages
│   ├── amr_to_dict.py
│   ├── amr_moves.py
│   └── mapping_province.json
│
├── run_bots.py                  # Head-to-head bot matchup utility
├── run_cicero_side.py           # Cicero + LLM game runner
├── run_llm_agent.py             # Standalone LLM game agent
├── llm_game_utils.py            # LLM game utilities
├── game_to_html.py              # Convert game JSON → interactive HTML
│
├── webdip_api.py                # WebDiplomacy.net online play API
├── daide_utils.py               # DAIDE order formatting for webdiplomacy
├── mila_api_advisor.py          # MILA API bot wrappers
├── mila_api_friction_advisor.py
├── mila_api_player.py
│
├── friction/                    # BERT-based friction/hostility classifier (not related to this project)
│   ├── train_bert.py
│   ├── eval_bert.py
│   └── utils.py
│
├── scripts/                          # SLURM and interactive launch scripts
│   ├── sbatch_stance_train.sh        # RL training (wraps run_phase3_train.py)
│   ├── sbatch_sl_train.sh            # SL pre-training (wraps run_bots_with_SL_training.py)
│   ├── sbatch_sl_finetune_adapter.sh # LSTM adapter SL fine-tuning (wraps finetune_lstm_adapter.py)
│   ├── sbatch_baseline_bots.sh       # Bot evaluation via SLURM (wraps run_bots.py)
│   ├── sbatch_eval_sl.sh             # Offline SL evaluation via SLURM
│   ├── sbatch_eval_llm.sh            # Offline LLM evaluation via SLURM (no GPU)
│   ├── sbatch_llm_vs_rl.sh           # LLM vs RL live evaluation — Terminal A via SLURM
│   ├── run_rl_train.sh               # Interactive RL training with tee logging
│   ├── run_baseline_bots.sh          # Interactive bot evaluation with tee logging
│   ├── run_llm_vs_rl_cicero_side.sh  # LLM vs RL live evaluation — Terminal A interactive
│   └── run_llm_vs_rl_llm_side.sh     # LLM vs RL live evaluation — Terminal B (outside container)
│
├── out/                         # Training and evaluation outputs (not committed)
│   └── stance_train/
│       ├── SL/                  # SL checkpoints: SL/<model_version>/sl_policy.pt
│       └── RL_<model_version>/  # RL checkpoints: RL_<mv>/<exp_name>.pt

```

---

## Prerequisites

### Environment

All training and bot-evaluation scripts must run **inside the Cicero apptainer container** on a machine with a GPU. The container provides the `fairdiplomacy`, `parlai_diplomacy`, and `heyhi` packages. Two scripts run *outside* the container: `eval_llm_models.py` and `run_llm_agent.py` (the LLM side of the live game evaluation).

> **Container mount point:** The container mounts the repo at `/diplomacy_cicero/`. The Cicero agent loader functions in `run_bots_with_stance_training.py` reference config files via this absolute path (e.g. `/diplomacy_cicero/conf/common/agents/cicero_stance.prototxt`). All other paths (checkpoints, game data, outputs) use paths relative to the repo root, so they work regardless of the mount point as long as you run from the repo root.

### SLURM launch scripts

All `scripts/sbatch_*.sh` scripts wrap the apptainer invocation for SLURM. The `scripts/run_*.sh` scripts are equivalent interactive versions that run directly on a GPU node (e.g. after `srun --pty bash`) and capture output with `tee`. Before using any of these, set four cluster-specific variables by editing the scripts or exporting them in your shell:

```bash
export CICERO_REPO=/path/to/diplomacy_cicero   # cloned Cicero repo + .sif image
export WORK=/path/to/working_dir               # parent of friction_cicero/
export SIF=$CICERO_REPO/diplomacy_cicero_latest.sif
export DATA_DIR=/path/to/meta_diplomacy_dataset/data
```

Also create the log directory expected by the SLURM directives:

```bash
mkdir -p logs
```

### Dependencies

```bash
pip install -r fairdiplomacy_external/requirements.txt
```

### Cicero model files

Training loads Cicero's pre-trained models via config files already present in the repo:

| Role | Config |
|------|--------|
| No-press (board encoder, μ^lo base) | `conf/common/agents/cicero_nopress.prototxt` |
| Press (BART message encoder, μ^lo with dialogue) | `conf/common/agents/cicero_stance.prototxt` |

These are loaded automatically; no extra download is needed beyond the standard Cicero setup.

### Annotated game data

Human-annotated Diplomacy games are required for SL training and offline evaluation. Each JSON file must contain:

| Key | Description |
|-----|-------------|
| `stance_history` | `{phase: {power: {opponent: int 1-5}}}` — human stance labels (1=hostile … 5=allied) |
| `order_history`  | `{phase: {power: [order_str]}}` |
| `message_history`| `{phase: [{sender, recipient, message, ...}]}` |
| `state_history`  | `{phase: {units, centers, ...}}` |
| `is_bot`         | `{power: {target: bool}}` — which powers are human-controlled |

Optionally, a second set of games in the "new-format" (from a newer annotation pipeline) can be merged via `--new_game_dir`.

---

## Training

### Step 1 — Supervised Learning pre-training for μ^hi

`run_bots_with_SL_training.py` trains the high-level policy to imitate human stance shifts in logit space:

```
L_SL = -log π_θ(Δα* | s, α, lang)
```

where `Δα* = logit(α_next) − logit(α_cur)` is the observed stance shift.

**Basic usage (v1 model, hand-crafted board + AMR feedback):**

```bash
python fairdiplomacy_external/run_bots_with_SL_training.py \
    --game_dir   /path/to/annotated_games \
    --out_dir    fairdiplomacy_external/out/stance_train \
    --model_version v1 \
    --num_epochs 30 \
    --batch_size 32 \
    --lr         1e-3
```

**Output:**
```
out/stance_train/SL/v1/sl_policy.pt          ← μ^hi checkpoint
out/stance_train/SL/v1/game_cache/           ← cached SLExample tensors
```

**Model versions:**

| Version | Board features | Language features | Notes |
|---------|---------------|-------------------|-------|
| `v1` | Hand-crafted (256 dim) | AMR (63 dim) | Lightweight MLP baseline |
| `v2_mlp` | Cicero board (240 dim) | AMR (63 dim) | MLP with richer board |
| `v2_transformer` | Hand-crafted (256 dim) | AMR (63 dim) | Transformer over 7 powers |
| `v3_text` | Hand-crafted (256 dim) | BART text (7×2048) | Transformer + raw text |
| `v4_cicero_text` | Cicero board (240 dim) | BART text (7×2048) | Full Cicero features (requires GPU) |
| `v5_convokit` | Hand-crafted (256 dim) | AMR + Convokit (329 dim) | Convokit dialogue signals |
| `v5_convokit_no_AMR` | Cicero board (240 dim) | Convokit (266 dim) | Best single-model variant |

> **Note:** Models using `v4_cicero_text` or `v5_convokit*` require GPU and load Cicero's BART or board encoder at cache-build time.

**Optional: also train μ^lo reranker (LowerLevelPolicy):**

```bash
python fairdiplomacy_external/run_bots_with_SL_training.py \
    --game_dir /path/to/annotated_games \
    --model_version v1 \
    --train_lo \
    --lo_n_pool 16 \
    --lo_epochs 20
```

Output: `out/stance_train/SL/lo/lo_reranker.pt`

**Optional: use additional new-format games:**

```bash
python fairdiplomacy_external/run_bots_with_SL_training.py \
    --game_dir     /path/to/old_format_games \
    --new_game_dir /path/to/new_format_games \
    --new_game_limit 100 \
    --model_version v5_convokit_no_AMR
```

---

### Step 2 (optional) — SL fine-tuning of μ^lo LSTM adapter

`finetune_lstm_adapter.py` trains a lightweight adapter that adjusts Cicero's LSTM decoder logits based on the current stance. Cicero's parameters stay frozen throughout; only the adapter is trained.

Three adapter variants are available:

| Flag | Class | Params | Use with RL |
|------|-------|--------|-------------|
| *(default)* | `StanceLSTMAdapter` | ~300 | `--lstm_adapter_path` |
| `--use_tuner` | `CiceroLSTMTuner` | ~6K | `--lstm_lora_path` |
| `--ft_lora_2` | `CiceroDecoderTuner` | ~40K | `--lstm_lora_path` |
| `--ft_lstm` | `CiceroFullTuner` | ~2M | `--lstm_full_tuner_path` |

**Train the default adapter (~300 params):**

```bash
python fairdiplomacy_external/finetune_lstm_adapter.py \
    --game_dir  /path/to/annotated_games \
    --split     train \
    --out_path  fairdiplomacy_external/out/stance_train/lstm_adapter.pt \
    --n_epochs  10 \
    --lr        1e-3
```

**Train CiceroLSTMTuner (~6K params, recommended):**

```bash
python fairdiplomacy_external/finetune_lstm_adapter.py \
    --game_dir  /path/to/annotated_games \
    --split     train \
    --out_path  fairdiplomacy_external/out/stance_train/lstm_tuner.pt \
    --use_tuner \
    --n_epochs  10
```

**Train CiceroFullTuner (~2M params, unfrozen LSTM):**

```bash
python fairdiplomacy_external/finetune_lstm_adapter.py \
    --game_dir  /path/to/annotated_games \
    --split     train \
    --out_path  fairdiplomacy_external/out/stance_train/lstm_full_tuner.pt \
    --ft_lstm \
    --n_epochs  5 \
    --accum_steps 16
```

---

### Step 3 — RL training

`run_phase3_train.py` is the single entry point for all RL training stages, called via `scripts/sbatch_stance_train.sh`. It calls `train_hierarchical_stance_agent()` from `run_bots_with_stance_training.py` which runs self-play episodes, collects trajectories, and updates μ^hi (and optionally μ^lo) with REINFORCE/PPO.

**Stage overview:**

| Stage | Description | Opponents | Loads from |
|-------|-------------|-----------|------------|
| 1 | μ^hi only, no press | Pushover bots | *(random init)* |
| 4 | μ^hi + μ^lo + press dialogue | Mixed Cicero/pushover | `SL/<mv>/sl_policy.pt` |
| 5 | μ^hi + μ^lo + press, full Cicero opponents | Press Cicero | `SL/<mv>/sl_policy.pt` |
| 6 | Self-play continuation | Stage-5 checkpoint | `RL_<mv>/fullexp5-press-<mv>.pt` |

**Checkpoints are written to:**
```
out/stance_train/RL_<model_version>/<exp_name>.pt
out/stance_train/<exp_name>.json          ← per-episode training log
```

The sbatch script passes env vars directly to `run_phase3_train.py`:

| Env var | Script flag | Default |
|---------|-------------|---------|
| `STAGE` | `--stage` | `5` |
| `MODEL_VERSION` | `--model_version` | `v1` |
| `GOAL_INTERVAL` | `--goal_interval` | `2` |
| `EXP_NAME` | `--exp_name` | *(auto-generated)* |
| `LSTM_ADAPTER_PATH` | `--lstm_adapter_path` | *(disabled)* |
| `FINE_TUNE_ADAPTER=1` | `--fine_tune_lstm_adapter` | *(disabled)* |
| `LSTM_LORA_PATH` | `--lstm_lora_path` | *(disabled)* |
| `FINE_TUNE_LORA=1` | `--fine_tune_lstm_lora` | *(disabled)* |
| `LSTM_FULL_TUNER_PATH` | `--lstm_full_tuner_path` | *(disabled)* |
| `FINE_TUNE_FULL=1` | `--fine_tune_lstm_full` | *(disabled)* |
| `FT_D1_REWARD_WEIGHT` | `--ft_d1_reward_weight` | *(disabled)* |

The script always trains FRANCE + ENGLAND + GERMANY with the shared policy.

#### Stage 1 — baseline (μ^hi only, pushover opponents)

```bash
STAGE=1 MODEL_VERSION=v1 \
  sbatch scripts/sbatch_stance_train.sh
```

Output: `out/stance_train/RL_v1/fullexp1-gae.pt`

#### Stage 4 — press enabled, SL warm-start

```bash
STAGE=4 MODEL_VERSION=v1 \
  sbatch scripts/sbatch_stance_train.sh
```

Loads: `out/stance_train/SL/v1/sl_policy.pt`  
Output: `out/stance_train/RL_v1/fullexp4-press-v1.pt`

#### Stage 5 — full Cicero press opponents (main training stage)

```bash
STAGE=5 MODEL_VERSION=v5_convokit_no_AMR \
  sbatch scripts/sbatch_stance_train.sh
```

Loads: `out/stance_train/SL/v5_convokit_no_AMR/sl_policy.pt`  
Output: `out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR.pt`

> For v5 models the script reads the v5 pipeline automatically from  
> `out/stance_train/SL/v5_convokit_no_AMR/v5_pipeline.pkl` (built during SL training).

#### Stage 5 — with goal interval override

```bash
STAGE=5 MODEL_VERSION=v5_convokit_no_AMR GOAL_INTERVAL=1 \
  sbatch scripts/sbatch_stance_train.sh
```

Output: `out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR_c1.pt`

#### Stage 6 — self-play continuation

```bash
STAGE=6 MODEL_VERSION=v5_convokit_no_AMR \
  sbatch scripts/sbatch_stance_train.sh
```

Loads: `out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR.pt`  
Output: `out/stance_train/RL_v5_convokit_no_AMR/fullexp6-selfplay-v5_convokit_no_AMR.pt`

#### μ^lo variants during RL

The μ^lo variant is selected by setting the corresponding env var pair (path + fine-tune flag):

```bash
# CiceroFullTuner: SL pre-trained + RL fine-tuned with d1 penalty:
LSTM_FULL_TUNER_PATH=fairdiplomacy_external/out/stance_train/lstm_full_tuner_best.pt \
FINE_TUNE_FULL=1 \
FT_D1_REWARD_WEIGHT=1.0 \
GOAL_INTERVAL=1 \
MODEL_VERSION=v5_convokit_no_AMR \
STAGE=5 \
  sbatch scripts/sbatch_stance_train.sh

# CiceroLSTMTuner: SL pre-trained + RL fine-tuned:
LSTM_LORA_PATH=fairdiplomacy_external/out/stance_train/lstm_tuner_best.pt \
FINE_TUNE_LORA=1 \
MODEL_VERSION=v5_convokit_no_AMR \
STAGE=5 \
  sbatch scripts/sbatch_stance_train.sh

# StanceLSTMAdapter: SL pre-trained + RL fine-tuned:
LSTM_ADAPTER_PATH=fairdiplomacy_external/out/stance_train/lstm_adapter_best.pt \
FINE_TUNE_ADAPTER=1 \
MODEL_VERSION=v5_convokit_no_AMR \
STAGE=5 \
  sbatch scripts/sbatch_stance_train.sh
```

To use constrained decoding or the soft reranker, edit `sbatch_stance_train.sh` directly and uncomment the relevant flag in `GAME_COMMAND` (see the commented lines in that script).

When an adapter is RL fine-tuned, it is saved alongside the main checkpoint:
```
out/stance_train/RL_<mv>/<exp_name>_adapter.pt
out/stance_train/RL_<mv>/<exp_name>_lora.pt
out/stance_train/RL_<mv>/<exp_name>_full_tuner.pt
```

#### Multi-power training

By default, only FRANCE is trained with the shared policy. To train multiple powers simultaneously:

```bash
# Train FRANCE, ENGLAND, GERMANY together:
python fairdiplomacy_external/run_phase3_train.py \
    --stage 5 \
    --model_version v5_convokit_no_AMR \
    --rl_powers FRANCE ENGLAND GERMANY

# Train all 7 powers:
python fairdiplomacy_external/run_phase3_train.py \
    --stage 5 \
    --model_version v5_convokit_no_AMR \
    --rl_powers ALL
```

#### Key hyperparameters

All hyperparameters below are set to their default values in `run_phase3_train.py`. Edit that file or the `train_hierarchical_stance_agent()` call to change them.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `learning_rate` | 1e-4 | μ^hi policy gradient LR |
| `value_lr` | 3e-3 | Value network LR |
| `lo_lr` | 1e-4 | μ^lo reranker LR |
| `gamma` | 0.99 | Discount factor |
| `lambda1` | 0.9 | GAE λ for μ^hi |
| `lambda2` | 1.0 | GAE λ for value |
| `entropy_coef` | 1e-3 | Entropy bonus coefficient |
| `goal_interval` | 2 | Phases between μ^hi goal updates |
| `n_action_samples` | 10 | Cicero BP candidate pool size |
| `rollout_horizon` | 2 | Phases lookahead per rollout |
| `num_episodes` | 50 | Training episodes (stage 5) |
| `max_phases` | 30 | Max phases per episode |

---

## Evaluation

### Offline SL evaluation — `eval_sl_models.py`

Evaluates stance prediction accuracy and order agreement on held-out annotated games. Runs **inside the container** (GPU required for v4/v5 models).

**Evaluate all default SL models on the test split:**

```bash
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir       /path/to/annotated_games \
    --out_dir        fairdiplomacy_external/out/stance_train/SL \
    --log_csv        fairdiplomacy_external/out/eval_sl_detail.csv \
    --model_versions v1 v4_cicero_text v5_convokit_no_AMR \
    --split          test
```

**Also evaluate RL checkpoints:**

```bash
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir    /path/to/annotated_games \
    --out_dir     fairdiplomacy_external/out/stance_train/SL \
    --rl_out_dir  fairdiplomacy_external/out/stance_train \
    --rl_models   v5_convokit_no_AMR:fullexp5-press-v5_convokit_no_AMR \
    --split       test
```

**Evaluate μ^lo policy (lo_reranker or adapter):**

```bash
# Soft reranker:
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir  /path/to/annotated_games \
    --out_dir   fairdiplomacy_external/out/stance_train/SL \
    --lo_ckpt   fairdiplomacy_external/out/stance_train/SL/lo/lo_reranker.pt \
    --lo_top_k  10

# LSTM adapter:
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir          /path/to/annotated_games \
    --out_dir           fairdiplomacy_external/out/stance_train/SL \
    --lstm_adapter_path fairdiplomacy_external/out/stance_train/lstm_adapter.pt

# LSTM tuner (LoRA):
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir        /path/to/annotated_games \
    --out_dir         fairdiplomacy_external/out/stance_train/SL \
    --lstm_lora_path  fairdiplomacy_external/out/stance_train/lstm_tuner.pt

# Full tuner:
python fairdiplomacy_external/eval_sl_models.py \
    --game_dir              /path/to/annotated_games \
    --out_dir               fairdiplomacy_external/out/stance_train/SL \
    --lstm_full_tuner_path  fairdiplomacy_external/out/stance_train/lstm_full_tuner.pt
```

**Output CSV columns** (`--log_csv`):

| Column | Description |
|--------|-------------|
| `model` | Model version identifier |
| `game_id`, `phase`, `power`, `opponent` | Row key |
| `alpha_cur` | Current stance (0–1) |
| `alpha_next` | Next-phase human stance (ground truth) |
| `alpha_next_pred` | Model-predicted next stance |
| `cicero_stance_pred` | Action-based heuristic stance (baseline) |
| `delta_actual`, `delta_pred` | Logit-space stance shifts |
| `pred_std` | Predicted uncertainty (Gaussian σ) |
| `err_alpha` | \|α\_pred − α\_next\| |
| `direction_ok` | 1 if Δα sign matches human |
| `step_nll` | Negative log-likelihood |

A separate per-move CSV is written for each μ^lo variant, containing:
`human_orders`, `cicero_top1`, `<method>_chosen`, `agrees_human`, `agrees_cicero`, per-power conflict columns.

---

### LLM comparison evaluation — `eval_llm_models.py`

Runs **outside the container** using OpenRouter. No Cicero or PyTorch dependency.

```bash
export OPENROUTER_API_KEY=sk-or-...
python fairdiplomacy_external/eval_llm_models.py \
    --game_dir /path/to/annotated_games \
    --split    test \
    --model    openai/gpt-4o \
    --mode     zero_shot \
    --log_csv  fairdiplomacy_external/out/eval_llm_gpt4o.csv
```

**Options:**

| Flag | Values | Description |
|------|--------|-------------|
| `--model` | `openai/gpt-4o`, `anthropic/claude-opus-4`, … | OpenRouter model ID |
| `--mode` | `zero_shot`, `chain_of_thought` | Prompt format |
| `--split` | `train`, `val`, `test`, `all` | Evaluation split |

**Output CSV columns:**

| Column | Description |
|--------|-------------|
| `llm_agrees_human` | 1 if LLM order set == human orders (exact match) |
| `stance_mae` | Mean \|llm\_α − human\_α\| across opponents |
| `stance_parsed` | 1 if LLM returned parseable stance JSON |

---

## Bot game evaluation — `run_bots.py`

`scripts/sbatch_baseline_bots.sh` runs `run_bots.py` inside the container. All CLI flags are forwarded verbatim. Two evaluation modes are available.

### Head-to-head SoS matrix

Runs every agent kind against every other and records the mean Sum-of-Squares (SoS) score. Use this to get an overview of how a focal agent compares to baselines across all positions.

Built-in agent kinds: `random`, `searchbot`, `diplodocus_high`, `cicero_nopress`, `static_ally`, `stance_penalty`, `lstm_lora`, `lstm_ft`, `cd2`, `full_tuner`.

```bash
sbatch scripts/sbatch_baseline_bots.sh \
  --run-type  h2h \
  --focal     lstm_lora \
  --focal-power FRANCE \
  --n-games   10 \
  --max-phases 15 \
  --output /diplomacy_cicero/fairdiplomacy_external/out/lstm_lora_h2h.json \
  --intermediate-dir /diplomacy_cicero/fairdiplomacy_external/out/lstm_lora_h2h_intermediate
```

Output: `out/lstm_lora_h2h.json` — JSON with a `matrix` key mapping `focal → opponent_kind → mean_sos`.

### Group evaluation

Evaluates the focal agent against three difficulty tiers (weak / medium / strong) and reports mean SoS, mean supply centres, and win rate per group.

```bash
sbatch scripts/sbatch_baseline_bots.sh \
  --run-type  group \
  --focal     lstm_lora \
  --focal-power FRANCE \
  --n-games   10 \
  --max-phases 15 \
  --output /diplomacy_cicero/fairdiplomacy_external/out/group_eval_lstm_lora.json \
  --intermediate-dir /diplomacy_cicero/fairdiplomacy_external/out/group_eval_lstm_lora_intermediate
```

Output: `out/group_eval_lstm_lora.json` — JSON with a `groups` key containing `{weak, medium, strong}` → `{mean_sos, mean_centers, win_rate}`.

> **Note:** Output paths beginning with `/diplomacy_cicero/` refer to paths inside the container, which maps to your `$WORK/friction_cicero/fairdiplomacy_external` on the host. Intermediate JSON files are written per-matchup so a job can be restarted without replaying completed games.

---

## LLM vs RL live game evaluation

Live games where one or more powers are played by a frontier LLM and the rest by the RL agent (or plain Cicero). This requires two processes communicating through a shared IPC directory.

**Terminal A** (Cicero/dipcc side) runs `run_cicero_side.py` inside the container and writes game states to `IPC_DIR`. **Terminal B** (LLM side) runs `run_llm_agent.py` *outside* the container, polls the IPC directory, calls the LLM API, and writes orders back.

### Three scenarios

| Scenario | Powers | Command |
|----------|--------|---------|
| A — 1 RL vs 6 LLMs | RL controls FRANCE (default), LLM controls all others | `RL_POWERS="FRANCE"` (default) |
| B — 1 LLM vs 6 RLs | LLM controls FRANCE, RL controls all others | `LLM_POWERS="FRANCE"` |
| C — 1 RL vs 6 Ciceros | RL controls FRANCE, plain Cicero plays all others | `CICERO_ONLY=1` |

Scenario C requires only Terminal A (no LLM API needed).

### Step 1 — Start Terminal A (Cicero side)

Via SLURM:

```bash
# Scenario A (default)
CHECKPOINT=fairdiplomacy_external/out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR.pt \
  sbatch scripts/sbatch_llm_vs_rl.sh

# Scenario B
LLM_POWERS="FRANCE" \
CHECKPOINT=fairdiplomacy_external/out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR.pt \
  sbatch scripts/sbatch_llm_vs_rl.sh
```

Or interactively (after `srun --pty bash` on a GPU node):

```bash
CHECKPOINT=fairdiplomacy_external/out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR.pt \
  bash scripts/run_llm_vs_rl_cicero_side.sh
```

### Step 2 — Start Terminal B (LLM side)

Runs outside the container; requires the provider's Python package (`anthropic`, `openai`, etc.).

```bash
# Claude (default)
PROVIDER=claude MODEL=claude-opus-4-7 \
  bash scripts/run_llm_vs_rl_llm_side.sh

# GPT-4o with chain-of-thought
PROVIDER=openai MODEL=gpt-4o MODE=chain_of_thought \
  bash scripts/run_llm_vs_rl_llm_side.sh

# Local Llama
PROVIDER=llama MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct \
  bash scripts/run_llm_vs_rl_llm_side.sh
```

### Key environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CHECKPOINT` | `out/stance_train/fullexp5-press-v5_convokit_no_AMR.pt` | RL checkpoint path |
| `V5_PIPELINE` | `out/stance_train/v5_pipeline.pkl` | ConvokitPipeline (v5 models only) |
| `RL_POWERS` | `FRANCE` | Space-separated powers using the RL agent |
| `LLM_POWERS` | — | Space-separated powers using the LLM; overrides `RL_POWERS` |
| `CICERO_ONLY` | — | Non-empty → all non-RL powers use plain Cicero |
| `MAX_PHASES` | `30` | Maximum game phases |
| `TIMEOUT` | `60` | Seconds to wait for LLM orders before Cicero fallback |
| `D1_MODE` | `rollout` | `proxy` (fast) or `rollout` (accurate) |
| `PROVIDER` | `claude` | LLM provider: `openai` / `claude` / `gemini` / `llama` |
| `MODEL` | `claude-opus-4-7` | Provider model ID or HF model path |
| `MODE` | `cicero_filter` | Prompt mode: `zero_shot` / `chain_of_thought` / `cicero_filter` |
| `IPC_DIR` | `$WORK/friction_cicero/llm_eval_ipc` | Shared directory; must match between Terminal A and B |

---

## Visualising games

Convert a game JSON to an interactive HTML board:

```bash
python fairdiplomacy_external/game_to_html.py \
    /path/to/game.json \
    -o game.html
```

---

## Output file summary

```
out/stance_train/
├── SL/
│   ├── <model_version>/
│   │   ├── sl_policy.pt          ← μ^hi checkpoint (keys: policy_net, model_version, epoch, val_loss)
│   │   ├── game_cache/           ← cached SLExample tensors (auto-built, safe to delete)
│   │   └── v5_pipeline.pkl       ← fitted ConvokitPipeline (v5 variants only)
│   └── lo/
│       └── lo_reranker.pt        ← μ^lo MLP reranker (key: lo_reranker)
├── lstm_adapter.pt               ← StanceLSTMAdapter SL checkpoint
├── lstm_tuner.pt                 ← CiceroLSTMTuner SL checkpoint
├── lstm_full_tuner.pt            ← CiceroFullTuner SL checkpoint
└── RL_<model_version>/
    ├── <exp_name>.pt             ← μ^hi RL checkpoint (keys: policy_net, value_net, lo_reranker, episode)
    ├── <exp_name>_adapter.pt     ← μ^lo adapter RL checkpoint (if --fine_tune_lstm_adapter)
    ├── <exp_name>_lora.pt        ← μ^lo LoRA RL checkpoint (if --fine_tune_lstm_lora)
    └── <exp_name>_full_tuner.pt  ← μ^lo full tuner RL checkpoint (if --fine_tune_lstm_full)
```

Training logs (per-episode supply-centre counts, policy loss, value loss) are written to:
```
out/stance_train/<exp_name>.json
```

---

## Trained Checkpoints

All paths below are **host paths** under `$WORK/friction_cicero/fairdiplomacy_external/`. Inside the container they are under `/diplomacy_cicero/fairdiplomacy_external/`.

### SL pre-trained μ^hi (Step 1)

| Model version | Checkpoint | Training command |
|---|---|---|
| `v4_cicero_text` | `out/stance_train/SL/v4_cicero_text/sl_policy.pt` | `MODEL_VERSION=v4_cicero_text sbatch scripts/sbatch_sl_train.sh` |
| `v5_convokit_no_AMR` | `out/stance_train/SL/v5_convokit_no_AMR/sl_policy.pt` | `MODEL_VERSION=v5_convokit_no_AMR sbatch scripts/sbatch_sl_train.sh` |
| `v5_convokit` | `out/stance_train/SL/v5_convokit/sl_policy.pt` | `MODEL_VERSION=v5_convokit sbatch scripts/sbatch_sl_train.sh` |

ConvokitPipeline (required for `v5_convokit*` RL training):
- `out/stance_train/SL/v5_convokit_no_AMR/v5_pipeline.pkl`
- `out/stance_train/SL/v5_convokit/v5_pipeline.pkl`

### SL fine-tuned μ^lo LSTM adapters (Step 2)

| Adapter | Checkpoint | Best checkpoint | Training command |
|---|---|---|---|
| `CiceroFullTuner` (~2M params) | `out/stance_train/lstm_full_tuner.pt` | `out/stance_train/lstm_full_tuner_best.pt` | `ADAPTER_TYPE=full_tuner sbatch scripts/sbatch_sl_finetune_adapter.sh` |
| `CiceroLSTMTuner` (~6K params) | `out/stance_train/lstm_tuner.pt` | `out/stance_train/lstm_tuner_best.pt` | `ADAPTER_TYPE=tuner sbatch scripts/sbatch_sl_finetune_adapter.sh` |
| `StanceLSTMAdapter` (~300 params) | `out/stance_train/lstm_adapter.pt` | `out/stance_train/lstm_adapter_best.pt` | `ADAPTER_TYPE=adapter sbatch scripts/sbatch_sl_finetune_adapter.sh` |

### RL fine-tuned checkpoints (Step 3)

All runs use `MODEL_VERSION=v5_convokit_no_AMR`, `STAGE=5`. `_best.pt` = highest mean SoS episode. `n_eps` = number of completed training episodes. Mean SoS and best SoS are the focal-power SoS share averaged over the game (1/7 ≈ 14.3% is equilibrium).

**μ^hi only (frozen Cicero μ^lo, no adapter)**

| Experiment | Powers | Goal interval | n_eps | Last-5 mean SoS | Best SoS | Checkpoint | Training command |
|---|---|---|---|---|---|---|---|
| `fullexp5-press-v5_convokit_no_AMR` | FRANCE | 2 | 50 | 0.183 | **0.494** | `RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR_best.pt` | `STAGE=5 MODEL_VERSION=v5_convokit_no_AMR sbatch scripts/sbatch_stance_train.sh` |
| `fullexp5-press-v5_convokit_no_AMR_c1` | FRANCE | 1 | 48 | 0.137 | 0.401 | `RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR_c1_best.pt` | `STAGE=5 MODEL_VERSION=v5_convokit_no_AMR GOAL_INTERVAL=1 sbatch scripts/sbatch_stance_train.sh` |
| `fullexp5-press-v5_convokit_no_AMR-3p` | FRA+ENG+GER | 2 | 50 | 0.148 | 0.231 | `RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR-3p_best.pt` | `STAGE=5 MODEL_VERSION=v5_convokit_no_AMR sbatch scripts/sbatch_stance_train.sh` (3-power default) |
| `fullexp5-press-v5_convokit_no_AMR-3p_c1` | FRA+ENG+GER | 1 | 50 | 0.159 | 0.244 | `RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR-3p_c1_best.pt` | `STAGE=5 MODEL_VERSION=v5_convokit_no_AMR GOAL_INTERVAL=1 sbatch scripts/sbatch_stance_train.sh` |

**μ^hi + fine-tuned MLP reranker (μ^lo = `--fine_tune_lo`)**

| Experiment | Powers | n_eps | Last-5 mean SoS | Best SoS | Checkpoint |
|---|---|---|---|---|---|
| `fullexp5-...-fine_tune_lo` | FRANCE | 21 | 0.106 | 0.260 | `RL_.../fullexp5-press-v5_convokit_no_AMR-fine_tune_lo_best.pt` |
| `fullexp5-...-fine_tune_lo_c1` | FRANCE | 22 | 0.076 | 0.413 | `RL_.../fullexp5-press-v5_convokit_no_AMR-fine_tune_lo_c1_best.pt` |
| `fullexp5-...-fine_tune_lo-3p` | FRA+ENG+GER | 28 | 0.188 | 0.265 | `RL_.../fullexp5-press-v5_convokit_no_AMR-fine_tune_lo-3p_best.pt` |

Training command:
```bash
STAGE=5 MODEL_VERSION=v5_convokit_no_AMR \
  sbatch scripts/sbatch_stance_train.sh
# add --fine_tune_lo inside the script, or set via EXP_NAME override
```

**μ^hi + LoRA adapter (μ^lo = `CiceroLSTMTuner`)**

| Experiment | Powers | n_eps | Last-5 mean SoS | Best SoS | μ^hi checkpoint | μ^lo (LoRA) checkpoint |
|---|---|---|---|---|---|---|
| `fullexp5-...-lora-ft_lora` | FRANCE | 44 | 0.076 | **0.507** | `...-lora-ft_lora_best.pt` | `...-lora-ft_lora_lora.pt` |
| `fullexp5-...-lora-ft_lora_c1` | FRANCE | 37 | 0.225 | 0.362 | `...-lora-ft_lora_c1_best.pt` | `...-lora-ft_lora_c1_lora.pt` |
| `fullexp5-...-lora-ft_lora-3p` | FRA+ENG+GER | 44 | 0.161 | 0.247 | `...-lora-ft_lora-3p_best.pt` | `...-lora-ft_lora-3p_lora.pt` |

Training command:
```bash
LSTM_LORA_PATH=fairdiplomacy_external/out/stance_train/lstm_tuner_best.pt \
FINE_TUNE_LORA=1 MODEL_VERSION=v5_convokit_no_AMR STAGE=5 \
  sbatch scripts/sbatch_stance_train.sh
```

**μ^hi + CiceroFullTuner (μ^lo = `--fine_tune_lstm_full`)**

| Experiment | Powers | n_eps | Last-5 mean SoS | Best SoS | μ^hi checkpoint | μ^lo (full tuner) checkpoint |
|---|---|---|---|---|---|---|
| `fullexp5-...-full-ft_full` | FRANCE | 50 | 0.080 | 0.299 | `...-full-ft_full_best.pt` | `...-full-ft_full_full_tuner.pt` |
| `fullexp5-...-full-ft_full_c1` | FRANCE | 20 | 0.074 | 0.240 | `...-full-ft_full_c1_best.pt` | `...-full-ft_full_c1_full_tuner.pt` |
| `fullexp5-...-full-ft_full-3p` | FRA+ENG+GER | 50 | 0.108 | 0.160 | `...-full-ft_full-3p_best.pt` | `...-full-ft_full-3p_full_tuner.pt` |
| `fullexp5-...-full-ft_full-d1rw1.0` | FRANCE | 14 | 0.037 | 0.204 | `...-full-ft_full-d1rw1.0_best.pt` | `...-full-ft_full-d1rw1.0_full_tuner.pt` |
| `fullexp5-...-full-ft_full-d1rw1.0-3p` | FRA+ENG+GER | 19 | 0.106 | 0.153 | `...-full-ft_full-d1rw1.0-3p_best.pt` | `...-full-ft_full-d1rw1.0-3p_full_tuner.pt` |

Training command (single power, no d1 penalty):
```bash
LSTM_FULL_TUNER_PATH=fairdiplomacy_external/out/stance_train/lstm_full_tuner_best.pt \
FINE_TUNE_FULL=1 MODEL_VERSION=v5_convokit_no_AMR STAGE=5 \
  sbatch /fs/cml-scratch/wwongkam/CICERO/cicero/sbatch_stance_train.sh
```

With d1 reward weight (−d1 added to reward signal):
```bash
LSTM_FULL_TUNER_PATH=fairdiplomacy_external/out/stance_train/lstm_full_tuner_best.pt \
FINE_TUNE_FULL=1 FT_D1_REWARD_WEIGHT=1.0 MODEL_VERSION=v5_convokit_no_AMR STAGE=5 \
  sbatch /fs/cml-scratch/wwongkam/CICERO/cicero/sbatch_stance_train.sh
```

**μ^hi + constrained decoder (μ^lo = cd2)**

| Experiment | Powers | n_eps | Last-5 mean SoS | Best SoS | Checkpoint |
|---|---|---|---|---|---|
| `fullexp5-...-cd2` | FRANCE | 23 | 0.209 | **0.447** | `...-cd2_best.pt` |
| `fullexp5-...-cd2_c1` | FRANCE | 23 | 0.031 | 0.431 | `...-cd2_c1_best.pt` |
| `fullexp5-...-cd2-3p` | FRA+ENG+GER | 22 | 0.211 | 0.250 | `...-cd2-3p_best.pt` |

All checkpoint paths above are under `out/stance_train/RL_v5_convokit_no_AMR/`.

---

## Results

Results correspond to the paper **"Dip Stance RL"** (`dipRL_main.pdf`).

### Stance prediction — SL and RL (Table 1 in paper)

Evaluated on 5 human-annotated games. Metrics: mean absolute error between predicted and human stance labels (lower = better), and Agreement Ratio (fraction of phases where predicted and human stance shift in the same direction, higher = better).

Detail CSV: `out/sl_eval/eval_v5_stage5_detail.csv`

| Model | MAE ↓ | Agreement Ratio ↑ | Notes |
|---|---|---|---|
| FlatStance (baseline) | 0.230 ± 0.060 | 0.384 ± 0.128 | Always predicts 0.5 |
| AvgStance (baseline) | 0.227 ± 0.052 | 0.459 ± 0.099 | Predicts running average |
| Action-Stance (baseline) | 0.248 ± 0.021 | 0.356 ± 0.063 | Heuristic from order directions |
| **Ours SL** (`v5_convokit_no_AMR`) | **0.112 ± 0.054** | **0.771 ± 0.109** | `out/stance_train/SL/v5_convokit_no_AMR/sl_policy.pt` |
| **Ours RL** (`fullexp5-press-v5_convokit_no_AMR`) | **0.094 ± 0.055** | **0.821 ± 0.121** | `out/stance_train/RL_v5_convokit_no_AMR/fullexp5-press-v5_convokit_no_AMR_best.pt` |

Additional RL models evaluated in `out/sl_eval/eval_v5_stage5_detail.csv`:

| Model | MAE | Dir accuracy |
|---|---|---|
| `rl:fullexp5-press-v5_convokit_no_AMR` | 0.0866 | 0.550 |
| `rl:fullexp5-press-v5_convokit_no_AMR-lora-ft_lora_c1_best` | 0.0858 | 0.482 |
| `rl:fullexp5-press-v5_convokit_no_AMR-lora-ft_lora-3p_best` | 0.0966 | 0.369 |
| `rl:fullexp5-press-v5_convokit_no_AMR-lora-ft_lora` | 0.1170 | 0.343 |
| `rl:fullexp5-press-v5_convokit_no_AMR-fine_tune_lo-3p` | 0.0972 | 0.427 |
| `v5_convokit_no_AMR` (SL) | 0.0916 | 0.425 |
| `v4_cicero_text` (SL) | 0.1131 | 0.125 |

Full per-RL-checkpoint CSVs are in `out/sl_eval/eval_v5_stage5_detail_*.csv`.

### Bot game evaluation — cross-play SoS (Table 2 / Table 3 in paper)

Bot game results from `run_bots.py`, evaluated as one focal agent (FRANCE) against six copies of an opponent population for 3 games, 15 phases. SoS share reported (1/7 ≈ 14.3% is equilibrium).

**Group evaluation against increasing-strength populations** (`out/`)

| Agent | vs P_weak (Random) | Result file |
|---|---|---|
| Random | 0.213 | `out/group_eval_random.json` |
| Diplodocus | 0.569 | `out/group_eval_diplodocus_high.json` |
| Cicero (no-press) | 0.627 | `out/group_eval_cicero_nopress.json` |
| lstm_lora (ours, no-press) | **0.662** | `out/lstm_lora_group.json` |
| SearchBot | 0.794 | `out/group_eval_searchbot.json` |

> These are preliminary results (3 games, weak population only). Full Table 2 (medium + strong populations, press regime) is pending — run via `sbatch scripts/sbatch_baseline_bots.sh --run-type group --press --focal lstm_lora`.

**Head-to-head SoS matrix** (`out/sos_matrix.json`, `out/lstm_lora_h2h.json`)

Full pairwise matrix across agent kinds — corresponds to Table 3 in the paper. `out/lstm_lora_h2h.json` reports lstm_lora focal vs all opponent types.

### RL training curves

Per-episode mean SoS is logged to `out/stance_train/RL_v5_convokit_no_AMR/<exp_name>.json` under the `episodes[*].final_score_mean` field. Key runs:

| Run | Episodes | Best episode SoS |
|---|---|---|
| `fullexp5-press-v5_convokit_no_AMR` (μ^hi only) | 50 | 0.494 |
| `fullexp5-...-lora-ft_lora` (LoRA μ^lo) | 44 | 0.507 |
| `fullexp5-...-cd2` (constrained decoder) | 23 | 0.447 |
| `fullexp5-...-lstm_ft` (CiceroLSTMTuner μ^lo) | 22 | 0.407 |
| `fullexp5-...-full-ft_full` (CiceroFullTuner μ^lo) | 50 | 0.299 |
| `fullexp5-...-fine_tune_lo` (MLP reranker) | 21 | 0.260 |
