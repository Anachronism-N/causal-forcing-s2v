#!/bin/bash
# Stage 3.5: Streaming Long-Time Extrapolation Training (I2V DMD)
# Fine-tune Stage 3 DMD checkpoint (r7_exp4_no_ema) for long video generation
# Generator: Wan2.1-Fun-1.3B-InP, Teacher/Critic: Wan2.1-I2V-14B-720P
# Data: lmdb_wan21_t2v (I2V), Target: 240 latent frames (~40s video)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR"

# GPU configuration (8 GPUs)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC="${NPROC:-8}"

# Path configuration
CONFIG="${CONFIG:-configs/streaming_long_dmd_i2v.yaml}"
LOGDIR="${LOGDIR:-/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/stage35_streaming_long}"
WANDB_SAVE_DIR="${WANDB_SAVE_DIR:-/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/wandb}"
MASTER_PORT="${MASTER_PORT:-29530}"

# Stage 3 DMD checkpoint
GENERATOR_CKPT="/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt"

# Create output directories
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"

LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"

# Activate conda environment
if [ -f /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh ]; then
    source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
fi

cd "$PROJECT_DIR"

echo "========== Stage 3.5: Streaming Long-Time Extrapolation =========="
echo "Config:         $CONFIG"
echo "LogDir:         $LOGDIR"
echo "GPUs:           $CUDA_VISIBLE_DEVICES ($NPROC proc)"
echo "Generator CKPT: $GENERATOR_CKPT"
echo "Master Port:    $MASTER_PORT"
echo "Log File:       $LOG_FILE"
echo "==================================================================="

# Ensure wan_models symlink exists
if [ ! -e "wan_models" ]; then
    echo "Creating symlink: wan_models -> /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models"
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

# Verify Stage 3 checkpoint exists
if [ ! -f "$GENERATOR_CKPT" ]; then
    echo "ERROR: Stage 3 DMD checkpoint not found: $GENERATOR_CKPT"
    exit 1
fi

# Environment variables
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONUNBUFFERED=1

# Launch training
torchrun --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
    train.py \
    --config_path "$CONFIG" \
    --logdir "$LOGDIR" \
    --wandb-save-dir "$WANDB_SAVE_DIR" \
    --disable-wandb \
    2>&1 | tee -a "$LOG_FILE"
