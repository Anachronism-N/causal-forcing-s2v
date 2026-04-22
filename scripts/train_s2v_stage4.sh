#!/bin/bash
# Stage 4: S2V Audio DMD Distillation
# 使用 InfiniteTalk (14B) 作为教师，蒸馏到 Stage 3 的 CausalWanModel (1.3B) + 音频模块
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# GPU 配置
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC="${NPROC:-8}"

# 路径配置
CONFIG="configs/s2v_stage4_audio_dmd.yaml"
LOGDIR="outputs/s2v_stage4"
WANDB_SAVE_DIR="outputs/wandb"
MASTER_PORT="${MASTER_PORT:-29534}"

# 创建输出目录
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"

# 日志文件
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"

# 激活环境
if [ -f /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh ]; then
    source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
fi

cd "$PROJECT_DIR"

echo "========== S2V Stage 4: Audio DMD Distillation =========="
echo "Config:    $CONFIG"
echo "LogDir:    $LOGDIR"
echo "GPUs:      $CUDA_VISIBLE_DEVICES ($NPROC proc)"
echo "Log File:  $LOG_FILE"
echo "========================================================"

# 确保 wan_models 符号链接存在
if [ ! -e "wan_models" ]; then
    echo "Creating symlink: wan_models -> /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models"
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

# 环境变量
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export PYTHONUNBUFFERED=1

# 启动训练
torchrun --nproc_per_node="$NPROC" --master_port="$MASTER_PORT" \
    train_s2v.py \
    --config_path "$CONFIG" \
    --logdir "$LOGDIR" \
    --wandb-save-dir "$WANDB_SAVE_DIR" \
    --disable-wandb \
    2>&1 | tee -a "$LOG_FILE"
