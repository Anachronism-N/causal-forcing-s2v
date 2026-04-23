#!/bin/bash
# 实验 B: audio_only_cfg + audio_cfg_loss + audio_feat_align_loss
# unconditional 只 drop 音频（保留真实文本） + audio_cfg_loss_weight=1.0 + audio_feat_align_weight=0.5
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# GPU 配置
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC="${NPROC:-8}"

# 路径配置
CONFIG="configs/s2v_stage4_exp_b_audio_cfg_feat.yaml"
LOGDIR="outputs/s2v_stage4_exp_b"
WANDB_SAVE_DIR="outputs/wandb"
MASTER_PORT="${MASTER_PORT:-29537}"

# 创建输出目录
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"

# 日志文件
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"

# 激活环境
if [ -f /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh ]; then
    source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
fi

cd "$PROJECT_DIR"

echo "========== 实验 B: audio_only_cfg + audio_cfg_loss + feat_align =========="
echo "Config:    $CONFIG"
echo "LogDir:    $LOGDIR"
echo "GPUs:      $CUDA_VISIBLE_DEVICES ($NPROC proc)"
echo "Log File:  $LOG_FILE"
echo "关键配置: audio_only_cfg=true, audio_cfg_loss_weight=1.0, audio_feat_align_weight=0.5"
echo "=========================================================================="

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
