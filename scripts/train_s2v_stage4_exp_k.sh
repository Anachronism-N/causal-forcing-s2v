#!/bin/bash
# 实验 K: Exp H 预训练音频模块 + Output Distillation
# 对比 Exp J（随机初始化）vs Exp K（预训练音频），验证 Stage 3.5 预训练是否有效
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# GPU 配置
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC="${NPROC:-8}"

# 路径配置
CONFIG="configs/s2v_stage4_exp_k_pretrain_distill.yaml"
LOGDIR="outputs/s2v_stage4_exp_k"
WANDB_SAVE_DIR="outputs/wandb"
MASTER_PORT="${MASTER_PORT:-29544}"

# 创建输出目录
mkdir -p "$LOGDIR" "$WANDB_SAVE_DIR"

# 日志文件
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"

# 激活环境
if [ -f /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh ]; then
    source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
fi

cd "$PROJECT_DIR"

echo "========== 实验 K: Pretrained Audio + Output Distillation =========="
echo "Config:    $CONFIG"
echo "LogDir:    $LOGDIR"
echo "GPUs:      $CUDA_VISIBLE_DEVICES ($NPROC proc)"
echo "Log File:  $LOG_FILE"
echo "关键配置: generator_ckpt=Exp H (Stage 3.5 预训练), output_distill_weight=1.0"
echo "对比实验: Exp J（随机音频模块）vs Exp K（预训练音频模块）"
echo "===================================================================="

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
