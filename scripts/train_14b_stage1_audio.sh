#!/bin/bash
# Stage 1: 14B I2V + InfiniteTalk 音频 — AR Diffusion 训练
# 基座: Wan2.1-I2V-14B-720P
# 音频: InfiniteTalk 完整音频权重 (audio_proj + audio_cross_attn + norm_x)
# 注意: 14B 模型需要较多 GPU 显存，建议 8×A100 80G

set -e

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2

torchrun --nproc_per_node=8 --master_port=29750 \
    train.py \
    --config_path configs/14b_i2v_stage1_audio_diffusion.yaml \
    --logdir outputs/14b_i2v_stage1_audio \
    --wandb-save-dir outputs/wandb \
    --disable-wandb
