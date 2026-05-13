#!/bin/bash
# Exp Q: Exp P 15000步预训练权重 + InfiniteTalk DMD 蒸馏
# 学生：Exp P step 15000（两阶段训练，已有音频控制能力）
# 教师：InfiniteTalk 14B
# 目标：验证有初始音频能力的学生能否通过蒸馏进一步对齐口型

set -e

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2

torchrun --nproc_per_node=8 --master_port=29788 \
    train_s2v.py \
    --config_path configs/s2v_stage4_exp_q_p15k_distill.yaml \
    --logdir outputs/s2v_stage4_exp_q \
    --wandb-save-dir outputs/wandb \
    --disable-wandb
