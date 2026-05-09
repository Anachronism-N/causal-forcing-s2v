#!/bin/bash
# Exp P: Stage 3.5 两阶段音频+基座渐进训练
# Phase 1 (0~5000): 仅训练音频模块 (audio_lr=1e-4)
# Phase 2 (5000~50000): 解冻基座 + 差分LR (base_lr=2e-6, audio_lr=1e-5)

set -e

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2

torchrun --nproc_per_node=8 --master_port=29545 \
    train_s2v.py \
    --config_path configs/s2v_stage35_exp_p.yaml \
    --logdir outputs/s2v_stage35_exp_p \
    --wandb-save-dir outputs/wandb \
    --disable-wandb
