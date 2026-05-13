#!/bin/bash
# Exp R: Exp J 800步 DMD 基座 + flow matching 两阶段全量训练
# Phase 1 (0~5000): 仅训练音频模块 (audio_lr=1e-4)
# Phase 2 (5000~50000): 全量微调 (base_lr=2e-6, audio_lr=1e-5)

set -e

export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2

torchrun --nproc_per_node=8 --master_port=29547 \
    train_s2v.py \
    --config_path configs/s2v_stage35_exp_r_j800_finetune.yaml \
    --logdir outputs/s2v_stage35_exp_r \
    --wandb-save-dir outputs/wandb \
    --disable-wandb
