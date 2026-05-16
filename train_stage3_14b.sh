#!/bin/bash
set -euo pipefail

cd /apdcephfs/wx_feature/home/cedricnie/develop/causal-forcing-it2v

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
CONFIG=configs/stage3_dmd_14b_skip_stage2.yaml
LOGDIR=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/outputs/stage3_dmd_14b_skip_stage2
MASTER_PORT=29511

mkdir -p "$LOGDIR"

source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive

if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

torchrun \
  --nproc_per_node=8 \
  --master_port="$MASTER_PORT" \
  train.py \
  --config_path "$CONFIG" \
  --logdir "$LOGDIR" \
  --disable-wandb
