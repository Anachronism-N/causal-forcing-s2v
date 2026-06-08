#!/bin/bash
set -euo pipefail

cd /apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v

# Use the longlive conda env python directly
PYTHON=/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

# Add conda env's site-packages to path
export PATH="/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin:$PATH"

CONFIG=configs/inference_i2v_dmd_14b_skip_s2.yaml
CKPT_DIR=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/outputs/stage3_dmd_14b_skip_stage2

echo "============================================"
echo "Starting inference tests for stage3_dmd_14b_skip_stage2"
echo "Config: $CONFIG"
echo "============================================"

# ===== checkpoint step 100 =====
echo ""
echo ">>> [1/3] Checkpoint step 100"
echo ">>> Start time: $(date)"
$PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000100/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step100 \
    --num_output_frames 21 \
    --i2v
echo ">>> [1/3] Done at: $(date)"

# ===== checkpoint step 200 =====
echo ""
echo ">>> [2/3] Checkpoint step 200"
echo ">>> Start time: $(date)"
$PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000200/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step200 \
    --num_output_frames 21 \
    --i2v
echo ">>> [2/3] Done at: $(date)"

# ===== checkpoint step 300 =====
echo ""
echo ">>> [3/3] Checkpoint step 300"
echo ">>> Start time: $(date)"
$PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000300/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step300 \
    --num_output_frames 21 \
    --i2v
echo ">>> [3/3] Done at: $(date)"

echo ""
echo "============================================"
echo "All inference tests completed!"
echo "============================================"
