#!/bin/bash
# Run inference sequentially for 3 checkpoints on GPU 0
# Using sequential execution to be more reliable on slow NFS

set -uo pipefail

cd /apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v

PYTHON=/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin/python
export PATH="/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin:$PATH"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

# Fix: Prepend miniconda3 base lib (has OpenSSL 3.5) before nsight-systems path
# nsight's libcrypto.so.3 only has OPENSSL_3.0.9 but Python _ssl needs OPENSSL_3.3.0
export LD_LIBRARY_PATH="/apdcephfs/wx_feature/home/cedricnie/miniconda3/lib:$LD_LIBRARY_PATH"

CONFIG=configs/inference_i2v_dmd_14b_skip_s2.yaml
CKPT_DIR=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/outputs/stage3_dmd_14b_skip_stage2

echo "============================================"
echo "Starting sequential inference on GPU 0"
echo "Config: $CONFIG"
echo "Start time: $(date)"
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
echo "All inference completed at $(date)"
echo "============================================"

# Show output
for d in outputs/stage3_14b_skip_s2_infer_step100 outputs/stage3_14b_skip_s2_infer_step200 outputs/stage3_14b_skip_s2_infer_step300; do
    if [ -d "$d" ]; then
        echo "  $d/:"
        ls -lh "$d"/*.mp4 2>/dev/null || echo "    (no mp4 files)"
    else
        echo "  $d: directory not found"
    fi
done
