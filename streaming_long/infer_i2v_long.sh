#!/bin/bash
# Stage 3.5: I2V Long Video Inference
# Generate 60s videos from test_model_perf dataset using 250-step streaming DMD checkpoint
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ============ Configuration ============
CONFIG="configs/streaming_long_dmd_i2v.yaml"
CHECKPOINT="/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/stage35_streaming_long/checkpoint_model_000250/model.pt"
DATA_PATH="/mnt/wx_feature/home/cedricnie/develop/causal-forcing-it2v/test_model_perf"
OUTPUT_DIR="/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/stage35_streaming_long/inference_step250_60s"

# 60s at 16fps = 960 pixel frames = 241 latent frames
# I2V: 1 (initial_latent) + 240 (noise) = 241 total latent frames
# 240 must be multiple of block_size=4: 240/4 = 60 blocks ✓
NUM_OUTPUT_FRAMES=241

SEED="${SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"

# ============ Environment ============
if [ -f /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh ]; then
    source /apdcephfs/wx_feature/home/cedricnie/activate_conda.sh longlive
fi

# Ensure wan_models symlink exists
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models ./wan_models
fi

mkdir -p "$OUTPUT_DIR"

echo "========== Stage 3.5: I2V Long Video Inference =========="
echo "Config:     $CONFIG"
echo "Checkpoint: $CHECKPOINT"
echo "Data:       $DATA_PATH"
echo "Output:     $OUTPUT_DIR"
echo "Frames:     $NUM_OUTPUT_FRAMES latent = $((($NUM_OUTPUT_FRAMES - 1) * 4 + 1)) pixel = ~60s"
echo "========================================================="

python inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CHECKPOINT" \
    --data_path "$DATA_PATH" \
    --output_folder "$OUTPUT_DIR" \
    --num_output_frames "$NUM_OUTPUT_FRAMES" \
    --i2v \
    --seed "$SEED" \
    --num_samples "$NUM_SAMPLES" \
    --save_with_index

echo "Done! Videos saved to $OUTPUT_DIR"
