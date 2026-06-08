#!/bin/bash
# Run inference for 3 checkpoints in parallel on different GPUs
# Each runs on a separate GPU to maximize throughput

set -uo pipefail

cd /apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v

PYTHON=/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin/python
export PATH="/apdcephfs/wx_feature/home/cedricnie/miniconda3/envs/longlive/bin:$PATH"
export PYTHONUNBUFFERED=1

CONFIG=configs/inference_i2v_dmd_14b_skip_s2.yaml
CKPT_DIR=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/outputs/stage3_dmd_14b_skip_stage2
LOGDIR=outputs/logs

echo "============================================"
echo "Starting 3 parallel inference jobs on GPU 0,1,2"
echo "Config: $CONFIG"
echo "Start time: $(date)"
echo "============================================"

# Launch step 100 on GPU 0
CUDA_VISIBLE_DEVICES=0 $PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000100/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step100 \
    --num_output_frames 21 \
    --i2v \
    > "$LOGDIR/infer_step100.log" 2>&1 &
PID1=$!
echo "Launched step 100 inference on GPU 0 (PID: $PID1)"

# Launch step 200 on GPU 1
CUDA_VISIBLE_DEVICES=1 $PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000200/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step200 \
    --num_output_frames 21 \
    --i2v \
    > "$LOGDIR/infer_step200.log" 2>&1 &
PID2=$!
echo "Launched step 200 inference on GPU 1 (PID: $PID2)"

# Launch step 300 on GPU 2
CUDA_VISIBLE_DEVICES=2 $PYTHON inference.py \
    --config_path "$CONFIG" \
    --checkpoint_path "$CKPT_DIR/checkpoint_model_000300/model.pt" \
    --data_path prompts/i2v \
    --output_folder outputs/stage3_14b_skip_s2_infer_step300 \
    --num_output_frames 21 \
    --i2v \
    > "$LOGDIR/infer_step300.log" 2>&1 &
PID3=$!
echo "Launched step 300 inference on GPU 2 (PID: $PID3)"

echo ""
echo "Waiting for all jobs to complete..."
echo "Monitor logs:"
echo "  tail -f $LOGDIR/infer_step100.log"
echo "  tail -f $LOGDIR/infer_step200.log"
echo "  tail -f $LOGDIR/infer_step300.log"
echo ""

# Wait for all 3 jobs
wait $PID1
EXIT1=$?
echo "[$(date)] Step 100 finished with exit code: $EXIT1"

wait $PID2
EXIT2=$?
echo "[$(date)] Step 200 finished with exit code: $EXIT2"

wait $PID3
EXIT3=$?
echo "[$(date)] Step 300 finished with exit code: $EXIT3"

echo ""
echo "============================================"
echo "All inference jobs completed at $(date)"
echo "Exit codes: step100=$EXIT1, step200=$EXIT2, step300=$EXIT3"
echo "============================================"

# Show output files
echo ""
echo "Output videos:"
for d in outputs/stage3_14b_skip_s2_infer_step100 outputs/stage3_14b_skip_s2_infer_step200 outputs/stage3_14b_skip_s2_infer_step300; do
    if [ -d "$d" ]; then
        echo "  $d/:"
        ls -lh "$d"/*.mp4 2>/dev/null || echo "    (no mp4 files)"
    else
        echo "  $d: directory not found"
    fi
done
