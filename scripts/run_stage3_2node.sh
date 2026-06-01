#!/bin/bash
###############################################################################
# Stage 3 DMD 14B 2-Node Training Script (16 GPUs = 2 nodes × 8 GPUs)
#
# Uses rank-0-only materialization + FSDP sync_module_states broadcast strategy.
# Nodes .30 and .87 get testtouch re-enabled since they don't participate.
#
# 使用方法:
#   # 在 master 节点 (28.216.18.217) 上执行:
#   bash scripts/run_stage3_2node.sh
###############################################################################
set -uo pipefail

# ====================== 可配置参数 ======================
PROJECT_DIR="/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v"
CONFIG="${1:-configs/stage3_dmd_14b_multinode_32gpu.yaml}"
LOGDIR="${2:-/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v/outputs/stage3_dmd_14b_skip_stage2_multinode}"
NNODES=2
MASTER_PORT="${3:-29521}"
NPROC_PER_NODE=8
ACTIVATE_CMD='true'

# ====================== 节点 IP 列表 ======================
# 2 nodes for training (16 GPUs)
TRAIN_NODES=(
    "28.216.18.217"
    "28.216.19.154"
)

# Nodes NOT participating in training (get testtouch)
IDLE_NODES=(
    "28.216.19.30"
    "28.216.19.87"
)

MASTER_ADDR="${TRAIN_NODES[0]}"

# ====================== 颜色输出 ======================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_info()  { echo -e "${GREEN}[INFO $(date '+%F %T')]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN $(date '+%F %T')]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR $(date '+%F %T')]${NC} $*"; }

# ====================== SSH 封装 ======================
ssh_cmd() {
    local host="$1"
    shift
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30 "$host" "$@"
}

# ====================== TESTTOUCH 管理 ======================
stop_testtouch_on_node() {
    local node="$1"
    log_info "Stopping testtouch on $node ..."
    ssh_cmd "$node" "
        pkill -f 'testtouch.py' 2>/dev/null
        pkill -f 'torchrun.*testtouch' 2>/dev/null
        sleep 2
        pkill -9 -f 'testtouch.py' 2>/dev/null
        echo 'testtouch stopped on \$(hostname)'
    " 2>/dev/null || log_warn "Failed to stop testtouch on $node"
}

start_testtouch_on_node() {
    local node="$1"
    log_info "Starting testtouch on $node ..."
    ssh_cmd "$node" "
        cd $PROJECT_DIR
        $ACTIVATE_CMD
        export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        nohup torchrun --nnodes 1 --nproc-per-node=8 --master_port=29599 testtouch.py \
            > /tmp/testtouch_\$(hostname).log 2>&1 &
        echo 'testtouch started on \$(hostname), PID='\$!
    " 2>/dev/null || log_warn "Failed to start testtouch on $node"
}

# ====================== 清理函数 ======================
cleanup() {
    local exit_code=$?
    log_warn "=== Training exited with code $exit_code, performing cleanup ==="

    # Kill residual training processes on training nodes
    for node in "${TRAIN_NODES[@]}"; do
        ssh_cmd "$node" "
            pkill -f 'torchrun.*train.py' 2>/dev/null
            pkill -f 'train.py.*stage3_dmd' 2>/dev/null
        " 2>/dev/null &
    done
    wait
    sleep 5

    if [ $exit_code -eq 0 ]; then
        log_info "=== Training completed successfully! ==="
    else
        log_error "=== Training failed (exit code=$exit_code). ==="
        log_error "=== Check logs at: $LOGDIR/train_*.log ==="
    fi
}

trap cleanup EXIT

# ====================== 主流程 ======================

log_info "============================================================"
log_info "  Stage 3 DMD 14B 2-Node Training"
log_info "  Training nodes: ${TRAIN_NODES[*]} (${NPROC_PER_NODE} GPUs/node = $((NNODES * NPROC_PER_NODE)) total)"
log_info "  Idle nodes: ${IDLE_NODES[*]} (testtouch)"
log_info "  Master: ${MASTER_ADDR}:${MASTER_PORT}"
log_info "  Config: ${CONFIG}"
log_info "  LogDir: ${LOGDIR}"
log_info "============================================================"

# 0. Create output directory
mkdir -p "$LOGDIR"
rm -f "$LOGDIR/.rank0_ip_"* 2>/dev/null

# 1. Stop testtouch on training nodes, start on idle nodes
log_info "=== Preparing nodes ==="
for node in "${TRAIN_NODES[@]}"; do
    stop_testtouch_on_node "$node" &
done
wait
sleep 3

# Kill any residual training processes from previous runs
for node in "${TRAIN_NODES[@]}"; do
    ssh_cmd "$node" "
        pkill -f 'torchrun.*train.py' 2>/dev/null
        pkill -f 'train.py.*stage3_dmd' 2>/dev/null
    " 2>/dev/null &
done
wait
sleep 2

# Start testtouch on idle nodes
for node in "${IDLE_NODES[@]}"; do
    start_testtouch_on_node "$node" &
done
wait

# 2. Ensure wan_models symlink
cd "$PROJECT_DIR"
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs_gy2/share_302533218/cedricnie/wan_models ./wan_models
    log_info "Created wan_models symlink"
fi

# 3. Launch training
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"
log_info "Log file: $LOG_FILE"

TRAIN_CMD="
    cd $PROJECT_DIR
    $ACTIVATE_CMD

    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export RDZV_MASTER_IP=${MASTER_ADDR}
    export LOGDIR=$LOGDIR
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export PYTHONUNBUFFERED=1
    export PYTORCH_ALLOC_CONF=expandable_segments:True

    # NCCL multi-node optimization
    export NCCL_DEBUG=WARN
    export NCCL_IB_DISABLE=0
    export NCCL_IB_GID_INDEX=3
    export NCCL_NET_GDR_LEVEL=2
    export NCCL_CROSS_NIC=1
    export NCCL_SOCKET_IFNAME=bond1
    export NCCL_P2P_DISABLE=0
    export NCCL_TIMEOUT=10800

    torchrun \\
        --nnodes=$NNODES \\
        --nproc-per-node=$NPROC_PER_NODE \\
        --rdzv-backend=c10d \\
        --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \\
        --rdzv-id=stage3_dmd_14b_2node \\
        train.py \\
        --config_path $CONFIG \\
        --logdir $LOGDIR \\
        --disable-wandb
"

# Launch worker on node 2 (background)
node="${TRAIN_NODES[1]}"
log_info "Launching worker on node $node ..."
ssh_cmd "$node" "$TRAIN_CMD" \
    >> "$LOGDIR/node_${node}.log" 2>&1 &

# Launch master on this node (foreground)
log_info "Launching master on ${MASTER_ADDR} ..."

cd "$PROJECT_DIR"
log_info "Using python: $(which python), torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"

export MASTER_ADDR=${MASTER_ADDR}
export MASTER_PORT=${MASTER_PORT}
export RDZV_MASTER_IP=${MASTER_ADDR}
export LOGDIR=$LOGDIR
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True

export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2
export NCCL_CROSS_NIC=1
export NCCL_SOCKET_IFNAME=bond1
export NCCL_P2P_DISABLE=0
export NCCL_TIMEOUT=10800

torchrun \
    --nnodes=$NNODES \
    --nproc-per-node=$NPROC_PER_NODE \
    --rdzv-backend=c10d \
    --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    --rdzv-id=stage3_dmd_14b_2node \
    train.py \
    --config_path "$CONFIG" \
    --logdir "$LOGDIR" \
    --disable-wandb \
    2>&1 | tee -a "$LOG_FILE"
