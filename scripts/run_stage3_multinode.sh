#!/bin/bash
###############################################################################
# Stage 3 DMD 14B Multi-Node Training Script (32 GPUs = 4 nodes × 8 GPUs)
#
# 功能:
#   1. 训练前: 终止所有节点上的 testtouch 占卡进程
#   2. 使用 torchrun 的 elastic launch 进行多机多卡 DMD 训练
#   3. 训练结束/异常退出时: 在所有节点上重新启动 testtouch 占卡进程
#
# 使用方法:
#   # 在 master 节点 (28.216.18.217) 上执行:
#   bash scripts/run_stage3_multinode.sh
#
#   # 可选参数:
#   bash scripts/run_stage3_multinode.sh [CONFIG] [LOGDIR] [NNODES] [MASTER_PORT]
#
# 环境要求:
#   - 所有节点之间可以免密 SSH
#   - 共享文件系统: /apdcephfs_gy2 和 /apdcephfs
#   - conda 环境: torch-base (默认已激活)
###############################################################################
set -uo pipefail  # 不用 -e，我们需要在训练失败时执行清理

# ====================== 可配置参数 ======================
PROJECT_DIR="/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v"
CONFIG="${1:-configs/stage3_dmd_14b_multinode_32gpu.yaml}"
LOGDIR="${2:-/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v/outputs/stage3_dmd_14b_skip_stage2_multinode}"
NNODES="${3:-3}"
MASTER_PORT="${4:-29521}"
NPROC_PER_NODE=8
CONDA_ACTIVATE="/apdcephfs_gy2/share_303214315/cedricnie/activate_conda_gy2.sh"
CONDA_ENV="longlive"

# 环境激活命令（适用于非交互式 shell）
# 节点本地 torch-base 已通过 .bashrc 自动激活，无需额外操作
# 只需确保 PATH 中有正确的 python
ACTIVATE_CMD='true'  # 节点默认 python 已是 torch-base

# ====================== 节点 IP 列表 ======================
# 3个节点用于训练 (24 GPUs) — 排除不稳定的 .87 (nvidia-peermem 反复崩溃)
NODES=(
    "28.216.19.30"
    "28.216.18.217"
    "28.216.19.154"
)

# 所有节点（包括不参与训练的，也要管理 testtouch）
ALL_NODES=(
    "28.216.19.30"
    "28.216.18.217"
    "28.216.19.154"
)
# 如果有更多节点需要管理 testtouch，在这里添加

MASTER_ADDR="${NODES[0]}"

# ====================== 颜色输出 ======================
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()  { echo -e "${GREEN}[INFO $(date '+%F %T')]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN $(date '+%F %T')]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR $(date '+%F %T')]${NC} $*"; }

# ====================== TESTTOUCH 管理函数 ======================

# SSH 封装：设置合理超时
ssh_cmd() {
    local host="$1"
    shift
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=30 "$host" "$@"
}

# 停止指定节点上的 testtouch 进程
stop_testtouch_on_node() {
    local node="$1"
    log_info "Stopping testtouch on $node ..."
    ssh_cmd "$node" "
        # Kill torchrun testtouch processes
        pkill -f 'testtouch.py' 2>/dev/null
        pkill -f 'torchrun.*testtouch' 2>/dev/null
        # Wait for processes to die
        sleep 2
        # Force kill if still alive
        pkill -9 -f 'testtouch.py' 2>/dev/null
        # Clear GPU memory
        python3 -c 'import torch; torch.cuda.empty_cache()' 2>/dev/null
        echo 'testtouch stopped on $(hostname)'
    " 2>/dev/null || log_warn "Failed to stop testtouch on $node (may already be stopped)"
}

# 启动指定节点上的 testtouch 进程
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

# 停止所有节点的 testtouch
stop_all_testtouch() {
    log_info "=== Stopping testtouch on ALL nodes ==="
    for node in "${ALL_NODES[@]}"; do
        stop_testtouch_on_node "$node" &
    done
    wait  # 并行执行，等待全部完成
    sleep 3  # 额外等待确保 GPU 显存释放
    log_info "=== All testtouch processes stopped ==="
}

# 启动所有节点的 testtouch
start_all_testtouch() {
    log_info "=== Starting testtouch on ALL nodes ==="
    for node in "${ALL_NODES[@]}"; do
        start_testtouch_on_node "$node" &
    done
    wait
    log_info "=== All testtouch processes started ==="
}

# ====================== 清理函数（训练结束/异常时调用）======================
cleanup() {
    local exit_code=$?
    log_warn "=== Training exited with code $exit_code, performing cleanup ==="

    # 终止所有节点上可能残留的训练进程
    for node in "${NODES[@]}"; do
        ssh_cmd "$node" "
            pkill -f 'torchrun.*train.py' 2>/dev/null
            pkill -f 'train.py.*stage3_dmd' 2>/dev/null
        " 2>/dev/null &
    done
    wait
    sleep 5

    # 重新启动 testtouch 占卡 (disabled during debug)
    # start_all_testtouch

    if [ $exit_code -eq 0 ]; then
        log_info "=== Training completed successfully! Testtouch re-enabled. ==="
    else
        log_error "=== Training failed (exit code=$exit_code). Testtouch re-enabled. ==="
        log_error "=== Check logs at: $LOGDIR/train_*.log ==="
    fi
}

# 注册清理函数：捕获 EXIT, INT (Ctrl+C), TERM 信号
trap cleanup EXIT

# ====================== 主流程 ======================

log_info "============================================================"
log_info "  Stage 3 DMD 14B Multi-Node Training"
log_info "  Nodes: ${NNODES} (${NPROC_PER_NODE} GPUs/node = $((NNODES * NPROC_PER_NODE)) total)"
log_info "  Master: ${MASTER_ADDR}:${MASTER_PORT}"
log_info "  Config: ${CONFIG}"
log_info "  LogDir: ${LOGDIR}"
log_info "============================================================"

# 0. 创建输出目录
mkdir -p "$LOGDIR"
# 清理旧的 rank0 IP 广播文件（避免读到上次运行的 IP）
rm -f "$LOGDIR/.rank0_ip_"* 2>/dev/null

# 1. 停止所有节点的 testtouch
stop_all_testtouch

# 2. 确保 wan_models 符号链接存在
cd "$PROJECT_DIR"
if [ ! -e "wan_models" ]; then
    ln -s /apdcephfs_gy2/share_302533218/cedricnie/wan_models ./wan_models
    log_info "Created wan_models symlink"
fi

# 3. 在每个节点上启动训练
# 使用 torchrun 的多机模式：在每个节点上分别运行 torchrun
LOG_FILE="$LOGDIR/train_$(date +%F_%H-%M-%S).log"
log_info "Log file: $LOG_FILE"

# 构造环境变量和启动命令
TRAIN_CMD="
    cd $PROJECT_DIR
    $ACTIVATE_CMD

    # 显式设置 MASTER_ADDR 为 IP（所有节点 hostname 相同，必须用 IP）
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export RDZV_MASTER_IP=${MASTER_ADDR}
    export LOGDIR=$LOGDIR
    export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.6,max_split_size_mb:128
    export WAN_MODELS_DIR=/apdcephfs_tj5/share_302528826/cedeicnie/wan_models

    # NCCL 多机通信优化
    export NCCL_DEBUG=WARN
    export NCCL_IB_DISABLE=0
    export NCCL_IB_GID_INDEX=3
    export NCCL_NET_GDR_LEVEL=2
    export NCCL_CROSS_NIC=1
    export NCCL_SOCKET_IFNAME=bond1
    export NCCL_P2P_DISABLE=0
    export NCCL_TIMEOUT=86400

    torchrun \\
        --nnodes=$NNODES \\
        --nproc-per-node=$NPROC_PER_NODE \\
        --rdzv-backend=c10d \\
        --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \\
        --rdzv-id=stage3_dmd_14b \\
        train.py \\
        --config_path $CONFIG \\
        --logdir $LOGDIR \\
        --disable-wandb
"

# 在非 master 节点上启动（后台）
for i in $(seq 1 $((NNODES - 1))); do
    node="${NODES[$i]}"
    log_info "Launching worker on node $node (rank $i) ..."
    ssh_cmd "$node" "$TRAIN_CMD" \
        >> "$LOGDIR/node_${node}.log" 2>&1 &
done

# 在 master 节点上启动（前台，方便看日志）
log_info "Launching master on ${MASTER_ADDR} (rank 0) ..."

cd "$PROJECT_DIR"

# 节点本地 torch-base 环境已通过 .bashrc 自动激活
log_info "Using python: $(which python), torch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"

# 显式设置 MASTER_ADDR 为 IP（所有节点 hostname 相同，必须用 IP）
export MASTER_ADDR=${MASTER_ADDR}
export MASTER_PORT=${MASTER_PORT}
export RDZV_MASTER_IP=${MASTER_ADDR}
export LOGDIR=$LOGDIR
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export WAN_MODELS_DIR=/apdcephfs_tj5/share_302528826/cedeicnie/wan_models

# NCCL 多机通信优化
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=0
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=2
export NCCL_CROSS_NIC=1
export NCCL_SOCKET_IFNAME=bond1
export NCCL_P2P_DISABLE=0
export NCCL_TIMEOUT=86400

torchrun \
    --nnodes=$NNODES \
    --nproc-per-node=$NPROC_PER_NODE \
    --rdzv-backend=c10d \
    --rdzv-endpoint=${MASTER_ADDR}:${MASTER_PORT} \
    --rdzv-id=stage3_dmd_14b \
    train.py \
    --config_path "$CONFIG" \
    --logdir "$LOGDIR" \
    --disable-wandb \
    2>&1 | tee -a "$LOG_FILE"

# cleanup 函数会通过 trap EXIT 自动调用
