#!/bin/bash
###############################################################################
# Testtouch 管理工具
#
# 用于手动管理所有节点上的 GPU 占卡进程
#
# 使用方法:
#   bash scripts/manage_testtouch.sh start   # 启动所有节点的占卡
#   bash scripts/manage_testtouch.sh stop    # 停止所有节点的占卡
#   bash scripts/manage_testtouch.sh status  # 查看各节点占卡状态
#   bash scripts/manage_testtouch.sh restart # 重启所有节点的占卡
###############################################################################

PROJECT_DIR="/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v"
CONDA_ACTIVATE="/apdcephfs/wx_feature/home/cedricnie/activate_conda.sh"
CONDA_ENV="longlive"

# 所有节点 IP
ALL_NODES=(
    "28.216.18.217"
    "28.216.19.30"
    "28.216.19.154"
    "28.216.19.87"
)

ACTION="${1:-status}"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

ssh_cmd() {
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 "$1" "${@:2}"
}

case "$ACTION" in
    start)
        echo -e "${GREEN}Starting testtouch on all nodes...${NC}"
        for node in "${ALL_NODES[@]}"; do
            echo -n "  $node: "
            ssh_cmd "$node" "
                cd $PROJECT_DIR
                source $CONDA_ACTIVATE $CONDA_ENV 2>/dev/null
                export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
                nohup torchrun --nnodes 1 --nproc-per-node=8 --master_port=29599 testtouch.py \
                    > /tmp/testtouch_\$(hostname).log 2>&1 &
                echo 'started (PID='\$!')'
            " 2>/dev/null || echo -e "${RED}FAILED${NC}"
        done
        ;;
    stop)
        echo -e "${YELLOW}Stopping testtouch on all nodes...${NC}"
        for node in "${ALL_NODES[@]}"; do
            echo -n "  $node: "
            ssh_cmd "$node" "
                pkill -f 'testtouch.py' 2>/dev/null
                pkill -f 'torchrun.*testtouch' 2>/dev/null
                sleep 1
                pkill -9 -f 'testtouch.py' 2>/dev/null
                echo 'stopped'
            " 2>/dev/null || echo -e "${RED}FAILED${NC}"
        done
        ;;
    status)
        echo "Testtouch status on all nodes:"
        for node in "${ALL_NODES[@]}"; do
            echo -n "  $node: "
            ssh_cmd "$node" "
                count=\$(pgrep -f 'testtouch.py' | wc -l)
                if [ \$count -gt 0 ]; then
                    echo -e '${GREEN}RUNNING${NC} (\${count} processes)'
                else
                    echo -e '${RED}STOPPED${NC}'
                fi
            " 2>/dev/null || echo -e "${RED}UNREACHABLE${NC}"
        done
        ;;
    restart)
        echo -e "${YELLOW}Restarting testtouch on all nodes...${NC}"
        "$0" stop
        sleep 3
        "$0" start
        ;;
    *)
        echo "Usage: $0 {start|stop|status|restart}"
        exit 1
        ;;
esac
