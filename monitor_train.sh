#!/bin/bash
# train_s3 v5 实时监控脚本
# 每30秒检查一次，状态变化时输出告警

LOG="/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v/outputs/stage3_dmd_14b_skip_stage2_multinode/train_2026-05-18_01-12-35.log"
ALERT_LOG="/apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v/outputs/stage3_dmd_14b_skip_stage2_multinode/monitor_alerts.log"
WORKER_PID=0  # will be detected dynamically

PREV_LOG_SIZE=$(stat --format='%s' "$LOG" 2>/dev/null || echo 0)
PREV_GPU_MEM="12748"
PREV_STATE="D"
CHECK_COUNT=0

echo "[$(date '+%Y-%m-%d %H:%M:%S')] === 训练监控启动 ===" | tee -a "$ALERT_LOG"

while true; do
    CHECK_COUNT=$((CHECK_COUNT + 1))
    NOW=$(date '+%Y-%m-%d %H:%M:%S')
    
    # Dynamically find worker PID
    WORKER_PID=$(pgrep -f 'train\.py.*stage3_dmd' | head -1)
    if [ -z "$WORKER_PID" ]; then
        WORKER_PID=$(pgrep -f 'torchrun.*train\.py' | head -1)
    fi
    
    # 1. 检查进程是否存活
    if [ -z "$WORKER_PID" ] || ! ps -p $WORKER_PID > /dev/null 2>&1; then
        echo "[$NOW] !!ALERT!! Worker PID $WORKER_PID 已死亡!" | tee -a "$ALERT_LOG"
        echo "[$NOW] 检查日志中的错误信息:" | tee -a "$ALERT_LOG"
        tail -30 "$LOG" | tee -a "$ALERT_LOG"
        # 也检查节点日志
        for f in /apdcephfs_gy2/share_303214315/cedricnie/develop/causal-forcing-it2v/outputs/stage3_dmd_14b_skip_stage2_multinode/node_*.log; do
            echo "[$NOW] === $(basename $f) tail ===" | tee -a "$ALERT_LOG"
            tail -10 "$f" | tee -a "$ALERT_LOG"
        done
        echo "[$NOW] === 监控结束(进程已死) ===" | tee -a "$ALERT_LOG"
        exit 1
    fi
    
    # 2. 进程状态
    PROC_INFO=$(ps -p $WORKER_PID -o state,rss --no-headers 2>/dev/null)
    CUR_STATE=$(echo "$PROC_INFO" | awk '{print $1}')
    CUR_RSS=$(echo "$PROC_INFO" | awk '{print $2}')
    CUR_RSS_GB=$(echo "scale=1; $CUR_RSS / 1048576" | bc)
    
    # 3. GPU 显存
    CUR_GPU_MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    
    # 4. 日志文件大小
    CUR_LOG_SIZE=$(stat --format='%s' "$LOG" 2>/dev/null || echo 0)
    
    # 5. 检测变化
    CHANGED=0
    
    # 日志有新内容
    if [ "$CUR_LOG_SIZE" -ne "$PREV_LOG_SIZE" ]; then
        CHANGED=1
        NEW_BYTES=$((CUR_LOG_SIZE - PREV_LOG_SIZE))
        echo "[$NOW] >>LOG UPDATE<< 日志新增 ${NEW_BYTES} 字节:" | tee -a "$ALERT_LOG"
        tail -20 "$LOG" | tee -a "$ALERT_LOG"
        
        # 检查错误关键词
        tail -20 "$LOG" | grep -iE 'error|oom|OutOfMemory|CUDA|NCCL|timeout|killed|exception|traceback' > /tmp/train_errors.tmp 2>/dev/null
        if [ -s /tmp/train_errors.tmp ]; then
            echo "[$NOW] !!ERROR DETECTED!!:" | tee -a "$ALERT_LOG"
            cat /tmp/train_errors.tmp | tee -a "$ALERT_LOG"
        fi
        
        # 检查训练启动标志
        tail -20 "$LOG" | grep -iE 'Starting training|train\(\)|iteration|step |loss' > /tmp/train_start.tmp 2>/dev/null
        if [ -s /tmp/train_start.tmp ]; then
            echo "[$NOW] *** 训练可能已启动! ***:" | tee -a "$ALERT_LOG"
            cat /tmp/train_start.tmp | tee -a "$ALERT_LOG"
        fi
        
        PREV_LOG_SIZE=$CUR_LOG_SIZE
    fi
    
    # GPU 显存变化 > 1000 MiB
    GPU_DIFF=$((CUR_GPU_MEM - PREV_GPU_MEM))
    if [ "${GPU_DIFF#-}" -gt 1000 ] 2>/dev/null; then
        CHANGED=1
        echo "[$NOW] >>GPU CHANGE<< 显存: ${PREV_GPU_MEM} -> ${CUR_GPU_MEM} MiB (变化 ${GPU_DIFF} MiB)" | tee -a "$ALERT_LOG"
        nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tee -a "$ALERT_LOG"
        PREV_GPU_MEM=$CUR_GPU_MEM
    fi
    
    # 进程状态变化
    if [ "$CUR_STATE" != "$PREV_STATE" ]; then
        CHANGED=1
        echo "[$NOW] >>STATE CHANGE<< 进程状态: $PREV_STATE -> $CUR_STATE (RSS: ${CUR_RSS_GB}GB)" | tee -a "$ALERT_LOG"
        PREV_STATE=$CUR_STATE
    fi
    
    # 每20次检查(~10分钟)输出一次心跳
    if [ $((CHECK_COUNT % 20)) -eq 0 ]; then
        echo "[$NOW] [heartbeat] state=$CUR_STATE RSS=${CUR_RSS_GB}GB GPU=${CUR_GPU_MEM}MiB log_size=${CUR_LOG_SIZE}" | tee -a "$ALERT_LOG"
    fi
    
    sleep 30
done
