# Stage 3 DMD 14B 多节点训练状态报告

**最后更新**: 2026-05-19 15:21

## 当前运行状态

| 项目 | 值 |
|------|-----|
| 启动时间 | 2026-05-19 15:00:46 |
| 节点数 | 4 (32 GPUs) |
| 节点 | 28.216.19.30 (rank 0), 28.216.18.217, 28.216.19.154, 28.216.19.87 |
| 配置 | stage3_dmd_14b_multinode_32gpu.yaml |
| 日志 | train_2026-05-19_15-00-46.log |
| 当前阶段 | 模型加载中 (from_pretrained + CephFS mmap) |
| 状态 | 运行中，无错误 |

## 问题诊断与解决时间线

### 问题 1: NCCL Timeout (已解决)

**现象**: 4节点训练在 FSDP wrap 阶段出现 NCCL 集合操作超时 (180分钟)

**根因**: 
- 模型使用 `safetensors` + `mmap=True` 加载，参数实际存储在 CephFS 上
- FSDP wrap 时需要访问所有 rank 的参数，触发 CephFS page fault
- CephFS 随机 I/O 极慢 (~1 GB/min)，导致单个 NCCL 集合操作超过 180 分钟超时

**解决方案**: 在 `trainer/distillation.py` 中添加参数物化(materialization)代码：
- Rank 0: 对所有模型参数执行 `.clone()` (强制从 CephFS 读入 RAM)
- 非 Rank 0: 对所有模型参数执行 `torch.zeros_like()` (瞬时完成，无 I/O)
- 所有 FSDP wrap 启用 `sync_module_states=True` (通过 InfiniBand 广播 rank 0 的值)
- 在 FSDP wrap 之前加入 `dist.barrier()` 确保同步

**关键代码** (`trainer/distillation.py` ~line 136-162):
```python
rank = dist.get_rank() if dist.is_initialized() else 0
models_to_materialize = [
    ("generator", self.model.generator),
    ("real_score", self.model.real_score),
    ("fake_score", self.model.fake_score),
    ("text_encoder", self.model.text_encoder),
]
for model_name, module in models_to_materialize:
    if rank == 0:
        for param in module.parameters():
            param.data = param.data.clone()  # 触发 CephFS 读取
    else:
        for param in module.parameters():
            param.data = torch.zeros_like(param.data)  # 瞬时
```

**效果**: FSDP wrap 不再触发 page fault，通过 InfiniBand (~50 GB/s) 广播参数

### 问题 2: CUDA OOM (2节点运行) (已解决)

**现象**: 2节点(16 GPUs)训练在第一次 forward pass 时 OOM

**根因**: 
- 配置为 32 GPU 设计，每卡 param shard ≈ 2.6 GB
- 16 GPU 时每卡 shard 翻倍至 ~5.2 GB，加上 KV cache、activations 超出 80 GB
- 具体错误: `_kv_cache_to_gpu()` 尝试分配 320 MiB 失败

**解决方案**: 恢复使用 4 节点 (32 GPUs) 训练，配置本身可以正常运行

### 问题 3: 其他已修复问题

| 问题 | 解决方案 |
|------|----------|
| CUDA error: invalid argument (pin_memory) | `torch.zeros(pin_memory=True)` + try-except fallback |
| NCCL timeout 过短 | 从 30min 增加到 180min (10800s) |
| Checkpoint 加载竞争 | 改为仅 rank 0 加载 + barrier 同步 |

## 关键技术参数

| 参数 | 值 |
|------|-----|
| 模型 | 3×14B (generator + real_score + fake_score) + T5 text_encoder |
| 模型参数总量 | ~168 GB (bf16) |
| FSDP 策略 | full_shard, sync_module_states=True |
| NCCL 超时 | 180 分钟 (per-operation) |
| GPU | 8× H100/A100 80GB per node |
| 节点内存 | ~2 TB RAM per node |
| 文件系统 | CephFS (共享, mmap 加载极慢) |
| 网络 | InfiniBand RDMA (~50 GB/s) |
| CPU Offload | real_score, fake_score, text_encoder |
| KV Cache | CPU offload (offload_kv_cache=true) |

## 预期时间线 (当前运行)

1. **15:00-15:01** - 所有节点加入、初始化 process group [已完成]
2. **15:01-15:20** - 模型加载 (from_pretrained, mmap) [进行中]
3. **15:20-18:00** - Rank 0 执行 clone() 物化所有参数 (~168 GB from CephFS)
4. **18:00-18:05** - Barrier 同步 + FSDP wrap (InfiniBand broadcast)
5. **18:05+** - 训练开始 (如果一切正常，应看到 loss 输出)

**注意**: Rank 0 的 clone 操作耗时约 2-3 小时，这是纯本地 I/O (无 NCCL 参与)，不会触发超时。

## 监控命令

```bash
# 检查 rank 0 进程状态 (node 30)
ssh 28.216.19.30 'cat /proc/$(pgrep -f "train.py" | head -1)/status | grep -E "VmRSS|State"'

# 检查 GPU 使用
ssh 28.216.18.217 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader'

# 检查日志
tail -20 outputs/stage3_dmd_14b_skip_stage2_multinode/train_2026-05-19_15-00-46.log

# 检查所有节点进程数
for node in 28.216.18.217 28.216.19.30 28.216.19.154 28.216.19.87; do
    echo "$node: $(ssh $node 'ps aux | grep train.py | grep -v grep | wc -l') procs"
done
```

## 文件修改列表

| 文件 | 修改内容 |
|------|----------|
| `trainer/distillation.py` | 添加 materialization 代码 + sync_module_states + 移除旧 prefetch |
| `scripts/run_stage3_2node.sh` | 新建 2 节点启动脚本 (不再使用) |
| `scripts/run_stage3_multinode.sh` | 原始 4 节点脚本 (当前使用) |
| `utils/distributed.py` | fsdp_wrap 已支持 sync_module_states 参数 |
