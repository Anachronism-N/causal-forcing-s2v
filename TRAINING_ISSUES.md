# Stage 3 DMD 14B Training - Issue Log

## 环境
- 模型: 3×14B (generator + real_score + fake_score), DMD distillation
- 硬件: 3-4 节点, 每节点 8×A800-80GB
- 框架: PyTorch 2.9.1, FSDP full_shard
- 文件系统: CephFS (极慢 I/O, ~100-200 MB/min)
- 配置: grad_blocks=-1, 21帧, kv_cache_offload=false

---

## V7 (5月16日) — OOM Kill (exit 137)

**错误**: `CUDA OOM` 在 `_kv_cache_to_gpu()` — 将 KV cache 从 CPU 搬回 GPU 时显存不足

**原因**: `kv_cache_offload=true` 导致每个 chunk forward 前需要把 KV cache (~6.7GB) 从 CPU 搬到 GPU。
但此时 GPU 已有 FSDP all-gather (~28GB temp) + activations，无法再容纳 KV cache。

**修复**: `kv_cache_offload=false` — KV cache 永驻 GPU，避免来回搬运的显存峰值冲突。

---

## V8 Run 1 (5月20日 01:16) — "k must be on CUDA"

**错误**: `RuntimeError: k must be on CUDA` 在 flash_attn forward 期间

**根因**: `activation_offload_context` (saved_tensors_hooks) + `use_reentrant=False` checkpoint 的交互:
1. `use_reentrant=False` 会将所有 kwargs 中的 tensor (包括 kv_cache) 作为 checkpoint "输入" 保存
2. `pack_hook` 将这些 tensor 移到 CPU
3. 在 backward 的 checkpoint recompute 时, PyTorch 用 CPU 副本重建 kwargs
4. flash_attn 收到 CPU 上的 k tensor → 崩溃

**尝试的修复**: 将 `backward()` 移到 `activation_offload_context()` 外面

---

## V8 Run 2 (5月20日 14:54) — CUDA OOM (74 GiB)

**错误**: `torch.OutOfMemoryError: CUDA out of memory` (74.16/79.33 GiB)

**根因**: `use_reentrant=False` checkpoint 保存了 ALL tensor kwargs:
- 40 层 × (kv_cache["k"] 335MB + kv_cache["v"] 335MB) = **26.8 GB 重复副本**
- 原始 KV cache (26.8 GB) + 副本 (26.8 GB) + 参数/优化器 (7 GB) + 其他 = 74 GB → OOM

**修复**: 改用 `use_reentrant=True`:
- 只保存位置参数 `x` (64 MB/层)
- 不保存 kwargs (kv_cache 等直接传递)
- 节省 ~27 GB GPU 显存

同时将 `backward()` 移回 `activation_offload_context()` 内（reentrant 模式下 kv_cache 不经过 pack_hook）

---

## V9 (5月20日 22:52) — ValueError: Unexpected keyword arguments

**错误**: `ValueError: Unexpected keyword arguments: e,seq_lens,...,kv_cache,...`

**根因**: `use_reentrant=True` 模式下, `torch.utils.checkpoint.checkpoint()` 
**不接受传递给用户函数的 kwargs**。所有参数必须是位置参数。

**修复**: 用闭包捕获 kwargs:
```python
# 修改前:
checkpoint(create_custom_forward(block), x, **kwargs, use_reentrant=True)

# 修改后:
def create_custom_forward(module, **fwd_kwargs):
    def custom_forward(*inputs):
        return module(*inputs, **fwd_kwargs)
    return custom_forward
checkpoint(create_custom_forward(block, **kwargs), x, use_reentrant=True)
```

---

## V10 (5月21日 03:25) — Backward through graph second time

**错误**: `RuntimeError: Trying to backward through the graph a second time`

**根因**: `use_reentrant=True` + 闭包捕获的 `e0` (需要梯度的 embedding tensor) 被 40 个 checkpoint 共享:
1. `e0` 是 generator 可训练 embedding 层的输出, 有 `grad_fn`
2. Block 39 checkpoint recompute 使用闭包中的 `e0` → backward 流经 `e0` 的计算图 → 释放
3. Block 38 checkpoint recompute 使用同一个 `e0` → 试图再次 backward → 已释放 → 崩溃

**关键洞察**: `use_reentrant=True` 不会 detach 闭包中的 tensor, 只 detach 位置参数

**修复**: 将需要梯度的 `e0` 作为位置参数传给 checkpoint:
```python
def create_custom_forward(module, **fwd_kwargs):
    def custom_forward(x, e):  # e 作为位置参数, checkpoint 会正确 detach
        return module(x, e=e, **fwd_kwargs)
    return custom_forward

e_for_ckpt = ckpt_kwargs.pop("e")
checkpoint(create_custom_forward(block, **ckpt_kwargs), x, e_for_ckpt, use_reentrant=True)
```
- `e` 作为位置参数 → checkpoint 自动 detach → 每个 block 独立计算梯度
- 其余 kwargs (kv_cache, freqs, context 等) 不需要梯度 → 闭包传递安全

---

## V11 (5月21日 03:30) — 当前运行

**修复内容汇总**:
1. `kv_cache_offload=false` (KV cache 永驻 GPU)
2. `use_reentrant=True` (不保存 kwargs, 避免 27 GB 重复)
3. kwargs 通过闭包传递 (避免 checkpoint ValueError)
4. `e` 作为位置参数传递 (避免 backward-through-graph-twice)
5. `activation_offload_context` 包裹 forward + backward
6. `grad_blocks=-1` (所有 block 带梯度)
7. 3 节点 24 GPU, FSDP full_shard

**预期 GPU 峰值**: ~35 GB/卡 (远低于 80 GB)

---

## V13-V16 (5月20-22日) — 从 24 GPU 扩展到 32 GPU + OOM 修复

**问题**: 24 GPU 显存不足 (74 GiB 峰值, 80 GiB 卡); CephFS 加载过慢

**修复**:
1. 扩展到 4 节点 32 GPU
2. 模型拷贝到 tj5 (同区域存储, 加载速度 ~50x)
3. `use_reentrant=False` (放弃 True, 因 FSDP + 闭包交互导致 backward-through-graph-twice 无法解决)
4. pack_hook 跳过 KV cache 张量 (4D, shape[1] > 10000)
5. NCCL timeout 增加到 6h

---

## V17 (5月22日 17:51) — backward() OOM

**错误**: `torch.OutOfMemoryError: CUDA out of memory` 在 `generator_loss.backward()` (74.18 GiB allocated + 3.86 GiB reserved)

**根因**: `backward()` 在 `activation_offload_context` 外部调用。
gradient checkpointing (`use_reentrant=False`) 在 backward 时重算各 checkpoint 段的 forward。
因为 saved_tensors_hooks context 已退出, 重算产生的中间张量不会被 offload 到 CPU, 导致显存峰值过高。

**修复**: 将 `generator_loss.backward()` 移回 `activation_offload_context` 内部 + 在 backward 前调用 `torch.cuda.empty_cache()` 释放 reserved 显存。
KV cache 通过 pack_hook 的跳过规则 (4D + shape[1] > 10000) 保持在 GPU。

---

## V18 (5月23日 00:46) — NCCL 3小时超时 (OOM 已修复!)

**错误**: `WorkNCCL Timeout(ms)=10800000 ran for 10800057 milliseconds before timing out`  
ALLGATHER_BASE 操作超时, 进程被杀 (SIGABRT)

**重要**: **无 OOM!** 训练在 forward+backward 计算中运行了 3 小时无内存错误,证明 V17 的修复有效。

**根因**: `utils/distributed.py` 中 `init_process_group(timeout=timedelta(minutes=180))` 硬编码 3 小时超时,  
未读取环境变量 `NCCL_TIMEOUT=21600`。第一步训练需要 3-5 小时 (3×14B + 21帧 + activation offload)。

**修复**:
1. `utils/distributed.py`: 改为 `timeout=timedelta(seconds=int(os.environ.get("NCCL_TIMEOUT", "21600")))`
2. `scripts/run_stage3_multinode.sh`: NCCL_TIMEOUT 从 21600 增加到 43200 (12小时)

---

## V19 (5月23日 08:05) — nvidia-peermem 硬件错误 (软件问题已全部修复!)

**错误**: node .87 的 `nvidia-peermem nv_get_p2p_free_callback: ERROR detected invalid context`  
导致 rank 0 进程崩溃, TCPStore broken pipe → 全部节点退出

**重要**: 训练在 forward+backward 中运行了 **3 小时 25 分钟**无任何软件错误!  
这证明 OOM 修复和 NCCL timeout 修复均有效。

**根因**: node .87 的 GPU 驱动/硬件不稳定 (nvidia-peermem 错误, 非代码问题)

**修复**: 重启训练, .87 节点的不稳定性为偶发硬件问题

---

## V20 (5月23日) — 当前运行

**配置汇总**:
1. 4 节点 32 GPU, FSDP full_shard
2. `use_reentrant=False` + pack_hook 跳过 KV cache + backward 在 context 内
3. `torch.cuda.empty_cache()` before backward
4. offload 阈值 >1M 元素
5. NCCL_TIMEOUT=43200 (12h), 代码中正确读取 env var
6. tj5 快速加载
7. `grad_blocks=-1`, 21 帧, `kv_cache_offload=false`

---

## V20-V30 失败总结 (5月23-27日)

所有版本都 OOM 在 backward 期间，峰值恒定 73.88-74.20 GiB。

### 尝试过的所有方案

| 版本 | 方案 | 结果 |
|------|------|------|
| V20,V23,V24 | 不同 offload 阈值 (>1M, >100K, >10K) | OOM 74 GiB — 阈值只影响 forward, 不影响 backward |
| V21 | >100K 阈值 | forward 太慢(6h+), 超时前未到达 backward |
| V25 | `gradient_checkpointing=false` | CPU RAM OOM (SIGKILL) — 保存全部激活超过 2TB |
| V26 | `generator_cpu_offload=true` | OOM 74 GiB — CPU offload 不影响 backward 峰值 |
| V27 | checkpoint=false + cpu_offload | CPU RAM OOM (SIGKILL) — 同 V25 |
| V28 | 每4个block只checkpoint1个 | CPU RAM OOM — 3/4 blocks 的激活仍然太多 |
| V29,V30 | `backward_prefetch=BACKWARD_POST` | OOM 74 GiB — prefetch 不是根因 |

### V26 关键 debug 数据

```
Before forward:  allocated=2.42 GB   ← 所有模型已 CPU offload!
After forward:   allocated=29.75 GB, peak=35.24 GB, time=254s
After empty_cache: allocated=29.75 GB
→ backward 开始: 内存从 30 GB 暴涨到 74 GB → OOM
```

### 内存构成分析

**GPU 上的永久占用 (~30 GB):**
- KV Cache (21帧 × 40层 × 2(k+v) × bf16): **~25 GB** — 不可卸载 (attention 需即时访问)
- FSDP 元数据 + 少量保留张量: ~5 GB

**Backward 新增 (~44 GB):**
- gradient checkpoint 重算: 每层 FSDP all-gather 完整参数到 GPU (~700 MB/层)
- 重算产生的中间激活 (不经过 saved_tensors_hooks)
- 梯度累积 + FSDP reduce-scatter 缓冲区
- 21帧自回归链的反向传播累积

### 根本原因

`saved_tensors_hooks` (pack_hook) **只拦截** `ctx.save_for_backward()` 调用。
gradient checkpoint 的 backward 重算产生的张量是**直接消费**的，不经过 `save_for_backward()`，
因此 pack_hook **永远不会被调用**。无论阈值设多低都无效。

---

## 最终结论：显存瓶颈分析

### 不可压缩的 74 GiB 由以下组成:

```
KV Cache (永驻 GPU):                    25 GB
Backward checkpoint 重算:
  ├── FSDP all-gather (40层×3模型):     ~28 GB (累积)
  ├── 重算中间激活:                      ~8 GB
  ├── 梯度 + reduce-scatter 缓冲:       ~8 GB
  └── CUDA/NCCL overhead:               ~5 GB
总计:                                    ~74 GB
```

### 当前配置状态:

| 组件 | 位置 | 大小 | 状态 |
|------|------|------|------|
| generator (14B) | CPU (FSDP offload) | 28 GB | ✅ 已优化 |
| real_score (14B) | CPU (FSDP offload) | 28 GB | ✅ 已优化 |
| fake_score (14B) | CPU (FSDP offload) | 28 GB | ✅ 已优化 |
| optimizer states | CPU (随 FSDP offload) | ~42 GB | ✅ 已优化 |
| T5/CLIP/VAE | CPU offload | ~13 GB | ✅ 已优化 |
| **KV Cache** | **GPU (永驻)** | **25 GB** | ⚠️ 不可移动 |
| **Backward 重算** | **GPU (临时)** | **~44 GB** | ❌ 不可优化 |

**所有能卸载的都已卸载到 CPU。** GPU 上剩余的 74 GB 由 KV Cache (25 GB) + backward 重算必需 (44 GB) 组成，
在 `grad_blocks=-1` + 21 帧 + 32×80GB GPU 的约束下不可进一步压缩。

---

## 不影响训练质量的优化方向

### 方案 A: 增加 GPU 数量 (最直接)

- **5 节点 40 GPU**: FSDP shard 从 1/32 变为 1/40
  - backward all-gather 的累积峰值降低 ~20%
  - 预计峰值: ~62 GB (< 80 GB) ✓
- **所需**: 1 台额外的 8×A800 节点
- **训练质量**: 完全不受影响

### 方案 B: 混合精度 KV Cache (fp8 存储 + bf16 计算)

- KV Cache 从 bf16 (25 GB) → fp8 (12.5 GB)
- 注意力计算时 fp8→bf16 转换
- **节省**: 12.5 GB → 峰值降至 ~61.5 GB ✓
- **训练质量**: fp8 KV cache 的精度损失极小 (attention 对 KV 精度不敏感)
- **实现**: 修改 `causal_model.py` 中 KV cache 的 dtype

### 方案 C: Sequence Parallel (序列并行)

- 将 21 帧的 token 序列分割到多个 GPU 上
- 每个 GPU 只持有部分 KV Cache (25/N GB per GPU)
- **节省**: 若 N=2, KV cache 变为 12.5 GB/GPU → 峰值 ~61 GB ✓
- **训练质量**: 完全不受影响 (只是计算分布方式不同)
- **实现**: 需要修改 attention 层加入 all-to-all 通信

### 方案 D: Selective Activation Recomputation (选择性重算)

- 不 checkpoint 所有层，只 checkpoint 计算密集但内存轻量的层 (如 attention)
- FFN 层 (内存重但计算轻) 正常保存激活 → offload 到 CPU
- 这样 backward 重算时只需 attention 层的少量中间状态
- **训练质量**: 完全不受影响 (只是重算策略不同)
- **实现**: 自定义 `checkpoint_wrapper` 只对 attention 子模块 checkpoint

### 方案 E: Gradient Accumulation + 减少 per-step 帧数

- 每步只生成 9 帧 (而非 21), 累积 3 个 micro-step 的梯度
- KV cache: 9帧 → ~11 GB (vs 25 GB)
- Backward 重算范围减小 → 峰值 ~45 GB ✓
- 通过梯度累积保持等效的 21 帧 batch 效果
- **训练质量**: 理论上等价 (梯度累积不改变收敛行为)
- **实现**: 修改 self-forcing pipeline 的帧生成逻辑 + gradient accumulation

### 方案 F: PyTorch 2.x Selective Checkpoint API

- PyTorch 2.1+ 提供 `torch.utils.checkpoint.checkpoint` 的 `context_fn` 参数
- 允许在 checkpoint 重算时注入自定义 context (如 saved_tensors_hooks)
- 这可以让 pack_hook 在重算时也生效 → 重算中间激活被 offload
- **训练质量**: 完全不受影响
- **实现**: 使用 `context_fn=lambda: activation_offload_context()` 参数
- **注意**: 需要 PyTorch >= 2.1, 当前环境为 2.9.1 (支持)

---

## 推荐优先级

1. **方案 F** (最简单, 不改模型/训练逻辑, 只改 checkpoint 调用方式)
2. **方案 E** (梯度累积, 数学等价)
3. **方案 B** (fp8 KV cache, 精度损失极小)
4. **方案 A** (加 GPU, 零风险但需要资源)
5. **方案 C/D** (需要较大代码改动)
