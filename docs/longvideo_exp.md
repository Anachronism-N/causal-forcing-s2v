# Long Video Generation — Training-Free 实验规划

> **原则**: 所有实验不允许修改现有代码文件。每个实验需在新 git 分支上创建独立的 Python 文件来实现。

## 一、背景

当前 Stage 4 (S2V Audio DMD) 正在训练中。我们希望利用已有的模型权重（Stage 1-3 I2V checkpoint），通过 **training-free** 的推理时修改来提升长视频生成质量。所有方案都可以在推理时直接验证，无需重新训练。

### 当前系统关键参数

| 参数 | 默认值 | 位置 |
|------|--------|------|
| frame_seq_length | 1560 tokens/frame | `pipeline/causal_inference.py:34` |
| num_transformer_blocks | 30 | `pipeline/causal_inference.py:33` |
| max_attention_size | 32760 (21 frames) | `wan/modules/causal_model.py:80` |
| **sink_size** | **0 (未开启)** | `wan/modules/causal_model.py:68` |
| **local_attn_size** | **-1 (全局attention, 无窗口限制)** | `wan/modules/causal_model.py:67` |
| KV cache | 线性追加, 无驱逐 (默认配置) | `wan/modules/causal_model.py:210-232` |
| RoPE | 3D分解: temporal(1/3) + height(1/3) + width(1/3) | `wan/modules/causal_model.py:31-59` |
| 帧配置 | `[1, 4, 4, 4, 4, 4]` (I2V) 或 `[4, 4, 4, ...]` (T2V) | `pipeline/causal_inference.py:76-86` |
| num_heads | 12 | KV cache shape `[B, L, 12, 128]` |
| head_dim | 128 | KV cache shape `[B, L, 12, 128]` |

### 当前 KV Cache 机制 — 重要说明

**当前默认配置 (所有 Stage 1-3 训练/推理) 的 KV Cache:**

```
默认: sink_size=0, local_attn_size=-1

KV Cache 布局: [token_0, token_1, token_2, ..., token_N]
               ← 线性追加, 无驱逐, 无 sink →

大小: num_output_frames * frame_seq_length (动态) 或 32760 tokens (21帧)
Attention: 所有已缓存 token 参与 (受 max_attention_size=32760 上限)
驱逐: 不发生 (因为 local_attn_size=-1 时不进入驱逐分支)
```

**唯一开启 sink 的配置**: `long_video/configs/rolling_forcing_dmd_i2v_local.yaml`
- `sink_size: 3` (3帧 = 4680 tokens 作为 sink)
- `local_attn_size: 12` (12帧窗口 = 18720 tokens)
- 此配置下才有 FIFO 驱逐 + sink 保留行为

**训练时不需要 sink token**: 训练走 `kv_cache is None` 的 teacher forcing 分支 (`causal_model.py:122-196`), 完全不涉及 KV cache 管理。Sink token 是纯推理时的 cache 管理策略。

### 测试数据

**路径**: `/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf`

```
test_model_perf/
├── image/       10 张参考图 (000001-000003.jpg 832x480, 000004-000010.png 1920x1080)
├── 16-9/        同上 10 张 (16:9 比例)
├── prompt/      10 个文本提示 (000001-000010.txt)
└── target_crop_info_16-9.json
```

使用 Stage 3 I2V checkpoint 进行推理, 输入为参考图 + 对应 prompt。

---

## 二、参考代码库

所有仓库已克隆到 `references/` 目录:

| 仓库 | Python文件数 | 基于Wan2.1 | 核心机制 | 可提取的独立实验 |
|------|-------------|-----------|---------|----------------|
| `DeepForcing/` | 67 | ✅ 同一代码库 | Deep Sink + Participative Compression + Sink RoPE | EXP-1, EXP-6, EXP-7 |
| `Reward-Forcing/` | 77 | ✅ 同一代码库 | EMA-Sink (α=0.999) | EXP-3 |
| `RollingSink/` | 39 | ✅ Causal Forcing | Bidirectional Rolling Sink | EXP-8 |
| `infinity-rope/` | 70 | ✅ Self-Forcing | Block-Relativistic RoPE + KV Flush | EXP-9 |
| `AvatarForcing/` | 39 | ✅ Wan2.1 | Dual-Anchor RoPE + Audio Zero-Pad | (参考实现) |
| `FreeLOC/` | 35 | ✅ Wan2.1-1.3B | VRPR 多粒度位置重编码 + Layer-Adaptive | EXP-4, EXP-5 |
| `LiveAvatar/` | 104 | ⚠️ 有较多改动 | Adaptive Sink + Noisy KV Cache | EXP-10, EXP-11 |
| `Helios/` | 122 | ⚠️ 14B 不同 | Adaptive Anti-Drifting | EXP-12 |
| `OmniForcing/` | 143 | ❌ LTX-2 | Identity RoPE for Audio Sink | (Stage 4 音频相关) |
| `LoL/` | 0 (仅README) | N/A | Multi-head RoPE Jitter | EXP-2 (论文实现) |
| `Relax-Forcing/` | 0 (仅论文) | N/A | Relaxation-based KV Selection | (无代码, 参考设计) |
| `PackForcing/` | 0 (仅文档) | N/A | 3D Conv KV 压缩 | (无代码) |

### 可提取机制完整清单

从所有有代码的仓库中, 按类别整理出 **全部可独立提取的 training-free 机制**:

**A. RoPE 修改 (5种)**

| 机制 | 来源 | ai_suggestion编号 | 有代码 | 适用I2V |
|------|------|-------------------|--------|---------|
| Sink RoPE Delta 补偿 | DeepForcing | 1A | ✅ | ✅ |
| Multi-head RoPE Jitter | LoL (论文) | 1B | ❌ (论文实现) | ✅ |
| VRPR 多粒度位置重编码 | FreeLOC | 1D | ✅ | ✅ |
| Block-Relativistic RoPE | infinity-rope | — | ✅ | ✅ |
| Identity RoPE (Audio Sink) | OmniForcing | 1C | ✅ | ❌ (仅音频) |

**B. KV Cache 管理 (7种)**

| 机制 | 来源 | ai_suggestion编号 | 有代码 | 适用I2V |
|------|------|-------------------|--------|---------|
| EMA-Sink | Reward-Forcing | 2D | ✅ | ✅ |
| Participative Compression (Top-C) | DeepForcing | 2B | ✅ | ✅ |
| Bidirectional Rolling Sink | RollingSink | — | ✅ | ✅ |
| Adaptive Attention Sink | LiveAvatar | 2C | ✅ | ✅ |
| Noisy KV Cache | LiveAvatar | 2F | ✅ | ✅ |
| Layer-Adaptive Strategy | FreeLOC | 2G | ✅ | ✅ |
| Deep Sink (大比例 sink) | DeepForcing | 2A | ✅ | ✅ |

**C. Latent 校正 (1种)**

| 机制 | 来源 | ai_suggestion编号 | 有代码 | 适用I2V |
|------|------|-------------------|--------|---------|
| Adaptive Anti-Drifting | Helios | — | ✅ | ✅ |

**未纳入实验的机制及原因:**
- **Identity RoPE (OmniForcing)**: 仅适用于音频 Sink Token, 与 I2V 无关, 待 Stage 4 S2V 时再考虑
- **Anchor-Audio Zero-Padding (AvatarForcing)**: 仅适用于音频条件, I2V 无音频输入
- **Structured Memory / Relaxation Score (Relax-Forcing)**: 无代码可参考, 设计思路已融入 EXP-6 (Participative Compression) 的候选帧选择策略
- **3D Conv KV 压缩 (PackForcing)**: 无代码, 且需要训练
- **DR-RoPE 双参考注入 (Grounded Forcing)**: 未克隆, 无代码

---

## 三、实验方案详细设计

### 优先级总览

| 编号 | 名称 | 优先级 | 核心改动 | 依赖 sink | 有代码参考 | 实现状态 |
|------|------|--------|---------|----------|-----------|---------|
| **EXP-1** | Sink RoPE Re-alignment | P0 | RoPE 补偿 | ✅ | DeepForcing | ✅ 已完成 |
| **EXP-2** | Multi-head RoPE Jitter | P0 | Per-head 频率扰动 | ❌ | LoL 论文 | ✅ 已完成 |
| **EXP-3** | EMA-Sink | P0 | Cache 驱逐时 EMA 融合 | ✅ | Reward-Forcing | ✅ 已完成 |
| **EXP-4** | VRPR 多粒度位置重编码 | P0 | RoPE 位置折叠 | ❌ | FreeLOC | 待实现 |
| **EXP-5** | Layer-Adaptive Selective Apply | P0 | 按层选择性应用 | ❌ | FreeLOC | 待实现 |
| **EXP-6** | Participative Compression | P1 | Top-C token 选择 | ✅ | DeepForcing | 待实现 |
| **EXP-7** | Deep Sink (大比例 sink) | P1 | Sink 占比 50%+ | ✅ | DeepForcing | 待实现 |
| **EXP-8** | Bidirectional Rolling Sink | P1 | 双向 Sink 滚动更新 | ✅ | RollingSink | 待实现 |
| **EXP-9** | Block-Relativistic RoPE | P1 | 块相对位置编码 | ❌ | infinity-rope | 待实现 |
| **EXP-10** | Adaptive Attention Sink | P2 | 生成帧替换参考图 Sink | ✅ | LiveAvatar | 待实现 |
| **EXP-11** | Noisy KV Cache | P2 | 存储带噪中间状态 | ✅ | LiveAvatar | 待实现 |
| **EXP-12** | Adaptive Anti-Drifting | P2 | Latent 漂移检测+校正 | ❌ | Helios | 待实现 |

---

### EXP-1: Sink RoPE Re-alignment (Deep Forcing) [已完成]

**优先级**: P0 | **状态**: ✅ 已完成

**论文**: Deep Forcing (arxiv:2512.05081)

**原理**: 当 KV cache 发生滚动驱逐后, sink token 的 temporal RoPE 位置不再与实际时间对齐。需要对 sink token 的 key 做 temporal RoPE delta 旋转补偿。

**前提条件**: 需要 `sink_size > 0` + `local_attn_size > 0`, 且生成帧数超过窗口大小触发驱逐

**参考代码**: `references/DeepForcing/wan/modules/causal_model.py` → `_rope_time_delta_mul_()` (lines 26-58)
```python
# 核心逻辑:
# 1. 取 key 的前 2*t_c 个 real channels (temporal 维度)
# 2. 计算 delta_frames = num_evicted_tokens / frame_seqlen
# 3. 对 sink key 施加 exp(i * ω * delta_frames) 复数旋转
```

**实现文件**: `wan/modules/causal_model_exp1.py` + `configs/exp1_sink_rope.yaml` + `inference_exp1.py`

---

### EXP-2: Multi-head RoPE Jitter (LoL) [已完成]

**优先级**: P0 | **状态**: ✅ 已完成

**论文**: LoL - Longer than Longer (arxiv:2601.16914)

**原理**: RoPE 的周期性导致 "sink-collapse" — 所有 attention head 在某些时间 horizon 同时对 sink frame 分配过高权重。通过对每个 head 施加独立的频率扰动打破全局相位同步。

**公式**: `θ̂_h = θ_0 × (1 + σ_θ · ε_h), ε_h ~ U[-1,1], σ_θ = 0.8`

**效果量化**: Sink-Collapse Max: 73.06 → 16.67 (降低 77%), 可连续生成 12 小时 (43200 帧)

**实现文件**: `wan/modules/causal_model_exp2.py` + `configs/exp2_rope_jitter.yaml` + `inference_exp2.py`

---

### EXP-3: EMA-Sink (Reward Forcing) [已完成]

**优先级**: P0 | **状态**: ✅ 已完成

**论文**: Reward Forcing (arxiv:2512.04678, CVPR 2026 Highlight)

**原理**: 标准 FIFO 驱逐直接丢弃旧 token。EMA-Sink 将被驱逐的 KV token 通过动量更新融合进 sink token, 使 sink 持续吸收历史信息。

**公式**: `sink_new = α × sink_old + (1 - α) × evicted_tokens, α = 0.999`

**重要**: EMA-Sink (KV cache 推理时融合) 与训练 EMA (模型权重平均) 完全不同, 互不影响。

**参考代码**: `references/Reward-Forcing/wan/modules/causal_model.py` → `incremental_update()` (lines 88-108)

**实现文件**: `wan/modules/causal_model_exp3.py` + `configs/exp3_ema_sink.yaml` + `inference_exp3.py`

---

### EXP-4: VRPR 多粒度位置重编码 (FreeLOC) [待实现]

**优先级**: P0 | **状态**: 待实现

**论文**: FreeLOC (CVPR 2026)

**原理**: 将超出训练长度的相对位置 "折叠" 回训练区间。近距离帧保持精确位置, 中/远距离帧进行渐进量化, 避免 RoPE OOD 崩溃。

**三级量化策略**:
```
D1 (细粒度): 窗口内 (< window_size_1 帧) → 保持精确帧位置
D2 (中粒度): 窗口外近处 (window_size_1 ~ window_size_2) → 每 group_size_1=2 帧共享位置
D3 (粗粒度): 远处 (> window_size_2) → 每 group_size_2=8 帧共享位置, 且 clip 到 max=20
```

**参考代码**:
- `references/FreeLOC/wan/modules/model_freeloc.py`:
  - `prepare_flexattention_VRPR()` (lines 50-64): 生成 4 种 flex_attention block mask
  - `generate_VRPR_mask_mod()` (lines 106-134): 4 种 mask pattern 的生成函数
  - `rope_apply_custom_fp()` (lines 334-366): 自定义帧位置的 RoPE 应用
  - `WanSelfAttention.forward()` (lines 519-578): VRPR attention 主流程
- `references/FreeLOC/wan/modules/attention.py`:
  - `vrpr_attention()` (lines 284-403): 5 路 attention 的 LSE 稳定组合
- `references/FreeLOC/wan/runtime_config_freeloc.py`:
  - 默认配置: `window_size_1=12, window_size_2=20, group_size_1=2, group_size_2=8` (41帧)

**实现注意事项**:
- VRPR 原始实现使用 **flash_attention (对角局部) + flex_attention (4种 shifted pattern)** 混合方案
- flex_attention 需要 `torch.nn.attention.flex_attention` (PyTorch 2.5+)
- 我们的推理路径使用 flash_attention, 需要评估是否可以简化为纯 flash_attention 实现
- 如果无法使用 flex_attention, 可以先实现简化版: 仅做位置量化折叠, 不做 multi-pattern attention

**简化方案 (推荐先做)**:
- 仅修改 `causal_rope_apply()` 中的帧索引计算: 对超出训练窗口的帧位置进行量化折叠
- 不需要改变 attention 计算方式, 改动量 ~30 行
- 完整版 VRPR + TSA 作为后续优化

**代码量**: 简化版 ~30 行, 完整版 ~250 行

**预期效果**: 消除 RoPE 位置越界崩溃, 4x 视频长度外推

---

### EXP-5: Layer-Adaptive Selective Apply (FreeLOC) [待实现]

**优先级**: P0 | **状态**: 待实现

**论文**: FreeLOC (CVPR 2026)

**原理**: 通过离线探测 (probing) 发现, 并非所有 transformer 层都对 RoPE OOD 敏感。仅在敏感层上应用 RoPE 修改, 非敏感层保持原始行为。

**FreeLOC 探测结果** (30层中的17层敏感):
```python
sensitive_layers = [0, 1, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 18, 22, 23, 24, 25]
```

**参考代码**: `references/FreeLOC/wan/runtime_config_freeloc.py`
- `default_rope_relative_layers`: 敏感层列表 (line 10)
- 模型 forward 中根据 block index 判断是否应用修改

**实现方式**:
- 这是一个**通用增强模块**, 可叠加到 EXP-1/2/4/9 等任何 RoPE 修改实验上
- 在 monkey patching 时, 根据 block index 决定是否替换 forward
- 需要先确认我们的 1.3B 模型的敏感层是否与 FreeLOC 的结果一致 (可能需要自行探测)

**代码量**: ~15 行 (修改 patch 逻辑中的循环)

**预期效果**: 减少不必要的修改, 保持非敏感层的原始质量, 提升效率

---

### EXP-6: Participative Compression (Deep Forcing) [待实现]

**优先级**: P1 | **状态**: 待实现

**论文**: Deep Forcing (arxiv:2512.05081)

**原理**: 替代 FIFO 驱逐。基于 attention score 从 old region 中选择最重要的 Top-C 个 token 保留, 其余丢弃。配合 Deep Sink + RoPE delta 补偿组成完整的 Deep Forcing 方案。

**参考代码**: `references/DeepForcing/wan/modules/causal_model.py`
- `PCConfig` (lines 92-108): 配置类
  - `capacity=1560*16` (总 KV 容量)
  - `window=1560*4` (近期窗口)
  - `fusion="sum"` (attention score 融合方式)
  - `topc_max_reuse=7` (token 最大重用次数)
- `_mkv_select_indices()` (lines 121-180): Top-C 选择算法
  - 保护 sink region, 从 candidate region 按 attention score 排序
  - 支持 reuse count 限制防止 token 固化
- `_mkv_prune_cache()` (lines 182-261): 原地 cache 压缩
  - gather 保留的 token 到 buffer 前部, 后部清零
- Attention score fusion (lines 471-495):
  - `"sum"` 模式: 将近期 query 求和后与所有 key 做 BMM
  - `"max"` 模式: 分 chunk 计算后取逐元素 max

**Deep Forcing 完整 cache 布局**:
```
[Deep Sink (50%)] + [Top-C Selected (30%)] + [Recent Tail (20%)]
   ↑ delta RoPE 补偿     ↑ delta RoPE 补偿      ↑ 正常 RoPE
```

**修改点**:
- 创建 `wan/modules/causal_model_exp6.py`
- 实现 PCConfig + Top-C 选择 + cache 压缩
- 需要 EXP-1 (Sink RoPE) 配合使用 → 可组合为完整 Deep Forcing 复现

**代码量**: ~200 行

**预期效果**: 配合 EXP-1 + EXP-7 实现 12x temporal extrapolation

---

### EXP-7: Deep Sink — 大比例 Sink (Deep Forcing) [待实现]

**优先级**: P1 | **状态**: 待实现

**论文**: Deep Forcing (arxiv:2512.05081)

**原理**: 标准 sink_size=3 仅保留最初 3 帧。Deep Sink 将 sink 比例提升到 cache 的 50%, 为长视频提供更强的全局锚点。

**参考代码**: `references/DeepForcing/wan/modules/causal_model.py` (lines 596-641)
- `delta = 21 - (PC.capacity // 1560)` 计算帧偏移
- Sink 帧也需要 delta RoPE 补偿 (复用 `_rope_time_delta_mul_`)

**实现方式**:
- 本质是 config 变更: `sink_size=10` (占比 ~50%)
- 配合 EXP-1 (Sink RoPE 补偿) 确保大量 sink 帧的 RoPE 正确
- 可独立测试, 也可与 EXP-6 (PC) 组合

**代码量**: ~10 行 (主要是 config)

**预期效果**: 更多历史帧作为 sink 锚点, 提升全局一致性

---

### EXP-8: Bidirectional Rolling Sink (RollingSink) [待实现]

**优先级**: P1 | **状态**: 待实现

**论文**: Rolling Sink (arxiv:2602.07775)

**原理**:
1. 额外存储 pre-RoPE 的 `k_original` / `v_original`
2. 在 timestep=0 (context update pass) 时, 从历史帧的 original KV 中选取窗口
3. 对窗口帧重新施加 RoPE (使用当前帧位置) 后替换 sink slot
4. 交替正向/反向选取, 形成双向滚动

**参考代码**: `references/RollingSink/wan/modules/causal_model.py`
- Pre-RoPE 存储 (lines 237-239): `kv_cache["k_original"]`, `kv_cache["v_original"]`
- Rolling 核心逻辑 (lines 247-278):
  - 触发条件: `timestep == 0 and current_end - 3*frame_seqlen >= max_attention_size`
  - 方向判断: `reverse = (current_start_frame_RS // reverse_window_size) % 2 == 1`
  - 正向: `left = pos % window_size; right = left + 3`
  - 反向: `right = window_size - (pos % window_size); left = right - 3`, 并 flip
  - 重新施加 RoPE: `causal_rope_apply(re_k_cache, grid_sizes, freqs, start_frame=current_start_frame_RS)`

**修改点**:
- 创建 `wan/modules/causal_model_exp8.py`
- 扩展 KV cache 结构: 新增 `k_original`, `v_original` buffer
- 在 timestep=0 时实现 rolling 替换逻辑
- 需要修改 pipeline 传入 timestep 信息

**代码量**: ~80 行

**预期效果**: Sink 不再是静态的初始帧, 而是动态刷新的历史摘要, 5min → 30min 视频

---

### EXP-9: Block-Relativistic RoPE (Infinity-RoPE) [待实现]

**优先级**: P1 | **状态**: 待实现

**论文**: Infinity-RoPE (arxiv:2511.20649, CVPR 2026)

**原理**: 每个新生成的 block 使用 base model 最大帧 horizon 的相对位置编码, 而非绝对位置。之前 block 的 KV 向后旋转保持相对 temporal 几何关系。

**参考代码**: `references/infinity-rope/wan/modules/causal_model.py`
- `block_relativistic_rope()` (lines 47-83): 块相对 RoPE, 将 freqs 按 (F, H, W) 分解后重组
- `rope_cut()` (lines 27-44): 场景切换时的位置不连续处理 (从 frame 45 开始 3 帧过渡)
- KV cache eviction (lines 231-296): 标准 FIFO 驱逐, 保护 sink

**修改点**:
- 创建 `wan/modules/causal_model_exp9.py`
- 替换 `causal_rope_apply()` 为 block-relativistic 版本
- 可选: 配合 KV flush (场景切换时只保留 sink + last frame)

**代码量**: ~60 行

**预期效果**: 消除固定 temporal position 限制, 支持超长生成

---

### EXP-10: Adaptive Attention Sink (LiveAvatar) [待实现]

**优先级**: P2 | **状态**: 待实现

**论文**: LiveAvatar (arxiv:2412.10433)

**原理**: 用户传入的参考图 (real data) 与模型生成的帧 (generated data) 存在分布差异。在生成完第一个 block 后, 用模型生成的首帧替换参考图作为后续所有帧的 Sink。

**参考代码**: `references/LiveAvatar/liveavatar/models/wan/causal_s2v_pipeline_tpp.py` (lines 1111-1114)
```python
if block_index == 0:  # cache new ref
    ref_latents = block_latents.unsqueeze(0)[:,:,0:1]
    # 更新 attention sink anchor 到 generated image
```

**LiveAvatar 的 Dual KV Cache 架构** (`references/LiveAvatar/liveavatar/models/wan/causal_model_s2v.py`):
- `CausalWanS2VSelfAttention` (lines 224-345): 分离 noisy KV 和 condition KV
- `kv_cache["k"]` / `kv_cache["v"]`: 当前生成的 noisy 中间状态
- `kv_cache["cond_k"]` / `kv_cache["cond_v"]`: 条件/参考帧 (sink)
- Attention: `cat([noisy_kv, cond_kv])` 后计算

**实现方式**:
- 在 pipeline inference 循环中, 当 block_index == 0 时:
  1. 记录当前生成的首帧 latent
  2. 用该 latent 重新计算 Q/K/V
  3. 替换 KV cache 中的 sink 区域
- 改动在 pipeline 层, 不修改 attention 模块

**代码量**: ~30 行

**预期效果**: 消除参考图与生成域的分布差异, 减少长视频颜色漂移

---

### EXP-11: Noisy KV Cache (LiveAvatar) [待实现]

**优先级**: P2 | **状态**: 待实现

**论文**: LiveAvatar (arxiv:2412.10433)

**原理**: 在 KV Cache 中不保存完全去噪的 (clean) 帧, 而是保存带有少量噪声的中间隐状态。噪声充当 "低通滤波器", 抹平高频累积伪影, 同时保留低频动作结构。

**参考代码**: `references/LiveAvatar/liveavatar/models/wan/causal_model_s2v.py` (lines 283-340)
- KV cache 更新 (lines 303-304):
  ```python
  kv_cache["k"][:, current_start:(current_start+seg_len_block)] = roped_key
  kv_cache["v"][:, current_start:(current_start+seg_len_block)] = v
  ```
  这里 `roped_key` / `v` 来自中间 timestep 的特征, 不是最终去噪结果

**实现方式**:
- LiveAvatar 的实现与其架构深度耦合 (Timestep-Forcing Pipeline Parallelism)
- 简化适配: 在 KV cache 写入时, 对 clean K/V 添加少量高斯噪声
  ```python
  noisy_k = clean_k + noise_scale * torch.randn_like(clean_k)
  ```
- 或者: 在特定 denoising step (非最终 step) 截取 K/V 存入 cache

**代码量**: ~20 行

**预期效果**: 抑制高频伪影累积, 提升长视频细节保持

---

### EXP-12: Adaptive Anti-Drifting (Helios) [待实现]

**优先级**: P2 (独立模块, 可与任何方案叠加) | **状态**: 待实现

**论文**: Helios (arxiv:2603.04379)

**原理**: 在推理时 EMA 追踪 latent 统计量 (mean/variance), 当检测到分布漂移时, 对 latent 注入校正 noise。

**参考代码**: `references/Helios/helios/utils/utils_base.py` → `AdaptiveAntiDrifting` (lines 673-745)
```python
class AdaptiveAntiDrifting:
    def __init__(self, rho_mu=0.9, rho_sigma=0.9, delta_mu=0.15, delta_sigma=0.15):
        ...
    def compute_latent_statistics(self, latent_chunk):  # lines 704-709
        mean = latent_chunk.mean(dim=[2,3,4])  # [B, C]
        var = latent_chunk.var(dim=[2,3,4])
    def update_global_statistics(self, current_mean, current_var):  # lines 711-718
        self.global_mean = rho_mu * self.global_mean + (1-rho_mu) * current_mean  # EMA
    def detect_drift(self, current_mean, current_var):  # lines 720-729
        mean_drift = torch.norm(current_mean - self.global_mean, p=2).mean()
        return (mean_drift > delta_mu) and (var_drift > delta_sigma)
    def apply_frame_aware_corruption(self, latents, strength=0.1):  # lines 731-740
        return latents + strength * torch.randn_like(latents)
```

**Pipeline 集成** (`references/Helios/helios/pipelines/pipeline_helios.py`, lines 1432-1445):
- 每个 chunk 生成后: 计算统计量 → 更新 EMA → 检测漂移 → 如有漂移则注入噪声

**修改点**:
- 创建 `pipeline/utils/anti_drifting.py`, 移植 `AdaptiveAntiDrifting` 类
- 在推理 pipeline 的 block 生成循环后插入 drift 检测与修正
- 完全独立模块, 不修改 attention 或 cache 逻辑

**代码量**: ~70 行

**预期效果**: 通用的推理时 drift 校正, 可与 EXP-1~11 的任意方案叠加

---

## 四、实验执行策略

### Phase 1 — P0 快速验证 (独立实验, 可全部并行)

```
EXP-1 (Sink RoPE 补偿)     ← ✅ 已完成, 分支 exp/sink-rope-realign
EXP-2 (RoPE Jitter)        ← ✅ 已完成, 分支 exp/rope-jitter
EXP-3 (EMA-Sink)           ← ✅ 已完成, 分支 exp/ema-sink
EXP-4 (VRPR 位置折叠)      ← 待实现, 分支 exp/vrpr-freeloc
EXP-5 (Layer-Adaptive)     ← 待实现, 可叠加到 EXP-1/2/4 上
```

Phase 1 中所有实验完全独立, 可并行运行评估。

**EXP-4 和 EXP-5 为什么是 P0:**
- FreeLOC 是 CVPR 2026 论文, 基于 Wan2.1-1.3B, 架构完全兼容
- VRPR 是一种与 EXP-1/2 互补的 RoPE 修改策略:
  - EXP-1: 修正 sink token 的 RoPE 位移
  - EXP-2: 打破 multi-head 相位同步
  - EXP-4: 将 OOD 位置折叠回训练分布 (解决根本的位置越界问题)
- EXP-5 是通用增强, 改动极小 (~15行), 可显著减少不必要修改

### Phase 2 — P1 深度优化 (基于 Phase 1 结果选择)

```
EXP-6 (Participative Compression)  ← 与 EXP-1 组合重现 Deep Forcing
EXP-7 (Deep Sink)                  ← 与 EXP-1 + EXP-6 组合
EXP-8 (Rolling Sink)               ← 独立方案, 与 Deep Forcing 路线互斥
EXP-9 (Block-Relativistic RoPE)    ← 独立 RoPE 方案, 与 EXP-4 路线互斥
```

Phase 2 存在两条技术路线:
- **路线 A (Deep Forcing)**: EXP-1 + EXP-6 + EXP-7 → 完整 Deep Forcing 复现
- **路线 B (Rolling Sink)**: EXP-8 → 独立方案
- **路线 C (Infinity-RoPE)**: EXP-9 → 独立 RoPE 方案

根据 Phase 1 结果选择最优路线深入。

### Phase 3 — P2 增强叠加 + 组合实验

```
EXP-10 (Adaptive Sink)       ← 可叠加到任何方案
EXP-11 (Noisy KV Cache)      ← 可叠加到任何方案
EXP-12 (Anti-Drifting)       ← 完全独立, 可叠加到任何方案
```

将 Phase 1 + Phase 2 中效果最好的方案组合:
```
例如: EXP-1 + EXP-3 + EXP-4 + EXP-5     ← Sink RoPE + EMA-Sink + VRPR + Layer-Adaptive
或者: EXP-1 + EXP-6 + EXP-7              ← 完整 Deep Forcing 复现
叠加: + EXP-10 + EXP-12                  ← 任何组合 + Adaptive Sink + Anti-Drifting
```

---

## 五、实验文件结构

```
causal-forcing-it2v/
├── wan/modules/
│   ├── causal_model.py              ← 原始文件, 不修改
│   ├── causal_model_exp1.py         ← EXP-1: Sink RoPE Re-alignment [已完成]
│   ├── causal_model_exp2.py         ← EXP-2: RoPE Jitter [已完成]
│   ├── causal_model_exp3.py         ← EXP-3: EMA-Sink [已完成]
│   ├── causal_model_exp4.py         ← EXP-4: VRPR 位置重编码 (待实现)
│   ├── causal_model_exp5.py         ← EXP-5: Layer-Adaptive (待实现, 或集成到其他 exp 的 patch 逻辑)
│   ├── causal_model_exp6.py         ← EXP-6: Participative Compression (待实现)
│   ├── causal_model_exp7.py         ← EXP-7: Deep Sink (待实现, 主要是 config)
│   ├── causal_model_exp8.py         ← EXP-8: Rolling Sink (待实现)
│   ├── causal_model_exp9.py         ← EXP-9: Block-Relativistic RoPE (待实现)
│   ├── causal_model_exp10.py        ← EXP-10: Adaptive Sink (待实现)
│   └── causal_model_exp11.py        ← EXP-11: Noisy KV Cache (待实现)
├── configs/
│   ├── exp1_sink_rope.yaml          ← EXP-1 config [已完成]
│   ├── exp2_rope_jitter.yaml        ← EXP-2 config [已完成]
│   ├── exp3_ema_sink.yaml           ← EXP-3 config [已完成]
│   └── exp{4-12}_*.yaml             ← 后续实验 config (待创建)
├── inference_exp1.py                ← EXP-1 推理入口 [已完成]
├── inference_exp2.py                ← EXP-2 推理入口 [已完成]
├── inference_exp3.py                ← EXP-3 推理入口 [已完成]
├── inference_exp{4-12}.py           ← 后续实验推理入口 (待创建)
├── pipeline/
│   ├── causal_inference.py           ← 原始文件, 不修改
│   └── utils/
│       └── anti_drifting.py          ← EXP-12: Anti-Drifting 独立模块 (待实现)
└── references/                       ← 所有参考代码库 (已克隆)
```

每个实验在独立 git 分支上进行, 分支命名: `exp/<experiment-name>`

---

## 六、评估方案

### 基准设置

使用当前已有的 Stage 3 I2V checkpoint 进行推理:
- **Checkpoint**: `/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt`
- **测试数据**: `/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf`
  - 10 个样本: 参考图 (`image/` 或 `16-9/`) + 文本提示 (`prompt/`)
  - 分辨率: 000001-000003 为 832x480, 000004-000010 为 1920x1080
- **Baseline**: 当前代码的标准推理 (21帧, 默认配置)

### 评估维度

| 维度 | 方法 | 说明 |
|------|------|------|
| 短序列保真 | 生成标准长度 (21帧) | 确认方案不退化基础质量 |
| 长序列外推 | 生成 42/84/168 帧 (2x/4x/8x) | 评估外推能力 |
| 时间一致性 | 主体颜色/形状/纹理跨帧对比 | 是否发生 drift |
| 动态程度 | 运动幅度与多样性 | 是否冻结/重复 |
| Sink-collapse | attention 权重分布可视化 | 是否集中于 sink |
| 推理速度 | ms/frame 和 总 GPU 显存 | 效率对比 |

### 消融实验

Phase 1 实验超参数扫描:
- EXP-2 σ_θ: 0.4 / 0.6 / **0.8** / 1.0
- EXP-3 α: 0.99 / **0.999** / 0.9999
- EXP-4 group_size_1: 2 / 4, group_size_2: 4 / **8** / 16

---

## 七、已确认事项

- [x] 使用 Stage 3 I2V checkpoint
- [x] 测试数据: `/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf`
- [x] `num_frame_per_block=4, independent_first_frame=true`
- [x] 先进行 Phase 1 (P0 实验), 逐步推进到 Phase 2/3
- [x] EMA-Sink 与训练 EMA 无关, 纯推理时机制
- [x] EXP-1/3 通过 config 设置 `sink_size=3, local_attn_size=12`
- [x] 所有实验通过 post-load monkey patching 实现, 不修改原始代码

---

## 八、Phase 1 (EXP-1/2/3) 运行指南

### 实现文件清单

| 实验 | Patch Module | Config | Inference Script |
|------|-------------|--------|-----------------|
| EXP-1 | `wan/modules/causal_model_exp1.py` | `configs/exp1_sink_rope.yaml` | `inference_exp1.py` |
| EXP-2 | `wan/modules/causal_model_exp2.py` | `configs/exp2_rope_jitter.yaml` | `inference_exp2.py` |
| EXP-3 | `wan/modules/causal_model_exp3.py` | `configs/exp3_ema_sink.yaml` | `inference_exp3.py` |

### 运行命令

```bash
CKPT=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt
DATA=/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf

# EXP-2: RoPE Jitter (不需要 sink, 建议首先运行)
python inference_exp2.py --config_path configs/exp2_rope_jitter.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp2_21f --num_output_frames 21 --i2v

# EXP-1: Sink RoPE (需要 >= 42 帧触发驱逐)
python inference_exp1.py --config_path configs/exp1_sink_rope.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp1_42f --num_output_frames 42 --i2v

# EXP-3: EMA-Sink (需要 >= 42 帧触发驱逐)
python inference_exp3.py --config_path configs/exp3_ema_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp3_42f --num_output_frames 42 --i2v

# Baseline: sink+local_attn 但无 patch (EXP-1/3 对照)
python inference.py --config_path configs/exp1_sink_rope.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/baseline_sink_42f --num_output_frames 42 --i2v

# Baseline: 标准推理 (默认配置)
python inference.py --config_path configs/exp2_rope_jitter.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/baseline_default --num_output_frames 21 --i2v
```

### 关键参数说明

| 参数 | EXP-1 | EXP-2 | EXP-3 |
|------|-------|-------|-------|
| `sink_size` | 3 | N/A | 3 |
| `local_attn_size` | 12 | N/A | 12 |
| `sigma_theta` | N/A | 0.8 | N/A |
| `ema_alpha` | N/A | N/A | 0.999 |
| 最小测试帧数 | 42 | 21 | 42 |
