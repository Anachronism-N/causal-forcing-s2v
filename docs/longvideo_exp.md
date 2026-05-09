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
| **EXP-4** | VRPR 多粒度位置重编码 | P0 | RoPE 位置折叠 | ❌ | FreeLOC | ✅ 已完成 |
| **EXP-5** | Layer-Adaptive Selective Apply | P0 | 按层选择性应用 | ❌ | FreeLOC | ✅ 已完成 (集成在 EXP-4) |
| **EXP-6** | Participative Compression | P1 | Top-C token 选择 | ✅ | DeepForcing | ✅ 已完成 |
| **EXP-7** | Deep Sink (大比例 sink) | P1 | Sink 占比 50%+ | ✅ | DeepForcing | ✅ 已完成 |
| **EXP-8** | Bidirectional Rolling Sink | P1 | 双向 Sink 滚动更新 | ✅ | RollingSink | ✅ 已完成 |
| **EXP-9** | Block-Relativistic RoPE | P1 | 块相对位置编码 | ❌ | infinity-rope | ✅ 已完成 (v1回退) |
| **EXP-10** | Adaptive Attention Sink | P2 | 生成帧替换参考图 Sink | ✅ | LiveAvatar | ⚠️ 实验中 (v3有问题) |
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

### EXP-4: VRPR 多粒度位置重编码 (FreeLOC) [已完成]

**优先级**: P0 | **状态**: ✅ 已完成

**论文**: FreeLOC (CVPR 2026)

**原理**: 将超出训练长度的相对位置 "折叠" 回训练区间。近距离帧保持精确位置, 中/远距离帧进行渐进量化, 避免 RoPE OOD 崩溃。

**三级量化策略**:
```
D1 (细粒度): 距离 < window_size_1 帧 → 保持精确帧位置
D2 (中粒度): window_size_1 ~ window_size_2 帧 → 每 group_size_1=2 帧共享位置
D3 (粗粒度): > window_size_2 帧 → 每 group_size_2=8 帧共享位置, clip 到 max=20
```

**参考代码**: `references/FreeLOC/wan/modules/model_freeloc.py`
- `rope_apply_custom_fp()` (lines 334-366): 自定义帧位置的 RoPE 应用
- `references/FreeLOC/wan/runtime_config_freeloc.py`: 默认配置

**当前实现 (简化版)**: 仅修改帧位置索引的量化映射, 不改变 attention 计算方式。
完整版 VRPR 需要 flex_attention 的 multi-pattern attention, 作为后续优化。

**实现文件**: `wan/modules/causal_model_exp4.py` + `configs/exp4_vrpr.yaml` + `inference_exp4.py`

---

### EXP-5: Layer-Adaptive Selective Apply (FreeLOC) [已完成, 集成在 EXP-4]

**优先级**: P0 | **状态**: ✅ 已完成 (集成在 EXP-4 的 `--layer_adaptive` 参数)

**论文**: FreeLOC (CVPR 2026)

**原理**: 并非所有 transformer 层都对 RoPE OOD 敏感。仅在敏感层上应用 RoPE 修改, 非敏感层保持原始行为。

**FreeLOC 探测结果** (30层中的17层敏感):
```python
FREELOC_SENSITIVE_LAYERS = [0, 1, 4, 6, 7, 9, 10, 11, 13, 14, 15, 16, 18, 22, 23, 24, 25]
```

**实现方式**: 集成在 `causal_model_exp4.py` 中:
- `apply_exp4(model)`: 应用 VRPR 到所有 30 层
- `apply_exp4_with_layer_adaptive(model)`: 仅应用到 17 个敏感层
- 通过 `inference_exp4.py --layer_adaptive` 启用
- 可自定义敏感层: `--sensitive_layers 0,1,4,6,7,...`

**注意**: FreeLOC 的探测结果基于 Wan2.1-T2V-1.3B, 我们使用的是 I2V 变体, 敏感层可能略有不同。建议先使用 FreeLOC 默认值, 后续可自行探测。

---

### EXP-6: Participative Compression (Deep Forcing) [已完成]

**优先级**: P1 | **状态**: ✅ 已完成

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

**代码量**: ~555 行

**实现文件**: `wan/modules/causal_model_exp6.py` + `configs/exp6_participative_compression.yaml` + `inference_exp6.py`

**预期效果**: 配合 EXP-1 + EXP-7 实现 12x temporal extrapolation

---

### EXP-7: Deep Sink — 大比例 Sink (Deep Forcing) [已完成]

**优先级**: P1 | **状态**: ✅ 已完成

**论文**: Deep Forcing (arxiv:2512.05081)

**原理**: 标准 sink_size=3 仅保留最初 3 帧。Deep Sink 将 sink 比例提升到 cache 的 50%, 为长视频提供更强的全局锚点。

**参考代码**: `references/DeepForcing/wan/modules/causal_model.py` (lines 596-641)
- `delta = 21 - (PC.capacity // 1560)` 计算帧偏移
- Sink 帧也需要 delta RoPE 补偿 (复用 `_rope_time_delta_mul_`)

**实现方式**:
- 本质是 config 变更: `sink_size=10` (占比 ~42%), `local_attn_size=24` (rolling window 14 帧)
- 配合 EXP-1 (Sink RoPE 补偿) 确保大量 sink 帧的 RoPE 正确
- 可独立测试, 也可与 EXP-6 (PC) 组合
- **修复**: 原 `local_attn_size=12` 导致 rolling window 仅 2 帧, 信息严重不足; 修改为 24

**代码量**: ~36 行 (复用 EXP-1)

**实现文件**: `wan/modules/causal_model_exp7.py` + `configs/exp7_deep_sink.yaml` + `inference_exp7.py`

**预期效果**: 更多历史帧作为 sink 锚点, 提升全局一致性

---

### EXP-8: Bidirectional Rolling Sink (RollingSink) [已完成]

**优先级**: P1 | **状态**: ✅ 已完成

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
- 扩展 KV cache 结构: 新增 `k_original`, `v_original` buffer (懒初始化)
- 在每次 eviction 时触发 rolling 替换 (简化: 不依赖 timestep 传递)
- 双向交替选取 3 帧历史, 重新施加 RoPE

**代码量**: ~212 行

**实现文件**: `wan/modules/causal_model_exp8.py` + `configs/exp8_rolling_sink.yaml` + `inference_exp8.py`

**预期效果**: Sink 不再是静态的初始帧, 而是动态刷新的历史摘要, 5min → 30min 视频

---

### EXP-9: Block-Relativistic RoPE (Infinity-RoPE) [已完成, v1回退]

**优先级**: P1 | **状态**: ✅ 已完成 (v1 为当前推荐版本, v3 已废弃)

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

### EXP-10: Adaptive Attention Sink (LiveAvatar) [实验中]

**优先级**: P2 | **状态**: ⚠️ 实验中 (v3 有头部变大问题)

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
EXP-4 (VRPR 位置折叠)      ← ✅ 已完成, 分支 exp/vrpr-freeloc
EXP-5 (Layer-Adaptive)     ← ✅ 已完成, 集成在 EXP-4 的 --layer_adaptive 参数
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
EXP-6 (Participative Compression)  ← ✅ 已完成, 与 EXP-1 组合重现 Deep Forcing
EXP-7 (Deep Sink)                  ← ✅ 已完成, 与 EXP-1 + EXP-6 组合
EXP-8 (Rolling Sink)               ← ✅ 已完成, 独立方案, 与 Deep Forcing 路线互斥
EXP-9 (Block-Relativistic RoPE)    ← ✅ 已完成 (v1), v3废弃. 独立 RoPE 方案, 与 EXP-4 路线互斥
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
│   ├── causal_model_exp4.py         ← EXP-4: VRPR 位置重编码 + EXP-5: Layer-Adaptive [已完成+修复]
│   ├── causal_model_exp4b.py        ← EXP-4b: VRPR 全窗口重编码 (Fix B) [已完成]
│   ├── causal_model_exp6.py         ← EXP-6: Participative Compression [已完成+修复]
│   ├── causal_model_exp7.py         ← EXP-7: Deep Sink [已完成]
│   ├── causal_model_exp8.py         ← EXP-8: Rolling Sink [已完成]
│   ├── causal_model_exp9.py         ← EXP-9: Block-Relativistic RoPE [已完成, v1回退]
│   ├── causal_model_exp10.py        ← EXP-10: Adaptive Sink (实验中, v3有问题)
│   └── causal_model_exp11.py        ← EXP-11: Noisy KV Cache (待实现)
├── configs/
│   ├── exp1_sink_rope.yaml          ← EXP-1 config [已完成]
│   ├── exp2_rope_jitter.yaml        ← EXP-2 config [已完成]
│   ├── exp3_ema_sink.yaml           ← EXP-3 config [已完成]
│   ├── exp4_vrpr.yaml               ← EXP-4 config [已完成+修复: 添加 sink_size/local_attn_size]
│   ├── exp4b_vrpr_full.yaml         ← EXP-4b config (全窗口重编码) [已完成]
│   ├── exp6_participative_compression.yaml  ← EXP-6 config [已完成]
│   ├── exp7_deep_sink.yaml          ← EXP-7 config [已完成+修复: local_attn_size 12→24]
│   ├── exp8_rolling_sink.yaml       ← EXP-8 config [已完成]
│   └── exp{9-12}_*.yaml             ← 后续实验 config (EXP-9已完成, 10实验中, 11-12待创建)
├── inference_exp1.py                ← EXP-1 推理入口 [已完成]
├── inference_exp2.py                ← EXP-2 推理入口 [已完成]
├── inference_exp3.py                ← EXP-3 推理入口 [已完成]
├── inference_exp4.py                ← EXP-4/5 推理入口 [已完成]
├── inference_exp4b.py               ← EXP-4b 推理入口 (全窗口 VRPR) [已完成]
├── inference_exp6.py                ← EXP-6 推理入口 [已完成]
├── inference_exp7.py                ← EXP-7 推理入口 [已完成]
├── inference_exp8.py                ← EXP-8 推理入口 [已完成]
├── inference_exp{9-12}.py           ← 后续实验推理入口 (EXP-9已完成, 10实验中, 11-12待创建)
├── eval_metrics.py                  ← 自动化评估脚本 [已完成]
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

## 八、Phase 1 运行指南

### 实现文件清单

| 实验 | Patch Module | Config | Inference Script |
|------|-------------|--------|-----------------|
| EXP-1 | `wan/modules/causal_model_exp1.py` | `configs/exp1_sink_rope.yaml` | `inference_exp1.py` |
| EXP-2 | `wan/modules/causal_model_exp2.py` | `configs/exp2_rope_jitter.yaml` | `inference_exp2.py` |
| EXP-3 | `wan/modules/causal_model_exp3.py` | `configs/exp3_ema_sink.yaml` | `inference_exp3.py` |
| EXP-4 | `wan/modules/causal_model_exp4.py` | `configs/exp4_vrpr.yaml` | `inference_exp4.py` |
| EXP-5 | (集成在 EXP-4) | `configs/exp4_vrpr.yaml` | `inference_exp4.py --layer_adaptive` |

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

# EXP-4: VRPR 多粒度位置重编码 (所有层)
python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp4_21f --num_output_frames 21 --i2v

python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp4_42f --num_output_frames 42 --i2v

python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp4_84f --num_output_frames 84 --i2v

# EXP-5: VRPR + Layer-Adaptive (仅敏感层)
python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp5_layer_adaptive_21f --num_output_frames 21 --i2v --layer_adaptive

python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp5_layer_adaptive_42f --num_output_frames 42 --i2v --layer_adaptive

python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp5_layer_adaptive_84f --num_output_frames 84 --i2v --layer_adaptive
```

### 关键参数说明

| 参数 | EXP-1 | EXP-2 | EXP-3 | EXP-4 | EXP-5 |
|------|-------|-------|-------|-------|-------|
| `sink_size` | 3 | N/A | 3 | N/A | N/A |
| `local_attn_size` | 12 | N/A | 12 | N/A | N/A |
| `sigma_theta` | N/A | 0.8 | N/A | N/A | N/A |
| `ema_alpha` | N/A | N/A | 0.999 | N/A | N/A |
| `window_size_1` | N/A | N/A | N/A | 12 | 12 |
| `window_size_2` | N/A | N/A | N/A | 20 | 20 |
| `group_size_1` | N/A | N/A | N/A | 2 | 2 |
| `group_size_2` | N/A | N/A | N/A | 8 | 8 |
| `layer_adaptive` | N/A | N/A | N/A | ❌ | ✅ |
| 最小测试帧数 | 42 | 21 | 42 | 21 | 21 |

---

## 九、Phase 1 实验结果 (EXP-1/2/3)

### 运行概况

所有 9 个实验配置均已完成, 每个配置生成 8 个视频样本 (对应 8 个测试用例, 000001-000003 为 832x480, 000004-000008 为 1920x1080):

| 实验 | 输出目录 | 帧数 | 文件数 | 平均大小 (KB) | 总大小 (KB) |
|------|---------|------|--------|--------------|------------|
| **Baseline (默认)** | `baseline_default` | 21 | 8 | 601 | 4,806 |
| **Baseline (sink)** | `baseline_sink_42f` | 42 | 8 | 1,366 | 10,931 |
| **Baseline (sink)** | `baseline_sink_84f` | 84 | 8 | 2,691 | 21,530 |
| **EXP-1** | `exp1_42f` | 42 | 8 | 1,388 | 11,104 |
| **EXP-1** | `exp1_84f` | 84 | 8 | 2,698 | 21,586 |
| **EXP-2 (σ=0.8)** | `exp2_21f` | 21 | 8 | 597 | 4,777 |
| **EXP-2 (σ=0.4)** | `exp2_sigma04` | 42 | 8 | 1,389 | 11,109 |
| **EXP-3** | `exp3_42f` | 42 | 8 | 1,369 | 10,946 |
| **EXP-3** | `exp3_84f` | 84 | 8 | 2,688 | 21,503 |

### 初步分析

**文件大小对比** (文件越大通常意味着更多视觉复杂度/运动):

**42帧对比** (Baseline sink vs 实验):
- Baseline sink 42f: 平均 1,366 KB
- EXP-1 42f: 平均 1,388 KB (+1.6%) — Sink RoPE 补偿后略有更多运动
- EXP-2 σ=0.4 42f: 平均 1,389 KB (+1.7%) — RoPE Jitter 引入微弱变化
- EXP-3 42f: 平均 1,369 KB (+0.2%) — EMA-Sink 非常接近 baseline

**84帧对比**:
- Baseline sink 84f: 平均 2,691 KB
- EXP-1 84f: 平均 2,698 KB (+0.3%) — 长序列改善较小
- EXP-3 84f: 平均 2,688 KB (-0.1%) — 基本无差异

**21帧对比** (Baseline 默认 vs EXP-2):
- Baseline default: 平均 601 KB
- EXP-2 σ=0.8 21f: 平均 597 KB (-0.7%) — 短序列下基本持平

### 初步结论

1. **所有实验均成功运行**, 未出现 crash 或明显异常
2. **文件大小差异很小** (< 2%), 说明这些 training-free 修改的影响是微妙的
3. **EXP-1 (Sink RoPE)** 在 42 帧时有最明显的差异 (+1.6%), 暗示 RoPE 补偿可能引入了更多有效运动
4. **EXP-3 (EMA-Sink)** 几乎与 baseline 无差异, 可能 α=0.999 太保守
5. **需要人工观看视频进行主观评估** — 文件大小只能作为初步参考, 真正的质量差异 (时间一致性、颜色漂移、运动自然度) 需要视觉检查
6. **EXP-4/5 (VRPR) 尚未运行**, 作为解决 RoPE OOD 根本问题的方案, 可能会有更显著的效果

### 后续建议

- 人工评估所有生成视频的主观质量
- 重点关注 84 帧视频的后半段是否出现退化/重复/颜色漂移
- 运行 EXP-4/5 (VRPR + Layer-Adaptive) 进行对比
- 考虑 EXP-3 使用更激进的 α 值 (如 α=0.99) 重新测试

---

## 十、扩展实验配置 (参数扫描 + 超长外推 + 组合实验)

以下命令覆盖所有 baseline 和 EXP-1~5 在不同帧数、不同超参下的完整实验矩阵。

```bash
CKPT=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt
DATA=/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf
```

### 10.1 Baseline 完整矩阵

```bash
# Baseline 默认配置: 21/42/84/168 帧
for N in 21 42 84 168; do
  python inference.py --config_path configs/exp2_rope_jitter.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/baseline_default_${N}f --num_output_frames $N --i2v
done

# Baseline sink 配置: 42/84/168 帧
for N in 42 84 168; do
  python inference.py --config_path configs/exp1_sink_rope.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/baseline_sink_${N}f --num_output_frames $N --i2v
done
```

### 10.2 EXP-1 Sink RoPE 扩展

```bash
# EXP-1: 42/84/168 帧
for N in 42 84 168; do
  python inference_exp1.py --config_path configs/exp1_sink_rope.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp1_${N}f --num_output_frames $N --i2v
done
```

### 10.3 EXP-2 RoPE Jitter 参数扫描

```bash
# σ_θ 扫描: 0.2/0.4/0.6/0.8/1.0, 帧数: 21/42/84
for SIGMA in 0.2 0.4 0.6 0.8 1.0; do
  for N in 21 42 84; do
    python inference_exp2.py --config_path configs/exp2_rope_jitter.yaml \
      --checkpoint_path $CKPT --data_path $DATA \
      --sigma_theta $SIGMA \
      --output_folder outputs/exp2_sigma${SIGMA//.}_${N}f --num_output_frames $N --i2v
  done
done

# 超长外推 168 帧 (使用最优 σ)
python inference_exp2.py --config_path configs/exp2_rope_jitter.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sigma_theta 0.8 \
  --output_folder outputs/exp2_sigma08_168f --num_output_frames 168 --i2v
```

### 10.4 EXP-3 EMA-Sink 参数扫描

```bash
# α 扫描: 0.9/0.99/0.999/0.9999, 帧数: 42/84
for ALPHA in 0.9 0.99 0.999 0.9999; do
  for N in 42 84; do
    python inference_exp3.py --config_path configs/exp3_ema_sink.yaml \
      --checkpoint_path $CKPT --data_path $DATA \
      --ema_alpha $ALPHA \
      --output_folder outputs/exp3_alpha${ALPHA//.}_${N}f --num_output_frames $N --i2v
  done
done

# 超长外推 168 帧
python inference_exp3.py --config_path configs/exp3_ema_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --ema_alpha 0.99 \
  --output_folder outputs/exp3_alpha099_168f --num_output_frames 168 --i2v
```

### 10.5 EXP-4 VRPR 参数扫描

```bash
# group_size 扫描
for GS1 in 2 4; do
  for GS2 in 4 8 16; do
    for N in 21 42 84; do
      python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
        --checkpoint_path $CKPT --data_path $DATA \
        --group_size_1 $GS1 --group_size_2 $GS2 \
        --output_folder outputs/exp4_gs${GS1}_${GS2}_${N}f --num_output_frames $N --i2v
    done
  done
done

# 超长外推 168 帧 (默认参数)
python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp4_168f --num_output_frames 168 --i2v
```

### 10.6 EXP-5 Layer-Adaptive 扩展

```bash
# 默认敏感层 + 不同帧数
for N in 21 42 84 168; do
  python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --layer_adaptive \
    --output_folder outputs/exp5_la_${N}f --num_output_frames $N --i2v
done

# 自定义敏感层 (仅前半): 0-14
python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --layer_adaptive --sensitive_layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14 \
  --output_folder outputs/exp5_la_first15_84f --num_output_frames 84 --i2v

# 自定义敏感层 (仅后半): 15-29
python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --layer_adaptive --sensitive_layers 15,16,17,18,19,20,21,22,23,24,25,26,27,28,29 \
  --output_folder outputs/exp5_la_last15_84f --num_output_frames 84 --i2v
```

---

## 十一、Phase 2 (EXP-4b/6/7/8) 运行指南

### 实现文件清单

| 实验 | Patch Module | Config | Inference Script |
|------|-------------|--------|-----------------|
| EXP-4 (fix A) | `wan/modules/causal_model_exp4.py` | `configs/exp4_vrpr.yaml` | `inference_exp4.py` |
| EXP-4b (fix B) | `wan/modules/causal_model_exp4b.py` | `configs/exp4b_vrpr_full.yaml` | `inference_exp4b.py` |
| EXP-6 | `wan/modules/causal_model_exp6.py` | `configs/exp6_participative_compression.yaml` | `inference_exp6.py` |
| EXP-7 | `wan/modules/causal_model_exp7.py` | `configs/exp7_deep_sink.yaml` | `inference_exp7.py` |
| EXP-8 | `wan/modules/causal_model_exp8.py` | `configs/exp8_rolling_sink.yaml` | `inference_exp8.py` |

### Bug Fix 记录

**EXP-4/5 修复** (画面重复 + 动作冻结):
- **根因**: VRPR 仅对新 block 的 Q/K 做了位置量化重编码, 缓存中旧 key 保留了原始 OOD 位置 → Q-K 位置不匹配 → attention 坍缩到近距离 token
- **Fix A** (causal_model_exp4.py): 添加 `sink_size=3, local_attn_size=12` 启用 FIFO 驱逐, 使旧 key 被自然淘汰; 加入 Sink RoPE re-alignment 补偿
- **Fix B** (causal_model_exp4b.py): 全新文件, 存储 pre-RoPE K (`k_pre_rope`), 在 attention 时对整个可见窗口用 VRPR 量化位置重新编码

**EXP-6 修复** (边缘阴影 + 帧间跳变):
- **Bug 1**: Sink RoPE delta 计算错误, 使用了硬编码 `delta = 21 - (capacity // frame_seqlen)` 而非实际驱逐帧数 → 改为 EXP-1 式 `eviction_delta = (orig_prev_local_end + num_new_tokens - kv_cache_size) // frame_seqlen`
- **Bug 2**: `needs_eviction` 是瞬态标志 (仅第一个 denoising step 为 True), 导致同一 block 内不同 timestep 使用不同 attention 窗口 → 引入持久 `_pc_active` flag
- **Bug 3**: Sink+Tail 拼接逻辑复杂易错 → 简化为 PC 裁剪后直接取连续区间 `kv_cache["k"][:, win_start:win_end]`

**EXP-7 修复** (与 EXP-6 相同的跳变问题):
- **根因**: `sink_size=10, local_attn_size=12` → rolling window 仅 2 帧, 信息严重不足
- **Fix**: `local_attn_size` 12 → 24, rolling window = 14 帧

**EXP-8 修复** (轻微跳变 + 人脸 ID 漂移):
- **根因**: Rolling sink refresh 在 `attention()` 调用之后执行 → 当前 block 看到的是旧 sink
- **Fix**: 将 rolling sink 替换逻辑移到 `attention()` 之前

### 运行命令

```bash
CKPT=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt
DATA=/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf

# --- EXP-4 Fix A: VRPR + sink eviction (修复后) ---
for N in 42 84 168; do
  python inference_exp4.py --config_path configs/exp4_vrpr.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp4a_fix_${N}f --num_output_frames $N --i2v
done

# --- EXP-4b Fix B: VRPR full re-encoding (新方案) ---
for N in 42 84 168; do
  python inference_exp4b.py --config_path configs/exp4b_vrpr_full.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp4b_full_${N}f --num_output_frames $N --i2v
done

# EXP-4b + Layer-Adaptive
for N in 42 84 168; do
  python inference_exp4b.py --config_path configs/exp4b_vrpr_full.yaml \
    --checkpoint_path $CKPT --data_path $DATA --layer_adaptive \
    --output_folder outputs/exp4b_la_${N}f --num_output_frames $N --i2v
done

# --- EXP-6: Participative Compression (修复后) ---
# 默认配置: capacity=23400(15帧), window=6240(4帧), fusion=sum
for N in 42 84 168; do
  python inference_exp6.py --config_path configs/exp6_participative_compression.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp6_fix_${N}f --num_output_frames $N --i2v
done

# PC capacity 扫描
for CAP in 12480 18720 23400; do
  python inference_exp6.py --config_path configs/exp6_participative_compression.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --pc_capacity $CAP \
    --output_folder outputs/exp6_cap${CAP}_84f --num_output_frames 84 --i2v
done

# --- EXP-7: Deep Sink (修复后, local_attn_size=24) ---
# 默认 sink_size=10, local_attn_size=24 (rolling window = 14 帧)
for N in 42 84 168; do
  python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp7_fix_${N}f --num_output_frames $N --i2v
done

# EXP-7 参数扫描 (sink_size, local_attn_size 组合)
# 组合 1: sink=10, local=24 (默认, 已在上方运行)
# 组合 2: sink=6, local=18 (较小 sink, 中等窗口)
python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sink_size 6 --local_attn_size 18 \
  --output_folder outputs/exp7_s6_l18_84f --num_output_frames 84 --i2v

# 组合 3: sink=5, local=12 (小 sink, 标准窗口)
python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sink_size 5 --local_attn_size 12 \
  --output_folder outputs/exp7_s5_l12_84f --num_output_frames 84 --i2v

# 组合 4: sink=3, local=12 (标准 EXP-1 配置, 对照)
python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sink_size 3 --local_attn_size 12 \
  --output_folder outputs/exp7_s3_l12_84f --num_output_frames 84 --i2v

# 组合 5: sink=10, local=30 (大 sink, 大窗口 — 最大 memory)
python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sink_size 10 --local_attn_size 30 \
  --output_folder outputs/exp7_s10_l30_84f --num_output_frames 84 --i2v

# 组合 6: sink=8, local=20 (平衡配置)
python inference_exp7.py --config_path configs/exp7_deep_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --sink_size 8 --local_attn_size 20 \
  --output_folder outputs/exp7_s8_l20_84f --num_output_frames 84 --i2v

# --- EXP-8: Bidirectional Rolling Sink (修复后) ---
for N in 42 84 168; do
  python inference_exp8.py --config_path configs/exp8_rolling_sink.yaml \
    --checkpoint_path $CKPT --data_path $DATA \
    --output_folder outputs/exp8_fix_${N}f --num_output_frames $N --i2v
done
```

### EXP-7 参数扫描说明

| 配置 | sink_size | local_attn_size | rolling window | total attention | 说明 |
|------|-----------|----------------|----------------|-----------------|------|
| 默认 | 10 | 24 | 14帧 | 24帧=37440 tokens | 推荐配置, 平衡 sink 覆盖与 rolling 信息 |
| 组合2 | 6 | 18 | 12帧 | 18帧=28080 tokens | 较小 sink, 减少计算量 |
| 组合3 | 5 | 12 | 7帧 | 12帧=18720 tokens | 小 sink + 标准窗口 |
| 对照 | 3 | 12 | 9帧 | 12帧=18720 tokens | 等同 EXP-1 配置 |
| 组合5 | 10 | 30 | 20帧 | 30帧=46800 tokens | 最大配置, 需更多显存 |
| 组合6 | 8 | 20 | 12帧 | 20帧=31200 tokens | 保守平衡 |

> **注意**: `rolling window = local_attn_size - sink_size`, 是驱逐发生时实际滚动更新的帧数。需确保 `local_attn_size > sink_size`, 否则无法容纳新生成帧。

### 关键参数说明

| 参数 | EXP-4 (fix A) | EXP-4b (fix B) | EXP-6 | EXP-7 | EXP-8 |
|------|--------------|----------------|-------|-------|-------|
| `sink_size` | 3 | 3 | 3 | 10 | 3 |
| `local_attn_size` | 12 | 12 | 12 | 24 | 12 |
| VRPR 重编码 | 仅新 block | 全窗口 | N/A | N/A | N/A |
| `pc_capacity` | N/A | N/A | 23400 | N/A | N/A |
| `pc_window` | N/A | N/A | 6240 | N/A | N/A |
| `pc_fusion` | N/A | N/A | "sum" | N/A | N/A |
| `pc_topc_max_reuse` | N/A | N/A | 7 | N/A | N/A |
| rolling sink | N/A | N/A | N/A | N/A | 双向 |
| 最小测试帧数 | 42 | 42 | 42 | 42 | 42 |

---

## 十二、自动化评估方法

除了人工观看视频进行主观评估外, 我们提供了自动化评估脚本 `eval_metrics.py`, 包含以下指标:

### 评估指标

| 指标 | 缩写 | 含义 | 方向 | 方法 |
|------|------|------|------|------|
| **Temporal Consistency** | TC | 相邻帧间视觉一致性 | ↑ 越高越好 | 相邻帧 SSIM 均值 |
| **TC First/Second Half** | TC-1H/2H | 前半/后半段一致性 | ↑ | 分段 SSIM, 后半段下降意味着退化 |
| **Color Drift** | CD | 颜色漂移程度 | ↓ 越低越好 | 逐帧平均 RGB 的时间标准差 |
| **Motion Magnitude** | MM | 运动幅度 | — 适度最佳 | Farneback 光流均值 |
| **Motion First/Second Half** | MM-1H/2H | 前后半段运动量 | — | 后半段骤降=运动冻结 |
| **CLIP-Text Score** | CTS | 语义与 prompt 一致性 | ↑ 越高越好 | 帧级 CLIP cos similarity 均值 |
| **Quality Stability** | QS | 帧间质量稳定性 | ↓ 越低越好 | CLIP 特征与首帧 cos sim 的标准差 |

### 关键评估逻辑

- **TC 前后半段对比**: 如果 `TC-2H << TC-1H`, 说明视频后半段出现退化 (artifact 累积、形变)
- **MM 前后半段对比**: 如果 `MM-2H << MM-1H`, 说明视频后半段运动冻结 (sink-collapse 的典型表现)
- **Color Drift**: 长视频的常见退化模式是全局颜色偏移。CD 指标直接量化这一现象
- **CLIP Score**: 检查语义是否随时间漂移 (例如主体消失或场景转换)

### 运行命令

```bash
# 单个实验评估
python eval_metrics.py --video_dir outputs/exp1_42f \
  --prompt_dir /apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf

# 多个实验对比
python eval_metrics.py \
  --video_dir outputs/baseline_sink_42f outputs/exp1_42f outputs/exp2_sigma04 outputs/exp3_42f \
  --prompt_dir /apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf \
  --compare --output results/phase1_42f_comparison.json

# 84 帧全面对比
python eval_metrics.py \
  --video_dir outputs/baseline_sink_84f outputs/exp1_84f outputs/exp3_84f \
  --prompt_dir /apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf \
  --compare --output results/phase1_84f_comparison.json

# Phase 2 对比
python eval_metrics.py \
  --video_dir outputs/baseline_sink_84f outputs/exp6_84f outputs/exp7_84f outputs/exp8_84f \
  --prompt_dir /apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf \
  --compare --output results/phase2_84f_comparison.json
```

### 输出格式

评估脚本输出:
1. **控制台**: 每个视频的 TC/CD/MM 摘要, 以及跨实验对比表
2. **JSON 文件**: 包含每个视频的完整指标 + 汇总统计

示例对比表输出:
```
Metric           Dir | baseline_sink_84f |       exp1_84f |       exp3_84f
---------------------------------------------------------------------------
TC (SSIM)          ↑ |           0.9234 |         0.9301 |         0.9228
TC 1st-half        ↑ |           0.9412 |         0.9456 |         0.9409
TC 2nd-half        ↑ |           0.9056 |         0.9146 |         0.9047
Color Drift        ↓ |           3.2100 |         2.8700 |         3.1900
Motion Mag         — |           2.1500 |         2.3100 |         2.1400
CLIP Score         ↑ |           0.2812 |         0.2834 |         0.2809
Quality Std        ↓ |           0.0234 |         0.0198 |         0.0231
```

### 补充评估方法 (需额外安装)

以下指标可进一步提升评估精度, 但需要额外的包或模型:

| 指标 | 需要 | 安装 | 说明 |
|------|------|------|------|
| LPIPS | `lpips` 包 | `pip install lpips` | 基于学习的感知距离, 比 SSIM 更接近人眼 |
| FVD | `pytorch-fid` + I3D | 需要预训练权重 | Frechet Video Distance, 视频生成的标准指标 |
| CLIP-IQA | `pyiqa` 包 | `pip install pyiqa` | 无参考图像质量评估 |
| VBench | `vbench` 包 | 参见 github | 多维度视频生成评测基准 (清华) |

如需安装 LPIPS: `pip install lpips`, 然后在 `eval_metrics.py` 中启用 LPIPS-based temporal consistency。

---

## 十三、Phase 2 实验结果与版本管理 (2026-05-03 更新)

### 13.1 各实验版本迭代记录

EXP-6/8/9 进行了多轮迭代 (v1 → v4/v3), 下表记录每个版本的问题与最终可用性判定:

| 实验 | 版本 | 文件 | 核心变更 | 结果 | 可用性 |
|------|------|------|---------|------|--------|
| **EXP-6** | v1 | `causal_model_exp6.py` | PC Top-C 选择 + Sink RoPE delta | 效果可用, 有轻微跳变但可接受 | ✅ **当前推荐版本** |
| EXP-6 | v4 | `causal_model_exp6_v4.py` | 修正 Sink RoPE delta 计算 + 持久化 PC flag + 使用 `stage3_dmd_i2v` checkpoint | 从第二帧开始完全噪声 | ❌ 不可用 |
| **EXP-8** | v1 | `causal_model_exp8.py` | 双向 Rolling Sink refresh | 效果可用, 轻微人脸 ID 漂移但可接受 | ✅ **当前推荐版本** |
| EXP-8 | v4 | `causal_model_exp8_v4.py` | Rolling Value Sink (仅替换 V, K 用 delta 旋转) + 使用 `stage3_dmd_i2v` checkpoint | 从第二帧开始完全噪声 | ❌ 不可用 |
| **EXP-9** | v1 | `causal_model_exp9.py` | Block-Relativistic RoPE, 存储 raw key + 整窗口重编码 | 有轻微跳变, 相对最好 | ✅ **当前推荐版本** |
| EXP-9 | v3 | `causal_model_exp9_v3.py` | 距离相对位置编码 (distance-based) | 每两帧之间都存在跳变, 不可用 | ❌ 不可用 |

### 13.2 v4/v3 版本失败分析

**共同问题**: EXP-6v4、EXP-8v4、EXP-9v3 的推理结果从第二帧开始完全是噪声 (EXP-9v3 则是帧间严重跳变)。

**根因分析**:

1. **Checkpoint 不匹配** (EXP-6v4, EXP-8v4 的主要原因):
   - v4 版本的 config (`exp6_v4.yaml`, `exp8_v4.yaml`) 将 `generator_ckpt` 从 `r7_exp4_no_ema/checkpoint_model_000500/model.pt` 改为 `stage3_dmd_i2v/checkpoint_model_004500/model.pt`
   - `stage3_dmd_i2v` 是 DMD 蒸馏模型, 与 training-free attention 修改可能不兼容
   - 推理时若未传 `--checkpoint_path`, pipeline 只加载 base 预训练权重 (未经 causal forcing 微调), 必然产生噪声
   - **所有工作的 v1 版本** 均使用 `r7_exp4_no_ema` checkpoint

2. **代码级别问题** (次要因素, 影响长视频而非第二帧):
   - EXP-6v4: PC 裁剪后帧索引被错误压缩 (line 230), 导致 Sink RoPE delta 计算偏差
   - EXP-8v4: Rolling refresh 使用 stale original V, 而非当前 denoising step 的实际值
   - EXP-9v3: 所有 ref frame token 被编码为相同的 temporal position, 丧失帧内时间区分度; 每两帧跳变说明 distance-based 相对位置方案与 causal forcing 的 4 帧 block 结构存在根本冲突

3. **EXP-9v3 特殊问题**:
   - v3 的 distance-based 相对位置编码导致每两帧出现跳变, 属于方法论层面的问题
   - v1 的 block-relativistic 方案 (存储 raw key 后重新编码) 虽然也有轻微跳变, 但质量远优于 v3

### 13.3 版本回退决策

**决策**: 将 EXP-6、EXP-8、EXP-9 全部回退到 v1 版本。

**已恢复文件** (2026-05-03):
- EXP-9 v1 从 git commit `539195b` 恢复:
  - `wan/modules/causal_model_exp9.py` — Block-Relativistic RoPE 模型 patch
  - `inference_exp9.py` — 推理入口
  - `configs/exp9_block_relativistic.yaml` — 配置 (使用 `r7_exp4_no_ema` checkpoint)

EXP-6 v1 和 EXP-8 v1 文件未被删除, 无需恢复:
- `wan/modules/causal_model_exp6.py` + `inference_exp6.py` + `configs/exp6_participative_compression.yaml`
- `wan/modules/causal_model_exp8.py` + `inference_exp8.py` + `configs/exp8_rolling_sink.yaml`

**v4/v3 文件保留但不再推荐**:
- `causal_model_exp6_v4.py`, `causal_model_exp8_v4.py`, `causal_model_exp9_v3.py` — 保留作为参考, 不再使用

### 13.4 当前全部实验可用性总表

| 编号 | 名称 | 当前版本 | 可用性 | 主要问题 | 推荐用途 |
|------|------|---------|--------|---------|---------|
| **EXP-1** | Sink RoPE Re-alignment | v1 | ✅ 可用 | 无明显问题 | **基础组件**, 所有依赖 sink 的方案必须叠加 |
| **EXP-2** | Multi-head RoPE Jitter | v1 | ✅ 可用 | 效果微妙, σ=0.8 时短序列无退化 | 超长视频防 sink-collapse |
| **EXP-3** | EMA-Sink | v1 | ✅ 可用 | α=0.999 效果接近 baseline, 需调参 | 与 EXP-1 组合使用 |
| **EXP-4** | VRPR 位置重编码 | v4 (fix) | ✅ 可用 | v1~v3 有 5s 后帧重复 bug, v4 已修复 | **RoPE OOD 根本解决方案** |
| **EXP-4b** | VRPR 全窗口重编码 | v1 | ✅ 可用 | EXP-4 的完整版, 全窗口重新编码 | EXP-4 的高质量替代 |
| **EXP-5** | Layer-Adaptive | v1 | ✅ 可用 | 集成在 EXP-4 的 `--layer_adaptive` | 减少不必要的 RoPE 修改 |
| **EXP-6** | Participative Compression | **v1** ← 回退 | ✅ 可用 | v4 从第二帧开始噪声, 已回退到 v1 | Deep Forcing 路线核心 |
| **EXP-7** | Deep Sink | v1 (fix) | ✅ 可用 | 已修复 local_attn_size 12→24 | 大比例 sink 锚点 |
| **EXP-8** | Bidirectional Rolling Sink | **v1** ← 回退 | ✅ 可用 | v4 从第二帧开始噪声, 已回退到 v1 | 独立路线, 动态 sink 刷新 |
| **EXP-9** | Block-Relativistic RoPE | **v1** ← 回退 | ⚠️ 勉强可用 | 有轻微跳变; v3 每两帧跳变更严重 | 超长 RoPE 外推, 需后续优化 |
| **EXP-10** | Adaptive Attention Sink | v3 | ⚠️ 实验中 | 头部逐渐变大问题 | 待修复 |
| EXP-11 | Noisy KV Cache | — | 🔲 未实现 | — | — |
| EXP-12 | Adaptive Anti-Drifting | — | 🔲 未实现 | — | — |

### 13.5 推荐推理命令 (回退后)

```bash
CKPT=/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt
DATA=/apdcephfs/wx_feature/home/cedricnie/LongLive/test_model_perf

# === EXP-6 v1: Participative Compression (推荐) ===
python inference_exp6.py \
  --config_path configs/exp6_participative_compression.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp6_v1_84f --num_output_frames 84 --i2v

# === EXP-8 v1: Bidirectional Rolling Sink (推荐) ===
python inference_exp8.py \
  --config_path configs/exp8_rolling_sink.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp8_v1_84f --num_output_frames 84 --i2v

# === EXP-9 v1: Block-Relativistic RoPE (可用但有跳变) ===
python inference_exp9.py \
  --config_path configs/exp9_block_relativistic.yaml \
  --checkpoint_path $CKPT --data_path $DATA \
  --output_folder outputs/exp9_v1_84f --num_output_frames 84 --i2v
```

> **重要**: 所有命令必须使用 `r7_exp4_no_ema` checkpoint (`--checkpoint_path`)。`stage3_dmd_i2v` checkpoint 与 training-free attention 修改不兼容。

### 13.6 技术路线推荐

基于当前实验结果, **三条技术路线的优劣对比**:

| 路线 | 组合 | 效果 | 推荐度 |
|------|------|------|--------|
| **A: Deep Forcing** | EXP-1 + EXP-6 + EXP-7 | Sink RoPE 补偿 + PC 智能驱逐 + 大比例 sink = 最完整方案 | ⭐⭐⭐ |
| **B: Rolling Sink** | EXP-8 (含 EXP-1 delta) | 动态 sink 刷新, 实现简洁, 独立可用 | ⭐⭐⭐ |
| **C: Infinity-RoPE** | EXP-9 | 理论优雅但有帧间跳变, 需进一步优化 | ⭐⭐ |

所有路线均可叠加 EXP-4 (VRPR) 进一步解决 RoPE OOD 问题。
