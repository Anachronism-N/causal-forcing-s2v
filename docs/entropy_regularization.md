# Attention 诊断与优化 — 完整技术文档

本文档记录了从 Phase 0 诊断到 Phase 2 Entropy Regularization 的完整技术路线，包括所有分析结果、方案设计、实现细节和实验结论。

---

## 目录

1. [项目背景](#1-项目背景)
2. [Phase 0 — Attention 诊断分析](#2-phase-0--attention-诊断分析)
3. [Phase 1 — Training-Free 验证方案](#3-phase-1--training-free-验证方案)
4. [Phase 2 — Attention Entropy Regularization](#4-phase-2--attention-entropy-regularization)
5. [代码变更清单](#5-代码变更清单)
6. [工程问题与解决](#6-工程问题与解决)
7. [调参指南](#7-调参指南)
8. [假设与风险](#8-假设与风险)
9. [未来方向与未实现方案](#9-未来方向与未实现方案)

---

## 1. 项目背景

### 1.1 Causal Forcing I2V 架构

本项目实现因果自回归视频生成（Causal Forcing I2V），采用三阶段训练流程：

| 阶段 | 方法 | 目的 |
|------|------|------|
| Stage 1 | AR Diffusion | 学习自回归帧生成 |
| Stage 2 | ODE Distillation | 多步→少步蒸馏 |
| Stage 3 | DMD (Distribution Matching Distillation) | 4步快速推理 |

Stage3 模型使用 4 个去噪步 `[1000, 750, 500, 250]`，每步都经过蒸馏精确优化，对推理时修改极度敏感。

### 1.2 模型规格

| 标识 | 模型 | 层数 | Heads | 维度 |
|------|------|------|-------|------|
| (A) | Wan2.1-I2V-14B-480P | 40 | 40 | 5120 |
| (B) | Wan2.1-Fun-1.3B-InP | 30 | 12 | 1536 |
| (C) | Stage3 Causal (本项目) | 30 | 12 | 1536 |

帧结构：1+4×5 = 21 帧（1 个独立首帧 + 5 个块，每块 4 帧）。

---

## 2. Phase 0 — Attention 诊断分析

### 2.1 诊断方法

开发了 `scripts/attention_analysis.py` 和 `wan/modules/attention_utils.py`，对三个模型的全量 attention 权重进行离线分析：

- **Entropy 计算**：每个 head 的 Shannon 熵 `H = -Σ p·log(p)`
- **Lazy Head 识别**：Z-score 方法，熵值偏离均值超过 2σ 的 head 视为异常
  - **Collapsed (低熵)**：attention 接近 one-hot，仅关注极少数位置
  - **Uniform (高熵)**：attention 接近均匀分布，对所有位置一视同仁
- **Temporal Decay 分析**：每帧对历史帧的 attention 衰减模式
- **Cross-Layer 相似性**：不同层之间 attention 模式的相似度

### 2.2 诊断结果

| 指标 | (A) 14B | (B) 1.3B Base | (C) Stage3 Causal |
|------|---------|---------------|-------------------|
| 全局平均 entropy | 7.391 | 6.354 | 6.328 |
| Lazy heads 总数 | 174/1600 (10.9%) | 50/360 (13.9%) | 49/360 (13.6%) |
| 坍缩 heads (低熵) | 174 | 47 | 43 |
| 均匀 heads (高熵) | 0 | 3 | 6 |
| 最严重层 | - | Layer 28: 50% 坍缩 | Layer 28: 6/12 坍缩 |

**关键发现**：
1. Stage3 模型有 ~13.6% 的 attention heads 处于坍缩状态
2. 坍缩 heads 在浅层和深层都有分布，Layer 28 最严重
3. 模型约 14% 的 attention 容量未被有效利用
4. Stage3 causal 与 Base 模型的 collapse 比例接近，说明这是模型的内在特性而非训练退化

---

## 3. Phase 1 — Training-Free 验证方案

Phase 1 的目标：不重新训练模型，在推理时修复坍缩的 attention heads。

### 3.1 TF-1: Attention Residuals (AttnRes)

**原理**：用前层输出的加权平均替换坍缩 head 的输出，让"坏 head"利用"好 head"的信息。

**实现文件**：`wan/modules/attention_residuals.py`

#### v1 — 硬替换（无过滤）

- 将 43 个坍缩 head 全部硬替换为前层输出的 softmax 加权平均
- **结果**：❌ 从第 2 帧开始出现大量噪声，完全不可用

**失败原因**：
1. Attention residual buffer 在不同 forward pass 之间未重置，旧 timestep 的输出污染了新的去噪步骤
2. 硬替换 43 个 head（最多达一层 50%）对 DMD 模型过于激进

#### v2 — 软混合 + 多级过滤

四个新机制：

| 机制 | 参数 | 作用 |
|------|------|------|
| 软混合 | `alpha=0.3` | `(1-α)·original + α·replacement`，而非硬替换 |
| Z-score 过滤 | `min_zscore=-2.0` | 只替换 Z-score ≤ -2 的严重坍缩 head |
| 层级过滤 | `max_layer_fraction=0.34` | 跳过坍缩率 >34% 的层 |
| Timestep 门控 | `min_timestep=500` | 只在大 timestep（高噪声）时应用 |

过滤效果：43 heads → 24 heads，18 layers → 14 layers

**结果**：✅ 视频正常，但与 baseline 肉眼无差异

**净影响计算**：
```
6.7% heads 受影响 × 30% alpha × 40% timestep 覆盖 ≈ 0.8% 计算被修改
```
修改量过小，无法产生可感知的质量变化。

### 3.2 TF-2: 位置编码 (RoPE) 改造（未实现）

**来源**：`docs/ai_suggestion.md` 中的研究调研

| 机制 | 来源 | 说明 |
|------|------|------|
| 相对/增量 RoPE | Helios, Deep Forcing | Sink 帧的 RoPE 索引动态调整为相对距离 |
| 多头 RoPE 频率抖动 | LoL | 为不同 head 的 RoPE 基频加随机扰动，打破同质化 |
| Identity RoPE for Audio Sink | OmniForcing | 音频 Sink Token 设为恒等 RoPE 映射 |
| 视频相对位置分层重编码 | FreeLOC | 远距离帧量化，近距离帧保持精确 |
| 延迟注入 + 双参考 RoPE | Grounded Forcing | KV Cache 存 Raw Keys，计算时才注入 RoPE |

**未实现原因**：本项目当前帧结构固定为 21 帧 (1+4×5)，不涉及长视频外推，RoPE 越界问题不突出。如未来扩展到长视频生成，这些方案值得实现。

### 3.3 TF-3: Adaptive KV Cache

**原理**：根据 entropy profile，减少低熵层的 KV cache 窗口大小。坍缩 head 几乎只关注少数位置，大部分 KV 条目被忽略，可以安全缩减。

**实现**：`CausalWanModel.configure_adaptive_kv_cache()`

- 低熵层（entropy < 6.5）的 KV cache 窗口从 full 缩减到 8 帧
- 高熵层保持 full cache
- 30 层中约 14 层被缩减

**结果**：✅ 推理视频与 baseline 完全一致，无质量差异

**TF-3 的价值**：纯内存节省（部署场景），不影响质量。

### 3.4 TF-4 ~ TF-8: 其他 Training-Free 机制（未实现）

以下方案在 `docs/ai_suggestion.md` 中有详细描述，但因优先级和适用场景原因未在本阶段实现：

| 编号 | 机制 | 来源 | 核心思路 | 当前未实现原因 |
|------|------|------|----------|---------------|
| TF-4 | 三段式结构化 KV Memory | REST, PackForcing | KV Cache 划分为 Sink + Mid History + Recent | 当前推理框架已有 Sink + Recent 结构 |
| TF-5 | 基于 Attention 的动态 KV 淘汰 | Deep Forcing, PackForcing | 按 Attention Score 做 Top-K 选择，丢弃低分 KV | 需要修改 KV Cache 管理逻辑，工程量大 |
| TF-6 | 自适应 Sink 替换 | Live Avatar | 用模型生成的首帧替换参考图作为 Sink | 仅适用于长视频，当前 21 帧场景不需要 |
| TF-7 | EMA-Sink 融合 | Reward Forcing | 被驱逐帧的 EMA 融合到 Sink Token | 需要修改 KV Cache 写入逻辑 |
| TF-8 | 噪声上下文 (Noisy KV Cache) | Live Avatar | Cache 中保存带噪声的中间隐状态 | 需要修改训练和推理流程 |

### 3.5 Phase 1 核心结论

**Training-free 方法对 DMD 模型面临根本性困境**：

| 策略 | 效果 | 原因 |
|------|------|------|
| 保守修改 | 无可感知差异 | DMD 每步都经蒸馏优化，小修改被"消化" |
| 激进修改 | 生成噪声/崩坏 | DMD 对推理时修改极度敏感 |
| KV Cache 缩减 | 无质量影响 | 仅节省内存，不改变计算结果 |

**结论**：
1. "Collapsed heads"可能是 DMD 4-step 的正常稳态行为，而非缺陷
2. Training-free 方法只能在"无效"和"有害"之间选择，无法改善质量
3. 只有训练时方法才能有意义地改善 attention 多样性

---

## 4. Phase 2 — Attention Entropy Regularization

### 4.1 方案选择

Phase 1 结论后，提出 4 个训练时方向：

| 方向 | 方法 | 优点 | 缺点 |
|------|------|------|------|
| **A (选择)** | Attention Entropy 正则化 | 最直接，加 loss term，不改架构 | 可能干扰 DMD 收敛 |
| B | Head Diversity Loss | 防止 head 相似 | 计算开销大 |
| C | 诊断引导训练 | 按 collapse 严重程度调学习率 | 实现复杂 |
| D | 架构优化 | 减少 collapse 层 head 数 | 改架构风险大 |

**选择 Direction A**：最直接，在 Stage3 DMD 训练中加一个 loss term，不改架构，不增加推理成本。

### 4.2 方法原理

**公式**：

```
L_total = L_dmd + λ · L_entropy
L_entropy = -mean(entropy(attn_weights))   # 取负号 → 最大化 entropy
```

**直觉**：通过在训练 loss 中惩罚低 entropy（即鼓励高 entropy），推动 attention heads 保持多样性，防止坍缩。

**理论依据**：
- 低 entropy head → attention 接近 one-hot → 该 head 几乎只关注一个位置
- 高 entropy head → attention 更均匀 → head 在更多位置间分配注意力
- 适度的高 entropy 让每个 head 都能参与有意义的计算

### 4.3 技术实现

#### 4.3.1 核心挑战：flex_attention 不暴露权重

`flex_attention`（训练时使用）只返回 output，不返回 attention weights。解决方案：**独立计算 QK^T softmax**。

#### 4.3.2 可微分 Entropy 计算 (`wan/modules/entropy_loss.py`)

```python
def compute_entropy_loss(query, key, sample_q=256, max_kv_len=4096):
    # 1. 随机采样 query tokens（控制显存）
    # 2. 截断 KV 长度（控制显存）
    # 3. Chunked QK^T 计算（保留梯度）
    for q_start in range(0, Q, chunk_size):
        scores = matmul(q_chunk, key.T) * scale   # 带梯度
        attn = softmax(scores, dim=-1)              # 带梯度
        ent = -(attn * log(attn)).sum(dim=-1)       # Shannon entropy
        entropy_sum += ent.sum()
    return entropy_sum.mean()
```

**显存控制策略**：
- `sample_q=256`：每层随机采样 256 个 query token（而非全部 ~6240 个）
- `max_kv_len=4096`：KV 截断到最近 4096 个 token（而非全部 ~32000 个）
- 每层开销：~24 MB（全量计算需 ~192 MB）
- 30 层合计：~720 MB

#### 4.3.3 Gradient Checkpointing 兼容性

Gradient checkpointing 在 backward 时重新执行 forward。如果 forward 和 recomputation 的行为不一致（保存不同数量的 tensor），会抛出 `CheckpointError`。

**解决**：不在 `generator_loss()` 中关闭 entropy_reg_mode，而是在 `trainer/distillation.py` 的 `backward()` 完成后才关闭。确保 recomputation 时 `entropy_reg_mode` 仍为 True。

#### 4.3.4 训练流程图

```
trainer.distillation.py                    model/dmd.py                     causal_model.py
─────────────────────                      ────────────                     ────────────────
fwdbwd_one_step(batch, True)
  │
  ├─ generator_loss(...)
  │     │
  │     ├─ enable_entropy_reg()  ─────────→  设置 entropy_reg_mode=True
  │     │
  │     ├─ _run_generator()  ─────────────→  forward pass:
  │     │                                     每个 CausalWanSelfAttention:
  │     │                                       if entropy_reg_mode & grad_enabled:
  │     │                                         compute_entropy_loss(Q, K)
  │     │                                         → _entropy_reg_value (带梯度)
  │     │
  │     ├─ compute DMD loss
  │     │
  │     ├─ collect_entropy_losses()  ──────→  收集 30 层的 _entropy_reg_value
  │     │                                     → mean_entropy (带梯度)
  │     │
  │     ├─ total_loss = dmd_loss + λ*(-entropy)
  │     │
  │     └─ return total_loss  (entropy_reg 仍为 True!)
  │
  ├─ total_loss.backward()  ─────────────→  recomputation 时 entropy_reg 仍为 True ✓
  │
  ├─ disable_entropy_reg()  ─────────────→  backward 完成后才关闭
  │
  └─ clip_grad_norm + return
```

### 4.4 配置

**Config 文件**：`configs/r7_exp4_entropy_reg.yaml`

基于 `r7_exp4_no_ema.yaml`，增加：

```yaml
# ===== Entropy Regularization =====
entropy_reg: true              # 是否启用
entropy_reg_lambda: 0.01       # 正则化权重
entropy_reg_sample_q: 256      # 每 layer 采样的 query token 数
entropy_reg_max_kv: 4096       # KV 截断长度
```

### 4.5 训练与推理命令

**训练**：
```bash
torchrun --nproc_per_node=8 train.py --config_path configs/r7_exp4_entropy_reg.yaml --disable-wandb --logdir outputs/entropy_reg
```

**推理**：
```bash
# Entropy Reg 训练结果
python inference.py \
  --config_path configs/r7_exp4_entropy_reg.yaml \
  --checkpoint_path outputs/entropy_reg/checkpoint_model_000500/model.pt \
  --data_path /apdcephfs/wx_feature/home/cedricnie/data/lmdb_1219 \
  --output_folder outputs/entropy_reg_infer \
  --i2v

# Baseline (无 entropy reg) 对比
python inference.py \
  --config_path configs/r7_exp4_no_ema.yaml \
  --checkpoint_path <baseline_checkpoint>/model.pt \
  --data_path /apdcephfs/wx_feature/home/cedricnie/data/lmdb_1219 \
  --output_folder outputs/baseline_infer \
  --i2v
```

### 4.6 监控指标

| 指标 | 含义 | 期望趋势 |
|------|------|----------|
| `entropy_reg_mean` | 所有层+head 的平均 attention entropy | ↑ 上升 |
| `entropy_reg_loss` | `-entropy_reg_mean` | ↓ 下降 |
| `generator_loss` | DMD loss + λ·entropy loss | 可能略高于 baseline |

---

## 5. 代码变更清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `wan/modules/entropy_loss.py` | 新增 | 可微分 chunked entropy 计算 |
| `wan/modules/causal_model.py` | 修改 | `entropy_reg_mode` 标志 + `enable/disable/collect` 方法 |
| `wan/modules/attention_utils.py` | 新增 | Phase 0 诊断工具（entropy/lazy head/temporal 分析） |
| `wan/modules/attention_residuals.py` | 新增 | TF-1 Attention Residuals 实现（v1 硬替换 + v2 软混合） |
| `model/dmd.py` | 修改 | `generator_loss()` 中集成 entropy loss |
| `trainer/distillation.py` | 修改 | backward 后清理 entropy reg 状态，wandb 日志 |
| `inference.py` | 修改 | Few-step/Multi-step pipeline 分支处理 |
| `scripts/attention_analysis.py` | 新增 | Phase 0 诊断脚本 |
| `scripts/inference_tf_compare.py` | 新增 | Phase 1 TF-1/TF-3 对比推理脚本 |
| `scripts/validate_tf_schemes.py` | 新增 | Phase 1 单元测试 |
| `configs/r7_exp4_entropy_reg.yaml` | 新增 | Entropy reg 训练配置 |

**所有改动均不影响现有代码**：默认 `entropy_reg=False`，`entropy_reg_mode=False`，None-guarded。

**Git 分支**：`feature/entropy-regularization`（从 `feature/attention-diagnostics` 分出）

---

## 6. 工程问题与解决

| # | 问题 | 原因 | 解决方案 |
|---|------|------|----------|
| 1 | `ConfigKeyError: wandb_host` | config 缺少 wandb 字段 | 训练命令加 `--disable-wandb` |
| 2 | `CheckpointError: 不同数量 tensors` | backward 前关闭了 entropy_reg_mode | 在 `backward()` 完成后才关闭 |
| 3 | `CUDA OOM (192 MB)` | 全量 QK^T 计算显存过大 | 增加 query 采样(256) + KV 截断(4096) |
| 4 | TF-1 v1 噪声 | buffer 未重置 + 硬替换过于激进 | v2: pre-hook 重置 + 软混合 + 多级过滤 |
| 5 | Baseline 灰白色滤镜 | 双重归一化 (pipeline 返回 [0,1]，脚本又做了 `×0.5+0.5`) | Few-step 路径不额外归一化 |
| 6 | VAE CPU/GPU 不匹配 | 循环中 VAE 被 offload 到 CPU | Few-step 路径推理前确保 VAE 在 GPU |
| 7 | `return_video` TypeError | CausalInferencePipeline 不支持该参数 | 按 pipeline 类型分两条路径 |

---

## 7. 调参指南

### 7.1 Lambda (λ) 调优

| λ 值 | 策略 | 适用场景 |
|------|------|----------|
| 0.01 | 保守 | 默认起点，温和推动多样性 |
| 0.05 | 中等 | 默认无效果时尝试 |
| 0.1+ | 激进 | 高风险，可能干扰 DMD 收敛 |

**判断方法**：
- 监控 `entropy_reg_mean`，如果训练中没有从 ~6.3 上升 → 增大 λ
- 如果 `generator_loss` 发散或不下降 → 减小 λ

### 7.2 采样参数调优

| 参数 | 默认 | 含义 | 调优方向 |
|------|------|------|----------|
| `sample_q` | 256 | 采样的 query token 数 | 增大 → 更精确但更耗显存 |
| `max_kv_len` | 4096 | KV 截断长度 | 增大 → 更精确但更耗显存 |

如果显存充足，可以增大 `sample_q` 到 512 或 `max_kv_len` 到 8192。

---

## 8. 假设与风险

### 8.1 假设

鼓励 attention 多样性能让模型更好利用全部 attention 容量，改善时序一致性和视觉质量。

### 8.2 风险

1. **Head collapse 可能是 DMD 4-step 的最优适应**：强制增加 entropy 可能反而降低质量
2. **Lambda 过大干扰 DMD 收敛**：entropy 梯度可能与 DMD 梯度方向冲突
3. **采样估计的方差**：256 query + 4096 KV 是统计估计，有噪声

### 8.3 验证方法

- 定性：人工对比视频质量（时序一致性、ID 保持、细节）
- 定量：对比生成视频的 FVD/FID 等指标
- 诊断：训练后再次运行 Phase 0 诊断，对比 collapse head 比例

---

## 9. 未来方向与未实现方案

### 9.1 如果 Direction A 效果不理想

| 方向 | 方法 | 说明 |
|------|------|------|
| B | Head Diversity Loss | `L_div = λ·mean(cosine_sim(head_i, head_j))`，直接惩罚 head 间相似性 |
| C | 诊断引导训练 | 按 collapse 严重程度分配不同学习率 |
| D | 架构优化 | 减少 collapse 层的 head 数量，将容量转给 FFN |
| 渐进式 λ | λ 调度 | 训练初期 λ 较大（建立多样性），后期逐渐减小（让 DMD 主导） |

### 9.2 长视频生成的 Training-Free 机制

以下方案在 `docs/ai_suggestion.md` 中有详细描述，适用于长视频（>21 帧）生成场景：

**RoPE 改造**：
- 相对/增量 RoPE：消除位置越界崩溃
- 多头 RoPE 频率抖动：打破 attention 同质化
- 延迟注入 + 双参考 RoPE：KV Cache 存 Raw Keys，计算时才注入

**KV Cache 动态管理**：
- 三段式结构化内存：Sink + Mid History + Recent
- 基于 Attention 的动态淘汰：Top-K 选择，丢弃低分 KV
- 自适应 Sink 替换：用生成帧替换参考图
- EMA-Sink 融合：被驱逐帧 EMA 融合到 Sink
- 噪声上下文：Cache 保存带噪声的中间隐状态

**低成本微调**：
- 感知帧破坏 (Frame-Aware Corrupt)：训练时对历史帧加噪/模糊
- 历史噪声缓存：训练和推理都缓存带噪隐状态
- 二阶平滑约束：惩罚相邻帧速度场的剧烈变化
