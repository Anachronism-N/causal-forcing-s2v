# 两周冲刺论文 — 研究 Ideas 全景文档 (V2)

> **目标**：两周内完成一篇迭代快、可快速验证、效果优秀的视频生成论文。
> **约束放宽**：不限于 causal-forcing，可使用任何开源模型/训练代码；training-free 方案完全可行。
> **日期**：2026-05-02 (V2 更新)

---

## 目录

- [Part I: 战略分析](#part-i-战略分析)
  - [1. 可用开源基础设施](#1-可用开源基础设施)
  - [2. 已有观察与核心洞察](#2-已有观察与核心洞察)
  - [3. Attention Residuals × HiAR: 空间-时间对称性深度分析](#3-attention-residuals--hiar-空间-时间对称性深度分析)
- [Part II: Ideas — Training-Free 方向](#part-ii-ideas--training-free-方向)
  - [Idea A: Depth Attention Residuals for Video DiTs (DAR-V)](#idea-a-depth-attention-residuals-for-video-dits-dar-v)
  - [Idea B: Layer-Adaptive Sparse Attention (LASA)](#idea-b-layer-adaptive-sparse-attention-lasa)
  - [Idea C: Semantic KV Memory for Long Video](#idea-c-semantic-kv-memory-for-long-video)
- [Part III: Ideas — 轻量训练方向](#part-iii-ideas--轻量训练方向)
  - [Idea D: Depth-Temporal Attention Residuals (DTAR)](#idea-d-depth-temporal-attention-residuals-dtar)
  - [Idea E: SLA + HiAR Pipeline Fusion](#idea-e-sla--hiar-pipeline-fusion)
  - [Idea F: Entropy-Guided Attention Distillation](#idea-f-entropy-guided-attention-distillation)
- [Part IV: Ideas — 系统集成方向](#part-iv-ideas--系统集成方向)
  - [Idea G: Sparse Reward Distillation (SRD)](#idea-g-sparse-reward-distillation-srd)
- [Part V: 已有实验整合 — Entropy Regularization](#part-v-已有实验整合--entropy-regularization)
- [Part VI: 综合对比与推荐](#part-vi-综合对比与推荐)
- [附录: 参考论文与开源工具索引](#附录-参考论文与开源工具索引)

---

# Part I: 战略分析

## 1. 可用开源基础设施

### 1.1 开源模型（权重 + 推理代码）

| 模型 | 参数 | T2V | I2V | AR/Causal | 长视频 | 训练代码 |
|------|------|-----|-----|-----------|--------|----------|
| **Wan2.1** | 1.3B / 14B | Yes | Yes | Chunk-AR 可选 | ~21s + 扩展 | **无** |
| **Wan2.2** | 14B MoE / 5B | Yes | Yes | Chunk-AR | ~21s + 扩展 | **无** |
| **HunyuanVideo 1.5** | ~13B | Yes | Yes | 非 AR | ~5s 原生 | **有** |
| **CogVideoX** | 2B / 5B | Yes | Yes | 非 AR | ~6s | **有** (finetune) |
| **Open-Sora 2.0** | ~1.1B | Yes | Yes | 非 AR | ~16s | **有** |
| **MAGI-1** | ~24B | Yes | Yes | Chunk-AR | 分钟级 | 无 |
| **CausVid** | 1.3B (Wan) | Yes | - | Frame-causal | 10+ min | **有** (蒸馏) |
| **我们的 Causal-Forcing** | 1.3B | - | Yes | Chunk-causal | 21帧 | **有** |

### 1.2 开源效率工具

| 工具 | 类型 | 支持模型 | 加速比 | 是否需要训练 | 仓库 |
|------|------|----------|--------|-------------|------|
| **SLA** (thu-ml) | Sparse+Linear Attn | **Wan2.1** (主要) | 13.7x attn / 2.2x e2e | 微调 2K steps | github.com/thu-ml/SLA |
| **SVG2** | Semantic Sparse Attn | Wan2.1, HunyuanVideo | 2x e2e | **否** | github.com/svg-project/Sparse-VideoGen |
| **VSA/FastVideo** | Trainable Sparse Attn | Wan2.1/2.2 | 6x attn | 是 | github.com/hao-ai-lab/FastVideo |
| **STA** | Tile Sparse Attn | HunyuanVideo | 3.53x e2e (finetune) | 否/可选 | github.com/hao-ai-lab/FastVideo |
| **TurboDiffusion** | SLA+SageAttn+rCM | Wan2.1/2.2 | **~199x** | 是 | github.com/thu-ml/TurboDiffusion |
| **HiAR** | Hierarchical Denoising | AR models | 1.8x | 是 (蒸馏) | github.com/Jacky-hate/HiAR |
| **Attention Residuals** | 跨层残差 | LLMs (未应用于视频) | 等效 1.25x compute | 是 | github.com/MoonshotAI/Attention-Residuals |

### 1.3 关键判断：两周可行性的核心约束

| 因素 | Training-Free | 微调 (2K-5K steps) | 全量训练 |
|------|--------------|--------------------|---------| 
| 时间 | **1-3 天验证** | **3-5 天验证** | 7-10 天 |
| 迭代速度 | 极快，改代码即跑 | 快，几小时一轮 | 慢 |
| 论文故事 | 需要理论深度补偿 | 均衡 | 最完整 |
| 模型选择 | 任何开源模型 | 需训练代码 | 需完整 pipeline |
| **推荐策略** | **先做 TF 验证假设，再决定是否训练** | | |

---

## 2. 已有观察与核心洞察

### 2.1 Entropy 诊断结果回顾

| 指标 | 14B Teacher | 1.3B Base | 1.3B Stage3 Causal |
|------|-------------|-----------|---------------------|
| 全局平均 entropy | 7.391 | 6.354 | 6.328 |
| Lazy heads 总数 | 174/1600 (10.9%) | 50/360 (13.9%) | 49/360 (13.6%) |
| 坍缩 heads (低熵) | 174 | 47 | 43 |
| 均匀 heads (高熵) | 0 | 3 | 6 |
| 最严重层 | - | Layer 28: 50% | Layer 28: 50% |

### 2.2 核心发现

1. **Self-attn 与 prompt 无关**：高层 self-attention 几乎不利用文本条件
2. **高层仅 1 个 head 工作**：其余都是"躺平"头
3. **Base 与 Stage3 坍缩比例接近**：说明这是**模型固有特性**，不是 DMD 训练造成的
4. **Training-free 在 DMD 上困境**：保守修改无效，激进修改崩坏

**关键推论**：lazy heads 是 Wan2.1 架构的通病（不限于我们的 causal 版本），因此 **解决方案可以应用于任何基于 Wan2.1 的模型**。

---

## 3. Attention Residuals × HiAR: 空间-时间对称性深度分析

### 3.1 Attention Residuals (Kimi) — 深度维度的信息衰减

**问题**：标准 PreNorm 残差 `h_l = h_{l-1} + f_l(Norm(h_{l-1}))` 的固定等权累加导致：
- 隐状态 magnitude 随深度不受控增长 → PreNorm 下每层的实际贡献被稀释
- 深层必须通过 f_l 产生巨大输出才能"被听到" → 学习困难 → lazy heads

**解法**：用 softmax attention 替代固定累加：
```
h_l = Σ_{i=0}^{l-1} α_{i→l} · v_i
α_{i→l} = softmax(w_l · Norm(v_i))   // 每层一个可学习 pseudo-query w_l
```

**效果**：深层可以直接"越级"聚合浅层有用输出，绕过中间的 lazy 层。

**Block AttnRes（实用版）**：
```
30 层 → 6 个 block (每 block 5 层)
Block 内: 标准残差
Block 间: attention (softmax over block representations)
开销: ≈ 1.25x compute, ~90K 新增参数
```

### 3.2 HiAR — 时间维度的信息衰减

**问题**：标准 AR 去噪 `block_i: [1000→750→500→250] → clean → 传给 block_{i+1}` 的顺序执行导致：
- 后续 block 只能看到前序 block 的 "完全干净" context
- 一旦有误差，以高确定性传播到后续帧 → temporal drift

**解法**：反转循环顺序 — **先遍历 timestep，再遍历 block**：
```
for step in [1000, 750, 500, 250]:    // 外循环: 去噪步
    for block in all_blocks:           // 内循环: 时间块
        denoise(block, step, context=prev_block.state_at(step))
```

每个 block 在每步都能看到前序 block **同噪声水平**的 context。

**效果**：误差以"噪声"形式传播（被后续去噪步自然修正），而非以"确定性"形式累积。

### 3.3 对称性分析

```
              Standard Transformer                    Improved
              ──────────────────                    ────────

深度维度:     h_l = h_{l-1} + f_l(h_{l-1})         h_l = Σ α_{i→l} · v_i
              固定等权累加 → 信息稀释               可学习加权聚合 → 选择性传递
              
时间维度:     block_i.context = block_{i-1}.clean   block_i.context = block_{i-1}.state_at(t)
              只看完全干净 → 误差确定传播            同噪声水平 → 误差噪声化
              
共同本质:     信息沿传递链衰减/失真                 允许"越级"获取信息
              (固定权重, 单步传递)                   (动态权重, 跳跃传递)
```

**论文叙事力**：这个对称性提供了极强的统一框架叙事 —— "视频 DiT 面临深度和时间两个维度的信息衰减，我们提出统一的解决方案"。

### 3.4 从 Attention 视角的统一理解

更深层次地，两个问题都可以理解为 **attention 的有效利用率不足**：

| 维度 | 表现 | attention 层面的解释 |
|------|------|---------------------|
| 深度 | Lazy heads, collapsed attention | 深层 heads 因为 PreNorm 稀释而"放弃学习"，attention 容量浪费 |
| 时间 | Temporal drift, error accumulation | 时间 attention 只看 clean context，缺少 noise-robust 的跨步连接 |

统一框架的本质：**让 attention 能够在深度和时间两个方向上做更灵活的信息路由**。

---

# Part II: Ideas — Training-Free 方向

> **优势**：迭代最快（1-3 天验证），可在任何开源模型上测试。
> **适用**：直接用 Wan2.1/2.2, HunyuanVideo 等开源模型权重。

---

## Idea A: Depth Attention Residuals for Video DiTs (DAR-V) ★★★★★

### 核心洞察

**Kimi 的 Attention Residuals 从未被应用于视频生成模型**。这是一个完全未被探索的方向。

我们的 entropy 诊断已经证明了 Wan2.1-1.3B 存在严重的 lazy heads 问题（13.6%），且这是**架构固有的**（Base 和 Stage3 比例接近）。Attention Residuals 恰好是为解决这个问题设计的。

### 方法

**Training-Free 版本**（核心贡献）：

不训练新参数，而是利用模型已有的 attention 统计特征来做 depth-wise 重加权：

```python
# Step 1: 离线 profiling — 分析每层的 "有效性"
# 对 N 个样本，统计每层 self-attention 的平均 entropy
# 低 entropy 层 = "lazy 层" (大量 collapsed heads)
# 高 entropy 层 = "active 层" (heads 工作正常)

layer_effectiveness = profile_entropy_per_layer(model, calibration_data)

# Step 2: 推理时 — 用 effectiveness-weighted residual 替代固定残差
def modified_forward(hidden_states, layer_idx):
    residual = hidden_states
    output = layer.forward(hidden_states)
    
    # 标准: h = residual + output
    # 改为: h = Σ w_i * block_rep_i (对已完成的 block representations)
    
    if at_block_boundary(layer_idx):
        # 用 effectiveness score 做 block-level 重加权
        weights = softmax(effectiveness_scores[:current_block+1])
        h = sum(w * rep for w, rep in zip(weights, block_reps))
    else:
        h = residual + output  # block 内保持标准残差
    
    return h
```

**关键技巧**：
1. **Effectiveness-Weighted Residuals (EWR)**：用 entropy profile 作为 proxy weights（替代学习得到的 pseudo-query），让深层可以更多地聚合浅层有效 block 的输出
2. **Block Granularity**：在 block 边界做重加权（而非每层），减少对 pretrained 行为的破坏
3. **Timestep-Adaptive**：不同去噪步使用不同的 weighting — 高噪声步更依赖浅层（全局结构），低噪声步更依赖深层（细节）

### 实验设计

**Phase 1: Profiling (Day 1)**
- 对 Wan2.1-1.3B, Wan2.1-14B, HunyuanVideo 做 entropy profiling
- 验证 lazy heads 的普遍性（不仅仅是我们的 causal model）
- 输出: 每个模型的 layer-wise effectiveness map

**Phase 2: Training-Free DAR-V (Day 2-3)**
- 在 Wan2.1-14B 上实现 block-level effectiveness-weighted residuals
- 用 SVG2 的代码仓库做 baseline（它也支持 Wan2.1）
- 定量评估：VBench + 人工评估

**Phase 3: 扩展到 Trainable (Day 4-6, 可选)**
- 如果 TF 版本有效果，在 Wan2.1-1.3B 上用 SLA 的微调框架 (2K steps) 训练 AttnRes 的 pseudo-queries
- 对比 TF vs Trainable 版本

### 论文故事

**Title**: "Attention Residuals for Video Diffusion: Unlocking Lazy Transformer Layers"

1. **诊断发现** (已有数据): Video DiTs 普遍存在 10-15% lazy heads
2. **理论分析**: PreNorm 残差累加 → 深层稀释 (引用 Kimi 论文)
3. **方法**: Block-level Effectiveness-Weighted Residuals
4. **Training-Free + Trainable 两个版本**
5. **结果**: 在多个模型 (Wan2.1-1.3B/14B, HunyuanVideo) 上一致提升

### 可行性评估

| 维度 | 评分 | 理由 |
|------|------|------|
| 实现难度 | ★☆☆☆☆ | 改 forward pass 的残差逻辑，~100 行代码 |
| 验证速度 | ★★★★★ | TF 方案改完即跑，1 天出结果 |
| 创新度 | ★★★★★ | **首次将 AttnRes 引入视频 DiT**，无人做过 |
| 论文完整度 | ★★★★☆ | 有诊断数据支撑，多模型验证；需要 TF 有效果 |
| 风险 | 中 | TF 版本可能效果有限（和之前 DMD 上 TF 的困境类似）|

---

## Idea B: Layer-Adaptive Sparse Attention (LASA) ★★★★★

### 核心洞察

当前所有 sparse attention 方法（SVG, SVG2, SLA, STA）对**所有层使用统一的稀疏策略**。但我们的 entropy 诊断 + FreeLOC 的 OOD 分析都表明：**不同层的行为差异极大**。

**关键想法**：用**三个维度的 profiling** 来指导每层的最优稀疏策略：

1. **Entropy Profile** (我们已有): 识别 lazy/active 层
2. **OOD Sensitivity** (FreeLOC): 识别 drift-sensitive 层
3. **Spatial/Temporal Pattern** (SVG): 识别每个 head 的稀疏模式

三者正交，可以构建一个**3D 稀疏策略空间**。

### 方法

```
Layer-Adaptive Sparse Attention (LASA)
═══════════════════════════════════════

Input: Pretrained Video DiT (任何模型)

Step 1: Three-Axis Profiling (离线, 几小时)
  ├─ Entropy Axis: 每层每 head 的 entropy → lazy/active 分类
  ├─ OOD Axis: 每层对 context 长度变化的敏感度 → sensitive/robust 分类
  └─ Pattern Axis: 每 head 的 spatial/temporal 稀疏模式 → SVG 分类

Step 2: Strategy Assignment
  ├─ Active + Sensitive 层 → Full Attention (不稀疏, 保质量)
  ├─ Active + Robust 层 → SVG Spatial/Temporal 稀疏 (主要加速来源)
  ├─ Lazy + Sensitive 层 → Linear Attention (SLA) (lazy heads 反正不工作, 用 cheap attention)
  └─ Lazy + Robust 层 → Skip 或极端稀疏 (安全地大幅削减)

Step 3: Budget Allocation (动态)
  ├─ 固定总 FLOP budget (如 原始的 50%)
  └─ 按重要性分配: 重要层多分, lazy 层少分
```

### 与 SVG2 的差异与优势

| 维度 | SVG2 | LASA (我们) |
|------|------|-------------|
| 稀疏分配 | 所有层统一 sparsity ratio | **层自适应** sparsity ratio |
| Head 分类 | Spatial/Temporal 二分 | **Spatial/Temporal × Active/Lazy × Sensitive/Robust** |
| 理论依据 | 注意力模式的经验观察 | 三轴 profiling 的系统化分析 |
| Budget 分配 | 均匀 | **重要性加权** |
| 基础模型 | Non-causal | 均支持 (causal + non-causal) |

### 实验设计

**Day 1: 三轴 Profiling**
- 对 Wan2.1-14B 跑 entropy + OOD + SVG pattern profiling
- 输出 40 层 × 40 heads 的 3D strategy map
- 可视化: 哪些层在哪些轴上是什么状态

**Day 2-3: 实现 LASA**
- 基于 SVG2 代码仓库（已支持 Wan2.1），添加层自适应逻辑
- 实现 budget allocation 算法
- 跑 VBench 对比: Full Attn vs SVG2 (uniform) vs LASA (adaptive)

**Day 4-5: 深度分析**
- 在不同 FLOP budgets (30%, 50%, 70%) 下对比 LASA vs SVG2
- 证明: **同等加速下 LASA 质量更好，同等质量下 LASA 更快**
- 画 Pareto frontier 图 (质量 vs 速度)

**Day 6-7: 扩展验证**
- HunyuanVideo 上重复实验
- 可选: CogVideoX 上验证

### 论文故事

**Title**: "Layer-Adaptive Sparse Attention for Video Diffusion: Not All Layers Are Equal"

1. **Observation**: 现有 sparse attention 对所有层一视同仁
2. **Profiling**: 三轴分析揭示巨大的层间差异 (带可视化)
3. **Method**: 层自适应稀疏分配 + 重要性加权 budget
4. **Results**: Pareto-dominant over uniform sparsity

### 可行性评估

| 维度 | 评分 | 理由 |
|------|------|------|
| 实现难度 | ★★☆☆☆ | 基于 SVG2 代码改，profiling 工具已有 |
| 验证速度 | ★★★★★ | TF 方案，改完即跑 |
| 创新度 | ★★★★☆ | "层自适应"思路存在 (FreeLOC)，但三轴统一是新的 |
| 论文完整度 | ★★★★★ | Profiling 可视化 + Pareto 图 + 多模型 = 完整故事 |
| 风险 | **低** | SVG2 已证明稀疏有效，我们只是分配更聪明 |

---

## Idea C: Semantic KV Memory for Long Video ★★★★☆

### 核心洞察

所有 long video KV-cache 管理（PackForcing, Deep Forcing, Relax Forcing）都用 **position-based** 策略：Sink=首帧, Recent=近帧。SVG2 证明了 **semantic k-means 聚类** 在 attention 加速中非常有效。

将 SVG2 的语义聚类引入 KV-cache 管理。

### 方法

```
Semantic KV Memory (SemKV)
══════════════════════════

Cache Structure: [Sink] + [Semantic Mid] + [Recent]

Sink:      首帧 (或 EMA-Sink)
Recent:    最近 R 帧, 完整保留
Semantic:  历史帧的 semantic-aware 压缩:
  1. 对历史 KV tokens 做 k-means (SVG2 的 semantic-aware 版本)
  2. 保留 cluster centroids 作为 summary tokens
  3. 每 cluster 内保留 top-k diverse tokens (余弦距离最大的)
  4. 动态 budget: 语义变化大的区域分配更多 tokens
```

### 可行性

- 基于 CausVid 或 Wan2.1 的长视频推理
- SVG2 已有 k-means 实现可复用
- Training-free
- **风险**: k-means 引入额外延迟；效果可能与 attention-based pruning 差异不大

---

# Part III: Ideas — 轻量训练方向

> **优势**：论文完整度高，能展示训练曲线和 ablation。
> **成本**：需要训练代码 + GPU 时间，但 2K-5K steps 微调几小时即可。

---

## Idea D: Depth-Temporal Attention Residuals (DTAR) ★★★★★

### 核心思想

统一 Attention Residuals (深度维度) + HiAR (时间维度) 的框架。

这是前一版文档中的 Idea 1，但现在我们有**两条实现路径**：

### 路径 1: 在我们的 Causal-Forcing-I2V 上实现 (有完整训练 pipeline)

在 `causal_model.py` 的 30 层中加入 Block AttnRes + 修改去噪调度为 HiAR style。
- 优势：完全可控，与已有 entropy 实验衔接
- 劣势：只在 1.3B causal 上验证

### 路径 2: 在 HiAR 开源代码上实现 (github.com/Jacky-hate/HiAR)

HiAR 已经实现了时间维度的 hierarchical denoising。我们只需在其 codebase 上加入 Attention Residuals：
- 优势：直接站在 HiAR 肩膀上，对比清晰
- 劣势：需要熟悉 HiAR 代码

### 路径 3: 在 SLA/TurboDiffusion 上实现 (github.com/thu-ml/SLA)

SLA 已有 Wan2.1 的微调 pipeline (2K steps)。在 SLA 的微调过程中加入 AttnRes：
- 优势：SLA 已经是加速 SOTA，我们在此基础上进一步改善深层 attention 质量
- 劣势：可能和 SLA 的 sparse-linear 机制有冲突

### 推荐：路径 1 + 路径 2 并行

| 日期 | 路径 1 (Causal-Forcing) | 路径 2 (HiAR) |
|------|------------------------|---------------|
| Day 1 | 实现 Block AttnRes 模块 | 克隆 HiAR repo, 跑 baseline |
| Day 2 | 集成到 CausalWanModel | 在 HiAR 代码上加 AttnRes |
| Day 3 | DMD 训练 with AttnRes | HiAR + AttnRes 联合跑 |
| Day 4-5 | 评估 + entropy 诊断 | 评估 + VBench |
| Day 6-7 | Ablation 补充 | 长视频一致性测试 |
| Day 8-14 | 论文 | |

### 论文故事

**Title**: "Depth-Temporal Attention Residuals: Unified Information Routing for Video Diffusion"

核心叙事：**视频 DiT 的两个正交瓶颈（深度方向 lazy heads + 时间方向 error accumulation）本质上都是信息沿传递链衰减的表现**。我们提出 DTAR，在深度维度用 Attention Residuals 做跨层路由，在时间维度用 hierarchical denoising 做跨步路由，形成完整的 dual-axis 信息路由框架。

### 可行性评估

| 维度 | 评分 | 理由 |
|------|------|------|
| 实现难度 | ★★☆☆☆ | AttnRes ~100行, HiAR 改调度循环 |
| 验证速度 | ★★★★☆ | 需要训练，但 2K steps 几小时 |
| 创新度 | ★★★★★ | 首次将 AttnRes 引入视频 + 首次与 HiAR 统一 |
| 论文完整度 | ★★★★★ | 两个正交组件 → 天然丰富的 ablation |
| 风险 | 中低 | AttnRes 在 LLM 上已验证；HiAR 已开源 |

---

## Idea E: SLA + HiAR Pipeline Fusion ★★★★☆

### 核心洞察

SLA (Sparse-Linear Attention) 解决的是**单帧/单步内的 attention 效率**（13.7x attention 加速）。HiAR 解决的是**跨步/跨块的去噪调度效率**（1.8x pipeline 加速）。两者完全正交，可以叠加。

**理论加速比**：SLA 2.2x × HiAR 1.8x ≈ **4x 端到端加速**

### 方法

1. 用 SLA 的 2K-step 微调在 Wan2.1-1.3B 上获得 sparse-linear attention 模型
2. 在此基础上应用 HiAR 的 hierarchical denoising schedule
3. 两者的兼容性：SLA 改的是 attention kernel（单层内），HiAR 改的是去噪循环（跨层外），天然无冲突

### 实现

- SLA repo 已有 Wan2.1 微调代码
- HiAR repo 已有调度实现
- 只需在 SLA 微调后的模型上套 HiAR 的推理调度

### 论文故事

**Title**: "4x Faster Video Generation: Fusing Sparse-Linear Attention with Hierarchical Denoising"

### 可行性

| 维度 | 评分 |
|------|------|
| 实现难度 | ★★★☆☆ (需要整合两个 codebase) |
| 创新度 | ★★★☆☆ (组合创新) |
| 论文完整度 | ★★★★☆ |
| 风险 | 中 (两者可能有微妙交互) |

---

## Idea F: Entropy-Guided Attention Distillation ★★★★☆

### 核心洞察

我们已经有了 entropy profiling 的完整工具链。常规的 attention distillation (如 SLA, VSA) 不区分 head 的重要性 — 对所有 head 施加同样的稀疏约束。

但 entropy 诊断告诉我们：**lazy heads (低 entropy) 和 active heads (高 entropy) 应该被不同对待**。

### 方法

```
Entropy-Guided Attention Distillation
═════════════════════════════════════

Phase 1: Entropy Profiling (已有工具)
  → 每层每 head 的 entropy 和 lazy/active 分类

Phase 2: Differentiated Distillation
  Active heads (高 entropy):
    → 用 full attention teacher 蒸馏, 保留 full attention
    → 这些 head 在做有意义的工作, 不能压缩
  
  Lazy heads (低 entropy):
    → 三种策略:
    (a) 直接替换为 linear attention (最激进)
    (b) 用 entropy reg 先"唤醒"再蒸馏 (结合已有实验)
    (c) 合并/剪枝 (减少参数)
  
  Moderate heads (中等 entropy):
    → 用 SLA 的 sparse-linear 混合策略

Phase 3: Fine-tune (2K steps)
  → 联合训练, 用 teacher 监督
```

### 与已有 Entropy Reg 实验的关系

Entropy Reg 是"盲目地推所有 head 提高 entropy"。这里是"**有策略地**根据 entropy 状态做不同处理"：
- 该保的保 (active heads → full attention)
- 该救的救 (lazy heads → 唤醒 + 重训练)
- 该省的省 (moderate heads → sparse-linear)

### 可行性

| 维度 | 评分 |
|------|------|
| 实现难度 | ★★★☆☆ |
| 创新度 | ★★★★☆ (entropy-guided 策略分配是新的) |
| 论文完整度 | ★★★★★ (大量可视化 + 分类讨论) |
| 风险 | 低-中 |

---

# Part IV: Ideas — 系统集成方向

## Idea G: Sparse Reward Distillation (SRD) ★★★★☆

### 与前一版相同，但扩展了基础设施选择

三个组件：EMA-Sink + Re-DMD (reward weighting) + Sparse Attention

**新增选项**：不限于我们的 DMD pipeline，可以用 CausVid 的开源蒸馏代码：
- CausVid 基于 Wan2.1-1.3B，有完整的蒸馏 pipeline
- 直接在 CausVid 上加 EMA-Sink + reward weighting

详见前一版 Idea 2。

---

# Part V: 已有实验整合 — Entropy Regularization

### 定位

无论选择哪个 Idea，entropy 诊断和 entropy regularization 实验都是有价值的：

| 角色 | 在不同 Idea 中的作用 |
|------|---------------------|
| **诊断工具** | 所有 Idea 都需要 profiling 作为动机数据 |
| **Idea A (DAR-V) 的 proxy weights** | Entropy profile 直接用作 TF 版本的 block 重加权 |
| **Idea B (LASA) 的第一轴** | 三轴 profiling 中的 entropy axis |
| **Idea D (DTAR) 的 Push 手段** | 与 AttnRes 的 Pull 互补 |
| **Idea F 的核心** | Entropy-guided 策略分配的基础 |
| **Baseline 方法** | 展示单独 entropy reg 效果有限，需要更深层的架构改进 |

### 已有代码资产

| 代码 | 路径 | 状态 |
|------|------|------|
| entropy_loss.py | wan/modules/entropy_loss.py | 完成, 可微分 |
| attention_utils.py | wan/modules/attention_utils.py | 完成, 含 entropy/lazy head 分析 |
| attention_analysis.py | scripts/attention_analysis.py | 完成, 离线诊断脚本 |
| entropy reg config | configs/r7_exp4_entropy_reg.yaml | 完成 |
| 诊断数据 | entropy_regularization.md 中记录 | 完成, 三个模型对比 |

---

# Part VI: 综合对比与推荐

## 全 Idea 对比矩阵

| 排名 | Idea | 类型 | 迭代速度 | 创新度 | 论文完整度 | 风险 | 依赖 |
|------|------|------|----------|--------|-----------|------|------|
| **T1** | **A: DAR-V** | TF + 可选训练 | ★★★★★ | ★★★★★ | ★★★★☆ | 中 | 任何模型 |
| **T1** | **B: LASA** | TF | ★★★★★ | ★★★★☆ | ★★★★★ | **低** | SVG2 代码 |
| **T1** | **D: DTAR** | 训练 | ★★★★☆ | ★★★★★ | ★★★★★ | 中低 | 我们的代码 / HiAR |
| 4 | F: Entropy-Guided | 训练 | ★★★★☆ | ★★★★☆ | ★★★★★ | 低 | SLA 代码 |
| 5 | E: SLA+HiAR Fusion | 训练 | ★★★☆☆ | ★★★☆☆ | ★★★★☆ | 中 | SLA + HiAR |
| 6 | G: SRD | 训练 | ★★★☆☆ | ★★★★☆ | ★★★★☆ | 中 | DMD pipeline |
| 7 | C: Semantic KV | TF | ★★★★☆ | ★★★★☆ | ★★★☆☆ | 中 | 长视频模型 |

## 推荐策略：三阶段验证

### Stage 1: Training-Free 快速验证 (Day 1-4)

**并行启动 Idea A + Idea B**，因为两者代码量都很小且完全独立：

| 工作 | Idea A (DAR-V) | Idea B (LASA) |
|------|----------------|---------------|
| Day 1 | 对 Wan2.1-1.3B/14B profiling | 三轴 profiling (entropy + OOD + SVG) |
| Day 2 | 实现 block-level EWR | 实现层自适应 sparsity 分配 |
| Day 3 | VBench 评估 | VBench + Pareto 图 |
| Day 4 | 分析结果, 决定下一步 | 分析结果, 决定下一步 |

### Stage 2: 根据结果选择主攻方向 (Day 5-10)

**情况 1: DAR-V TF 有效果** → 扩展为 DTAR (加入 HiAR 时间维度 + 可选训练版本)
**情况 2: LASA TF 有效果** → 深化为完整论文 (多模型验证 + Pareto 分析)
**情况 3: 都有效果** → 合并为一篇 (DAR-V 在深度维度改善质量, LASA 在层间改善效率)
**情况 4: TF 都不够** → 转入 Idea D (DTAR trainable) 或 Idea F (entropy-guided distillation)

### Stage 3: 论文撰写 (Day 11-14)

基于 Stage 2 的结果撰写论文。核心可视化资产：
- Layer-wise entropy heatmap (已有)
- Layer-wise effectiveness / sparsity / OOD sensitivity 3D map
- VBench 对比表
- Pareto frontier (质量 vs 速度)
- Attention 可视化 (before/after)

---

## 最终推荐

### 如果优先创新度和论文影响力 → **Idea A (DAR-V) → Idea D (DTAR)**

理由：
1. **"Attention Residuals for Video DiTs" 是全新的未被探索方向**
2. 直接由 Kimi 的高影响力论文延伸
3. 我们已有独特的 entropy 诊断数据作为动机
4. 空间-时间对称性叙事极强

### 如果优先稳定性和快速出结果 → **Idea B (LASA)**

理由：
1. Training-free，风险最低
2. 基于 SVG2 成熟代码
3. "不同层不同策略" 直觉清晰，可视化友好
4. Pareto 图是论文评审的 "必杀技"

### 如果两者都做 → **DAR-V (深度) + LASA (效率) 统一论文**

两者正交：DAR-V 改善**质量** (解决 lazy heads)，LASA 改善**效率** (层自适应稀疏)。统一叙事：**"通过 layer-level 诊断，在深度方向改善信息路由 (DAR-V)，在注意力计算中改善效率分配 (LASA)"**。

---

# 附录: 参考论文与开源工具索引

## Forcing 家族

| 论文 | 核心创新 | 训练 | arXiv |
|------|----------|------|-------|
| Deep Forcing | Phase-aligned sinks + attention KV 剪枝 | 否 | 2512.05081 |
| Rolling Forcing | 渐进噪声联合去噪 | 是 | 2509.25161 |
| Reward Forcing | EMA-Sink + Re-DMD | 是 | 2512.04678 |
| Relax Forcing | 结构化角色记忆 | 否 | 2603.21366 |
| Context Forcing | 长上下文 Teacher | 是 | 2602.06028 |
| Avatar Forcing | Causal diffusion + DPO | 是 | 2601.00664 |
| Omni-Forcing | 跨模态因果蒸馏 | 是 | 2603.11647 |
| PackForcing | 三级 KV-cache + 3D-conv | 可选 | 2603.25730 |

## Attention 效率

| 论文 | 加速比 | 训练 | 支持模型 | arXiv/Repo |
|------|--------|------|----------|-----------|
| SVG1 | 2.28-2.33x | 否 | CogVideoX, HunyuanVideo | 2502.01776 |
| SVG2 | 1.89-2.30x | 否 | **Wan2.1**, HunyuanVideo | 2505.18875 / github.com/svg-project/Sparse-VideoGen |
| SLA | 13.7x attn / 2.2x e2e | 微调 2K steps | **Wan2.1** | 2509.24006 / github.com/thu-ml/SLA |
| STA | 1.89-3.53x | 否/可选 | HunyuanVideo | 2502.04507 / github.com/hao-ai-lab/FastVideo |
| VSA | 6x attn | 是 | **Wan2.1/2.2** | 2505.13389 / github.com/hao-ai-lab/FastVideo |
| TurboDiffusion | **~199x** | 是 | **Wan2.1/2.2** | github.com/thu-ml/TurboDiffusion |
| NSA | 大幅 | 是 (原生) | LLMs | 2502.11089 |
| SiTo | 1.75-1.90x | 否 | DiTs | AAAI 2025 |

## 架构创新

| 论文 | 核心创新 | arXiv/Repo |
|------|----------|-----------|
| Attention Residuals (Kimi) | Softmax 替代固定残差 | 2603.15031 / github.com/MoonshotAI/Attention-Residuals |
| HiAR | 层级去噪 + pipeline parallel | 2603.08703 / github.com/Jacky-hate/HiAR |
| FreeLOC | 逐层 OOD 矫正 | 2603.25209 |
| Helios | 14B 实时, 训练时模拟 drift | 2603.04379 |

## 记忆与流式

| 论文 | 核心创新 | arXiv |
|------|----------|-------|
| REST | ID-Context Cache + 异步蒸馏 | 2512.11229 |
| StreamAvatar | 全身交互 avatar | 2512.22065 |
| EARTalking | E2E AR + Sink Frame Window | 2603.20307 |
| MemFLOW | 自适应流动记忆 | 2512.14699 |
| VMem | Surfel-indexed 3D 记忆 | 2506.18903 |
| LiveTalk | 改进 Self-Forcing 蒸馏 | 2512.23576 |
| Live Avatar | 14B 实时 45FPS + TPP | 2512.04677 |
| LongLive | 帧级 causal AR + Frame Sink | 2509.22622 |
