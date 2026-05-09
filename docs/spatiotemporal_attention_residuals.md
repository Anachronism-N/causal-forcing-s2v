# 空间-时间联合注意力残差：创新点构思与实验规划

## 1. 核心观察：AttnRes 与 HiAR 的对称性

### 1.1 两篇论文的对称结构

| 维度 | Kimi AttnRes (2603.15031) | HiAR (2603.08703) |
|------|---------------------------|-------------------|
| **跨越方向** | 空间/深度维 — 跨层 | 时间维 — 跨帧 block |
| **当前问题** | 固定残差累加 → 深层信号被稀释 → 高层"躺平" | 固定 clean context → 全误差传播 → 质量退化 |
| **解决方案** | softmax 注意力替代固定 1:1 累加 | matched-noise context 替代 clean context |
| **"越级关注"** | 第 l 层可直接关注第 l-5 层的原始输出 | 帧 B_n 在每个去噪步都关注 B_{n-1} |
| **核心本质** | **让深层获得对浅层的选择性访问能力** | **让后帧获得对前帧的多级信息流** |

### 1.2 我们的关键诊断发现

Phase 0 的 attention 诊断揭示的现象同时验证了两个问题：

1. **AttnRes 问题**：高层 heads 大面积躺平（~13.6% 坍缩，Layer 28 有 50% 坍缩）
   - 原因：PreNorm + 固定残差 → 浅层信号被逐层稀释 → 高层"看不到"有用信息 → 只能躺平
   - 验证：global avg entropy 仅 6.328，深层 heads 严重坍缩

2. **HiAR 问题**：clean context 的全误差传播
   - 原因：自回归生成中，前序帧的预测误差以系数 1 无衰减传播 → 高层学不到有效的时间关联
   - 验证：高层只有一个 head 分布注意力做全局锚定，其他 heads 与 prompt 无关

3. **耦合关系**：高层的躺平头恰恰因为无法建立有效的时间关联，而时间关联的缺失又加剧了高层的信号稀释

### 1.3 统一视角

两者的统一本质是：**信息在深度/时间维的传播被固定路径所约束，模型无法自适应地选择最优信息流路径。**

- AttnRes 解除了深度维的固定约束（1:1 累加 → softmax 加权）
- HiAR 解除了时间维的固定约束（clean context → matched-noise context）

两者结合，可以让信息在**深度×时间的 2D 网格**中自由流动。

---

## 2. 五个创新点构思

### 创新点 1：STAR — Spatiotemporal Attention Residuals（时空联合残差注意力）

**核心思想**：将 AttnRes 的"深度维越级关注"和 HiAR 的"时间维越级关注"统一为一个注意力机制。

**具体方案**：

在 CausalWanAttentionBlock 的残差连接处（当前是 `x = x + y`），替换为：

```
h_l^t = Σ_{j≤l, s≤t} α_{l,t}^{j,s} · h_j^s
```

其中：
- `h_l^t`：第 t 个帧 block 的第 l 层输出
- `α_{l,t}^{j,s}`：由 pseudo-query 计算的 softmax 权重
- 求和覆盖所有浅层 (j≤l) 和所有前序帧 (s≤t)

**实现要点**：
- 每层学习一个 **时空 pseudo-query** `w_l ∈ R^d`
- Keys = RMSNorm(历史层输出)，来自当前帧 + 历史帧的 KV cache
- 分两步计算：先做 depth-wise AttnRes（空间维），再做 temporal AttnRes（时间维）
- Block 版本：深度维按 6 层分组，时间维按 4 帧分组

**创新性**：首个在视频生成中同时做深度和时间维的注意力残差。

**与现有代码的关系**：
- 修改 `CausalWanAttentionBlock.forward()` 中的残差连接
- 利用现有的 KV cache 机制存储跨帧的层输出
- 与 `CausalInferencePipeline` 的帧循环结构兼容

---

### 创新点 2：Layer-Adaptive Context Noise（层自适应上下文噪声）

**核心思想**：HiAR 证明 t_c = t_{j+1} 对所有层最优。但这个结论在标准残差下成立。引入 AttnRes 后，不同层对 context noise 的敏感度不同，应该自适应调整。

**具体方案**：

```
t_c^{(l)} = t_{j+1} + γ · g(entropy_l)
```

其中：
- `entropy_l`：第 l 层的平均 attention entropy（Phase 0 已有诊断工具）
- `g(·)`：单调递减函数（高 entropy → 允许更 noisy context → 减少误差传播）
- `γ`：可学习或超参数缩放因子

**动机**：
- 高 entropy 层（信息丰富，如浅层）→ 可以从 noisy context 中提取有效信息 → t_c 更大 → 减少误差传播
- 低 entropy 层（躺平，如深层）→ 需要更 clean context → t_c 更小 → 补偿信息不足

**创新性**：HiAR 用统一的 t_c，没有考虑层间差异。结合诊断数据，层自适应噪声是自然推广。

**实验设计**：
1. 先用 Phase 0 诊断工具获取每层 entropy profile
2. 固定浅层 t_c = t_j（更 noisy），深层 t_c = t_{j+1}（标准 HiAR）
3. 对比统一 t_c vs 层自适应 t_c 的 20s 视频质量

---

### 创新点 3：Residual-Aware Entropy Regularization（残差感知的熵正则化）

**核心思想**：当前 Entropy Reg 对所有层施加统一 λ。引入 AttnRes 后，深层信号不再被稀释，entropy reg 的压力应该根据 AttnRes 的 attention weights 动态调整。

**具体方案**：

```
L_entropy = -Σ_l w_l · mean_entropy_l

w_l = λ_base · Σ_{k>l} α_{k,l}   # 被后续层关注越多，entropy 权重越大
```

其中 `α_{k,l}` 是 AttnRes 中第 k 层对第 l 层的 attention weight。

**动机**：
- 如果某层被后续层高度关注（高 α），说明它是"关键信息源"→ 需要保持多样性
- 如果某层很少被关注（低 α），它是"躺平层"→ entropy reg 效果也有限

**创新性**：Entropy reg + AttnRes 的联合设计，而非简单叠加。当前的 entropy reg 是"盲目的"——不知道哪些层对全局更重要。

---

### 创新点 4：Causal Hierarchical Denoising with Depth-Wise Residuals（因果层级去噪 + 深度残差）

**核心思想**：将 HiAR 的 step-first 层级去噪与 AttnRes 的深度注意力结合，创造新的 AR 视频生成范式。

**具体方案**：

```
2D Skip Connection Grid:

          Block 1      Block 2      Block 3      Block 4      Block 5
Step 4:   L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀
Step 3:   L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀
Step 2:   L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀
Step 1:   L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀    L₁...L₃₀
```

每个位置的信号可以沿深度维（AttnRes）和去噪步维（HiAR）双向"越级"获取信息。

**实现要点**：
1. 训练时采用 HiAR 的 step-first 策略：每个去噪步横扫所有帧 block
2. 在每个 block 的 transformer 中，用 AttnRes 替换固定残差
3. AttnRes 的 pseudo-query 不仅关注当前帧的前层输出，还关注历史帧在当前去噪步的层输出

**创新性**：最雄心勃勃的方案——在空间和时间两个维度同时引入可学习的越级连接。本质上是说：视频生成中的信息流不应该被固定残差和固定去噪顺序所约束，而应该让模型自己学习最优的信息流路径。

**挑战**：
- 需要修改训练管线（从 block-first 改为 step-first）
- 显存开销增加（需存储跨帧的层输出）
- 与现有 DMD 训练框架的兼容性

---

### 创新点 5：Block-AttnRes for Video（视频的 Block 级注意力残差）

**核心思想**：Kimi Block AttnRes 把层分组，组内标准残差、组间注意力残差。视频生成天然有帧 block 分组结构，可以映射为三种 Block AttnRes 方案。

**方案 A — 深度维 Block（最接近 Kimi 原始设计）**：

30 层分为 5 个 depth block（每 block 6 层）：
- 组内：标准残差 `x = x + y`
- 组间：AttnRes，pseudo-query 关注之前 block 的聚合输出

```
Depth Block 1 (L1-L6):  标准残差 → 输出 b₁
Depth Block 2 (L7-L12): 标准残差 → AttnRes(b₁) → 输出 b₂
Depth Block 3 (L13-L18): 标准残差 → AttnRes(b₁,b₂) → 输出 b₃
Depth Block 4 (L19-L24): 标准残差 → AttnRes(b₁,b₂,b₃) → 输出 b₄
Depth Block 5 (L25-L30): 标准残差 → AttnRes(b₁,b₂,b₃,b₄) → 输出 b₅
```

**方案 B — 时间维 Block（视频特有）**：

5 个 temporal block（每 block 4 帧 + 1 独立帧）：
- 每个 temporal block 的同层输出作为 AttnRes 的 KV
- 当前帧的第 l 层可以直接"检索"之前帧的第 l 层输出

```
Temporal Block 1 (F1):     标准残差
Temporal Block 2 (F2-F5):  同层 AttnRes(参考 Block 1 的层输出)
Temporal Block 3 (F6-F9):  同层 AttnRes(参考 Block 1,2 的层输出)
...
```

**方案 C — 2D Block（最完整）**：

深度 5 block × 时间 5 block = 25 个 (6层, 4帧) 组合：
- 深度维 block 间做 AttnRes
- 时间维 block 间做 AttnRes
- 两个维度独立或联合计算 attention weights

**创新性**：Kimi AttnRes 只在 NLP 的深度维做 block。视频生成的时空结构天然提供了第二个维度。

**实现复杂度**：A < B < C，方案 A 最容易实现和验证。

---

## 3. 创新点优先级

| 优先级 | 创新点 | 核心贡献 | 实现难度 | 论文价值 |
|--------|--------|----------|----------|----------|
| ★★★ | 1. STAR — 时空联合残差注意力 | 统一 AttnRes + HiAR | 中 | 高 |
| ★★★ | 4. 因果层级去噪 + AttnRes | 2D skip connection grid | 高 | 最高 |
| ★★☆ | 5. Block-AttnRes for Video | 视频的时空 Block 结构 | 低 | 中高 |
| ★★☆ | 2. Layer-Adaptive Context Noise | 层自适应 HiAR | 中 | 中高 |
| ★☆☆ | 3. Residual-Aware Entropy Reg | Entropy reg + AttnRes 联合 | 低 | 中 |

**建议路径**：从**创新点 5 方案 A**（深度维 Block AttnRes）起步 → 验证有效后升级到**创新点 1**（STAR 时空联合版）→ 最终实现**创新点 4**（完整的因果层级去噪范式）。

---

## 4. 20 秒视频生成对比实验设计

### 4.1 实验目的

验证 AttnRes 和 HiAR 两个方向在**长视频生成**场景下的差异和互补性，为后续创新点提供实验依据。

### 4.2 对比维度

| 维度 | Baseline (当前) | +AttnRes | +HiAR | +AttnRes+HiAR |
|------|-----------------|----------|-------|---------------|
| 残差连接 | 固定 1:1 累加 | Block AttnRes | 固定 1:1 | Block AttnRes |
| Context noise | t_c = 0 (clean) | t_c = 0 | t_c = t_{j+1} | t_c = t_{j+1} |
| 去噪顺序 | Block-first | Block-first | Step-first | Step-first |
| KV Cache 管理 | 线性追加/滑动窗口 | 同左 | 滑动窗口 + fused forward | 同左 |

### 4.3 实验配置

**模型**：Stage3 Causal (1.3B, 30 层, 12 heads, dim=1536)

**视频规格**：
- 时长：20 秒 @ 16fps = 320 像素帧 → ~80 latent 帧
- 帧结构：1 + 4×N blocks，N ≈ 20
- 分辨率：480P (60×104 latent)
- 去噪步：4 步 [1000, 750, 500, 250]

**测试数据**：`/apdcephfs/wx_feature/home/cedricnie/data/lmdb_1219` 或 `test_model_perf`

**评估指标**：

| 指标 | 类型 | 工具 | 说明 |
|------|------|------|------|
| VBench Total | 自动 | VBench | 综合质量 |
| VBench Dynamic | 自动 | VBench | 运动多样性 |
| Drift Score | 自动 | HiAR 方法 | 20s 视频的帧间漂移 |
| Attention Entropy | 自动 | Phase 0 工具 | 长视频下 heads 的 entropy 分布 |
| 人工质量评价 | 人工 | — | ID 保持、运动自然度、颜色一致性 |

### 4.4 四组实验

#### 实验 A：Baseline — 标准因果自回归

```bash
# 当前的 block-first + clean context
python inference.py \
  --config_path configs/r7_exp4_no_ema.yaml \
  --checkpoint_path <baseline_ckpt>/model.pt \
  --data_path <data> --output_folder outputs/exp_A_baseline \
  --i2v --num_output_frames 81
```

- 去噪顺序：Block-first（先完整去噪 Block 1，再 Block 2...）
- Context：t_c = 0（clean frames）
- 残差：固定 1:1 累加
- 预期问题：长视频漂移严重、运动僵化

#### 实验 B：+AttnRes — 深度维越级关注

```bash
# 在 Baseline 基础上加入 Block AttnRes (方案 A: 深度维 5-block)
python inference.py \
  --config_path configs/r7_exp4_no_ema.yaml \
  --checkpoint_path <attnres_ckpt>/model.pt \
  --data_path <data> --output_folder outputs/exp_B_attnres \
  --i2v --num_output_frames 81
```

- 去噪顺序：Block-first（同 Baseline）
- Context：t_c = 0（同 Baseline）
- 残差：Block AttnRes（5 个 depth block，组间 softmax 加权）
- 预期效果：深层 heads 不再躺平，但时间维的误差传播仍然存在
- 需要训练：需要用 AttnRes 替换固定残差后重新训练

#### 实验 C：+HiAR — 时间维越级关注

```bash
# HiAR 的 step-first + matched-noise context
python inference_hiar.py \
  --config_path configs/r7_exp4_no_ema.yaml \
  --checkpoint_path <hiar_ckpt>/model.pt \
  --data_path <data> --output_folder outputs/exp_C_hiar \
  --i2v --num_output_frames 81
```

- 去噪顺序：Step-first（每个去噪步横扫所有 block）
- Context：t_c = t_{j+1}（matched-noise）
- 残差：固定 1:1 累加（同 Baseline）
- 预期效果：时间维误差衰减，但深层 heads 仍然躺平
- 需要训练：需要修改训练管线为 step-first + forward-KL regularizer

#### 实验 D：+AttnRes+HiAR — 时空联合（STAR 的初步验证）

```bash
# 同时启用 AttnRes + HiAR
python inference_star.py \
  --config_path configs/star.yaml \
  --checkpoint_path <star_ckpt>/model.pt \
  --data_path <data> --output_folder outputs/exp_D_star \
  --i2v --num_output_frames 81
```

- 去噪顺序：Step-first（HiAR）
- Context：t_c = t_{j+1}（HiAR）
- 残差：Block AttnRes（AttnRes）
- 预期效果：两个维度同时优化，互补增强
- 需要训练：同时修改训练管线的去噪顺序和残差连接

### 4.5 对比分析重点

| 对比 | 关注问题 |
|------|----------|
| A vs B | AttnRes 是否解决高层躺平？深层 heads entropy 是否上升？ |
| A vs C | HiAR 是否减少时间维漂移？Drift score 是否下降？ |
| B vs D | 在 AttnRes 基础上加 HiAR，是否有额外增益？ |
| C vs D | 在 HiAR 基础上加 AttnRes，深层 heads 是否进一步改善？ |
| A vs D | 联合方案的总体提升有多大？ |

### 4.6 诊断辅助实验

在每组推理中，同时运行 Phase 0 的 attention 诊断，收集：
- 每层每 head 的 entropy 分布
- Lazy head 比例
- 帧间 temporal attention 衰减曲线
- 跨层 residual attention weights（如果启用 AttnRes）

这些诊断数据将直接揭示 AttnRes 和 HiAR 各自解决了什么问题，以及它们的互补性。

---

## 5. 与现有代码的关系

### 5.1 需要修改的核心位置

| 文件 | 当前实现 | AttnRes 修改 | HiAR 修改 |
|------|----------|-------------|-----------|
| `CausalWanAttentionBlock.forward()` | `x = x + y`（固定残差） | 替换为 AttnRes | 不变 |
| `CausalInferencePipeline.inference()` | Block-first 去噪循环 | 不变 | 改为 Step-first |
| `SelfForcingTrainingPipeline` | Block-first 训练循环 | 不变 | 改为 Step-first + forward-KL |
| `CausalWanSelfAttention.forward()` | 标准注意力 | 不变 | fused forward（context + denoise） |

### 5.2 可复用的现有基础设施

| 组件 | 用途 |
|------|------|
| `wan/modules/attention_utils.py` | Entropy 诊断（Phase 0 工具） |
| `wan/modules/attention_residuals.py` | TF-1 的跨层聚合思路可参考 |
| `scripts/attention_analysis.py` | 长视频的 attention 诊断脚本 |
| `pipeline/causal_inference.py` | KV cache 管理、帧循环结构 |
| `docs/longvideo_exp.md` | 12 个 long-video training-free 实验的完整记录 |
| `references/` 目录 | DeepForcing、FreeLOC 等参考实现 |

### 5.3 实施建议

1. **先做 Training-Free 验证**：先用推理时的 AttnRes（TF-1 已实现但效果有限）和 HiAR 的 matched-noise context 做推理对比，不训练
2. **验证后训练**：如果 training-free 验证显示有潜力，再修改训练代码
3. **渐进式集成**：先单独验证 AttnRes（创新点 5A）和 HiAR，再组合（创新点 1）
