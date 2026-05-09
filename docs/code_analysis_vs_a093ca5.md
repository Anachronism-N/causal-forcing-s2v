# Causal-Forcing I2V 代码分析：当前版本 vs a093ca5（成功训练版本）

## 1. 背景

- **成功训练**：在参考代码库 `/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing/` 的 commit `a093ca5` 上，使用 `ar_diffusion_tf_framewise_i2v.yaml` 训练出了质量较好的 Stage 1 模型，输出在 `outputs/stage1_i2v/`
- **当前代码**：`/mnt/wx_feature/home/cedricnie/develop/causal-forcing-it2v/`，从 `a093ca5` 分支出来后增加了大量功能
- **问题**：当前代码训练出的模型效果不如 a093ca5 版本

---

## 2. 成功训练的确切配置（commit a093ca5）

```yaml
# configs/ar_diffusion_tf_framewise_i2v.yaml @ a093ca5
num_frame_per_block: 3          # 3×7 block 结构
teacher_forcing: true           # TF 模式
data_path: lmdb_1219            # ~20K 样本，含真实视频
# independent_first_frame: 不存在此字段，默认 false
# i2v: true
# causal: true
```

关键默认值（从 `default_config.yaml`）：
- `independent_first_frame: false`
- `i2v: false`（被 config 覆盖为 true）

**因此成功训练的完整配置是：3×7 TF + `independent_first_frame=false` + lmdb_1219**

---

## 3. 配置差异对比表

| 参数 | a093ca5 成功训练 | 当前 3×7 DF | 当前 1+4×5 DF |
|---|---|---|---|
| `num_frame_per_block` | **3** | 3 | 4 |
| `independent_first_frame` | **false** | false | **true** |
| `teacher_forcing` | **true** | **false** | **false** |
| `data_path` | **lmdb_1219** | lmdb_1219 | lmdb_1219 |
| mask 函数 | `_prepare_teacher_forcing_mask` | `_prepare_blockwise_causal_attn_mask` | `_prepare_blockwise_causal_attn_mask_i2v` |

---

## 4. `independent_first_frame` 与 `initial_latent` 行为详解

### 4.1 参数传递链

```
trainer/diffusion.py:215  →  image_latent = clean_latent[:, 0:1]
trainer/diffusion.py:265  →  generator_loss(..., initial_latent=image_latent)
```

**`initial_latent` 在 I2V 时始终被传入**（不管其他配置如何）。

### 4.2 四种训练组合

#### (A) 3×7 TF, `independent_first_frame=false`（a093ca5 成功训练路径）

| 组件 | 行为 | 代码位置 |
|---|---|---|
| timestep 保护 | ❌ 无 — `if initial_latent and self.independent_first_frame` 为 False | `diffusion.py:98` |
| frame 0 替换 | ❌ 无 | `diffusion.py:109` |
| clean_x | ✅ 传入 `clean_latent_aug`（全部 21 帧） | `diffusion.py:143` |
| mask | `_prepare_teacher_forcing_mask` | `causal_model.py:1049-1054` |
| model 内部 | `x = cat([clean_x, noisy_x])`，输出取后半 | `causal_model.py:1123, 1157-1158` |
| loss | 所有 21 帧参与，`loss.mean()` | `diffusion.py:158` |
| **frame 0 被加噪** | ✅ 是 — 和其他帧一样加噪训练 | |
| **initial_latent 作用** | 无直接作用 — I2V 条件仅通过 `y` + `clip_fea` 注入 | |

#### (B) 1+4×5 TF, `independent_first_frame=true`（参考代码 NotImplementedError）

| 组件 | 行为 | 代码位置 |
|---|---|---|
| timestep 保护 | ✅ `timestep[:, 0] = 0` | `diffusion.py:98-99` |
| frame 0 替换 | ✅ `noisy_latents[:, 0] = initial_latent` | `diffusion.py:109-110` |
| clean_x | ✅ 传入，frame 0 也被 initial_latent 替换 | `diffusion.py:131-132` |
| mask | `_prepare_teacher_forcing_mask_i2v` | `causal_model.py:1043-1048` |
| loss | frame 0 被 mask 排除 | `diffusion.py:153-156` |
| **参考代码** | `raise NotImplementedError()` ！ | ref `causal_model.py:908` |

#### (C) 3×7 DF, `independent_first_frame=false`

| 组件 | 行为 | 代码位置 |
|---|---|---|
| timestep 保护 | ❌ 无 | `diffusion.py:98` |
| frame 0 替换 | ❌ 无 | `diffusion.py:109` |
| clean_x | ❌ `None`（DF 模式） | `diffusion.py:143` |
| mask | `_prepare_blockwise_causal_attn_mask` | `causal_model.py:1063-1069` |
| model 内部 | 单序列，无 doubled sequence | `causal_model.py:1109 skip, 1157 skip` |
| loss | 所有 21 帧参与 | `diffusion.py:158` |
| **frame 0 被加噪** | ✅ 是 | |
| **initial_latent 作用** | 无直接作用 | |

#### (D) 1+4×5 DF, `independent_first_frame=true`（参考代码使用的路径）

| 组件 | 行为 | 代码位置 |
|---|---|---|
| timestep 保护 | ✅ `timestep[:, 0] = 0` | `diffusion.py:98-99` |
| frame 0 替换 | ✅ `noisy_latents[:, 0] = initial_latent` | `diffusion.py:109-110` |
| clean_x | ❌ `None`（DF 模式） | `diffusion.py:143` |
| mask | `_prepare_blockwise_causal_attn_mask_i2v` | `causal_model.py:1056-1062` |
| loss | frame 0 被 mask 排除 | `diffusion.py:153-156` |

---

## 5. I2V 条件（`y` / `clip_fea`）注入方式

### 5.1 训练时（`_forward_train`）

```python
# causal_model.py:1071-1072
if y is not None:
    x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]
    # x shape: [C_in + C_y, F, H, W] = [16 + 20, F, H, W] = [36, F, H, W]
```

`y` 是 `[mask(4ch), image_latent(16ch)]` = 20 channel，与 x(16ch) 沿 channel 维拼接后一起进入 patch_embedding（`in_dim=36`）。

**TF 时 clean_x 也拼 y**：
```python
# causal_model.py:1112-1113
if clean_x is not None and y is not None:
    clean_x = [torch.cat([u, v], dim=0) for u, v in zip(clean_x, y)]
```

### 5.2 推理时（`_forward_inference`）

```python
# causal_model.py:895-914
# y 根据 current_frame_idx 切片后与 x 拼接
y_sliced = y[:, current_frame_idx:current_frame_idx + num_frames_x]
x = [torch.cat([u, v], dim=0) for u, v in zip(x, y_sliced)]
```

**关键差异**：推理时 y 是完整序列（所有帧），每次 forward 只取与当前 block 对应的帧切片。

### 5.3 `y` 的构造（训练 vs 推理）

| | 训练时 (`trainer/diffusion.py:246`) | 推理时 (`inference.py:196-229`) |
|---|---|---|
| 构造方式 | `encode_i2v_conditions()` | 手动构造（相同逻辑） |
| 来源 | 从 clean_latent 首帧解码 → CLIP + VAE | 从输入图像 → CLIP + VAE |
| mask | `[1, 0, 0, ..., 0]`（首帧 mask=1） | 同上 |
| 帧数 | `num_latent_frames = image_or_video_shape[1]` = 21 | `num_noise_frames + 1` |

---

## 6. KV Cache 推理路径分析

### 6.1 KV Cache 架构

```
pipeline.inference()
  → _initialize_kv_cache()  # 为每层分配 [B, kv_cache_size, num_heads, head_dim]
  → Step 2: 缓存 initial_latent (t=0)
  → Step 3: 逐 block 去噪循环
       每个 timestep:
         generator(_forward_inference)
           每层 attention:
             → 计算 Q, K, V
             → K, V 写入 kv_cache
             → Q attend to cache 中的 K, V
       block 完成后:
         generator(latents, t=0)  # 更新 KV cache 为 clean 版本
```

### 6.2 当前代码 vs 参考代码的 KV Cache 差异

| 方面 | 参考代码 (a093ca5) | 当前代码 | 影响 |
|---|---|---|---|
| `num_transformer_blocks` | 硬编码 `30` | `self.generator.model.num_layers`（动态） | 1.3B = 30，无影响 |
| KV cache shape | `[B, size, 12, 128]`（硬编码） | `[B, size, num_heads, head_dim]`（动态） | 1.3B = 12 heads, 128 dim，无影响 |
| attention window | `self.max_attention_size` (固定) | `effective_max_attn`（支持 adaptive） | 默认 `_adaptive_local_attn_size=None` → 回退到 `self.local_attn_size`，等价 |
| y 切片越界保护 | 无 — 直接 `y[:, idx:idx+n]` | 有 — `min()` + 零填充 | 防御性改进，正常情况不触发 |

**结论：KV Cache 逻辑在正常 I2V 推理场景下与参考代码等价，无功能性差异。**

### 6.3 KV Cache 中 `y` 的处理

推理时 `y` 每次被切片后与 `x` 拼接，形成 36-channel 输入进入 patch_embedding。由于 `y` 和 `x` 拼接后**一起**被 patch_embedding 编码为 tokens，这些 tokens 包含了 I2V 条件信息，并被正常写入 KV cache。

**重要**：首帧的 KV cache entry 中已经包含了 `y` 信息（mask=1 + image_latent），后续帧的 entry 中 `y` 的 mask 全为 0。这意味着模型通过 attention 到首帧的 KV cache 来获取图像条件信息。

---

## 7. 推理代码潜在问题

### 7.1 DynamicSwapInstaller（⚠️ 可能影响质量）

```python
# 当前 inference.py:97
DynamicSwapInstaller.install_model(pipeline.generator, device=gpu)

# 参考 inference.py:99
pipeline.generator.to(device=gpu)  # 全量放 GPU
```

**问题**：DynamicSwapInstaller 是为 14B 设计的内存优化。1.3B 模型仅 ~2.6GB，94GB 显存完全够用。动态换入换出可能在 bf16 精度下引入微小数值误差累积。

**建议**：1.3B 推理时改用 `pipeline.generator.to(device=gpu)`。

### 7.2 训练路径差异不影响推理

推理管线只调用 `_forward_inference`，不涉及 mask 选择逻辑（`_forward_train` 专属）。推理时：
- 不使用 `clean_x`
- 不使用 `block_mask`（flex_attention）
- 完全依赖 KV cache + causal RoPE

因此 TF/DF 的 mask 差异**不影响推理**，只影响训练。

---

## 8. 训练代码差异可能引起的问题

### 8.1 `model/base.py` 的 `noise_shape` 改动（⚠️ 潜在 Bug）

```python
# 参考代码 (a093ca5):
if self.args.i2v and self.args.independent_first_frame:
    noise_shape = [B, F-1, ...]

# 当前代码:
if self.args.i2v:  # 去掉了 independent_first_frame 守卫
    noise_shape = [B, F-1, ...]
```

**影响**：这只影响 Stage 2/3（ODE/DMD/CD），不影响 Stage 1（Stage 1 的 `model/diffusion.py` 有自己的噪声生成逻辑，不走 `base.py` 的这个路径）。

但对于 **3×7 DF (Stage 2/3)**，如果 `independent_first_frame=false`，当前代码仍然会减去 1 帧作为噪声，这可能导致帧对齐错误。

### 8.2 训练时 `y` 与 `x` 的帧数对齐

训练时 `y` 和 `x` 帧数一致（都是 21 帧），直接 `torch.cat` 沿 channel 维拼接，无越界问题。

### 8.3 TF 模式下 `clean_x` 与 `y` 的双重拼接

```python
# _forward_train:
x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]           # x: [36, F, H, W]
clean_x = [torch.cat([u, v], dim=0) for u, v in zip(clean_x, y)]  # clean_x: [36, F, H, W]
# 然后: x = cat([clean_x, x], dim=1)  # token 维度拼接
```

这意味着 TF 模式下 **`y` 被拼接了两次**（一次在 clean half，一次在 noisy half），进入 patch_embedding 后 clean half 和 noisy half 的 I2V 条件信息一致。这是正确的设计。

---

## 9. 总结：为什么当前训练效果不如 a093ca5

| 因素 | 严重程度 | 说明 |
|---|---|---|
| **TF → DF 切换** | 🔴 高 | DF 收敛更慢，500 step 可能远不够。a093ca5 用 TF 在同样步数内效果更好 |
| **DynamicSwapInstaller 推理** | 🟡 中 | 可能引入精度损失，建议 1.3B 直接放 GPU |
| **数据集** | 🟡 中 | 已改为 lmdb_1219，但之前用 lmdb_wan21_t2v 的实验受影响 |
| **步数不足** | 🟡 中 | a093ca5 训了 1000-6000 步，当前只 500 步 |
| **独立首帧机制** | 🟢 低 | 1+4×5 DF 是参考代码验证过的路径，但需要更多步数收敛 |

### 建议

1. **精确复现 a093ca5 效果**：使用 3×7 TF + lmdb_1219 + `independent_first_frame=false`，训练至少 1000 步
2. **推理修复**：1.3B 模型禁用 DynamicSwapInstaller
3. **DF 实验**：DF 需要更长训练（预计 2000-3000 步以上才能达到 TF 500 步的效果）
4. **A/B 对比建议**：
   - 3×7 TF 1000 步 vs 3×7 DF 3000 步
   - 确认 DF 的最终上限是否超过 TF

---

## 10. 代码支持矩阵

| 配置 | 训练 `_forward_train` | 推理 `_forward_inference` | 状态 |
|---|---|---|---|
| 3×7 TF (`indep=false`) | ✅ `_prepare_teacher_forcing_mask` | ✅ KV cache | **a093ca5 验证通过** |
| 3×7 DF (`indep=false`) | ✅ `_prepare_blockwise_causal_attn_mask` | ✅ KV cache | 代码正确，未充分验证效果 |
| 1+4×5 TF (`indep=true`) | ✅ `_prepare_teacher_forcing_mask_i2v` | ✅ KV cache | **我们自己实现，参考代码 NotImplemented** |
| 1+4×5 DF (`indep=true`) | ✅ `_prepare_blockwise_causal_attn_mask_i2v` | ✅ KV cache | **参考代码验证通过** |
