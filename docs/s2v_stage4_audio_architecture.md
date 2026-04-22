# Stage 4: Audio-Driven Causal Forcing - 音频注入架构文档

## 概述

Stage 4 使用 DMD (Distribution Matching Distillation) 将 InfiniteTalk（14B, 非因果, 有音频能力）的知识蒸馏到 CausalWanModel（1.3B/14B, 因果）学生模型中，使其获得音频驱动的视频生成能力。

## 1. 三个模型角色

### 1.1 教师模型 (real_score) — InfiniteTalk 14B

- **架构**: `MultiTalkWanModel` (基于 Wan2.1-I2V-14B)
- **参数**: dim=5120, num_heads=40, num_layers=40
- **音频模块**: 
  - `AudioProjModel`: 滑动窗口投影 (seq_len=5, seq_len_vf=8, output_dim=768, context_tokens=32)
  - `SingleStreamMutiAttention`: 每个 block 一个，支持多人 RoPE 空间路由
  - `norm_x = WanLayerNorm(5120)`
- **训练状态**: 全部冻结 (`requires_grad=False`)
- **加载方式**: `InfiniteTalkWrapper` → Wan2.1-I2V-14B base shards + InfiniteTalk delta weights (`strict=False`)

### 1.2 Critic (fake_score)

#### 模式 A: Wan2.1-Fun-1.3B-InP（默认, `use_teacher_as_critic=false`）
- **架构**: 标准 WanModel 1.3B (dim=1536, 非因果)
- **音频模块**: 无
- **训练状态**: 全部可训练 (`requires_grad=True`)

#### 模式 B: InfiniteTalk 14B（`use_teacher_as_critic=true`）
- **架构**: 与教师相同的 `MultiTalkWanModel`
- **音频模块**: 与教师相同
- **训练状态**: 基础视觉权重冻结，**只训练** `audio_cross_attn` + `audio_proj` + `norm_x`
- **加载方式**: 与教师相同

### 1.3 学生模型 (generator) — CausalWanModel_S2V

- **架构**: `CausalWanModel` (基于 Wan2.1-Fun-1.3B-InP 或 14B)
- **当前参数 (1.3B)**: dim=1536, num_heads=12, num_layers=30
- **音频模块**:
  - `AudioProjModel`: 与 InfiniteTalk 完全相同的架构 (维度与主模型 dim 无关)
  - `AudioCrossAttention`: 简化版交叉注意力 (无 RoPE, 无多人路由)
  - `norm_x = WanLayerNorm(dim)`
- **训练状态**: 全部可训练 (`requires_grad=True`)
- **加载方式**: `CausalWanModel_S2V(**model_init_kwargs)` + Stage 3 checkpoint (`strict=False`, 音频模块缺失)

## 2. 音频注入流程详解

### 2.1 音频数据预处理 (Dataset)

```
原始 WAV 音频
  → Wav2Vec2 (chinese-wav2vec2-base, 冻结)
    → hidden_states[1:] = 12 层 encoder 输出
    → linear_interpolation 到 seq_len = 1 + 4*(N_t-1) = 81 帧
  → audio_emb: [T_audio=81, 12, 768]
```

**文件**: `utils/dataset_s2v.py` → `TextVideoAudioPairDataset.__getitem__()`

### 2.2 教师模型音频注入

```
audio_emb_raw: [B, 81, 12, 768]
│
├─ trainer._convert_audio_to_infinitetalk_format()
│   ├─ pad(时间维前后各2帧零) → [B, 85, 12, 768]
│   ├─ unfold(size=5, step=1) → [B, 81, 12, 768, 5]
│   └─ permute → audio_emb_it: [B, 81, 5, 12, 768]  (5D 滑动窗口)
│
├─ conditional_dict["audio_emb_it"] = audio_emb_it
│
└─ InfiniteTalkWrapper.forward()
    ├─ audio = audio_emb_it[:1]  → [1, 81, 5, 12, 768]
    │
    └─ MultiTalkWanModel.forward() 内部处理:
        ├─ 拆分: first_frame [1,1,5,12,768] + latter [1,80,5,12,768]
        ├─ 按 vae_scale=4 分组: [1, 20, 4, 5, 12, 768]
        ├─ middle_index=2 子采样:
        │   ├─ first_sub (每组第1子帧): 窗口[:3]  → [1,20,3,12,768]
        │   ├─ middle_sub (每组第2-3子帧): 窗口[2:3] → [1,20,2,12,768]
        │   └─ last_sub (每组第4子帧): 窗口[2:]  → [1,20,3,12,768]
        │   └─ 拼接: 3+2+3=8 → [1,20,8,12,768] (seq_len_vf=8)
        │
        ├─ AudioProjModel([1,1,5,12,768], [1,20,8,12,768])
        │   ├─ proj1: flatten(5*12*768=46080) → Linear(46080, 512) → ReLU
        │   ├─ proj1_vf: flatten(8*12*768=73728) → Linear(73728, 512) → ReLU
        │   ├─ 拼接首帧+后续帧: [1, 21, 512]
        │   ├─ proj2: Linear(512, 512) → ReLU
        │   ├─ proj3: Linear(512, 32*768=24576) → reshape [1, 21, 32, 768]
        │   └─ LayerNorm → audio_embedding: [1, 21, 32, 768]
        │
        ├─ human_num = len(audio_embedding) = 1
        │
        └─ 每个 WanAttentionBlock:
            ├─ self-attn (生成 x_ref_attn_map)
            ├─ text cross-attn
            ├─ SingleStreamMutiAttention(norm_x(x), audio_embedding, shape, x_ref_attn_map, human_num=1)
            │   └─ human_num==1 → 走 SingleStreamAttention 简单路径 (无 RoPE):
            │       Q = q_linear(x)          # [B*N_t, S, 5120]
            │       KV = kv_linear(audio)     # [B*N_t, 32, 5120*2]
            │       SDPA(Q, K, V)
            │       proj(output)
            └─ FFN
```

**文件**: `trainer/distillation_s2v.py:350-390`, `utils/infinitetalk_wrapper.py:146-176`, `infinitetalk/multitalk_model.py:654-668`

### 2.3 学生模型音频注入

```
audio_emb_raw: [B, 81, 12, 768]
│
├─ conditional_dict["audio_emb_raw"] = audio_emb_raw
│
└─ WanDiffusionWrapper.forward()
    ├─ _project_audio(audio_emb_raw)
    │   ├─ _build_audio_windows(audio_emb_raw, audio_window=5) [no_grad]
    │   │   ├─ first_frame: [B, 1, 12, 768]
    │   │   │   → 构造 [B, 1, 5, 12, 768] (middle_index=2 处填入, 其余零)
    │   │   └─ latter: [B, 80, 12, 768]
    │   │       → reshape [B, 20, 4, 12, 768]
    │   │       → 构造 [B, 20, 8, 12, 768] (中间放4帧, 前后从相邻latent帧借用)
    │   │
    │   └─ AudioProjModel([B,1,5,12,768], [B,20,8,12,768])
    │       └─ audio_emb: [B, 21, 32, 768]  (与教师相同的架构)
    │
    ├─ i2v_kwargs["audio_emb"] = audio_emb
    │
    └─ CausalWanModel_S2V.forward()
        ├─ 训练时 (_forward_train): 如果 TF 模式, audio_embedding cat 复制一份
        ├─ 推理时 (_forward_inference): 根据 current_start 切片当前帧的音频
        │
        └─ 每个 CausalWanAttentionBlock:
            ├─ self-attn (因果 flex_attention + KV-cache)
            ├─ text cross-attn
            ├─ AudioCrossAttention(norm_x(x), audio_embedding, num_frames)
            │   ├─ x 按帧拆分: [B, N_t*S, C] → [B*N_t, S, C]
            │   ├─ audio 按帧拆分: [B, N_t, 32, 768] → [B*N_t, 32, 768]
            │   ├─ Q = q_linear(x)          # [B*N_t, S, dim]
            │   ├─ KV = kv_linear(audio)     # [B*N_t, 32, dim*2]
            │   ├─ SDPA(Q, K, V)
            │   └─ proj(output)
            │   └─ 重新拼接: [B*N_t, S, C] → [B, N_t*S, C]
            └─ FFN
```

**文件**: `utils/wan_wrapper.py:215-269, 382-388`, `wan/modules/causal_model_s2v.py:285-409, 1030-1076`

### 2.4 Critic 音频注入

#### 模式 A (Wan-1.3B-InP): 无音频，`conditional_dict` 中的音频字段被忽略

#### 模式 B (`use_teacher_as_critic=true`): 与教师相同的 InfiniteTalk 音频注入流程

## 3. AudioProjModel 与 AudioCrossAttention 详解

### 3.1 AudioProjModel

**架构来源**: 直接从 InfiniteTalk 移植，代码在 `wan/modules/audio_proj.py`

**参数 (与主模型 dim 无关)**:
```
seq_len = 5            # 首帧音频窗口大小
seq_len_vf = 8         # 后续帧音频窗口大小 (audio_window + vae_scale - 1)
blocks = 12            # wav2vec2 encoder 层数
channels = 768         # wav2vec2 hidden size
intermediate_dim = 512 # 中间层维度
output_dim = 768       # 输出维度 (cross-attention 的 KV 维度)
context_tokens = 32    # 每帧生成的 cross-attention token 数
```

**网络结构**:
```
首帧:  flatten(5*12*768) → proj1(46080→512) → ReLU
后续帧: flatten(8*12*768) → proj1_vf(73728→512) → ReLU
拼接 → proj2(512→512) → ReLU → proj3(512→24576) → reshape(32, 768) → LayerNorm
```

**与 InfiniteTalk 的 AudioProjModel 完全一致** — 所有维度、激活函数、LayerNorm 配置均相同。
**权重可以直接从 InfiniteTalk checkpoint 迁移**，无需任何转换。

### 3.2 AudioCrossAttention (学生侧)

**代码文件**: `wan/modules/audio_attention.py`

**参数 (与主模型 dim 相关)**:
```
dim = 1536 (1.3B) 或 5120 (14B)     # Q 和输出维度
encoder_hidden_states_dim = 768       # KV 维度 (AudioProjModel 的 output_dim)
num_heads = 12 (1.3B) 或 40 (14B)
head_dim = 128                        # dim / num_heads
qk_norm = False                       # 对齐 InfiniteTalk
```

**网络结构**:
```
Q = q_linear(visual_tokens)           # Linear(dim, dim)
KV = kv_linear(audio_tokens)          # Linear(768, dim*2)
SDPA(Q, K, V)
output = proj(attn_output)            # Linear(dim, dim)
```

### 3.3 SingleStreamMutiAttention (InfiniteTalk 教师侧)

**代码文件**: `infinitetalk/attention.py`

**继承关系**: `SingleStreamMutiAttention` → `SingleStreamAttention`

**额外模块 (相比 AudioCrossAttention)**:
- `RotaryPositionalEmbedding1D(head_dim=128)` — 1D 旋转位置编码
- `class_range=24, class_interval=4` — 多人空间分段参数
- `x_ref_attn_map` 输入 — 来自 self-attention 的人物空间定位

**关键行为 (attention.py:343-344)**:
```python
if human_num == 1:
    return super().forward(x, encoder_hidden_states, shape)
```
**当 `human_num==1` 时，直接走父类 `SingleStreamAttention` 的简单路径**：
- 不使用 RoPE
- 不使用多人路由
- 计算逻辑等价于 `AudioCrossAttention`

**因此在单人场景下，`AudioCrossAttention` 与 `SingleStreamMutiAttention` 的 `q_linear/kv_linear/proj` 权重是可互换的**（前提是 dim 匹配）。

## 4. 权重初始化状态

### 4.1 当前状态 (1.3B 学生)

| 模块 | 初始化来源 | 说明 |
|---|---|---|
| CausalWanModel 基础层 (self-attn, text cross-attn, FFN 等) | Stage 3 checkpoint | 从 `generator_ckpt` 加载 |
| AudioProjModel | **从 InfiniteTalk 加载** | 维度与主模型 dim 无关，直接迁移 |
| AudioCrossAttention (每个 block) | **随机初始化** (xavier_uniform) | 1.3B 维度不匹配，无法迁移 InfiniteTalk 权重 |
| norm_x (每个 block) | **随机初始化** (xavier_uniform) | 1.3B 维度不匹配 |
| 教师 (InfiniteTalk) | Wan-14B base + InfiniteTalk delta | 完整加载，含全部音频权重 |
| Critic (Wan-1.3B) | Wan2.1-Fun-1.3B-InP 预训练 | 无音频模块 |

### 4.2 可改进的权重迁移

| 模块 | 1.3B 学生可否迁移 InfiniteTalk 权重 | 14B 学生可否迁移 |
|---|---|---|
| AudioProjModel | **可以** — 维度完全一致，与主模型 dim 无关 | **可以** |
| AudioCrossAttention.q_linear | **不可以** — 1536 vs 5120 | **可以** — 从 SingleStreamAttention.q_linear 复制 |
| AudioCrossAttention.kv_linear | **不可以** — Linear(768, 3072) vs Linear(768, 10240) | **可以** — 从 SingleStreamAttention.kv_linear 复制 |
| AudioCrossAttention.proj | **不可以** — 1536 vs 5120 | **可以** — 从 SingleStreamAttention.proj 复制 |
| norm_x | **不可以** — WanLayerNorm(1536) vs WanLayerNorm(5120) | **可以** — 直接复制 |

## 5. 14B 学生模型支持分析

### 5.1 当前代码不能直接支持 14B 学生

需要修改的部分：

| 修改项 | 文件 | 说明 |
|---|---|---|
| YAML `model_init_kwargs` | `configs/s2v_stage4_audio_dmd.yaml` | 改为 dim=5120, num_heads=40, num_layers=40, ffn_dim=13824 |
| 学生模型 config 来源 | `model/base_s2v.py:52-53` | 改为从 14B 模型的 config.json 读取 |
| Stage 3 checkpoint | YAML `generator_ckpt` | 需要 14B 的 Stage 3 权重，或直接从 base 14B 加载 |
| 音频权重初始化逻辑 | `trainer/distillation_s2v.py` 或 `model/base_s2v.py` | 新增：从 InfiniteTalk 加载 AudioProjModel + AudioCrossAttention + norm_x |
| Critic 模型 | `configs/` + `model/base_s2v.py` | 建议也用 14B (开启 `use_teacher_as_critic`) |
| 显存规划 | 训练脚本 | 3×14B 需要更多 GPU / 更激进的 offload 策略 |
| `in_dim` | YAML | 14B I2V 使用 `in_dim=36` (16 latent + 20 condition)，与当前一致 |

### 5.2 14B 学生的权重加载策略

推荐方案：
1. 基础层 → 从 Wan2.1-I2V-14B 预训练权重加载
2. AudioProjModel → 从 InfiniteTalk delta weights 中提取对应 key 加载
3. AudioCrossAttention → 从 InfiniteTalk delta weights 中提取 `SingleStreamAttention` 的 `q_linear/kv_linear/proj` 加载
4. norm_x → 从 InfiniteTalk delta weights 中提取

对应 InfiniteTalk checkpoint key 映射:
```
InfiniteTalk key                                    → 学生 key
audio_proj.proj1.weight/bias                        → audio_proj.proj1.weight/bias
audio_proj.proj1_vf.weight/bias                     → audio_proj.proj1_vf.weight/bias
audio_proj.proj2.weight/bias                        → audio_proj.proj2.weight/bias
audio_proj.proj3.weight/bias                        → audio_proj.proj3.weight/bias
audio_proj.norm.weight/bias                         → audio_proj.norm.weight/bias
blocks.{i}.audio_cross_attn.q_linear.weight/bias    → blocks.{i}.audio_cross_attn.q_linear.weight/bias
blocks.{i}.audio_cross_attn.kv_linear.weight/bias   → blocks.{i}.audio_cross_attn.kv_linear.weight/bias
blocks.{i}.audio_cross_attn.proj.weight/bias        → blocks.{i}.audio_cross_attn.proj.weight/bias
blocks.{i}.norm_x.weight/bias                       → blocks.{i}.norm_x.weight/bias
```

注意: InfiniteTalk 有 40 层，1.3B 学生只有 30 层。14B 学生也是 40 层，可以 1:1 映射。

## 6. `use_teacher_as_critic` 模式说明

### 6.1 配置方式

专用配置文件: `configs/s2v_stage4_audio_dmd_teacher_critic.yaml`

训练脚本: `scripts/train_s2v_stage4_teacher_critic.sh`

核心配置项:
```yaml
use_teacher_as_critic: true
# 不设置 fake_name — base_s2v.py 自动用 InfiniteTalk 初始化 Critic
fake_score_cpu_offload: true  # Critic 参数非前向时 offload 到 CPU，节省 GPU 显存
```

### 6.2 行为

- Critic 使用 InfiniteTalk 14B 初始化（与教师完全相同的权重）
- 冻结所有基础视觉权重
- 只训练每个 block 的 `audio_cross_attn` + `audio_proj` + 关联的 `norm_x`
- Critic 能接收音频条件，从而在 DMD 梯度中反映音频-视觉对齐质量

### 6.3 优势

- Critic 能感知音频，DMD 梯度包含音频对齐信号
- Audio CFG loss (`audio_cfg_loss_weight > 0`) 在此模式下才有意义
- 与 AvatarForcing 的设计一致：教师和 Critic 共享基础权重

### 6.4 注意事项

- 显存需求增加：教师 14B + Critic 14B + 学生 1.3B/14B
- **CPU offload**: 配置 `fake_score_cpu_offload: true` 后，FSDP 会在 Critic 非前向传播时将参数卸载到 CPU，节省 ~14B 模型的 GPU 显存。代价是每次 Critic forward/backward 有 CPU↔GPU 传输开销
- Critic 的优化器 (`lr_critic`) 只更新音频分支参数
- Critic 不需要 `audio_emb_raw`（通过 InfiniteTalkWrapper 接收 `audio_emb_it`）

## 7. 已知的待处理问题

### 7.1 batch_size > 1 时的教师/Critic 音频问题

- `infinitetalk_wrapper.py:148`: `audio_emb_it[:1]` 只取第一个 batch element
- `multitalk_model.py:667`: `human_num = len(audio_embedding)` 等于 batch_size 而非人数
- **当前 batch_size=1 时两个 bug 互相抵消，不影响功能**
- 建议: 加 assert 保护或实现逐样本循环

### 7.2 学生音频窗口构建与 InfiniteTalk 的差异

学生 `_build_audio_windows()` 和教师 `multitalk_model.py:654-666` 的窗口构建逻辑略有不同:
- 学生: 首帧只在 middle 位置放 1 帧音频，后续帧从相邻帧借用填充
- 教师内部: 从已有 5D 滑动窗口中按 vae_scale 分组后子采样

两种方式产生的 AudioProjModel 输入不完全相同，但语义上等价。
学生版本是为流式推理设计的合理简化。

### 7.3 音频权重从 InfiniteTalk 初始化 (已实现)

`trainer/distillation_s2v.py` 在加载 Stage 3 checkpoint 后，自动从 InfiniteTalk 权重文件 (`infinitetalk_weight`) 中提取并加载音频权重:

- **AudioProjModel**: 维度与主模型 dim 无关，1.3B/14B 学生均可直接加载
- **AudioCrossAttention**: 仅当学生 dim==5120 (14B) 时才能加载 InfiniteTalk 的 `q_linear/kv_linear/proj`
- **norm_x**: 仅当学生 dim==5120 (14B) 时才能加载（LayerNorm 维度与主模型 dim 相关）
- 对于 InfiniteTalk 有 40 层、学生只有 N 层的情况，仅加载前 N 层的权重
- 加载日志会明确打印 `audio_proj`/`audio_cross_attn`/`norm_x` 各加载了多少个 key

实现位置: `trainer/distillation_s2v.py` Stage 3 checkpoint 加载逻辑之后
