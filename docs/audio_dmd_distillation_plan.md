# Audio-Driven Causal Forcing via DMD Distillation（Stage 4）

## 概述

本文档规划如何在 **causal-forcing-it2v Stage 3** 已训练的因果 I2V 模型基础上，通过新增的 **Stage 4（DMD 蒸馏）**引入音频驱动能力，以 **InfiniteTalk**（Wan2.1-I2V-14B + 音频模块）同时作为教师模型（real_score）和评判模型（fake_score）的初始化来源，训练一个能够在因果流式生成模式下实现音频驱动口型同步与头部运动的学生模型。

---

## 背景：两个项目的核心能力

### causal-forcing-it2v（现有 Stage 1-3）

- 基于 Wan2.1 的流式自回归视频生成，支持 T2V / I2V
- 三阶段训练：AR Diffusion → ODE 初始化 → DMD 蒸馏
- DMD 阶段（Stage 3）输出已有 I2V 因果模型，路径：
  `/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt`
- `conditional_dict` 传递条件信息（`prompt_embeds`、`clip_fea`、`y`）

### InfiniteTalk

- 基于 Wan2.1-I2V-14B 微调的音频驱动视频生成系统
- Checkpoint 路径：`/apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models/InfiniteTalk/single/infinitetalk.safetensors`
- 音频处理：`chinese-wav2vec2-base` → `AudioProjModel` → 每帧 32 个音频 token
- 在 DiT 每个 Block 中通过 `SingleStreamMutiAttention`（额外 Cross-Attention）注入音频
- 架构（`multitalk_model.py:WanAttentionBlock`）在 Wan2.1 原始 block 基础上仅增加了 `audio_cross_attn` 和 `AudioProjModel`，与 causal-forcing-it2v 的 `WanAttentionBlock` 结构高度兼容

---

## 目标

在 Stage 3 结果基础上训练 Stage 4，得到一个**因果、流式、少步数**的音频驱动视频生成模型：
1. 因果自回归生成（实时流式，单 GPU 可推理）
2. 音频驱动（口型同步、头部运动、表情）
3. 4 步推理（继承 Stage 3 的 DMD 蒸馏能力）
4. I2V 模式（参考图像 + 音频 → 视频）

---

## 整体架构设计（Stage 4）

```
                    ┌─────────────────────────────────────────────────────┐
                    │              Real Score（Teacher）                    │
                    │   InfiniteTalk（Wan2.1-I2V-14B + AudioProjModel）     │
                    │   双向注意力，含 audio cross-attn，完全冻结             │
                    │   safetensors 路径: wan_models/InfiniteTalk/single/   │
                    └─────────────────────────────────────────────────────┘
                                        ↑ real_score 提供 KL 梯度
                    ┌──────────────────────────────────────────────────────┐
                    │                   DMD Stage 4 框架                    │
                    │          Generator Loss + Critic Loss                 │
                    └──────────────────────────────────────────────────────┘
          ↙ generator（学生）                          ↘ fake_score（评判）
┌──────────────────────────────────┐    ┌──────────────────────────────────┐
│  Student Generator               │    │  Fake Score / Critic             │
│  Stage 3 checkpoint（因果 I2V）   │    │  InfiniteTalk 初始化（14B）        │
│  + 新增 AudioProjModel           │    │  + 双向注意力（保持不变）            │
│  + 新增 audio cross-attn         │    │  + AudioProjModel（预训练）         │
│  (用 InfiniteTalk audio 权重初始化)│    │  + audio cross-attn（预训练）       │
│  因果注意力，4步推理，可训练         │    │  CPU offload，减少显存占用，可训练   │
└──────────────────────────────────┘    └──────────────────────────────────┘
```

### 三个模型的详细配置

| 模型 | 基础权重 | 注意力类型 | 参数量 | 是否训练 | 显存策略 |
|------|---------|-----------|-------|---------|---------|
| Generator | Stage 3 ckpt + InfiniteTalk 音频部分权重初始化 | 因果 | 1.3B or 14B | 是（全部） | GPU 常驻 |
| Real Score | InfiniteTalk safetensors（完整） | 双向 | 14B | 否（冻结） | GPU 常驻（FSDP） |
| Fake Score | InfiniteTalk safetensors（完整） | 双向 | 14B | 是（音频模块 + 主干） | **CPU Offload + FSDP** |

> **关键决策**：Teacher 和 Critic 均初始化自 InfiniteTalk（相同架构和权重），保证二者对音频有相同的先验理解，使 DMD 梯度信号更有意义。Fake Score 使用 CPU offload 规避 14B×2 的显存压力。

---

## 模型架构兼容性分析

### InfiniteTalk WanAttentionBlock 与 causal-forcing WanAttentionBlock 的差异

InfiniteTalk 的 `WanAttentionBlock`（`multitalk_model.py`）仅在 Wan2.1 原始 block 基础上**新增了两个组件**：

```python
# InfiniteTalk 新增（相对于原始 WanAttentionBlock）
self.audio_cross_attn = SingleStreamMutiAttention(...)   # 音频 cross-attn
# 以及 WanModel 中的全局
self.audio_proj = AudioProjModel(...)                     # 音频特征投影
```

causal-forcing-it2v 的 `WanAttentionBlock`（`wan/modules/model.py`）结构与 InfiniteTalk 的非音频部分完全一致，`CausalWanAttentionBlock`（`wan/modules/causal_model.py`）在此基础上改造了 self-attn 为因果版本。

### 兼容方案：镜像 InfiniteTalk 的音频注入方式

可以**完全复用 InfiniteTalk 的音频注入代码**，将相同的 `audio_cross_attn` 和 `AudioProjModel` 添加到：
1. `CausalWanAttentionBlock`（用于 Generator 的因果版本）
2. `WanAttentionBlock`（用于 Fake Score 的双向版本，直接使用 InfiniteTalk 的实现）

新增音频模块的权重可以**直接从 InfiniteTalk checkpoint 加载**进行初始化，避免从随机权重起训。非音频部分（self-attn、cross-attn、FFN）则分别从 Stage 3 checkpoint（Generator）或 InfiniteTalk（Fake Score）加载。

### InfiniteTalk 的 Forward 接口

```python
# InfiniteTalk WanModel.forward 签名（需要适配到 WanDiffusionWrapper）
def forward(self, x, t, context, seq_len, clip_fea, y,
            audio_embedding,       # [B, F, 32, 768] AudioProjModel 已投影
            ref_target_masks=None, # 多人场景用，单人时为 None
            human_num=1):          # 人数，默认 1
```

causal-forcing-it2v 的 `WanDiffusionWrapper.forward` 目前传入 `conditional_dict`，需扩展支持传递 `audio_embedding`。

---

## 数据

### 训练数据

路径：`/apdcephfs/wx_feature/home/cedricnie/data/s2v_unified`

格式（`metadata.jsonl`，约 2.8 万条）：
```json
{
    "video_path":    "/...s2v_unified/videos/mead_M003_...mp4",
    "audio_path":    "/...s2v_unified/audios/mead_M003_...wav",
    "ref_image_path":"/...s2v_unified/ref_images/mead_M003_...png",
    "caption":       "A person is speaking with a angry expression.",
    "duration": 3.375,
    "fps": 16,
    "height": 480,
    "width": 832,
    "source": "mead"
}
```

数据集包含：
- 说话人视频（MEAD 情绪数据集，480p，16fps）
- 对齐音频（WAV 格式）
- 参考图像（说话人第一帧或指定帧）
- 文本描述（情绪描述）

> **注意**：训练数据的 fps=16，视频 latent 的时间压缩比 vae_scale=4，因此 latent 帧率为 4fps。音频特征需对齐 latent 帧率（而非像素帧率），`seq_len = duration × 4`（latent 帧数）。

### 数据集类设计

```python
class AudioVideoDataset(Dataset):
    """
    直接从原始视频 / 音频 / 参考图像读取，在 collate_fn 或 worker 中完成 VAE 编码。
    或（推荐）预先 encode 成 latent LMDB，training 阶段只读 latent。
    """
    def __getitem__(self, idx):
        item = self.meta[idx]
        return {
            "video_path":    item["video_path"],
            "audio_path":    item["audio_path"],
            "ref_image_path":item["ref_image_path"],
            "caption":       item["caption"],
        }
```

**推荐**：Stage 4 开始前预处理，将视频编码为 latent LMDB，音频预提取 Wav2Vec2 特征存为 `.pt` 文件，训练时只需读取。

---

## 模型权重路径

```
/apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models/
├── Wan2.1-I2V-14B-480P/       # Wan2.1 I2V base（InfiniteTalk 的基础模型，含 VAE/T5/CLIP）
├── Wan2.1-I2V-14B-720P/
├── Wan2.1-Fun-1.3B-InP/       # 1.3B I2V（若选择 1.3B Generator）
├── Wan2.1-T2V-1.3B/           # T5/Tokenizer 等基础组件
├── InfiniteTalk/
│   ├── single/
│   │   └── infinitetalk.safetensors   # Teacher 和 Critic 初始化权重
│   └── multi/
│       └── infinitetalk.safetensors   # 多人版本（暂不使用）

Stage 3 Generator checkpoint:
/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/
  outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt
```

---

## 实现步骤

> **注意**：以下 Step 1-7 为初始规划方案（直接修改现有文件）。实际实现采用了**独立 `_s2v` 文件**的方案，避免影响 Stage 1-3。实际实现细节见文档末尾的「实现状态（已完成）」章节。

### Step 1：音频模块整合到 causal-forcing-it2v

> **实际实现**：音频模块放在 `wan/modules/audio_proj.py`、`wan/modules/audio_attention.py`、`wan/models/wav2vec.py`，而非规划中的 `audio/` 目录。CausalWanModel 的音频版本为独立的 `wan/modules/causal_model_s2v.py`，原 `causal_model.py` 未被修改。

#### 1.1 新建音频模块目录

```
causal-forcing-it2v/
├── audio/
│   ├── __init__.py
│   ├── audio_proj.py      # AudioProjModel（从 InfiniteTalk/wan/modules/multitalk_model.py 提取）
│   ├── audio_attn.py      # SingleStreamMutiAttention（从 InfiniteTalk/wan/modules/attention.py 提取）
│   └── wav2vec2.py        # Wav2Vec2 封装（从 InfiniteTalk/src/audio_analysis/wav2vec2.py 复制）
```

#### 1.2 修改 CausalWanAttentionBlock（Generator 使用）

**文件**：`wan/modules/causal_model.py`

镜像 InfiniteTalk 的 `WanAttentionBlock` 音频扩展方式：

```python
class CausalWanAttentionBlock(nn.Module):
    def __init__(self, ..., with_audio=False, audio_output_dim=768, ...):
        super().__init__()
        # ... 原有 self-attn、cross-attn、FFN ...
        
        # 新增：音频 cross-attn（对齐 InfiniteTalk）
        self.with_audio = with_audio
        if with_audio:
            from audio.audio_attn import SingleStreamMutiAttention
            self.audio_cross_attn = SingleStreamMutiAttention(
                dim=dim, num_heads=num_heads, output_dim=audio_output_dim, eps=eps
            )
            # 归一化层（对齐 InfiniteTalk：norm_x 用于 audio cross-attn 前归一化）
            self.norm_audio = nn.LayerNorm(dim, eps=eps)

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                block_mask=None, kv_cache=None, crossattn_cache=None,
                current_start=None, cache_start=None,
                audio_embedding=None):    # 新增参数
        # ... 原有逻辑 ...
        
        # 新增：音频 cross-attn（文本 cross-attn 之后）
        if self.with_audio and audio_embedding is not None:
            x_norm = self.norm_audio(x)
            x_a = self.audio_cross_attn(x_norm, audio_embedding)
            x = x + x_a
        return x
```

#### 1.3 修改 WanModel（Fake Score 的双向版本）

**文件**：`wan/modules/model.py`

与 InfiniteTalk 的 `WanAttentionBlock` 扩展方式完全一致：直接将 InfiniteTalk 的音频扩展代码合并到 `WanAttentionBlock`，加入 `with_audio` 开关。

#### 1.4 修改 CausalWanModel / WanModel 的 forward

在 `_forward_train` / `_forward_inference` 中：
1. 在入口处运行 `AudioProjModel`，将原始 `audio_embeds [B, F, W, 12, 768]` 投影为 `[B, F, 32, 768]`
2. 逐 block 传递当前帧的音频 embedding

```python
# CausalWanModel._forward_train 中
if self.with_audio and audio_embeds is not None:
    audio_projected = self.audio_proj(audio_embeds)  # [B, F, 32, 768]
else:
    audio_projected = None

for blk_idx, block in enumerate(self.blocks):
    frame_audio = audio_projected[:, frame_start:frame_end] if audio_projected is not None else None
    x = block(x, ..., audio_embedding=frame_audio)
```

---

### Step 2：修改 WanDiffusionWrapper 支持音频和 InfiniteTalk 权重

**文件**：`utils/wan_wrapper.py`

#### 2.1 扩展 forward 接口

```python
def forward(self, noisy_latent, conditional_dict, timestep):
    # 从 conditional_dict 取出音频 embeds
    audio_embeds = conditional_dict.pop("audio_embeds", None)
    # 传给 model.forward
    return self.model(..., audio_embeds=audio_embeds)
```

#### 2.2 支持加载 InfiniteTalk safetensors

```python
def _load_infinitetalk_weights(self, safetensors_path):
    """
    加载 InfiniteTalk 的 safetensors 权重到当前模型。
    InfiniteTalk 权重包含：
      - Wan2.1 基础权重（patch_embedding, text_embedding, blocks.*.self_attn, blocks.*.cross_attn, ...）
      - 新增音频权重（audio_proj.*, blocks.*.audio_cross_attn.*）
    加载时可选择性过滤（只加载音频部分或全部）。
    """
    from safetensors.torch import load_file
    state_dict = load_file(safetensors_path)
    # 注意 InfiniteTalk 可能有键名差异，需要映射
    self.model.load_state_dict(state_dict, strict=False)
```

---

### Step 3：修改 BaseModel 初始化音频组件

**文件**：`model/base.py`

```python
def _initialize_models(self, args, device):
    self.audio = getattr(args, "audio", False)
    
    # Generator：Stage 3 checkpoint（因果 I2V）+ InfiniteTalk 音频模块初始化
    self.generator = WanDiffusionWrapper(
        is_causal=True, with_audio=self.audio,
        **getattr(args, "model_kwargs", {})
    )
    if self.audio:
        # 用 InfiniteTalk 权重初始化 Generator 的音频模块部分
        self.generator.load_audio_weights(args.infinitetalk_ckpt_path)
    # 然后加载 Stage 3 checkpoint 覆盖非音频部分
    # （Stage 3 ckpt 中不含 audio_cross_attn 权重，strict=False）
    
    # Real Score：InfiniteTalk 完整权重，冻结
    self.real_score = WanDiffusionWrapper(
        is_causal=False, with_audio=self.audio,
        model_path=args.infinitetalk_ckpt_path
    )
    self.real_score.model.requires_grad_(False)
    
    # Fake Score：InfiniteTalk 完整权重，可训练，CPU offload
    self.fake_score = WanDiffusionWrapper(
        is_causal=False, with_audio=self.audio,
        model_path=args.infinitetalk_ckpt_path
    )
    self.fake_score.model.requires_grad_(True)
    # CPU offload 在 Trainer FSDP 包装时设置
    
    # 音频编码器：Wav2Vec2，冻结
    if self.audio:
        from audio.wav2vec2 import Wav2Vec2AudioEncoder
        self.audio_encoder = Wav2Vec2AudioEncoder(
            model_path=args.wav2vec2_model_path  # LongLive/wan_models 中若有，否则 HuggingFace
        )
        self.audio_encoder.requires_grad_(False)
```

新增 `encode_audio_conditions` 方法：

```python
@torch.no_grad()
def encode_audio_conditions(self, audio_paths, num_latent_frames, fps=16, vae_scale=4):
    """
    输入: 音频文件路径列表, latent 帧数
    输出: audio_embeds [B, F_latent, window, 12, 768]（AudioProjModel 的输入格式）
    注意：fps 为像素帧率，latent 帧数 = duration × fps / vae_scale
    """
    results = []
    for path in audio_paths:
        # 1. librosa.load (16kHz)
        # 2. pyloudnorm 响度归一化 (-23 LUFS)
        # 3. Wav2Vec2 编码 → [T_audio, 12, 768]
        # 4. 线性插值对齐 latent 帧数 → [F_latent, 12, 768]
        # 5. 滑动窗口构造 → [F_latent, window=5, 12, 768]（第一帧 window=5，其余 window=12）
        results.append(audio_feat)
    return torch.stack(results, dim=0)  # [B, F_latent, window, 12, 768]
```

---

### Step 4：修改 DMD 模型传递音频条件

**文件**：`model/dmd.py`

DMD 的 `_compute_kl_grad`、`generator_loss`、`critic_loss` 通过 `conditional_dict` 透传，大部分逻辑不需要修改。需要关注：

#### 4.1 Null 音频条件（用于 CFG）

```python
# unconditional_dict 中加入 null 音频
unconditional_dict["audio_embeds"] = torch.zeros_like(audio_embeds)
```

#### 4.2 音频 Drop（训练 CFG 能力）

训练时以概率 `audio_null_prob`（建议 0.1-0.2）将 `audio_embeds` 替换为零，使模型在推理时支持 audio_cfg_scale 控制：

```python
if random.random() < config.audio_null_prob:
    cond_dict["audio_embeds"] = torch.zeros_like(audio_embeds)
```

#### 4.3 Fake Score 的 CPU Offload 适配

Fake Score 在 `critic_loss` 中被调用，调用前需将 CPU 上的参数移到 GPU（FSDP 会自动处理，但需在配置中启用 `cpu_offload=True`）：

```python
# 在 Trainer 初始化 FSDP 时
self.model.fake_score = fsdp_wrap(
    self.model.fake_score,
    sharding_strategy=config.sharding_strategy,
    mixed_precision=config.mixed_precision,
    cpu_offload=True    # ← 启用 CPU offload，避免 14B Critic 长期占用 GPU 显存
)
```

---

### Step 5：修改 Trainer 加入音频数据和训练逻辑

**文件**：`trainer/distillation.py`

#### 5.1 数据集切换

```python
# Stage 4：使用音频视频联合数据集
if getattr(config, "audio", False):
    from utils.audio_dataset import AudioVideoMetaDataset
    dataset = AudioVideoMetaDataset(
        meta_path=config.data_path,   # metadata.jsonl 路径
        vae=self.model.vae,           # 用于 on-the-fly VAE 编码（或预先 encode）
        fps=config.fps,
        max_frames=config.num_training_frames
    )
```

#### 5.2 训练循环扩展

```python
for batch in self.dataloader:
    video_latents = batch["latents"]       # [B, F, C, H, W] 预编码或动态编码
    prompts       = batch["captions"]
    audio_paths   = batch["audio_paths"]
    ref_images    = batch["ref_images"]
    
    # 编码文本、图像条件（原有逻辑）
    with torch.no_grad():
        text_cond = self.model.text_encoder(prompts)
        clip_fea, y = self.model.encode_i2v_conditions(ref_images, ...)
    
    # 编码音频（新增）
    audio_embeds = self.model.encode_audio_conditions(
        audio_paths, num_latent_frames=video_latents.shape[1],
        fps=config.fps, vae_scale=4
    )  # [B, F, window, 12, 768]
    
    cond_dict = {
        "prompt_embeds": text_cond["prompt_embeds"],
        "clip_fea": clip_fea,
        "y": y,
        "audio_embeds": audio_embeds,
    }
    null_dict = {
        "prompt_embeds": null_text_embeds,
        "clip_fea": torch.zeros_like(clip_fea),
        "y": [torch.zeros_like(yi) for yi in y],
        "audio_embeds": torch.zeros_like(audio_embeds),
    }
    
    # Generator loss
    gen_loss, gen_log = self.model.generator_loss(
        image_or_video_shape=list(video_latents.shape),
        conditional_dict=cond_dict,
        unconditional_dict=null_dict,
        clean_latent=video_latents
    )
    
    # Critic loss
    crit_loss, crit_log = self.model.critic_loss(
        image_or_video_shape=list(video_latents.shape),
        conditional_dict=cond_dict,
        unconditional_dict=null_dict,
        clean_latent=video_latents
    )
    
    # 反传 & 更新（原有逻辑不变）
```

---

### Step 6：在 Causal 推理管线中对齐音频时序

**文件**：`pipeline/causal_inference.py`

因果 Generator 逐块生成，每次生成 1 帧（framewise）或 4 帧（chunkwise）。需要按照当前生成的帧范围提取对应的音频 embeddings：

```python
# 在 SelfForcingTrainingPipeline.inference_with_trajectory 中
for step_idx, (t_from, t_to) in enumerate(zip(denoising_step_list[:-1], denoising_step_list[1:])):
    for block_idx in range(num_blocks):
        frame_start = block_idx * num_frame_per_block
        frame_end   = frame_start + num_frame_per_block
        # 从完整音频 embeds 中切出当前块对应的帧
        block_audio = audio_embeds[:, frame_start:frame_end] if audio_embeds is not None else None
        x_out = generator(x_noisy[:, frame_start:frame_end], t_from,
                          ..., audio_embeds=block_audio)
```

---

### Step 7：训练配置文件

新建 `configs/audio_causal_dmd_framewise.yaml`：

```yaml
config_name: "audio_causal_dmd_framewise"

# ===== 模式 =====
i2v: true
audio: true                           # 启用音频模块

# ===== 模型路径 =====
infinitetalk_ckpt_path: "/apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models/InfiniteTalk/single/infinitetalk.safetensors"
generator_ckpt: "/apdcephfs/wx_feature/home/cedricnie/Causal-Forcing-a093ca5/outputs/r7_exp4_no_ema/checkpoint_model_000500/model.pt"
wav2vec2_model_path: "/apdcephfs/wx_feature/home/cedricnie/LongLive/wan_models/Wan2.1-I2V-14B-480P"  # 或单独的 wav2vec2 路径

# ===== 基础模型来源（VAE/T5/CLIP 等）=====
real_name: "InfiniteTalk"
fake_name: "InfiniteTalk"              # Critic 也使用 InfiniteTalk 初始化

# ===== AudioProjModel 参数（对齐 InfiniteTalk）=====
audio_window: 5                        # 第一帧的音频窗口大小
audio_window_vf: 12                    # 后续帧的音频窗口大小
context_tokens: 32                     # 每帧音频 token 数
audio_output_dim: 768                  # 音频 token 维度
audio_intermediate_dim: 512            # AudioProjModel 中间维度
wav2vec2_blocks: 12                    # Wav2Vec2 层数

# ===== 数据 =====
data_path: "/apdcephfs/wx_feature/home/cedricnie/data/s2v_unified/metadata.jsonl"
fps: 16                                # 视频像素帧率
vae_scale: 4                           # VAE 时间压缩比（latent 帧率 = fps / vae_scale = 4fps）

# ===== 音频 CFG =====
audio_null_prob: 0.1                   # 训练时随机 drop 音频的概率
audio_cfg_scale: 2.0                   # 推理时音频引导强度

# ===== DMD 超参（继承 Stage 3）=====
distribution_loss: "dmd"
denoising_step_list: [1000, 750, 500, 250]
warp_denoising_step: true
num_train_timestep: 1000
timestep_shift: 5.0
real_guidance_scale: 3.0
fake_guidance_scale: 0.0
num_training_frames: 21
num_frame_per_block: 1                 # framewise 模式

# ===== 训练超参 =====
lr: 2.0e-06
lr_critic: 4.0e-07
batch_size: 1
total_batch_size: 8
mixed_precision: true
gradient_checkpointing: true
ema_weight: 0.99
max_iters: 10000

# ===== FSDP =====
sharding_strategy: "FULL_SHARD"
generator_fsdp_wrap_strategy: "transformer_layer"
real_score_fsdp_wrap_strategy: "transformer_layer"
fake_score_fsdp_wrap_strategy: "transformer_layer"
fake_score_cpu_offload: true           # ← Fake Score CPU offload，避免 14B×2 显存爆炸

# ===== 日志 =====
logdir: "outputs/audio_dmd_stage4"
```

---

## 音频监督信号（辅助 Loss）

当前 DMD 的 KL loss 来自视频 latent 空间，不直接约束音频-嘴形同步的物理对应关系。建议引入以下辅助 loss 加强音频监督：

### 方案 A：Sync Loss（口型同步约束）

使用预训练的口型同步判别器（如 SyncNet）计算音频与生成视频嘴形区域的同步得分：

```
L_sync = -log P(sync | video_mouth_region, audio)
```

- SyncNet 输入：视频嘴形区域帧 + 对应音频 MFCC 特征
- 梯度通过 VAE 解码 + 嘴形裁剪反传到 Generator
- 权重：`lambda_sync = 0.1`（建议初期小值，稳定后增加）

### 方案 B：Audio-Latent Contrastive Loss

在 latent 空间直接约束：真实视频 latent 与音频 embedding 应相似，生成视频 latent 与音频 embedding 的距离应小于与错误音频的距离：

```
L_contrastive = max(0, d(z_fake, a) - d(z_real, a) + margin)
```

其中 `z` 为视频 latent，`a` 为音频 embedding（经 AudioProjModel 投影后取均值）。

### 方案 C：Regression Loss on Clean Latent（最简单，建议优先尝试）

在每个 Generator forward step 后，额外计算生成 latent 与真实 latent 的 MSE regression loss：

```
L_reg = MSE(z_fake, z_real)
```

这直接约束生成视频接近真实说话人视频，间接保证音频-视频对齐。总 loss：

```
L_total = L_DMD + lambda_reg * L_reg
```

> **建议实施顺序**：先验证纯 DMD loss 能收敛，再引入 L_reg（方案 C），最后考虑 L_sync（方案 A）。

---

## 训练计划（Stage 4）

Stage 4 直接在 Stage 3 checkpoint 基础上进行 DMD 蒸馏，**跳过重新训练 Stage 1-3**：

```
Stage 3 checkpoint (model.pt)
    ↓ 加载非音频权重到 Generator
    + InfiniteTalk 音频模块权重初始化 Generator 音频部分
    ↓
Stage 4 DMD 蒸馏
    Teacher = InfiniteTalk（冻结）
    Critic  = InfiniteTalk（CPU offload，可训练）
    Generator 目标：学会在因果 4 步推理中生成音频驱动视频
```

### 训练目标

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{DMD}} + \lambda_{\text{reg}} \cdot \mathcal{L}_{\text{reg}}$$

$$\mathcal{L}_{\text{DMD}} = \frac{1}{2}\left\|x_0 - \left(x_0 - \frac{\hat\epsilon_{\text{fake}} - \hat\epsilon_{\text{real}}}{|x_0 - \hat\epsilon_{\text{real}}|}\right)\right\|^2$$

其中 $\hat\epsilon_{\text{fake}}$ 和 $\hat\epsilon_{\text{real}}$ 均使用相同的音频条件 $a$。

### 显存估算（8×A100 80G）

| 组件 | 参数量 | 显存占用 | 策略 |
|------|-------|---------|------|
| Generator（1.3B BF16，FSDP 8卡） | 1.3B | ~3.3GB/卡 | GPU 常驻 |
| Generator（14B BF16，FSDP 8卡） | 14B | ~35GB/卡 | GPU 常驻（需更多卡） |
| Real Score（14B BF16，FSDP 8卡） | 14B | ~35GB/卡 | GPU 常驻 |
| Fake Score（14B BF16，CPU offload） | 14B | ~5GB/卡（激活） | CPU offload |
| Wav2Vec2 + AudioProjModel | ~100M | ~0.2GB | GPU 常驻 |
| VAE + CLIP + T5 | ~3B | ~6GB | 按需 |

> 使用 1.3B Generator + 14B Teacher/Critic（CPU offload）是当前 8×A100 的可行配置。如需 14B Generator，需要更多节点或更激进的 offload 策略。

---

## 实现状态（已完成）

> 以下为实际实现结果，与上方规划阶段的设计有所调整。核心原则：**所有 S2V 代码使用独立的 `_s2v` 后缀文件，不修改 Stage 1-3 已有代码**（唯一例外：`utils/wan_wrapper.py` 增加向后兼容的可选参数）。

### 实现方案与规划的差异

| 规划 | 实际实现 | 原因 |
|------|---------|------|
| 修改 `wan/modules/causal_model.py` 增加音频 | 新建 `wan/modules/causal_model_s2v.py`（完整副本，含音频） | 避免影响 Stage 1-3 |
| 修改 `wan/modules/model.py` 增加音频 | 不修改；Fake Score 使用 `InfiniteTalkWrapper`（14B 教师模型） | Critic 直接用 InfiniteTalk |
| 修改 `model/base.py` | 新建 `model/base_s2v.py` | 独立文件不影响原有导入 |
| 修改 `model/dmd.py` | 新建 `model/dmd_s2v.py` | 独立文件 |
| 修改 `trainer/distillation.py` | 新建 `trainer/distillation_s2v.py` | 独立文件 |
| 修改 `inference.py` | 新建 `inference_s2v.py` | 独立文件 |
| 音频模块放在 `audio/` 目录 | 放在 `wan/modules/`（audio_proj.py, audio_attention.py）和 `wan/models/`（wav2vec.py） | 与参考仓库保持一致 |
| InfiniteTalk 用 `WanDiffusionWrapper` 封装 | 独立的 `InfiniteTalkWrapper` 类（`utils/infinitetalk_wrapper.py`） | InfiniteTalk 前向接口不同 |

### 代码修改清单

#### 新增文件

| 文件 | 说明 |
|------|------|
| `wan/modules/audio_proj.py` | AudioProjModel — wav2vec2 滑动窗口投影，每帧输出 32 个 audio token |
| `wan/modules/audio_attention.py` | AudioCrossAttention — DiT block 内的音频交叉注意力 |
| `wan/modules/causal_model_s2v.py` | 含音频支持的 CausalWanModel（从参考仓库完整复制，1332行） |
| `wan/models/wav2vec.py` | Wav2VecModel 封装（chinese-wav2vec2-base，12层，768维） |
| `wan/models/__init__.py` | 空文件，Python 包初始化 |
| `utils/infinitetalk_wrapper.py` | InfiniteTalk 教师模型封装，加载 14B base + safetensors 覆盖；lazy import |
| `utils/dataset_s2v.py` | `TextVideoAudioPairDataset`（训练）+ `TextImageAudioPairInferenceDataset`（推理） |
| `model/base_s2v.py` | S2V BaseModel — InfiniteTalk 教师、Wav2Vec2 编码器、use_teacher_as_critic |
| `model/dmd_s2v.py` | S2V DMD — audio_feat_align_loss、audio_cfg_loss、_build_no_audio_dict |
| `trainer/distillation_s2v.py` | S2V Trainer — 音频 FSDP 包装、InfiniteTalk 格式转换、音频数据集 |
| `configs/s2v_stage4_audio_dmd.yaml` | Stage 4 训练配置（use_audio、InfiniteTalk 路径、wav2vec 参数等） |
| `inference_s2v.py` | S2V 推理脚本 — 始终启用音频，含 wav2vec2 编码和音频模块初始化 |

#### 修改的已有文件

| 文件 | 修改内容 | 后向兼容性 |
|------|---------|-----------|
| `utils/wan_wrapper.py` | ① `__init__` 增加 `model_init_kwargs=None` 参数，当不为 None 时使用 `CausalWanModel_S2V` 初始化；② 新增 `_build_audio_windows`（静态方法）和 `_project_audio` 方法；③ `forward` 中增加 `audio_emb` / `audio_emb_raw` 提取和三重防护条件判断 | **完全兼容**：默认 `model_init_kwargs=None` 走原路径；`getattr(model, 'use_audio', False)` 对非音频模型返回 False；Stage 1-3 conditional_dict 不含音频键 |

### 后向兼容性验证

Stage 1-3 代码路径已验证零影响：
- `model/base.py` 不传 `model_init_kwargs`，默认 `None` 走 `CausalWanModel.from_pretrained()` 原路径
- `trainer/distillation.py` 不在 `conditional_dict` 中放音频键，三重防护全部跳过
- Stage 1-3 配置文件无 `use_audio`，`getattr` 返回 `False`
- 原有 `CausalWanModel`（`causal_model.py`）未被修改
- `model/__init__.py` 原 `from .dmd import DMD` 导入不受影响

### Import 验证

所有 11 个模块均通过 Python import 测试（`infinitetalk` 包的导入已改为 lazy，仅在实际创建教师模型时才需要）。

---

## 推理接口

```bash
# Stage 4 S2V 推理（始终启用音频 + I2V）
python inference_s2v.py \
  --config_path configs/s2v_stage4_audio_dmd.yaml \
  --checkpoint_path outputs/s2v_stage4/checkpoint_model_XXXXXX/model.pt \
  --data_path path/to/inference_data/ \
  --output_folder outputs/s2v_inference/ \
  --wav2vec_path wan_models/chinese-wav2vec2-base \
  --num_output_frames 81 \
  --use_ema
```

推理数据目录结构（`data_path`）：
```
inference_data/
├── target_crop_info_*.json    # 元数据（含 prompt、音频路径等）
├── <aspect>/                  # 参考图像（如 480x832/）
│   └── *.png
└── audio/                     # 音频文件
    └── *.wav
```

---

## 参考文献

- **Causal Forcing**: arxiv:2602.02214
- **DMD / DMD2**: arxiv:2311.18828, arxiv:2405.14867
- **InfiniteTalk**: 内部项目（基于 Wan2.1-I2V-14B 微调，`multitalk_model.py`）
- **Wan2.1**: 腾讯混元视频生成模型
- **Wav2Vec2**: TencentGameMate/chinese-wav2vec2-base
- **SyncNet**: Chung et al., Out of time: automated lip sync in the wild
