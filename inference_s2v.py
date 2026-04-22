"""
S2V (Speech-to-Video) Inference Script — Stage 4 Audio-Driven Causal Video Generation.

This is the S2V counterpart of inference.py (I2V). It always runs in S2V mode
(image + audio -> video), loading Wav2Vec2 for audio encoding and using
TextImageAudioPairInferenceDataset for data loading.

Usage:
    python inference_s2v.py \
        --config_path configs/s2v_config.yaml \
        --checkpoint_path /path/to/checkpoint.pt \
        --data_path /path/to/test_s2v_data/ \
        --output_folder /path/to/output/ \
        --wav2vec_path wan_models/chinese-wav2vec2-base
"""
import argparse
import argparse
import torch
import os
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange
import torch.distributed as dist
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
import json

from pipeline import (
    CausalDiffusionInferencePipeline,
    CausalInferencePipeline,
)
from utils.dataset import TextDataset, TextImagePairDataset
from utils.dataset_s2v import TextImageAudioPairInferenceDataset
from utils.wan_wrapper import WanCLIPEncoder
from utils.misc import set_seed

from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

parser = argparse.ArgumentParser()
parser.add_argument("--config_path", type=str, help="Path to the config file")
parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint folder")
parser.add_argument("--data_path", type=str, help="Path to the dataset")
parser.add_argument("--output_folder", type=str, help="Output folder")
parser.add_argument("--num_output_frames", type=int, default=21, help="Number of overlap frames between sliding windows")
parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
parser.add_argument("--seed", type=int, default=0, help="Random seed")
parser.add_argument("--wav2vec_path", type=str, default=None, help="Path to Wav2Vec2 model for S2V")
args = parser.parse_args()

# S2V 模式：始终启用 I2V（S2V = I2V + 音频）
args.s2v = True
args.i2v = True

# Initialize distributed inference
if "LOCAL_RANK" in os.environ:
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    world_size = dist.get_world_size()
    
else:
    device = torch.device("cuda")
    local_rank = 0
    world_size = 1

set_seed(args.seed)

print(f'Free VRAM {get_cuda_free_memory_gb(gpu)} GB')
low_memory = get_cuda_free_memory_gb(gpu) < 40

torch.set_grad_enabled(False)

config = OmegaConf.load(args.config_path)
default_config = OmegaConf.load("configs/default_config.yaml")
config = OmegaConf.merge(default_config, config)

# Initialize pipeline
if hasattr(config, 'denoising_step_list'):
    # Few-step inference
    pipeline = CausalInferencePipeline(config, device=device)
else:
    # Multi-step diffusion inference
    pipeline = CausalDiffusionInferencePipeline(config, device=device)

if args.checkpoint_path:
    state_dict = torch.load(args.checkpoint_path, map_location="cpu")
    key = 'generator_ema' if args.use_ema else 'generator'
    # 自动 fallback：如果指定 key 不存在，尝试另一个 key
    if key not in state_dict:
        fallback_key = 'generator' if key == 'generator_ema' else 'generator_ema'
        if fallback_key in state_dict:
            print(f"[WARNING] Key '{key}' not found in checkpoint, falling back to '{fallback_key}'")
            key = fallback_key
        else:
            # checkpoint 可能直接就是 state_dict（没有外层 key 包装）
            print(f"[WARNING] Neither 'generator' nor 'generator_ema' found in checkpoint keys: {list(state_dict.keys())[:10]}")
            print("[WARNING] Assuming checkpoint is a raw state_dict without wrapper keys")
            gen_sd = state_dict
            key = None
    gen_sd = state_dict[key] if key is not None else gen_sd

    # S2V: 如果 checkpoint 中包含音频模块权重，确认模型结构已就绪
    # （当 config 中 use_audio=True 时，pipeline 构建时已自动初始化音频模块）
    has_audio_keys = any('audio_proj' in k or 'audio_cross_attn' in k for k in gen_sd.keys())
    if has_audio_keys:
        model = pipeline.generator.model
        if not getattr(model, 'use_audio', False):
            # config 未开启 use_audio，需要手动初始化（fallback）
            print("[S2V] Checkpoint 包含音频模块权重，手动初始化音频模块...")
            from wan.modules.audio_proj import AudioProjModel
            from wan.modules.audio_attention import AudioCrossAttention
            from wan.modules.model import WanLayerNorm
            audio_hidden_size = getattr(config, 'audio_hidden_size', 32)
            audio_context_tokens = getattr(config, 'audio_context_tokens', 32)
            audio_output_dim = model.dim
            model.use_audio = True
            model.audio_proj = AudioProjModel(
                seq_len=5, seq_len_vf=8, blocks=12, channels=768,
                intermediate_dim=512, output_dim=audio_output_dim,
                context_tokens=audio_context_tokens, norm_output_audio=True,
            )
            for block in model.blocks:
                block.use_audio = True
                block.audio_cross_attn = AudioCrossAttention(
                    dim=model.dim, encoder_hidden_states_dim=audio_output_dim,
                    num_heads=block.num_heads, qk_norm=False, qkv_bias=True,
                )
                block.norm_x = WanLayerNorm(model.dim, 1e-6, elementwise_affine=True)
        else:
            print(f"[S2V] 音频模块已通过 config 初始化 (use_audio=True, num_blocks={len(model.blocks)})")

    try:
        pipeline.generator.load_state_dict(gen_sd)
    except RuntimeError:
        fixed = {}
        for k, v in gen_sd.items():
            if k.startswith("model._fsdp_wrapped_module."):
                k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
            fixed[k] = v
        pipeline.generator.load_state_dict(fixed, strict=False)

pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
else:
    pipeline.text_encoder.to(device=gpu)
pipeline.generator.to(device=gpu)
pipeline.vae.to(device=gpu)

# I2V: 初始化 CLIP 编码器
clip_encoder = None
clip_model_dir = getattr(config, "clip_model_dir", None)
if clip_model_dir is None:
    # 从 model_kwargs 中推断模型名
    model_name = getattr(config, "model_kwargs", {}).get("model_name", "Wan2.1-I2V-14B-720P")
    clip_model_dir = f"wan_models/{model_name}"
print(f"Loading CLIP encoder from {clip_model_dir}")
clip_encoder = WanCLIPEncoder(model_dir=clip_model_dir)
clip_encoder = clip_encoder.to(device=device, dtype=torch.bfloat16)
clip_encoder.eval()

# S2V: 初始化音频编码器
audio_encoder = None
wav_feature_extractor = None
wav2vec_path = args.wav2vec_path or getattr(config, 'wav2vec_path', 'wan_models/chinese-wav2vec2-base')
print(f"[S2V] Loading Wav2Vec2 encoder from {wav2vec_path}")
from transformers import Wav2Vec2FeatureExtractor
wav_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec_path)
try:
    from wan.models.wav2vec import Wav2VecModel
    audio_encoder = Wav2VecModel.from_pretrained(
        wav2vec_path, local_files_only=True, attn_implementation="eager")
except Exception:
    from transformers import Wav2Vec2Model
    audio_encoder = Wav2Vec2Model.from_pretrained(
        wav2vec_path, local_files_only=True, attn_implementation="eager")
audio_encoder.feature_extractor._freeze_parameters()
audio_encoder.eval().requires_grad_(False)
audio_encoder = audio_encoder.to(device=device, dtype=torch.float32)
audio_target_frames = args.num_output_frames
print(f"[S2V] Wav2Vec2 编码器已初始化, target_frames={audio_target_frames}")


def encode_audio(audio_wav, target_frames):
    """编码音频波形为 Wav2Vec2 特征（对齐 dataset._encode_audio）。
    
    Args:
        audio_wav: [T_audio] 16kHz 单声道波形 (numpy or tensor)
        target_frames: 目标 latent 帧数（N_t，包含首帧）
    Returns:
        audio_emb: [1, T_pixel, 12, 768]  T_pixel = 1 + 4*(N_t-1)
    """
    if isinstance(audio_wav, torch.Tensor):
        wav = audio_wav.cpu().numpy()
    else:
        wav = audio_wav
    # seq_len = pixel frames，对齐 dataset._encode_audio
    wav2vec_seq_len = 1 + 4 * (target_frames - 1)
    input_values = np.squeeze(
        wav_feature_extractor(wav, sampling_rate=16000).input_values
    )
    input_values = torch.from_numpy(input_values).float().unsqueeze(0).to(device)
    with torch.no_grad():
        embeddings = audio_encoder(
            input_values, seq_len=wav2vec_seq_len, output_hidden_states=True
        )
        # 取 hidden_states[1:] = 12 个 encoder 层，跳过 embedding 层，对齐 InfiniteTalk
        audio_emb = torch.stack(embeddings.hidden_states[1:], dim=1).squeeze(0)
        # audio_emb: [T_pixel, 12, 768] → unsqueeze batch → [1, T_pixel, 12, 768]
        audio_emb = audio_emb.unsqueeze(0)
    return audio_emb.to(dtype=torch.bfloat16)  # [1, T_pixel, 12, 768]


# Create dataset — S2V 模式
assert not dist.is_initialized(), "S2V does not support distributed inference yet"
transform = transforms.Compose([
    transforms.Resize((480, 832)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])
dataset = TextImageAudioPairInferenceDataset(
    args.data_path,
    wav2vec_path=wav2vec_path,
    num_latent_frames=args.num_output_frames,
    transform=transform,
)
num_prompts = len(dataset)
print(f"Number of prompts: {num_prompts}")

if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory (only on main process to avoid race conditions)
if local_rank == 0:
    os.makedirs(args.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()

def encode(self, videos: torch.Tensor) -> torch.Tensor:
    device, dtype = videos[0].device, videos[0].dtype
    scale = [self.mean.to(device=device, dtype=dtype),
             1.0 / self.std.to(device=device, dtype=dtype)]
    output = [
        self.model.encode(u.unsqueeze(0), scale).float().squeeze(0)
        for u in videos
    ]

    output = torch.stack(output, dim=0)
    return output


for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
    idx = batch_data['idx'].item()

    # 确保编码器在 GPU 上（可能在上一次迭代中被 offload 到 CPU）
    pipeline.vae.to(device=device)
    if clip_encoder is not None:
        clip_encoder.to(device=device)

    if isinstance(batch_data, dict):
        batch = batch_data
    elif isinstance(batch_data, list):
        batch = batch_data[0]  # First (and only) item in the batch

    all_video = []
    num_generated_frames = 0  # Number of generated (latent) frames
    
    # S2V: image-to-video with audio conditioning
    prompt = batch['prompts'][0]  # Get caption from batch
    output_path = os.path.join(args.output_folder, f'{idx:06d}_{prompt[:60]}.mp4')
    if os.path.exists(output_path):
        print('Video has been generated. Pass!')
        continue
    # Process the image
    image = batch['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)

    # Encode the input image as the first latent
    initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
    prompts = [prompt]
    num_noise_frames = args.num_output_frames - 1
    # 自动向上对齐：确保噪声帧数能被 num_frame_per_block 整除
    block_size = config.num_frame_per_block
    if num_noise_frames % block_size != 0:
        aligned_noise_frames = ((num_noise_frames + block_size - 1) // block_size) * block_size
        print(f"[S2V] num_noise_frames {num_noise_frames} 不能被 num_frame_per_block={block_size} 整除，"
              f"自动对齐为 {aligned_noise_frames}（输出帧数: {aligned_noise_frames + 1}）")
        num_noise_frames = aligned_noise_frames
    sampled_noise = torch.randn(
        [1, num_noise_frames, 16, 60, 104], device=device, dtype=torch.bfloat16
    )
    
    # I2V: 编码 CLIP 条件并构造 y
    clip_fea = None
    y_cond = None
    if clip_encoder is not None:
        # image for CLIP: [B, C, H, W], 值域 [-1, 1]
        clip_image = batch['image'].squeeze(0).unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        clip_fea = clip_encoder(clip_image)  # [B, 257, 1280]
        
        # 构造 y: 对齐 Wan2.1 I2V 官方实现
        # y = concat(mask[4ch], image_latent[16ch]) = 20ch
        num_latent_frames = num_noise_frames + 1  # F_lat（包含初始帧），使用对齐后的帧数
        F = (num_latent_frames - 1) * 4 + 1  # 像素帧数
        lat_h, lat_w = 60, 104
        H_pixel, W_pixel = lat_h * 8, lat_w * 8
        
        # 参考图像 resize 到目标分辨率
        ref_img = batch['image'].squeeze(0).to(device=device, dtype=torch.bfloat16)  # [C, H, W]
        ref_resized = torch.nn.functional.interpolate(
            ref_img.unsqueeze(0), size=(H_pixel, W_pixel), mode='bicubic').squeeze(0)  # [3, H, W]
        
        # 构造视频帧: [3, F, H, W], 第一帧是参考图，其余填零
        video_frames = torch.zeros(3, F, H_pixel, W_pixel, device=device, dtype=torch.bfloat16)
        video_frames[:, 0] = ref_resized
        
        # VAE 编码
        img_latent = pipeline.vae.model.encode(
            video_frames.unsqueeze(0),
            [pipeline.vae.mean.to(device=device, dtype=torch.bfloat16),
             (1.0 / pipeline.vae.std).to(device=device, dtype=torch.bfloat16)]
        ).to(dtype=torch.bfloat16).squeeze(0)  # [16, F_lat, lat_h, lat_w]
        
        # 构造 mask: 对齐官方实现 (4 channel)
        msk = torch.ones(1, F, lat_h, lat_w, device=device, dtype=torch.bfloat16)
        msk[:, 1:] = 0
        msk = torch.concat([
            torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1),
            msk[:, 1:]
        ], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]  # [4, F_lat, lat_h, lat_w]
        
        # y = concat(mask[4ch], latent[16ch]) = [20, F_lat, lat_h, lat_w]
        y_cond = [torch.concat([msk, img_latent])]  # list of [20, F_lat, H, W]

    # I2V: 编码完成后 offload CLIP encoder 和 VAE 到 CPU，释放显存给 KV cache（14B 模型需要）
    if clip_encoder is not None:
        clip_encoder.to(device='cpu')
    pipeline.vae.to(device='cpu')
    torch.cuda.empty_cache()

    # S2V: 获取音频 embedding
    audio_emb_cond = None
    if 'audio_emb' in batch:
        # Dataset 已编码: [T, 12, 768] 或 [B, T, 12, 768]
        audio_emb_cond = batch['audio_emb']
        if audio_emb_cond.dim() == 3:
            audio_emb_cond = audio_emb_cond.unsqueeze(0)  # [1, T, 12, 768]
        audio_emb_cond = audio_emb_cond.to(device=device, dtype=torch.bfloat16)
    elif 'audio_wav' in batch:
        audio_wav = batch['audio_wav'].squeeze(0)
        audio_emb_cond = encode_audio(audio_wav, audio_target_frames)
    if audio_emb_cond is not None:
        print(f"  [S2V] audio_emb shape: {audio_emb_cond.shape}")

    # Generate video
    # 确保 VAE 在 GPU 上（S2V 路径中可能被 offload 到 CPU）
    pipeline.vae.to(device=device)
    inference_kwargs = dict(
        noise=sampled_noise,
        text_prompts=prompts,
        return_latents=True,
        initial_latent=initial_latent,
        clip_fea=clip_fea,
        y=y_cond,
    )
    # S2V: 将音频 embedding 注入 pipeline 的 text_encoder，使其输出的 conditional_dict 包含音频信息
    # pipeline.inference() 内部构建 conditional_dict = text_encoder(text_prompts)，
    # 而 WanDiffusionWrapper.forward() 从 conditional_dict 读取 audio_emb_raw
    _original_text_encoder_forward = pipeline.text_encoder.forward
    def _text_encoder_with_audio(*args, **kwargs):
        cond_dict = _original_text_encoder_forward(*args, **kwargs)
        if audio_emb_cond is not None:
            cond_dict["audio_emb_raw"] = audio_emb_cond
        return cond_dict
    pipeline.text_encoder.forward = _text_encoder_with_audio
    # 推理（pipeline 内部会自动管理 text encoder 和 VAE 的 GPU offload）
    video, latents = pipeline.inference(**inference_kwargs)
    # 恢复原始 text_encoder
    pipeline.text_encoder.forward = _original_text_encoder_forward

    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu()
    all_video.append(current_video)
    num_generated_frames += latents.shape[1]

    # Final output video
    clean_latent = latents[0].cpu() 
    video = 255.0 * torch.cat(all_video, dim=1)

    # Clear VAE cache
    pipeline.vae.model.clear_cache()

    output_path = os.path.join(args.output_folder, f'{idx:06d}_{prompt[:60]}.mp4')
    write_video(output_path, video[0], fps=16)
    print(f"  [{idx:06d}] 已保存: {output_path}")
