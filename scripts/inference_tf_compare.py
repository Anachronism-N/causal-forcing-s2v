"""
TF-1 / TF-3 Comparison Inference Script.

Generates videos with and without TF-1/TF-3 schemes for side-by-side comparison.
Wraps the existing inference pipeline — does NOT modify any existing code.

Usage:
  # All modes with default (safe) parameters
  python scripts/inference_tf_compare.py \
      --config_path configs/r7_exp4_no_ema.yaml \
      --checkpoint_path /path/to/stage3/model.pt \
      --data_path test_model_perf \
      --output_folder outputs/tf_compare \
      --mode all \
      --lazy_heads_json outputs/attn_analysis_stage3/lazy_heads.json \
      --entropy_json outputs/attn_analysis_stage3/full_report.json

  # TF-1 with custom parameters
  python scripts/inference_tf_compare.py \
      --config_path configs/r7_exp4_no_ema.yaml \
      --checkpoint_path /path/to/stage3/model.pt \
      --data_path test_model_perf \
      --output_folder outputs/tf_compare \
      --mode tf1 \
      --lazy_heads_json outputs/attn_analysis_stage3/lazy_heads.json \
      --tf1_alpha 0.3 \
      --tf1_min_zscore -2.0 \
      --tf1_max_layer_fraction 0.34 \
      --tf1_min_timestep 500
"""

import argparse
import json
import os
import sys

# Ensure project root is on path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_DIR)
os.chdir(PROJECT_DIR)

import torch
from omegaconf import OmegaConf
from tqdm import tqdm
from torchvision import transforms
from torchvision.io import write_video
from einops import rearrange

from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
from utils.dataset import TextImagePairDataset
from utils.wan_wrapper import WanCLIPEncoder
from utils.misc import set_seed
from demo_utils.memory import cpu, gpu, get_cuda_free_memory_gb, DynamicSwapInstaller


def parse_args():
    parser = argparse.ArgumentParser(description="TF-1/TF-3 Comparison Inference")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True,
                        help="Directory with image/ and prompt/ subdirs")
    parser.add_argument("--output_folder", type=str, default="outputs/tf_compare")
    parser.add_argument("--num_output_frames", type=int, default=21)
    parser.add_argument("--seed", type=int, default=42)

    # TF scheme selection
    parser.add_argument("--mode", type=str, default="all",
                        choices=["baseline", "tf1", "tf3", "combined", "all"],
                        help="Which mode(s) to run")

    # TF-1 parameters
    parser.add_argument("--lazy_heads_json", type=str, default=None,
                        help="Path to lazy_heads.json from attention analysis")
    parser.add_argument("--num_preceding_layers", type=int, default=3,
                        help="Number of preceding layers for attention residual averaging")
    parser.add_argument("--tf1_alpha", type=float, default=0.3,
                        help="Blending weight: 0=no change, 1=full replacement (default: 0.3)")
    parser.add_argument("--tf1_min_zscore", type=float, default=-2.0,
                        help="Only replace heads with z_score <= this (more negative = more collapsed)")
    parser.add_argument("--tf1_max_layer_fraction", type=float, default=0.34,
                        help="Skip layers where collapsed fraction exceeds this (e.g. 0.34 = skip if >4/12)")
    parser.add_argument("--tf1_min_timestep", type=int, default=500,
                        help="Only apply TF-1 at timesteps <= this (skip high-noise steps)")

    # TF-3 parameters
    parser.add_argument("--entropy_json", type=str, default=None,
                        help="Path to full_report.json from attention analysis")
    parser.add_argument("--full_cache_threshold", type=float, default=6.5,
                        help="Entropy threshold: layers below this get reduced cache")
    parser.add_argument("--reduced_frames", type=int, default=8,
                        help="Reduced cache window size (in frames) for low-entropy layers")

    return parser.parse_args()


def build_modes(args):
    """Determine which modes to run."""
    if args.mode == "all":
        modes = ["baseline", "tf1", "tf3", "combined"]
    else:
        modes = [args.mode]

    # Validate required args per mode
    for m in modes:
        if m in ("tf1", "combined") and args.lazy_heads_json is None:
            raise ValueError(f"--lazy_heads_json is required for mode '{m}'")
        if m in ("tf3", "combined") and args.entropy_json is None:
            raise ValueError(f"--entropy_json is required for mode '{m}'")

    return modes


def enable_tf1(pipeline, args):
    """Enable TF-1 Attention Residuals with safe soft-blending parameters.

    Registers a forward pre-hook on the generator (WanDiffusionWrapper) that:
    1. Extracts the current timestep from the call kwargs
    2. Sets it on the manager (for timestep-gated application)
    3. Resets the residual buffer (so each forward pass is clean)
    """
    from wan.modules.attention_residuals import AttentionResidualManager
    mgr = AttentionResidualManager.from_lazy_heads_json(
        args.lazy_heads_json,
        num_preceding_layers=args.num_preceding_layers,
        alpha=args.tf1_alpha,
        min_zscore=args.tf1_min_zscore,
        max_layer_fraction=args.tf1_max_layer_fraction,
        min_timestep=args.tf1_min_timestep,
    )
    pipeline.generator.model.enable_attn_residuals(mgr)

    # Hook on the WanDiffusionWrapper (pipeline.generator), which receives
    # timestep as a kwarg. This hook fires once per denoising step.
    def _pre_hook(module, args, kwargs):
        timestep = kwargs.get("timestep", None)
        if timestep is not None:
            mgr.set_timestep(timestep)
        mgr.reset()

    handle = pipeline.generator.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    pipeline.generator._tf1_hook_handle = handle

    print(f"  [TF-1] {mgr.summary()}")
    return mgr


def disable_tf1(pipeline):
    """Disable TF-1 and remove the forward pre-hook."""
    handle = getattr(pipeline.generator, '_tf1_hook_handle', None)
    if handle is not None:
        handle.remove()
        pipeline.generator._tf1_hook_handle = None
    pipeline.generator.model.disable_attn_residuals()


def enable_tf3(pipeline, entropy_json, full_cache_threshold=6.5, reduced_frames=8):
    """Enable TF-3 Adaptive KV Cache on the pipeline's generator model."""
    with open(entropy_json) as f:
        report = json.load(f)
    entropy_profile = report["avg_entropy_per_layer"]
    pipeline.generator.model.configure_adaptive_kv_cache(
        entropy_profile,
        full_cache_threshold=full_cache_threshold,
        reduced_frames=reduced_frames,
    )
    adapted = sum(1 for b in pipeline.generator.model.blocks
                  if b.self_attn._adaptive_local_attn_size is not None)
    total = len(pipeline.generator.model.blocks)
    print(f"  [TF-3] Enabled: {adapted}/{total} layers with reduced cache "
          f"(threshold={full_cache_threshold}, reduced_frames={reduced_frames})")


def disable_tf3(pipeline):
    """Disable TF-3."""
    pipeline.generator.model.reset_adaptive_kv_cache()


def run_inference_for_mode(mode, pipeline, clip_encoder, dataloader, args, config):
    """Run inference for a single mode and save videos."""
    mode_dir = os.path.join(args.output_folder, mode)
    os.makedirs(mode_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Inference mode: {mode.upper()}")
    print(f"  Output: {mode_dir}")
    print(f"{'=' * 60}")

    # Enable TF schemes
    attn_res_mgr = None
    if mode in ("tf1", "combined"):
        attn_res_mgr = enable_tf1(pipeline, args)
    if mode in ("tf3", "combined"):
        enable_tf3(pipeline, args.entropy_json,
                   args.full_cache_threshold, args.reduced_frames)

    device = next(pipeline.generator.parameters()).device

    for i, batch_data in tqdm(enumerate(dataloader), total=len(dataloader),
                               desc=f"[{mode}]"):
        prompt = batch_data['prompts'][0]
        safe_name = prompt[:80].replace("/", "_").replace(" ", "_")
        output_path = os.path.join(mode_dir, f'{safe_name}.mp4')

        if os.path.exists(output_path):
            print(f"  Skip (exists): {output_path}")
            continue

        # --- Encode I2V conditions ---
        pipeline.vae.to(device=gpu)
        if clip_encoder is not None:
            clip_encoder._sync_clip_device_dtype(gpu)

        image = batch_data['image'].squeeze(0).unsqueeze(0).unsqueeze(2).to(
            device=gpu, dtype=torch.bfloat16)
        initial_latent = pipeline.vae.encode_to_latent(image).to(
            device=gpu, dtype=torch.bfloat16)

        num_noise_frames = args.num_output_frames - 1
        block_size = config.num_frame_per_block
        if num_noise_frames % block_size != 0:
            num_noise_frames = ((num_noise_frames + block_size - 1) // block_size) * block_size

        # Fix seed per sample so all modes use the same noise
        set_seed(args.seed + i)
        sampled_noise = torch.randn(
            [1, num_noise_frames, 16, 60, 104], device=device, dtype=torch.bfloat16)

        # CLIP + y conditions
        clip_fea = None
        y_cond = None
        if clip_encoder is not None:
            clip_image = batch_data['image'].squeeze(0).unsqueeze(0).to(
                device=gpu, dtype=torch.bfloat16)
            clip_fea = clip_encoder(clip_image)

            num_latent_frames = num_noise_frames + 1
            F = (num_latent_frames - 1) * 4 + 1
            lat_h, lat_w = 60, 104
            H_pixel, W_pixel = lat_h * 8, lat_w * 8

            ref_img = batch_data['image'].squeeze(0).to(
                device=gpu, dtype=torch.bfloat16)
            ref_resized = torch.nn.functional.interpolate(
                ref_img.unsqueeze(0), size=(H_pixel, W_pixel),
                mode='bicubic').squeeze(0)

            video_frames = torch.zeros(3, F, H_pixel, W_pixel,
                                       device=gpu, dtype=torch.bfloat16)
            video_frames[:, 0] = ref_resized

            img_latent = pipeline.vae.model.encode(
                video_frames.unsqueeze(0),
                [pipeline.vae.mean.to(device=gpu, dtype=torch.bfloat16),
                 (1.0 / pipeline.vae.std).to(device=gpu, dtype=torch.bfloat16)]
            ).to(dtype=torch.bfloat16).squeeze(0)

            msk = torch.ones(1, F, lat_h, lat_w,
                             device=gpu, dtype=torch.bfloat16)
            msk[:, 1:] = 0
            msk = torch.concat([
                torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1),
                msk[:, 1:]
            ], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
            msk = msk.transpose(1, 2)[0]

            y_cond = [torch.concat([msk, img_latent])]

        # Offload CLIP before generation (no longer needed)
        if clip_encoder is not None:
            clip_encoder._sync_clip_device_dtype(cpu)

        # For few-step pipeline, VAE must stay on GPU (it decodes internally).
        # For multi-step pipeline, offload VAE to free memory for KV cache.
        is_few_step = isinstance(pipeline, CausalInferencePipeline)
        if not is_few_step:
            pipeline.vae.to(cpu)
        torch.cuda.empty_cache()

        # --- Generate ---
        if is_few_step:
            # CausalInferencePipeline: few-step DMD inference, returns video directly
            video = pipeline.inference(
                noise=sampled_noise,
                text_prompts=[prompt],
                return_latents=False,
                initial_latent=initial_latent,
                clip_fea=clip_fea,
                y=y_cond,
            )
            # video is already in [0, 1] — pipeline internally applies
            # (video * 0.5 + 0.5).clamp(0, 1), do NOT normalize again
        else:
            # CausalDiffusionInferencePipeline: multi-step diffusion, return latents
            latents = pipeline.inference(
                noise=sampled_noise,
                text_prompts=[prompt],
                return_latents=False,
                initial_latent=initial_latent,
                return_video=False,
                clip_fea=clip_fea,
                y=y_cond,
            )
            # Decode latents to video
            pipeline.vae.to(device=gpu)
            video = pipeline.vae.decode_to_pixel(latents)
            video = (video * 0.5 + 0.5).clamp(0, 1)
            pipeline.vae.model.clear_cache()
            pipeline.vae.to(cpu)

        # --- Cleanup caches ---
        pipeline.kv_cache_pos = None
        pipeline.kv_cache_neg = None
        pipeline.crossattn_cache_pos = None
        pipeline.crossattn_cache_neg = None
        torch.cuda.empty_cache()

        # --- Save video ---
        video = rearrange(video, 'b t c h w -> b t h w c').cpu()
        video = (255.0 * video).to(torch.uint8)

        write_video(output_path, video[0], fps=16)
        print(f"  Saved: {output_path}")

    # Disable TF schemes after all samples
    if mode in ("tf1", "combined"):
        disable_tf1(pipeline)
    if mode in ("tf3", "combined"):
        disable_tf3(pipeline)


def main():
    args = parse_args()
    modes = build_modes(args)

    set_seed(args.seed)
    device = torch.device("cuda")
    torch.set_grad_enabled(False)

    print(f"Free VRAM: {get_cuda_free_memory_gb(gpu):.1f} GB")
    print(f"Modes to run: {modes}")

    # Print TF-1 parameters if applicable
    if any(m in ("tf1", "combined", "all") for m in modes):
        print(f"TF-1 params: alpha={args.tf1_alpha}, min_zscore={args.tf1_min_zscore}, "
              f"max_layer_fraction={args.tf1_max_layer_fraction}, "
              f"min_timestep={args.tf1_min_timestep}")

    # Load config
    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)

    # Initialize pipeline
    if hasattr(config, 'denoising_step_list'):
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)

    # Load checkpoint
    if args.checkpoint_path:
        state_dict = torch.load(args.checkpoint_path, map_location="cpu")
        key = 'generator'
        if key not in state_dict:
            key = 'generator_ema' if 'generator_ema' in state_dict else None
        gen_sd = state_dict[key] if key else state_dict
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
    # For 1.3B model with sufficient VRAM, keep everything on GPU directly.
    # DynamicSwapInstaller is only needed for 14B models on low-VRAM GPUs.
    free_vram = get_cuda_free_memory_gb(gpu)
    if free_vram < 40:
        print(f"Low VRAM ({free_vram:.1f} GB), using dynamic swap")
        DynamicSwapInstaller.install_model(pipeline.generator, device=gpu)
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        print(f"Sufficient VRAM ({free_vram:.1f} GB), keeping models on GPU")
        pipeline.generator.to(device=gpu)
        pipeline.text_encoder.to(device=gpu)
    pipeline.vae.to(device=gpu)

    # Load CLIP encoder
    clip_encoder = None
    clip_model_dir = getattr(config, "clip_model_dir", None)
    if clip_model_dir is None:
        model_name = getattr(config, "model_kwargs", {}).get(
            "model_name", "Wan2.1-I2V-14B-720P")
        clip_model_dir = f"wan_models/{model_name}"
    print(f"Loading CLIP encoder from {clip_model_dir}")
    clip_encoder = WanCLIPEncoder(model_dir=clip_model_dir)
    clip_encoder = clip_encoder.to(device=gpu, dtype=torch.bfloat16)
    clip_encoder.eval()

    # Load dataset
    transform = transforms.Compose([
        transforms.Resize((480, 832)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    dataset = TextImagePairDataset(args.data_path, transform=transform)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False)
    print(f"Dataset: {len(dataset)} samples")

    # Run each mode sequentially
    for mode in modes:
        run_inference_for_mode(mode, pipeline, clip_encoder, dataloader,
                               args, config)

    print(f"\nAll done! Results saved to {args.output_folder}/")
    print("Compare videos in subdirectories: " + ", ".join(modes))


if __name__ == "__main__":
    main()
