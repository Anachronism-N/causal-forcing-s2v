"""Exp P: Audio + Base model finetune (Stage 3.5 extended).

Two-phase progressive training on 1.3B model with flow matching denoising loss:
  Phase 1 (audio warmup): Only audio_proj + audio_cross_attn + norm_x trainable.
  Phase 2 (full finetune): Unfreeze base model with differential learning rate.

No teacher, no critic. Direct flow matching training on real video latents.
"""
import torch
import torch.nn as nn
import os
import time
from typing import Tuple, List, Dict

from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, WanCLIPEncoder
from utils.loss import get_denoising_loss
from utils.scheduler import FlowMatchScheduler


AUDIO_MODULE_KEYS = ('audio_proj', 'audio_cross_attn', 'norm_x')


def ft_log(message, rank=None):
    resolved_rank = os.environ.get("RANK", "?") if rank is None else rank
    if str(resolved_rank) == "0":
        print(
            f"[{time.strftime('%F %T')}] [S3.5-AudioFinetune] {message}",
            flush=True,
        )


class AudioFinetuneModel(nn.Module):
    """Two-phase audio finetune model.

    Phase 1: freeze base, train audio modules only.
    Phase 2: unfreeze base with differential LR.
    """

    def __init__(self, args, device):
        super().__init__()
        self.device = device
        self.args = args
        self.dtype = torch.bfloat16 if args.mixed_precision else torch.float32
        self.current_phase = 1

        # === Generator (with audio modules) ===
        model_kwargs = dict(getattr(args, "model_kwargs", {}))
        use_audio = getattr(args, "use_audio", True)
        assert use_audio, "AudioFinetuneModel requires use_audio=True"

        import json
        model_name = model_kwargs.get("model_name", "Wan2.1-Fun-1.3B-InP")
        config_path = os.path.join(f"wan_models/{model_name}", "config.json")
        with open(config_path, "r") as f:
            pretrained_config = json.load(f)
        model_init_kwargs = {
            "model_type": pretrained_config.get("model_type", "i2v"),
            "in_dim": pretrained_config.get("in_dim", 36),
            "dim": pretrained_config.get("dim", 1536),
            "ffn_dim": pretrained_config.get("ffn_dim", 8960),
            "freq_dim": pretrained_config.get("freq_dim", 256),
            "text_dim": pretrained_config.get("text_dim", 4096),
            "out_dim": pretrained_config.get("out_dim", 16),
            "num_heads": pretrained_config.get("num_heads", 12),
            "num_layers": pretrained_config.get("num_layers", 30),
            "text_len": pretrained_config.get("text_len", 512),
            "eps": pretrained_config.get("eps", 1e-6),
            "qk_norm": pretrained_config.get("qk_norm", True),
            "cross_attn_norm": pretrained_config.get("cross_attn_norm", True),
            "use_audio": True,
            "audio_hidden_size": getattr(args, "audio_hidden_size", 32),
        }
        model_kwargs["model_init_kwargs"] = model_init_kwargs

        self.generator = WanDiffusionWrapper(**model_kwargs, is_causal=True)
        ft_log(f"Generator created: {model_name} with audio modules")

        # Start in Phase 1: freeze everything, unfreeze audio only
        self._set_phase1()

        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        # === Text Encoder (always frozen) ===
        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        # === VAE (always frozen, for online encoding) ===
        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)

        # === CLIP Encoder (always frozen) ===
        clip_model_dir = getattr(args, "clip_model_dir", None)
        if clip_model_dir is None:
            clip_model_dir = getattr(args, "real_model_dir", "wan_models/Wan2.1-I2V-14B-480P")
        self.clip_encoder = WanCLIPEncoder(model_dir=clip_model_dir)
        self.clip_encoder.requires_grad_(False)

        # === Audio Encoder (always frozen) ===
        wav2vec_path = getattr(args, "wav2vec_path", "wan_models/chinese-wav2vec2-base")
        from wan.models.wav2vec import Wav2VecModel
        from transformers import Wav2Vec2FeatureExtractor
        self.audio_encoder = Wav2VecModel.from_pretrained(wav2vec_path)
        self.audio_encoder.feature_extractor._freeze_parameters()
        self.audio_encoder.requires_grad_(False)
        self.wav_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec_path)

        # === Scheduler ===
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)
        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        # === Denoising loss ===
        self.denoising_loss_func = get_denoising_loss(args.denoising_loss_type)()

        # === Training params ===
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.independent_first_frame = getattr(args, "independent_first_frame", False)

    def _is_audio_module(self, name: str) -> bool:
        """Check if a parameter name belongs to an audio module."""
        return any(k in name for k in AUDIO_MODULE_KEYS)

    def _set_phase1(self):
        """Phase 1: freeze base, train audio modules only."""
        self.current_phase = 1
        # Freeze everything first
        self.generator.model.requires_grad_(False)
        # Unfreeze audio modules
        audio_trainable = 0
        for name, module in self.generator.model.named_modules():
            if any(k in name for k in AUDIO_MODULE_KEYS):
                has_params = any(True for _ in module.parameters(recurse=False))
                if has_params or name.endswith(AUDIO_MODULE_KEYS):
                    module.requires_grad_(True)
                    audio_trainable += sum(
                        p.numel() for p in module.parameters() if p.requires_grad)
        ft_log(f"Phase 1: Audio trainable params: {audio_trainable / 1e6:.2f}M, "
               f"base frozen")

    def _set_phase2(self):
        """Phase 2: unfreeze base model + audio modules (all trainable)."""
        self.current_phase = 2
        # Unfreeze the entire generator model
        self.generator.model.requires_grad_(True)
        total_trainable = sum(
            p.numel() for p in self.generator.model.parameters() if p.requires_grad)
        audio_params = 0
        base_params = 0
        for name, p in self.generator.model.named_parameters():
            if p.requires_grad:
                if self._is_audio_module(name):
                    audio_params += p.numel()
                else:
                    base_params += p.numel()
        ft_log(f"Phase 2: Total trainable: {total_trainable / 1e6:.2f}M "
               f"(audio: {audio_params / 1e6:.2f}M, base: {base_params / 1e6:.2f}M)")

    def set_phase(self, phase: int):
        """Switch training phase."""
        if phase == 1:
            self._set_phase1()
        elif phase == 2:
            self._set_phase2()
        else:
            raise ValueError(f"Unknown phase: {phase}")

    def get_param_groups(self, audio_lr: float, base_lr: float) -> List[Dict]:
        """Return optimizer param groups with differential learning rates.

        Args:
            audio_lr: Learning rate for audio modules
            base_lr: Learning rate for base model (0 in phase 1)

        Returns:
            List of param group dicts for optimizer
        """
        audio_params = []
        base_params = []

        for name, p in self.generator.model.named_parameters():
            if not p.requires_grad:
                continue
            if self._is_audio_module(name):
                audio_params.append(p)
            else:
                base_params.append(p)

        groups = [
            {"params": audio_params, "lr": audio_lr, "name": "audio"},
        ]
        if base_params:
            groups.append(
                {"params": base_params, "lr": base_lr, "name": "base"},
            )

        ft_log(f"Param groups: audio={len(audio_params)} tensors "
               f"(lr={audio_lr}), base={len(base_params)} tensors (lr={base_lr})")
        return groups

    def forward(
        self,
        clean_latent: torch.Tensor,
        conditional_dict: dict,
    ) -> Tuple[torch.Tensor, dict]:
        """Single denoising step on real video latent with audio conditioning.

        Args:
            clean_latent: [B, F, C, H, W] real video latent
            conditional_dict: dict with prompt_embeds, clip_fea, y, audio_emb_raw

        Returns:
            loss: scalar denoising loss
            log_dict: dict with diagnostic info
        """
        batch_size, num_frame = clean_latent.shape[:2]

        # Sample random timestep
        timestep = torch.randint(
            self.min_step, self.max_step,
            [batch_size, 1], device=self.device, dtype=torch.long
        ).repeat(1, num_frame)

        # Apply timestep shift
        if self.timestep_shift > 1:
            timestep = self.timestep_shift * (timestep / 1000) / \
                (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000
        timestep = timestep.clamp(self.min_step, self.max_step)

        # Add noise to clean latent
        noise = torch.randn_like(clean_latent)
        noisy_latent = self.scheduler.add_noise(
            clean_latent.flatten(0, 1),
            noise.flatten(0, 1),
            timestep.flatten(0, 1)
        ).detach().unflatten(0, (batch_size, num_frame))

        # Generator forward
        flow_pred, x0_pred = self.generator(
            noisy_image_or_video=noisy_latent,
            conditional_dict=conditional_dict,
            timestep=timestep,
        )

        # Compute flow prediction loss
        loss = self.denoising_loss_func(
            x=clean_latent.flatten(0, 1),
            x_pred=x0_pred.flatten(0, 1),
            noise=noise.flatten(0, 1),
            noise_pred=None,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=timestep.flatten(0, 1),
            flow_pred=flow_pred.flatten(0, 1),
        )

        log_dict = {
            "denoising_loss": loss.detach(),
            "timestep": timestep.detach(),
            "phase": self.current_phase,
        }

        return loss, log_dict
