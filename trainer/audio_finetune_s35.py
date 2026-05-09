"""Exp P: Audio + Base model finetune trainer (Stage 3.5 extended).

Two-phase progressive training:
  Phase 1 (step 0 ~ unfreeze_base_step): audio modules only, higher LR
  Phase 2 (unfreeze_base_step ~ max_iters): full model, differential LR + cosine decay

Supports: gradient accumulation, checkpoint resume, cosine LR scheduler with warmup.
"""
import gc
import math
import logging
import numpy as np
from utils.dataset import cycle
from utils.distributed import fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model.dmd_s2v_audio_finetune import AudioFinetuneModel, ft_log
import torch
import torch.nn.functional as TF_func
import wandb
import time
import os
from einops import rearrange


def debug_log(message, rank=None):
    resolved_rank = os.environ.get("RANK", "?") if rank is None else rank
    print(
        f"[{time.strftime('%F %T')}] [audio_finetune pid={os.getpid()} rank={resolved_rank}] {message}",
        flush=True,
    )


class CosineWarmupScheduler:
    """Cosine decay with optional linear warmup. Per-group LR scaling."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        # Record base LR for each group
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self, current_step: int):
        """Update optimizer LR based on current step (relative to scheduler start)."""
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if current_step < self.warmup_steps:
                # Linear warmup
                lr = base_lr * (current_step + 1) / max(self.warmup_steps, 1)
            else:
                # Cosine decay
                progress = (current_step - self.warmup_steps) / max(
                    self.total_steps - self.warmup_steps, 1)
                progress = min(progress, 1.0)
                lr = base_lr * (self.min_lr_ratio + (1 - self.min_lr_ratio) *
                                0.5 * (1 + math.cos(math.pi * progress)))
            group["lr"] = lr


class AudioFinetuneTrainer:
    def __init__(self, config):
        self.config = config
        self.step = 0

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()

        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.disable_wandb = config.disable_wandb

        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()

        set_seed(config.seed + global_rank)

        if self.is_main_process and not self.disable_wandb:
            wandb.login(host=config.wandb_host, key=config.wandb_key)
            wandb.init(
                config=OmegaConf.to_container(config, resolve=True),
                name=config.config_name,
                mode="online",
                entity=config.wandb_entity,
                project=config.wandb_project,
                dir=config.wandb_save_dir
            )

        self.output_path = config.logdir

        # === Training phase params ===
        self.unfreeze_base_step = int(getattr(config, 'unfreeze_base_step', 5000))
        self.audio_lr = float(getattr(config, 'audio_lr', 1e-4))
        self.base_lr = float(getattr(config, 'base_lr', 2e-6))
        self.audio_lr_phase2 = float(getattr(config, 'audio_lr_phase2', 1e-5))
        self.warmup_steps = int(getattr(config, 'warmup_steps', 1000))
        self.lr_scheduler_type = getattr(config, 'lr_scheduler', 'cosine')
        self.gradient_accumulation_steps = int(
            getattr(config, 'gradient_accumulation_steps', 1))

        # === Model ===
        self.model = AudioFinetuneModel(config, device=self.device)

        # === FSDP wrap ===
        self.model.generator = fsdp_wrap(
            self.model.generator,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.generator_fsdp_wrap_strategy,
            cpu_offload=False
        )

        self.model.text_encoder = fsdp_wrap(
            self.model.text_encoder,
            sharding_strategy=config.sharding_strategy,
            mixed_precision=config.mixed_precision,
            wrap_strategy=config.text_encoder_fsdp_wrap_strategy,
            cpu_offload=getattr(config, "text_encoder_cpu_offload", False)
        )

        # CLIP + VAE: move to GPU (no FSDP needed, frozen)
        if self.model.clip_encoder is not None:
            self.model.clip_encoder = self.model.clip_encoder.to(
                device=self.device, dtype=self.dtype)
        self.model.vae = self.model.vae.to(
            device=self.device, dtype=self.dtype)

        # === Load Stage 3 checkpoint ===
        if getattr(config, "generator_ckpt", False):
            self._load_checkpoint(config)

        # === Optimizer: Phase 1 (audio only) ===
        self._build_optimizer_phase1()

        # === LR Scheduler for Phase 1 (no warmup, flat LR) ===
        self.lr_scheduler = None  # Phase 1 uses flat LR

        # === Dataset ===
        self._build_dataloader(config)

        self.max_grad_norm = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_iters = int(config.max_iters) if getattr(
            config, "max_iters", None) is not None else None

        # === Check for checkpoint resume ===
        self._try_resume(config)

        if self.is_main_process:
            self._print_summary()

    def _load_checkpoint(self, config):
        """Load Stage 3 generator checkpoint + optional InfiniteTalk audio_proj weights."""
        debug_log(f"Loading Stage 3 generator from {config.generator_ckpt}")
        state_dict = torch.load(config.generator_ckpt, map_location="cpu")
        if "generator" in state_dict:
            state_dict = state_dict["generator"]
            fixed = {}
            for k, v in state_dict.items():
                if k.startswith("model._fsdp_wrapped_module."):
                    k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                fixed[k] = v
            state_dict = fixed
        elif "model" in state_dict:
            state_dict = state_dict["model"]
        elif "generator_ema" in state_dict:
            gen_sd = state_dict["generator_ema"]
            fixed = {}
            for k, v in gen_sd.items():
                if k.startswith("model._fsdp_wrapped_module."):
                    k = k.replace("model._fsdp_wrapped_module.", "model.", 1)
                fixed[k] = v
            state_dict = fixed

        missing, unexpected = self.model.generator.load_state_dict(
            state_dict, strict=False
        )
        if missing:
            debug_log(f"Missing keys (audio modules, randomly initialized): {missing}")
        if unexpected:
            debug_log(f"Unexpected keys: {unexpected}")

        # Load AudioProjModel weights from InfiniteTalk
        infinitetalk_weight = getattr(config, 'infinitetalk_weight', None)
        if infinitetalk_weight and os.path.exists(infinitetalk_weight):
            from safetensors.torch import load_file as safe_load_file
            it_sd = safe_load_file(infinitetalk_weight)

            gen_model = self.model.generator.model
            if hasattr(gen_model, '_fsdp_wrapped_module'):
                gen_model = gen_model._fsdp_wrapped_module

            audio_sd = {}
            for k, v in it_sd.items():
                if k.startswith('audio_proj.'):
                    audio_sd[k] = v

            if audio_sd:
                ld_missing, _ = gen_model.load_state_dict(audio_sd, strict=False)
                actually_loaded = [k for k in audio_sd if k not in ld_missing]
                debug_log(f"Loaded {len(actually_loaded)} audio_proj keys from InfiniteTalk")
        else:
            debug_log("No InfiniteTalk weights found, audio_proj randomly initialized")

    def _build_optimizer_phase1(self):
        """Build optimizer for Phase 1: audio params only, flat LR."""
        param_groups = self.model.get_param_groups(
            audio_lr=self.audio_lr, base_lr=0.0)
        # Filter out empty groups
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        self.optimizer = torch.optim.AdamW(
            param_groups,
            betas=(getattr(self.config, 'beta1', 0.9),
                   getattr(self.config, 'beta2', 0.999)),
            weight_decay=getattr(self.config, 'weight_decay', 0.01)
        )
        debug_log(f"Phase 1 optimizer built: {len(param_groups)} groups, "
                  f"audio_lr={self.audio_lr}")

    def _build_optimizer_phase2(self):
        """Build optimizer for Phase 2: differential LR + cosine decay."""
        param_groups = self.model.get_param_groups(
            audio_lr=self.audio_lr_phase2, base_lr=self.base_lr)
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        self.optimizer = torch.optim.AdamW(
            param_groups,
            betas=(getattr(self.config, 'beta1', 0.9),
                   getattr(self.config, 'beta2', 0.999)),
            weight_decay=getattr(self.config, 'weight_decay', 0.01)
        )
        # Build cosine scheduler for Phase 2
        phase2_total_steps = self.max_iters - self.unfreeze_base_step if self.max_iters else 100000
        if self.lr_scheduler_type == 'cosine':
            self.lr_scheduler = CosineWarmupScheduler(
                self.optimizer,
                warmup_steps=self.warmup_steps,
                total_steps=phase2_total_steps,
                min_lr_ratio=getattr(self.config, 'min_lr_ratio', 0.1),
            )
        else:
            self.lr_scheduler = None

        debug_log(f"Phase 2 optimizer built: {len(param_groups)} groups, "
                  f"audio_lr={self.audio_lr_phase2}, base_lr={self.base_lr}, "
                  f"warmup={self.warmup_steps}, cosine_decay over {phase2_total_steps} steps")

    def _build_dataloader(self, config):
        """Build dataset and dataloader."""
        from utils.dataset_s2v import TextVideoAudioPairDataset
        data_config = getattr(config, 'data', None)
        if data_config is not None:
            dataset = TextVideoAudioPairDataset(
                path=data_config.get('path', getattr(config, 'data_path', '')),
                wav2vec_path=data_config.get('wav2vec_path', getattr(config, 'wav2vec_path', '')),
                target_area=data_config.get('target_area', [832, 480]),
                teacher_len=data_config.get('teacher_len', 21),
                fps=data_config.get('fps', 16),
                audio_drop_ratio=data_config.get('audio_drop_ratio', 0.1),
            )
        else:
            dataset = TextVideoAudioPairDataset(
                path=getattr(config, 'data_path', ''),
                wav2vec_path=getattr(config, 'wav2vec_path', ''),
                teacher_len=21,
                fps=16,
            )
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            sampler=sampler,
            num_workers=8)
        if dist.get_rank() == 0:
            print("DATASET SIZE %d" % len(dataset))
        self.dataloader = cycle(dataloader)

    def _try_resume(self, config):
        """Try to resume from a checkpoint (loads step + optimizer state)."""
        resume_path = getattr(config, 'resume_from', None)
        if not resume_path:
            return
        if not os.path.exists(resume_path):
            debug_log(f"Resume path not found: {resume_path}, starting from scratch")
            return

        debug_log(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu")

        # Restore step
        self.step = ckpt.get("step", 0)
        debug_log(f"Resumed at step {self.step}")

        # Determine which phase we should be in
        if self.step >= self.unfreeze_base_step:
            self.model.set_phase(2)
            self._build_optimizer_phase2()

        # Restore optimizer state
        if "optimizer" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
                debug_log("Optimizer state restored")
            except Exception as e:
                debug_log(f"Failed to restore optimizer state: {e}, using fresh optimizer")

    def _print_summary(self):
        def _count(model, trainable_only=False):
            if trainable_only:
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            return sum(p.numel() for p in model.parameters())

        debug_log("=" * 60)
        debug_log("Stage 3.5 Audio Finetune (Two-Phase) Summary")
        debug_log("=" * 60)
        debug_log(f"Generator: {_count(self.model.generator)/1e6:.1f}M total, "
                  f"{_count(self.model.generator, True)/1e6:.2f}M trainable")
        debug_log(f"Text Encoder: {_count(self.model.text_encoder)/1e6:.1f}M (frozen)")
        debug_log(f"Phase 1: audio_lr={self.audio_lr}, steps=0~{self.unfreeze_base_step}")
        debug_log(f"Phase 2: audio_lr={self.audio_lr_phase2}, base_lr={self.base_lr}, "
                  f"steps={self.unfreeze_base_step}~{self.max_iters}")
        debug_log(f"Warmup: {self.warmup_steps} steps, LR scheduler: {self.lr_scheduler_type}")
        debug_log(f"Gradient accumulation: {self.gradient_accumulation_steps}")
        debug_log(f"Max iters: {self.max_iters}")
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1e9
            debug_log(f"GPU Memory: allocated={alloc:.2f}GB")
        debug_log("=" * 60)

    @torch.no_grad()
    def _encode_video_to_latent(self, video_frames):
        """Online VAE encode: [B, 3, T, H, W] -> [B, F_lat, 16, lat_h, lat_w]."""
        video_frames = video_frames.to(device=self.device, dtype=self.dtype)
        latent = self.model.vae.encode_to_latent(video_frames)
        return latent

    @torch.no_grad()
    def _encode_i2v_conditions(self, ref_image, image_or_video_shape, batch_size):
        """Encode I2V conditions: CLIP features + y (mask + image latent)."""
        ref_image = ref_image.to(device=self.device, dtype=self.dtype)
        clip_fea = self.model.clip_encoder(ref_image)

        lat_h, lat_w = image_or_video_shape[3], image_or_video_shape[4]
        num_latent_frames = image_or_video_shape[1]
        F_pixel = (num_latent_frames - 1) * 4 + 1
        H_pixel = lat_h * 8
        W_pixel = lat_w * 8

        ref_resized = TF_func.interpolate(
            ref_image, size=(H_pixel, W_pixel), mode='bicubic')

        y_list = []
        for b in range(batch_size):
            video_frames = torch.zeros(
                3, F_pixel, H_pixel, W_pixel,
                device=self.device, dtype=self.dtype)
            video_frames[:, 0] = ref_resized[b]

            img_latent = self.model.vae.model.encode(
                video_frames.unsqueeze(0),
                [self.model.vae.mean.to(device=self.device, dtype=self.dtype),
                 (1.0 / self.model.vae.std).to(device=self.device, dtype=self.dtype)]
            ).float().squeeze(0)

            msk = torch.ones(1, F_pixel, lat_h, lat_w, device=self.device, dtype=self.dtype)
            msk[:, 1:] = 0
            msk = torch.concat([
                torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1),
                msk[:, 1:]
            ], dim=1)
            msk = msk.view(1, msk.shape[1] // 4, 4, lat_h, lat_w)
            msk = msk.transpose(1, 2)[0]

            y_i = torch.concat([msk, img_latent])
            y_list.append(y_i)

        return clip_fea, y_list

    def save(self, save_optimizer=True):
        """Save checkpoint with generator state, step, and optionally optimizer state."""
        debug_log(f"Saving checkpoint at step {self.step}...")
        generator_state_dict = fsdp_state_dict(self.model.generator)

        state_dict = {
            "generator": generator_state_dict,
            "step": self.step,
            "phase": self.model.current_phase,
        }

        if save_optimizer:
            state_dict["optimizer"] = self.optimizer.state_dict()

        if self.is_main_process:
            ckpt_dir = os.path.join(
                self.output_path, f"checkpoint_model_{self.step:06d}")
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(state_dict, os.path.join(ckpt_dir, "model.pt"))
            debug_log(f"Model saved to {os.path.join(ckpt_dir, 'model.pt')}")

    def _switch_to_phase2(self):
        """Transition from Phase 1 to Phase 2."""
        debug_log("=" * 40)
        debug_log(f"PHASE TRANSITION: Phase 1 -> Phase 2 at step {self.step}")
        debug_log("Unfreezing base model parameters...")
        debug_log("=" * 40)

        # Save Phase 1 checkpoint before transition
        self.save(save_optimizer=False)

        # Unfreeze base model
        self.model.set_phase(2)

        # Rebuild optimizer with differential LR
        self._build_optimizer_phase2()

        debug_log("Phase 2 active: base model + audio modules trainable")

    def fwdbwd_one_step(self, batch):
        self.model.eval()  # no dropout etc.
        step_t0 = time.time()

        text_prompts = batch["prompts"]
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size

        # === Text encoding ===
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)

        # === Online VAE encode of video pixels ===
        video_frames = batch.get("video_frames", None)
        if video_frames is not None:
            clean_latent = self._encode_video_to_latent(video_frames)
        else:
            clean_latent = batch.get("clean_latent", None)
            if clean_latent is not None:
                clean_latent = clean_latent.to(device=self.device, dtype=self.dtype)

        assert clean_latent is not None, \
            "AudioFinetuneTrainer requires video_frames or clean_latent in batch"

        # === I2V conditions ===
        with torch.no_grad():
            ref_pixel_values = batch.get("ref_pixel_values", None)
            if ref_pixel_values is not None:
                ref_image = ref_pixel_values.squeeze(2) if ref_pixel_values.dim() == 5 else ref_pixel_values
                ref_image = ref_image.to(device=self.device, dtype=self.dtype)
            elif video_frames is not None:
                vf = video_frames.to(device=self.device, dtype=self.dtype)
                ref_image = vf[:, :, 0]  # [B, 3, T, H, W] -> [B, 3, H, W]
            else:
                ref_image = None

            if ref_image is not None:
                clip_fea, y_list = self._encode_i2v_conditions(
                    ref_image, image_or_video_shape, batch_size)
                conditional_dict["clip_fea"] = clip_fea
                conditional_dict["y"] = y_list

        # === Audio conditioning ===
        audio_emb_raw = batch.get("audio_emb", None)
        if audio_emb_raw is not None:
            audio_emb_raw = audio_emb_raw.to(device=self.device, dtype=self.dtype)
            conditional_dict["audio_emb_raw"] = audio_emb_raw
        else:
            conditional_dict["audio_emb_raw"] = None

        # === Forward + loss ===
        loss, log_dict = self.model(
            clean_latent=clean_latent.to(self.dtype),
            conditional_dict=conditional_dict,
        )

        # Scale loss for gradient accumulation
        if self.gradient_accumulation_steps > 1:
            loss = loss / self.gradient_accumulation_steps

        loss.backward()

        if self.is_main_process and self.step % 10 == 0:
            elapsed = time.time() - step_t0
            phase = self.model.current_phase
            debug_log(f"step={self.step} | phase={phase} | "
                      f"loss={log_dict['denoising_loss'].mean().item():.6f} "
                      f"elapsed={elapsed:.2f}s")

        return log_dict

    def train(self):
        start_step = self.step
        if self.is_main_process:
            debug_log(f"===== Stage 3.5 Audio Finetune Start "
                      f"(max_iters={self.max_iters}, unfreeze_at={self.unfreeze_base_step}) =====")

        accum_count = 0

        while True:
            iter_t0 = time.time()

            # === Phase transition check ===
            if self.model.current_phase == 1 and self.step >= self.unfreeze_base_step:
                self._switch_to_phase2()

            # === Gradient accumulation loop ===
            if accum_count == 0:
                self.optimizer.zero_grad(set_to_none=True)

            batch = next(self.dataloader)
            log_dict = self.fwdbwd_one_step(batch)
            accum_count += 1

            if accum_count >= self.gradient_accumulation_steps:
                # Clip gradients and step
                grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
                self.optimizer.step()

                # LR scheduler step (Phase 2 only)
                if self.lr_scheduler is not None and self.model.current_phase == 2:
                    phase2_step = self.step - self.unfreeze_base_step
                    self.lr_scheduler.step(phase2_step)

                accum_count = 0
                self.step += 1

                # === Logging ===
                if self.is_main_process and self.step % 10 == 0:
                    iter_elapsed = time.time() - iter_t0
                    mem_alloc = torch.cuda.memory_allocated() / 1e9
                    current_lrs = {g.get("name", f"g{i}"): g["lr"]
                                   for i, g in enumerate(self.optimizer.param_groups)}
                    debug_log(f"step={self.step} | phase={self.model.current_phase} | "
                              f"ITER {iter_elapsed:.2f}s | "
                              f"GPU: alloc={mem_alloc:.2f}GB | "
                              f"LRs: {current_lrs} | "
                              f"grad_norm={grad_norm:.4f}")

                if self.is_main_process and not self.disable_wandb:
                    wandb_dict = {
                        "denoising_loss": log_dict["denoising_loss"].mean().item(),
                        "grad_norm": grad_norm,
                        "phase": self.model.current_phase,
                    }
                    for i, g in enumerate(self.optimizer.param_groups):
                        name = g.get("name", f"group_{i}")
                        wandb_dict[f"lr_{name}"] = g["lr"]
                    wandb.log(wandb_dict, step=self.step)

                # === Save ===
                if (not self.config.no_save) and (self.step - start_step) > 0 and \
                        self.step % self.config.log_iters == 0:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()

                # === GC ===
                gc_interval = getattr(self.config, 'gc_interval', 50)
                if self.step % gc_interval == 0:
                    gc.collect()
                    torch.cuda.empty_cache()

                # === Stop condition ===
                if self.max_iters is not None and self.step >= self.max_iters:
                    should_save = (not self.config.no_save) and (self.step - start_step) > 0 \
                        and self.step % self.config.log_iters != 0
                    if should_save:
                        torch.cuda.empty_cache()
                        self.save()
                        torch.cuda.empty_cache()
                    break

        if self.is_main_process:
            debug_log(f"===== Stage 3.5 Audio Finetune Done (step={self.step}) =====")
