"""Exp H: Audio module pre-training trainer (Stage 3.5).

Trains audio_proj + audio_cross_attn + norm_x with denoising loss on real videos.
No teacher, no critic. Online VAE encoding of raw video pixels.
"""
import gc
import logging
import numpy as np
from utils.dataset import cycle
from utils.distributed import fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed
import torch.distributed as dist
from omegaconf import OmegaConf
from model.dmd_s2v_audio_pretrain import AudioPretrainModel, s35_log
import torch
import torch.nn.functional as TF_func
import wandb
import time
import os
from einops import rearrange


def debug_log(message, rank=None):
    resolved_rank = os.environ.get("RANK", "?") if rank is None else rank
    print(
        f"[{time.strftime('%F %T')}] [audio_pretrain pid={os.getpid()} rank={resolved_rank}] {message}",
        flush=True,
    )


class AudioPretrainTrainer:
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

        # === Model ===
        self.model = AudioPretrainModel(config, device=self.device)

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

            # Load with strict=False (audio modules may be missing)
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

                # Access generator model through FSDP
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

        # === Optimizer: only audio params ===
        audio_params = [p for p in self.model.generator.parameters() if p.requires_grad]
        debug_log(f"Optimizer: {len(audio_params)} param groups, "
                  f"{sum(p.numel() for p in audio_params)/1e6:.2f}M trainable params")
        self.optimizer = torch.optim.AdamW(
            audio_params,
            lr=config.lr,
            betas=(getattr(config, 'beta1', 0.9), getattr(config, 'beta2', 0.999)),
            weight_decay=getattr(config, 'weight_decay', 0.01)
        )

        # === Dataset ===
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

        self.max_grad_norm = getattr(config, "max_grad_norm_generator", 10.0)
        self.max_iters = int(config.max_iters) if getattr(config, "max_iters", None) is not None else None

        if self.is_main_process:
            self._print_summary()

    def _print_summary(self):
        def _count(model, trainable_only=False):
            if trainable_only:
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            return sum(p.numel() for p in model.parameters())

        debug_log("=" * 60)
        debug_log("Stage 3.5 Audio Pre-training Summary")
        debug_log("=" * 60)
        debug_log(f"Generator: {_count(self.model.generator)/1e6:.1f}M total, "
                  f"{_count(self.model.generator, True)/1e6:.2f}M trainable (audio only)")
        debug_log(f"Text Encoder: {_count(self.model.text_encoder)/1e6:.1f}M (frozen)")
        debug_log(f"LR: {self.config.lr}, Max iters: {self.max_iters}")
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1e9
            debug_log(f"GPU Memory: allocated={alloc:.2f}GB")
        debug_log("=" * 60)

    @torch.no_grad()
    def _encode_video_to_latent(self, video_frames):
        """Online VAE encode: [B, 3, T, H, W] -> [B, F_lat, 16, lat_h, lat_w].

        Args:
            video_frames: [B, 3, T, H, W] pixel values in [-1, 1] (from dataset)
        Returns:
            latent: [B, F_lat, 16, lat_h, lat_w]
        """
        # VAE encode_to_latent expects [B, 3, T, H, W] -> returns [B, F_lat, 16, lat_h, lat_w]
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

    def save(self):
        debug_log(f"Saving checkpoint at step {self.step}...")
        generator_state_dict = fsdp_state_dict(self.model.generator)

        state_dict = {"generator": generator_state_dict}

        if self.is_main_process:
            os.makedirs(os.path.join(self.output_path,
                        f"checkpoint_model_{self.step:06d}"), exist_ok=True)
            torch.save(state_dict, os.path.join(self.output_path,
                       f"checkpoint_model_{self.step:06d}", "model.pt"))
            debug_log(f"Model saved to {os.path.join(self.output_path, f'checkpoint_model_{self.step:06d}', 'model.pt')}")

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
        # Dataset returns "video_frames": [B, 3, T, H, W] pixel values in [-1, 1]
        video_frames = batch.get("video_frames", None)
        if video_frames is not None:
            # VAE encode expects [B, 3, T, H, W] (already in that format from dataloader)
            clean_latent = self._encode_video_to_latent(video_frames)
        else:
            clean_latent = batch.get("clean_latent", None)
            if clean_latent is not None:
                clean_latent = clean_latent.to(device=self.device, dtype=self.dtype)

        assert clean_latent is not None, \
            "AudioPretrainTrainer requires video_frames or clean_latent in batch"

        # === I2V conditions ===
        with torch.no_grad():
            ref_pixel_values = batch.get("ref_pixel_values", None)
            if ref_pixel_values is not None:
                # ref_pixel_values: [B, 3, H, W] from dataset
                ref_image = ref_pixel_values.squeeze(2) if ref_pixel_values.dim() == 5 else ref_pixel_values
                ref_image = ref_image.to(device=self.device, dtype=self.dtype)
            elif video_frames is not None:
                # Fallback: use first pixel frame as reference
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

        loss.backward()
        grad_norm = self.model.generator.clip_grad_norm_(self.max_grad_norm)
        log_dict["grad_norm"] = grad_norm

        if self.is_main_process and self.step % 10 == 0:
            elapsed = time.time() - step_t0
            debug_log(f"step={self.step} | loss={loss.item():.6f} "
                      f"grad_norm={grad_norm:.4f} "
                      f"elapsed={elapsed:.2f}s")

        return log_dict

    def train(self):
        start_step = self.step
        if self.is_main_process:
            debug_log(f"===== Stage 3.5 Audio Pre-training Start (max_iters={self.max_iters}) =====")

        while True:
            iter_t0 = time.time()

            self.optimizer.zero_grad(set_to_none=True)
            batch = next(self.dataloader)
            log_dict = self.fwdbwd_one_step(batch)
            self.optimizer.step()

            self.step += 1

            if self.is_main_process and self.step % 10 == 0:
                iter_elapsed = time.time() - iter_t0
                mem_alloc = torch.cuda.memory_allocated() / 1e9
                debug_log(f"step={self.step} | ITER {iter_elapsed:.2f}s | "
                          f"GPU: alloc={mem_alloc:.2f}GB")

            # Logging
            if self.is_main_process and not self.disable_wandb:
                wandb_dict = {
                    "denoising_loss": log_dict["denoising_loss"].mean().item(),
                    "grad_norm": log_dict["grad_norm"],
                }
                wandb.log(wandb_dict, step=self.step)

            # Save
            if (not self.config.no_save) and (self.step - start_step) > 0 and \
                    self.step % self.config.log_iters == 0:
                torch.cuda.empty_cache()
                self.save()
                torch.cuda.empty_cache()

            # GC
            gc_interval = getattr(self.config, 'gc_interval', 50)
            if self.step % gc_interval == 0:
                gc.collect()
                torch.cuda.empty_cache()

            # Stop condition
            if self.max_iters is not None and self.step >= self.max_iters:
                should_save = (not self.config.no_save) and (self.step - start_step) > 0 \
                    and self.step % self.config.log_iters != 0
                if should_save:
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                break

        if self.is_main_process:
            debug_log(f"===== Stage 3.5 Audio Pre-training Done (step={self.step}) =====")
