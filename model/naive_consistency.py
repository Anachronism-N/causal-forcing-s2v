import torch.nn.functional as F
from typing import Tuple
import torch
import random
from model.base import BaseModel
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper, WanCLIPEncoder
from utils.scheduler import FlowMatchScheduler
from pipeline import CausalDiffusionInferencePipeline
class NaiveConsistency(BaseModel):
    def __init__(self, args, device):
        super().__init__(args, device)
        print(args)
        # Models (generator, generator_ema, teacher, text_encoder, vae, clip_encoder)
        # are created in _initialize_models() called by BaseModel.__init__.
        # Do NOT create them again here to avoid 6x memory peak on 14B models.
        
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block
            self.generator_ema.model.num_frame_per_block = self.num_frame_per_block
            self.teacher.model.num_frame_per_block = self.num_frame_per_block
            
            
        # Note: checkpoint loading is handled by the Trainer to avoid
        # double-loading the 62GB checkpoint and OOM on 14B models.
                         
        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
            self.generator_ema.model.independent_first_frame = True
            self.teacher.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()

        # Step 2: Initialize all hyperparameters
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.guidance_scale = args.guidance_scale
        
        self.discrete_cd_N = getattr(args, "discrete_cd_N", 48)
        self.scheduler = FlowMatchScheduler(shift=5.0, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(num_inference_steps=self.discrete_cd_N, denoising_strength=1.0)
        self.scheduler.sigmas = self.scheduler.sigmas.to(device)
        
        self.pipeline = CausalDiffusionInferencePipeline(args, device=device, need_vae=False)
        self.pipeline.generator = self.teacher
        self.pipeline.text_encoder = self.text_encoder
        
    def _initialize_models(self, args, device):
        self.i2v = getattr(args, "i2v", False)
        
        self.generator = WanDiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=True)
        self.generator.model.requires_grad_(True)

        self.teacher = WanDiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=True)
        self.teacher.model.requires_grad_(False)

        self.generator_ema = WanDiffusionWrapper(**getattr(args, "model_kwargs", {}), is_causal=args.is_causal)
        self.generator_ema.model.requires_grad_(False)
        
        self.text_encoder = WanTextEncoder()
        self.text_encoder.requires_grad_(False)

        self.vae = WanVAEWrapper()
        self.vae.requires_grad_(False)
        
        # I2V: 初始化 CLIP 编码器
        if self.i2v:
            clip_model_dir = getattr(args, "clip_model_dir", None)
            model_name = getattr(args, "model_kwargs", {}).get("model_name", "Wan2.1-Fun-1.3B-InP")
            if clip_model_dir is None:
                clip_model_dir = f"wan_models/{model_name}"
            self.clip_encoder = WanCLIPEncoder(model_dir=clip_model_dir)
            self.clip_encoder.requires_grad_(False)
        else:
            self.clip_encoder = None
        
        self.scheduler = self.generator.get_scheduler()
        self.scheduler.timesteps = self.scheduler.timesteps.to(device)

        
        
    def generator_loss(
            self, 
            conditional_dict,
            unconditional_dict,
            clean_latent,
            ema_model
        ) -> Tuple[torch.Tensor, dict]:
        
        clean_latent=clean_latent.to(self.device).to(torch.bfloat16)
        batch_size, num_frames = clean_latent.shape[0], clean_latent.shape[1]
        timestep_idx = random.randrange(self.discrete_cd_N-1) 
        
        t=self.scheduler.timesteps[timestep_idx]
        
        timestep = t * \
            torch.ones([batch_size, num_frames], device=self.device, dtype=torch.bfloat16)
        
        noise = torch.randn_like(clean_latent).to(self.device)
        latent_t = self.scheduler.add_noise(clean_latent,noise=noise,timestep=t*torch.ones([1]).to(self.device)).to(torch.bfloat16)
        
        # I2V independent_first_frame: frame 0 is always clean
        if self.independent_first_frame:
            timestep[:, 0] = 0
            latent_t[:, 0:1] = clean_latent[:, 0:1]
        
        pipeline = CausalDiffusionInferencePipeline(self.args, device=self.device,generator=self.teacher,text_encoder=self.text_encoder)
        latent_t_next = []
        
        if self.independent_first_frame:
            # 1+4*5 I2V: frame 0 is reference, blocks are frames [1:5], [5:9], ..., [17:21]
            num_blocks = (num_frames - 1) // self.num_frame_per_block
            for block_idx in range(num_blocks):
                block_start = 1 + block_idx * self.num_frame_per_block
                block_end = block_start + self.num_frame_per_block
                # Context = frame 0 + all previously denoised blocks
                initial_latent = clean_latent[:, :block_start]
                latent_t_i = latent_t[:, block_start:block_end]
                
                latent_t_next_i = pipeline.inference_for_genuine_cd(
                    noisy_input=latent_t_i,
                    conditional_dict=conditional_dict,
                    unconditional_dict=unconditional_dict,
                    initial_latent=initial_latent,
                    timestep_idx=timestep_idx,
                    sampling_steps=self.discrete_cd_N,
                    chunksize=self.num_frame_per_block,
                    independent_first_frame=True
                )
                latent_t_next.append(latent_t_next_i)
            # Prepend frame 0 (clean, unchanged)
            latent_t_next = [clean_latent[:, 0:1]] + latent_t_next
        else:
            # Generic non-independent path: works for any num_frame_per_block
            num_blocks = num_frames // self.num_frame_per_block
            for block_idx in range(num_blocks):
                block_start = block_idx * self.num_frame_per_block
                block_end = block_start + self.num_frame_per_block
                if block_idx > 0:
                    initial_latent = clean_latent[:, :block_start]
                else:
                    initial_latent = None
                
                latent_t_i = latent_t[:, block_start:block_end]
                
                latent_t_next_i = pipeline.inference_for_genuine_cd(
                    noisy_input=latent_t_i,
                    conditional_dict=conditional_dict,
                    unconditional_dict=unconditional_dict,
                    initial_latent=initial_latent,
                    timestep_idx=timestep_idx,
                    sampling_steps=self.discrete_cd_N,
                    chunksize=self.num_frame_per_block
                )
                latent_t_next.append(latent_t_next_i)
                
        del pipeline
        import gc; gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        
        latent_t_next = torch.cat(latent_t_next, dim=1)
        
        
        
        
        t_next = self.scheduler.timesteps[timestep_idx + 1]
        timestep_next = t_next * \
            torch.ones([batch_size, num_frames], device=self.device, dtype=torch.bfloat16)
        if self.independent_first_frame:
            timestep_next[:, 0] = 0
        print(f't:{t}; t_next: {t_next}')
        
        # Run EMA forward BEFORE generator forward.
        # At this point, generator activations haven't been allocated yet,
        # so summon_full_params in copy_to won't OOM.
        with torch.no_grad():
            ema_model.copy_to(self.generator_ema)
            _, cm_pred_t_next = self.generator_ema(
                latent_t_next, conditional_dict, timestep_next, clean_x = clean_latent
            )
        
        _, cm_pred_t = self.generator(
            latent_t, conditional_dict, timestep, clean_x = clean_latent
        )
            
        with torch.enable_grad():
            if self.independent_first_frame:
                # Exclude frame 0 from loss (always clean, no learning signal)
                loss = F.mse_loss(cm_pred_t[:, 1:], cm_pred_t_next[:, 1:], reduction="mean")
            else:
                loss = F.mse_loss(cm_pred_t, cm_pred_t_next, reduction="mean")

        log_dict = {
            "unnormalized_loss": F.mse_loss(cm_pred_t, cm_pred_t_next, reduction='none').mean(dim=[1, 2, 3, 4]).detach(),
        }

        return loss, log_dict
