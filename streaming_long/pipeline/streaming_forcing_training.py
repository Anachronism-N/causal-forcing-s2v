"""
Streaming Forcing Training Pipeline for Stage 3.5.

This pipeline extends the self-forcing approach to support streaming chunk-by-chunk
generation with persistent KV cache. Each chunk is generated using the self-forcing
denoising loop, and the KV cache carries temporal context across chunks.

Supports both framewise (num_frame_per_block=1) and I2V block-based (1+4*N) generation.
"""

from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional, Tuple
import torch
import torch.distributed as dist


class StreamingForcingTrainingPipeline:
    """Pipeline for streaming chunk-based training with persistent KV cache.

    Unlike RollingForcingTrainingPipeline which generates the entire sequence at once,
    this pipeline generates one chunk at a time, preserving KV cache state between
    chunks for temporal continuity across long sequences.
    """

    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=4,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = True,
                 last_step_only: bool = False,
                 context_noise: int = 0,
                 local_attn_size: int = -1,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]

        # Wan specific hyperparameters
        self.num_transformer_blocks = 30
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.independent_first_frame = independent_first_frame

        self.kv_cache_clean = None
        self.crossattn_cache = None
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only

        self.local_attn_size = local_attn_size

        # KV cache size: bounded by local_attn_size + chunk_size (21 frames)
        slice_last_frames = int(kwargs.get("slice_last_frames", 21))
        if self.local_attn_size > 0:
            self.kv_cache_size = (self.local_attn_size + slice_last_frames) * self.frame_seq_length
        else:
            # Global attention fallback
            self.kv_cache_size = slice_last_frames * self.frame_seq_length

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        if dist.is_initialized():
            dist.broadcast(indices, src=0)
        return indices.tolist()

    def generate_chunk_with_cache(
        self,
        noise: torch.Tensor,
        conditional_dict: dict,
        *,
        current_start_frame: int = 0,
        initial_latent: Optional[torch.Tensor] = None,
        requires_grad: bool = True,
        return_sim_step: bool = False,
    ) -> Tuple[torch.Tensor, Optional[int], Optional[int]]:
        """
        Generate a single chunk using self-forcing, preserving KV cache state.

        For the first chunk with I2V (independent_first_frame=True, initial_latent provided):
        - First caches the image latent (1 frame) via forward with timestep=0
        - Then generates remaining frames in blocks of num_frame_per_block
        - Returns only the generated frames (not the initial latent)

        For subsequent chunks:
        - All frames are generated in blocks of num_frame_per_block

        Args:
            noise: noise tensor [batch_size, chunk_frames, C, H, W]
            conditional_dict: dictionary of conditional information
            current_start_frame: start frame index in the full sequence
            initial_latent: image latent for first chunk [batch_size, 1, C, H, W]
            requires_grad: whether gradients are required
            return_sim_step: whether to return the simulation step info

        Returns:
            output: generated frames [batch_size, chunk_frames, C, H, W]
            denoised_timestep_from: starting denoise timestep
            denoised_timestep_to: ending denoise timestep
        """
        batch_size, chunk_frames, num_channels, height, width = noise.shape

        # Handle first chunk with independent first frame (I2V)
        is_first_chunk_i2v = (
            self.independent_first_frame
            and current_start_frame == 0
            and initial_latent is not None
        )

        if is_first_chunk_i2v:
            # Cache the image latent first (1 frame, timestep=0)
            timestep_zero = torch.zeros(
                [batch_size, 1], device=noise.device, dtype=torch.int64
            )
            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=initial_latent,
                    conditional_dict=conditional_dict,
                    timestep=timestep_zero,
                    kv_cache=self.kv_cache_clean,
                    crossattn_cache=self.crossattn_cache,
                    current_start=0,
                )
            # The image latent occupies frame 0; generated frames start at frame 1
            generation_start_frame = 1
        else:
            generation_start_frame = current_start_frame

        # Block decomposition for the noise frames
        assert chunk_frames % self.num_frame_per_block == 0, \
            f"chunk_frames ({chunk_frames}) must be divisible by num_frame_per_block ({self.num_frame_per_block})"
        num_blocks = chunk_frames // self.num_frame_per_block
        all_num_frames = [self.num_frame_per_block] * num_blocks

        # Prepare output tensor
        output = torch.zeros_like(noise)

        # Randomly select denoising steps (synced across ranks)
        num_denoising_steps = len(self.denoising_step_list)
        exit_flags = self.generate_and_sync_list(
            len(all_num_frames), num_denoising_steps, device=noise.device
        )

        # Determine gradient-enabled range
        if not requires_grad:
            start_gradient_frame_index = chunk_frames  # no gradients anywhere
        else:
            start_gradient_frame_index = 0  # gradients for all frames

        local_start_frame = 0

        # Set local attention size on the model
        if self.local_attn_size > 0:
            self.generator.model.local_attn_size = int(self.local_attn_size)
            self._set_all_modules_max_attention_size(int(self.local_attn_size))

        # Set block_length on all attention modules to match num_frame_per_block
        self._set_all_modules_block_length(self.num_frame_per_block)

        for block_index, current_num_frames in enumerate(all_num_frames):
            noisy_input = noise[:, local_start_frame:local_start_frame + current_num_frames]

            # Spatial denoising loop
            for step_idx, current_timestep in enumerate(self.denoising_step_list):
                exit_flag = (
                    step_idx == exit_flags[0]
                    if self.same_step_across_blocks
                    else step_idx == exit_flags[block_index]
                )

                timestep = torch.ones(
                    [batch_size, current_num_frames],
                    device=noise.device,
                    dtype=torch.int64
                ) * current_timestep

                if not exit_flag:
                    # Intermediate steps: no gradients
                    with torch.no_grad():
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache_clean,
                            crossattn_cache=self.crossattn_cache,
                            current_start=(generation_start_frame + local_start_frame) * self.frame_seq_length,
                        )

                        # Add noise for the next step
                        if step_idx < len(self.denoising_step_list) - 1:
                            next_timestep = self.denoising_step_list[step_idx + 1]
                            noisy_input = self.scheduler.add_noise(
                                denoised_pred.flatten(0, 1),
                                torch.randn_like(denoised_pred.flatten(0, 1)),
                                next_timestep * torch.ones(
                                    [batch_size * current_num_frames],
                                    device=noise.device, dtype=torch.long
                                ),
                            ).unflatten(0, denoised_pred.shape[:2])
                else:
                    # Final step: may require gradients
                    enable_grad = local_start_frame >= start_gradient_frame_index
                    context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
                    with context_manager:
                        _, denoised_pred = self.generator(
                            noisy_image_or_video=noisy_input,
                            conditional_dict=conditional_dict,
                            timestep=timestep,
                            kv_cache=self.kv_cache_clean,
                            crossattn_cache=self.crossattn_cache,
                            current_start=(generation_start_frame + local_start_frame) * self.frame_seq_length,
                        )
                    break

            # Record output
            output[:, local_start_frame:local_start_frame + current_num_frames] = denoised_pred

            # Update cache with context noise (detached from computation graph)
            context_timestep = torch.ones_like(timestep) * self.context_noise
            context_noisy = self.scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                context_timestep.flatten(0, 1),
            ).unflatten(0, denoised_pred.shape[:2])

            with torch.no_grad():
                self.generator(
                    noisy_image_or_video=context_noisy,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache_clean,
                    crossattn_cache=self.crossattn_cache,
                    current_start=(generation_start_frame + local_start_frame) * self.frame_seq_length,
                )

            local_start_frame += current_num_frames

        # Compute and return timestep information
        if not self.same_step_across_blocks:
            denoised_timestep_from, denoised_timestep_to = None, None
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0
            ).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0] + 1].cuda()).abs(), dim=0
            ).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0
            ).item()

        if return_sim_step:
            return output, denoised_timestep_from, denoised_timestep_to, exit_flags[0] + 1

        return output, denoised_timestep_from, denoised_timestep_to

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """Initialize a Per-GPU KV cache for the Wan model."""
        kv_cache_clean = []
        for _ in range(self.num_transformer_blocks):
            kv_cache_clean.append({
                "k": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, self.kv_cache_size, 12, 128], dtype=dtype, device=device),
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })
        self.kv_cache_clean = kv_cache_clean

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """Initialize a Per-GPU cross-attention cache for the Wan model."""
        crossattn_cache = []
        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, 12, 128], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache

    def clear_kv_cache(self):
        """Zero out all KV cache and cross-attention cache tensors without reallocating."""
        if getattr(self, "kv_cache_clean", None) is not None:
            for blk in self.kv_cache_clean:
                blk["k"].zero_()
                blk["v"].zero_()
                if "global_end_index" in blk:
                    blk["global_end_index"].zero_()
                if "local_end_index" in blk:
                    blk["local_end_index"].zero_()

        if getattr(self, "crossattn_cache", None) is not None:
            for blk in self.crossattn_cache:
                blk["k"].zero_()
                blk["v"].zero_()
                if "k_img" in blk:
                    blk["k_img"].zero_()
                if "v_img" in blk:
                    blk["v_img"].zero_()
                blk["is_init"] = False

    def _set_all_modules_max_attention_size(self, local_attn_size_value: int):
        """Set attention size policy across all model modules."""
        if int(local_attn_size_value) == -1:
            target_size = 32760
        else:
            target_size = int(local_attn_size_value) * self.frame_seq_length

        if hasattr(self.generator.model, "max_attention_size"):
            setattr(self.generator.model, "max_attention_size", target_size)

        for name, module in self.generator.model.named_modules():
            if hasattr(module, "max_attention_size"):
                try:
                    setattr(module, "max_attention_size", target_size)
                except Exception:
                    pass

    def _set_all_modules_block_length(self, num_frame_per_block: int):
        """Set block_length on all CausalWanSelfAttention modules to match num_frame_per_block."""
        target_block_length = num_frame_per_block * self.frame_seq_length
        for name, module in self.generator.model.named_modules():
            if hasattr(module, "block_length") and hasattr(module, "frame_length"):
                module.block_length = target_block_length
