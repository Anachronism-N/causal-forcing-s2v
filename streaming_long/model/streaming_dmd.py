"""
Streaming DMD Model Wrapper for Stage 3.5.

This module manages the streaming generation state and provides chunk-level
DMD loss computation. It wraps the existing DMD model and coordinates
chunk generation, overlap management, and gradient control.

Supports I2V (image-to-video) with independent_first_frame and 1+4*N structure.
"""

import time
import torch
import torch.distributed as dist
from typing import Tuple, Dict, Any, Optional
from einops import rearrange

from pipeline.streaming_forcing_training import StreamingForcingTrainingPipeline


class StreamingDMDModel:
    """Streaming wrapper around the DMD model for long-time extrapolation training.

    Manages:
    1. Streaming generation state (current position, previous frames)
    2. KV cache persistence across chunks
    3. Overlap frame management for temporal continuity (4-frame block aligned)
    4. Per-chunk DMD loss computation with gradient masking
    5. I2V visual conditioning (clip_fea, y, image_latent)
    """

    def __init__(self, base_model, config):
        """
        Args:
            base_model: underlying DMD model instance
            config: configuration object with streaming settings
        """
        self.base_model = base_model
        self.config = config
        self.device = base_model.device
        self.dtype = base_model.dtype
        self.image_or_video_shape = getattr(config, 'image_or_video_shape', None)

        # Streaming config
        self.chunk_size = getattr(config, "streaming_chunk_size", 21)
        self.max_length = getattr(config, "streaming_max_length", 240)
        self.min_new_frame = getattr(config, "streaming_min_new_frame", 20)

        # Model components from base DMD
        self.generator = base_model.generator
        self.fake_score = base_model.fake_score
        self.scheduler = base_model.scheduler
        self.denoising_loss_func = base_model.denoising_loss_func

        # Model config
        self.num_frame_per_block = base_model.num_frame_per_block
        self.frame_seq_length = 1560
        self.independent_first_frame = getattr(config, "independent_first_frame", False)
        self.i2v = getattr(config, "i2v", False)

        # Initialize streaming inference pipeline
        self._initialize_streaming_pipeline()

        # State
        self.reset_state()

    def _initialize_streaming_pipeline(self):
        """Create the streaming forcing training pipeline."""
        local_attn_size = getattr(self.config, "model_kwargs", {}).get("local_attn_size", -1) \
            if hasattr(self.config, "model_kwargs") else -1
        sink_size = getattr(self.config, "model_kwargs", {}).get("sink_size", 0) \
            if hasattr(self.config, "model_kwargs") else 0

        # Set sink_size on the generator model
        if sink_size > 0:
            self.generator.model.sink_size = sink_size

        self.inference_pipeline = StreamingForcingTrainingPipeline(
            denoising_step_list=self.base_model.denoising_step_list,
            scheduler=self.scheduler,
            generator=self.generator,
            num_frame_per_block=self.num_frame_per_block,
            independent_first_frame=self.independent_first_frame,
            same_step_across_blocks=getattr(self.config, "same_step_across_blocks", True),
            last_step_only=getattr(self.config, "last_step_only", False),
            context_noise=getattr(self.config, "context_noise", 0),
            local_attn_size=local_attn_size,
            slice_last_frames=self.chunk_size,
        )

    def reset_state(self):
        """Reset streaming state for a new sequence."""
        self.state = {
            "current_length": 0,
            "conditional_info": None,
            "previous_frames": None,
            "temp_max_length": None,
            "image_latent": None,
            "first_chunk_done": False,
        }
        if hasattr(self, 'inference_pipeline'):
            self.inference_pipeline.clear_kv_cache()

    def setup_sequence(
        self,
        conditional_dict: Dict,
        unconditional_dict: Dict,
        temp_max_length: Optional[int] = None,
        image_latent: Optional[torch.Tensor] = None,
    ):
        """Set up a new streaming sequence.

        Args:
            conditional_dict: text embeddings (and clip_fea/y for I2V)
            unconditional_dict: negative prompt embeddings
            temp_max_length: max length for this sequence (defaults to self.max_length)
            image_latent: first frame VAE latent [B, 1, C, H, W] for I2V
        """
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        batch_size = self.image_or_video_shape[0]

        # Initialize caches if needed
        if self.inference_pipeline.kv_cache_clean is None:
            self.inference_pipeline._initialize_kv_cache(
                batch_size=batch_size,
                dtype=self.dtype,
                device=self.device
            )
        if self.inference_pipeline.crossattn_cache is None:
            self.inference_pipeline._initialize_crossattn_cache(
                batch_size=batch_size,
                dtype=self.dtype,
                device=self.device
            )

        # Reset state
        self.reset_state()
        self.state["temp_max_length"] = temp_max_length if temp_max_length is not None else self.max_length

        # Save conditional information
        self.state["conditional_info"] = {
            "conditional_dict": conditional_dict,
            "unconditional_dict": unconditional_dict,
        }

        # Save image latent for first chunk I2V generation
        if image_latent is not None:
            self.state["image_latent"] = image_latent.to(device=self.device, dtype=self.dtype)

    def can_generate_more(self) -> bool:
        """Check whether more chunks can be generated."""
        current_length = self.state["current_length"]
        temp_max_length = self.state.get("temp_max_length", self.max_length)
        return current_length < temp_max_length and \
               (current_length + self.min_new_frame) <= temp_max_length

    def generate_next_chunk(self, requires_grad: bool = True) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Generate the next chunk with overlap management.

        For I2V first chunk (independent_first_frame=True):
        - Generates [1 image_latent + 20 video frames] = 21 frames
        - noise = [B, 20, C, H, W] (5 blocks of 4)
        - Pipeline caches image_latent first, then generates 20 frames
        - Full chunk for loss = [image_latent, 20 generated] = 21 frames

        For subsequent chunks:
        - new_frames must be multiple of num_frame_per_block (4)
        - overlap must be multiple of num_frame_per_block (4)
        - Full chunk for loss = [1 re-encoded boundary + overlap + new]

        Args:
            requires_grad: whether gradients are required for this chunk

        Returns:
            full_chunk: the chunk for loss computation
            info: metadata dict with gradient_mask, timestep info, etc.
        """
        if not self.can_generate_more():
            raise ValueError("Cannot generate more chunks")

        current_length = self.state["current_length"]
        batch_size = self.image_or_video_shape[0]

        is_first_chunk = not self.state["first_chunk_done"]
        is_first_i2v = is_first_chunk and self.independent_first_frame and self.state["image_latent"] is not None

        if is_first_i2v:
            return self._generate_first_chunk_i2v(requires_grad)
        else:
            return self._generate_subsequent_chunk(requires_grad)

    def _generate_first_chunk_i2v(self, requires_grad: bool) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Generate the first chunk for I2V: [1 image_latent + 20 generated frames] = 21.

        The pipeline will:
        1. Cache the image latent (1 frame) via forward with timestep=0
        2. Generate 20 frames in 5 blocks of 4
        """
        batch_size = self.image_or_video_shape[0]
        image_latent = self.state["image_latent"]
        conditional_dict = self.state["conditional_info"]["conditional_dict"]

        # Generate noise for the video frames (chunk_size - 1 = 20 frames for 1+4*5)
        num_video_frames = self.chunk_size - 1  # 20 frames
        assert num_video_frames % self.num_frame_per_block == 0, \
            f"video frames ({num_video_frames}) must be divisible by num_frame_per_block ({self.num_frame_per_block})"

        noise_chunk = torch.randn(
            [batch_size, num_video_frames, *self.image_or_video_shape[2:]],
            device=self.device,
            dtype=self.dtype
        )

        # Pipeline handles: cache image_latent + generate 20 frames
        generated_video_frames, denoised_timestep_from, denoised_timestep_to = \
            self.inference_pipeline.generate_chunk_with_cache(
                noise=noise_chunk,
                conditional_dict=conditional_dict,
                current_start_frame=0,
                initial_latent=image_latent,
                requires_grad=requires_grad,
            )

        # Build full chunk: [image_latent, 20 generated frames] = 21 frames
        full_chunk = torch.cat([image_latent, generated_video_frames], dim=1)

        # Save the last chunk_size frames for overlap
        frames_to_save = full_chunk.detach().clone()[:, -self.chunk_size:, ...]

        # Gradient mask: all frames get gradients for first chunk
        gradient_mask = torch.ones_like(full_chunk, dtype=torch.bool)

        # Update state: image_latent counts as frame 0, generated frames are 1-20
        # Total frames added to sequence = 1 (image) + num_video_frames
        self.state["current_length"] = 1 + num_video_frames  # = 21
        self.state["previous_frames"] = frames_to_save
        self.state["first_chunk_done"] = True

        info = {
            "denoised_timestep_from": denoised_timestep_from,
            "denoised_timestep_to": denoised_timestep_to,
            "chunk_start_frame": 0,
            "chunk_frames": full_chunk.shape[1],
            "new_frames_generated": 1 + num_video_frames,
            "current_length": self.state["current_length"],
            "gradient_mask": gradient_mask,
            "overlap_frames_used": 0,
            "is_first_chunk": True,
        }

        return full_chunk, info

    def _generate_subsequent_chunk(self, requires_grad: bool) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Generate a subsequent chunk with 4-frame-aligned overlap.

        Overlap and new frames are both multiples of num_frame_per_block.
        Full chunk for loss = [1 re-encoded boundary + overlap + new] or just [new] if no overlap.
        """
        current_length = self.state["current_length"]
        batch_size = self.image_or_video_shape[0]
        conditional_dict = self.state["conditional_info"]["conditional_dict"]

        previous_frames = self.state.get("previous_frames")
        block_size = self.num_frame_per_block

        if previous_frames is not None:
            # Determine new frames: must be multiple of block_size
            max_new_frames = min(
                self.state["temp_max_length"] - current_length,
                self.chunk_size
            )
            # Round down to multiple of block_size
            max_new_frames = (max_new_frames // block_size) * block_size

            possible_new_frames = list(range(
                self.min_new_frame,
                max_new_frames + 1,
                block_size
            ))
            if not possible_new_frames:
                possible_new_frames = [self.min_new_frame]

            # Sync random selection across ranks
            if dist.is_initialized():
                if dist.get_rank() == 0:
                    import random
                    selected_idx = random.randint(0, len(possible_new_frames) - 1)
                else:
                    selected_idx = 0
                selected_idx_tensor = torch.tensor(selected_idx, device=self.device, dtype=torch.int32)
                dist.broadcast(selected_idx_tensor, src=0)
                selected_idx = selected_idx_tensor.item()
            else:
                import random
                selected_idx = random.randint(0, len(possible_new_frames) - 1)

            new_frames_to_generate = possible_new_frames[selected_idx]
        else:
            # No previous frames (first chunk without I2V, or fallback)
            new_frames_to_generate = self.chunk_size
            if self.independent_first_frame:
                # Non-I2V first chunk with independent first frame
                new_frames_to_generate = self.chunk_size - 1
            # Ensure multiple of block_size
            new_frames_to_generate = (new_frames_to_generate // block_size) * block_size

        # Sample noise for new frames
        noise_chunk = torch.randn(
            [batch_size, new_frames_to_generate, *self.image_or_video_shape[2:]],
            device=self.device,
            dtype=self.dtype
        )

        # Generate new frames
        generated_new_frames, denoised_timestep_from, denoised_timestep_to = \
            self.inference_pipeline.generate_chunk_with_cache(
                noise=noise_chunk,
                conditional_dict=conditional_dict,
                current_start_frame=current_length,
                requires_grad=requires_grad,
            )

        # Build full chunk for loss computation
        if previous_frames is not None:
            # Overlap: use remaining frames from previous chunk to fill up to chunk_size
            total_available_for_loss = new_frames_to_generate
            overlap_frames_to_use = min(
                self.chunk_size - new_frames_to_generate,
                previous_frames.shape[1]
            )
            # Align overlap to block_size boundary
            overlap_frames_to_use = (overlap_frames_to_use // block_size) * block_size

            if overlap_frames_to_use > 0:
                overlap = previous_frames[:, -overlap_frames_to_use:, ...]
                full_chunk = torch.cat([overlap, generated_new_frames], dim=1)
            else:
                overlap_frames_to_use = 0
                full_chunk = generated_new_frames
        else:
            overlap_frames_to_use = 0
            full_chunk = generated_new_frames

        # Save the last chunk_size frames for the next iteration's overlap
        save_len = min(self.chunk_size, full_chunk.shape[1])
        frames_to_save = full_chunk.detach().clone()[:, -save_len:, ...]

        # Process first-frame encoding for loss (re-encode boundary frame as image latent)
        if self.independent_first_frame and previous_frames is not None and overlap_frames_to_use > 0:
            full_chunk = self._process_first_frame_encoding(full_chunk)

        # Create gradient mask: only new frames get gradients
        if overlap_frames_to_use > 0:
            gradient_mask = torch.zeros_like(full_chunk, dtype=torch.bool)
            # If first-frame encoding added 1 frame, offset by 1
            offset = 1 if (self.independent_first_frame and overlap_frames_to_use > 0) else 0
            gradient_mask[:, overlap_frames_to_use + offset:, ...] = True
        else:
            gradient_mask = torch.ones_like(full_chunk, dtype=torch.bool)

        # Update state
        self.state["current_length"] += new_frames_to_generate
        self.state["previous_frames"] = frames_to_save
        self.state["first_chunk_done"] = True

        info = {
            "denoised_timestep_from": denoised_timestep_from,
            "denoised_timestep_to": denoised_timestep_to,
            "chunk_start_frame": current_length,
            "chunk_frames": full_chunk.shape[1],
            "new_frames_generated": new_frames_to_generate,
            "current_length": self.state["current_length"],
            "gradient_mask": gradient_mask,
            "overlap_frames_used": overlap_frames_to_use,
            "is_first_chunk": False,
        }

        return full_chunk, info

    def _process_first_frame_encoding(self, frames: torch.Tensor) -> torch.Tensor:
        """Re-encode the boundary frame as an image latent for DMD loss computation.

        When building a full chunk from overlap + new frames, the first frame of the
        loss window needs to be an image latent (matching the Stage 3 I2V training format:
        [1 image_latent + 4*N video frames]).

        Args:
            frames: frame sequence [batch_size, num_frames, C, H, W]

        Returns:
            processed_frames: sequence with first frame replaced by re-encoded image latent
        """
        total_frames = frames.shape[1]
        if total_frames <= 1:
            return frames

        process_frames = min(21, total_frames)

        with torch.no_grad():
            # Decode the boundary frame (first frame of overlap) to pixel space
            first_frame_latent = frames[:, :1, ...]
            pixels = self.base_model.vae.decode_to_pixel(first_frame_latent)
            first_frame_pixel = pixels[:, :1, ...].to(self.dtype)
            first_frame_pixel = rearrange(first_frame_pixel, "b t c h w -> b c t h w")
            image_latent = self.base_model.vae.encode_to_latent(first_frame_pixel).to(self.dtype)

        # Replace the first frame with re-encoded image latent
        remaining_frames = frames[:, 1:, ...]
        processed_frames = torch.cat([image_latent, remaining_frames], dim=1)
        return processed_frames

    def _adapt_y_to_chunk(self, conditional_dict: Dict, num_frames: int) -> Dict:
        """Adapt the y condition in conditional_dict to match the chunk's frame count.

        y is constructed once at sequence start with shape [20, F_lat_full, lat_h, lat_w],
        but each chunk may have a different number of frames. For I2V, only the first frame
        of y carries valid information (mask=1, image_latent!=0); the rest are zeros.
        So truncating or zero-padding along the temporal dimension is safe.

        Args:
            conditional_dict: dict containing 'y' (list of [20, F, H, W] tensors)
            num_frames: target number of frames for the current chunk

        Returns:
            A new dict with y adapted to num_frames (original dict is not modified).
        """
        y = conditional_dict.get("y", None)
        if y is None:
            return conditional_dict

        # Check if adaptation is needed
        if isinstance(y, list) and len(y) > 0:
            y_frames = y[0].shape[1]  # [C=20, F, H, W]
        elif isinstance(y, torch.Tensor):
            y_frames = y.shape[2]  # [B, C=20, F, H, W]
        else:
            return conditional_dict

        if y_frames == num_frames:
            return conditional_dict

        # Create a shallow copy to avoid mutating the original
        adapted = dict(conditional_dict)

        if isinstance(y, list):
            adapted_y = []
            for y_i in y:
                if num_frames <= y_frames:
                    # 截断：取前 num_frames 帧
                    adapted_y.append(y_i[:, :num_frames])
                else:
                    # 补零：后续帧 mask=0, image_latent=0，与原始构建一致
                    pad = torch.zeros(
                        y_i.shape[0], num_frames - y_frames, *y_i.shape[2:],
                        device=y_i.device, dtype=y_i.dtype
                    )
                    adapted_y.append(torch.cat([y_i, pad], dim=1))
            adapted["y"] = adapted_y
        elif isinstance(y, torch.Tensor):
            if num_frames <= y_frames:
                adapted["y"] = y[:, :, :num_frames]
            else:
                pad = torch.zeros(
                    *y.shape[:2], num_frames - y_frames, *y.shape[3:],
                    device=y.device, dtype=y.dtype
                )
                adapted["y"] = torch.cat([y, pad], dim=2)

        return adapted

    def compute_generator_loss(
        self,
        chunk: torch.Tensor,
        chunk_info: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute DMD generator loss on the chunk."""
        conditional_dict = self._adapt_y_to_chunk(
            self.state["conditional_info"]["conditional_dict"], chunk.shape[1])
        unconditional_dict = self._adapt_y_to_chunk(
            self.state["conditional_info"]["unconditional_dict"], chunk.shape[1])
        gradient_mask = chunk_info.get("gradient_mask", None)

        dmd_loss, dmd_log_dict = self.base_model.compute_distribution_matching_loss(
            image_or_video=chunk,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=chunk_info["denoised_timestep_from"],
            denoised_timestep_to=chunk_info["denoised_timestep_to"]
        )

        dmd_log_dict.update({
            "new_frames_supervised": chunk_info.get("new_frames_generated", chunk.shape[1]),
        })

        return dmd_loss, dmd_log_dict

    def compute_critic_loss(
        self,
        chunk: torch.Tensor,
        chunk_info: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute critic denoising loss on the chunk."""
        # Ensure no gradient flow from generation
        if chunk.requires_grad:
            chunk = chunk.detach()

        # Clear cache gradient references
        self._clear_cache_gradients()

        conditional_dict = self._adapt_y_to_chunk(
            self.state["conditional_info"]["conditional_dict"], chunk.shape[1])

        batch_size, num_frame = chunk.shape[:2]

        # Timestep sampling
        denoised_timestep_from = chunk_info.get("denoised_timestep_from", None)
        denoised_timestep_to = chunk_info.get("denoised_timestep_to", None)

        min_timestep = denoised_timestep_to if (
            getattr(self.base_model, 'ts_schedule', False) and denoised_timestep_to is not None
        ) else getattr(self.base_model, 'min_score_timestep', 0)
        max_timestep = denoised_timestep_from if (
            getattr(self.base_model, 'ts_schedule_max', False) and denoised_timestep_from is not None
        ) else getattr(self.base_model, 'num_train_timestep', 1000)

        critic_timestep = self.base_model._get_timestep(
            min_timestep=min_timestep,
            max_timestep=max_timestep,
            batch_size=batch_size,
            num_frame=num_frame,
            num_frame_per_block=self.num_frame_per_block,
            uniform_timestep=True
        ).to(self.device)

        if getattr(self.base_model, 'timestep_shift', 1.0) > 1:
            ts = self.base_model.timestep_shift
            critic_timestep = ts * (critic_timestep / 1000) / \
                (1 + (ts - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(
            self.base_model.min_step, self.base_model.max_step
        )

        # Add noise to chunk
        critic_noise = torch.randn_like(chunk)
        noisy_chunk = self.scheduler.add_noise(
            chunk.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frame))

        # Compute fake prediction
        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_chunk,
            conditional_dict=conditional_dict,
            timestep=critic_timestep
        )

        # Compute denoising loss
        denoising_loss_type = getattr(self.base_model.args, 'denoising_loss_type', 'mse')
        if denoising_loss_type == "flow":
            from utils.wan_wrapper import WanDiffusionWrapper
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_chunk.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            )
            pred_fake_noise = None
        else:
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_chunk.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, (batch_size, num_frame))

        denoising_loss = self.denoising_loss_func(
            x=chunk.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred
        )

        critic_log_dict = {
            "critic_timestep": critic_timestep.detach()
        }

        return denoising_loss, critic_log_dict

    def _clear_cache_gradients(self):
        """Clear gradient references in KV cache to prevent memory leaks."""
        pipeline = self.inference_pipeline
        if getattr(pipeline, 'kv_cache_clean', None) is not None:
            for cache_block in pipeline.kv_cache_clean:
                if 'k' in cache_block and cache_block['k'].requires_grad:
                    cache_block['k'] = cache_block['k'].detach()
                if 'v' in cache_block and cache_block['v'].requires_grad:
                    cache_block['v'] = cache_block['v'].detach()

        if getattr(pipeline, 'crossattn_cache', None) is not None:
            for cache_block in pipeline.crossattn_cache:
                if 'k' in cache_block and cache_block['k'].requires_grad:
                    cache_block['k'] = cache_block['k'].detach()
                if 'v' in cache_block and cache_block['v'].requires_grad:
                    cache_block['v'] = cache_block['v'].detach()
