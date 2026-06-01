from utils.wan_wrapper import WanDiffusionWrapper
from utils.scheduler import SchedulerInterface
from typing import List, Optional
import torch
import torch.distributed as dist


class LazyKVCacheList:
    """A list wrapper that moves KV cache layers to GPU one-at-a-time.
    
    When the model accesses kv_cache[block_index], this wrapper:
    1. Moves the previous layer back to CPU (if any was on GPU)
    2. Moves the requested layer to GPU
    3. Returns the GPU-resident cache dict
    
    This keeps GPU memory usage at ~640 MiB (1 layer) instead of ~25 GiB (40 layers).
    Training quality is NOT affected — the same data flows through the same computation.
    """
    def __init__(self, cache_list, gpu_device):
        self._cache_list = cache_list
        self._gpu_device = gpu_device
        self._current_gpu_index = None

    def __getitem__(self, index):
        # Move previous layer back to CPU
        if self._current_gpu_index is not None and self._current_gpu_index != index:
            prev = self._cache_list[self._current_gpu_index]
            if prev["k"].is_cuda:
                prev["k"] = prev["k"].to("cpu", non_blocking=True).pin_memory()
                prev["v"] = prev["v"].to("cpu", non_blocking=True).pin_memory()
        # Move requested layer to GPU
        cache = self._cache_list[index]
        if not cache["k"].is_cuda:
            cache["k"] = cache["k"].to(self._gpu_device, non_blocking=True)
            cache["v"] = cache["v"].to(self._gpu_device, non_blocking=True)
        self._current_gpu_index = index
        return cache

    def __len__(self):
        return len(self._cache_list)

    def __iter__(self):
        return iter(self._cache_list)

    def finalize(self):
        """Move any GPU-resident layer back to CPU and return the raw list."""
        if self._current_gpu_index is not None:
            cache = self._cache_list[self._current_gpu_index]
            if cache["k"].is_cuda:
                cache["k"] = cache["k"].to("cpu", non_blocking=True).pin_memory()
                cache["v"] = cache["v"].to("cpu", non_blocking=True).pin_memory()
        self._current_gpu_index = None
        torch.cuda.empty_cache()
        return self._cache_list



class SelfForcingTrainingPipeline:
    def __init__(self,
                 denoising_step_list: List[int],
                 scheduler: SchedulerInterface,
                 generator: WanDiffusionWrapper,
                 num_frame_per_block=3,
                 independent_first_frame: bool = False,
                 same_step_across_blocks: bool = False,
                 last_step_only: bool = False,
                 num_max_frames: int = 21,
                 context_noise: int = 0,
                 offload_kv_cache: bool = False,
                 grad_blocks: int = -1,
                 **kwargs):
        super().__init__()
        self.scheduler = scheduler
        self.generator = generator
        self.denoising_step_list = denoising_step_list
        if self.denoising_step_list[-1] == 0:
            self.denoising_step_list = self.denoising_step_list[:-1]  # remove the zero timestep for inference

        # 从 generator 模型动态获取 num_heads 和 num_layers，兼容 1.3B (12 heads, 30 layers) 和 14B (40 heads, 40 layers)
        self.num_transformer_blocks = len(self.generator.model.blocks)
        self.num_heads = self.generator.model.num_heads
        self.head_dim = self.generator.model.dim // self.generator.model.num_heads
        # frame_seq_length 取决于分辨率和 patch_size，与模型大小无关
        # 1560 = 60 * 104 / (2 * 2)，其中 patch_size=(1, 2, 2)
        self.frame_seq_length = 1560
        self.num_frame_per_block = num_frame_per_block
        self.context_noise = context_noise
        self.i2v = False

        self.kv_cache1 = None
        self.kv_cache2 = None
        self.independent_first_frame = independent_first_frame
        self.same_step_across_blocks = same_step_across_blocks
        self.last_step_only = last_step_only
        self.kv_cache_size = num_max_frames * self.frame_seq_length
        self.offload_kv_cache = offload_kv_cache
        # grad_blocks: 控制有多少个 block 启用梯度
        #   -1 = 所有 block 带梯度（原始行为，需要更多显存）
        #    1 = 只有最后 1 个 block 带梯度（节省 ~5/6 激活显存）
        #    N = 最后 N 个 block 带梯度
        self.grad_blocks = grad_blocks

    def _kv_cache_to_gpu(self):
        """Per-layer lazy KV cache offload: wrap self.kv_cache1 so each layer
        is moved to GPU only when accessed during the forward pass, keeping at
        most 1 layer on GPU at a time (~640 MiB instead of ~25 GiB)."""
        if not self.offload_kv_cache:
            return
        self.kv_cache1 = LazyKVCacheList(self.kv_cache1, self._gpu_device)

    def _kv_cache_to_cpu(self):
        """Move any remaining GPU-resident KV cache layer back to CPU."""
        if not self.offload_kv_cache:
            return
        if isinstance(self.kv_cache1, LazyKVCacheList):
            self.kv_cache1 = self.kv_cache1.finalize()
        else:
            for cache in self.kv_cache1:
                if cache["k"].is_cuda:
                    cache["k"] = cache["k"].to("cpu", non_blocking=True).pin_memory()
                    cache["v"] = cache["v"].to("cpu", non_blocking=True).pin_memory()
            torch.cuda.empty_cache()

    def generate_and_sync_list(self, num_blocks, num_denoising_steps, device):
        rank = dist.get_rank() if dist.is_initialized() else 0

        if rank == 0:
            # Generate random indices
            indices = torch.randint(
                low=0,
                high=num_denoising_steps,
                size=(num_blocks,),
                device=device
            )
            # In our training, self.last_step_only is False
            if self.last_step_only:
                indices = torch.ones_like(indices) * (num_denoising_steps - 1)
        else:
            indices = torch.empty(num_blocks, dtype=torch.long, device=device)

        dist.broadcast(indices, src=0)  # Broadcast the random indices to all ranks
        return indices.tolist()

    def inference_with_trajectory(
            self,
            noise: torch.Tensor,
            clean_image_or_video: torch.Tensor = None, # same shape as noise
            initial_latent: Optional[torch.Tensor] = None,
            return_sim_step: bool = False,
            **conditional_dict
    ) -> torch.Tensor:
        batch_size, num_frames, num_channels, height, width = noise.shape
        if not self.independent_first_frame or (self.independent_first_frame and initial_latent is not None):
            # If the first frame is independent and the first frame is provided, then the number of frames in the
            # noise should still be a multiple of num_frame_per_block
            assert num_frames % self.num_frame_per_block == 0
            num_blocks = num_frames // self.num_frame_per_block
        else:
            # Using a [1, 4, 4, 4, 4, 4, ...] model to generate a video without image conditioning
            assert (num_frames - 1) % self.num_frame_per_block == 0
            num_blocks = (num_frames - 1) // self.num_frame_per_block
        num_input_frames = initial_latent.shape[1] if initial_latent is not None else 0
        num_output_frames = num_frames + num_input_frames  # add the initial latent frames
        output = torch.zeros(
            [batch_size, num_output_frames, num_channels, height, width],
            device=noise.device,
            dtype=noise.dtype
        )

        # Step 1: Initialize KV cache to all zeros (释放旧缓存后重新分配)
        self._free_caches()
        self._initialize_kv_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )
        self._initialize_crossattn_cache(
            batch_size=batch_size, dtype=noise.dtype, device=noise.device
        )

        # Step 2: Cache context feature
        current_start_frame = 0
        if initial_latent is not None: # Never met
            timestep = torch.ones([batch_size, 1], device=noise.device, dtype=torch.int64) * 0
            # Assume num_input_frames is 1 + self.num_frame_per_block * num_input_blocks
            output[:, :1] = initial_latent
            with torch.no_grad():
                self._kv_cache_to_gpu()
                self.generator(
                    noisy_image_or_video=initial_latent,
                    conditional_dict=conditional_dict,
                    timestep=timestep * 0,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )
                self._kv_cache_to_cpu()
            current_start_frame += 1

        # Step 3: Temporal denoising loop
        all_num_frames = [self.num_frame_per_block] * num_blocks
        # In out training, self.independent_first_frame is False
        if self.independent_first_frame and initial_latent is None:
            all_num_frames = [1] + all_num_frames
        num_denoising_steps = len(self.denoising_step_list)
        exit_flags = self.generate_and_sync_list(len(all_num_frames), num_denoising_steps, device=noise.device)
        # grad_blocks 控制有多少个 block 启用梯度：
        #   -1 = 所有 block（原始行为，= num_output_frames - 21）
        #    N = 最后 N 个 block
        if self.grad_blocks == -1:
            start_gradient_frame_index = num_output_frames - 21
        else:
            grad_frames = sum(all_num_frames[-self.grad_blocks:])
            start_gradient_frame_index = num_output_frames - grad_frames

        # for block_index in range(num_blocks):
        for block_index, current_num_frames in enumerate(all_num_frames):
            
            if True:
                noisy_input = noise[
                    :, current_start_frame - num_input_frames:current_start_frame + current_num_frames - num_input_frames]

                # Step 3.1: Spatial denoising loop
                # Such a loop corresponds to the truncated denoising algorithm:
                #    T -> \tau_1 -> \tau_2 ->...-> \tau —— enable grad ——> 0
                # For many-step model, we certainly cannot use this method, but for 4-step DMD, 
                # we can inherit it for a fair comaprison. Note that as long as the conditions 
                # are clean GT rather than self-generated frames, we can perform TF. So this 
                # method does not conflict with TF in the frame- dimension.
                for index, current_timestep in enumerate(self.denoising_step_list):
                    # self.same_step_across_blocks is True
                    if self.same_step_across_blocks:
                        exit_flag = (index == exit_flags[0])
                    else:
                        exit_flag = (index == exit_flags[block_index])  # Only backprop at the randomly selected timestep (consistent across all ranks)
                    timestep = torch.ones(
                        [batch_size, current_num_frames],
                        device=noise.device,
                        dtype=torch.int64) * current_timestep

                    if not exit_flag:
                        with torch.no_grad():
                            self._kv_cache_to_gpu()
                            _, denoised_pred = self.generator(
                                noisy_image_or_video=noisy_input,
                                conditional_dict=conditional_dict,
                                timestep=timestep,
                                kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=current_start_frame * self.frame_seq_length
                            )
                            self._kv_cache_to_cpu()
                            next_timestep = self.denoising_step_list[index + 1]
                            noisy_input = self.scheduler.add_noise(
                                denoised_pred.flatten(0, 1),
                                torch.randn_like(denoised_pred.flatten(0, 1)),
                                next_timestep * torch.ones(
                                    [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
                            ).unflatten(0, denoised_pred.shape[:2])
                    else:
                        # for getting real output
                        # with torch.set_grad_enabled(current_start_frame >= start_gradient_frame_index):
                        if current_start_frame < start_gradient_frame_index: # Always True as long as we train 21 latent frames
                            with torch.no_grad():
                                self._kv_cache_to_gpu()
                                _, denoised_pred = self.generator(
                                    noisy_image_or_video=noisy_input,
                                    conditional_dict=conditional_dict,
                                    timestep=timestep,
                                    kv_cache=self.kv_cache1,
                                    crossattn_cache=self.crossattn_cache,
                                    current_start=current_start_frame * self.frame_seq_length
                                )
                                self._kv_cache_to_cpu()
                        else: # enable grad
                            self._kv_cache_to_gpu()
                            _, denoised_pred = self.generator(
                                noisy_image_or_video=noisy_input,
                                conditional_dict=conditional_dict,
                                timestep=timestep,
                                kv_cache=self.kv_cache1,
                                crossattn_cache=self.crossattn_cache,
                                current_start=current_start_frame * self.frame_seq_length
                            )
                            self._kv_cache_to_cpu()
                        break
                    
            # Step 3.2: record the model's output
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred

            # Step 3.3: rerun with timestep zero to update the cache
            context_timestep = torch.ones_like(timestep) * self.context_noise
            # add context noise
            denoised_pred = self.scheduler.add_noise(
                denoised_pred.flatten(0, 1),
                torch.randn_like(denoised_pred.flatten(0, 1)),
                context_timestep * torch.ones(
                    [batch_size * current_num_frames], device=noise.device, dtype=torch.long)
            ).unflatten(0, denoised_pred.shape[:2])
            with torch.no_grad():
                self._kv_cache_to_gpu()
                self.generator(
                    noisy_image_or_video=denoised_pred,
                    conditional_dict=conditional_dict,
                    timestep=context_timestep,
                    kv_cache=self.kv_cache1,
                    crossattn_cache=self.crossattn_cache,
                    current_start=current_start_frame * self.frame_seq_length
                )
                self._kv_cache_to_cpu()

            # Step 3.4: update the start and end frame indices
            current_start_frame += current_num_frames

        # Step 3.5: Return the denoised timestep
        if not self.same_step_across_blocks: # Useless, never met
            denoised_timestep_from, denoised_timestep_to = None, None
        # T -> \tau_1 -> \tau_2 ->...-> \tau —— enable grad ——> 0
        # denoised_timestep_from = \tau
        # denoised_timestep_to = next timestep smaller than \tau
        # These are just engineering tricks
        # to align DMD timestep sampling with the actual denoising range used by the generator
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            # corner case when \tau is the smallest non-zero timestep
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0] + 1].cuda()).abs(), dim=0).item()
            denoised_timestep_from = 1000 - torch.argmin(
                (self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()

        if return_sim_step: # False
            return output, denoised_timestep_from, denoised_timestep_to, exit_flags[0] + 1

        return output, denoised_timestep_from, denoised_timestep_to

    def _free_caches(self):
        """释放 KV cache 和 cross-attention cache，回收 GPU 显存。"""
        if self.kv_cache1 is not None:
            for cache in self.kv_cache1:
                del cache["k"], cache["v"]
            del self.kv_cache1
            self.kv_cache1 = None
        if hasattr(self, 'crossattn_cache') and self.crossattn_cache is not None:
            for cache in self.crossattn_cache:
                del cache["k"], cache["v"]
            del self.crossattn_cache
            self.crossattn_cache = None
        torch.cuda.empty_cache()

    def _initialize_kv_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU KV cache for the Wan model.
        如果 offload_kv_cache=True，KV cache 分配在 CPU pinned memory 上，
        generator forward 前复制到 GPU，forward 后复制回 CPU。
        """
        cache_device = "cpu" if self.offload_kv_cache else device
        kv_cache1 = []

        for _ in range(self.num_transformer_blocks):
            if self.offload_kv_cache:
                try:
                    k_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device="cpu", pin_memory=True)
                    v_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device="cpu", pin_memory=True)
                except RuntimeError:
                    # pin_memory may fail under FSDP CPU offload; fall back to regular CPU tensors
                    k_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device="cpu")
                    v_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device="cpu")
            else:
                k_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device=device)
                v_tensor = torch.zeros([batch_size, self.kv_cache_size, self.num_heads, self.head_dim], dtype=dtype, device=device)
            kv_cache1.append({
                "k": k_tensor,
                "v": v_tensor,
                "global_end_index": torch.tensor([0], dtype=torch.long, device=device),
                "local_end_index": torch.tensor([0], dtype=torch.long, device=device)
            })

        self.kv_cache1 = kv_cache1  # always store the clean cache
        self._gpu_device = device  # 记录 GPU device 用于 offload 时的搬运

    def _initialize_crossattn_cache(self, batch_size, dtype, device):
        """
        Initialize a Per-GPU cross-attention cache for the Wan model.
        """
        crossattn_cache = []

        for _ in range(self.num_transformer_blocks):
            crossattn_cache.append({
                "k": torch.zeros([batch_size, 512, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "v": torch.zeros([batch_size, 512, self.num_heads, self.head_dim], dtype=dtype, device=device),
                "is_init": False
            })
        self.crossattn_cache = crossattn_cache
