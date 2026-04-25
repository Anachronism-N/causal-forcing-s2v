from datetime import timedelta
from functools import partial
import os
import time
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy


def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(
        offload_to_cpu=True, rank0_only=True
    )
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy
    ):
        checkpoint = model.state_dict()

    return checkpoint


def fsdp_wrap(module, sharding_strategy="full", mixed_precision=False, wrap_strategy="size", min_num_params=int(5e7), transformer_module=None, cpu_offload=False):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
            cast_forward_inputs=False
        )
    else:
        mixed_precision_policy = None

    if wrap_strategy == "transformer":
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls=transformer_module
        )
    elif wrap_strategy == "size":
        auto_wrap_policy = partial(
            size_based_auto_wrap_policy,
            min_num_params=min_num_params
        )
    else:
        raise ValueError(f"Invalid wrap strategy: {wrap_strategy}")

    os.environ["NCCL_CROSS_NIC"] = "1"

    sharding_strategy = {
        "full": ShardingStrategy.FULL_SHARD,
        "hybrid_full": ShardingStrategy.HYBRID_SHARD,
        "hybrid_zero2": ShardingStrategy._HYBRID_SHARD_ZERO2,
        "no_shard": ShardingStrategy.NO_SHARD,
    }[sharding_strategy]

    module = FSDP(
        module,
        auto_wrap_policy=auto_wrap_policy,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=cpu_offload),
        sync_module_states=False  # Load ckpt on rank 0 and sync to other ranks
    )
    return module


def barrier():
    if dist.is_initialized():
        dist.barrier()


def launch_distributed_job(backend: str = "nccl"):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    host = os.environ["MASTER_ADDR"]
    port = int(os.environ["MASTER_PORT"])

    if ":" in host:  # IPv6
        init_method = f"tcp://[{host}]:{port}"
    else:  # IPv4
        init_method = f"tcp://{host}:{port}"

    start_time = time.time()
    print(
        f"[{time.strftime('%F %T')}] [distributed pid={os.getpid()} rank={rank} local_rank={local_rank}] start init_process_group backend={backend} world_size={world_size} init_method={init_method}",
        flush=True,
    )
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend,
                            init_method=init_method, timeout=timedelta(minutes=30))
    print(
        f"[{time.strftime('%F %T')}] [distributed pid={os.getpid()} rank={rank} local_rank={local_rank}] init_process_group done in {time.time() - start_time:.2f}s",
        flush=True,
    )
    torch.cuda.set_device(local_rank)
    print(
        f"[{time.strftime('%F %T')}] [distributed pid={os.getpid()} rank={rank} local_rank={local_rank}] torch.cuda.set_device({local_rank}) done",
        flush=True,
    )


class EMA_FSDP:
    """EMA tracker that operates directly on FSDP flat_param local shards.

    This avoids summon_full_params entirely, preventing both GPU and CPU OOM
    when working with large models (14B+) under FSDP cpu_offload.

    Shadow is stored as a list of 1-D float32 tensors on CPU, one per FSDP
    unit's FlatParameter local shard.  Each rank only stores 1/world_size of
    the full params.
    """

    def __init__(self, fsdp_module: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow_shards: list[torch.Tensor] = []
        self._init_shadow(fsdp_module)

    # ---- internal helpers ------------------------------------------------
    @staticmethod
    def _iter_flat_shards(fsdp_module):
        """Yield the local shard tensor for every FSDP unit in module."""
        for sub in FSDP.fsdp_modules(fsdp_module):
            if hasattr(sub, "_handle") and sub._handle is not None:
                fp = sub._handle.flat_param
                # _local_shard is created lazily in init_flat_param_attributes()
                # during the first forward pass. Before that, flat_param.data
                # IS the local shard.
                yield getattr(fp, "_local_shard", fp.data)

    # ---- core API --------------------------------------------------------
    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        for shard in self._iter_flat_shards(fsdp_module):
            self.shadow_shards.append(shard.detach().clone().float().cpu())

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        for shadow, shard in zip(self.shadow_shards,
                                  self._iter_flat_shards(fsdp_module)):
            shadow.mul_(d).add_(shard.detach().float().cpu(), alpha=1.0 - d)

    def copy_to(self, fsdp_module):
        """Copy shadow shards into *fsdp_module*'s flat_param local shards."""
        for shadow, shard in zip(self.shadow_shards,
                                  self._iter_flat_shards(fsdp_module)):
            shard.copy_(shadow.to(dtype=shard.dtype, device=shard.device))

    # ---- persistence (checkpoint save / load) ----------------------------
    def state_dict(self):
        return {"shadow_shards": self.shadow_shards}

    def load_state_dict(self, sd):
        self.shadow_shards = [s.clone() for s in sd["shadow_shards"]]

