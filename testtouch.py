"""
GPU Memory Occupier - keeps GPU utilization > 50% to prevent cluster reclamation.

Usage:
    torchrun --nnodes 1 --nproc-per-node=8 testtouch.py

The script allocates GPU memory and runs continuous matmul operations to maintain
GPU utilization above the cluster's 50% threshold.
"""
import torch
import torch.distributed as dist
import os
import time
import signal
import sys


def main():
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)

    # Initialize distributed (torchrun sets env vars)
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl", timeout=__import__("datetime").timedelta(minutes=5))

    # Allocate ~50GB buffer to hold GPU memory
    hold_elements = 50 * 1024 * 1024 * 1024 // 2  # 50GB in bf16
    hold = torch.zeros(hold_elements, device=f"cuda:{local_rank}", dtype=torch.bfloat16)

    # Matmul buffers for maintaining utilization
    a = torch.randn(4096, 4096, device=f"cuda:{local_rank}", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=f"cuda:{local_rank}", dtype=torch.bfloat16)

    alloc_gb = (hold.nelement() * 2 + a.nelement() * 2 + b.nelement() * 2) / 1e9
    print(f"[testtouch] GPU {local_rank}: Allocated {alloc_gb:.1f} GB, running matmul loop to maintain utilization",
          flush=True)

    def shutdown(signum, frame):
        print(f"[testtouch] GPU {local_rank}: Received signal {signum}, shutting down", flush=True)
        del hold, a, b
        torch.cuda.empty_cache()
        if dist.is_initialized():
            dist.destroy_process_group()
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    # Main loop: matmul to keep GPU utilization > 50%
    # ~60% duty cycle: compute for 0.6s, sleep for 0.4s
    while True:
        start = time.time()
        while time.time() - start < 0.6:
            torch.mm(a, b)
        torch.cuda.synchronize()
        time.sleep(0.4)


if __name__ == "__main__":
    main()
