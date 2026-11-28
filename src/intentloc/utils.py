import torch.distributed as dist


def rank0_print(*args):
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, flush=True)
