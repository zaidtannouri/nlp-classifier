import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .context import DistributedContext


def wrap_ddp(
        module: torch.nn.Module,
        context: DistributedContext,
) -> torch.nn.Module:

    module = module.to(context.device)

    if not context.distributed:
        return module

    if context.device.type == "cuda":
        return DDP(
            module,
            device_ids=[context.local_rank],
            output_device=context.local_rank,
        )

    return DDP(module)


def unwrap_ddp(module: torch.nn.Module) -> torch.nn.Module:
    if isinstance(module, DDP):
        return module.module

    return module


def is_main_process(context: DistributedContext) -> bool:
    return context.is_main_process


def synchronize() -> None:
    if dist.is_initialized():
        dist.barrier()


def reduce_mean(
        tensor: torch.Tensor,
        context: DistributedContext,
) -> torch.Tensor:

    value = value.detach().clone()

    if context.distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= context.world_size

    return value