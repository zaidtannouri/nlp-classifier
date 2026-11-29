from contextlib import contextmanager
from datetime import timedelta
import time

import torch


def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))

@contextmanager
def timer(device=None):
    is_cuda = device is not None and device.type == "cuda"

    if is_cuda:
        torch.cuda.synchronize(device)

    result = {}
    start = time.perf_counter()

    try:
        yield result
    finally:
        if is_cuda:
            torch.cuda.synchronize(device)

        elapsed_seconds = time.perf_counter() - start

        result["elapsed_seconds"] = elapsed_seconds
        result["elapsed_time"] = format_time(elapsed_seconds)