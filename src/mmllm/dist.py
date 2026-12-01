"""Data parallelism for the stage scripts: one process per GPU (torchrun), each on its own rows,
gradients averaged before every optimizer step. Without torchrun everything is a no-op."""

from __future__ import annotations

import datetime
import os

import torch
import torch.distributed as dist


class Dist:
    def __init__(self, device_name: str = "auto") -> None:
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local = int(os.environ.get("LOCAL_RANK", "0"))
        self.on = self.world > 1
        if self.on:
            cuda = torch.cuda.is_available() and device_name != "cpu"
            if cuda:
                torch.cuda.set_device(self.local)
            dist.init_process_group("nccl" if cuda else "gloo", timeout=datetime.timedelta(minutes=60))

    @property
    def main(self) -> bool:
        return self.rank == 0

    def device(self, device: torch.device) -> torch.device:
        if self.on and device.type == "cuda":
            return torch.device("cuda", self.local)
        return device

    def broadcast_params(self, params) -> None:
        if self.on:
            with torch.no_grad():
                for p in params:
                    dist.broadcast(p.data, 0)

    def average_grads(self, params) -> None:
        """Average the gradients of `params` over the processes (one flat all-reduce)."""
        if not self.on:
            return
        grads = []
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            grads.append(p.grad)
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat)
        flat /= self.world
        for g, s in zip(grads, torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(s)

    def any(self, flag: bool, device) -> bool:
        if not self.on:
            return flag
        t = torch.tensor([1.0 if flag else 0.0], device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return bool(t.item() > 0)

    def barrier(self) -> None:
        if self.on:
            dist.barrier()

    def close(self) -> None:
        if self.on:
            dist.destroy_process_group()


class NullProgress:
    """Progress of a process other than the first: nothing is written."""
    def log(self, event, step, echo=True, **fields):
        return {"event": event, "step": step, **fields}
