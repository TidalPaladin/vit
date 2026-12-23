"""Compare the disjoint Conv2d stem with dense and visible-only projections on CUDA."""

import json
from statistics import median

import torch
from torch import Tensor

from vit.patch_embed import PatchEmbed2d
from vit.tokens import apply_mask


def measure(grid: int, patch: int, batch: int, student: bool) -> None:
    size = grid * patch
    device = torch.device("cuda")
    stem = PatchEmbed2d(3, 384, (patch, patch), (size, size), "none", device)
    x = torch.randn(batch, 3, size, size, device=device)
    prefix = torch.randn(1, 8, 384, device=device, requires_grad=True)
    mask = torch.rand(batch, grid**2, device=device).argsort(1) < grid**2 // 2
    ids = mask.nonzero()[:, 1].reshape(batch, -1).contiguous()
    dy = torch.randn(batch, 8 + (ids.size(1) if student else grid**2), 384, device=device)
    params = (*stem.parameters(), prefix)
    methods = ["conv", "automatic", "indexed"] if student else ["conv", "automatic"]

    def forward(method: str) -> Tensor:
        with torch.set_grad_enabled(student), torch.autocast("cuda", torch.bfloat16):
            if method == "conv":
                y = stem._convolution(x)
                if student:
                    y = apply_mask(mask, y)
            elif method == "indexed":
                y = stem(x, patch_indices=ids)
            elif student:
                y, selected = stem.forward_masked(x, mask)
                assert selected is not None
            else:
                y = stem(x)
            return torch.cat((prefix.expand(batch, -1, -1), y), 1)

    def step(method: str) -> tuple[Tensor, ...]:
        y = forward(method)
        return (y.detach(), *torch.autograd.grad(y, params, dy)) if student else (y,)

    ref = step("conv")
    errors = {}
    for method in methods:
        out = step(method)
        errors[method] = [float((a - b).float().norm() / b.float().norm()) for a, b in zip(out, ref, strict=True)]
        del out
        assert max(errors[method]) < 0.01
        for _ in range(10):
            step(method)
    del ref
    torch.cuda.synchronize()
    for trial in range(5):
        for method in methods if trial % 2 == 0 else methods[::-1]:
            start_memory = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(40)]
            for start, middle, end in events:
                start.record()
                y = forward(method)
                middle.record()
                if student:
                    torch.autograd.grad(y, params, dy)
                end.record()
                del y
            torch.cuda.synchronize()
            print(
                json.dumps(
                    dict(
                        grid=grid,
                        patch=patch,
                        batch=batch,
                        student=student,
                        method=method,
                        trial=trial,
                        errors=errors[method],
                        peak_bytes=torch.cuda.max_memory_allocated() - start_memory,
                        forward_ms=median(a.elapsed_time(b) for a, b, _ in events),
                        backward_ms=median(b.elapsed_time(c) for _, b, c in events) if student else 0.0,
                        total_ms=median(a.elapsed_time(c) for a, _, c in events),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    torch.manual_seed(5)
    for grid, patch, batch in [(8, 4, 512), (14, 16, 128), (16, 14, 128)]:
        for student in (True, False):
            measure(grid, patch, batch, student)
