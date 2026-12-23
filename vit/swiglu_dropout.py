"""Fused SwiGLU with seeded dropout for contiguous CUDA projections."""

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


_jit: Any = triton.jit


@_jit
def _swiglu(X, SEED, DY, OUT, N, WIDTH, P: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    src = offsets + (offsets // WIDTH) * WIDTH
    a = tl.load(X + src, valid, 0.0).to(tl.float32)
    g = tl.load(X + src + WIDTH, valid, 0.0).to(tl.float32)
    # One Philox invocation generates four independent uniforms. Backward replays it.
    seed = tl.load(SEED).to(tl.int64) + (tl.load(SEED + 1).to(tl.int64) << 32)
    r0, r1, r2, r3 = tl.rand4x(seed, pid * (BLOCK // 4) + tl.arange(0, BLOCK // 4))
    r = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BLOCK,))
    scale = tl.where(r >= P, 1.0 / (1.0 - P), 0.0)
    sig = tl.sigmoid(g)
    gate = g * sig
    if DY is None:
        tl.store(OUT + offsets, a * gate * scale, valid)
    else:
        dy = tl.load(DY + offsets, valid, 0.0).to(tl.float32) * scale
        tl.store(OUT + src, dy * gate, valid)
        tl.store(OUT + src + WIDTH, dy * a * sig * (1.0 + g * (1.0 - sig)), valid)


class SwiGLUDropout(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, p: float) -> Tensor:
        # Draw on the PyTorch device RNG so activation checkpointing replays the same seed.
        seed = torch.randint(0, 2147483647, (2,), device=x.device, dtype=torch.int32)
        ctx.save_for_backward(x, seed)
        ctx.p = p
        width = x.shape[-1] // 2
        y = x.new_empty((*x.shape[:-1], width))
        n = y.numel()
        _swiglu[(triton.cdiv(n, 1024),)](x, seed, None, y, n, width, p, 1024)
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor):
        (dy,) = grad_outputs
        x, seed = ctx.saved_tensors
        dx = torch.empty_like(x)
        n = dy.numel()
        _swiglu[(triton.cdiv(n, 1024),)](x, seed, dy.contiguous(), dx, n, dy.shape[-1], ctx.p, 1024)
        return dx, None
