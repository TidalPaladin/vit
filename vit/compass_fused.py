"""Fused indexed Compass rotation and Q/K LayerNorm for 32-wide heads."""

from typing import Any

import torch
import triton
import triton.language as tl
from torch import Tensor


# Triton's launch signature accepts Python literals for compile-time arguments.
_jit: Any = triton.jit


def fused_qk_supported(
    q: Tensor, k: Tensor, qw: Tensor, qb: Tensor, kw: Tensor, kb: Tensor, grid: Tensor, indices: Tensor
) -> bool:
    """Check the layouts assumed by the raw pointer arithmetic."""
    batch, heads, seq, dim = q.shape
    return (
        # Keep row and column arithmetic within signed 32-bit offsets.
        0 < q.numel() < 2**31
        and batch * seq * q.stride(2) < 2**31
        and 0 < grid.numel() < 2**31
        and dim == 32
        and q.stride(3) == 1
        and q.stride(1) == dim
        and q.stride(0) == seq * q.stride(2)
        and k.stride() == q.stride()
        and k.dtype == q.dtype
        and k.device == q.device
        and k.shape == q.shape
        and grid.ndim == 4
        and grid.shape == (2, heads, grid.shape[2], 16)
        and indices.ndim == 2
        and indices.shape[0] == batch
        and indices.shape[1] <= seq
        and indices.dtype in (torch.int64, torch.int32)
        and indices.device == q.device
        and indices.is_contiguous()
        and all(v.device == q.device and v.dtype == torch.float32 and v.is_contiguous() for v in (qw, qb, kw, kb, grid))
        and all(v.shape == (dim,) for v in (qw, qb, kw, kb))
    )


@_jit
def _normalize(X, off, valid, eps):
    lo = tl.load(X + off, valid, 0.0).to(tl.float32)
    hi = tl.load(X + off + 16, valid, 0.0).to(tl.float32)
    mean = tl.sum(lo + hi, 1, keep_dims=True) * (1.0 / 32)
    lo, hi = lo - mean, hi - mean
    inv = tl.rsqrt(tl.sum(lo * lo + hi * hi, 1, keep_dims=True) * (1.0 / 32) + eps)
    return lo * inv, hi * inv, inv


@_jit
def _qk(
    Q,
    K,
    QW,
    QB,
    KW,
    KB,
    GRID,
    INDICES,
    OQ,
    OK,
    DQ,
    DK,
    DGRID,
    PARTIAL,
    ROWS,
    HEADS: tl.constexpr,
    SEQ,
    VISIBLE,
    POSITIONS,
    STRIDE,
    eps,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Move from [batch, token, head] rows to the strided QKV projection.
    pid = tl.program_id(0)
    row_id = pid * BLOCK + tl.arange(0, BLOCK)
    pair = tl.arange(0, 16)
    head = row_id % HEADS
    token = row_id // HEADS
    # Prefix tokens participate in LayerNorm but use identity rotations.
    pos = token % SEQ - (SEQ - VISIBLE)
    valid = (row_id < ROWS)[:, None]
    visual = (row_id < ROWS) & (pos >= 0)
    row = tl.load(INDICES + token // SEQ * VISIBLE + pos, visual, 0).to(tl.int64)
    visual = visual & (row >= 0) & (row < POSITIONS)
    grid_offset = (head * POSITIONS + row.to(tl.int32))[:, None] * 16 + pair[None, :]
    sin = tl.load(GRID + grid_offset, visual[:, None], 0.0)
    cos = tl.load(GRID + grid_offset + HEADS * POSITIONS * 16, visual[:, None], 1.0)
    off = (token * STRIDE + head * 32)[:, None] + pair[None, :]
    out = row_id[:, None] * 32 + pair[None, :]
    # A row is one token and head. Both halves share one rotation pair.
    ds = tl.zeros((BLOCK, 16), tl.float32)
    dc = tl.zeros((BLOCK, 16), tl.float32)
    for j in tl.static_range(2):  # pyright: ignore[reportGeneralTypeIssues]  # unrolled by Triton
        X = Q if j == 0 else K
        W = QW if j == 0 else KW
        B = QB if j == 0 else KB
        OUT = OQ if j == 0 else OK
        a, b, inv = _normalize(X, off, valid, eps)
        wa = tl.load(W + pair)[None, :]
        wb = tl.load(W + pair + 16)[None, :]
        u = a * wa + tl.load(B + pair)[None, :]
        v = b * wb + tl.load(B + pair + 16)[None, :]
        if BACKWARD:
            DY = DQ if j == 0 else DK
            p = tl.load(DY + out, valid, 0.0).to(tl.float32)
            q = tl.load(DY + out + 16, valid, 0.0).to(tl.float32)
            # Accumulate Q and K before scattering repeated grid positions.
            ds += q * u - p * v
            dc += p * u + q * v
            du = p * cos + q * sin
            dv = q * cos - p * sin
            # Reduce the four affine gradients per tile, then sum tiles in PyTorch.
            partial = PARTIAL + pid * 128 + j * 64 + pair
            tl.store(partial, tl.sum(du * a, 0))
            tl.store(partial + 16, tl.sum(dv * b, 0))
            tl.store(partial + 32, tl.sum(du, 0))
            tl.store(partial + 48, tl.sum(dv, 0))
            da = du * wa
            db = dv * wb
            # LayerNorm removes the mean and the component along the normalized input.
            m = tl.sum(da + db, 1, keep_dims=True) * (1.0 / 32)
            dot = tl.sum(da * a + db * b, 1, keep_dims=True) * (1.0 / 32)
            x = (da - m - dot * a) * inv
            y = (db - m - dot * b) * inv
        else:
            x = u * cos - v * sin
            y = v * cos + u * sin
        tl.store(OUT + out, x, valid)
        tl.store(OUT + out + 16, y, valid)
    if BACKWARD:
        tl.atomic_add(DGRID + grid_offset, ds, visual[:, None], sem="relaxed")
        tl.atomic_add(DGRID + grid_offset + HEADS * POSITIONS * 16, dc, visual[:, None], sem="relaxed")


class FusedQK(torch.autograd.Function):
    """Save the projection views and recompute normalization in the backward kernel."""

    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        qw: Tensor,
        qb: Tensor,
        kw: Tensor,
        kb: Tensor,
        grid: Tensor,
        indices: Tensor,
        eps: float,
    ):
        torch.ops.aten._assert_async.msg(
            ((indices >= 0) & (indices < grid.shape[2])).all(), "Compass grid index out of bounds"
        )
        ctx.save_for_backward(q, k, qw, qb, kw, kb, grid, indices)
        ctx.eps = eps
        batch, heads, seq, dim = q.shape
        n = batch * heads * seq
        a = torch.empty((batch, seq, heads, dim), device=q.device, dtype=torch.float32)
        b = torch.empty_like(a)
        # fmt: off
        _qk[(triton.cdiv(n, 64),)](
            q, k, qw, qb, kw, kb, grid, indices, a, b, None, None, None, None,
            n, heads, seq, indices.shape[1], grid.shape[2], q.stride(2), eps, False, 64,
        )
        # fmt: on
        return a.transpose(1, 2), b.transpose(1, 2)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor):
        dy, dz = grad_outputs
        q, k, qw, qb, kw, kb, grid, indices = ctx.saved_tensors
        batch, heads, seq, dim = q.shape
        n = batch * heads * seq
        a = torch.empty((batch, seq, heads, dim), device=q.device, dtype=q.dtype)
        b = torch.empty_like(a)
        dg = torch.zeros_like(grid)
        blocks = triton.cdiv(n, 64)
        part = grid.new_empty((blocks, 4, 32))
        # fmt: off
        _qk[(blocks,)](
            q, k, qw, qb, kw, kb, grid, indices, a, b,
            dy.transpose(1, 2).contiguous(), dz.transpose(1, 2).contiguous(), dg, part,
            n, heads, seq, indices.shape[1], grid.shape[2], q.stride(2), ctx.eps, True, 64,
        )
        # fmt: on
        return a.transpose(1, 2), b.transpose(1, 2), *part.sum(0).unbind(), dg, None, None
