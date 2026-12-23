"""BF16 SwiGLU training epilogues for aligned CUDA projections."""

from typing import TYPE_CHECKING, Any

import torch
import triton
import triton.language as tl
from torch import Tensor


if TYPE_CHECKING:
    from .fused import NormMLP

_jit: Any = triton.jit


@_jit
def _gemm(
    X,
    W,
    B,
    Seed,
    Z,
    Y,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    Kind: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Kind 0 = FC1, 1 = FC2 dInput, 2 = FC2
    pid = tl.program_id(0)
    m = (pid // (N // BN)) * BM + tl.arange(0, BM)
    n = (pid % (N // BN)) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    accg = tl.zeros((BM, BN), tl.float32)
    for t in range(K // BK):
        kk = t * BK + k
        x = tl.load(X + m[:, None] * K + kk[None, :], m[:, None] < M, 0.0)
        if Kind == 1:
            w = tl.load(W + kk[:, None] * N + n[None, :])
        else:
            w = tl.load(W + kk[:, None] + n[None, :] * K)
        acc = tl.dot(x, w, acc)
        if Kind == 0:
            wg = tl.load(W + kk[:, None] + (n[None, :] + N) * K)
            accg = tl.dot(x, wg, accg)
    # Pair the same four Philox lanes as the original flat SwiGLU kernel.
    if P > 0:
        seed = tl.load(Seed).to(tl.int64) + (tl.load(Seed + 1).to(tl.int64) << 32)
        counter = m[:, None] * (N // 4) + (pid % (N // BN)) * (BN // 4) + tl.arange(0, BN // 4)[None, :]
        r0, r1, r2, r3 = tl.rand4x(seed, counter)
        keep = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BN)) >= P
        scale = tl.where(keep, 1.0 / (1.0 - P), 0.0)
    else:
        scale = 1.0
    offset = m[:, None] * N + n[None, :]
    pair = m[:, None] * (2 * N) + n[None, :]
    valid = m[:, None] < M
    if Kind == 0:
        # Save rounded preactivations for backward while computing SwiGLU in registers.
        if B is not None:
            acc += tl.load(B + n)[None, :]
            accg += tl.load(B + n + N)[None, :]
        a = acc.to(tl.bfloat16)
        g = accg.to(tl.bfloat16)
        tl.store(Z + pair, a, valid)
        tl.store(Z + pair + N, g, valid)
        gate = g.to(tl.float32)
        tl.store(Y + offset, a.to(tl.float32) * (gate * tl.sigmoid(gate)) * scale, valid)
    elif Kind == 1:
        a = tl.load(Z + pair, valid, 0.0).to(tl.float32)
        g = tl.load(Z + pair + N, valid, 0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        dy = acc.to(tl.bfloat16).to(tl.float32) * scale
        tl.store(Y + pair, dy * (g * sig), valid)
        tl.store(Y + pair + N, dy * a * sig * (1.0 + g * (1.0 - sig)), valid)
    else:
        if B is not None:
            acc += tl.load(B + n)[None, :]
        out = acc.to(tl.bfloat16)
        tl.store(Y + offset, out.to(tl.float32) * scale, valid)
        if P > 0:
            tl.store(Z + offset, keep, valid)  # pyright: ignore[reportPossiblyUnboundVariable]


# (M, N, K) tile, warps, stages for FC1, FC2 input gradient and FC2.
_CONFIGS = [(64, 64, 32, 4, 3), (64, 64, 32, 4, 4), (128, 128, 32, 8, 3)]


def _launch(
    kind: int, x: Tensor, w: Tensor, b: Tensor | None, seed: Tensor | None, z: Tensor | None, y: Tensor, p: float
) -> None:
    bm, bn, bk, warps, stages = _CONFIGS[kind]
    m, k = x.shape
    n = w.shape[1] if kind == 1 else w.shape[0] // 2 if kind == 0 else w.shape[0]
    if n % bn:
        bn = 64
    _gemm[(triton.cdiv(m, bm) * (n // bn),)](
        x, w, b, seed, z, y, m, k, n, p, kind, bm, bn, bk, num_warps=warps, num_stages=stages
    )


def _draw(x: Tensor) -> Tensor:
    return torch.randint(0, 2147483647, (2,), device=x.device, dtype=torch.int32)


class _GatedMLP(torch.autograd.Function):
    """Run both projections and replay the hidden mask in the FC2 input-gradient product."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        w: Tensor,
        b: Tensor | None,
        v: Tensor,
        c: Tensor | None,
        p: float,
        seed: Tensor | None,
        output_seed: Tensor | None,
    ) -> Tensor:
        rows, hidden = x.shape
        width = v.shape[1]
        z = x.new_empty((rows, 2 * width))
        h = x.new_empty((rows, width))
        y = x.new_empty((rows, hidden))
        mask = torch.empty_like(y, dtype=torch.bool) if p else None
        _launch(0, x, w, b, seed, z, h, p)
        _launch(2, h, v, c, output_seed, mask, y, p)
        ctx.save_for_backward(x, w, v, z, h, seed, mask)
        ctx.p = p
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor):
        (dy,) = grad_outputs
        x, w, v, z, h, seed, mask = ctx.saved_tensors
        if mask is not None:
            dy = (dy.float() * mask * (1.0 / (1.0 - ctx.p))).to(dy.dtype)
        dy = dy.contiguous()
        dv = dy.T @ h
        dc = dy.sum(0) if ctx.needs_input_grad[4] else None
        dz = torch.empty_like(z)
        _launch(1, dy, v, None, seed, z, dz, ctx.p)
        db = dz.sum(0) if ctx.needs_input_grad[2] else None
        return dz @ w, dz.T @ x, db, dv, dc, None, None, None


def _forward(layer: "NormMLP", x: Tensor) -> Tensor:
    a = layer._normalize_input(x, None, None).reshape(-1, layer.fc1.in_features).bfloat16().contiguous()
    p = layer.dropout.p
    y = _GatedMLP.apply(
        a,
        layer.fc1.weight.bfloat16(),
        layer.fc1.bias.bfloat16() if layer.fc1.bias is not None else None,
        layer.fc2.weight.bfloat16(),
        layer.fc2.bias.bfloat16() if layer.fc2.bias is not None else None,
        p,
        _draw(x) if p else None,
        _draw(x) if p else None,
    )
    return y.view_as(x)


compiled_gemm = torch.compile(_forward, fullgraph=True, dynamic=True)
