"""ViT-S/4 training microbenchmark only. Fixed width, BF16, p=0.1."""

from typing import Any

import torch
import triton
import triton.language as tl

from vit.fused import NormMLP
from vit.swiglu_dropout import _swiglu


_jit: Any = triton.jit


@_jit
def _gemm(X, W, B, Seed, Z, Y, M, Kind: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Kind 0 = FC1, 1 = FC2 dInput, 2 = FC2
    K: tl.constexpr = 1536 if Kind == 2 else 384  # pyright: ignore[reportAssignmentType]
    N: tl.constexpr = 384 if Kind == 2 else 1536  # pyright: ignore[reportAssignmentType]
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
    seed = tl.load(Seed).to(tl.int64) + (tl.load(Seed + 1).to(tl.int64) << 32)
    counter = m[:, None] * (N // 4) + (pid % (N // BN)) * (BN // 4) + tl.arange(0, BN // 4)[None, :]
    r0, r1, r2, r3 = tl.rand4x(seed, counter)
    keep = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (BM, BN)) >= 0.1
    scale = tl.where(keep, 1.0 / 0.9, 0.0)
    offset = m[:, None] * N + n[None, :]
    pair = m[:, None] * (2 * N) + n[None, :]
    valid = m[:, None] < M
    if Kind == 0:
        # Save rounded preactivations for backward while computing SwiGLU in registers.
        a = (acc + tl.load(B + n)[None, :]).to(tl.bfloat16)
        g = (accg + tl.load(B + n + N)[None, :]).to(tl.bfloat16)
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
        out = (acc + tl.load(B + n)[None, :]).to(tl.bfloat16)
        tl.store(Y + offset, out.to(tl.float32) * scale, valid)
        tl.store(Z + offset, keep, valid)


# (M, N, K) tile, warps, stages for FC1, FC2 input gradient and FC2.
_CONFIGS = [(64, 64, 32, 4, 3), (64, 64, 32, 4, 4), (128, 128, 32, 8, 3)]


def _launch(kind, x, w, b, seed, z, y):
    bm, bn, bk, warps, stages = _CONFIGS[kind]
    m = x.shape[0]
    n = 384 if kind == 2 else 1536
    _gemm[(triton.cdiv(m, bm) * (n // bn),)](
        x, w, b, seed, z, y, m, kind, bm, bn, bk, num_warps=warps, num_stages=stages
    )


def _draw(x):
    return torch.randint(0, 2147483647, (2,), device=x.device, dtype=torch.int32)


class _Projections(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, w, b, v, c, first, back, last, seed, output_seed):
        m = x.shape[0]
        h = x.new_empty((m, 1536))
        if first:
            z = x.new_empty((m, 3072))
            _launch(0, x, w, b, seed, z, h)
        else:
            z = torch.nn.functional.linear(x, w, b)
            _swiglu[(triton.cdiv(m * 1536, 1024),)](z, seed, None, h, m * 1536, 1536, 0.1, 1024)
        mask = None
        if last:
            y = x.new_empty((m, 384))
            mask = torch.empty_like(y, dtype=torch.bool)
            _launch(2, h, v, c, output_seed, mask, y)
        else:
            y = torch.nn.functional.linear(h, v, c)
        ctx.save_for_backward(x, w, v, z, h, seed, mask)
        ctx.back = back
        return y

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor):
        (dy,) = grad_outputs
        x, w, v, z, h, seed, mask = ctx.saved_tensors
        if mask is not None:
            dy = (dy.float() * mask * (1.0 / 0.9)).to(dy.dtype)
        dy = dy.contiguous()
        dv = dy.T @ h
        dc = dy.sum(0)
        dz = torch.empty_like(z)
        if ctx.back:
            _launch(1, dy, v, None, seed, z, dz)
        else:
            dh = dy @ v
            n = dh.numel()
            _swiglu[(triton.cdiv(n, 1024),)](z, seed, dh, dz, n, 1536, 0.1, 1024)
        return dz @ w, dz.T @ x, dz.sum(0), dv, dc, None, None, None, None, None


def _epilogue(layer: NormMLP, x: torch.Tensor, case: str) -> torch.Tensor:
    first = case in ("fc1", "epilogue")
    back = case in ("backward", "epilogue")
    last = case in ("fc2", "epilogue")
    a = layer._normalize_input(x, None, None).reshape(-1, 384).bfloat16()
    assert layer.fc1.bias is not None and layer.fc2.bias is not None
    y = _Projections.apply(
        a,
        layer.fc1.weight.bfloat16(),
        layer.fc1.bias.bfloat16(),
        layer.fc2.weight.bfloat16(),
        layer.fc2.bias.bfloat16(),
        first,
        back,
        last,
        _draw(x),
        _draw(x) if last else None,
    )
    if not last:
        y = torch.nn.functional.dropout(y, p=0.1, training=True, inplace=True)
    return y.view_as(x)


@torch.compile(
    fullgraph=True,
    dynamic=True,
    options={"max_autotune_gemm": True, "epilogue_fusion": True, "aggressive_fusion": True},
)
def _tuned(layer: NormMLP, x: torch.Tensor) -> torch.Tensor:
    return layer._forward_impl(x, None, None, None, True)


_compiled = torch.compile(_epilogue, fullgraph=True, dynamic=True)
_combined = torch.compile(
    lambda layer, x: _epilogue(layer, x, "epilogue"), fullgraph=True, dynamic=True, options={"max_autotune_gemm": True}
)


class GemmTrial(torch.nn.Module):
    """Fixed ViT-S training experiment. Reuse the library path for portable export."""

    def __init__(self, case: str):
        super().__init__()
        self.case = case
        self.layer = NormMLP(
            384,
            1536,
            activation="swiglu",
            norm_type="layernorm",
            num_global_tokens=8,
            dropout=0.1,
            device=torch.device("cuda"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.compiler.is_exporting() or not self.training:
            return self.layer(x)
        if self.case == "tuned":
            return _tuned(self.layer, x)
        if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
            raise ValueError("GEMM trials require CUDA BF16 autocast")
        if not x.is_cuda or x.ndim != 3 or x.shape[-1] != 384 or not 0 < x.numel() < 2**28:
            raise ValueError("Expected a nonempty CUDA ViT-S input below the 32-bit offset limit")
        if self.case == "combined":
            return _combined(self.layer, x)
        return _compiled(self.layer, x, self.case)
