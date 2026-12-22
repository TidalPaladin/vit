"""ViT-S/4 training microbenchmark only. Fixed width, BF16, p=0.1."""

from typing import Any

import torch
import triton

from vit.fused import NormMLP
from vit.swiglu_dropout import _swiglu
from vit.swiglu_gemm import _draw, _launch


class _Projections(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, w, b, v, c, first, back, last, seed, output_seed):
        m = x.shape[0]
        h = x.new_empty((m, 1536))
        if first:
            z = x.new_empty((m, 3072))
            _launch(0, x, w, b, seed, z, h, 0.1)
        else:
            z = torch.nn.functional.linear(x, w, b)
            _swiglu[(triton.cdiv(m * 1536, 1024),)](z, seed, None, h, m * 1536, 1536, 0.1, 1024)
        mask = None
        if last:
            y = x.new_empty((m, 384))
            mask = torch.empty_like(y, dtype=torch.bool)
            _launch(2, h, v, c, output_seed, mask, y, 0.1)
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
            _launch(1, dy, v, None, seed, z, dz, 0.1)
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
