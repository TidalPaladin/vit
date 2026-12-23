"""Dense stochastic depth for rows sampled without replacement."""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor


if TYPE_CHECKING:
    from .fused import NormMLP


def _add_selected(x: Tensor, values: Tensor, inverse: Tensor) -> Tensor:
    # -1 is a valid index into the nonempty subset. Mask its value on dropped rows.
    return x + torch.where((inverse >= 0)[:, None, None], values[inverse], 0.0)


class _Split(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, ids: Tensor):
        # The same inverse maps the residual forward and its input gradient backward.
        inverse = ids.new_full((x.size(0),), -1).scatter_(0, ids, torch.arange(ids.size(0), device=x.device))
        ctx.save_for_backward(inverse)
        ctx.mark_non_differentiable(inverse)
        return x.view_as(x), x.index_select(0, ids), inverse

    @staticmethod
    def backward(ctx: Any, *grads: Tensor):
        (inverse,) = ctx.saved_tensors
        return _add_selected(grads[0], grads[1], inverse), None


def _scale(residual: Tensor, gamma: Tensor | None, visual: Tensor | None, prefix: int) -> Tensor | float:
    if gamma is None:
        return 1.0
    if visual is None:
        return gamma
    return torch.where((torch.arange(residual.size(1), device=residual.device) < prefix)[:, None], gamma, visual)


class _Merge(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        residual: Tensor,
        ids: Tensor,
        inverse: Tensor,
        gamma: Tensor | None,
        visual: Tensor | None,
        prefix: int,
    ):
        ctx.save_for_backward(residual, ids, gamma, visual)
        ctx.prefix = prefix
        ctx.alpha = x.size(0) / residual.size(0)
        scale = _scale(residual, gamma, visual, prefix)
        return x + torch.where((inverse >= 0)[:, None, None], residual[inverse] * scale * ctx.alpha, 0.0)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor):
        (dy,) = grads
        residual, ids, gamma, visual = ctx.saved_tensors
        d = dy.index_select(0, ids) * ctx.alpha
        dr = (d * _scale(residual, gamma, visual, ctx.prefix)).to(residual.dtype)
        if gamma is None:
            return dy, dr, None, None, None, None, None
        if visual is None:
            dg = (d * residual).sum((0, 1))
            dv = None
        else:
            n = ctx.prefix
            dg = (d[:, :n] * residual[:, :n]).sum((0, 1))
            dv = (d[:, n:] * residual[:, n:]).sum((0, 1))
        return dy, dr, None, None, dg, dv, None


@torch.compile(fullgraph=True, dynamic=True)
def split(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    return _Split.apply(x, ids)


@torch.compile(fullgraph=True, dynamic=True)
def merge(
    x: Tensor, residual: Tensor, ids: Tensor, inverse: Tensor, gamma: Tensor | None, visual: Tensor | None, prefix: int
) -> Tensor:
    return _Merge.apply(x, residual, ids, inverse, gamma, visual, prefix)


@torch.compile(fullgraph=True, dynamic=True)
def selected_mlp(mlp: "NormMLP", x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    shortcut, selected, inverse = _Split.apply(x, ids)
    return shortcut, mlp(selected), inverse
