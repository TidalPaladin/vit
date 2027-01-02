"""Per-image expert choice and dropless token choice for encoder MLPs."""

from copy import deepcopy
from typing import Any, Literal

import torch
from torch import Tensor, nn

from .fused import NormMLP
from .initialization import init_linear


Routing = Literal["expert", "token"]


class _Router(nn.Linear):
    def forward(self, input: Tensor) -> Tensor:
        # Casting logits after an FP16 projection still rounds its incoming gradients.
        device = input.device.type
        if input.is_meta or input.dtype == torch.float64:
            return super().forward(input)
        if input.dtype == torch.float16 or (
            torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.float16
        ):
            with torch.autocast(device, enabled=False):
                return nn.functional.linear(input.float(), self.weight.float())
        return super().forward(input)


class MoE(NormMLP):
    """Share pre-normalization and dispatch to independent projection pairs.

    The first expert owns the original dense projections. Additional experts
    use the same initialization policy, with independent random draws.
    """

    def __init__(self, *, experts: int, routing: Routing, top_k: int, residual_depth: int | None, **kwargs: Any):
        if kwargs.get("glu_max_autotune_gemm"):
            raise ValueError("MoE does not support glu_max_autotune_gemm")
        super().__init__(**kwargs)
        if type(experts) is not int or experts < 2 or type(top_k) is not int or not 1 <= top_k <= experts:
            raise ValueError("Expected at least two experts and 1 <= top_k <= experts")
        if routing not in ("expert", "token"):
            raise ValueError("Expected expert or token routing")
        if residual_depth is not None and residual_depth < 1:
            raise ValueError("residual_depth must be positive")
        self.residual_depth = residual_depth
        self.routing = routing
        self.top_k = top_k
        self.up = nn.ModuleList()
        self.down = nn.ModuleList()
        for _ in range(experts - 1):
            self.up.append(deepcopy(self.fc1))
            self.down.append(deepcopy(self.fc2))
        w = self.fc1.weight
        self.router = _Router(self.fc1.in_features, experts, bias=False, device=w.device, dtype=w.dtype)
        self._reset_bank()

    def apply_quantization(self, quantization_config: Any | None) -> None:
        if quantization_config is not None:
            raise ValueError("MoE does not support MLP quantization")

    @torch.no_grad()
    def reset_parameters(self) -> None:
        super().reset_parameters()
        # NormMLP resets the original projections before the bank exists.
        if hasattr(self, "router"):
            self._reset_bank()

    @torch.no_grad()
    def _reset_bank(self) -> None:
        init_linear(self.router)
        for layer in [*self.up, *self.down]:
            assert isinstance(layer, nn.Linear)
            init_linear(layer)
        for layer in [self.fc2, *self.down]:
            assert isinstance(layer, nn.Linear)
            layer.weight.mul_(0 if self.residual_depth is None else (2 * self.residual_depth) ** -0.5)

    def _expert(self, x: Tensor, up: nn.Module, down: nn.Module, active: Tensor | None = None) -> Tensor:
        h = up(x)
        if active is not None:
            # A bias alone can overflow a gated activation on a masked row.
            h = torch.where(active, h, 0.0)
        if self._is_glu:
            value, gate = h.chunk(2, -1)
            if self.limit is not None:
                value = value.clamp(-self.limit, self.limit)
                gate = gate.clamp(max=self.limit)
            if self.extra_bias is not None:
                value = value + self.extra_bias
            h = value * self.activation(gate)
        else:
            h = self.activation(h)
        return down(self.dropout(h))

    def forward(
        self,
        x: Tensor,
        *,
        norm_scale_delta: Tensor | None = None,
        norm_shift: Tensor | None = None,
        output_gate: Tensor | None = None,
    ) -> Tensor:
        if norm_scale_delta is not None or norm_shift is not None or output_gate is not None:
            raise ValueError("MoE does not support conditioning")
        z = self._normalize_input(x, None, None)
        batch, tokens, width = z.shape
        flat = z.flatten(0, 1)
        accum = torch.float64 if z.dtype == torch.float64 else torch.float32
        probs = self.router(z).to(accum).softmax(-1)
        experts = self.router.out_features
        layers = list(zip([self.fc1, *self.up], [self.fc2, *self.down], strict=True))
        if self.routing == "expert":
            # Equal capacity per image. Never compete with other batch items.
            capacity = (tokens * self.top_k + experts - 1) // experts
            scores, indices = probs.transpose(1, 2).topk(capacity, dim=-1, sorted=False)
            offsets = torch.arange(batch, device=z.device)[:, None, None] * tokens
            order = (indices + offsets).transpose(0, 1).reshape(-1)
            scores = scores.transpose(0, 1).reshape(-1)
            groups = flat.index_select(0, order).view(experts, batch * capacity, width).unbind()
            counts = scores.new_zeros(batch * tokens).scatter_add_(0, order, torch.ones_like(scores))
        else:
            scores, indices = probs.flatten(0, 1).topk(self.top_k, dim=-1, sorted=False)
            if torch.compiler.is_compiling() or flat.is_meta:
                # Avoid data-dependent split sizes in exported programs.
                total = torch.zeros_like(flat, dtype=accum)
                output_dtype = flat.dtype
                for i, (up, down) in enumerate(layers):
                    selected = indices == i
                    weight = (selected * (1 + (scores - scores.detach()))).sum(-1, keepdim=True)
                    active = selected.any(-1, keepdim=True)
                    y = self._expert(torch.where(active, flat, 0.0), up, down, active)
                    output_dtype = y.dtype
                    total = total + torch.where(active, y, 0.0).to(accum) * weight
                return self.dropout((total / self.top_k).to(output_dtype).view_as(x))
            ids = indices.flatten()
            permutation = ids.argsort()
            order = permutation // self.top_k
            scores = scores.flatten().index_select(0, permutation)
            # Fixed-size histogram needs only one host transfer for split sizes.
            sizes = ids.new_zeros(experts).scatter_add_(0, ids, torch.ones_like(ids)).tolist()
            groups = flat.index_select(0, order).split(sizes)
            counts = self.top_k

        # Straight-through scores train the router without attenuating the residual.
        y = torch.cat([self._expert(group, up, down) for group, (up, down) in zip(groups, layers, strict=True)])
        output_dtype = y.dtype
        y = y.to(accum) * (1 + (scores - scores.detach()))[:, None]
        if self.routing == "token" and self.top_k == 1:
            inverse = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=x.device))
            return self.dropout(y.to(output_dtype).index_select(0, inverse).view_as(x))
        result = y.new_zeros((batch * tokens, width), dtype=accum).index_add_(0, order, y)
        if isinstance(counts, Tensor):
            result = result / counts.clamp_min(1)[:, None]
        else:
            result = result / counts
        return self.dropout(result.to(output_dtype).view_as(x))
