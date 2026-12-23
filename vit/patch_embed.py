import math
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .initialization import init_conv
from .norm import NormType, make_norm
from .pos_enc import PositionEncoder, create_position_encoder


def _project_normalized_patches(x: Tensor, patch: nn.Conv2d | nn.Conv3d, norm: nn.Module) -> Tensor:
    """Extract disjoint windows in convolution weight order, including partial-grid cropping."""
    dimensions = x.ndim - 2
    for axis, size in enumerate(patch.kernel_size, start=2):
        x = x.unfold(axis, size, size)
    patches = x.movedim(1, dimensions + 1).flatten(1, dimensions).flatten(2)
    return nn.functional.linear(norm(patches), patch.weight.flatten(1), patch.bias)


@torch.compile(fullgraph=True, dynamic=True)
def _project_patches(x: Tensor, weight: Tensor, bias: Tensor | None, indices: Tensor | None) -> Tensor:
    """Keep Conv2d's channel-major patch layout and let autograd differentiate the gather and GEMM."""
    ph, pw = weight.shape[-2:]
    patches = x.unfold(2, ph, ph).unfold(3, pw, pw).permute(0, 2, 3, 1, 4, 5)
    patches = patches.flatten(1, 2).flatten(2)
    if indices is not None:
        patches = patches.gather(1, indices.unsqueeze(-1).expand(-1, -1, patches.size(2)))
    return F.linear(patches, weight.flatten(1), bias)


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _uniform_indices(mask: Tensor) -> Tensor | None:
    # The existing Boolean API has a data-dependent output length. Read the bounds together.
    low, high = torch.stack(torch.aminmax(mask.sum(1))).tolist()
    if low != high or low == 0:
        return None
    rows = torch.arange(mask.size(1), device=mask.device)
    return torch.where(mask, rows, mask.size(1)).sort(1).values[:, :low].contiguous()


class PatchEmbed2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: Sequence[int],
        img_size: Sequence[int],
        pos_enc: PositionEncoder = "fourier",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        pre_norm: NormType | None = None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.patch = nn.Conv2d(
            in_channels,
            hidden_size,
            cast(Any, tuple(patch_size)),
            stride=cast(Any, tuple(patch_size)),
            **factory_kwargs,
        )
        self.pre_norm = (
            make_norm(in_channels * math.prod(patch_size), pre_norm, **factory_kwargs) if pre_norm is not None else None
        )
        self.reset_parameters()
        self.pos_enc = create_position_encoder(
            pos_enc, hidden_size, self.tokenized_size(tuple(img_size)), **factory_kwargs
        )

    def reset_parameters(self) -> None:
        init_conv(self.patch)

    @property
    def patch_size(self) -> tuple[int, int]:
        return cast(tuple[int, int], tuple(self.patch.weight.shape[2:]))

    def tokenized_size(self, size: Sequence[int]) -> tuple[int, int]:
        ht, wt = tuple(s // p for s, p in zip(size, self.patch_size))
        return ht, wt

    def original_size(self, size: tuple[int, int]) -> tuple[int, int]:
        ht, wt = tuple(s * p for s, p in zip(size, self.patch_size))
        return ht, wt

    def _can_project(self, x: Tensor) -> bool:
        return (
            self.pos_enc is None
            and self.pre_norm is None
            and type(self.patch) is nn.Conv2d
            and not _has_hooks(self.patch)
            and x.ndim == 4
            and x.shape[1] == self.patch.in_channels
            and self.patch.stride == self.patch_size
            and self.patch.padding == (0, 0)
            and self.patch.dilation == (1, 1)
            and self.patch.groups == 1
        )

    def _fast_path(self, x: Tensor) -> bool:
        return (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
            and self._can_project(x)
        )

    def forward_masked(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return selected patches and their indices, or dense patches for downstream masking."""
        if (
            not torch.compiler.is_compiling()
            and self._fast_path(x)
            and not _has_hooks(self)
            and mask.dtype == torch.bool
            and mask.device == x.device
            and mask.shape == (x.size(0), math.prod(self.tokenized_size(x.shape[2:])))
            and x.size(0) > 0
        ):
            indices = _uniform_indices(mask)
            if indices is None:
                return self._convolution(x), None
            return self(x, patch_indices=indices), indices
        return self(x), None

    def forward(self, x: Tensor, *, patch_indices: Tensor | None = None) -> Tensor:
        """Optionally project only the specified row-major patch positions for each image."""
        if patch_indices is not None:
            if patch_indices.ndim != 2 or patch_indices.size(0) != x.size(0) or patch_indices.dtype != torch.long:
                raise ValueError("patch_indices must be a [batch, visible] int64 tensor")
            if patch_indices.device != x.device:
                raise ValueError("patch_indices must be on the image device")
            if self._can_project(x):
                return _project_patches(x, self.patch.weight, self.patch.bias, patch_indices)
            y = self._convolution(x)
            return y.gather(1, patch_indices.unsqueeze(-1).expand(-1, -1, y.size(2)))
        if self._fast_path(x):
            return _project_patches(x, self.patch.weight, self.patch.bias, None)
        return self._convolution(x)

    @torch.compile(fullgraph=True, dynamic=True)
    def _convolution(self, x: Tensor) -> Tensor:
        y = (
            self.patch(x).flatten(2).transpose(1, 2)
            if self.pre_norm is None
            else _project_normalized_patches(x, self.patch, self.pre_norm)
        )
        if self.pos_enc is not None:
            pos = self.pos_enc(self.tokenized_size(x.shape[2:]))
            return y + pos
        else:
            return y


class PatchEmbed3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: Sequence[int],
        img_size: Sequence[int],
        pos_enc: PositionEncoder = "fourier",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        pre_norm: NormType | None = None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.patch = nn.Conv3d(
            in_channels,
            hidden_size,
            cast(Any, tuple(patch_size)),
            stride=cast(Any, tuple(patch_size)),
            **factory_kwargs,
        )
        self.pre_norm = (
            make_norm(in_channels * math.prod(patch_size), pre_norm, **factory_kwargs) if pre_norm is not None else None
        )
        self.reset_parameters()
        self.pos_enc = create_position_encoder(
            pos_enc, hidden_size, self.tokenized_size(tuple(img_size)), **factory_kwargs
        )

    def reset_parameters(self) -> None:
        init_conv(self.patch)

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return cast(tuple[int, int, int], tuple(self.patch.weight.shape[2:]))

    def tokenized_size(self, size: Sequence[int]) -> tuple[int, int, int]:
        dt, ht, wt = tuple(s // p for s, p in zip(size, self.patch_size))
        return dt, ht, wt

    def original_size(self, size: Sequence[int]) -> tuple[int, int, int]:
        dt, ht, wt = tuple(s * p for s, p in zip(size, self.patch_size))
        return dt, ht, wt

    @torch.compile(fullgraph=True, dynamic=True)
    def forward(self, x: Tensor) -> Tensor:
        y = (
            self.patch(x).flatten(2).transpose(1, 2)
            if self.pre_norm is None
            else _project_normalized_patches(x, self.patch, self.pre_norm)
        )
        if self.pos_enc is not None:
            pos = self.pos_enc(self.tokenized_size(x.shape[2:]))
            return y + pos
        else:
            return y
