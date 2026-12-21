import math
from collections.abc import Sequence
from typing import Any, cast

import torch
import torch.nn as nn
from torch import Tensor

from .initialization import init_conv
from .norm import NormType, make_norm
from .pos_enc import PositionEncoder, create_position_encoder


def _project_patches(x: Tensor, patch: nn.Conv2d | nn.Conv3d, norm: nn.Module) -> Tensor:
    """Extract disjoint windows in convolution weight order, including partial-grid cropping."""
    dimensions = x.ndim - 2
    for axis, size in enumerate(patch.kernel_size, start=2):
        x = x.unfold(axis, size, size)
    patches = x.movedim(1, dimensions + 1).flatten(1, dimensions).flatten(2)
    return nn.functional.linear(norm(patches), patch.weight.flatten(1), patch.bias)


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

    @torch.compile(fullgraph=True, dynamic=True)
    def forward(self, x: Tensor) -> Tensor:
        y = (
            self.patch(x).flatten(2).transpose(1, 2)
            if self.pre_norm is None
            else _project_patches(x, self.patch, self.pre_norm)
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
            else _project_patches(x, self.patch, self.pre_norm)
        )
        if self.pos_enc is not None:
            pos = self.pos_enc(self.tokenized_size(x.shape[2:]))
            return y + pos
        else:
            return y
