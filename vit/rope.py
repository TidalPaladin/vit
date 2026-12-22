# SPDX-License-Identifier: Apache-2.0
"""Two-dimensional rotary position embeddings."""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

import torch
from torch import Tensor, nn


RopeVariant = Literal["axial", "spiral", "compass"]
CoordinateNormalization = Literal["min", "max", "separate"]
_AXIS_COUNT = 2
_ROTARY_PAIR_SIZE = 2
_HEAD_DIMENSION_MULTIPLE = _AXIS_COUNT * _ROTARY_PAIR_SIZE
_FULL_ROTATION_RADIANS = 2 * math.pi


class IndexedRotations(NamedTuple):
    """A per-layer grid and the visible grid rows for each example."""

    grid: Tensor
    indices: Tensor
    fuse_qk: bool = True

    def select(self) -> Tensor:
        rows = self.grid.permute(2, 0, 1, 3).index_select(0, self.indices.flatten())
        return rows.view(*self.indices.shape, *rows.shape[1:]).permute(2, 0, 3, 1, 4)


class RopePositionEmbedding(nn.Module):
    """Create 2D RoPE sine and cosine tables for an image token grid."""

    periods: Tensor
    _output: Tensor

    @property
    def dtype(self) -> torch.dtype:
        return self._output.dtype

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        """Move fixed geometry with the module without rounding it to half precision."""
        geometry = {name: value for name, value in self.named_buffers(recurse=False) if name != "_output"}
        super()._apply(fn, recurse)
        for name, original in geometry.items():
            converted = self.get_buffer(name)
            if converted.dtype in (torch.float16, torch.bfloat16) and not original.is_meta:
                setattr(self, name, original.to(device=converted.device))
        return self

    def __init__(
        self,
        embed_dim: int,
        *,
        num_heads: int,
        variant: RopeVariant = "axial",
        depth: int = 1,
        spiral_directions: int = 16,
        spiral_scale: float = 1.5,
        compass_dft: bool = True,
        base: float | None = 100.0,
        min_period: float | None = None,
        max_period: float | None = None,
        normalize_coords: CoordinateNormalization = "separate",
        shift_coords: float | None = None,
        jitter_coords: float | None = None,
        rescale_coords: float | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        super().__init__()
        assert embed_dim % (_HEAD_DIMENSION_MULTIPLE * num_heads) == 0

        has_period_range = min_period is not None and max_period is not None
        if (base is None and not has_period_range) or (base is not None and has_period_range):
            raise ValueError("Either `base` or `min_period`+`max_period` must be provided.")

        head_dim = embed_dim // num_heads
        self.base = base
        self.min_period = min_period
        self.max_period = max_period
        self.D_head = head_dim
        self.normalize_coords = normalize_coords
        self.shift_coords = shift_coords
        self.jitter_coords = jitter_coords
        self.rescale_coords = rescale_coords
        self.register_buffer("_output", torch.empty(0, device=device, dtype=dtype), persistent=False)

        compute_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        periods = self._make_periods(head_dim, dtype=compute_dtype, device=device)
        self.register_buffer("periods", periods, persistent=True)

        if variant not in ("axial", "spiral", "compass"):
            raise ValueError(f"Unknown RoPE variant: {variant}")
        self.variant = variant
        self.compass_dft = compass_dft
        pairs = head_dim // 2
        if variant == "spiral":
            if spiral_directions < 2 or spiral_directions % 2 or spiral_scale <= 0 or not math.isfinite(spiral_scale):
                raise ValueError("Spiral requires an even positive direction count and positive finite scale")
            # Adjacent frequency pairs share a direction and its perpendicular.
            count = min(spiral_directions, 2 * ((len(periods) + 1) // 2))
            index = torch.arange(len(periods), device=device)
            phi = ((index // 2) % (count // 2)).to(periods.dtype) * (math.pi / count)
            phi = torch.cat((phi, phi + math.pi / 2))
            self.register_buffer("directions", torch.stack((phi.cos(), phi.sin())) * spiral_scale, persistent=False)
        elif variant == "compass":
            shape = (depth, num_heads, pairs)
            angle = torch.arange(pairs, device=device, dtype=periods.dtype) * (_FULL_ROTATION_RADIANS / pairs)
            self.radius = nn.Parameter((_FULL_ROTATION_RADIANS / periods).repeat_interleave(2).expand(shape).clone())
            self.azimuth = nn.Parameter(angle.expand(shape).clone())
            if compass_dft:
                # Real matrices keep the unitary transform exportable without complex operators.
                phase = angle[:, None] * torch.arange(pairs, device=device, dtype=periods.dtype)
                self.register_buffer("real", phase.cos() / math.sqrt(pairs), persistent=False)
                self.register_buffer("imag", -phase.sin() / math.sqrt(pairs), persistent=False)

    directions: Tensor
    real: Tensor
    imag: Tensor

    def coordinates(self, H: int, W: int, rope_seed: int | None = None) -> Tensor:
        """Sample one coordinate transform shared by all layers."""
        coordinates = self._make_coordinates(H, W)
        if self.training:
            coordinates = self._augment_coordinates(coordinates, self._make_generator(rope_seed, coordinates.device))
        return coordinates

    def _frequencies(self, coordinates: Tensor, layers: int | slice) -> tuple[Tensor, Tensor]:
        radius = self.radius[layers].to(coordinates)
        angle = self.azimuth[layers].to(coordinates)
        x, y = radius * angle.cos(), radius * angle.sin()
        if self.compass_dft:
            with torch.autocast(device_type=coordinates.device.type, enabled=False):
                real, imag = self.real.to(coordinates), self.imag.to(coordinates)
                x, y = x @ real - y @ imag, x @ imag + y @ real
        return x, y

    def compass_grid(self, coordinates: Tensor) -> Tensor:
        """Project the shared grid once per layer and store one rotation per feature pair."""
        x, y = self._frequencies(coordinates, slice(None))
        angles = coordinates[:, 0, None] * x.unsqueeze(-2) + coordinates[:, 1, None] * y.unsqueeze(-2)
        return torch.stack((angles.sin(), angles.cos()), dim=1).to(self.dtype)

    def project(self, coordinates: Tensor, layer: int = 0) -> Tensor:
        """Map [..., tokens, 2] coordinates to rotations, adding a head axis for Compass."""
        if self.variant == "compass":
            x, y = self._frequencies(coordinates, layer)
            half_angles = (
                coordinates[..., None, :, 0, None] * x[:, None, :] + coordinates[..., None, :, 1, None] * y[:, None, :]
            )
        elif self.variant == "spiral":
            projections = (coordinates.unsqueeze(-1) * self.directions).sum(-2)
            half_angles = projections * (_FULL_ROTATION_RADIANS / self.periods).repeat(2)
        else:
            half_angles = (coordinates.unsqueeze(-1) * (_FULL_ROTATION_RADIANS / self.periods)).flatten(-2)
        angles = torch.cat((half_angles, half_angles), dim=-1)
        return torch.stack((angles.sin(), angles.cos())).to(self.dtype)

    def forward(self, *, H: int, W: int, rope_seed: int | None = None) -> Tensor:
        """Return the shared table or the first Compass layer."""
        return self.project(self.coordinates(H, W, rope_seed))

    if TYPE_CHECKING:

        def __call__(self, H: int, W: int, rope_seed: int | None = None) -> Tensor:
            return self.forward(H=H, W=W, rope_seed=rope_seed)

    def _make_periods(
        self,
        head_dim: int,
        *,
        dtype: torch.dtype | None,
        device: torch.device | None,
    ) -> Tensor:
        frequencies_per_axis = head_dim // _HEAD_DIMENSION_MULTIPLE
        if self.base is not None:
            exponents = torch.arange(frequencies_per_axis, dtype=dtype, device=device) / frequencies_per_axis
            return self.base**exponents

        assert self.min_period is not None and self.max_period is not None
        exponents = torch.linspace(0, 1, frequencies_per_axis, dtype=dtype, device=device)
        period_ratio = self.max_period / self.min_period
        return self.min_period * period_ratio**exponents

    def _make_coordinates(self, height: int, width: int) -> Tensor:
        height_denominator, width_denominator = self._coordinate_denominators(height, width)
        options = {
            "device": self.periods.device,
            "dtype": torch.float64 if self.periods.dtype == torch.float64 else torch.float32,
        }
        height_centers = (torch.arange(height, **options) + 0.5) / height_denominator
        width_centers = (torch.arange(width, **options) + 0.5) / width_denominator
        coordinates = torch.cartesian_prod(height_centers, width_centers).reshape(height * width, _AXIS_COUNT)
        return coordinates.mul(2).sub(1)

    def _coordinate_denominators(self, height: int, width: int) -> tuple[int, int]:
        match self.normalize_coords:
            case "separate":
                return height, width
            case "min":
                denominator = min(height, width)
                return denominator, denominator
            case "max":
                denominator = max(height, width)
                return denominator, denominator
            case _:
                raise ValueError(f"Unknown normalize_coords: {self.normalize_coords}")

    def _augment_coordinates(self, coordinates: Tensor, generator: torch.Generator | None) -> Tensor:
        options = {"device": coordinates.device, "dtype": coordinates.dtype}

        if self.shift_coords is not None:
            shift = torch.empty(_AXIS_COUNT, **options).uniform_(
                -self.shift_coords,
                self.shift_coords,
                generator=generator,
            )
            coordinates = coordinates + shift

        if self.jitter_coords is not None:
            jitter = self._sample_log_uniform((_AXIS_COUNT,), self.jitter_coords, coordinates, generator)
            coordinates = coordinates * jitter

        if self.rescale_coords is not None:
            scale = self._sample_log_uniform((1,), self.rescale_coords, coordinates, generator)
            coordinates = coordinates * scale

        return coordinates

    @staticmethod
    def _sample_log_uniform(
        shape: tuple[int, ...],
        limit: float,
        reference: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        log_limit = math.log(limit)
        samples = torch.empty(shape, device=reference.device, dtype=reference.dtype)
        return samples.uniform_(-log_limit, log_limit, generator=generator).exp_()

    @staticmethod
    def _make_generator(seed: int | None, device: torch.device) -> torch.Generator | None:
        if seed is None:
            return None
        generator = torch.Generator(device=device)
        generator.manual_seed(seed)
        return generator


def rope_rotate_half(x: Tensor) -> Tensor:
    """Rotate the two feature halves by 90 degrees."""
    first_half, second_half = x.chunk(2, dim=-1)
    return torch.cat((-second_half, first_half), dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    """Apply a precomputed rotary table to a tensor."""
    return x * cos + rope_rotate_half(x) * sin


def apply_rope(x: Tensor, rope: Tensor) -> Tensor:
    """Apply RoPE to non-prefix tokens while preserving the input dtype."""
    sin, cos = rope
    original_dtype = x.dtype
    working = x.type_as(rope)

    prefix_length = working.shape[-2] - sin.shape[-2]
    assert prefix_length >= 0

    prefix = working[:, :, :prefix_length, :]
    visual = working[:, :, prefix_length:, :]
    if sin.shape[-1] * 2 == x.shape[-1]:
        first, second = visual.chunk(2, dim=-1)
        rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    else:
        rotated = rope_apply(visual, sin, cos)
    return torch.cat((prefix, rotated), dim=-2).to(original_dtype)
