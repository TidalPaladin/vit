import math

import pytest
import torch

from vit.rope import RopePositionEmbedding
from vit.vit import ViTConfig


def test_spiral_orthogonal_frequency_groups():
    rope = RopePositionEmbedding(32, num_heads=1, variant="spiral", spiral_directions=4, dtype=torch.float64)
    coords = rope.coordinates(3, 5)
    angles = []
    for i in range(16):
        angle = (i // 8 * 2 + i // 2 % 2) * math.pi / 4
        angles.append(
            (coords[:, 0] * math.cos(angle) + coords[:, 1] * math.sin(angle)) * 3 * math.pi / 100 ** ((i % 8) / 8)
        )
    expected = torch.stack(angles, -1).repeat(1, 2)
    torch.testing.assert_close(rope(H=3, W=5), torch.stack([expected.sin(), expected.cos()]))


@pytest.mark.parametrize("mix", [False, True])
def test_compass_phasors(mix):
    rope = RopePositionEmbedding(32, num_heads=2, variant="compass", depth=2, compass_dft=mix, dtype=torch.float64)
    with torch.no_grad():
        rope.azimuth[1].normal_()
    coords = rope.coordinates(3, 5)
    z = torch.polar(rope.radius[1], rope.azimuth[1])
    if mix:
        z = torch.fft.fft(z, norm="ortho")
    phase = torch.einsum("td,hpd->htp", coords, torch.view_as_real(z)).repeat(1, 1, 2)
    torch.testing.assert_close(rope.project(coords, 1), torch.stack([phase.sin(), phase.cos()]))


@pytest.mark.parametrize("variant", ["spiral", "compass"])
def test_directional_encoder(variant):
    model = ViTConfig(
        3,
        (4, 4),
        (12, 16),
        2,
        64,
        128,
        4,
        dtype=torch.float32,
        rope_variant=variant,
        rope_rescale_coords=2.0,
        num_cls_tokens=1,
        num_register_tokens=1,
        activation_checkpointing=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    ).instantiate()
    for i in range(2):
        torch.nn.init.normal_(model.get_block(i).self_attention.out_proj.weight, std=0.02)
    x = torch.randn(2, 3, 12, 16)
    mask = torch.arange(12).expand(2, -1) % 2 == 0
    out = model(x, mask, rope_seed=42).visual_tokens
    torch.testing.assert_close(out, model(x, mask, rope_seed=42).visual_tokens)
    out[..., 0].sum().backward()
    assert model.rope is not None
    if variant == "compass":
        for parameter in model.rope.parameters():
            assert parameter.grad is not None and parameter.grad.abs().sum((-1, -2)).gt(0).all()
    model.eval()
    exported = torch.export.export(model, (x,)).module()
    torch.testing.assert_close(exported(x).visual_tokens, model(x).visual_tokens)


@pytest.mark.parametrize("mix", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
def test_compass_grid_matches_selected_projection(mix, ragged):
    from vit.rope import IndexedRotations, apply_rope
    from vit.tokens import apply_mask

    torch.manual_seed(41)
    rope = RopePositionEmbedding(
        32, num_heads=2, variant="compass", depth=3, compass_dft=mix, dtype=torch.float64, rescale_coords=2.0
    )
    with torch.no_grad():
        rope.azimuth.normal_()
    coords = rope.coordinates(3, 5, 42)
    mask = torch.rand(4, 15).argsort(1) < 7
    if ragged:
        mask[1] = False
    selected = apply_mask(mask, coords.expand(4, -1, -1))
    rows = apply_mask(mask, torch.arange(1, 16).expand(4, -1).unsqueeze(-1)).squeeze(-1)
    grid = rope.compass_grid(torch.nn.functional.pad(coords, (0, 0, 1, 0)))
    x = torch.randn(4, 2, 10, 16, dtype=torch.float64, requires_grad=True)
    expected = torch.stack([apply_rope(x, rope.project(selected, i)) for i in range(3)])
    actual = torch.stack([apply_rope(x, IndexedRotations(layer, rows).select()) for layer in grid])
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(actual)
    params = (x, rope.radius, rope.azimuth)
    for a, b in zip(
        torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad), strict=True
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("grid", [14, 16])
@pytest.mark.parametrize("masked", [True, False])
def test_compass_encoder_matches_per_layer_reference(grid, masked):
    from vit.tokens import apply_mask

    torch.manual_seed(43)
    patch = 224 // grid
    model = (
        ViTConfig(
            3,
            (patch, patch),
            (224, 224),
            2,
            64,
            128,
            4,
            dtype=torch.float32,
            rope_variant="compass",
            rope_rescale_coords=2.0,
            num_cls_tokens=1,
            num_register_tokens=2,
            specialize_global_token_norms=True,
            specialize_global_token_qkv_blocks=1,
            activation_checkpointing=masked,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            drop_path_rate=0.25,
        )
        .instantiate()
        .train(masked)
    )
    for i in range(2):
        torch.nn.init.normal_(model.get_block(i).self_attention.out_proj.weight, std=0.02)
    x = torch.randn(4, 3, 224, 224, requires_grad=True)
    mask = torch.rand(4, grid**2).argsort(1) < grid**2 // 2 if masked else None
    rng = torch.get_rng_state()
    actual = model(x, mask, rope_seed=42).dense_features
    torch.set_rng_state(rng)
    tokens = model.normalize_patch_embeddings(model.stem(x))
    tokens = model.add_prefix_tokens(apply_mask(mask, tokens) if mask is not None else tokens)
    prepared = model.prepare_rotations((grid, grid), mask, 42)
    for i in range(2):
        tokens = model.get_block(i)(tokens, rope=model.block_rotations(prepared, i))
    expected = model.output_norm(tokens)
    torch.testing.assert_close(actual, expected)
    assert model.rope is not None
    grad = torch.randn_like(actual)
    params = (x, model.rope.radius, model.rope.azimuth)
    for a, b in zip(
        torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad), strict=True
    ):
        torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-4)


@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("grid", [14, 16])
def test_compiled_indexed_compass_attention(grid):
    from vit.attention import SelfAttention
    from vit.rope import IndexedRotations

    torch.manual_seed(44)
    device = torch.device("cuda")
    attention = SelfAttention(
        64,
        4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        norm_type="layernorm",
        qk_normalization=True,
        num_global_tokens=2,
        specialize_norms=True,
        specialize_qkv=grid == 14,
        device=device,
    )
    rope = RopePositionEmbedding(64, num_heads=4, variant="compass", device=device)
    coords = rope.coordinates(grid, grid)
    ids = torch.rand(4, grid**2, device=device).argsort(1)[:, : grid**2 // 2]
    x = torch.randn(4, ids.shape[1] + 2, 64, device=device, requires_grad=True)
    # Compare both full-graph attention paths with nonzero output weights.
    torch.nn.init.normal_(attention.out_proj.weight, std=0.02)
    expected = attention(x, rope=rope.project(coords[ids]))
    actual = attention(x, rope=IndexedRotations(rope.compass_grid(coords)[0], ids))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    grad = torch.randn_like(actual)
    params = (x, rope.radius, rope.azimuth, attention.qkv_proj.weight)
    for a, b in zip(
        torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad), strict=True
    ):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
