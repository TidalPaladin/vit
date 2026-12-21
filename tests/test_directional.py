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
