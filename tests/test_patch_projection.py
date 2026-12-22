"""Exercise dense and indexed patch projection with the existing convolution weights."""

import pytest
import torch

from vit import ViTConfig
from vit.patch_embed import PatchEmbed2d, _uniform_indices
from vit.tokens import apply_mask


@pytest.mark.parametrize("variant", ["axial", "spiral", "compass"])
def test_indexed_encoder(variant):
    torch.manual_seed(24)
    model = ViTConfig(
        3,
        (3, 4),
        (12, 20),
        2,
        64,
        128,
        2,
        rope_variant=variant,
        rope_spiral_directions=4,
        num_cls_tokens=1,
        num_register_tokens=2,
        dtype=torch.float32,
        patch_embed_normalization=True,
        activation_checkpointing=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    ).instantiate()
    with torch.no_grad():
        for i in range(len(model.blocks)):
            model.get_block(i).self_attention.out_proj.weight.normal_(std=0.02)
    x = torch.randn(3, 3, 12, 20, requires_grad=True)
    mask = torch.rand(3, 20).argsort(1) < 7
    ids = mask.nonzero()[:, 1].reshape(3, -1)
    expected = model(x, mask).dense_features
    actual = model(x, patch_indices=ids).dense_features
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    dy = torch.randn_like(actual)
    args = (x, *model.parameters())
    grads = torch.autograd.grad(actual, args, dy)
    reference = torch.autograd.grad(expected, args, dy)
    torch.testing.assert_close(grads, reference, atol=3e-4, rtol=2e-4)
    hidden = (~mask).view(3, 1, 4, 5).repeat_interleave(3, 2).repeat_interleave(4, 3)
    assert grads[0].masked_select(hidden).count_nonzero() == 0
    with pytest.raises(ValueError, match="either mask"):
        model(x, mask, patch_indices=ids)


def test_uniform_indices():
    mask = torch.tensor([[False, True, True], [True, False, True]])
    torch.testing.assert_close(_uniform_indices(mask), torch.tensor([[1, 2], [0, 2]]))
    mask[0, 1] = False
    assert _uniform_indices(mask) is None
    assert _uniform_indices(torch.zeros_like(mask)) is None


def test_projection_indices_and_hooks():
    layer = PatchEmbed2d(3, 16, (2, 3), (6, 9), "none")
    x = torch.randn(2, 3, 7, 10)
    ids = torch.tensor([[8, 2, 8], [7, 1, 5]])
    expected = layer(x).gather(1, ids[:, :, None].expand(-1, -1, 16))
    torch.testing.assert_close(layer(x, patch_indices=ids), expected)

    def increment(_module, _args, output: torch.Tensor) -> torch.Tensor:
        return output + 1

    with layer.patch.register_forward_hook(increment):
        torch.testing.assert_close(layer(x, patch_indices=ids), expected + 1)
    for bad in (ids.int(), ids[:1], ids.flatten()):
        with pytest.raises(ValueError, match="patch_indices"):
            layer(x, patch_indices=bad)


@pytest.mark.compile
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_projection_compiled_training(device):
    torch.manual_seed(9)
    layer = PatchEmbed2d(3, 64, (3, 4), (12, 16), "none").to(device)
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for batch, count in [(3, 8), (5, 6)]:
        x = torch.randn(batch, 3, 12, 16, device=device, requires_grad=True)
        mask = torch.rand(batch, 16, device=device).argsort(1) < count
        ids = mask.nonzero()[:, 1].reshape(batch, -1).contiguous()
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            expected = apply_mask(mask, layer.patch(x).flatten(2).transpose(1, 2))
            if device == "cuda":
                auto, selected = layer.forward_masked(x, mask)
                torch.testing.assert_close(selected, ids)
                torch.testing.assert_close(auto, expected, atol=0.002, rtol=0.01)
                ragged = mask.clone()
                ragged[0] = False
                dense, selected = layer.forward_masked(x, ragged)
                assert selected is None
                torch.testing.assert_close(dense, layer.patch(x).flatten(2).transpose(1, 2))
            actual = compiled(x, patch_indices=ids)
        dy = torch.randn_like(actual)
        args = (x, *layer.parameters())
        grads = torch.autograd.grad(actual, args, dy)
        ref = torch.autograd.grad(expected, args, dy)
        for a, b in zip((actual, *grads), (expected, *ref), strict=True):
            assert (a.float() - b.float()).norm() <= (0.01 if device == "cuda" else 1e-5) * b.float().norm()


@pytest.mark.cuda
def test_automatic_compass_mask_and_ragged_fallback():
    torch.manual_seed(7)
    model = (
        ViTConfig(
            3,
            (4, 4),
            (32, 32),
            1,
            64,
            128,
            2,
            rope_variant="compass",
            num_cls_tokens=1,
            qk_normalization=True,
            norm_type="layernorm",
            dtype=torch.float32,
        )
        .instantiate()
        .cuda()
        .eval()
    )
    with torch.no_grad():
        model.get_block(0).self_attention.out_proj.weight.normal_(std=0.02)
    x = torch.randn(4, 3, 32, 32, device="cuda")
    mask = torch.rand(4, 64, device="cuda").argsort(1) < 32
    with torch.autocast("cuda", torch.bfloat16):
        for ragged in (False, True):
            if ragged:
                mask[0] = False
            with model.stem.patch.register_forward_hook(lambda *_: None):
                ref = model(x, mask).dense_features
            y = model(x, mask).dense_features
            torch.testing.assert_close(y, ref, atol=0.005, rtol=0.01)
