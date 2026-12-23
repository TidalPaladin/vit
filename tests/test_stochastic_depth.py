"""Parity checks for selection and residual merging on the dense encoder path."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from vit import stochastic_depth
from vit.layer_scale import LayerScale
from vit.rope import IndexedRotations
from vit.transformer import TransformerEncoderLayer, _merge_residual_subset


@pytest.mark.parametrize("prefix", [None, 0, 3])
@pytest.mark.parametrize("keep", [1, 5])
def test_unique_row_gradients(prefix, keep):
    torch.manual_seed(8)
    x = torch.randn(7, 9, 16, requires_grad=True)
    ids = torch.tensor([6, 1, 0, 5, 4])[:keep]
    scale = LayerScale(16, num_global_tokens=prefix) if prefix is not None else torch.nn.Identity()
    for param in scale.parameters():
        torch.nn.init.normal_(param)
    dy = torch.randn_like(x)
    shortcut, sub, inverse = stochastic_depth.split(x, ids)
    if isinstance(scale, LayerScale):
        actual = stochastic_depth.merge(
            shortcut, sub.square(), ids, inverse, scale.gamma, scale.visual_gamma, scale.num_global_tokens
        )
    else:
        actual = stochastic_depth.merge(shortcut, sub.square(), ids, inverse, None, None, 0)
    expected = _merge_residual_subset(x, scale(x.index_select(0, ids).square()), ids, 7 / keep)
    torch.testing.assert_close(actual, expected)
    args = (x, *scale.parameters())
    torch.testing.assert_close(torch.autograd.grad(actual, args, dy), torch.autograd.grad(expected, args, dy))


@pytest.mark.cuda
@pytest.mark.compile
def test_compiled_stochastic_depth():
    from benchmark.stochastic_depth import reference

    torch.manual_seed(321)
    layer = TransformerEncoderLayer(
        128,
        256,
        4,
        hidden_dropout=0.1,
        attention_dropout=0.1,
        attention_bias=False,
        activation="swiglu",
        layer_scale=0.1,
        drop_path_rate=0.25,
        norm_type="layernorm",
        qk_normalization=True,
        specialize_global_token_norms=True,
        specialize_global_token_qkv=True,
        num_global_tokens=3,
        device=torch.device("cuda"),
    )
    with torch.no_grad():
        layer.self_attention.out_proj.weight.normal_(std=0.02)
        layer.mlp.fc2.weight.normal_(std=0.02)
    for batch, length in [(9, 13), (12, 17)]:
        x = torch.randn(batch, length + 3, 128, device="cuda", requires_grad=True)
        grid = torch.randn(2, 4, 31, 16, device="cuda", requires_grad=True)
        ids = torch.randint(31, (batch, length), device="cuda")
        rope = IndexedRotations(grid, ids)
        dy = torch.randn_like(x)

        def run(fn):
            torch.manual_seed(49)
            with torch.autocast("cuda", torch.bfloat16):
                y = fn(x)
            return (y, *torch.autograd.grad(y, (x, grid, *layer.parameters()), dy))

        expected = run(lambda t: reference(layer, reference(layer, t, rope), None))
        actual = run(lambda t: layer(t, rope))
        recomputed = run(lambda t: checkpoint(layer, t, rope, use_reentrant=False))
        for a, b, c in zip(actual, expected, recomputed, strict=True):
            torch.testing.assert_close(a, c, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(a, b, atol=0.003, rtol=0.01)


@pytest.mark.cuda
@pytest.mark.compile
def test_outer_compile_and_export():
    layer = TransformerEncoderLayer(
        64,
        128,
        4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        layer_scale=0.1,
        drop_path_rate=0.25,
        device=torch.device("cuda"),
    )
    with torch.no_grad():
        layer.self_attention.out_proj.weight.normal_(std=0.02)
        layer.mlp.fc2.weight.normal_(std=0.02)
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for batch in [8, 12]:
        x = torch.randn(batch, 11, 64, device="cuda", requires_grad=True)
        y = compiled(x)
        assert y.shape == x.shape
        assert torch.autograd.grad(y.sum(), x)[0].isfinite().all()
    training = torch.export.export(layer, (x,), strict=True)
    assert "index_add" in training.graph_module.code
    assert "randperm" in training.graph_module.code
    layer.eval()
    with torch.no_grad():
        exported = torch.export.export(layer, (x,), strict=True).module()
        torch.testing.assert_close(exported(x), layer(x), atol=1e-5, rtol=1e-4)
