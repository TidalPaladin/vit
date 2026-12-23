"""Compare the fused LayerNorm and indexed rotation with the original operator graph."""

import pytest
import torch

from vit.attention import _HAS_TRITON, SelfAttention, _self_attention_qk
from vit.rope import IndexedRotations, RopePositionEmbedding


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not _HAS_TRITON, reason="Requires CUDA Triton")]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("prefix", [0, 3])
def test_fused_qk_gradients(dtype, prefix):
    torch.manual_seed(32)
    # Uneven tiles, repeated positions, non-identity affine parameters, strided QKV views.
    device = torch.device("cuda")
    qkv = torch.randn(3, 13 + prefix, 3, 4, 32, device=device, dtype=dtype, requires_grad=True)
    q, k, _ = qkv.transpose(1, 3).unbind(2)
    params = [torch.randn(32, device=device, requires_grad=True) for _ in range(4)]
    qw, qb, kw, kb = params
    ids = torch.randint(8, (3, 13), device=device)
    grid = torch.randn(2, 4, 8, 16, device=device, requires_grad=True)
    with torch.autocast("cuda", torch.bfloat16, enabled=dtype == torch.bfloat16):
        expected = _self_attention_qk(q, k, qw, qb, kw, kb, True, 1e-5, True, IndexedRotations(grid, ids, False))
        actual = _self_attention_qk(q, k, qw, qb, kw, kb, True, 1e-5, True, IndexedRotations(grid, ids))
    assert type(actual[0].grad_fn).__name__ == "FusedQKBackward"
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-5)
    grads = [torch.randn_like(t) for t in actual]
    inputs = (qkv, *params, grid)
    for a, b in zip(
        torch.autograd.grad(actual, inputs, grads), torch.autograd.grad(expected, inputs, grads), strict=True
    ):
        if a.dtype == torch.bfloat16:
            # Two FP32 reductions can round to neighboring BF16 values.
            torch.testing.assert_close(a, b, atol=1e-5, rtol=0.008)
        else:
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)


@pytest.mark.compile
@pytest.mark.parametrize("grid", [8, 14, 16])
def test_compiled_fused_attention(grid):
    torch.manual_seed(51)
    device = torch.device("cuda")
    layer = SelfAttention(
        128,
        4,
        hidden_dropout=0,
        attention_dropout=0,
        bias=False,
        norm_type="layernorm",
        qk_normalization=True,
        num_global_tokens=8,
        specialize_norms=True,
        specialize_qkv=grid != 14,
        device=device,
    )
    rope = RopePositionEmbedding(128, num_heads=4, variant="compass", device=device)
    with torch.no_grad():
        rope.azimuth.normal_()
        layer.out_proj.weight.normal_(std=0.02)
    coords = rope.coordinates(grid, grid)
    ids = torch.rand(4, grid**2, device=device).argsort(1)[:, : grid**2 // 2].contiguous()
    x = torch.randn(4, 8 + ids.shape[1], 128, device=device, requires_grad=True)
    with torch.autocast("cuda", torch.bfloat16):
        expected = layer(x, rope=IndexedRotations(rope.compass_grid(coords)[0], ids, False))
        actual = layer(x, rope=IndexedRotations(rope.compass_grid(coords)[0], ids))
    grad = torch.randn_like(actual)
    params = (x, rope.radius, rope.azimuth, *layer.parameters())
    outputs = (actual, *torch.autograd.grad(actual, params, grad))
    references = (expected, *torch.autograd.grad(expected, params, grad))
    for a, b in zip(outputs, references, strict=True):
        torch.testing.assert_close(a.float(), b.float(), atol=0.003, rtol=0.01)


def test_indexed_qk_strided_fallback_and_export():
    class Layer(torch.nn.Module):
        def forward(self, qkv, weight, bias, grid, indices):
            q, k, _ = qkv.transpose(1, 3).unbind(2)
            return _self_attention_qk(
                q, k, weight, bias, weight, bias, True, 1e-5, True, IndexedRotations(grid, indices)
            )

    device = torch.device("cuda")
    layer = Layer()
    qkv = torch.randn(3, 9, 3, 4, 32, device=device, requires_grad=True)
    weight = torch.randn(32, device=device)
    bias = torch.randn_like(weight)
    grid = torch.randn(2, 4, 7, 16, device=device)
    ids = torch.randint(7, (3, 14), device=device)[:, ::2]
    args = (qkv, weight, bias, grid)
    expected = layer(*args, ids)
    assert type(expected[0].grad_fn).__name__ != "FusedQKBackward"
    with torch.no_grad():
        exported = torch.export.export(layer, (*args, ids.contiguous()), strict=True).module()
        torch.testing.assert_close(exported(*args, ids.contiguous()), expected)
        torch.testing.assert_close(layer(*args, ids.contiguous()), expected, atol=5e-6, rtol=2e-5)
