"""Check the specialized MLP and its stochastic activation against PyTorch."""

import pytest
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from vit.fused import _HAS_TRITON, NormMLP


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not _HAS_TRITON, reason="Requires CUDA Triton")]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("p", [0.1, 0.5])
def test_swiglu_mask_and_both_gradients(dtype, p):
    from vit.swiglu_dropout import SwiGLUDropout

    torch.manual_seed(13)
    # Nonzero inputs make the sampled mask observable. Include a partial final block.
    x = torch.rand(7, 19, 514, device="cuda", dtype=dtype).add_(0.1).requires_grad_()
    y = SwiGLUDropout.apply(x, p)
    mask = y != 0
    assert abs(mask.float().mean().item() - (1 - p)) < 0.015
    a, g = x.float().chunk(2, -1)
    expected = (a * F.silu(g) * mask / (1 - p)).to(dtype)
    dy = torch.randn_like(x)[..., ::2]
    dx = torch.autograd.grad(y, x, dy)[0]
    reference = torch.autograd.grad(expected, x, dy)[0]
    torch.testing.assert_close(y, expected)
    torch.testing.assert_close(dx, reference)


@pytest.mark.compile
def test_compiled_specialized_mlp_checkpoint_and_export():
    torch.manual_seed(123)
    layer = NormMLP(
        64,
        128,
        activation="swiglu",
        norm_type="layernorm",
        num_global_tokens=8,
        dropout=0.1,
        device=torch.device("cuda"),
    )
    assert isinstance(layer.visual_norm, torch.nn.LayerNorm)
    assert layer.visual_norm.bias is not None
    with torch.no_grad():
        layer.visual_norm.bias.normal_()
        layer.visual_norm.weight.uniform_(0.5, 1.5)
    x = torch.randn(4, 40, 64, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)

    def evaluate(fn):
        torch.manual_seed(42)
        with torch.autocast("cuda", torch.bfloat16):
            y = fn(x)
        return y, *torch.autograd.grad(y, (x, *layer.parameters()), dy)

    direct = evaluate(layer)
    recomputed = evaluate(lambda t: checkpoint(layer, t, use_reentrant=False))
    torch.testing.assert_close(direct, recomputed)
    assert all(t.isfinite().all() for t in direct)
    with torch.autocast("cuda", torch.bfloat16):
        assert not torch.equal(direct[0], layer(x))
    # Export training as ordinary dropout too, even though inference bypasses it.
    ep = torch.export.export(layer, (x,), strict=True)
    assert "triton_kernel" not in ep.graph_module.code
    assert "dropout" in ep.graph_module.code
    layer.eval()
    expected = evaluate(lambda t: layer._forward_with_intermediates(t).output)
    actual = evaluate(layer)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.float(), b.float(), atol=0.02, rtol=0.02)


@pytest.mark.compile
def test_compiled_swiglu_dynamic_mask_replay():
    from vit.swiglu_dropout import SwiGLUDropout

    @torch.compile(fullgraph=True, dynamic=True)
    def fused(x):
        return SwiGLUDropout.apply(x, 0.1)

    torch.manual_seed(38)
    for length in (40, 106, 136):
        x = torch.randn(3, length, 512, device="cuda", requires_grad=True)
        # A kept zero can have a nonzero derivative. Recover the mask on ones instead.
        with torch.no_grad():
            x[0, 0, 0] = 0
        probe = torch.ones_like(x, requires_grad=True)
        torch.manual_seed(42)
        mask = fused(probe) != 0
        torch.manual_seed(42)
        y = fused(x)
        assert not torch.equal(mask, fused(probe) != 0)
        assert abs(mask.float().mean().item() - 0.9) < 0.01
        linear, gate = x.chunk(2, -1)
        expected = linear * F.silu(gate) * mask / 0.9
        dy = torch.randn_like(y)
        torch.testing.assert_close(y, expected)
        torch.testing.assert_close(torch.autograd.grad(y, x, dy), torch.autograd.grad(expected, x, dy))
