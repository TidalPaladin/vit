"""Numerical and export checks for the SwiGLU training epilogues."""

import pytest
import torch
import torch.nn.functional as F

from vit.fused import _HAS_TRITON, NormMLP


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not _HAS_TRITON, reason="Requires CUDA Triton")]


@pytest.mark.compile
@pytest.mark.parametrize("hidden_size,width,p", [(384, 1536, 0.1), (192, 320, 0.27)])
def test_compiled_epilogue_gradients(hidden_size, width, p):
    from vit.swiglu_dropout import SwiGLUDropout
    from vit.swiglu_gemm import _draw, _GatedMLP

    @torch.compile(fullgraph=True, dynamic=True)
    def fused(x, w, b, v, c, seed, output_seed):
        return _GatedMLP.apply(x, w, b, v, c, p, seed, output_seed)

    def sample(*shape):
        return torch.randn(*shape, device="cuda").mul_(0.03).bfloat16().requires_grad_()

    torch.manual_seed(77)
    w, b, v, c = sample(2 * width, hidden_size), sample(2 * width), sample(hidden_size, width), sample(hidden_size)
    for length in (40, 106, 136):
        # A partial tile exercises row masking in all three kernels.
        rows = 5 * length
        x, dy = sample(rows, hidden_size), sample(rows, hidden_size)
        args = (x, w, b, v, c)
        torch.manual_seed(929)
        actual = fused(*args, _draw(x), _draw(x))
        torch.manual_seed(929)
        hidden = SwiGLUDropout.apply(F.linear(x, w, b), p)
        # Obtain the output mask from the established flat Philox implementation.
        ones = x.new_ones((rows, 2 * hidden_size))
        mask = SwiGLUDropout.apply(ones, p) != 0
        expected = (F.linear(hidden, v, c).float() * mask * (1 / (1 - p))).bfloat16()
        grads = torch.autograd.grad(actual, args, dy)
        reference = torch.autograd.grad(expected, args, dy)
        for a, r in zip((actual, *grads), (expected, *reference), strict=True):
            assert (a.float() - r.float()).norm() < 0.01 * r.float().norm()


def test_gemm_trial_export():
    from benchmark.swiglu_gemm import GemmTrial

    trial = GemmTrial("combined")
    x = torch.randn(3, 40, 384, device="cuda")
    training = torch.export.export(trial, (x,), strict=True)
    assert "triton_kernel" not in training.graph_module.code
    assert "dropout" in training.graph_module.code
    trial.eval()
    with torch.no_grad():
        exported = torch.export.export(trial, (x,), strict=True).module()
        torch.testing.assert_close(exported(x), trial.layer._forward_with_intermediates(x).output)


@pytest.mark.compile
@pytest.mark.parametrize("hidden,width,bias,p,prefix", [(192, 448, False, 0.0, 0), (128, 320, True, 0.27, 3)])
def test_production_gemm(hidden, width, bias, p, prefix):
    torch.manual_seed(87)
    layer = NormMLP(
        hidden,
        width,
        bias=bias,
        activation="swiglu",
        norm_type="layernorm" if prefix else "rmsnorm",
        num_global_tokens=prefix,
        dropout=p,
        device=torch.device("cuda"),
    )
    compiled = torch.compile(layer, fullgraph=True, dynamic=True)
    for length in [23, 47]:
        x = torch.randn(3, length, hidden, device="cuda", requires_grad=True)
        with torch.autocast("cuda", torch.bfloat16):
            assert layer._can_fuse_gemm(x)
            torch.manual_seed(11)
            actual = compiled(x)
            torch.manual_seed(11)
            replay = layer(x)
            torch.testing.assert_close(actual, replay)
            if not p:
                expected = layer._forward_with_intermediates(x).output
            else:
                expected = replay
        dy = torch.randn_like(actual)
        args = (x, *layer.parameters())
        grads = torch.autograd.grad(actual, args, dy)
        reference = torch.autograd.grad(expected, args, dy)
        for a, r in zip((actual, *grads), (expected, *reference), strict=True):
            assert (a.float() - r.float()).norm() <= 0.012 * r.float().norm()


@pytest.mark.parametrize(
    "kw",
    [
        {"hidden_size": 96},
        {"ffn_hidden_size": 190},
        {"activation": "geglu"},
        {"activation": "silu"},
        {"extra_bias": 0.1},
        {"limit": 1.0},
        {"dropout": 1.0},
        {"glu_max_autotune_gemm": True},
    ],
)
def test_gemm_fallback(kw):
    config = dict(hidden_size=128, ffn_hidden_size=256, activation="swiglu")
    layer = NormMLP(**(config | kw), device=torch.device("cuda"))
    x = torch.randn(3, 13, layer.fc1.in_features, device="cuda")
    with torch.autocast("cuda", torch.bfloat16):
        assert not layer._can_fuse_gemm(x)


def test_gemm_dispatch_and_export():
    layer = NormMLP(128, 320, activation="swiglu", device=torch.device("cuda"))
    x = torch.randn(3, 19, 128, device="cuda")
    assert not layer._can_fuse_gemm(x)
    with torch.autocast("cuda", torch.bfloat16):
        assert layer._can_fuse_gemm(x)
        assert not layer._can_fuse_gemm(x[:0])
        training = torch.export.export(layer, (x,), strict=True)
        assert "triton_kernel" not in training.graph_module.code
        assert "dropout" in training.graph_module.code
        layer.eval()
        assert not layer._can_fuse_gemm(x)
        layer.train()
        layer.fc1.weight = torch.nn.Parameter(layer.fc1.weight.T.contiguous().T)
        assert not layer._can_fuse_gemm(x)
