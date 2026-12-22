"""Numerical and export checks for the isolated ViT-S GEMM trials."""

import pytest
import torch
import torch.nn.functional as F

from vit.fused import _HAS_TRITON


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not _HAS_TRITON, reason="Requires CUDA Triton")]


@pytest.mark.compile
def test_compiled_epilogue_gradients():
    from benchmark.swiglu_gemm import _draw, _Projections
    from vit.swiglu_dropout import SwiGLUDropout

    @torch.compile(fullgraph=True, dynamic=True)
    def fused(x, w, b, v, c, seed, output_seed):
        return _Projections.apply(x, w, b, v, c, True, True, True, seed, output_seed)

    def sample(*shape):
        return torch.randn(*shape, device="cuda").mul_(0.03).bfloat16().requires_grad_()

    torch.manual_seed(77)
    w, b, v, c = sample(3072, 384), sample(3072), sample(384, 1536), sample(384)
    for length in (40, 106, 136):
        # A partial tile exercises row masking in all three kernels.
        rows = 5 * length
        x, dy = sample(rows, 384), sample(rows, 384)
        args = (x, w, b, v, c)
        torch.manual_seed(929)
        actual = fused(*args, _draw(x), _draw(x))
        torch.manual_seed(929)
        hidden = SwiGLUDropout.apply(F.linear(x, w, b), 0.1)
        # Obtain the output mask from the established flat Philox implementation.
        ones = x.new_ones((rows, 768))
        mask = SwiGLUDropout.apply(ones, 0.1) != 0
        expected = (F.linear(hidden, v, c).float() * mask * (1 / 0.9)).bfloat16()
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
