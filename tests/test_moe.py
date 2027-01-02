from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from vit import ViTConfig
from vit.moe import MoE


def config(**kwargs):
    return replace(
        ViTConfig(
            in_channels=3,
            patch_size=(4, 4),
            img_size=(16, 16),
            depth=3,
            hidden_size=32,
            ffn_hidden_size=64,
            num_attention_heads=4,
            activation="swiglu",
            hidden_dropout=0.0,
            attention_dropout=0.0,
            num_cls_tokens=1,
            num_register_tokens=1,
            residual_init="depth_scaled",
            dtype=torch.float32,
            moe_blocks=(1,),
        ),
        **kwargs,
    )


def reference(m, x):
    z = m._normalize_input(x, None, None)
    p = m.router(z).float().softmax(-1)
    axis = 1 if m.routing == "expert" else 2
    k = (p.size(1) * m.top_k + p.size(2) - 1) // p.size(2) if axis == 1 else m.top_k
    mask = torch.zeros_like(p).scatter_(axis, p.topk(k, dim=axis).indices, 1.0)
    values = []
    for up, down in zip([m.fc1, *m.up], [m.fc2, *m.down], strict=True):
        a, b = up(z).chunk(2, -1)
        values.append(down(a * F.silu(b)))
    gates = mask * (1 + (p - p.detach())) / mask.sum(-1, keepdim=True).clamp_min(1)
    return (torch.stack(values, -2) * gates.unsqueeze(-1)).sum(-2)


@pytest.mark.parametrize("mode", ["expert", "token"])
@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_dispatch(mode, k, device):
    torch.manual_seed(7)
    m = config(moe_routing=mode, moe_top_k=k).instantiate().get_block(1).mlp.to(device)
    assert isinstance(m, MoE)
    x = torch.randn(3, 11, 32, device=device, requires_grad=True)
    y = m(x)
    expected = reference(m, x)
    torch.testing.assert_close(y, expected)
    grads = (x, *m.parameters())
    dy = torch.randn_like(y)
    actual = torch.autograd.grad(y, grads, dy)
    for a, b in zip(actual, torch.autograd.grad(expected, grads, dy), strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(y[:1], m(x[:1]))


@pytest.mark.parametrize("mode", ["expert", "token"])
def test_empty_routes(mode):
    m = config(moe_routing=mode).instantiate().get_block(1).mlp
    assert isinstance(m, MoE)
    with torch.no_grad():
        m.router.weight.zero_()
        for i, layer in enumerate([m.fc2, *m.down]):
            assert isinstance(layer, torch.nn.Linear) and layer.bias is not None
            layer.weight.zero_()
            layer.bias.fill_(i + 1)
    x = torch.ones(2, 8, 32)
    y = m(x)
    if mode == "expert":
        assert (y == 0).sum() == 2 * 6 * 32
        assert (y == 2.5).sum() == 2 * 2 * 32
    else:
        assert (y != 0).all()
    y.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters())


@pytest.mark.parametrize("mode", ["expert", "token"])
def test_recurrent_masked(mode):
    torch.manual_seed(8)
    cfg = config(
        moe_routing=mode,
        recurrent_blocks=1,
        recurrent_iterations=3,
        recurrent_suffix_blocks=1,
        separate_iteration_norms=True,
        specialize_global_token_norms=True,
        moe_blocks=(0, 1, 2),
        activation_checkpointing=True,
        drop_path_rate=0.2,
    )
    m = ViTConfig.from_yaml(cfg.to_yaml()).instantiate()
    x = torch.randn(4, 3, 16, 16)
    idx = torch.arange(7).repeat(4, 1)
    y = m(x, patch_indices=idx).dense_features
    assert y.shape == (4, 9, 32)
    y.sum().backward()
    assert all(p.grad is not None for p in m.iteration_params.parameters())
    for i in range(3):
        layer = m.get_block(i).mlp
        assert isinstance(layer, MoE) and layer.router.weight.grad is not None
    copy = cfg.instantiate()
    copy.load_state_dict(m.state_dict(), strict=True)
    torch.testing.assert_close(m.eval()(x).dense_features, copy.eval()(x).dense_features)
    m.mlp_requires_grad_(False)
    assert all(not p.requires_grad for n, p in m.named_parameters() if "mlp" in n)


@pytest.mark.compile
@pytest.mark.parametrize("mode", ["expert", "token"])
def test_graph(mode, tmp_path):
    m = (
        config(moe_routing=mode, recurrent_blocks=2, recurrent_iterations=2, separate_iteration_norms=True)
        .instantiate()
        .eval()
    )
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        expected = m(x).dense_features
        compiled = torch.compile(m, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x).dense_features, expected)
        path = tmp_path / "model.pt2"
        torch.export.save(torch.export.export(m, (x,), strict=True), path)
        torch.testing.assert_close(torch.export.load(path).module()(x).dense_features, expected)


@pytest.mark.parametrize(
    "options",
    [
        dict(moe_blocks=(-1,)),
        dict(moe_blocks=(3,)),
        dict(moe_blocks=(1, 1)),
        dict(moe_experts=1),
        dict(moe_top_k=0),
        dict(moe_top_k=5),
        dict(moe_routing="bad"),
        dict(conditioning_size=4),
    ],
)
def test_invalid(options):
    with pytest.raises(ValueError, match="moe|MoE"):
        config(**options)


def test_defaults():
    dense = config(moe_blocks=()).instantiate()
    assert not any(isinstance(mod, MoE) for mod in dense.modules())
    m = config(residual_init="zero", activation="gelu", mlp_bias=False).instantiate()
    layer = m.get_block(1).mlp
    assert isinstance(layer, MoE)
    assert not layer(torch.randn(2, 7, 32)).count_nonzero()
    with pytest.raises(RuntimeError, match="MoE"):
        m._validate_packed_execution()
    with pytest.raises(ValueError, match="MoE"):
        m.apply_quantization(mlp_quantization_config=object())


@pytest.mark.compile
@pytest.mark.parametrize("mode", ["expert", "token"])
def test_compiled_backward(mode):
    torch.manual_seed(21)
    layer = config(moe_routing=mode, moe_top_k=2).instantiate().get_block(1).mlp
    x = torch.randn(2, 9, 32, requires_grad=True)
    grad = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    eager = layer(x)
    compiled = torch.compile(layer, fullgraph=True)(x)
    torch.testing.assert_close(compiled, eager)
    for a, b in zip(torch.autograd.grad(eager, inputs, grad), torch.autograd.grad(compiled, inputs, grad), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)


def test_bank_reset():
    layer = config().instantiate().get_block(1).mlp
    assert isinstance(layer, MoE)
    with torch.no_grad():
        for p in [*layer.up.parameters(), *layer.down.parameters(), *layer.router.parameters()]:
            p.fill_(1)
    layer.reset_parameters()
    assert all(not (p == 1).all() for p in layer.parameters() if p.ndim == 2)


def test_bank_quantization():
    layer = config().instantiate().get_block(1).mlp
    with pytest.raises(ValueError, match="MoE"):
        layer.apply_quantization(object())


@pytest.mark.parametrize("mode", ["token", "expert"])
def test_half_router_reduction(mode):
    layer = config(moe_routing=mode).instantiate().get_block(1).mlp.half()
    assert isinstance(layer, MoE)
    with torch.no_grad():
        for i, proj in enumerate([layer.fc2, *layer.down]):
            assert isinstance(proj, torch.nn.Linear) and proj.bias is not None
            proj.weight.zero_()
            proj.bias.fill_(1 if i == 0 else 0)
        layer.router.weight.zero_()
        layer.router.weight[0, 0] = 0.1
    x = torch.ones(1, 1, 32, dtype=torch.float16)
    y = layer(x)
    y.backward(torch.full_like(y, 10000))
    assert layer.router.weight.grad is not None and layer.router.weight.grad.isfinite().all()


@pytest.mark.compile
@pytest.mark.parametrize("activation", ["gelu", "swiglu"])
def test_unselected_overflow(activation):
    layer = config(moe_routing="token", activation=activation).instantiate().get_block(1).mlp.half()
    assert isinstance(layer, MoE)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0, 0] = 1
        up = layer.up[0]
        down = layer.down[0]
        assert isinstance(up, torch.nn.Linear) and isinstance(down, torch.nn.Linear)
        assert up.bias is not None
        up.bias.fill_(300)
        up.weight.fill_(10)
        down.weight.fill_(10)
    x = torch.ones(1, 1, 32, dtype=torch.float16)
    y = torch.compile(layer, backend="eager", fullgraph=True)(x)
    assert y.isfinite().all()
    y.sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())
    assert layer.router.weight.grad is not None and layer.router.weight.grad.isfinite().all()


def test_direct_initialization():
    layer = MoE(hidden_size=32, ffn_hidden_size=64, experts=4, routing="token", top_k=1, residual_depth=None)
    assert not layer.fc2.weight.count_nonzero()


@pytest.mark.parametrize("depth", [0, -1])
def test_invalid_depth(depth):
    with pytest.raises(ValueError, match="residual_depth"):
        MoE(hidden_size=32, ffn_hidden_size=64, experts=4, routing="token", top_k=1, residual_depth=depth)


@pytest.mark.parametrize("mode,assignments", [("expert", 20), ("token", 36)])
def test_routed_flops(mode, assignments):
    from benchmark.benchmark import compute_gflops

    cfg = config(moe_routing=mode, moe_top_k=2 if mode == "token" else 1, recurrent_blocks=2, recurrent_iterations=3)
    shape = (1, 3, 16, 16)
    dense = compute_gflops(
        replace(cfg, moe_blocks=(), depth=7, recurrent_blocks=0, recurrent_iterations=1).instantiate(), shape
    )
    extra = 3 * (18 * 32 * 4 + (assignments - 18) * 32 * 64 * 3)
    assert compute_gflops(cfg.instantiate(), shape) == pytest.approx(dense + extra / 1e9)


def test_immutable_placement():
    blocks = [1]
    model = config(moe_blocks=blocks).instantiate()
    blocks.clear()
    assert model.config.moe_blocks == (1,)
    with pytest.raises(RuntimeError, match="MoE"):
        model._validate_packed_execution()


def test_direct_autotune_guard():
    with pytest.raises(ValueError, match="glu_max_autotune_gemm"):
        MoE(
            hidden_size=32,
            ffn_hidden_size=64,
            experts=4,
            routing="token",
            top_k=1,
            residual_depth=None,
            activation="swiglu",
            glu_max_autotune_gemm=True,
        )


@pytest.mark.parametrize("mode", ["expert", "token"])
def test_ragged_mask(mode):
    m = config(moe_routing=mode).instantiate().eval()
    x = torch.randn(2, 3, 16, 16)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, 4:] = False
    with pytest.raises(ValueError, match="equal"):
        m(x, mask=mask)
    with pytest.raises(ValueError, match="equal"):
        m.forward_attention_weights(x, mask=mask)
    mask[1, 4:] = False
    torch.testing.assert_close(
        m(x, mask=mask).dense_features, m(x, patch_indices=torch.arange(4).repeat(2, 1)).dense_features
    )


def test_range_placement():
    assert config(moe_blocks=range(1, 3)).moe_blocks == (1, 2)


def test_reject_before_dense_quantization():
    from vit import ViT

    with pytest.raises(ValueError, match="MoE"):
        ViT(config(moe_blocks=(2,)), mlp_quantization_config=object())


@pytest.mark.parametrize("mode", ["expert", "token"])
def test_training_flops(mode):
    from benchmark.benchmark import compute_gflops

    model = config(moe_routing=mode, moe_top_k=2, drop_path_rate=0.5).instantiate()
    shape = (4, 3, 16, 16)
    train = compute_gflops(model.train(), shape)
    full = compute_gflops(model.eval(), shape)
    patch = 4 * 3 * 16 * 16 * 32 / 1e9
    assert train == pytest.approx(patch + (full - patch) / 2)


def test_autocast_router_backward():
    layer = config(moe_routing="token").instantiate().get_block(1).mlp
    assert isinstance(layer, MoE) and layer.fc2.bias is not None
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0].fill_(0.03433)
        layer.fc2.weight.zero_()
        layer.fc2.bias.fill_(1)
    x = torch.ones(1, 1, 32, requires_grad=True)
    with torch.autocast("cpu", torch.float16):
        y = layer(x)
    y.backward(torch.full_like(y, 10000))
    assert x.grad is not None and x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in layer.parameters())


@pytest.mark.parametrize("mode", ["expert", "token"])
def test_meta(mode):
    m = config(moe_routing=mode).instantiate(device=torch.device("meta"))
    assert m(torch.empty(2, 3, 16, 16, device="meta")).dense_features.shape == (2, 18, 32)


def test_router_double_autocast():
    layer = config().instantiate().get_block(1).mlp.double()
    assert isinstance(layer, MoE)
    with torch.no_grad(), torch.autocast("cpu", torch.float16):
        layer.router.weight.zero_()
        layer.router.weight[0, 0] = 1
        layer.router.weight[1, 0] = 1.000000001
        assert layer.router(torch.ones(1, 32, dtype=torch.double)).argmax().item() == 1
