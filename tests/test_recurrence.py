import pytest
import torch

from vit import ViTConfig


def loop():
    return ViTConfig(
        dtype=torch.float32,
        in_channels=3,
        patch_size=(4, 4),
        img_size=(32, 32),
        depth=3,
        recurrent_blocks=2,
        recurrent_iterations=4,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=128,
        num_cls_tokens=1,
        num_register_tokens=1,
        specialize_global_token_norms=True,
        specialize_global_token_qkv_blocks=1,
        activation="swiglu",
        pos_enc="rope",
        rope_variant="compass",
        layer_scale=0.1,
        residual_init="depth_scaled",
        hidden_dropout=0.0,
        attention_dropout=0.0,
    ).instantiate()


def test_shared_core():
    model = loop().eval()
    x = torch.randn(2, 3, 32, 32)
    calls = []
    handle = model.blocks[-1].register_forward_hook(lambda m, i, o: calls.append(o))
    states = model.forward_iterations(x)
    handle.remove()
    assert len(calls) == len(states) == 4
    assert len(model.blocks) == 3
    torch.testing.assert_close(states[-1].dense_features, model(x).dense_features)
    for k, state in enumerate(states, 1):
        torch.testing.assert_close(state.dense_features, model(x, iterations=k).dense_features)
    weight = model.get_block(-1).self_attention.out_proj.weight
    losses = [s.cls_tokens.square().mean() for s in states]
    expected = sum(
        torch.autograd.grad(model(x, iterations=k).cls_tokens.square().mean(), weight)[0] for k in range(1, 5)
    )
    torch.stack(losses).sum().backward()
    torch.testing.assert_close(weight.grad, expected, atol=1e-6, rtol=1e-4)
    assert weight.grad is not None
    assert torch.isfinite(weight.grad).all() and weight.grad.norm() > 0
    with pytest.raises(ValueError):
        model(x, iterations=0)


@pytest.mark.compile
def test_loop_export():
    model = loop().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x).dense_features
        compiled = torch.compile(model, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x).dense_features, expected)
        exported = torch.export.export(model, (x,), strict=True).module()
        torch.testing.assert_close(exported(x).dense_features, expected)


def test_recurrent_depth_gain_and_resampling(monkeypatch):
    from dataclasses import replace

    from vit import transformer

    torch.manual_seed(6)
    model = replace(loop().config, drop_path_rate=0.3, hidden_dropout=0.1, attention_dropout=0.1).instantiate()
    samples = []
    original = transformer._sample_rows

    def sample(*args):
        ids = original(*args)
        assert ids is not None
        samples.append(ids.clone())
        return ids

    monkeypatch.setattr(transformer, "_sample_rows", sample)
    gains = []
    model.get_block(-1).register_forward_pre_hook(
        lambda m, args, kwargs: gains.append(kwargs.get("residual_gain", 1.0)), with_kwargs=True
    )
    x = torch.randn(12, 3, 32, 32)
    out = model(x, mask=(torch.arange(64) < 32).expand(12, -1))
    assert out.visual_tokens.size(1) == 32
    assert gains == pytest.approx([(3 / i) ** 0.5 for i in (3, 5, 7, 9)])
    assert len(samples) == 18
    assert len({tuple(ids.tolist()) for ids in samples}) == 18


def test_recurrent_checkpoint_gradients():
    from dataclasses import replace

    model = loop().train()
    other = replace(model.config, activation_checkpointing=True).instantiate().train()
    other.load_state_dict(model.state_dict())
    x = torch.randn(2, 3, 32, 32)
    for m in (model, other):
        m(x).dense_features[:, :, 0].mean().backward()
    for p, q in zip(model.parameters(), other.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


@pytest.mark.compile
def test_compiled_recurrent_backward():
    model = loop().train()
    images = torch.randn(2, 3, 32, 32)
    indices = torch.arange(0, 64, 2).expand(2, -1)
    weight = model.get_block(-1).self_attention.out_proj.weight

    def loss(x, selection):
        return model(x, patch_indices=selection).dense_features[..., 0].mean()

    expected = torch.autograd.grad(loss(images, indices), weight)[0]
    compiled = torch.compile(loss, fullgraph=True, backend="aot_eager")
    actual = torch.autograd.grad(compiled(images, indices), weight)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


def test_iteration_parameters():
    from dataclasses import replace

    torch.manual_seed(0)
    ref = loop().eval()
    torch.manual_seed(0)
    model = replace(ref.config, separate_iteration_norms=True).instantiate().eval()
    x = torch.randn(2, 3, 32, 32)
    torch.testing.assert_close(ref(x).dense_features, model(x).dense_features)
    assert sum(p.numel() for p in model.parameters() if p.ndim == 2) == sum(
        p.numel() for p in ref.parameters() if p.ndim == 2
    )
    assert len(model.iteration_params) == 6
    model(x).dense_features[..., 0].sum().backward()
    for group in model.iteration_params:
        assert all(p.grad is not None for p in group.parameters())
    with torch.no_grad():
        first = model(x, iterations=1).dense_features
        model.get_parameter("iteration_params.0.layer_scale_attn__gamma").zero_()
        torch.testing.assert_close(first, model(x, iterations=1).dense_features)
        assert not torch.equal(model(x).dense_features, ref(x).dense_features)
    model.load_state_dict(model.state_dict())


@pytest.mark.compile
@pytest.mark.parametrize("suffix", [0, 2])
def test_iteration_export(suffix):
    from dataclasses import replace

    model = (
        replace(loop().config, depth=3 + suffix, recurrent_suffix_blocks=suffix, separate_iteration_norms=True)
        .instantiate()
        .eval()
    )
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        model.get_parameter("iteration_params.0.layer_scale_attn__gamma").fill_(0.75)
        expected = model(x).dense_features
        torch.testing.assert_close(torch.compile(model, backend="eager", fullgraph=True)(x).dense_features, expected)
        torch.testing.assert_close(torch.export.export(model, (x,), strict=True).module()(x).dense_features, expected)


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("suffix", [0, 1])
def test_progressive_gain(separate, suffix):
    from dataclasses import replace

    m = replace(loop().config, separate_iteration_norms=separate, recurrent_suffix_blocks=suffix).instantiate().eval()
    images = torch.randn(2, 3, 32, 32)
    for k in (2, 3, 4):
        prior = m(images, iterations=k - 1).dense_features
        torch.testing.assert_close(
            m(images, iterations=k, last_iteration_gain=0.0).dense_features, prior, atol=0, rtol=0
        )
        assert not torch.equal(m(images, iterations=k, last_iteration_gain=0.5).dense_features, prior)
    with pytest.raises(ValueError):
        m(images, last_iteration_gain=-0.1)


def test_independent_suffix_order_gradients_and_gain():
    from dataclasses import replace

    config = replace(
        loop().config, depth=8, recurrent_iterations=3, recurrent_suffix_blocks=2, separate_iteration_norms=True
    )
    m = config.instantiate().eval()
    calls = []
    for i, block in enumerate(m.blocks):
        block.register_forward_pre_hook(
            lambda module, args, kwargs, i=i: calls.append((i, kwargs.get("residual_gain", 1.0))), with_kwargs=True
        )
    x = torch.randn(2, 3, 32, 32)
    y = m(x)
    assert [i for i, _ in calls] == [0, 1, 2, 3, 4, 5, 4, 5, 4, 5, 6, 7]
    assert [g for _, g in calls][-2:] == pytest.approx([(7 / 11) ** 0.5, (8 / 12) ** 0.5])
    y.dense_features[..., 0].sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad)
    for k, out in enumerate(m.forward_iterations(x), 1):
        torch.testing.assert_close(out.dense_features, m(x, iterations=k).dense_features)
    with pytest.raises(ValueError):
        replace(config, recurrent_suffix_blocks=7).instantiate()


@pytest.mark.compile
@pytest.mark.parametrize("variant", ["compass", "axial", "none"])
def test_split_export(variant):
    from dataclasses import replace

    from vit.recurrent import InitialEncoder, RecurrentStep

    config = replace(
        loop().config,
        depth=4,
        recurrent_suffix_blocks=1,
        separate_iteration_norms=True,
        pos_enc="none" if variant == "none" else "rope",
        rope_variant="axial" if variant == "none" else variant,
    )
    model = config.instantiate().eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        model.get_parameter("iteration_params.0.layer_scale_attn__gamma").fill_(0.75)
        initial = torch.export.export(InitialEncoder(model), (x,), strict=True).module()
        state, rotations = initial(x)
        expected = model.forward_iterations(x)
        active = torch.arange(len(x))
        for i, features in enumerate(expected, 1):
            stage = RecurrentStep(model, i)
            program = torch.export.export(
                stage,
                (state, rotations),
                strict=True,
                dynamic_shapes=({0: torch.export.Dim("active", min=1, max=8)}, tuple(None for _ in rotations)),
            ).module()
            state, output = program(state, rotations)
            torch.testing.assert_close(output, features.dense_features[active], atol=1e-5, rtol=1e-5)
            if i == 1:
                active = torch.tensor([3, 1])
                state = state[active]
            if i == 3:
                _, single = program(state[:1], rotations)
                assert single.shape[0] == 1


@pytest.mark.parametrize("variant", ["axial", "spiral", "compass"])
def test_one_pass_matches_plain_encoder(variant):
    from dataclasses import replace

    config = replace(loop().config, rope_variant=variant)
    model = config.instantiate().eval()
    plain = replace(config, recurrent_blocks=0, recurrent_iterations=1).instantiate().eval()
    plain.load_state_dict(model.state_dict(), strict=True)
    images = torch.randn(2, 3, 32, 32)
    indices = torch.stack([torch.arange(0, 64, 2), torch.arange(1, 64, 2)])
    torch.testing.assert_close(
        model(images, patch_indices=indices, iterations=1).dense_features,
        plain(images, patch_indices=indices).dense_features,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recurrent_blocks": -1},
        {"recurrent_blocks": 4},
        {"recurrent_iterations": True},
        {"recurrent_blocks": 0},
        {"separate_iteration_norms": "false"},
        {"recurrent_iterations": 1, "separate_iteration_norms": True},
    ],
)
def test_invalid_layout(kwargs):
    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(loop().config, **kwargs)


def test_all_blocks_repeated_without_global_tokens():
    from dataclasses import replace

    config = replace(
        loop().config,
        recurrent_blocks=3,
        num_cls_tokens=0,
        num_register_tokens=0,
        specialize_global_token_norms=False,
        specialize_global_token_qkv_blocks=0,
        separate_iteration_norms=True,
        qk_normalization=True,
    )
    model = ViTConfig.from_yaml(config.to_yaml()).instantiate()
    restored = replace(config, activation_checkpointing=True).instantiate()
    restored.load_state_dict(model.state_dict(), strict=True)
    inputs = torch.randn(2, 3, 32, 32)
    for encoder in (model, restored):
        encoder(inputs).visual_tokens[..., 0].sum().backward()
    for a, b in zip(model.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)
    model.backbone_requires_grad_(False)
    assert not any(p.requires_grad for p in model.iteration_params.parameters())
    with pytest.raises(ValueError, match="normalization|norms"):
        model(inputs, iterations=5)


@pytest.mark.cuda
@pytest.mark.compile
def test_cuda_recurrent_training():
    from dataclasses import replace

    model = replace(loop().config, separate_iteration_norms=True).instantiate().cuda()
    images = torch.randn(2, 3, 32, 32, device="cuda")
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)

    def gradients(fn):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fn(images).dense_features
        out[..., 0].sum().backward()
        grads = [p.grad for p in model.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        return out.detach(), grads

    reference, expected = gradients(model)
    output, actual = gradients(compiled)
    torch.testing.assert_close(output, reference, atol=0.03, rtol=0.03)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, atol=0.1, rtol=0.05)


@pytest.mark.parametrize("compiled", [False, pytest.param(True, marks=pytest.mark.compile)])
def test_reentrant_pass_preserves_first_pass(compiled):
    from dataclasses import replace

    m = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        m.get_parameter("iteration_params.0.layer_scale_attn__gamma").fill_(4)
        expected = m(x, iterations=1).dense_features
        nested = []
        calls = 0

        def overlap(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                nested.append(m(x, iterations=1).dense_features)

        with m.blocks[1].register_forward_pre_hook(overlap):
            run = torch.compile(m, backend="eager", fullgraph=True) if compiled else m
            run(x, iterations=2)
        torch.testing.assert_close(nested[0], expected)


def test_stage_weights():
    from dataclasses import replace

    from vit.recurrent import InitialEncoder, RecurrentStep

    m = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    prefix = InitialEncoder(m)
    step = RecurrentStep(m, 2)
    assert not any("blocks.1." in k or "iteration_params" in k for k in prefix.state_dict())
    assert not any("blocks.0." in k or "stem." in k for k in step.state_dict())
    assert sum(p.numel() for p in step.parameters()) == sum(p.numel() for p in m.blocks[1:].parameters()) + sum(
        p.numel() for p in m.output_norm.parameters()
    )


@pytest.mark.parametrize("missing", [True, False])
def test_step_rejects_invalid_tables(missing):
    from vit.recurrent import InitialEncoder, RecurrentStep

    m = loop().eval()
    state, tables = InitialEncoder(m)(torch.randn(2, 3, 32, 32))
    bad = tuple(None if missing else t[..., :-1, :] for t in tables)
    with pytest.raises(ValueError, match="rotation"):
        RecurrentStep(m, 1)(state, bad)


@pytest.mark.parametrize("orig", [False, True])
def test_iteration_norms_fsdp(orig, tmp_path):
    from dataclasses import replace

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("Requires a private Gloo process group")
    from torch.distributed.fsdp import FullyShardedDataParallel

    m = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        m.get_parameter("iteration_params.0.layer_scale_attn__gamma").fill_(2.0)
        expected = m(x).dense_features
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        # FSDP1 traverses tensor outputs for its backward hooks.
        m.register_forward_hook(lambda _m, _args, features: features.dense_features)
        wrapped = FullyShardedDataParallel(m, use_orig_params=orig, device_id=torch.device("cpu"))
        y = wrapped(x)
        torch.testing.assert_close(y, expected)
        y[..., 0].sum().backward()
        if orig:
            for p in m.iteration_params.parameters():
                assert p.grad is not None and p.grad.norm() > 0
    finally:
        dist.destroy_process_group()


def test_scalar_gain_only():
    from dataclasses import replace

    block = replace(loop().config, drop_path_rate=0.5).instantiate().get_block(-1)
    with pytest.raises(ValueError, match="scalar"):
        block(torch.randn(4, 10, 64), residual_gain=torch.rand(4, 1, 1))


def test_bad_iteration_type():
    from dataclasses import replace

    with pytest.raises(ValueError, match="recurrent_iterations"):
        replace(loop().config, separate_iteration_norms=True, recurrent_iterations="2")


def test_unsupported_attention_trace_preserves_rng():
    from dataclasses import replace

    model = replace(loop().config, rope_shift_coords=0.1).instantiate().train()
    images = torch.randn(2, 3, 32, 32)
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="recurrence"):
        model.forward_attention_weights(images)
    assert torch.equal(before, torch.get_rng_state())


def test_recurrent_packed_rejected_before_norm():
    from dataclasses import replace
    from unittest.mock import Mock

    model = replace(loop().config, patch_embed_normalization=True).instantiate()
    features = Mock(values=torch.randn(8, 64))
    seen = Mock()
    assert model.patch_embed_norm is not None
    with model.patch_embed_norm.register_forward_hook(seen), pytest.raises(RuntimeError, match="recurrence"):
        model.encode_packed(features)
    seen.assert_not_called()


def test_iteration_norms_fully_shard(tmp_path):
    from dataclasses import replace

    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available() or dist.is_initialized():
        pytest.skip("Requires a private Gloo process group")
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method
    from torch.distributed.tensor import DTensor

    m = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        m.get_parameter("iteration_params.0.layer_scale_attn__gamma").fill_(2.0)
        expected = m(x).dense_features
    dist.init_process_group("gloo", init_method=(tmp_path / "init").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        for block in m.blocks:
            fully_shard(block, mesh=mesh)
        fully_shard(m, mesh=mesh)
        register_fsdp_forward_method(m, "forward_iterations")
        y = m(x).dense_features
        torch.testing.assert_close(y, expected)
        y[..., 0].sum().backward()
        for p in m.iteration_params.parameters():
            assert isinstance(p.grad, DTensor) and p.grad.full_tensor().norm() > 0
        m.zero_grad()
        exits = m.forward_iterations(x)
        torch.testing.assert_close(exits[-1].dense_features, expected)
        torch.stack([z.dense_features[..., 0].sum() for z in exits]).sum().backward()
    finally:
        dist.destroy_process_group()


def test_forward_does_not_reenter_registered_multi_exit(monkeypatch):
    model = loop().eval()

    def registered(*args, **kwargs):
        pytest.fail("Nested entry into a separately wrapped forward method")

    monkeypatch.setattr(model, "forward_iterations", registered)
    model(torch.randn(2, 3, 32, 32))


def test_pass_preserves_custom_block():
    from dataclasses import replace

    from vit.recurrent import InitialEncoder, RecurrentStep
    from vit.transformer import TransformerEncoderLayer

    class CustomBlock(TransformerEncoderLayer):
        def forward(self, *args, **kwargs):
            return self.mlp.norm(2 * super().forward(*args, **kwargs))

    model = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    model.blocks[1].__class__ = CustomBlock
    with torch.no_grad():
        model.get_parameter("iteration_params.0.mlp__norm__weight")[0].fill_(4)
    x = torch.randn(2, 3, 32, 32)
    state, tables = InitialEncoder(model)(x)
    state, _ = RecurrentStep(model, 1)(state, tables)
    _, y = RecurrentStep(model, 2)(state, tables)
    torch.testing.assert_close(y, model(x, iterations=2).dense_features)


@pytest.mark.compile
def test_compiled_attention_preserves_pass_parameters():
    from dataclasses import replace

    model = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    x = torch.randn(2, 3, 32, 32)
    weight = model.get_parameter("iteration_params.0.self_attention__norm__weight")
    with torch.no_grad():
        weight.fill_(3.0)
    expected = model(x, iterations=2).dense_features
    model.get_block(1).self_attention.compile(backend="eager")
    y = model(x, iterations=2).dense_features
    torch.testing.assert_close(y, expected)
    y[..., 0].sum().backward()
    assert weight.grad is not None and weight.grad.norm() > 0


@pytest.mark.compile
@pytest.mark.parametrize("wrapper", ["module", "forward"])
def test_reject_replaced_attention(wrapper):
    from dataclasses import replace

    model = replace(loop().config, separate_iteration_norms=True).instantiate().eval()
    block = model.get_block(1)
    if wrapper == "module":
        block.self_attention = torch.compile(block.self_attention, backend="eager")  # pyright: ignore[reportAttributeAccessIssue]
    else:
        block.self_attention.forward = torch.compile(block.self_attention.forward, backend="eager")
    with pytest.raises(RuntimeError, match="in-place"):
        model(torch.randn(2, 3, 32, 32), iterations=2)
