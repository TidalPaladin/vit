from dataclasses import replace

import pytest
import torch

from vit import ViTConfig


BASE = ViTConfig(3, (4, 4), (16, 16), 3, 128, 256, 4, num_cls_tokens=1, activation="swiglu", dtype=torch.float32)


def build(config: ViTConfig):
    torch.manual_seed(123)
    return config.instantiate().eval()


def test_identity_default():
    model = build(BASE)
    x = torch.randn(2, 3, 16, 16)
    y = model(x, output_norm=False)
    torch.testing.assert_close(y.visual_tokens, model.stem(x), rtol=0, atol=0)
    torch.testing.assert_close(y.cls_tokens, model.cls_tokens.expand(2, -1, -1), rtol=0, atol=0)


@pytest.mark.parametrize("side,dim", [(2, 2), (8, 2), (2, 3), (4, 3)])
def test_orthogonal_patch(side, dim):
    cfg = replace(BASE, patch_size=(side,) * dim, img_size=(8,) * dim, pos_enc="none")
    base = build(cfg)
    model = build(replace(cfg, patch_init="orthogonal"))
    w = model.stem.patch.weight.flatten(1)
    torch.testing.assert_close(w.norm(), base.stem.patch.weight.norm())
    gram = w.T @ w if w.size(0) >= w.size(1) else w @ w.T
    torch.testing.assert_close(gram, torch.eye(len(gram)) * gram.diag().mean(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(model.cls_tokens, base.cls_tokens, rtol=0, atol=0)


def test_depth_scaling():
    cfg = replace(BASE, specialize_global_token_qkv_blocks=2, specialize_global_token_norms=True)
    baseline = build(cfg)
    opt = replace(cfg, residual_init="depth_scaled")
    assert ViTConfig.from_yaml(opt.to_yaml()) == opt
    model = build(opt)
    for i in range(cfg.depth):
        block = model.get_block(i)
        attn = block.self_attention
        q, k, v = attn.qkv_proj.weight.chunk(3)
        q0, k0, v0 = baseline.get_block(i).self_attention.qkv_proj.weight.chunk(3)
        torch.testing.assert_close(q, q0)
        torch.testing.assert_close(v, v0)
        torch.testing.assert_close(k, k0)
        if i < 2:
            assert attn.visual_qkv_proj is not None
            torch.testing.assert_close(attn.visual_qkv_proj.weight, attn.qkv_proj.weight, rtol=0, atol=0)
        for proj in (attn.out_proj, block.mlp.fc2):
            assert 0.017 < proj.weight.std().item() * (2 * (i + 1)) ** 0.5 < 0.0182
            assert proj.bias is not None and torch.count_nonzero(proj.bias) == 0
    model(torch.randn(2, 3, 16, 16)).cls_tokens.square().mean().backward()
    grad = model.get_block(0).self_attention.qkv_proj.weight.grad
    assert grad is not None and torch.count_nonzero(grad) > 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("residual_init", "foo"),
        ("patch_init", "foo"),
    ],
)
def test_invalid_options(key, value):
    with pytest.raises(ValueError, match=key):
        replace(BASE, **{key: value})


def test_checkpoint_and_export():
    cfg = replace(
        BASE,
        patch_init="orthogonal",
        residual_init="depth_scaled",
        pos_enc="rope",
        rope_variant="compass",
        qk_normalization=True,
        layer_scale=0.1,
    )
    model = build(cfg)
    restored = build(replace(cfg, patch_init="standard", residual_init="zero"))
    restored.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(2, 3, 16, 16)
    with torch.no_grad():
        expected = model(x).dense_features
        torch.testing.assert_close(restored(x).dense_features, expected)
        exported = torch.export.export(model, (x,), strict=True).module()
        torch.testing.assert_close(exported(x).dense_features, expected)
