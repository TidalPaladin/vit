from dataclasses import replace

import pytest
import torch

from vit.adaptive import plan_context_merge
from vit.vit import ViTConfig


def test_low_variance_groups_and_fine_order():
    mask = torch.ones(1, 15, dtype=torch.bool)
    fine = torch.arange(15, dtype=torch.float32).reshape(1, 15, 1)
    fine[:, [2, 3, 7, 8]] = 1
    merge = plan_context_merge(fine, mask, (3, 5), 0.25)
    assert merge is not None
    assert merge.members.tolist() == [[[2, 3, 7, 8]]]
    pooled = merge.pool(fine)
    updates = torch.zeros_like(pooled)
    updates[:, 0] = 3
    expected = fine.clone()
    expected[:, [2, 3, 7, 8]] += 3
    torch.testing.assert_close(merge.restore(pooled + updates, pooled, fine), expected)


@pytest.mark.parametrize("variant", ["axial", "spiral", "compass"])
def test_context_isolation_and_fallback(variant):
    config = ViTConfig(
        3,
        (4, 4),
        (16, 32),
        2,
        64,
        128,
        4,
        dtype=torch.float32,
        rope_variant=variant,
        num_cls_tokens=1,
        num_register_tokens=1,
        specialize_global_token_norms=True,
        specialize_global_token_qkv_blocks=1,
        adaptive_context=True,
        activation_checkpointing=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    model = config.instantiate()
    for i in range(2):
        torch.nn.init.normal_(model.get_block(i).self_attention.out_proj.weight, std=0.02)
    baseline = replace(config, adaptive_context=False).instantiate()
    baseline.load_state_dict(model.state_dict())
    x = torch.randn(2, 3, 16, 32, requires_grad=True)
    mask = torch.arange(32).expand(2, -1) % 8 < 4
    mask = torch.stack([mask[0], mask[1].roll(1)])
    hidden = (~mask).view(2, 1, 4, 8).repeat_interleave(4, 2).repeat_interleave(4, 3).expand_as(x)
    lengths = []
    handle = model.get_block(0).register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    output = model(x, mask)
    handle.remove()
    assert lengths == [15]
    assert output.visual_tokens.shape == (2, 16, 64)
    changed = model(x.masked_fill(hidden, 100), mask)
    torch.testing.assert_close(output.dense_features, changed.dense_features, rtol=0, atol=0)
    output.visual_tokens[..., 0].sum().backward()
    assert x.grad is not None and x.grad[hidden].count_nonzero() == 0 and x.grad[~hidden].count_nonzero() > 0
    fallback = torch.arange(32).expand(2, -1) % 2 == 0
    for selection in (fallback, None):
        torch.testing.assert_close(
            model(x, selection).dense_features, baseline(x, selection).dense_features, atol=0, rtol=0
        )


def test_batch_limit_and_ragged_fallback():
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[0, :4] = False
    mask[1, [0, 2, 8, 10]] = False
    assert plan_context_merge(torch.randn(2, 12, 4), mask, (4, 4), 0.75) is None
    mask[1] = True
    assert plan_context_merge(torch.randn(2, 16, 4), mask, (4, 4), 0.75) is None


@pytest.mark.parametrize("ratio", [-0.01, 0.76, float("nan")])
def test_invalid_budget(ratio):
    with pytest.raises(ValueError, match="adaptive_context_merge_ratio"):
        ViTConfig(3, (4, 4), (16, 16), 1, 32, 64, 2, adaptive_context=True, adaptive_context_merge_ratio=ratio)
