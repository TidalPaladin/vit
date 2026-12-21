import itertools

import pytest
import torch
from torch import nn

from vit.vit import ViTConfig


@pytest.mark.parametrize("patch", [(2, 3), (2, 3, 2)])
@pytest.mark.parametrize("kind", ["rmsnorm", "layernorm"])
def test_patch_independence(patch, kind):
    shape = tuple(2 * n + 1 for n in patch)
    model = ViTConfig(
        2, patch, shape, 1, 16, 32, 2, pos_enc="none", dtype=torch.float32, patch_pre_norm=kind, patch_post_norm=kind
    ).instantiate()
    x = torch.randn(2, 2, *shape, requires_grad=True)
    stem = model.stem
    raw = torch.stack(
        [
            x[(slice(None), slice(None), *(slice(i * n, (i + 1) * n) for i, n in zip(index, patch)))].flatten(1)
            for index in itertools.product(range(2), repeat=len(shape))
        ],
        1,
    )
    norm = nn.LayerNorm if kind == "layernorm" else nn.RMSNorm
    expected = norm(16)(nn.functional.linear(norm(raw.shape[-1])(raw), stem.patch.weight.flatten(1), stem.patch.bias))
    actual = model.normalize_patch_embeddings(stem(x))
    torch.testing.assert_close(actual, expected)
    actual[:, 0, 0].sum().backward()
    assert x.grad is not None
    assert x.grad.count_nonzero() > 0
    assert x.grad[:, :, patch[0] :].count_nonzero() == 0
    assert stem.patch.weight.grad is not None


def test_conflicting_norms():
    with pytest.raises(ValueError, match="patch_post_norm"):
        ViTConfig(3, (4, 4), (8, 8), 1, 16, 32, 2, patch_embed_normalization=True, patch_post_norm="layernorm")
