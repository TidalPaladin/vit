from pathlib import Path

import pytest
import torch
from torch.testing import assert_close

from vit import TokenSpecializedAttentionCompileMode, ViT, ViTConfig, ViTFeatures
from vit.rope import RopeVariant


COMPILE_MODES: tuple[TokenSpecializedAttentionCompileMode, ...] = (
    "auto",
    "dynamic",
    "static",
    "static_max_autotune",
)
EXAMPLE_BATCH_SIZE = 2
DYNAMIC_BATCH_MAX = 4


def _export_model(
    compile_mode: TokenSpecializedAttentionCompileMode, variant: RopeVariant = "axial"
) -> tuple[ViT, torch.Tensor]:
    static_batch_sizes = (EXAMPLE_BATCH_SIZE,) if compile_mode != "dynamic" else None
    config = ViTConfig(
        in_channels=3,
        patch_size=(4, 4),
        img_size=(8, 8),
        depth=1,
        hidden_size=8,
        ffn_hidden_size=16,
        num_attention_heads=2,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        rope_variant=variant,
        num_cls_tokens=1,
        num_register_tokens=1,
        specialize_global_token_norms=True,
        specialize_global_token_qkv_blocks=1,
        token_specialized_attention_compile_mode=compile_mode,
        token_specialized_attention_static_batch_sizes=static_batch_sizes,
        dtype=torch.float32,
    )
    return ViT(config).eval(), torch.randn(EXAMPLE_BATCH_SIZE, 3, 8, 8)


def _assert_features_match(actual: ViTFeatures, expected: ViTFeatures) -> None:
    assert isinstance(actual, ViTFeatures)
    assert actual.num_cls_tokens == expected.num_cls_tokens
    assert actual.num_register_tokens == expected.num_register_tokens
    assert actual.tokenized_size == expected.tokenized_size
    assert_close(actual.dense_features, expected.dense_features)


@pytest.mark.parametrize("compile_mode", COMPILE_MODES)
def test_direct_vit_export_save_and_load(
    compile_mode: TokenSpecializedAttentionCompileMode,
    tmp_path: Path,
) -> None:
    model, example = _export_model(compile_mode)
    batch = torch.export.Dim("batch", min=1, max=DYNAMIC_BATCH_MAX)

    exported = torch.export.export(model, (example,), dynamic_shapes=({0: batch},))
    exported_path = tmp_path / f"vit-{compile_mode}.pt2"
    torch.export.save(exported, exported_path)
    loaded = torch.export.load(exported_path).module()
    dynamic_example = torch.randn(EXAMPLE_BATCH_SIZE + 1, 3, 8, 8)
    reference_model, _ = _export_model("dynamic")
    reference_model.load_state_dict(model.state_dict())

    with torch.no_grad():
        expected = reference_model(dynamic_example)
        actual = loaded(dynamic_example)

    _assert_features_match(actual, expected)


@pytest.mark.compile
@pytest.mark.parametrize("compile_mode,variant", [(mode, "axial") for mode in COMPILE_MODES] + [("auto", "compass")])
def test_aot_inductor_package_roundtrip(
    variant: RopeVariant,
    compile_mode: TokenSpecializedAttentionCompileMode,
    tmp_path: Path,
) -> None:
    model, example = _export_model(compile_mode, variant)
    batch = torch.export.Dim("batch", min=1, max=DYNAMIC_BATCH_MAX)
    exported = torch.export.export(model, (example,), dynamic_shapes=({0: batch},))
    package_path = tmp_path / f"vit-{compile_mode}.pt2"

    torch._inductor.aoti_compile_and_package(exported, package_path=str(package_path))
    loaded = torch._inductor.aoti_load_package(str(package_path))
    dynamic_example = torch.randn(EXAMPLE_BATCH_SIZE + 1, 3, 8, 8)
    reference_model, _ = _export_model("dynamic", variant)
    reference_model.load_state_dict(model.state_dict())

    with torch.no_grad():
        expected = reference_model(dynamic_example)
        actual = loaded(dynamic_example)

    _assert_features_match(actual, expected)


@pytest.mark.compile
def test_indexed_compass_package(tmp_path: Path) -> None:
    model, x = _export_model("auto", "compass")
    with torch.no_grad():
        model.get_block(0).self_attention.out_proj.weight.normal_(std=0.02)
    ids = torch.tensor([[0, 2], [1, 3]])
    batch = torch.export.Dim("batch", min=1, max=4)
    ep = torch.export.export(
        model,
        (x,),
        kwargs={"patch_indices": ids},
        dynamic_shapes={"x": {0: batch}, "patch_indices": {0: batch}},
        strict=True,
    )
    package = torch._inductor.aoti_compile_and_package(ep, package_path=str(tmp_path / "indexed.pt2"))
    loaded = torch._inductor.aoti_load_package(str(package))
    x = torch.randn(3, 3, 8, 8)
    ids = torch.tensor([[0, 3], [0, 1], [1, 2]])
    mask = torch.zeros(3, 4, dtype=torch.bool).scatter_(1, ids, True)
    with torch.no_grad():
        _assert_features_match(loaded(x, patch_indices=ids), model(x, mask))
