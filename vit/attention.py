from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Literal, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .initialization import init_linear, trunc_normal_
from .norm import NormModule, NormType, apply_norm, get_norm_bias, is_layer_norm, make_norm
from .packed import PackedAttentionBackend, PackedSequence
from .quantization import linear_forward, qat_linear, quantize_linears
from .rope import IndexedRotations, apply_rope


_HAS_TRITON = torch.version.cuda is not None and find_spec("triton") is not None
_STATIC_TOKEN_SPECIALIZED_ATTENTION_MIN_BATCH_SIZE = 512
_QUALIFIED_FLASH_ATTENTION_VERSIONS: frozenset[str] = frozenset()
TokenSpecializedAttentionCompileMode = Literal["auto", "dynamic", "static", "static_max_autotune"]


def _validate_token_specialized_attention_compile_policy(
    compile_mode: TokenSpecializedAttentionCompileMode,
    static_batch_sizes: Sequence[int] | None,
    *,
    specialization_enabled: bool,
) -> tuple[int, ...] | None:
    supported_modes = get_args(TokenSpecializedAttentionCompileMode)
    if compile_mode not in supported_modes:
        available_modes = ", ".join(supported_modes)
        raise ValueError(
            f"Unsupported token-specialized attention compile mode {compile_mode!r}. Expected one of: {available_modes}"
        )

    normalized_batch_sizes = tuple(static_batch_sizes) if static_batch_sizes is not None else None
    if normalized_batch_sizes is not None:
        if not normalized_batch_sizes:
            raise ValueError("token-specialized attention static batch sizes cannot be empty")
        if any(
            not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0
            for batch_size in normalized_batch_sizes
        ):
            raise ValueError("token-specialized attention static batch sizes must contain positive integers")
        if len(set(normalized_batch_sizes)) != len(normalized_batch_sizes):
            raise ValueError("token-specialized attention static batch sizes must be unique")
        if compile_mode == "dynamic":
            raise ValueError("token-specialized attention static batch sizes cannot be used with dynamic mode")

    if not specialization_enabled and (compile_mode != "auto" or normalized_batch_sizes is not None):
        raise ValueError("token-specialized attention compile customization requires token specialization")
    return normalized_batch_sizes


# torch.compile has difficulty with einops.rearrange, so we use our own implementation
def _unfold_head_and_permute(x: Tensor, head_dim: int) -> Tensor:
    B, S, _ = x.shape
    return x.view(B, S, -1, head_dim).transpose(1, 2)


def _permute_and_fold_head(x: Tensor) -> Tensor:
    B, H, S, D = x.shape
    return x.transpose(1, 2).reshape(B, S, H * D)


def _apply_flat_rope(q: Tensor, k: Tensor, rope: Tensor | None) -> tuple[Tensor, Tensor]:
    if rope is None:
        return q, k
    sin, cos = rope
    original_dtype = q.dtype
    q_working = q.type_as(rope)
    k_working = k.type_as(rope)
    if sin.ndim == 2:
        sin = sin.unsqueeze(1)
        cos = cos.unsqueeze(1)
    q_rotated = (
        q_working * cos
        + torch.cat((-q_working[..., q.shape[-1] // 2 :], q_working[..., : q.shape[-1] // 2]), dim=-1) * sin
    )
    k_rotated = (
        k_working * cos
        + torch.cat((-k_working[..., k.shape[-1] // 2 :], k_working[..., : k.shape[-1] // 2]), dim=-1) * sin
    )
    return q_rotated.to(original_dtype), k_rotated.to(original_dtype)


def _apply_qk_norm(
    q: Tensor,
    k: Tensor,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
) -> tuple[Tensor, Tensor]:
    if not qk_normalization:
        return q, k
    assert q_norm_weight is not None and k_norm_weight is not None
    q = apply_norm(q, q_norm_weight, q_norm_bias, qk_eps, use_layer_norm=qk_use_layer_norm)
    k = apply_norm(k, k_norm_weight, k_norm_bias, qk_eps, use_layer_norm=qk_use_layer_norm)
    return q, k


def _self_attention_qk(
    q: Tensor,
    k: Tensor,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope: Tensor | IndexedRotations | None,
) -> tuple[Tensor, Tensor]:
    # Export the portable operator graph. The training kernel uses atomic grid gradients.
    if (
        isinstance(rope, IndexedRotations)
        and rope.fuse_qk
        and qk_normalization
        and qk_use_layer_norm
        and not torch.compiler.is_exporting()
        and _HAS_TRITON
        and q.is_cuda
        and not torch.are_deterministic_algorithms_enabled()
        and q.shape[-1] == 32
        and (q.dtype == torch.float32 or (q.dtype == torch.bfloat16 and torch.is_autocast_enabled("cuda")))
        and q_norm_weight is not None
        and q_norm_bias is not None
        and k_norm_weight is not None
        and k_norm_bias is not None
    ):
        from .compass_fused import FusedQK, fused_qk_supported

        if fused_qk_supported(q, k, q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, rope.grid, rope.indices):
            return FusedQK.apply(
                q, k, q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, rope.grid, rope.indices, qk_eps
            )
    q, k = _apply_qk_norm(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
    )
    if rope is not None:
        rotations = rope.select() if isinstance(rope, IndexedRotations) else rope
        q = apply_rope(q, rotations)
        k = apply_rope(k, rotations)
    return q, k


def _make_qk_norms(
    head_dim: int,
    norm_type: NormType,
    eps: float,
    qk_normalization: bool,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[NormModule | None, NormModule | None]:
    if not qk_normalization:
        return None, None
    return (
        make_norm(head_dim, norm_type, eps=eps, device=device, dtype=dtype),
        make_norm(head_dim, norm_type, eps=eps, device=device, dtype=dtype),
    )


def _get_qk_norm_inputs(
    q_norm: NormModule | None,
    k_norm: NormModule | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, float]:
    if q_norm is None or k_norm is None:
        assert q_norm is None and k_norm is None
        return None, None, None, None, 1e-5
    return q_norm.weight, get_norm_bias(q_norm), k_norm.weight, get_norm_bias(k_norm), q_norm.eps or 1e-5


@torch.compile(fullgraph=True)
def project_qkv_packed(
    # fmt: off
    x: Tensor,
    w_in: Tensor,
    b_in: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    # fmt: on
) -> tuple[Tensor, Tensor, Tensor]:
    x = apply_norm(x, w_norm, b_norm, eps, use_layer_norm=use_layer_norm)
    q, k, v = linear_forward(x, w_in, b_in, qkv_module).chunk(3, dim=-1)
    q = _unfold_head_and_permute(q, head_dim)
    k = _unfold_head_and_permute(k, head_dim)
    q, k = _self_attention_qk(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
    )
    v = _unfold_head_and_permute(v, head_dim)
    return q, k, v


@torch.compile(fullgraph=True)
def project_token_specialized_qkv_packed(
    # fmt: off
    x: Tensor,
    num_global_tokens: int,
    global_qkv_weight: Tensor,
    global_qkv_bias: Tensor | None,
    visual_qkv_weight: Tensor | None,
    visual_qkv_bias: Tensor | None,
    global_norm_weight: Tensor,
    global_norm_bias: Tensor | None,
    visual_norm_weight: Tensor | None,
    visual_norm_bias: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    visual_qkv_module: nn.Linear | None = None,
    # fmt: on
) -> tuple[Tensor, Tensor, Tensor]:
    if visual_norm_weight is None:
        normalized_features = apply_norm(
            x,
            global_norm_weight,
            global_norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
        )
    else:
        global_features = apply_norm(
            x[:, :num_global_tokens],
            global_norm_weight,
            global_norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
        )
        visual_features = apply_norm(
            x[:, num_global_tokens:],
            visual_norm_weight,
            visual_norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
        )
        normalized_features = torch.cat((global_features, visual_features), dim=1)
    if visual_qkv_weight is None:
        qkv = linear_forward(normalized_features, global_qkv_weight, global_qkv_bias, qkv_module)
    else:
        global_qkv = linear_forward(
            normalized_features[:, :num_global_tokens],
            global_qkv_weight,
            global_qkv_bias,
            qkv_module,
        )
        visual_qkv = linear_forward(
            normalized_features[:, num_global_tokens:],
            visual_qkv_weight,
            visual_qkv_bias,
            visual_qkv_module,
        )
        qkv = torch.cat((global_qkv, visual_qkv), dim=1)
    q, k, v = qkv.chunk(3, dim=-1)
    q = _unfold_head_and_permute(q, head_dim)
    k = _unfold_head_and_permute(k, head_dim)
    q, k = _self_attention_qk(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
    )
    v = _unfold_head_and_permute(v, head_dim)
    return q, k, v


@torch.compile(fullgraph=True)
def project_q_kv_packed(
    # fmt: off
    q: Tensor,
    kv: Tensor,
    w_q: Tensor,
    b_q: Tensor | None,
    w_kv: Tensor,
    b_kv: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope_q: Tensor | None = None,
    rope_k: Tensor | None = None,
    q_module: nn.Linear | None = None,
    kv_module: nn.Linear | None = None,
    # fmt: on
) -> tuple[Tensor, Tensor, Tensor]:
    q = apply_norm(q, w_norm, b_norm, eps, use_layer_norm=use_layer_norm)
    q = linear_forward(q, w_q, b_q, q_module)
    k, v = linear_forward(kv, w_kv, b_kv, kv_module).chunk(2, dim=-1)
    q = _unfold_head_and_permute(q, head_dim)
    k = _unfold_head_and_permute(k, head_dim)
    v = _unfold_head_and_permute(v, head_dim)
    q, k = _apply_qk_norm(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
    )
    if rope_q is not None:
        q = apply_rope(q, rope_q)
    if rope_k is not None:
        k = apply_rope(k, rope_k)
    return q, k, v


@torch.compile(fullgraph=True)
def attention_qkv_packed(
    # fmt: off
    x: Tensor,
    w_in: Tensor,
    b_in: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    attn_mask: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    out_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, v = project_qkv_packed(
        x,
        w_in,
        b_in,
        w_norm,
        b_norm,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
        qkv_module,
    )
    attention_dropout = 0.0 if not training else attention_dropout
    o = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=attention_dropout, is_causal=False, enable_gqa=True
    )
    o = _permute_and_fold_head(o)
    o = linear_forward(o, w_out, b_out, out_module)
    o = F.dropout(o, p=dropout, training=training, inplace=True)
    return o


def _pytorch_packed_attention_impl(
    # fmt: off
    values: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    w_in: Tensor,
    b_in: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope: Tensor | None,
    # fmt: on
) -> Tensor:
    normalized = apply_norm(values, w_norm, b_norm, eps, use_layer_norm=use_layer_norm)
    q, k, v = F.linear(normalized, w_in, b_in).chunk(3, dim=-1)
    q = q.view(q.shape[0], -1, head_dim)
    k = k.view(k.shape[0], -1, head_dim)
    v = v.view(v.shape[0], -1, head_dim)
    q, k = _apply_qk_norm(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
    )
    q, k = _apply_flat_rope(q, k, rope)

    jagged_options = {
        "offsets": cu_seqlens,
        "jagged_dim": 1,
        "min_seqlen": 1,
        "max_seqlen": max_seqlen,
    }
    q_jagged = torch.nested.nested_tensor_from_jagged(q, **jagged_options).transpose(1, 2)
    k_jagged = torch.nested.nested_tensor_from_jagged(k, **jagged_options).transpose(1, 2)
    v_jagged = torch.nested.nested_tensor_from_jagged(v, **jagged_options).transpose(1, 2)
    attention_dropout = attention_dropout if training else 0.0
    output = F.scaled_dot_product_attention(
        q_jagged,
        k_jagged,
        v_jagged,
        dropout_p=attention_dropout,
        is_causal=False,
        enable_gqa=True,
    )
    output = output.transpose(1, 2).values().reshape(values.shape[0], -1)
    output = F.linear(output, w_out, b_out)
    return F.dropout(output, p=dropout, training=training)


_pytorch_packed_attention = torch.compile(fullgraph=True, dynamic=True)(_pytorch_packed_attention_impl)


@lru_cache(maxsize=1)
def _flash_attention_installation() -> tuple[bool, bool]:
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func  # pyright: ignore[reportMissingImports] # noqa: F401
    except (ImportError, OSError):
        return False, False
    try:
        installed_version = version("flash-attn")
    except PackageNotFoundError:
        return True, False
    return True, installed_version in _QUALIFIED_FLASH_ATTENTION_VERSIONS


def _flash_attention_available(values: Tensor) -> bool:
    compatible = (
        values.device.type == "cuda"
        and values.dtype in (torch.float16, torch.bfloat16)
        and torch.cuda.get_device_capability(values.device)[0] >= 8
    )
    return compatible and _flash_attention_installation()[0]


def _flash_attention_qualified(values: Tensor) -> bool:
    return _flash_attention_available(values) and _flash_attention_installation()[1]


def _flash_packed_attention(
    values: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    w_in: Tensor,
    b_in: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope: Tensor | None,
) -> Tensor:
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func  # pyright: ignore[reportMissingImports]
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "FlashAttention packed execution requires the optional Linux CUDA 'flash-attn' package; "
            "install the packed-attention extra on an Ampere-or-newer GPU"
        ) from error

    normalized = apply_norm(values, w_norm, b_norm, eps, use_layer_norm=use_layer_norm)
    q, k, v = F.linear(normalized, w_in, b_in).chunk(3, dim=-1)
    q = q.view(q.shape[0], -1, head_dim)
    k = k.view(k.shape[0], -1, head_dim)
    v = v.view(v.shape[0], -1, head_dim)
    q, k = _apply_qk_norm(
        q,
        k,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
    )
    q, k = _apply_flat_rope(q, k, rope)
    qkv = torch.stack((q, k, v), dim=1)
    output = flash_attn_varlen_qkvpacked_func(
        qkv,
        cu_seqlens,
        max_seqlen,
        attention_dropout if training else 0.0,
        causal=False,
    ).reshape(values.shape[0], -1)
    output = F.linear(output, w_out, b_out)
    return F.dropout(output, p=dropout, training=training)


def _attention_token_specialized_qkv_packed_impl(
    # fmt: off
    x: Tensor,
    num_global_tokens: int,
    global_qkv_weight: Tensor,
    global_qkv_bias: Tensor | None,
    visual_qkv_weight: Tensor | None,
    visual_qkv_bias: Tensor | None,
    global_norm_weight: Tensor,
    global_norm_bias: Tensor | None,
    visual_norm_weight: Tensor | None,
    visual_norm_bias: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    attn_mask: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    visual_qkv_module: nn.Linear | None = None,
    out_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, v = project_token_specialized_qkv_packed(
        x,
        num_global_tokens,
        global_qkv_weight,
        global_qkv_bias,
        visual_qkv_weight,
        visual_qkv_bias,
        global_norm_weight,
        global_norm_bias,
        visual_norm_weight,
        visual_norm_bias,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
        qkv_module,
        visual_qkv_module,
    )
    attention_dropout = 0.0 if not training else attention_dropout
    output = F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=attention_dropout,
        is_causal=False,
        enable_gqa=True,
    )
    output = _permute_and_fold_head(output)
    output = linear_forward(output, w_out, b_out, out_module)
    return F.dropout(output, p=dropout, training=training, inplace=True)


# Keep ordinary calls dynamic so valid shape changes do not exhaust the full-graph cache.
_adapting_token_specialized_attention = torch.compile(fullgraph=True)(_attention_token_specialized_qkv_packed_impl)


# Indexed training and dense evaluation have different input structures. Keep their
# adapting caches independent when alternating resolutions and specialized QKV.
@torch.compile(fullgraph=True)
def _indexed_token_specialized_attention(*args: Any) -> Tensor:
    return _attention_token_specialized_qkv_packed_impl(*args)


@torch.compile(fullgraph=True, dynamic=True)
def _dynamic_token_specialized_attention(*args: Any) -> Tensor:
    return _attention_token_specialized_qkv_packed_impl(*args)


# Isolate the concrete-shape fallback needed by Inductor's large-batch backward scheduler.
@torch.compile(fullgraph=True, dynamic=False)
def _static_token_specialized_attention(*args: Any) -> Tensor:
    return _attention_token_specialized_qkv_packed_impl(*args)


@torch.compile(fullgraph=True, dynamic=False, mode="max-autotune-no-cudagraphs")
def _static_max_autotune_token_specialized_attention(*args: Any) -> Tensor:
    return _attention_token_specialized_qkv_packed_impl(*args)


def _select_token_specialized_attention(
    x: Tensor,
    training: bool,
    compile_mode: TokenSpecializedAttentionCompileMode = "auto",
    static_batch_sizes: tuple[int, ...] | None = None,
    *,
    indexed: bool = False,
) -> Callable[..., Tensor]:
    if torch.compiler.is_exporting():
        return _attention_token_specialized_qkv_packed_impl
    if compile_mode == "dynamic":
        return _dynamic_token_specialized_attention
    if compile_mode in {"static", "static_max_autotune"}:
        if static_batch_sizes is not None and x.shape[0] not in static_batch_sizes:
            allowed_batch_sizes = ", ".join(str(batch_size) for batch_size in static_batch_sizes)
            raise ValueError(
                f"Token-specialized attention batch size {x.shape[0]} is not in the allowed static batch sizes: "
                f"{allowed_batch_sizes}"
            )
        if compile_mode == "static_max_autotune" and x.device.type == "cuda":
            return _static_max_autotune_token_specialized_attention
        return _static_token_specialized_attention
    if compile_mode != "auto":
        raise ValueError(f"Unsupported token-specialized attention compile mode: {compile_mode}")

    use_static = training and torch.is_grad_enabled()
    if static_batch_sizes is None:
        use_static = use_static and x.shape[0] >= _STATIC_TOKEN_SPECIALIZED_ATTENTION_MIN_BATCH_SIZE
    else:
        use_static = use_static and x.shape[0] in static_batch_sizes
    if use_static:
        return _static_token_specialized_attention
    return _indexed_token_specialized_attention if indexed else _adapting_token_specialized_attention


def attention_token_specialized_qkv_packed(
    # fmt: off
    x: Tensor,
    num_global_tokens: int,
    global_qkv_weight: Tensor,
    global_qkv_bias: Tensor | None,
    visual_qkv_weight: Tensor | None,
    visual_qkv_bias: Tensor | None,
    global_norm_weight: Tensor,
    global_norm_bias: Tensor | None,
    visual_norm_weight: Tensor | None,
    visual_norm_bias: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    attn_mask: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    visual_qkv_module: nn.Linear | None = None,
    out_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    """Run token-specialized attention with the default automatic compile policy."""
    attention = _select_token_specialized_attention(x, training, indexed=isinstance(rope, IndexedRotations))
    return attention(
        # fmt: off
        x,
        num_global_tokens,
        global_qkv_weight,
        global_qkv_bias,
        visual_qkv_weight,
        visual_qkv_bias,
        global_norm_weight,
        global_norm_bias,
        visual_norm_weight,
        visual_norm_bias,
        use_layer_norm,
        head_dim,
        w_out,
        b_out,
        attn_mask,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        attention_dropout,
        dropout,
        training,
        rope,
        qkv_module,
        visual_qkv_module,
        out_module,
        # fmt: on
    )


@torch.compile(fullgraph=True)
def attention_q_kv_packed(
    # fmt: off
    q: Tensor,
    kv: Tensor,
    w_q: Tensor,
    b_q: Tensor | None,
    w_kv: Tensor,
    b_kv: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    w_out: Tensor,
    b_out: Tensor | None,
    attn_mask: Tensor | None,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    attention_dropout: float,
    dropout: float,
    training: bool,
    rope_q: Tensor | None = None,
    rope_k: Tensor | None = None,
    q_module: nn.Linear | None = None,
    kv_module: nn.Linear | None = None,
    out_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, v = project_q_kv_packed(
        q,
        kv,
        w_q,
        b_q,
        w_kv,
        b_kv,
        w_norm,
        b_norm,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope_q,
        rope_k,
        q_module,
        kv_module,
    )
    attention_dropout = 0.0 if not training else attention_dropout
    o = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, dropout_p=attention_dropout, is_causal=False, enable_gqa=True
    )
    o = _permute_and_fold_head(o)
    o = linear_forward(o, w_out, b_out, out_module)
    o = F.dropout(o, p=dropout, training=training, inplace=True)
    return o


@torch.no_grad()
@torch.compile(fullgraph=True)
def attention_weights_qkv_packed(
    # fmt: off
    x: Tensor,
    w_in: Tensor,
    b_in: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, _ = project_qkv_packed(
        x,
        w_in,
        b_in,
        w_norm,
        b_norm,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
        qkv_module,
    )
    return (q @ k.mT * (head_dim**-0.5)).softmax(dim=-1)


@torch.no_grad()
@torch.compile(fullgraph=True)
def attention_weights_token_specialized_qkv_packed(
    # fmt: off
    x: Tensor,
    num_global_tokens: int,
    global_qkv_weight: Tensor,
    global_qkv_bias: Tensor | None,
    visual_qkv_weight: Tensor | None,
    visual_qkv_bias: Tensor | None,
    global_norm_weight: Tensor,
    global_norm_bias: Tensor | None,
    visual_norm_weight: Tensor | None,
    visual_norm_bias: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope: Tensor | IndexedRotations | None = None,
    qkv_module: nn.Linear | None = None,
    visual_qkv_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, _ = project_token_specialized_qkv_packed(
        x,
        num_global_tokens,
        global_qkv_weight,
        global_qkv_bias,
        visual_qkv_weight,
        visual_qkv_bias,
        global_norm_weight,
        global_norm_bias,
        visual_norm_weight,
        visual_norm_bias,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope,
        qkv_module,
        visual_qkv_module,
    )
    return (q @ k.mT * (head_dim**-0.5)).softmax(dim=-1)


@torch.no_grad()
@torch.compile(fullgraph=True)
def attention_weights_q_kv_packed(
    # fmt: off
    q: Tensor,
    kv: Tensor,
    w_q: Tensor,
    b_q: Tensor | None,
    w_kv: Tensor,
    b_kv: Tensor | None,
    w_norm: Tensor,
    b_norm: Tensor | None,
    use_layer_norm: bool,
    head_dim: int,
    eps: float,
    q_norm_weight: Tensor | None,
    q_norm_bias: Tensor | None,
    k_norm_weight: Tensor | None,
    k_norm_bias: Tensor | None,
    qk_use_layer_norm: bool,
    qk_eps: float,
    qk_normalization: bool,
    rope_q: Tensor | None = None,
    rope_k: Tensor | None = None,
    q_module: nn.Linear | None = None,
    kv_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    q, k, _ = project_q_kv_packed(
        q,
        kv,
        w_q,
        b_q,
        w_kv,
        b_kv,
        w_norm,
        b_norm,
        use_layer_norm,
        head_dim,
        eps,
        q_norm_weight,
        q_norm_bias,
        k_norm_weight,
        k_norm_bias,
        qk_use_layer_norm,
        qk_eps,
        qk_normalization,
        rope_q,
        rope_k,
        q_module,
        kv_module,
    )
    return (q @ k.mT * (head_dim**-0.5)).softmax(dim=-1)


class SelfAttention(nn.Module):
    attention_weights: Tensor | None = None

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        bias: bool = True,
        eps: float = 1e-5,
        qkv_quantization_config: Any | None = None,
        out_quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
        num_global_tokens: int = 0,
        specialize_norms: bool = False,
        specialize_qkv: bool = False,
        token_specialized_attention_compile_mode: TokenSpecializedAttentionCompileMode = "auto",
        token_specialized_attention_static_batch_sizes: tuple[int, ...] | None = None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if num_global_tokens < 0:
            raise ValueError(f"num_global_tokens must be non-negative, got {num_global_tokens}")
        if (specialize_norms or specialize_qkv) and num_global_tokens == 0:
            raise ValueError("token specialization requires at least one global token")
        normalized_static_batch_sizes = _validate_token_specialized_attention_compile_policy(
            token_specialized_attention_compile_mode,
            token_specialized_attention_static_batch_sizes,
            specialization_enabled=specialize_norms or specialize_qkv,
        )
        self.num_global_tokens = num_global_tokens
        self.token_specialized_attention_compile_mode: TokenSpecializedAttentionCompileMode = (
            token_specialized_attention_compile_mode
        )
        self.token_specialized_attention_static_batch_sizes = normalized_static_batch_sizes
        self.norm = make_norm(hidden_size, norm_type, eps=eps, **factory_kwargs)
        self.visual_norm = deepcopy(self.norm) if specialize_norms else None
        self._use_layer_norm = is_layer_norm(norm_type)
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias, **factory_kwargs)
        self.visual_qkv_proj = deepcopy(self.qkv_proj) if specialize_qkv else None
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(hidden_dropout)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self._head_dim = hidden_size // num_attention_heads
        self._qk_normalization = qk_normalization
        self.q_norm, self.k_norm = _make_qk_norms(self._head_dim, norm_type, eps, qk_normalization, **factory_kwargs)
        self.qkv_quantization_config = qkv_quantization_config
        self.out_quantization_config = out_quantization_config
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_linear(self.qkv_proj)
        init_linear(self.out_proj)
        if self.visual_norm is not None:
            self.visual_norm.load_state_dict(self.norm.state_dict())
        if self.visual_qkv_proj is not None:
            self.visual_qkv_proj.load_state_dict(self.qkv_proj.state_dict())
        self.apply_quantization(self.qkv_quantization_config, self.out_quantization_config)

    def apply_quantization(
        self, qkv_quantization_config: Any | None = None, out_quantization_config: Any | None = None
    ) -> None:
        """Apply quantization to the linear layers using torchao."""
        if qkv_quantization_config is not None:
            self.qkv_quantization_config = qkv_quantization_config
            names = ("qkv_proj",) if self.visual_qkv_proj is None else ("qkv_proj", "visual_qkv_proj")
            quantize_linears(self, names, qkv_quantization_config)
        if out_quantization_config is not None:
            self.out_quantization_config = out_quantization_config
            quantize_linears(self, ("out_proj",), out_quantization_config)

    def forward(
        self, x: Tensor, attn_mask: Tensor | None = None, rope: Tensor | IndexedRotations | None = None
    ) -> Tensor:
        q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, qk_eps = _get_qk_norm_inputs(self.q_norm, self.k_norm)
        if self.visual_norm is not None or self.visual_qkv_proj is not None:
            attention = _select_token_specialized_attention(
                x,
                self.training,
                self.token_specialized_attention_compile_mode,
                self.token_specialized_attention_static_batch_sizes,
                indexed=isinstance(rope, IndexedRotations),
            )
            return attention(
                # fmt: off
                x,
                self.num_global_tokens,
                self.qkv_proj.weight,
                self.qkv_proj.bias,
                self.visual_qkv_proj.weight if self.visual_qkv_proj is not None else None,
                self.visual_qkv_proj.bias if self.visual_qkv_proj is not None else None,
                self.norm.weight,
                get_norm_bias(self.norm),
                self.visual_norm.weight if self.visual_norm is not None else None,
                get_norm_bias(self.visual_norm) if self.visual_norm is not None else None,
                self._use_layer_norm,
                self._head_dim,
                self.out_proj.weight,
                self.out_proj.bias,
                attn_mask,
                self.norm.eps or 1e-5,
                q_norm_weight,
                q_norm_bias,
                k_norm_weight,
                k_norm_bias,
                self._use_layer_norm,
                qk_eps,
                self._qk_normalization,
                self.attention_dropout.p,
                self.dropout.p,
                self.training,
                rope,
                qat_linear(self.qkv_proj),
                qat_linear(self.visual_qkv_proj),
                qat_linear(self.out_proj),
                # fmt: on
            )
        return attention_qkv_packed(
            # fmt: off
            x,
            self.qkv_proj.weight,
            self.qkv_proj.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self._head_dim,
            self.out_proj.weight,
            self.out_proj.bias,
            attn_mask,
            self.norm.eps or 1e-5,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
            self._use_layer_norm,
            qk_eps,
            self._qk_normalization,
            self.attention_dropout.p,
            self.dropout.p,
            self.training,
            rope,
            qat_linear(self.qkv_proj),
            qat_linear(self.out_proj),
            # fmt: on
        )

    def forward_packed(
        self,
        x: PackedSequence,
        rope: Tensor | None = None,
        *,
        backend: PackedAttentionBackend = "auto",
    ) -> PackedSequence:
        """Apply self-attention independently to each sequence without padding."""
        return self._forward_packed(x, rope, backend=backend, allow_unqualified_flash=False)

    def _forward_packed_candidate(
        self,
        x: PackedSequence,
        rope: Tensor | None = None,
        *,
        backend: PackedAttentionBackend,
    ) -> PackedSequence:
        """Run an installed candidate backend for qualification benchmarks."""
        return self._forward_packed(x, rope, backend=backend, allow_unqualified_flash=True)

    def _forward_packed(
        self,
        x: PackedSequence,
        rope: Tensor | None,
        *,
        backend: PackedAttentionBackend,
        allow_unqualified_flash: bool,
    ) -> PackedSequence:
        if backend not in ("auto", "pytorch", "flash_attention"):
            raise ValueError(f"unsupported packed attention backend: {backend!r}")
        if x.values.device.type != "cuda":
            raise RuntimeError("packed attention requires CUDA")
        if x.values.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError("packed attention requires BF16 or FP16 token values")
        if torch.cuda.get_device_capability(x.values.device)[0] < 8:
            raise RuntimeError("packed attention requires an Ampere-or-newer NVIDIA GPU")
        if self.visual_norm is not None or self.visual_qkv_proj is not None:
            raise RuntimeError("packed attention does not support token specialization")
        if self.qkv_quantization_config is not None or self.out_quantization_config is not None:
            raise RuntimeError("packed attention does not support quantized attention projections")
        if rope is not None and rope.shape not in (
            (2, x.values.shape[0], self._head_dim),
            (2, x.values.shape[0], self.out_proj.in_features // self._head_dim, self._head_dim),
        ):
            raise ValueError(f"packed RoPE must have shape [2, total_tokens, head_dim], got {tuple(rope.shape)}")

        resolved_backend: PackedAttentionBackend = backend
        if backend == "auto":
            resolved_backend = "flash_attention" if _flash_attention_qualified(x.values) else "pytorch"
        if resolved_backend == "flash_attention" and not _flash_attention_available(x.values):
            raise RuntimeError(
                "FlashAttention packed execution requires the optional Linux CUDA 'flash-attn' package, "
                "BF16/FP16 inputs, and an Ampere-or-newer GPU"
            )
        if (
            resolved_backend == "flash_attention"
            and not allow_unqualified_flash
            and not _flash_attention_qualified(x.values)
        ):
            raise RuntimeError(
                "the installed FlashAttention version has not qualified for packed production execution; "
                "run vit-packed-attention-benchmark and add only a version that passes the production gate"
            )

        q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, qk_eps = _get_qk_norm_inputs(self.q_norm, self.k_norm)
        attention = _flash_packed_attention if resolved_backend == "flash_attention" else _pytorch_packed_attention
        values = attention(
            x.values,
            x._cu_seqlens_for_ops(),
            x.max_seqlen,
            self.qkv_proj.weight,
            self.qkv_proj.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self._head_dim,
            self.out_proj.weight,
            self.out_proj.bias,
            self.norm.eps or 1e-5,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
            self._use_layer_norm,
            qk_eps,
            self._qk_normalization,
            self.attention_dropout.p,
            self.dropout.p,
            self.training,
            rope,
        )
        return x.with_values(values)

    if TYPE_CHECKING:

        def __call__(
            self, x: Tensor, attn_mask: Tensor | None = None, rope: Tensor | IndexedRotations | None = None
        ) -> Tensor:
            return self.forward(x, attn_mask, rope)

    def forward_weights(self, x: Tensor, rope: Tensor | IndexedRotations | None = None) -> Tensor:
        q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, qk_eps = _get_qk_norm_inputs(self.q_norm, self.k_norm)
        if self.visual_norm is not None or self.visual_qkv_proj is not None:
            return attention_weights_token_specialized_qkv_packed(
                # fmt: off
                x,
                self.num_global_tokens,
                self.qkv_proj.weight,
                self.qkv_proj.bias,
                self.visual_qkv_proj.weight if self.visual_qkv_proj is not None else None,
                self.visual_qkv_proj.bias if self.visual_qkv_proj is not None else None,
                self.norm.weight,
                get_norm_bias(self.norm),
                self.visual_norm.weight if self.visual_norm is not None else None,
                get_norm_bias(self.visual_norm) if self.visual_norm is not None else None,
                self._use_layer_norm,
                self._head_dim,
                self.norm.eps or 1e-5,
                q_norm_weight,
                q_norm_bias,
                k_norm_weight,
                k_norm_bias,
                self._use_layer_norm,
                qk_eps,
                self._qk_normalization,
                rope,
                qat_linear(self.qkv_proj),
                qat_linear(self.visual_qkv_proj),
                # fmt: on
            )
        return attention_weights_qkv_packed(
            # fmt: off
            x,
            self.qkv_proj.weight,
            self.qkv_proj.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self._head_dim,
            self.norm.eps or 1e-5,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
            self._use_layer_norm,
            qk_eps,
            self._qk_normalization,
            rope,
            qat_linear(self.qkv_proj),
            # fmt: on
        )


class CrossAttention(nn.Module):
    attention_weights: Tensor | None = None

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        bias: bool = True,
        eps: float = 1e-5,
        qkv_quantization_config: Any | None = None,
        out_quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.norm = make_norm(hidden_size, norm_type, eps=eps, **factory_kwargs)
        self._use_layer_norm = is_layer_norm(norm_type)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=bias, **factory_kwargs)
        self.kv_proj = nn.Linear(hidden_size, 2 * hidden_size, bias=bias, **factory_kwargs)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(hidden_dropout)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self._head_dim = hidden_size // num_attention_heads
        self._qk_normalization = qk_normalization
        self.q_norm, self.k_norm = _make_qk_norms(self._head_dim, norm_type, eps, qk_normalization, **factory_kwargs)
        self.qkv_quantization_config = qkv_quantization_config
        self.out_quantization_config = out_quantization_config
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_linear(self.q_proj)
        init_linear(self.kv_proj)
        init_linear(self.out_proj)
        self.apply_quantization(self.qkv_quantization_config, self.out_quantization_config)

    def apply_quantization(
        self, qkv_quantization_config: Any | None = None, out_quantization_config: Any | None = None
    ) -> None:
        """Apply quantization to the linear layers using torchao."""
        if qkv_quantization_config is not None:
            self.qkv_quantization_config = qkv_quantization_config
            quantize_linears(self, ("q_proj", "kv_proj"), qkv_quantization_config)
        if out_quantization_config is not None:
            self.out_quantization_config = out_quantization_config
            quantize_linears(self, ("out_proj",), out_quantization_config)

    def forward(
        self,
        q: Tensor,
        kv: Tensor,
        attn_mask: Tensor | None = None,
        rope_q: Tensor | None = None,
        rope_k: Tensor | None = None,
    ) -> Tensor:
        q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, qk_eps = _get_qk_norm_inputs(self.q_norm, self.k_norm)
        return attention_q_kv_packed(
            # fmt: off
            q,
            kv,
            self.q_proj.weight,
            self.q_proj.bias,
            self.kv_proj.weight,
            self.kv_proj.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self._head_dim,
            self.out_proj.weight,
            self.out_proj.bias,
            attn_mask,
            self.norm.eps or 1e-5,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
            self._use_layer_norm,
            qk_eps,
            self._qk_normalization,
            self.attention_dropout.p,
            self.dropout.p,
            self.training,
            rope_q,
            rope_k,
            qat_linear(self.q_proj),
            qat_linear(self.kv_proj),
            qat_linear(self.out_proj),
            # fmt: on
        )

    if TYPE_CHECKING:

        def __call__(
            self,
            q: Tensor,
            kv: Tensor,
            attn_mask: Tensor | None = None,
            rope_q: Tensor | None = None,
            rope_k: Tensor | None = None,
        ) -> Tensor:
            return self.forward(q, kv, attn_mask, rope_q, rope_k)

    def forward_weights(
        self, q: Tensor, kv: Tensor, rope_q: Tensor | None = None, rope_k: Tensor | None = None
    ) -> Tensor:
        q_norm_weight, q_norm_bias, k_norm_weight, k_norm_bias, qk_eps = _get_qk_norm_inputs(self.q_norm, self.k_norm)
        return attention_weights_q_kv_packed(
            # fmt: off
            q,
            kv,
            self.q_proj.weight,
            self.q_proj.bias,
            self.kv_proj.weight,
            self.kv_proj.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self._head_dim,
            self.norm.eps or 1e-5,
            q_norm_weight,
            q_norm_bias,
            k_norm_weight,
            k_norm_bias,
            self._use_layer_norm,
            qk_eps,
            self._qk_normalization,
            rope_q,
            rope_k,
            qat_linear(self.q_proj),
            qat_linear(self.kv_proj),
            # fmt: on
        )


class AttentivePool(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_queries: int = 1,
        hidden_dropout: float = 0.0,
        attention_dropout: float = 0.0,
        bias: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
            )
        if num_queries < 1:
            raise ValueError(f"num_queries must be positive, got {num_queries}")
        self.query = nn.Parameter(torch.empty(1, num_queries, hidden_size, **factory_kwargs))
        self.cross_attention = CrossAttention(
            hidden_size,
            num_attention_heads,
            hidden_dropout=hidden_dropout,
            attention_dropout=attention_dropout,
            bias=bias,
            device=device,
            dtype=dtype,
            norm_type=norm_type,
            qk_normalization=qk_normalization,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        trunc_normal_(self.query)
        self.cross_attention.reset_parameters()

    def _expand_query(self, batch_size: int) -> Tensor:
        return self.query.expand(batch_size, -1, -1)

    def forward(self, x: Tensor) -> Tensor:
        y = self.cross_attention(self._expand_query(x.shape[0]), x)
        if y.shape[1] == 1:
            y = y.squeeze(1)
        return y

    if TYPE_CHECKING:

        def __call__(self, x: Tensor) -> Tensor:
            return self.forward(x)

    def forward_weights(self, x: Tensor) -> Tensor:
        return self.cross_attention.forward_weights(self._expand_query(x.shape[0]), x)
