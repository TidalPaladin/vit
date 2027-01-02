from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch import Tensor

from . import stochastic_depth
from .attention import CrossAttention, SelfAttention, TokenSpecializedAttentionCompileMode
from .fused import AdaNormMLP, NormMLP, _MLPIntermediates
from .initialization import zero_bias_if_present
from .layer_scale import LayerScale
from .moe import MoE, Routing
from .norm import NormType
from .packed import PackedAttentionBackend, PackedSequence
from .rope import IndexedRotations


def _sample_rows(x: Tensor, drop_path_rate: float, training: bool) -> Tensor | None:
    batch_size = x.shape[0]
    if not training or drop_path_rate <= 0.0 or batch_size <= 1:
        return None

    keep_prob = 1.0 - drop_path_rate
    keep_count = int(batch_size * keep_prob)
    keep_count = max(1, min(batch_size, keep_count))
    if keep_count == batch_size:
        return None

    return torch.randperm(batch_size, device=x.device)[:keep_count]


def _select_residual_subset(x: Tensor, drop_path_rate: float, training: bool) -> tuple[Tensor, Tensor | None, float]:
    keep_indices = _sample_rows(x, drop_path_rate, training)
    if keep_indices is None:
        return x, None, 1.0
    residual_scale = x.size(0) / keep_indices.size(0)
    return x.index_select(0, keep_indices), keep_indices, residual_scale


def _merge_residual_subset(
    x: Tensor,
    residual: Tensor,
    keep_indices: Tensor | None,
    residual_scale: float,
) -> Tensor:
    if keep_indices is None:
        return x + residual
    return x.flatten(1).index_add(0, keep_indices, residual.flatten(1), alpha=residual_scale).view_as(x)


def _split_branch(x: Tensor, ids: Tensor | None) -> tuple[Tensor, Tensor, Tensor | None]:
    if ids is None:
        return x, x, None
    # An outer compiler owns the symbolic keep count. Keep its gather and index_add inline.
    if x.is_cuda and x.ndim == 3 and x.dtype == torch.float32 and not torch.compiler.is_compiling():
        return stochastic_depth.split(x, ids)
    return x, x.index_select(0, ids), None


def _merge_branch(x: Tensor, residual: Tensor, ids: Tensor | None, inverse: Tensor | None, scale: nn.Module) -> Tensor:
    if (
        inverse is not None
        and ids is not None
        and not scale._forward_hooks
        and not scale._forward_pre_hooks
        and not scale._backward_pre_hooks
        and not scale._backward_hooks
    ):
        if type(scale) is nn.Identity and residual.dtype == x.dtype:
            return stochastic_depth.merge(x, residual, ids, inverse, None, None, 0)
        if (
            type(scale) is LayerScale
            and scale.gamma.dtype == x.dtype
            and (scale.visual_gamma is None or scale.visual_gamma.dtype == x.dtype)
            and residual.dtype in (x.dtype, torch.bfloat16, torch.float16)
        ):
            return stochastic_depth.merge(
                x, residual, ids, inverse, scale.gamma, scale.visual_gamma, scale.num_global_tokens
            )
    return _merge_residual_subset(x, scale(residual), ids, x.size(0) / ids.size(0) if ids is not None else 1.0)


def _packed_drop_path_scale(x: PackedSequence, drop_path_rate: float, training: bool) -> float | Tensor:
    if not training or drop_path_rate <= 0.0:
        return 1.0
    if drop_path_rate >= 1.0:
        return x.values.new_zeros((x.values.shape[0], 1))
    keep_probability = 1.0 - drop_path_rate
    sequence_scale = torch.empty((x.batch_size, 1), device=x.values.device, dtype=x.values.dtype).bernoulli_(
        keep_probability
    )
    sequence_scale.div_(keep_probability)
    return torch.repeat_interleave(sequence_scale, x.lengths.to(torch.int64), dim=0)


def _subset_batched_rope(rope: Tensor | None, keep_indices: Tensor | None, full_batch_size: int) -> Tensor | None:
    if rope is None or keep_indices is None:
        return rope
    if rope.ndim == 5 and rope.shape[1] == full_batch_size:
        return rope.index_select(1, keep_indices)
    return rope


def _subset_batch(tensor: Tensor, keep_indices: Tensor | None, full_batch_size: int) -> Tensor:
    if keep_indices is None:
        return tensor
    if tensor.shape[0] != full_batch_size:
        return tensor
    return tensor.index_select(0, keep_indices)


def _subset_conditioning(tensor: Tensor, keep_indices: Tensor | None, full_batch_size: int) -> Tensor:
    if tensor.ndim == 1:
        return tensor
    return _subset_batch(tensor, keep_indices, full_batch_size)


def _forward_mlp(
    mlp: NormMLP,
    x: Tensor,
    conditioning: Tensor | None,
    keep_indices: Tensor | None,
    full_batch_size: int,
) -> Tensor:
    if isinstance(mlp, AdaNormMLP):
        if conditioning is None:
            raise ValueError("conditioning is required when transformer conditioning_size is set")
        conditioning = _subset_conditioning(conditioning, keep_indices, full_batch_size)
        return mlp(x, conditioning=conditioning)
    if conditioning is not None:
        raise ValueError("conditioning is not supported unless transformer conditioning_size is set")
    return mlp(x)


def _forward_mlp_with_intermediates(
    mlp: NormMLP,
    x: Tensor,
    conditioning: Tensor | None,
    keep_indices: Tensor | None,
    full_batch_size: int,
) -> _MLPIntermediates:
    if isinstance(mlp, AdaNormMLP):
        if conditioning is None:
            raise ValueError("conditioning is required when transformer conditioning_size is set")
        conditioning = _subset_conditioning(conditioning, keep_indices, full_batch_size)
        return mlp._forward_with_intermediates(x, conditioning=conditioning)
    if conditioning is not None:
        raise ValueError("conditioning is not supported unless transformer conditioning_size is set")
    if isinstance(mlp, MoE):
        raise ValueError("MoE does not support dense MLP traces")
    return mlp._forward_with_intermediates(x)


def _make_mlp(
    hidden_size: int,
    ffn_hidden_size: int,
    *,
    bias: bool,
    activation: str,
    norm_type: NormType,
    eps: float,
    dropout: float,
    limit: float | None,
    extra_bias: float | None,
    quantization_config: Any | None,
    conditioning_size: int | None,
    adaln_gate_init: float,
    glu_max_autotune_gemm: bool,
    device: torch.device | None,
    dtype: torch.dtype | None,
    num_global_tokens: int = 0,
    moe_experts: int | None = None,
    moe_routing: Routing = "expert",
    moe_top_k: int = 1,
    residual_depth: int | None = None,
) -> NormMLP:
    if moe_experts is not None and (conditioning_size is not None or glu_max_autotune_gemm):
        raise ValueError("MoE does not support conditioning or glu_max_autotune_gemm")
    if conditioning_size is not None:
        return AdaNormMLP(
            hidden_size=hidden_size,
            ffn_hidden_size=ffn_hidden_size,
            bias=bias,
            activation=activation,
            norm_type=norm_type,
            eps=eps,
            dropout=dropout,
            limit=limit,
            extra_bias=extra_bias,
            quantization_config=quantization_config,
            conditioning_size=conditioning_size,
            adaln_gate_init=adaln_gate_init,
            glu_max_autotune_gemm=glu_max_autotune_gemm,
            device=device,
            dtype=dtype,
        )
    factory = (
        NormMLP
        if moe_experts is None
        else partial(MoE, experts=moe_experts, routing=moe_routing, top_k=moe_top_k, residual_depth=residual_depth)
    )
    return factory(
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden_size,
        bias=bias,
        activation=activation,
        norm_type=norm_type,
        eps=eps,
        dropout=dropout,
        limit=limit,
        extra_bias=extra_bias,
        quantization_config=quantization_config,
        glu_max_autotune_gemm=glu_max_autotune_gemm,
        num_global_tokens=num_global_tokens,
        device=device,
        dtype=dtype,
    )


@torch.no_grad()
def _zero_linear(module: nn.Linear) -> None:
    nn.init.zeros_(module.weight)
    zero_bias_if_present(module)


@torch.no_grad()
def _zero_residual_outputs(*modules: nn.Linear) -> None:
    for module in modules:
        _zero_linear(module)


@torch.no_grad()
def _zero_mlp_residual_output(mlp: NormMLP) -> None:
    if isinstance(mlp, AdaNormMLP):
        return
    _zero_linear(mlp.fc2)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_attention_heads: int,
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        attention_bias: bool = True,
        mlp_bias: bool = True,
        activation: str = "gelu",
        drop_path_rate: float = 0.0,
        eps: float = 1e-5,
        layer_scale: float | None = None,
        glu_limit: float | None = None,
        glu_extra_bias: float | None = None,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
        conditioning_size: int | None = None,
        adaln_gate_init: float = 0.0,
        glu_max_autotune_gemm: bool = False,
        num_global_tokens: int = 0,
        specialize_global_token_norms: bool = False,
        specialize_global_token_qkv: bool = False,
        token_specialized_attention_compile_mode: TokenSpecializedAttentionCompileMode = "auto",
        token_specialized_attention_static_batch_sizes: tuple[int, ...] | None = None,
        residual_depth: int | None = None,
        moe_experts: int | None = None,
        moe_routing: Routing = "expert",
        moe_top_k: int = 1,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if specialize_global_token_norms and conditioning_size is not None:
            raise ValueError("global-token normalization specialization is incompatible with conditioned MLPs")
        self.drop_path_rate = drop_path_rate
        self.self_attention = SelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            hidden_dropout=hidden_dropout,
            attention_dropout=attention_dropout,
            bias=attention_bias,
            norm_type=norm_type,
            eps=eps,
            qkv_quantization_config=None,
            out_quantization_config=None,
            qk_normalization=qk_normalization,
            num_global_tokens=num_global_tokens,
            specialize_norms=specialize_global_token_norms,
            specialize_qkv=specialize_global_token_qkv,
            token_specialized_attention_compile_mode=token_specialized_attention_compile_mode,
            token_specialized_attention_static_batch_sizes=token_specialized_attention_static_batch_sizes,
            **factory_kwargs,
        )
        self.mlp = _make_mlp(
            moe_experts=moe_experts,
            moe_routing=moe_routing,
            moe_top_k=moe_top_k,
            residual_depth=residual_depth,
            hidden_size=hidden_size,
            ffn_hidden_size=ffn_hidden_size,
            bias=mlp_bias,
            activation=activation,
            norm_type=norm_type,
            eps=eps,
            dropout=hidden_dropout,
            limit=glu_limit,
            extra_bias=glu_extra_bias,
            quantization_config=None,
            conditioning_size=conditioning_size,
            adaln_gate_init=adaln_gate_init,
            glu_max_autotune_gemm=glu_max_autotune_gemm,
            num_global_tokens=num_global_tokens if specialize_global_token_norms else 0,
            device=device,
            dtype=dtype,
        )
        self.layer_scale_attn = (
            LayerScale(
                hidden_size,
                layer_scale,
                inplace=True,
                num_global_tokens=num_global_tokens if specialize_global_token_norms else 0,
                **factory_kwargs,
            )
            if layer_scale is not None
            else nn.Identity()
        )
        self.layer_scale_mlp = (
            LayerScale(
                hidden_size,
                layer_scale,
                inplace=True,
                num_global_tokens=num_global_tokens if specialize_global_token_norms else 0,
                **factory_kwargs,
            )
            if layer_scale is not None
            else nn.Identity()
        )
        if residual_depth is None:
            _zero_residual_outputs(self.self_attention.out_proj)
            _zero_mlp_residual_output(self.mlp)
        else:
            if residual_depth < 1:
                raise ValueError("residual_depth must be positive")
            # Reuse the original truncated normal draws before quantization.
            with torch.no_grad():
                scale = (2 * residual_depth) ** -0.5
                self.self_attention.out_proj.weight.mul_(scale)
                if not isinstance(self.mlp, MoE):
                    self.mlp.fc2.weight.mul_(scale)
        self.apply_quantization(mlp_quantization_config, qkv_quantization_config, attn_quantization_config)

    def apply_quantization(
        self,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
    ) -> None:
        if mlp_quantization_config is not None:
            if isinstance(self.mlp, MoE):
                raise ValueError("MoE does not support MLP quantization")
            self.mlp.apply_quantization(mlp_quantization_config)
        if qkv_quantization_config is not None or attn_quantization_config is not None:
            self.self_attention.apply_quantization(qkv_quantization_config, attn_quantization_config)

    def forward(
        self,
        x: Tensor,
        rope: Tensor | IndexedRotations | None = None,
        conditioning: Tensor | None = None,
        residual_gain: float | Tensor = 1.0,
        _iteration_params: nn.ParameterDict | None = None,
    ) -> Tensor:
        if isinstance(residual_gain, Tensor) and residual_gain.ndim != 0:
            raise ValueError("residual_gain must be a scalar")
        # Resolve pass weights after sharding hooks have materialized this block.
        block = self if _iteration_params is None else _pass_block(self, _iteration_params)
        return block._mlp_residual(block._attention_residual(x, rope, residual_gain), conditioning, residual_gain)

    def _attention_residual(
        self, x: Tensor, rope: Tensor | IndexedRotations | None, gain: float | Tensor = 1.0
    ) -> Tensor:
        batch_size = x.shape[0]
        keep_indices = _sample_rows(x, self.drop_path_rate, self.training)
        shortcut, x_residual, inverse = _split_branch(x, keep_indices)
        if isinstance(rope, IndexedRotations):
            rope_residual = IndexedRotations(
                rope.grid, _subset_batch(rope.indices, keep_indices, batch_size), rope.fuse_qk
            )
        else:
            rope_residual = _subset_batched_rope(rope, keep_indices, batch_size)
        o = self.self_attention(x_residual, rope=rope_residual)
        return _merge_branch(
            shortcut,
            o if isinstance(gain, float) and gain == 1.0 else o * gain,
            keep_indices,
            inverse,
            self.layer_scale_attn,
        )

    def _mlp_residual(self, x: Tensor, conditioning: Tensor | None, gain: float | Tensor = 1.0) -> Tensor:
        ids = _sample_rows(x, self.drop_path_rate, self.training)
        if (
            ids is not None
            and x.dtype == torch.float32
            and x.ndim == 3
            and conditioning is None
            and type(self.mlp) is NormMLP
            and not torch.compiler.is_compiling()
            and self.mlp._can_fuse_gemm(x)
        ):
            # Compile the gather with the MLP so normalization can read selected rows directly.
            shortcut, o, inverse = stochastic_depth.selected_mlp(self.mlp, x, ids)
        else:
            shortcut, selected, inverse = _split_branch(x, ids)
            o = _forward_mlp(self.mlp, selected, conditioning, ids, x.shape[0])
        return _merge_branch(
            shortcut, o if isinstance(gain, float) and gain == 1.0 else o * gain, ids, inverse, self.layer_scale_mlp
        )

    def forward_packed(
        self,
        x: PackedSequence,
        rope: Tensor | None = None,
        *,
        backend: PackedAttentionBackend = "auto",
    ) -> PackedSequence:
        """Apply an encoder block to flat packed values with sequence-level drop path."""
        if isinstance(self.mlp, AdaNormMLP):
            raise RuntimeError("packed transformer execution does not support conditioned MLPs")
        if isinstance(self.mlp, MoE):
            raise RuntimeError("packed execution does not support MoE")
        if self.mlp.visual_norm is not None:
            raise RuntimeError("packed transformer execution does not support token specialization")
        if self.mlp.quantization_config is not None:
            raise RuntimeError("packed transformer execution does not support quantized MLP projections")

        attention = self.self_attention.forward_packed(x, rope=rope, backend=backend).values
        attention = self.layer_scale_attn(attention)
        values = x.values + attention * _packed_drop_path_scale(x, self.drop_path_rate, self.training)

        mlp_output = self.mlp._forward_with_intermediates(values).output
        mlp_output = self.layer_scale_mlp(mlp_output)
        values = values + mlp_output * _packed_drop_path_scale(x, self.drop_path_rate, self.training)
        return x.with_values(values)

    if TYPE_CHECKING:

        def __call__(
            self,
            x: Tensor,
            rope: Tensor | IndexedRotations | None = None,
            conditioning: Tensor | None = None,
            residual_gain: float | Tensor = 1.0,
            _iteration_params: nn.ParameterDict | None = None,
        ) -> Tensor:
            return self.forward(x, rope, conditioning, residual_gain, _iteration_params)


def _validate_pass_module(module: nn.Module) -> None:
    if "_orig_mod" in module._modules or "forward" in vars(module):
        raise RuntimeError(
            "Separate iteration norms require the original module hierarchy and forward methods. "
            "Compile the whole encoder with torch.compile(model) or in-place model.compile()."
        )


def _pass_block(block: TransformerEncoderLayer, group: nn.ParameterDict) -> TransformerEncoderLayer:
    """Give one call private module registries while sharing the underlying tensors."""
    # FSDP2 subclasses override __new__ and cannot be copied with copy.copy.
    _validate_pass_module(block)
    view = object.__new__(type(block))
    view.__dict__ = vars(block).copy()
    view.__dict__.pop("_compiled_call_impl", None)
    view._modules = block._modules.copy()
    view._parameters = block._parameters.copy()
    copies: dict[str, nn.Module] = {"": view}
    for key, parameter in group.items():
        path = ""
        for child in key.split("__")[:-1]:
            parent = copies[path]
            path += "." + child
            if path not in copies:
                source = parent.get_submodule(child)
                _validate_pass_module(source)
                node = object.__new__(type(source))
                node.__dict__ = vars(source).copy()
                node.__dict__.pop("_compiled_call_impl", None)
                node._modules = node._modules.copy()
                node._parameters = node._parameters.copy()
                parent._modules[child] = node
                copies[path] = node
        name = key.split("__")[-1]
        # FSDP exposes unflattened tensors as attributes during forward.
        if name in vars(copies[path]):
            vars(copies[path])[name] = parameter
        else:
            copies[path]._parameters[name] = parameter
    return view


class TransformerDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_attention_heads: int,
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        attention_bias: bool = True,
        mlp_bias: bool = True,
        activation: str = "gelu",
        drop_path_rate: float = 0.0,
        eps: float = 1e-5,
        layer_scale: float | None = None,
        glu_limit: float | None = None,
        glu_extra_bias: float | None = None,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
        conditioning_size: int | None = None,
        adaln_gate_init: float = 0.0,
        glu_max_autotune_gemm: bool = False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.drop_path_rate = drop_path_rate
        self.self_attention = SelfAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            hidden_dropout=hidden_dropout,
            attention_dropout=attention_dropout,
            bias=attention_bias,
            norm_type=norm_type,
            eps=eps,
            qkv_quantization_config=None,
            out_quantization_config=None,
            qk_normalization=qk_normalization,
            **factory_kwargs,
        )
        self.cross_attention = CrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            hidden_dropout=hidden_dropout,
            attention_dropout=attention_dropout,
            bias=attention_bias,
            norm_type=norm_type,
            eps=eps,
            qkv_quantization_config=None,
            out_quantization_config=None,
            qk_normalization=qk_normalization,
            **factory_kwargs,
        )
        self.mlp = _make_mlp(
            hidden_size=hidden_size,
            ffn_hidden_size=ffn_hidden_size,
            bias=mlp_bias,
            activation=activation,
            norm_type=norm_type,
            eps=eps,
            dropout=hidden_dropout,
            limit=glu_limit,
            extra_bias=glu_extra_bias,
            quantization_config=None,
            conditioning_size=conditioning_size,
            adaln_gate_init=adaln_gate_init,
            glu_max_autotune_gemm=glu_max_autotune_gemm,
            device=device,
            dtype=dtype,
        )
        self.layer_scale_attn = (
            LayerScale(hidden_size, layer_scale, inplace=True, **factory_kwargs)
            if layer_scale is not None
            else nn.Identity()
        )
        self.layer_scale_mlp = (
            LayerScale(hidden_size, layer_scale, inplace=True, **factory_kwargs)
            if layer_scale is not None
            else nn.Identity()
        )
        self.layer_scale_cross = (
            LayerScale(hidden_size, layer_scale, inplace=True, **factory_kwargs)
            if layer_scale is not None
            else nn.Identity()
        )
        _zero_residual_outputs(self.self_attention.out_proj, self.cross_attention.out_proj)
        _zero_mlp_residual_output(self.mlp)
        self.apply_quantization(mlp_quantization_config, qkv_quantization_config, attn_quantization_config)

    def apply_quantization(
        self,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
    ) -> None:
        if mlp_quantization_config is not None:
            self.mlp.apply_quantization(mlp_quantization_config)
        if qkv_quantization_config is not None or attn_quantization_config is not None:
            self.self_attention.apply_quantization(qkv_quantization_config, attn_quantization_config)
        if qkv_quantization_config is not None or attn_quantization_config is not None:
            self.cross_attention.apply_quantization(qkv_quantization_config, attn_quantization_config)

    def forward(
        self,
        x: Tensor,
        kv: Tensor,
        rope_q: Tensor | None = None,
        rope_k: Tensor | None = None,
        conditioning: Tensor | None = None,
    ) -> Tensor:
        batch_size = x.shape[0]

        x_residual, keep_indices, residual_scale = _select_residual_subset(x, self.drop_path_rate, self.training)
        rope_q_residual = _subset_batched_rope(rope_q, keep_indices, batch_size)
        o = self.layer_scale_attn(self.self_attention(x_residual, rope=rope_q_residual))
        x = _merge_residual_subset(x, o, keep_indices, residual_scale)

        x_residual, keep_indices, residual_scale = _select_residual_subset(x, self.drop_path_rate, self.training)
        kv_residual = _subset_batch(kv, keep_indices, batch_size)
        rope_q_residual = _subset_batched_rope(rope_q, keep_indices, batch_size)
        rope_k_residual = _subset_batched_rope(rope_k, keep_indices, batch_size)
        o = self.layer_scale_cross(
            self.cross_attention(x_residual, kv_residual, rope_q=rope_q_residual, rope_k=rope_k_residual)
        )
        x = _merge_residual_subset(x, o, keep_indices, residual_scale)

        x_residual, keep_indices, residual_scale = _select_residual_subset(x, self.drop_path_rate, self.training)
        o = self.layer_scale_mlp(_forward_mlp(self.mlp, x_residual, conditioning, keep_indices, batch_size))
        x = _merge_residual_subset(x, o, keep_indices, residual_scale)
        return x

    if TYPE_CHECKING:

        def __call__(
            self,
            x: Tensor,
            kv: Tensor,
            rope_q: Tensor | None = None,
            rope_k: Tensor | None = None,
            conditioning: Tensor | None = None,
        ) -> Tensor:
            return self.forward(x, kv, rope_q, rope_k, conditioning)


class CrossAttentionTransformer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        num_attention_heads: int,
        hidden_dropout: float = 0.1,
        attention_dropout: float = 0.1,
        attention_bias: bool = True,
        mlp_bias: bool = True,
        activation: str = "gelu",
        drop_path_rate: float = 0.0,
        eps: float = 1e-5,
        layer_scale: float | None = None,
        glu_limit: float | None = None,
        glu_extra_bias: float | None = None,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        qk_normalization: bool = False,
        conditioning_size: int | None = None,
        adaln_gate_init: float = 0.0,
        glu_max_autotune_gemm: bool = False,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.drop_path_rate = drop_path_rate
        self.cross_attention = CrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            hidden_dropout=hidden_dropout,
            attention_dropout=attention_dropout,
            bias=attention_bias,
            norm_type=norm_type,
            eps=eps,
            qkv_quantization_config=None,
            out_quantization_config=None,
            qk_normalization=qk_normalization,
            **factory_kwargs,
        )
        self.mlp = _make_mlp(
            hidden_size=hidden_size,
            ffn_hidden_size=ffn_hidden_size,
            bias=mlp_bias,
            activation=activation,
            norm_type=norm_type,
            eps=eps,
            dropout=hidden_dropout,
            limit=glu_limit,
            extra_bias=glu_extra_bias,
            quantization_config=None,
            conditioning_size=conditioning_size,
            adaln_gate_init=adaln_gate_init,
            glu_max_autotune_gemm=glu_max_autotune_gemm,
            device=device,
            dtype=dtype,
        )
        self.layer_scale_cross = (
            LayerScale(hidden_size, layer_scale, inplace=True, **factory_kwargs)
            if layer_scale is not None
            else nn.Identity()
        )
        self.layer_scale_mlp = (
            LayerScale(hidden_size, layer_scale, inplace=True, **factory_kwargs)
            if layer_scale is not None
            else nn.Identity()
        )
        _zero_residual_outputs(self.cross_attention.out_proj)
        _zero_mlp_residual_output(self.mlp)
        self.apply_quantization(mlp_quantization_config, qkv_quantization_config, attn_quantization_config)

    def apply_quantization(
        self,
        mlp_quantization_config: Any | None = None,
        qkv_quantization_config: Any | None = None,
        attn_quantization_config: Any | None = None,
    ) -> None:
        if mlp_quantization_config is not None:
            self.mlp.apply_quantization(mlp_quantization_config)
        if qkv_quantization_config is not None or attn_quantization_config is not None:
            self.cross_attention.apply_quantization(qkv_quantization_config, attn_quantization_config)

    def forward(
        self,
        x: Tensor,
        kv: Tensor,
        rope_q: Tensor | None = None,
        rope_k: Tensor | None = None,
        conditioning: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        batch_size = x.shape[0]

        x_residual, keep_indices, residual_scale = _select_residual_subset(x, self.drop_path_rate, self.training)
        kv_residual = _subset_batch(kv, keep_indices, batch_size)
        attn_mask_residual = _subset_batch(attn_mask, keep_indices, batch_size) if attn_mask is not None else None
        rope_q_residual = _subset_batched_rope(rope_q, keep_indices, batch_size)
        rope_k_residual = _subset_batched_rope(rope_k, keep_indices, batch_size)
        o = self.layer_scale_cross(
            self.cross_attention(
                x_residual,
                kv_residual,
                attn_mask=attn_mask_residual,
                rope_q=rope_q_residual,
                rope_k=rope_k_residual,
            )
        )
        x = _merge_residual_subset(x, o, keep_indices, residual_scale)

        x_residual, keep_indices, residual_scale = _select_residual_subset(x, self.drop_path_rate, self.training)
        o = self.layer_scale_mlp(_forward_mlp(self.mlp, x_residual, conditioning, keep_indices, batch_size))
        x = _merge_residual_subset(x, o, keep_indices, residual_scale)
        return x

    if TYPE_CHECKING:

        def __call__(
            self,
            x: Tensor,
            kv: Tensor,
            rope_q: Tensor | None = None,
            rope_k: Tensor | None = None,
            conditioning: Tensor | None = None,
            attn_mask: Tensor | None = None,
        ) -> Tensor:
            return self.forward(x, kv, rope_q, rope_k, conditioning, attn_mask)
