from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .helpers import get_activation
from .initialization import init_linear, zero_bias_if_present
from .norm import NormType, apply_norm, get_norm_bias, is_layer_norm, make_norm, reshape_modulation
from .quantization import linear_forward, qat_linear, quantize_linears


_HAS_TRITON = torch.version.cuda is not None and find_spec("triton") is not None
VALID_ADALN_GATE_INITS = (0.0, 1.0)
MIN_GLU_AUTOTUNE_HIDDEN_SIZE = 512


@dataclass(frozen=True)
class _MLPIntermediates:
    normalized_input: Tensor
    fc1_output: Tensor
    linear_branch: Tensor | None
    gate_branch: Tensor | None
    activation_output: Tensor
    hidden: Tensor
    output: Tensor


def validate_adaln_gate_init(adaln_gate_init: float) -> None:
    if adaln_gate_init not in VALID_ADALN_GATE_INITS:
        raise ValueError(f"adaln_gate_init must be one of {VALID_ADALN_GATE_INITS}, got {adaln_gate_init}")


@torch.compile(fullgraph=True)
def norm_linear(
    # fmt: off
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    norm_weight: Tensor,
    norm_bias: Tensor | None,
    use_layer_norm: bool,
    eps: float,
    dropout: float,
    training: bool,
    linear_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    x = apply_norm(x, norm_weight, norm_bias, eps, use_layer_norm=use_layer_norm)
    x = F.dropout(x, p=dropout, training=training)
    return linear_forward(x, weight, bias, linear_module)


class NormLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        eps: float = 1e-5,
        dropout: float = 0.0,
        quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.norm = make_norm(in_features, norm_type, eps=eps, **factory_kwargs)
        self._use_layer_norm = is_layer_norm(norm_type)
        self.linear = nn.Linear(in_features, out_features, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.quantization_config = quantization_config
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_linear(self.linear)
        self.apply_quantization(self.quantization_config)

    def apply_quantization(self, quantization_config: Any | None) -> None:
        """Apply quantization to the linear layer using torchao."""
        if quantization_config is None:
            return
        self.quantization_config = quantization_config
        quantize_linears(self, ("linear",), quantization_config)

    def forward(self, x: Tensor) -> Tensor:
        return norm_linear(
            x,
            self.linear.weight,
            self.linear.bias,
            self.norm.weight,
            get_norm_bias(self.norm),
            self._use_layer_norm,
            self.norm.eps or 1e-5,
            self.dropout.p,
            self.training,
            qat_linear(self.linear),
        )

    if TYPE_CHECKING:

        def __call__(self, x: Tensor) -> Tensor:
            return self.forward(x)


@torch.compile(
    fullgraph=True,
    dynamic=True,
    options={
        "layout_optimization": True,
        "epilogue_fusion": True,
        "aggressive_fusion": True,
    },
)
def norm_mlp(
    # fmt: off
    x: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor | None,
    fc2_weight: Tensor,
    fc2_bias: Tensor | None,
    norm_weight: Tensor | None,
    norm_bias: Tensor | None,
    use_layer_norm: bool,
    activation: Callable[[Tensor], Tensor],
    eps: float,
    dropout: float,
    training: bool,
    norm_scale_delta: Tensor | None = None,
    norm_shift: Tensor | None = None,
    output_gate: Tensor | None = None,
    fc1_module: nn.Linear | None = None,
    fc2_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    if norm_weight is not None:
        x = apply_norm(
            x,
            norm_weight,
            norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
            scale_delta=norm_scale_delta,
            shift=norm_shift,
        )
    x = linear_forward(x, fc1_weight, fc1_bias, fc1_module)
    x = activation(x)
    x = F.dropout(x, p=dropout, training=training)
    x = linear_forward(x, fc2_weight, fc2_bias, fc2_module)
    x = F.dropout(x, p=dropout, training=training, inplace=True)
    if output_gate is not None:
        x = x * output_gate
    return x


@torch.compile(
    fullgraph=True,
    dynamic=True,
    options={
        "layout_optimization": True,
        "epilogue_fusion": True,
        "aggressive_fusion": True,
    },
)
def norm_mlp_glu(
    # fmt: off
    x: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor | None,
    fc2_weight: Tensor,
    fc2_bias: Tensor | None,
    norm_weight: Tensor | None,
    norm_bias: Tensor | None,
    use_layer_norm: bool,
    activation: Callable[[Tensor], Tensor],
    eps: float,
    dropout: float,
    training: bool,
    limit: float | None = None,
    extra_bias: float | None = None,
    norm_scale_delta: Tensor | None = None,
    norm_shift: Tensor | None = None,
    output_gate: Tensor | None = None,
    fc1_module: nn.Linear | None = None,
    fc2_module: nn.Linear | None = None,
    fuse_swiglu: bool = False,
    # fmt: on
) -> Tensor:
    if norm_weight is not None:
        x = apply_norm(
            x,
            norm_weight,
            norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
            scale_delta=norm_scale_delta,
            shift=norm_shift,
        )

    # FC1 - GLU
    x = linear_forward(x, fc1_weight, fc1_bias, fc1_module)
    if (
        fuse_swiglu
        and _HAS_TRITON
        and training
        and activation is F.silu
        and 0 < dropout < 1
        and limit is None
        and extra_bias is None
        and x.is_cuda
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.is_contiguous()
        and 0 < x.numel() < 2**31
        and not torch.compiler.is_exporting()
    ):
        from .swiglu_dropout import SwiGLUDropout

        x = SwiGLUDropout.apply(x, dropout)
    else:
        x_linear, x_glu = x.chunk(2, dim=-1)
        if limit is not None:
            x_linear = x_linear.clamp(min=-limit, max=limit)
            x_glu = x_glu.clamp(min=None, max=limit)
        if extra_bias is not None:
            x_linear = x_linear + extra_bias
        x = activation(x_glu) * x_linear
        x = F.dropout(x, p=dropout, training=training)

    # FC2
    x = linear_forward(x, fc2_weight, fc2_bias, fc2_module)
    x = F.dropout(x, p=dropout, training=training, inplace=True)
    if output_gate is not None:
        x = x * output_gate
    return x


@torch.compile(
    fullgraph=True,
    dynamic=False,
    options={
        "layout_optimization": True,
        "epilogue_fusion": True,
        "aggressive_fusion": True,
        "max_autotune_gemm": True,
    },
)
def norm_mlp_glu_max_autotune_gemm(
    # Keep this signature and body separate from norm_mlp_glu so each compiled path has its own Dynamo cache.
    # fmt: off
    x: Tensor,
    fc1_weight: Tensor,
    fc1_bias: Tensor | None,
    fc2_weight: Tensor,
    fc2_bias: Tensor | None,
    norm_weight: Tensor | None,
    norm_bias: Tensor | None,
    use_layer_norm: bool,
    activation: Callable[[Tensor], Tensor],
    eps: float,
    dropout: float,
    training: bool,
    limit: float | None = None,
    extra_bias: float | None = None,
    norm_scale_delta: Tensor | None = None,
    norm_shift: Tensor | None = None,
    output_gate: Tensor | None = None,
    fc1_module: nn.Linear | None = None,
    fc2_module: nn.Linear | None = None,
    # fmt: on
) -> Tensor:
    if norm_weight is not None:
        x = apply_norm(
            x,
            norm_weight,
            norm_bias,
            eps,
            use_layer_norm=use_layer_norm,
            scale_delta=norm_scale_delta,
            shift=norm_shift,
        )

    # FC1 - GLU
    x = linear_forward(x, fc1_weight, fc1_bias, fc1_module)
    x_linear, x_glu = x.chunk(2, dim=-1)
    if limit is not None:
        x_linear = x_linear.clamp(min=-limit, max=limit)
        x_glu = x_glu.clamp(min=None, max=limit)
    if extra_bias is not None:
        x_linear = x_linear + extra_bias
    x = activation(x_glu) * x_linear
    x = F.dropout(x, p=dropout, training=training)

    # FC2
    x = linear_forward(x, fc2_weight, fc2_bias, fc2_module)
    x = F.dropout(x, p=dropout, training=training, inplace=True)
    if output_gate is not None:
        x = x * output_gate
    return x


class NormMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        bias: bool = True,
        activation: str = "gelu",
        eps: float = 1e-5,
        dropout: float = 0.1,
        limit: float | None = None,
        extra_bias: float | None = None,
        quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        glu_max_autotune_gemm: bool = False,
        num_global_tokens: int = 0,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if num_global_tokens < 0:
            raise ValueError(f"num_global_tokens must be non-negative, got {num_global_tokens}")
        self.num_global_tokens = num_global_tokens
        self.norm = make_norm(hidden_size, norm_type, eps=eps, **factory_kwargs)
        self.visual_norm = deepcopy(self.norm) if num_global_tokens > 0 else None
        self._use_layer_norm = is_layer_norm(norm_type)
        if activation.endswith("glu"):
            self._is_glu = True
            self.fc1 = nn.Linear(hidden_size, 2 * ffn_hidden_size, bias=bias, **factory_kwargs)
        else:
            self._is_glu = False
            self.fc1 = nn.Linear(hidden_size, ffn_hidden_size, bias=bias, **factory_kwargs)
        if glu_max_autotune_gemm and not self._is_glu:
            raise ValueError("glu_max_autotune_gemm requires a GLU activation")
        self.fc2 = nn.Linear(ffn_hidden_size, hidden_size, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.activation = get_activation(activation)
        self.limit = limit
        self.extra_bias = extra_bias
        self.glu_max_autotune_gemm = glu_max_autotune_gemm
        self.quantization_config = quantization_config
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init_linear(self.fc1)
        init_linear(self.fc2)

        # Apply quantization after weight initialization
        self.apply_quantization(self.quantization_config)

    def apply_quantization(self, quantization_config: Any | None) -> None:
        """Apply quantization to both linear layers using torchao."""
        if quantization_config is None:
            return
        self.quantization_config = quantization_config
        if self.glu_max_autotune_gemm:
            raise ValueError("glu_max_autotune_gemm is not supported with quantization")
        quantize_linears(self, ("fc1", "fc2"), quantization_config)

    def _normalize_input(
        self,
        x: Tensor,
        norm_scale_delta: Tensor | None,
        norm_shift: Tensor | None,
    ) -> Tensor:
        if self.visual_norm is None:
            return apply_norm(
                x,
                self.norm.weight,
                get_norm_bias(self.norm),
                self.norm.eps or 1e-5,
                use_layer_norm=self._use_layer_norm,
                scale_delta=norm_scale_delta,
                shift=norm_shift,
            )
        if norm_scale_delta is not None or norm_shift is not None:
            raise ValueError("token-specialized normalization does not support adaptive norm modulation")
        global_features = apply_norm(
            x[:, : self.num_global_tokens],
            self.norm.weight,
            get_norm_bias(self.norm),
            self.norm.eps or 1e-5,
            use_layer_norm=self._use_layer_norm,
        )
        visual_features = apply_norm(
            x[:, self.num_global_tokens :],
            self.visual_norm.weight,
            get_norm_bias(self.visual_norm),
            self.visual_norm.eps or 1e-5,
            use_layer_norm=self._use_layer_norm,
        )
        return torch.cat((global_features, visual_features), dim=1)

    def _forward_with_intermediates(
        self,
        x: Tensor,
        *,
        norm_scale_delta: Tensor | None = None,
        norm_shift: Tensor | None = None,
        output_gate: Tensor | None = None,
    ) -> _MLPIntermediates:
        """Run the eager MLP path and return graph-connected intermediates."""
        normalized_input = self._normalize_input(x, norm_scale_delta, norm_shift)
        fc1_output: Tensor = self.fc1(normalized_input)
        linear_branch: Tensor | None = None
        gate_branch: Tensor | None = None
        if self._is_glu:
            linear_branch, gate_branch = fc1_output.chunk(2, dim=-1)
            if self.limit is not None:
                linear_branch = linear_branch.clamp(min=-self.limit, max=self.limit)
                gate_branch = gate_branch.clamp(min=None, max=self.limit)
            if self.extra_bias is not None:
                linear_branch = linear_branch + self.extra_bias
            activation_output = self.activation(gate_branch)
            hidden = activation_output * linear_branch
        else:
            activation_output = self.activation(fc1_output)
            hidden = activation_output
        hidden = F.dropout(hidden, p=self.dropout.p, training=self.training)
        output = self.fc2(hidden)
        output = F.dropout(output, p=self.dropout.p, training=self.training, inplace=True)
        if output_gate is not None:
            output = output * output_gate
        return _MLPIntermediates(
            normalized_input=normalized_input,
            fc1_output=fc1_output,
            linear_branch=linear_branch,
            gate_branch=gate_branch,
            activation_output=activation_output,
            hidden=hidden,
            output=output,
        )

    def _can_fuse_gemm(self, x: Tensor) -> bool:
        if not (
            _HAS_TRITON
            and self.training
            and self._is_glu
            and self.activation is F.silu
            and x.is_cuda
            and not torch.compiler.is_exporting()
            and not self.glu_max_autotune_gemm
            and self.quantization_config is None
            and self.limit is None
            and self.extra_bias is None
            and 0 <= self.dropout.p < 1
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.dtype in (torch.float32, torch.bfloat16)
            and x.ndim in (2, 3)
            and torch.cuda.get_device_capability(x.device)[0] >= 8
        ):
            return False
        hidden, width = self.fc1.in_features, self.fc2.in_features
        # The kernels mask rows only. All reduction and output tiles must fit exactly.
        if not (hidden > 0 and width > 0 and hidden % 64 == 0 and width % 64 == 0 and x.shape[-1] == hidden):
            return False
        rows = x.numel() // hidden
        return (
            0 < rows * max(2 * width, hidden) < 2**31
            and 2 * width * hidden < 2**31
            and self.fc1.weight.shape == (2 * width, hidden)
            and self.fc2.weight.shape == (hidden, width)
            and (self.fc1.bias is None or self.fc1.bias.shape == (2 * width,))
            and (self.fc2.bias is None or self.fc2.bias.shape == (hidden,))
            and all(
                t is None or (t.is_contiguous() and t.device == x.device and t.dtype in (torch.float32, torch.bfloat16))
                for t in (self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias)
            )
        )

    def forward(
        self,
        x: Tensor,
        *,
        norm_scale_delta: Tensor | None = None,
        norm_shift: Tensor | None = None,
        output_gate: Tensor | None = None,
    ) -> Tensor:
        if norm_scale_delta is None and norm_shift is None and output_gate is None and self._can_fuse_gemm(x):
            from .swiglu_gemm import compiled_gemm

            return compiled_gemm(self, x)

        # Include both prefix and visual normalization in the same graph as the projections.
        if (
            self.visual_norm is not None
            and x.is_cuda
            and self.quantization_config is None
            and not self.glu_max_autotune_gemm
            and norm_scale_delta is None
            and norm_shift is None
        ):
            if torch.compiler.is_compiling():
                return self._forward_impl(x, None, None, output_gate, True)
            return _compiled_specialized_mlp(self, x, None, None, output_gate, True)
        return self._forward_impl(x, norm_scale_delta, norm_shift, output_gate)

    def _forward_impl(
        self,
        x: Tensor,
        norm_scale_delta: Tensor | None,
        norm_shift: Tensor | None,
        output_gate: Tensor | None,
        fuse_swiglu: bool = False,
    ) -> Tensor:
        norm_weight: Tensor | None = self.norm.weight
        norm_bias: Tensor | None = get_norm_bias(self.norm)
        if self.visual_norm is not None:
            x = self._normalize_input(x, norm_scale_delta, norm_shift)
            norm_weight = None
            norm_bias = None
            norm_scale_delta = None
            norm_shift = None
        if self._is_glu:
            glu_forward = norm_mlp_glu
            if (
                self.glu_max_autotune_gemm
                and x.device.type == "cuda"
                and self.fc1.in_features >= MIN_GLU_AUTOTUNE_HIDDEN_SIZE
            ):
                glu_forward = norm_mlp_glu_max_autotune_gemm
            return glu_forward(
                # fmt: off
                x,
                self.fc1.weight,
                self.fc1.bias,
                self.fc2.weight,
                self.fc2.bias,
                norm_weight,
                norm_bias,
                self._use_layer_norm,
                self.activation,
                self.norm.eps or 1e-5,
                self.dropout.p,
                self.training,
                self.limit,
                self.extra_bias,
                norm_scale_delta,
                norm_shift,
                output_gate,
                qat_linear(self.fc1),
                qat_linear(self.fc2),
                **({"fuse_swiglu": True} if fuse_swiglu else {}),
                # fmt: on
            )
        else:
            return norm_mlp(
                # fmt: off
                x,
                self.fc1.weight,
                self.fc1.bias,
                self.fc2.weight,
                self.fc2.bias,
                norm_weight,
                norm_bias,
                self._use_layer_norm,
                self.activation,
                self.norm.eps or 1e-5,
                self.dropout.p,
                self.training,
                norm_scale_delta,
                norm_shift,
                output_gate,
                qat_linear(self.fc1),
                qat_linear(self.fc2),
                # fmt: on
            )

    if TYPE_CHECKING:

        def __call__(
            self,
            x: Tensor,
            *,
            norm_scale_delta: Tensor | None = None,
            norm_shift: Tensor | None = None,
            output_gate: Tensor | None = None,
        ) -> Tensor:
            return self.forward(x, norm_scale_delta=norm_scale_delta, norm_shift=norm_shift, output_gate=output_gate)


_compiled_specialized_mlp = torch.compile(NormMLP._forward_impl, fullgraph=True, dynamic=True)


class AdaNormMLP(NormMLP):
    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        bias: bool = True,
        activation: str = "gelu",
        eps: float = 1e-5,
        dropout: float = 0.1,
        limit: float | None = None,
        extra_bias: float | None = None,
        quantization_config: Any | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        norm_type: NormType = "rmsnorm",
        conditioning_size: int | None = None,
        adaln_gate_init: float = 0.0,
        glu_max_autotune_gemm: bool = False,
    ):
        super().__init__(
            hidden_size=hidden_size,
            ffn_hidden_size=ffn_hidden_size,
            bias=bias,
            activation=activation,
            eps=eps,
            dropout=dropout,
            limit=limit,
            extra_bias=extra_bias,
            quantization_config=quantization_config,
            device=device,
            dtype=dtype,
            norm_type=norm_type,
            glu_max_autotune_gemm=glu_max_autotune_gemm,
        )
        validate_adaln_gate_init(adaln_gate_init)
        factory_kwargs = {"device": device, "dtype": dtype}
        self.conditioning_size = hidden_size if conditioning_size is None else conditioning_size
        self.adaln_gate_init = adaln_gate_init
        self.conditioning_activation = nn.SiLU()
        self.modulation = nn.Linear(self.conditioning_size, 3 * hidden_size, **factory_kwargs)
        self.reset_modulation_parameters()

    @torch.no_grad()
    def reset_modulation_parameters(self) -> None:
        nn.init.zeros_(self.modulation.weight)
        zero_bias_if_present(self.modulation)
        if self.modulation.bias is not None:
            hidden_size = self.fc2.out_features
            self.modulation.bias[2 * hidden_size :].fill_(self.adaln_gate_init)

    def forward(
        self,
        x: Tensor,
        *,
        conditioning: Tensor | None = None,
        norm_scale_delta: Tensor | None = None,
        norm_shift: Tensor | None = None,
        output_gate: Tensor | None = None,
    ) -> Tensor:
        if conditioning is None:
            raise ValueError("conditioning is required for AdaNormMLP")
        if norm_scale_delta is not None or norm_shift is not None or output_gate is not None:
            raise ValueError("AdaNormMLP does not accept manual modulation tensors when conditioning is provided")
        modulation = self.modulation(self.conditioning_activation(conditioning))
        adaptive_shift, adaptive_scale_delta, adaptive_output_gate = modulation.chunk(3, dim=-1)
        return super().forward(
            x,
            norm_scale_delta=reshape_modulation(adaptive_scale_delta, x),
            norm_shift=reshape_modulation(adaptive_shift, x),
            output_gate=reshape_modulation(adaptive_output_gate, x),
        )

    def _forward_with_intermediates(
        self,
        x: Tensor,
        *,
        conditioning: Tensor | None = None,
        norm_scale_delta: Tensor | None = None,
        norm_shift: Tensor | None = None,
        output_gate: Tensor | None = None,
    ) -> _MLPIntermediates:
        if conditioning is None:
            raise ValueError("conditioning is required for AdaNormMLP")
        if norm_scale_delta is not None or norm_shift is not None or output_gate is not None:
            raise ValueError("AdaNormMLP does not accept manual modulation tensors when conditioning is provided")
        modulation = self.modulation(self.conditioning_activation(conditioning))
        adaptive_shift, adaptive_scale_delta, adaptive_output_gate = modulation.chunk(3, dim=-1)
        return super()._forward_with_intermediates(
            x,
            norm_scale_delta=reshape_modulation(adaptive_scale_delta, x),
            norm_shift=reshape_modulation(adaptive_shift, x),
            output_gate=reshape_modulation(adaptive_output_gate, x),
        )

    if TYPE_CHECKING:

        def __call__(
            self,
            x: Tensor,
            *,
            conditioning: Tensor | None = None,
            norm_scale_delta: Tensor | None = None,
            norm_shift: Tensor | None = None,
            output_gate: Tensor | None = None,
        ) -> Tensor:
            return self.forward(
                x,
                conditioning=conditioning,
                norm_scale_delta=norm_scale_delta,
                norm_shift=norm_shift,
                output_gate=output_gate,
            )
