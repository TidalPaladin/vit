# ViT

Implementation of Vision Transformer (ViT) in native PyTorch, accelerated by `torch.compile`.
Supports RMSNorm, SwiGLU, Squared ReLU, optional CLS and register tokens, and several positional encodings.

Transformer residual output projections are zero-initialized by default (`attn out_proj` and `mlp fc2`) for stable deep-stack initialization.

## Installation

This library can be installed with the following command

```bash
pip install "vit @ git+https://github.com/TidalPaladin/vit.git"
```

The supported Python versions are 3.11 through 3.15. The pinned runtime uses PyTorch 2.15.0 and TorchAO 0.18.0.
NumPy stays at 2.4.6 on Python 3.11 and uses 2.5.5 on newer supported Python versions.

For benchmarking capabilities, install with the benchmarking extras:

```bash
pip install "vit[benchmarking] @ git+https://github.com/TidalPaladin/vit.git"
```

Install Captum and artifact-rendering dependencies for the explainability toolbox:

```bash
pip install "vit[explainability] @ git+https://github.com/TidalPaladin/vit.git"
```

## Usage

```python
import torch
from vit import AttentivePoolHeadConfig, ViTConfig

# Create ViT-B/14, RMSNorm + SwiGLU, no biases
config = ViTConfig(
    in_channels=3,
    patch_size=(14, 14),
    img_size=(224, 224),
    depth=12,
    hidden_size=768,
    ffn_hidden_size=3072,
    num_attention_heads=12,
    hidden_dropout=0.1,
    attention_dropout=0.1,
    activation="swiglu",  # or srelu, gelu, etc.
    patch_embed_normalization=True,  # Apply backbone norm after patch embedding
    drop_path_rate=0.1,
    num_register_tokens=16,
    pos_enc="fourier",
    layer_scale=1e-5,
    heads={
        "cls": AttentivePoolHeadConfig(out_features=10),
    },
)
model = config.instantiate()

# Forward pass for features
B, C, H, W = 1, 3, 224, 224
x = torch.randn(B, C, H, W)
features = model(x)

# Apply classification head
logits = model.heads["cls"](features.visual_tokens)  # B, 10
```

### Initialization for training from scratch

The following options change the starting weights of a new encoder. They add no checkpoint keys.
The defaults keep the original initialization. For looped checkpoints, preserve the residual scaling setting
when loading weights because it also determines the gains on later passes.

```python
from dataclasses import replace

experiment = replace(
    config,
    patch_init="orthogonal",
    residual_init="depth_scaled",
    layer_scale=0.1,
)
model = experiment.instantiate()
```

- `patch_init="standard"` uses bounded normal weights. `"orthogonal"` applies reduced QR to the flattened 2D
  or 3D patch projection and preserves its Frobenius norm. The columns are orthogonal for expansion and the rows
  are orthogonal for compression. Patch stride and masking stay unchanged.
- `residual_init="zero"` zeros the attention output and unconditioned MLP output. `"depth_scaled"` divides the
  original random output weights by `sqrt(2 * l)` in encoder block `l`, counting from one. AdaLN retains its
  configured gate. LayerScale remains an independent setting.

These options reuse the original random draws. Cross-attention and decoder output projections retain their
existing initialization. In a teacher-student setup, construct the student before copying it to the teacher.

### Global and visual token pathways

By default, CLS, register, and visual tokens share every encoder parameter. Token specialization can give the
CLS/register prefix and visual tokens separate normalization parameters, plus separate LayerScale parameters when
LayerScale is configured. Attention still connects every token. A configurable number of leading blocks can also use
separate QKV projections:

This pathway adapts the [CLS]-patch specialization proposed by
[Marouani et al. (2026)](https://arxiv.org/abs/2602.08626). This repository additionally treats register tokens as
global tokens and makes QKV specialization configurable over a chosen number of leading blocks.

```python
config = ViTConfig(
    # ... other parameters ...
    depth=12,
    num_cls_tokens=1,
    num_register_tokens=7,
    specialize_global_token_norms=True,
    specialize_global_token_qkv_blocks=4,
)
model = config.instantiate()
features = model(x)  # ViTFeatures, unchanged from the shared-path model
```

Both specialization options default to disabled. Specialized parameters are cloned from their shared counterparts at
initialization, so enabling the feature does not change the initial function before the paths receive separate updates.

On Ampere and newer NVIDIA GPUs, SwiGLU training with BF16 autocast can fuse activation and
dropout into both projections. Backward regenerates the hidden dropout mask while computing the
FC2 input gradient. The kernels use fixed tiles without GEMM autotuning. Shared and specialized
norms, optional biases and dropout rates from zero up to but excluding one are supported.
Both hidden and intermediate widths must be multiples of 64. Dropout samples can differ from
earlier implementations, including at the same training seed.

Evaluation, export, other precisions, unaligned widths, adaptive modulation, gate clipping,
extra gate bias, quantization and explicit GLU autotuning keep their existing paths.
The token-specialized CUDA MLP still compiles both norms with the projections when eligible.
See the [training measurements](benchmark_results/swiglu/production.md).

On CUDA with BF16 autocast, the standard disjoint 2D stem for RoPE or no positional encoding
uses a compiled linear projection with the existing convolution weights. In eager ViT calls, a
Boolean mask with the same positive number of visible patches per image selects patches before
projection. Ragged masks retain dense convolution and padding. The 3D stem is unchanged.

For full-graph compilation or export of masked 2D inputs, call `model(images, patch_indices=indices)`.
Supply zero-based, row-major patch IDs as an int64 tensor of shape `[batch, visible]` on the image
device. IDs must be in bounds. Output order follows the supplied IDs. Use ascending indices to
match the Boolean mask order. Pass only one of `mask` and `patch_indices`. Explicit indices avoid
the host synchronization needed to determine a Boolean mask's output length. Compass reuses
the same indices for rotations. See the [stem measurements](benchmark_results/patch_embedding/README.md).

For recurrent encoders, see [Combine looping and sparse patches](#combine-looping-and-sparse-patches).

With stochastic depth enabled, each dense encoder branch samples its own examples without replacement.
Attention selects the matching RoPE rows. On CUDA with a three-dimensional FP32 residual stream,
compiled helpers reuse an inverse row map to merge the scaled residual and accumulate input gradients.
Eligible BF16 SwiGLU MLPs compile selection with normalization. Attention keeps its existing compilation
policy. CPU, export and an outer `torch.compile` use standard PyTorch indexing. Evaluation and inactive
stochastic depth bypass sampling. See the [branch measurements](benchmark_results/stochastic_depth/README.md).

Token-specialized attention exposes four compilation policies:

| Mode | Runtime behavior |
|------|------------------|
| `auto` | Default. During gradient-enabled training, batches of at least 512 use an isolated static graph; other calls use the adapting compiled path. |
| `dynamic` | Always use a separate `dynamic=True` compiled graph. |
| `static` | Always compile concrete shapes. |
| `static_max_autotune` | Use the static path with CUDA GEMM autotuning and no CUDA graphs. CPU inputs use `static`. |

Use an allowlist when the training batches that should use static compilation are known:

```python
config = ViTConfig(
    # ... token specialization and model parameters ...
    token_specialized_attention_compile_mode="auto",
    token_specialized_attention_static_batch_sizes=(128, 256, 512),
)
```

In `auto`, the allowlist replaces the default batch-size threshold. Unlisted batches remain on the adapting path. In
`static` and `static_max_autotune`, an allowlist bounds the accepted batches and unlisted batches raise `ValueError`.
Omit the allowlist to permit any observed batch size, with one concrete graph per distinct full input shape. `dynamic`
rejects a static allowlist. Allowlist values refer to the batch reaching specialized attention. Selective stochastic
depth can reduce that batch below the model input batch, so include the resulting residual-subset sizes when it is
enabled. Non-default compilation settings require token specialization to be enabled.

The same settings can be stored in YAML:

```yaml
token_specialized_attention_compile_mode: static
token_specialized_attention_static_batch_sizes: [128, 256, 512]
```

`static_max_autotune` has a substantial one-time CUDA compile cost. Prefer `auto` unless repeated measurements on the
target workload justify another mode. See [`docs/aot-export.md`](docs/aot-export.md) for `torch.export` and
AOTInductor support for every mode.

## Quantization-Aware Training

Apply a TorchAO `QATConfig` before you create the optimizer. For example, configure an instantiated `model` for
4-bit weights and dynamic 8-bit activations:

```python
import torch
from torchao.quantization import Int8DynamicActivationIntxWeightConfig
from torchao.quantization.qat import QATConfig

qat = QATConfig(Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int4))
model.apply_quantization(mlp_quantization_config=qat)
```

The default weight group size is 32. Projection input widths must be divisible by that group size.
Use `qkv_quantization_config` or `attn_quantization_config` to apply QAT to attention projections.
Fake quantizers execute during normal forwards, attention-weight inspection, and eager explanation traces.
Packed attention and GLU GEMM autotuning do not support quantization.

## Packed Variable-Length Attention

Packed attention is an opt-in Linux NVIDIA CUDA path for BF16 or FP16 on Ampere-or-newer GPUs. It stores visual tokens
as contiguous values and CUDA `int32` cumulative sequence offsets. Dense `ViT.forward()` and `ViTFeatures` behavior is
unchanged.

For looped models, [group images by visible patch count](#combine-looping-and-sparse-patches).

Use `forward_packed` when images have the same spatial size but only a variable subset of patches is valid:

```python
images = torch.randn(8, 3, 224, 224, device="cuda", dtype=torch.bfloat16)
patch_validity = torch.rand(8, 256, device="cuda") > 0.25

packed_features = model.forward_packed(
    images,
    patch_validity,
    backend="auto",  # qualifying FlashAttention, otherwise PyTorch jagged SDPA
)

visual_values = packed_features.visual_tokens.values
dense_features, visual_validity = packed_features.to_padded()  # explicit conversion only
```

Use `encode_packed` when the caller tokenizes variable-resolution images separately. Pass a `PackedSequence` of visual
features and, for RoPE models, a `[2, total_tokens, head_dim]` sine/cosine tensor aligned with the packed values. The
method adds CLS/register prefixes to each sequence. Prefix RoPE rows use identity rotations. The path uses flat tensors
for normalization, projections, residuals, LayerScale, MLPs, dropout, and output normalization. Only Q/K/V become
jagged at the SDPA boundary.

`backend="pytorch"` selects the PyTorch jagged NestedTensor SDPA path. Its full-graph dynamic helper adapts
to changes in total tokens, batch count, and sequence lengths. `backend="flash_attention"` is explicit and raises an
installation, compatibility, or qualification error unless the installed version passed the production gate. The
default installation does not add FlashAttention. Packed execution rejects recurrence, token specialization, conditioned MLPs,
quantization, `torch.export`, 3D inputs, FP32, pre-Ampere GPUs, and explainability tracing. The path supports activation
checkpointing and sequence-level stochastic depth, including a finite zero residual scale at a drop-path rate of one.

The production gate passed on an RTX 3090 with PyTorch 2.13.0 and native BF16. Three independent runs covered all 24
surface, profile, and pass combinations. PyTorch packed SDPA had a 0.621 aggregate latency ratio and a 0.914 allocated
memory ratio against the best baseline in each case. The worst case had a 0.993 latency ratio, so no case regressed.

The latency gate adds one-twelfth of the measured packing latency to each attention result. This models one
`forward_packed` packing operation amortized across the 12 ViT-S encoder blocks while preserving the zero-pack
`encode_packed` case. Memory measurements keep only the selected method's input representation live. The artifacts are
in `benchmark_results/components/packed_attention/rtx3090-bf16-decision-3x/`.

No FlashAttention version is currently qualified or pinned. The benchmark can run an installed version as a candidate,
but the public explicit backend rejects it until that version passes the production gate.

### Memory procedure

Create a hard `PackedBatchBudget` and use `build_packed_batches` before launching the model. The budget can constrain
maximum sequence length, total tokens, and `sum(length**2)` attention work. Over-limit sequences raise an error and
are never truncated.

For training, call `calibrate_packed_batch_budget` only after the model, optimizer, precision policy, activation
checkpointing, and distributed state are initialized. Its closure receives each proposed total-token limit and must
run a disposable representative training step, including the optimizer behavior that affects peak memory. The
calibrator repeats peak-reserved-memory measurements, binary-searches the safe limit, and permits calibration-only OOM
recovery. It defaults to 85% of usable CUDA memory and keeps a minimum 15% reserve.

Store the returned model and device fingerprint with the budget. `require_fingerprint` rejects stale results.
Production training must reject over-limit batches before execution. It must not retry a partially completed step after
OOM. Monitor `average_fill` and `worst_fill` from the greedy batch builder. Recalibrate when utilization is poor.

## CUDA GLU GEMM Autotuning

Compiled GLU MLPs can opt into PyTorch Inductor GEMM autotuning when steady-state CUDA throughput is more important
than compilation time:

```python
config = ViTConfig(
    # ... other params ...
    activation="swiglu",
    glu_max_autotune_gemm=True,
)
```

The option requires a GLU activation and is not supported with MLP quantization. It applies only to CUDA inputs when
the MLP input width is at least 512. CPU inputs and smaller MLPs use the default compiled GLU path.

On an RTX 3090 with PyTorch 2.13.0, native BF16, and `B=4, S=256, D=768, FFN=3072`, the opt-in changed the measured
steady-state latency as follows:

| Pass | Default | Autotuned | Change |
|------|--------:|----------:|-------:|
| Forward | 0.413 ms | 0.331 ms | 19.9% faster |
| Backward | 0.853 ms | 0.752 ms | 11.9% faster |
| Forward + backward | 1.157 ms | 1.016 ms | 12.2% faster |

A fresh-cache forward-backward compile increased from 4.53 seconds to 21.40 seconds. Results vary by GPU, PyTorch
version, shape, and dtype, so keep the option disabled unless steady-state measurements on the target workload justify
the compile-time cost.

## Explainability

`vit.explain` traces the native 2D `ViT`, attributes selected outputs, runs causal interventions, and evaluates
explanations. The caller supplies the downstream prediction through `output_fn`; the toolbox never guesses how a
plain linear head should pool tokens.

```python
from vit.explain import LeGrad, ViTExplainer

explainer = ViTExplainer.from_head(model, "cls")
explanation = explainer.attribute(x, target=3, method=LeGrad())

print(explanation.token_attributions.shape)
print(explanation.layout.visual_validity)
```

LeGrad is the recommended class-specific ViT method and is based on
[Bousselham et al. (ICCV 2025)](https://openaccess.thecvf.com/content/ICCV2025/html/Bousselham_LeGrad_An_Explainability_Method_for_Vision_Transformers_via_Feature_Formation_ICCV_2025_paper.html).
Raw attention and attention rollout require an explicit query selector because they describe attention structure, not
a class prediction. Attribution arrays remain unnormalized; normalization and image interpolation are separate
visualization operations.

See [`docs/explainability.md`](docs/explainability.md) for methods, targets, masking, interventions, metrics,
artifacts, the experimental sparse autoencoder, and a method-by-method citation guide. Copy-ready references are in
[`docs/explainability-references.bib`](docs/explainability-references.bib). Run the synthetic example with:

```bash
uv run python examples/explain_synthetic.py
```

## Activation Checkpointing

Enable activation checkpointing to reduce memory usage during training at the cost of additional compute:

```python
config = ViTConfig(
    # ... other params ...
    activation_checkpointing=True,  # Enable gradient checkpointing
)
```

Memory savings scale with batch size and model depth:

| Depth | Hidden | Batch | Memory Savings | Latency Overhead |
|-------|--------|-------|----------------|------------------|
| 12    | 768    | 4     | 24%            | 132%             |
| 12    | 768    | 8     | 49%            | 114%             |
| 24    | 768    | 4     | 26%            | 36%              |
| 24    | 768    | 8     | 52%            | 44%              |

Run the checkpointing benchmark to measure savings on your hardware:

```bash
uv run python -m benchmark.checkpoint_memory --depths 12 24 --hidden-sizes 768 --batch-sizes 4 8
```

## Benchmarking

The library includes benchmarks for latency, peak memory, and floating-point operations:

```bash
# Install benchmarking dependencies
uv sync --group benchmarking

# Run benchmarks
vit-benchmark \
    --configs config.yaml \
    --resolutions 224,224 384,384 \
    --batch-size 8 \
    --device cuda \
    --output-dir results/
```

The benchmarking tool tracks:
- **Inference latency** (milliseconds per batch)
- **Peak memory usage** (MB)
- **Computational cost** (GFLOPs)

Results are saved as CSV files and visualized with publication-quality plots (PNG/SVG).

For low-level optimization regression testing of core transformer components, use
`vit-component-benchmark` (`run`, `compare`, `list-baselines`).

Run the packed attention decision surface with `vit-packed-attention-benchmark`. It compares five attention methods
across four ViT-S BF16 surfaces. The methods include dense masking, power-of-two bucketing, per-sequence SDPA,
PyTorch jagged SDPA, and an installed FlashAttention candidate. The benchmark uses three deterministic ragged profiles
and forward or forward-backward execution.

It records median/p95 latency, useful-token throughput, allocated/reserved CUDA peaks, packing overhead, and compiler
graph counts. `make benchmark-packed-cuda` performs three independent decision runs and applies the checked-in ship
gate.
Detailed workflow and recipes live in:
- [`benchmark/README.md`](benchmark/README.md)
- `.agents/skills/vit-component-benchmark/SKILL.md` (contributor skill documentation)

See [`benchmark/README.md`](benchmark/README.md) for detailed documentation.

## References
* [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)

* [Learnable Fourier Features for Multi-Dimensional Spatial Positional Encoding](https://arxiv.org/abs/2106.02795)

* [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)


* [ReLU2 Wins: Discovering Efficient Activation Functions for Sparse LLMs](https://arxiv.org/abs/2402.03804)

* [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588)

* [Revisiting \[CLS\] and Patch Token Interaction in Vision Transformers](https://arxiv.org/abs/2602.08626)

* [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)

* [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382)

* [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://www.cs.toronto.edu/~rsalakhu/papers/srivastava14a.pdf)

* [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

### Directional RoPE

Keep `pos_enc="rope"` and select `rope_variant` in `ViTConfig`. The default `"axial"` keeps the existing checkpoint layout.

- `"spiral"` implements [Spiral RoPE](https://proceedings.mlr.press/v306/liu26dj.html).
  It projects positions onto multiple fixed directions. Adjacent frequency pairs share perpendicular directions.
  `rope_spiral_directions` defaults to 16 and is capped at the number of available paired groups.
  `rope_spiral_scale` defaults to 1.5.
- `"compass"` implements [Compass-RoPE](https://proceedings.mlr.press/v306/min26f.html).
  Each layer and head learns polar frequencies. Set `rope_compass_dft=False` to disable intra-head DFT mixing.
  The dense encoder computes one rotation per feature pair on the shared image grid. Masked attention selects
  the rows for each image after stochastic depth selects the active examples. The Boolean mask fallback can project sparse batches
  directly when fewer positions are visible than the grid has cells.
  For indexed Compass with 32 features per head, CUDA can fuse Q/K LayerNorm and rotation in both passes.
  This path uses Triton with FP32 weights and FP32 inputs or BF16 autocast. The backward kernel uses atomic
  additions for shared grid gradients. Deterministic mode, unsupported layouts and `torch.export` use PyTorch
  operators. See the [Compass layer benchmark](benchmark/README.md#compass-self-attention).

Both use the model's normalized patch centers, period base and seeded coordinate augmentation.
For Compass, pass concatenated `model.rope.coordinates(H,W,rope_seed)` rows of shape `[total_tokens,2]`
as `rope` to `encode_packed`. Other variants expect shared sine and cosine tables.
Use `model.prepare_rope(grid, layer=i)` to inspect one layer. Train new variants before comparing accuracy.

### Mixture-of-experts encoder blocks

Select the physical blocks that should route tokens to independent MLPs. The default
`moe_blocks=()` keeps the dense model and its checkpoint keys. For example, use one
bank immediately before the recurrent core in a six-block encoder.

```python
from dataclasses import replace

prefix = replace(
    config,
    depth=6,
    recurrent_blocks=2,
    recurrent_iterations=4,
    separate_iteration_norms=True,
    residual_init="depth_scaled",
    moe_blocks=(3,),
    moe_experts=4,
    moe_routing="expert",
    moe_top_k=1,
)
model = prefix.instantiate()
token_model = replace(prefix, moe_routing="token", moe_top_k=2).instantiate()
```

Indices start at zero. Each selected block has its own router and experts. A repeated
block shares its bank across visits and routes again on every visit. Placing the bank
in the prefix pays the dispatch cost once. Ordinary encoders can use the same fields
without recurrence. Each expert uses the configured activation and `ffn_hidden_size`.

- **Expert choice** selects the highest-scoring `ceil(N * moe_top_k / moe_experts)`
  tokens per image per expert. N includes CLS, registers and the visible patches.
  With 72 tokens, four experts and k=1, each expert selects 18 tokens. Multiple
  selections are averaged. An unselected token skips the MLP residual update.
  Selection is independent across images, including when using `patch_indices`.
- **Token choice** sends each token to exactly `moe_top_k` experts and averages
  their outputs. No capacity limit drops tokens. Load can be uneven. Eager execution
  groups assignments by expert with one host transfer for split sizes. Compiled
  and exported token choice evaluates all experts and masks their contributions
  to avoid data-dependent shapes. Expert choice retains sparse dispatch in graphs.

Both modes use a softmax over experts and a straight-through gradient for selected
scores. The forward pass gives selected experts equal weight. The backbone adds no
auxiliary loss or routing state. To monitor routing in eager mode, attach a forward
hook to `model.get_block(3).mlp.router` and collect the logits for each invocation.
Detach diagnostic tensors and account for activation checkpoint recomputation.
Zero residual initialization delays router gradients until output projections learn.

Use fixed-length batches for MoE. Packed execution, conditioned MLPs, MLP quantization,
GLU GEMM autotuning and explainability tracing are unsupported with routed blocks.

### Looped encoders

A looped encoder runs a prefix once, repeats a contiguous group of blocks, then runs an optional suffix.
`depth` counts distinct blocks. The effective depth is
`depth + (recurrent_iterations - 1) * recurrent_blocks`. By default, each block runs once.

```python
from dataclasses import replace

looped = replace(
    config,
    depth=6,
    recurrent_blocks=2,
    recurrent_iterations=4,
    separate_iteration_norms=True,
    residual_init="depth_scaled",
)
model = looped.instantiate()
final = model(images)                       # 4 + 2 * 4 = 12 blocks
short = model(images, iterations=2)         # 4 + 2 * 2 = 8 blocks
exits = model.forward_iterations(images)    # four ViTFeatures in execution order
```

Use `recurrent_blocks=depth` to repeat the whole stack. Set `recurrent_suffix_blocks` to reserve
independent blocks after the core. For example, eight distinct blocks, a two-block core, two suffix
blocks and three passes execute 4 + 2 × 3 + 2 blocks. Each requested exit runs the suffix on its own
branch. A final-only call runs the suffix once. Only the raw core state continues to the next pass.

Each shared parameter has one checkpoint entry and accumulates gradients from all uses. Dropout and
stochastic depth draw fresh masks per execution. With `separate_iteration_norms=True`, each pass owns
its pre-norms, Q/K norms and LayerScale parameters. The configured pass count then limits the runtime
budget. Shared norms allow longer budgets. With depth scaling, each residual branch receives an extra
factor of `sqrt(physical_depth / effective_depth)`. For progressive training, `last_iteration_gain`
scales both residuals of the last core pass from zero to one. The pass still runs at zero.
With depth scaling, the suffix counts that pass in proportion to its gain.

With separate iteration norms, compile the whole encoder with `torch.compile(model)` or `model.compile()`.
If you compile an attention or MLP submodule in place, the first pass uses that compiled callable.
Later passes use eager execution for the copied submodule so that it reads the correct weights.
Do not replace core submodules or their bound `forward` methods with compiled wrappers.
These wrappers can change parameter paths or bypass per-pass weights.
For FSDP2 multi-exit training, call `register_fsdp_forward_method(model, "forward_iterations")` from `torch.distributed.fsdp` after sharding the model.

#### Combine looping and sparse patches

Choose the visible patches once per image. Each pass processes the same selected sequence.
The selected positions can differ between images. RoPE uses the original grid coordinates on
every pass. Changing the loop budget changes depth. It does not prune more patches.

| Input or task | Recommended interface |
| --- | --- |
| Same visible count, different locations | Use `model(images, mask=visible, iterations=k)`. A Boolean `True` keeps a patch. |
| Compiled or exported sparse 2D forward | Use `model(images, patch_indices=ids, iterations=k)` with a fixed budget. |
| Supervise several sparse exits | Use `model.forward_iterations(images, patch_indices=ids)` to reuse the prefix and core state. |
| Different visible counts | Group images by exact count before the forward pass. Run each group with its own index tensor. |
| Stop individual images between passes | The split stages currently accept unmasked inputs only. For sparse inputs, group by a known budget and visible count. |
| Packed variable-length sequences | `forward_packed` and `encode_packed` require a non-recurrent encoder. |

For 2D inputs, use unique, in-bounds, zero-based patch IDs in row-major grid coordinates.
Exclude CLS and register tokens. Supply either a mask or indices. A ragged Boolean mask pads
shorter sequences to the longest one. Those padding tokens participate in attention and can
change the output. Do not pad index rows with duplicate IDs.

The example groups three images from an 8 × 8 patch grid. It keeps the original image order
and returns each image's patch IDs alongside the corresponding visual features.

```python
from collections import defaultdict

import torch

patches = [[0, 7, 56, 63], [9, 18], [1, 6, 57, 62]]
groups = defaultdict(list)
for row, ids in enumerate(patches):
    groups[len(ids)].append(row)

model.eval()
results = [None] * len(patches)
with torch.inference_mode():
    for rows in groups.values():
        ids = torch.tensor([patches[row] for row in rows], device=images.device, dtype=torch.long)
        features = model(images[rows], patch_indices=ids, iterations=2)
        for row, positions, tokens in zip(rows, ids, features.visual_tokens, strict=True):
            results[row] = (positions, tokens)
```

For dense prediction, scatter these tokens back to their original positions and retain a validity
mask for missing locations. Keep grouping outside compiled or exported graphs. If you control the
mask sampler, a common visible count avoids small batches and extra input shapes. During training,
weight each group's mean loss by its share of the batch for an image-averaged objective.

#### Continue inference from a selected exit

For unmasked dense inference, use the stages in `vit.recurrent`. The caller chooses the stopping
rule and tracks original row indices. The example continues only selected images after pass one.

```python
import torch
from vit.recurrent import InitialEncoder, RecurrentStep

model.eval()
with torch.inference_mode():
    state, tables = InitialEncoder(model)(images)
    state, first = RecurrentStep(model, iteration=1)(state, tables)
    keep = torch.arange(0, len(images), 2, device=images.device)
    state, second = RecurrentStep(model, iteration=2)(state[keep], tables)
    result = first.index_copy(0, keep, second)
```

The readout contains all tokens in the usual prefix and patch order. Keep the rotation tables unchanged.
Each exported stage stores only the weights it uses. Create stages after loading and moving the model.
Use tables from the same prefix execution. The step checks their shape but cannot detect different grids with the same token count.
For conditioned models, supply conditioning to each stage and select its rows with the same indices.
Export the complete model for a fixed budget, or export the prefix and one step per pass with
`torch.export.export`. Use a dynamic first dimension on the state for varying active batch sizes.
See [the split export test](tests/test_recurrence.py) for the shape specification. Masked inputs and
patch indices use the full model or `forward_iterations`. Packed execution, attention tracing
and explainability tracing do not support recurrence.
