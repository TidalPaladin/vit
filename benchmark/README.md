# ViT Benchmarking Tools

Comprehensive benchmarking suite for Vision Transformer models and transformer components.

## Installation

Install the benchmarking dependencies:

```bash
uv sync --group benchmarking
```

## Features

- **Comprehensive Metrics**: Track inference latency, peak memory usage, and computational cost (GFLOPs)
- **Multiple Pass Modes**: Benchmark forward-only, backward-only, or forward-backward cycles
- **Automatic Warmup**: Triggers torch.compile and populates caches before measurement
- **Visualization**: Generate publication-quality plots in PNG and SVG formats
- **Progress Tracking**: Built-in progress bars for long-running benchmarks
- **Batch Processing**: Benchmark multiple configurations and resolutions in one run

## Quick Start

### Using the CLI

```bash
# Basic benchmark with a single config and resolution
vit-benchmark --configs config.yaml --resolutions 224,224 --output-dir results/

# Multiple configurations and resolutions
vit-benchmark \
    --configs config1.yaml config2.yaml \
    --resolutions 224,224 384,384 512,512 \
    --batch-size 8 \
    --device cuda \
    --output-dir results/

# Benchmark backward pass with custom iterations
vit-benchmark \
    --configs config.yaml \
    --resolutions 224,224 \
    --pass-mode forward_backward \
    --warmup-iters 20 \
    --latency-iters 200 \
    --output-dir results/
```

### Component Benchmarking

Use `vit-component-benchmark` for low-level, regression-oriented benchmarking of:
- `mlp`
- `self_attention`
- `token_specialized_attention`
- `layer_scale_residual`
- `drop_path_residual`

The component benchmark CLI supports:
- `run`
- `compare`
- `list-baselines`
- `--norm-type` to switch between `rmsnorm` and `layernorm` for MLP and attention runs
- `--glu-max-autotune-gemm` to measure the opt-in CUDA Inductor GEMM autotuning path for GLU MLPs
- `--attention-compile-mode` to compare production dispatch (`auto`) with forced `dynamic`, `static`,
  `static_max_autotune`, or benchmark-only `eager` token-specialized attention
- `--num-global-tokens` to set the leading specialized token count

The autotuning setting and attention compile mode are recorded in each result but omitted from `case_id`, so matching
cases compare directly. For example:

```bash
vit-component-benchmark run \
    --save-as glu-default \
    --components mlp \
    --device cuda \
    --activation swiglu \
    --batch-sizes 4 \
    --seq-lens 256 \
    --hidden-sizes 768 \
    --ffn-mults 4

vit-component-benchmark run \
    --save-as glu-autotuned \
    --components mlp \
    --device cuda \
    --activation swiglu \
    --batch-sizes 4 \
    --seq-lens 256 \
    --hidden-sizes 768 \
    --ffn-mults 4 \
    --glu-max-autotune-gemm

vit-component-benchmark compare \
    --baseline glu-default \
    --candidate glu-autotuned
```

This option applies only to CUDA inputs with an MLP input width of at least 512. CPU inputs and smaller MLPs keep the
default compiled path. Inductor evaluates more GEMM choices during the first compile, so use fresh cache directories
when measuring compile latency and exclude compilation from steady-state measurements.

Compare token-specialized attention policies with identical case IDs:

```bash
vit-component-benchmark run \
    --save-as token-attention-auto \
    --components token_specialized_attention \
    --pass-modes forward_backward \
    --device cuda \
    --param-dtype bfloat16 \
    --input-dtype bfloat16 \
    --batch-sizes 512 \
    --seq-lens 40 \
    --hidden-sizes 384 \
    --num-heads 12 \
    --num-global-tokens 8 \
    --attention-compile-mode auto

vit-component-benchmark run \
    --save-as token-attention-static-max \
    --components token_specialized_attention \
    --pass-modes forward_backward \
    --device cuda \
    --param-dtype bfloat16 \
    --input-dtype bfloat16 \
    --batch-sizes 512 \
    --seq-lens 40 \
    --hidden-sizes 384 \
    --num-heads 12 \
    --num-global-tokens 8 \
    --attention-compile-mode static_max_autotune

vit-component-benchmark compare \
    --baseline token-attention-auto \
    --candidate token-attention-static-max \
    --regression-threshold-pct 5 \
    --noise-floor-pct 1
```

`eager` means an eager outer attention/output path with the QKV projection helper still compiled. It is a diagnostic
baseline, not a public `ViTConfig` mode. Use fresh processes and compiler caches when comparing cold compilation cost.

Detailed workflows, recipes, and interpretation guidance are maintained in:
- `.agents/skills/vit-component-benchmark/SKILL.md`

### Dense stochastic depth

Run the complete training branches on a CUDA GPU with Dynamo enabled.

```bash
uv run python -m benchmark.stochastic_depth
uv run python -m benchmark.stochastic_depth --cases production reference
uv run python -m benchmark.stochastic_depth --replay
```

The reference reproduces the original selection, LayerScale and indexed addition. Production calls
the encoder branch methods. Both include sampling, subset selection, the full sublayer, the residual
merge and backward. The attention cases include indexed Compass row selection, Q/K normalization
and grid gradients. The standalone component benchmark's `drop_path_residual` times a Bernoulli
mask on an already computed tensor. Use the [branch measurements](../benchmark_results/stochastic_depth/README.md)
to evaluate the dense encoder's selective execution.

### Token-specialized SwiGLU MLP

Run all three masked grids on the same GPU. Each command runs a different case order.

```bash
uv run python -m benchmark.swiglu --cases split compiled fused
uv run python -m benchmark.swiglu --cases compiled fused split
uv run python -m benchmark.swiglu --cases fused split compiled
```

The `split` case normalizes prefix and visual tokens outside the compiled projections.
The `compiled` case includes both norms in the graph. The `fused` case also uses the Triton
SwiGLU and dropout kernels. Each JSON line contains the median times and peak allocation above the
starting allocation. Each sample lists forward, backward and total milliseconds in that order.
See the [inputs and results](../benchmark_results/swiglu/README.md).

#### Production GEMM epilogues

Use `uv run python -m benchmark.swiglu --cases fused production` to compare the previous optimized
MLP with the automatic library path. The `fused` case retains separate GEMMs with fused SwiGLU and
hidden dropout. The `production` case checks eligibility before timing. Reverse the case order in a
fresh process to check for order effects. See the [two-GPU results](../benchmark_results/swiglu/production.md).

#### GEMM experiments

These CUDA trials use the same ViT-S shape, BF16 autocast and 10% dropout. Run each command
in a separate process on the same GPU. The first invocation can take longer while Inductor
benchmarks GEMM implementations. Keep Dynamo enabled.

```bash
uv run python -m benchmark.swiglu --cases fused tuned fc1 backward fc2 epilogue combined
uv run python -m benchmark.swiglu --cases fc2 epilogue combined fused tuned fc1 backward
uv run python -m benchmark.swiglu --cases combined backward fc1 tuned epilogue fc2 fused
```

The [GEMM comparison](../benchmark_results/swiglu/gemm.md) explains the variants and timing boundaries.
The individual ablations and autotuning combinations remain benchmark-only. The production MLP uses
the shared kernels with fixed tiles. Evaluation and export use standard PyTorch operations.

### Compass self-attention

Run each grid in a separate process on the same CUDA device. The command prints JSON lines.

```bash
for grid in 8 14 16; do
  uv run python -m benchmark.compass --grid "$grid"
done
```

The benchmark times one ViT-S self-attention layer with 12 heads, Q/K normalization, eight prefix tokens,
FP32 parameters and BF16 autocast. It covers specialized and shared QKV projections. Training keeps half
the patches and uses the batch size after 10% stochastic depth (460 of 512 or 115 of 128). Inference
uses all patches and the full batch. CUDA events measure four groups of 25 calls after five warmups.
The reported times are medians of the group means.

- `reference` uses the original full-width rotation table.
- `compact` starts with one rotation per feature pair. Its masked gather happens outside the timer.
- `indexed` gathers inside compiled attention and includes gradient accumulation into the shared grid.
- `fused` combines Q/K LayerNorm and indexed rotation in Triton. Its backward pass recomputes normalization
  and accumulates the Q and K contributions to each grid position together.

Add `--fusion-only` to compare the two indexed training paths. Use `--reverse` to run the fused path first.
To isolate each implementation, run `--fusion-only indexed` and `--fusion-only fused` in separate processes.
Add `--replay` with `--fusion-only` to
time separate CUDA graphs for forward and backward after warmup. Replay reduces the effect of host
launch delays. Compare results within the same timing mode. See the [measurements](../benchmark_results/compass/README.md).

Training times include differentiation with respect to the supplied rotation tensor. The separate
`projection_ms` measurement covers forward projection from prepared coordinates before stochastic depth.
It divides the batched grid computation by 12. It excludes mask creation and the backward pass.
The layer timings exclude the MLP, teacher, predictor and optimizer.

### Packed Attention Decision Benchmark

`vit-packed-attention-benchmark` is the variable-length attention decision surface. Its deterministic defaults cover
approximately B64/L196, B16/L1024, B4/L4096, and B2/L10000 with mild raggedness, high raggedness, and one-long-outlier
profiles in forward and forward-backward modes. It compares dense masking, power-of-two padded bucketing,
per-sequence execution, PyTorch jagged SDPA, and an installed FlashAttention varlen candidate.

```bash
make benchmark-packed-cuda

# Short diagnostic run
vit-packed-attention-benchmark \
    --surfaces b64_l196 \
    --profiles high outlier \
    --pass-modes forward_backward \
    --independent-runs 1 \
    --samples 3
```

The CLI saves JSON and CSV artifacts under `benchmark_results/components/packed_attention/`. Records include exact
length vectors, latency, throughput, allocated/reserved CUDA memory, packing latency, compile counts, and backend errors.
The production latency gate adds one-twelfth of the packing median to each candidate execution median. This represents
one pack amortized across the 12 ViT-S encoder blocks. Memory measurements keep only the selected method's input
representation live, and bounded dense baseline helpers use separate compiler code objects per case. The CLI exits with
a nonzero status when no packed candidate qualifies.

### Using the Python API

```python
from pathlib import Path
import torch
from vit import ViTConfig
from benchmark import run_full_benchmark, plot_benchmark_results

# Load config
config = ViTConfig.from_yaml("config.yaml")

# Run benchmark
result = run_full_benchmark(
    config=config,
    batch_size=1,
    device=torch.device("cuda"),
    pass_mode="forward",
    num_warmup_iters=10,
    num_latency_iters=100,
    num_memory_iters=10,
    config_name="my_model",
)

print(f"Latency: {result.latency_ms:.2f} ms")
print(f"Memory: {result.memory_mb:.2f} MB")
print(f"GFLOPs: {result.gflops:.2f}")

# Generate plots
output_dir = Path("results")
plot_benchmark_results([result], output_dir, metric="latency")
```

## CLI Options

### Required Arguments

- `--configs`: Path(s) to ViTConfig YAML file(s)
- `--resolutions`: Resolution(s) to benchmark
  - 2D: `224,224` or just `224` (assumes square)
  - 3D: `64,224,224`

### Optional Arguments

- `--batch-size`: Batch size for benchmarking (default: 1)
- `--device`: Device to run on (default: "cuda" if available, else "cpu")
- `--pass-mode`: Type of pass to benchmark (default: "forward")
  - `forward`: Forward pass only (uses torch.inference_mode())
  - `backward`: Backward pass only
  - `forward_backward`: Full training cycle
- `--output-dir`: Directory to save results (default: "benchmark_results")
- `--warmup-iters`: Number of warmup iterations (default: 10)
- `--latency-iters`: Number of iterations for latency measurement (default: 100)
- `--memory-iters`: Number of iterations for memory measurement (default: 10)
- `--plot-formats`: Output format(s) for plots (default: png svg)
- `--dpi`: DPI for raster formats (default: 300)
- `--no-plots`: Skip generating plots

### Component CLI Highlights

- `run`: execute component benchmark suites and save named runs
- `compare`: compare baseline vs candidate and report regressions
- `list-baselines`: list available runs under `benchmark_results/components/`

## Output

The tool generates:

1. **CSV Results**: `benchmark_results.csv` with all measurements
2. **Individual Metric Plots**:
   - `benchmark_latency.{png,svg}`: Latency vs image size
   - `benchmark_memory.{png,svg}`: Memory usage vs image size
   - `benchmark_gflops.{png,svg}`: Computational cost vs image size
3. **Comparison Plot**: `benchmark_comparison.{png,svg}` with all metrics
4. **Throughput Plot**: `benchmark_throughput.{png,svg}` showing samples/second

## Example Config Files

### Minimal Config

```yaml
in_channels: 3
patch_size: [16, 16]
img_size: [224, 224]
depth: 12
hidden_size: 768
ffn_hidden_size: 3072
num_attention_heads: 12
dtype: bfloat16
```

### Advanced Config

```yaml
in_channels: 3
patch_size: [16, 16]
img_size: [224, 224]

# Transformer architecture
depth: 24
hidden_size: 1024
ffn_hidden_size: 4096
num_attention_heads: 16

# Regularization
hidden_dropout: 0.1
attention_dropout: 0.1
drop_path_rate: 0.1

# Special tokens
num_register_tokens: 4
num_cls_tokens: 1

# Position encoding
pos_enc: rope
rope_base: 10000
rope_normalize_coords: separate

# Master dtype
dtype: bfloat16
```

## API Reference

### Core Functions

#### `run_full_benchmark()`

Run complete benchmark suite on a ViT configuration.

**Parameters:**
- `config`: ViTConfig to benchmark
- `batch_size`: Batch size for benchmarking
- `device`: Device to run benchmark on
- `pass_mode`: workload measured by the benchmark:
  - `"forward"`: inference-mode model forward pass
  - `"backward"`: autograd backward pass after untimed graph construction
  - `"forward_backward"`: model forward pass, loss construction, and autograd backward pass
- `num_warmup_iters`: Number of warmup iterations
- `num_latency_iters`: Number of iterations for latency measurement
- `num_memory_iters`: Number of iterations for memory measurement
- `config_name`: Name identifier for this config
- `show_progress`: Whether to show progress bars

**Returns:** `BenchmarkResult` with all metrics

#### `plot_benchmark_results()`

Create plots of benchmark results as function of image size.

**Parameters:**
- `results`: List of BenchmarkResult objects
- `output_dir`: Directory to save plots
- `metric`: "latency", "memory", or "gflops"
- `plot_format`: "png", "svg", or list of formats
- `dpi`: DPI for raster formats

**Returns:** List of paths to created plot files

## Performance Tips

1. **GPU Warmup**: Always use at least 10 warmup iterations for CUDA
2. **Memory Tracking**: Memory benchmarks are only available on CUDA
3. **Compilation**: First run may be slower due to torch.compile
4. **Batch Size**: Larger batches give better throughput but may hit memory limits
5. **Iterations**: Use more iterations for more stable measurements (100+ for latency)

## Troubleshooting

### Out of Memory Errors

- Reduce `--batch-size`
- Use smaller `--memory-iters` (default 10 is usually sufficient)
- Test with smaller resolutions first

### Slow Benchmarks

- Reduce `--latency-iters` (but results will be less stable)
- Use `--no-plots` if you only need CSV data
- Ensure CUDA is available with `--device cuda`

### Import Errors

Make sure benchmarking dependencies are installed:

```bash
uv sync --group benchmarking
```

## Patch embedding

Run `uv run python -m benchmark.patch_embedding` on an idle CUDA GPU. Redirect standard output
to a JSONL file. The benchmark compares the original compiled Conv2d with the automatic BF16
projection and, for students, precomputed patch indices. It includes prefix concatenation in
every case. Students keep half the patches and differentiate the projection weights, bias and
prefix. Teachers process the full grid without gradients. Input pixels do not require gradients.
The automatic student measurement includes converting a Boolean mask to indices.

The script checks relative errors, warms up each method for ten calls, and alternates measurement
order across five trials of 40 calls. Each JSON line records median CUDA event times, incremental
peak allocation in bytes and relative L2 errors for output, weight, bias and prefix gradients
(output only for teachers). See the [recorded results](../benchmark_results/patch_embedding/README.md).
