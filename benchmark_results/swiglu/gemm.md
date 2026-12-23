# ViT-S GEMM epilogue experiments

The baseline is the optimized MLP from `301af68`. All variants include the two specialized
LayerNorms, biased projections, SwiGLU, two dropout operations and gradients for inputs and
parameters. These are isolated training measurements. The [workload](README.md) uses 50% visible
patches, eight prefix tokens and 10% dropout. The batch sizes are 460, 115 and 115.

- `fused` runs the current fully compiled MLP with seeded SwiGLU dropout.
- `tuned` enables Inductor GEMM autotuning on the same forward and backward graph.
- `fc1` computes the linear and gate projections in paired tiles. It saves the BF16 projections
  for backward and applies SwiGLU and dropout before writing the hidden activation.
- `backward` fuses the FC2 input-gradient product with dropout replay and both SwiGLU derivatives.
  It avoids allocating a full intermediate gradient of width 1,536.
- `fc2` fuses FC2 bias and output dropout into the projection and saves a Boolean mask.
- `epilogue` uses all three custom kernels. The remaining gradients use ordinary PyTorch operations.
- `combined` also enables Inductor GEMM autotuning for the remaining products.

## Measurements

[Three trials](gemm.jsonl) ran on GPU 1, an RTX 3090 limited to 250 W, with driver 580.196.07,
Python 3.15.2, PyTorch 2.15.0 and Triton 3.9.0. The [commands](../../benchmark/README.md#gemm-experiments)
vary case order between processes. Each case runs the three grids in ascending order with dynamic shapes.
Inductor can reuse the first shape's choices. The process resets the compiler between cases.
Compilation and autotuning are outside the measured intervals.

CUDA events time four groups of 25 iterations after six warmups. Each time column reports the median
of the three run medians in milliseconds. Peak memory is the median of the maximum additional PyTorch
allocation in each run, relative to the weights, input and incoming gradient. Percentages compare with
`fused` on the same grid. Negative savings mean an increase.

| Grid | Case | Forward | Backward | Total | Time saved | Peak MiB | Memory saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 × 8 | `fused` | 1.240 | 2.312 | 3.552 | 0.0% | 302.0 | 0.0% |
| 8 × 8 | `tuned` | 1.167 | 2.332 | 3.499 | 1.5% | 302.0 | 0.0% |
| 8 × 8 | `fc1` | 1.061 | 2.386 | 3.447 | 3.0% | 302.6 | -0.2% |
| 8 × 8 | `backward` | 1.261 | 2.247 | 3.508 | 1.2% | 261.6 | 13.4% |
| 8 × 8 | `fc2` | 1.209 | 2.308 | 3.516 | 1.0% | 302.6 | -0.2% |
| 8 × 8 | `epilogue` | 1.051 | 2.327 | 3.378 | 4.9% | 261.6 | 13.4% |
| 8 × 8 | `combined` | 1.063 | 2.344 | 3.406 | 4.1% | 262.7 | 13.0% |
| 14 × 14 | `fused` | 0.813 | 1.680 | 2.492 | 0.0% | 201.6 | 0.0% |
| 14 × 14 | `tuned` | 0.787 | 1.622 | 2.410 | 3.3% | 201.6 | 0.0% |
| 14 × 14 | `fc1` | 0.704 | 1.700 | 2.404 | 3.6% | 201.0 | 0.3% |
| 14 × 14 | `backward` | 0.826 | 1.628 | 2.452 | 1.6% | 174.7 | 13.4% |
| 14 × 14 | `fc2` | 0.805 | 1.683 | 2.488 | 0.2% | 201.0 | 0.3% |
| 14 × 14 | `epilogue` | 0.708 | 1.655 | 2.365 | 5.1% | 174.7 | 13.4% |
| 14 × 14 | `combined` | 0.716 | 1.631 | 2.347 | 5.9% | 176.4 | 12.5% |
| 16 × 16 | `fused` | 1.070 | 2.004 | 3.074 | 0.0% | 256.9 | 0.0% |
| 16 × 16 | `tuned` | 1.010 | 2.023 | 3.033 | 1.4% | 257.2 | -0.1% |
| 16 × 16 | `fc1` | 0.930 | 2.060 | 2.989 | 2.8% | 256.9 | 0.0% |
| 16 × 16 | `backward` | 1.077 | 1.961 | 3.037 | 1.2% | 222.9 | 13.3% |
| 16 × 16 | `fc2` | 1.019 | 2.014 | 3.033 | 1.4% | 256.9 | 0.0% |
| 16 × 16 | `epilogue` | 0.887 | 2.042 | 2.928 | 4.7% | 222.9 | 13.3% |
| 16 × 16 | `combined` | 0.890 | 2.037 | 2.927 | 4.8% | 223.7 | 12.9% |

## Interpretation

The three custom epilogues together reduced total time by 4.7–5.1% and peak memory by
13.3–13.4%. Forward time accounted for most of the change. With all epilogues active,
backward took 0.015 ms longer at 8 × 8 and 0.038 ms longer at 16 × 16. The backward
epilogue tested alone saved time and memory at all three sizes. Timings include the
surrounding autograd graph, so the effects of individual kernels are not additive.

The tile search evaluated 14 configurations per kernel across all three shapes on GPU 2.
The FC1 and backward implementations use 64 × 64 tiles with reduction width 32, four warps
and three or four stages respectively. FC2 uses 128 × 128 tiles with reduction width 32,
eight warps and three stages. The initial 128 × 128 backward tile was slower than the baseline.
The selected configurations are specific to this workload and hardware.

The results support keeping the epilogues as a memory-saving experiment. Additional autotuning
produced small, inconsistent changes. The kernels assume a fixed hidden width, intermediate width,
dropout rate and layout. The benchmark uses ordinary PyTorch operations during export. A single
dynamic CUDA AOTInductor inference package matched the FP32 reference at all three lengths with
maximum absolute error below 2.3 × 10⁻⁷. The training kernels change the sampled output dropout
mask. These measurements do not predict end-to-end throughput or convergence.

## Second GPU check

One [confirmation run](gemm-replication.jsonl) on GPU 2 used the same power limit and
`--cases epilogue combined tuned fused`. Relative to that GPU's baseline, the epilogues saved
3.6%, 4.9% and 5.0% of training time at 8 × 8, 14 × 14 and 16 × 16 respectively. The corresponding
peak allocation reductions were 13.0%, 13.4% and 13.3%. This run is separate from the GPU 1 medians.
