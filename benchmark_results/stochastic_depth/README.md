# Dense encoder stochastic depth

The [benchmark](../../benchmark/README.md#dense-stochastic-depth) compares the implementation at
`34394bf` with the optimized dense encoder. Each measurement covers a complete training branch,
including the random permutation, selection, MHSA or MLP, LayerScale, residual addition, and backward
through the input and parameters. MHSA includes Compass index selection and shared-grid gradients.
It excludes grid preparation. The timing excludes the other branch, checkpoint recomputation, and optimizer.

The ViT-S layer has 384 features, 12 heads, a 1,536-wide SwiGLU hidden layer, separate prefix and visual
LayerNorm and LayerScale parameters, FP32 residuals and BF16 autocast. MHSA uses Q/K LayerNorm.
Attention and hidden dropout and the stochastic depth rate are each 10%. Eight prefix tokens and half
the image patches give sequence lengths 40, 106 and 136. At 8 × 8 the branch selects 460 of 512 examples.
At 14 × 14 and 16 × 16 it selects 115 of 128. The output projections have nonzero weights.

Both RTX 3090 GPUs were limited to 250 W. Runs used Python 3.15.2, PyTorch 2.15.0, Triton 3.9.0 and
driver 580.196.07. Each mode used three processes, with production first on the second trial.
CUDA events measured four groups of 25 calls after six warmups. Each column reports the median of
three trial medians. Each cell shows reference → production. Times are milliseconds. Peak allocation
is additional PyTorch memory above the inputs and weights. Replay uses persistent buffers, so its
memory measurements are omitted.

## Ordinary execution on GPU 1

[Raw trials](ordinary.jsonl)

| Branch | Grid | Forward | Backward | Total | Time saved | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MHSA specialized QKV | 8 × 8 | 1.633 → 1.442 | 3.143 → 2.589 | 4.778 → 4.033 | 15.6% | 297.5 → 297.5 |
| MHSA specialized QKV | 14 × 14 | 1.015 → 0.888 | 1.859 → 1.545 | 2.874 → 2.434 | 15.3% | 169.9 → 161.2 |
| MHSA specialized QKV | 16 × 16 | 1.755 → 1.480 | 3.150 → 2.275 | 4.914 → 3.758 | 23.5% | 222.1 → 222.1 |
| MHSA shared QKV | 8 × 8 | 1.432 → 1.242 | 3.018 → 2.536 | 4.459 → 3.777 | 15.3% | 296.7 → 296.7 |
| MHSA shared QKV | 14 × 14 | 0.882 → 0.756 | 1.793 → 1.479 | 2.675 → 2.235 | 16.4% | 169.1 → 160.3 |
| MHSA shared QKV | 16 × 16 | 1.249 → 1.092 | 2.501 → 2.103 | 3.745 → 3.197 | 14.6% | 221.2 → 221.2 |
| MLP | 8 × 8 | 1.427 → 1.179 | 2.984 → 2.579 | 4.411 → 3.756 | 14.8% | 337.5 → 277.6 |
| MLP | 14 × 14 | 0.956 → 0.804 | 2.330 → 1.792 | 3.288 → 2.598 | 21.0% | 225.1 → 185.2 |
| MLP | 16 × 16 | 1.214 → 1.023 | 2.623 → 2.308 | 3.837 → 3.331 | 13.2% | 287.0 → 236.8 |

## CUDA graph replay on GPU 2

[Raw trials](replay.jsonl)

| Branch | Grid | Forward | Backward | Total | Time saved |
| --- | --- | ---: | ---: | ---: | ---: |
| MHSA specialized QKV | 8 × 8 | 1.585 → 1.390 | 2.973 → 2.547 | 4.558 → 3.940 | 13.5% |
| MHSA specialized QKV | 14 × 14 | 0.972 → 0.842 | 1.798 → 1.500 | 2.771 → 2.343 | 15.5% |
| MHSA specialized QKV | 16 × 16 | 1.377 → 1.212 | 2.521 → 2.149 | 3.898 → 3.361 | 13.8% |
| MHSA shared QKV | 8 × 8 | 1.392 → 1.196 | 2.916 → 2.485 | 4.308 → 3.682 | 14.5% |
| MHSA shared QKV | 14 × 14 | 0.846 → 0.716 | 1.728 → 1.433 | 2.575 → 2.150 | 16.5% |
| MHSA shared QKV | 16 × 16 | 1.214 → 1.048 | 2.421 → 2.047 | 3.635 → 3.095 | 14.8% |
| MLP | 8 × 8 | 1.386 → 1.143 | 2.914 → 2.534 | 4.299 → 3.677 | 14.5% |
| MLP | 14 × 14 | 0.934 → 0.770 | 2.055 → 1.750 | 2.988 → 2.520 | 15.7% |
| MLP | 16 × 16 | 1.172 → 0.964 | 2.553 → 2.210 | 3.725 → 3.175 | 14.8% |

## Interpretation

All 54 paired comparisons reduced total time. Ordinary timings varied, particularly for 16 × 16
specialized attention and the 14 × 14 MLP. Replay reduces host dispatch noise. Compare within
each table because timing mode and physical GPU changed together.

The inverse row map is valid because each branch samples without replacement. The merge combines
both token scales and residual rescaling. Backward adds each selected gradient to its shortcut row
and reduces the two LayerScale gradients. Compiling the gather with the BF16 SwiGLU MLP also
reduced peak allocation by about 18%. Wider attention compilation gave mixed latency results,
so attention retains its own compilation policy.

The measurements use the normal library entry points with internally compiled helpers. An outer
full-graph compile and export use the portable indexing path to avoid tracing a symbolic keep count
through a custom autograd function. These measurements do not establish a full training-step speedup.
