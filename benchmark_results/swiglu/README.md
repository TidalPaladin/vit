# Token-specialized MLP training

The [benchmark](../../benchmark/README.md#token-specialized-swiglu-mlp) times one ViT-S MLP,
including the input and parameter gradients. Each case uses the same initial weights, inputs and
output gradients. The hidden width is 384 and the SwiGLU intermediate width is 1,536. FP32 parameters
and inputs use BF16 autocast. Both dropout probabilities are 0.1. The fused kernel draws different
dropout samples. No attention, residual update, optimizer, teacher or predictor runs inside the timer.

Half of the image patches are visible. Eight prefix tokens remain. After the 10% stochastic depth
selection, the input shapes are 460 × 40 × 384, 115 × 106 × 384 and 115 × 136 × 384.

Each RTX 3090 ran at a 250 W limit with driver 580.196.07, PyTorch 2.15.0 and Triton 3.9.0.
Each trial starts a fresh process and rotates the order of the three implementations.
CUDA events measure four groups of 25 calls after six warmups. Each column uses the median
of three trial medians. Peak memory measures additional PyTorch allocations above the weights,
inputs and output gradient. Times are milliseconds. The split path compiles only the projection
and activation portion. The compiled and fused paths also compile both normalization branches.

## GPU 1

[Raw trials](trials.jsonl) report peak memory for the final measured group.

| Grid | Split total | Compiled total | Fused total | Reduction vs compiled | Reduction vs split |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 8 | 4.466 | 3.758 | 3.552 | 5.5% | 20.5% |
| 14 × 14 | 3.037 | 2.646 | 2.494 | 5.8% | 17.9% |
| 16 × 16 | 3.908 | 3.243 | 3.074 | 5.2% | 21.3% |

| Grid | Forward, compiled → fused | Backward, compiled → fused | Peak MiB, compiled → fused |
| --- | ---: | ---: | ---: |
| 8 × 8 | 1.336 → 1.240 | 2.422 → 2.310 | 328.1 → 302.5 |
| 14 × 14 | 0.878 → 0.814 | 1.767 → 1.680 | 217.9 → 201.6 |
| 16 × 16 | 1.146 → 1.069 | 2.097 → 2.006 | 278.9 → 256.9 |

## GPU 2

[Replication trials](replication.jsonl) use the maximum peak across the four measured groups.

| Grid | Split total | Compiled total | Fused total | Reduction vs compiled | Reduction vs split |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 8 | 4.394 | 3.692 | 3.486 | 5.6% | 20.7% |
| 14 × 14 | 2.991 | 2.578 | 2.446 | 5.1% | 18.2% |
| 16 × 16 | 3.858 | 3.190 | 3.030 | 5.0% | 21.5% |

| Grid | Forward, compiled → fused | Backward, compiled → fused | Peak MiB, compiled → fused |
| --- | ---: | ---: | ---: |
| 8 × 8 | 1.311 → 1.215 | 2.380 → 2.271 | 328.1 → 302.5 |
| 14 × 14 | 0.855 → 0.798 | 1.722 → 1.648 | 217.9 → 201.6 |
| 16 × 16 | 1.126 → 1.052 | 2.064 → 1.977 | 278.9 → 256.9 |

Fusion reduced training latency in all 18 paired comparisons. The largest memory saving was
25.6 MiB at 8 × 8, which has the largest batch. These measurements exclude compilation time
and do not establish a speedup for the full training step or exported inference.
