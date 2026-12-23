# Production SwiGLU epilogues

The [benchmark](../../benchmark/README.md#production-gemm-epilogues) compares two paths in the
same checkout. The baseline is the fully compiled token-specialized MLP with separate GEMMs
and fused SwiGLU dropout from `2210e5c`. The production case calls `NormMLP.forward` with
automatic dispatch. Neither case requests GEMM autotuning.

[Raw samples](production.jsonl) cover three trials on each of two RTX 3090 GPUs limited to
250 W. Each trial used a fresh process. Trials 1 and 3 ran the baseline first. Trial 2 reversed
the order. Both paths used the same FP32 weights, inputs and incoming gradients under BF16
autocast with 10% dropout. Output dropout masks can differ. The ViT-S configuration uses 384
hidden features, 1,536 intermediate features, eight prefix tokens and half the image patches.
The input shapes are 460 × 40 × 384, 115 × 106 × 384 and 115 × 136 × 384.

Each cell shows the previous path → production. Times are milliseconds per layer. Each trial
reports the median of four groups of 25 calls after six warmups. The table uses independent
medians across trials. Peak MiB measures additional PyTorch allocation above the parameters,
input and incoming gradient. The environment used Python 3.15.2, PyTorch 2.15.0, Triton 3.9.0
and driver 580.196.07.

| GPU | Grid | Forward | Backward | Total | Time saved | Peak MiB | Memory saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 × 8 | 1.242 → 1.056 | 2.313 → 2.326 | 3.557 → 3.382 | 4.9% | 303.5 → 261.6 | 13.8% |
| 1 | 14 × 14 | 0.815 → 0.714 | 1.683 → 1.659 | 2.497 → 2.372 | 5.0% | 201.6 → 174.2 | 13.6% |
| 1 | 16 × 16 | 1.071 → 0.891 | 2.008 → 2.034 | 3.079 → 2.924 | 5.0% | 256.9 → 222.9 | 13.3% |
| 2 | 8 × 8 | 1.221 → 1.052 | 2.275 → 2.314 | 3.495 → 3.366 | 3.7% | 303.5 → 261.6 | 13.8% |
| 2 | 14 × 14 | 0.801 → 0.700 | 1.657 → 1.631 | 2.458 → 2.331 | 5.2% | 201.6 → 174.2 | 13.6% |
| 2 | 16 × 16 | 1.053 → 0.875 | 1.977 → 2.006 | 3.030 → 2.880 | 4.9% | 256.9 → 222.9 | 13.3% |

All 18 paired trials reduced total time and peak allocation. Most of the latency gain came from
forward. Backward was slightly slower at 8 × 8 and 16 × 16, and faster at 14 × 14. Fusing the
FC2 input gradient with the SwiGLU derivatives avoids storing the intermediate gradient.
The measurements exclude compilation, attention, residual updates and the optimizer.
They do not measure full training throughput or inference latency.
