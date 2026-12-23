# Disjoint patch embedding

The [benchmark](../../benchmark/README.md#patch-embedding) compares the previous compiled
convolution and mask at `c9a4353` with the new projection. All paths use the same weights,
images, prefixes, upstream gradients and visible positions. Automatic selection includes the
Boolean mask conversion. Indexed selection starts with precomputed indices. Teacher measurements
include all patches. No transformer blocks, RoPE computation or optimizer updates are timed.

Three fresh Python processes ran on the same 250 W RTX 3090 with PyTorch 2.15.0, Python 3.15,
FP32 weights and images, BF16 autocast, width 384 and eight FP32 prefix tokens. The 8×8 grid uses
512 images at 32×32 with 4×4 patches. The 14×14 and 16×16 grids use 128 images at 224×224
with 16×16 and 14×14 patches respectively. Inputs are synthetic. The student selects a random
half of each image's patches. The input image requires no gradient.

Times in milliseconds are medians across three process medians, each from five trial medians.
The range shows the lowest and highest process medians for total latency. Forward, backward
and total are measured independently from CUDA event pairs. Peak memory is incremental
PyTorch allocation in MiB. Savings compare total latency with convolution on the same grid.

| Branch | Grid | Method | Forward | Backward | Total | Range | Time saved | Peak MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Student | 8×8 | conv | 1.252 | 1.034 | 2.291 | 2.278–2.294 | — | 201.3 |
| Student | 8×8 | automatic | 0.641 | 0.587 | 1.240 | 1.024–1.415 | 45.9% | 52.2 |
| Student | 8×8 | indexed | 0.373 | 0.579 | 0.971 | 0.758–1.034 | 57.6% | 52.2 |
| Student | 14×14 | conv | 2.361 | 2.466 | 4.828 | 4.825–4.850 | — | 365.0 |
| Student | 14×14 | automatic | 0.589 | 0.360 | 0.955 | 0.941–1.103 | 80.2% | 56.6 |
| Student | 14×14 | indexed | 0.329 | 0.359 | 0.695 | 0.688–0.846 | 85.6% | 56.6 |
| Student | 16×16 | conv | 2.568 | 2.575 | 5.146 | 5.145–5.156 | — | 353.0 |
| Student | 16×16 | automatic | 0.806 | 0.321 | 1.116 | 1.115–1.266 | 78.3% | 64.4 |
| Student | 16×16 | indexed | 0.527 | 0.333 | 0.857 | 0.854–1.002 | 83.3% | 64.4 |
| Teacher | 8×8 | conv | 0.644 | — | 0.646 | 0.642–0.648 | — | 78.0 |
| Teacher | 8×8 | automatic | 0.259 | — | 0.261 | 0.259–0.262 | 59.7% | 78.0 |
| Teacher | 14×14 | conv | 1.876 | — | 1.878 | 1.874–1.891 | — | 111.9 |
| Teacher | 14×14 | automatic | 0.386 | — | 0.388 | 0.387–0.388 | 79.3% | 57.2 |
| Teacher | 16×16 | conv | 1.983 | — | 1.985 | 1.981–1.993 | — | 122.4 |
| Teacher | 16×16 | automatic | 0.536 | — | 0.538 | 0.534–0.541 | 72.9% | 73.5 |

Maximum relative L2 error for outputs was 4.05e-05.
Maximum relative L2 error for weight gradients was 0.00388.
Maximum relative L2 error for bias gradients was 7.47e-08.
Maximum relative L2 error for prefix gradients was 0.

The optimized process medians were faster in all measured cases. These numbers apply to the
stem alone. They do not predict the throughput gain for a complete JEPA training step.

Raw measurements are in [run 1](run-1.jsonl), [run 2](run-2.jsonl) and [run 3](run-3.jsonl).

## Compatibility checks

A strict FP32 CUDA export of a one-block Compass ViT (width 384, 12 heads, eight prefix tokens)
used explicit indices on each grid. AOTInductor packages built at batch 3 ran at batches 2 and 5.
The maximum absolute feature difference from the convolution and Boolean mask was 5.25e-6.
The CUDA BF16 full-graph training check used a one-block width-64 Compass model at 8×8 with
(batch, visible) pairs (5, 32) and (3, 24). Relative L2 errors versus the convolution path were
below 0.004 for features, image gradients, projection weight and bias gradients, and Compass
azimuth gradients. The regression suite also covers repeated indices, cropped edges, rectangular
patches, masked pixel isolation, checkpointing, ragged fallback and a CPU AOTInductor package.
