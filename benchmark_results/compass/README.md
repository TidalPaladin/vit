# Compass self-attention measurements

Measured on physical GPU 1 (RTX 3090, 250 W, driver 580.196.07) with PyTorch 2.15.0, Triton 3.9.0
and Python 3.15.2. The [benchmark instructions](../../benchmark/README.md#compass-self-attention)
describe the inputs and timing boundaries. Each JSONL file contains the raw group means, forward
and backward medians and separate projection measurements for one grid.

## Masked training

Times are milliseconds per layer for forward and backward together. The reference uses the original
full-width Compass layout. The indexed path includes row selection inside attention. The compact
control starts with rows already selected, which excludes part of its cost.

| Grid | QKV | Reference | Preselected compact | Indexed | Indexed time reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 × 8 | Specialized | 4.647 | 4.381 | 4.204 | 9.5% |
| 8 × 8 | Shared | 4.152 | 3.889 | 3.937 | 5.2% |
| 14 × 14 | Specialized | 2.741 | 2.491 | 2.494 | 9.0% |
| 14 × 14 | Shared | 2.436 | 2.174 | 2.402 | 1.4% |
| 16 × 16 | Specialized | 3.968 | 3.675 | 3.573 | 10.0% |
| 16 × 16 | Shared | 3.574 | 3.292 | 3.383 | 5.4% |

The 14 × 14 shared-QKV sample ranges overlap. Treat that difference as inconclusive.
Forward projection outside the layer took 0.342–0.434 ms per layer for selected coordinates
and about 0.028 ms per layer for the shared grid. Dense inference latency changed by less than 2%
in all cases. These results do not establish a training throughput or accuracy change.

## Fused Q/K LayerNorm and indexed rotation

The [raw trials](fusion.jsonl) compare the optimized indexed implementation at `43da16d` with the
Triton implementation. Both paths use the same compiled layer and inputs. Each entry below gives the
median of three process runs in milliseconds, indexed → fused. Each run reports the median of four
25-call groups after warmup. The columns use independent medians. A negative time reduction means
that fusion took longer.

- Ordinary runs measure forward and backward with CUDA events. The indexed case runs first.
- Replay runs use separate CUDA graphs for forward and backward to reduce host launch delays.
- Reverse runs repeat the ordinary measurement with the fused case first.
- Separate runs start a fresh process for each implementation.

| Mode | Grid | QKV | Forward | Backward | Total | Time reduction |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Ordinary | 8 × 8 | Specialized | 1.387 → 1.232 | 2.812 → 2.357 | 4.200 → 3.589 | 14.5% |
| Ordinary | 8 × 8 | Shared | 1.189 → 1.041 | 2.753 → 2.294 | 3.943 → 3.350 | 15.0% |
| Ordinary | 14 × 14 | Specialized | 0.838 → 1.185 | 1.647 → 1.569 | 2.485 → 2.741 | -10.3% |
| Ordinary | 14 × 14 | Shared | 0.714 → 0.965 | 1.631 → 1.501 | 2.346 → 2.466 | -5.1% |
| Ordinary | 16 × 16 | Specialized | 1.220 → 1.074 | 2.346 → 1.954 | 3.567 → 3.031 | 15.0% |
| Ordinary | 16 × 16 | Shared | 1.057 → 0.908 | 2.331 → 1.876 | 3.388 → 2.793 | 17.6% |
| Replay | 8 × 8 | Specialized | 1.368 → 1.214 | 2.782 → 2.331 | 4.151 → 3.544 | 14.6% |
| Replay | 8 × 8 | Shared | 1.175 → 1.005 | 2.725 → 2.227 | 3.900 → 3.230 | 17.2% |
| Replay | 14 × 14 | Specialized | 0.817 → 0.709 | 1.612 → 1.250 | 2.429 → 1.959 | 19.4% |
| Replay | 14 × 14 | Shared | 0.695 → 0.586 | 1.598 → 1.236 | 2.293 → 1.822 | 20.5% |
| Replay | 16 × 16 | Specialized | 1.200 → 1.052 | 2.320 → 1.870 | 3.520 → 2.922 | 17.0% |
| Replay | 16 × 16 | Shared | 1.042 → 0.889 | 2.299 → 1.853 | 3.340 → 2.742 | 17.9% |
| Reverse | 14 × 14 | Specialized | 0.842 → 1.103 | 1.652 → 1.508 | 2.493 → 2.611 | -4.7% |
| Reverse | 14 × 14 | Shared | 0.713 → 0.617 | 1.634 → 1.341 | 2.350 → 1.993 | 15.2% |
| Separate | 14 × 14 | Specialized | 0.838 → 0.892 | 1.648 → 1.447 | 2.486 → 2.339 | 5.9% |
| Separate | 14 × 14 | Shared | 0.712 → 0.599 | 1.629 → 1.251 | 2.341 → 1.850 | 21.0% |

Fusion reduced ordinary layer time by 14.5–17.6% on the 8 × 8 and 16 × 16 grids.
At 14 × 14, even separate processes gave specialized fused times from 1.984 to 2.750 ms.
The ordinary result at that size is inconclusive. Replay reduced time on every grid, with
most of the saving in backward. Replay excludes much of the host dispatch cost. These
measurements do not establish a speedup for a full training step or an exported model.
