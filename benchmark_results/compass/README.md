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
