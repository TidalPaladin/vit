"""Measure a single compiled ViT-S self-attention layer with prepared Compass inputs."""

import argparse
import json
import statistics

import torch

from vit.attention import _HAS_TRITON, SelfAttention
from vit.rope import IndexedRotations, RopePositionEmbedding


def measure_projection(grid: int) -> None:
    """Amortize grid preparation over 12 layers. Masks and sampled coordinates are inputs."""
    torch.manual_seed(123)
    batch = 512 if grid == 8 else 128
    device = torch.device("cuda")
    rope = RopePositionEmbedding(384, num_heads=12, variant="compass", depth=12, device=device)
    coords = rope.coordinates(grid, grid)
    indices = torch.rand(batch, grid**2, device=device).argsort(1)[:, : grid**2 // 2]
    selected = coords[indices]
    padded = torch.nn.functional.pad(coords, (0, 0, 1, 0))
    for name, layers in (("reference", 1), ("indexed", 12)):
        samples = []
        for iteration in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(25):
                if name == "reference":
                    rope.project(selected)
                else:
                    rope.compass_grid(padded)
            end.record()
            end.synchronize()
            if iteration:
                samples.append(start.elapsed_time(end) / (25 * layers))
        print(json.dumps(dict(grid=grid, case=name, projection_ms=statistics.median(samples))), flush=True)


def measure(
    grid: int,
    specialized: bool,
    training: bool,
    *,
    fusion_only: str | None = None,
    replay: bool = False,
    reverse: bool = False,
) -> None:
    torch.manual_seed(123)
    batch = 512 if grid == 8 else 128
    if training:
        # The encoder selects the residual subset before invoking MHSA.
        batch = int(batch * 0.9)
    length = grid**2 // 2 if training else grid**2
    device = torch.device("cuda")
    attention = SelfAttention(
        384,
        12,
        bias=False,
        norm_type="layernorm",
        qk_normalization=True,
        num_global_tokens=8,
        specialize_norms=True,
        specialize_qkv=specialized,
        device=device,
        dtype=torch.float32,
    ).train(training)
    x = torch.randn(batch, length + 8, 384, device=device, requires_grad=training)
    grad = torch.randn_like(x, dtype=torch.bfloat16)
    rope = RopePositionEmbedding(384, num_heads=12, variant="compass", depth=12, device=device)
    coords = rope.coordinates(grid, grid)
    indices = torch.rand(batch, grid**2, device=device).argsort(1)[:, :length].sort(1).values
    selected = coords[indices] if training else coords
    if training:
        coords = torch.nn.functional.pad(coords, (0, 0, 1, 0))
        indices = indices + 1
    with torch.no_grad():
        reference = rope.project(selected)
        compact = rope.compass_grid(coords)[0].clone()
        gathered = IndexedRotations(compact, indices).select() if training else compact
    cases: dict[str, torch.Tensor | IndexedRotations] = {"reference": reference, "compact": gathered}
    if training:
        cases["indexed"] = IndexedRotations(compact, indices, fuse_qk=False)
        if _HAS_TRITON and not torch.are_deterministic_algorithms_enabled():
            cases["fused"] = IndexedRotations(compact, indices)
        elif fusion_only in ("both", "fused"):
            raise RuntimeError("Fusion requires CUDA Triton and non-deterministic algorithms")
    for name, table in reversed(cases.items()) if reverse else cases.items():
        if fusion_only and (not isinstance(table, IndexedRotations) or fusion_only not in ("both", name)):
            continue
        torch.compiler.reset()
        leaf = table.grid if isinstance(table, IndexedRotations) else table
        leaf.requires_grad_(training)
        samples = []
        graphs = None
        for iteration in range(5):
            if replay and iteration == 1:
                # Capture after warmup. Keep forward buffers live for the backward replay.
                attention.zero_grad(set_to_none=True)
                x.grad = leaf.grad = None
                fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                with torch.cuda.graph(fwd, stream=torch.cuda.current_stream()), torch.autocast("cuda", torch.bfloat16):
                    output = attention(x, rope=table)
                with torch.cuda.graph(bwd, stream=torch.cuda.current_stream()):
                    output.backward(grad)
                graphs = (fwd, bwd)
                fwd.replay()
                bwd.replay()
            events = []
            for _ in range(25 if iteration else 5):
                start, forward, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                if graphs is not None:
                    start.record()
                    graphs[0].replay()
                    forward.record()
                    graphs[1].replay()
                    end.record()
                else:
                    attention.zero_grad(set_to_none=True)
                    x.grad = leaf.grad = None
                    start.record()
                    with torch.set_grad_enabled(training), torch.autocast("cuda", torch.bfloat16):
                        y = attention(x, rope=table)
                    forward.record()
                    if training:
                        y.backward(grad)
                        end.record()
                    else:
                        end = forward
                    del y
                events.append((start, forward, end))
            torch.cuda.synchronize()
            if iteration:
                samples.append(
                    [
                        statistics.mean(start.elapsed_time(forward) for start, forward, _ in events),
                        statistics.mean(forward.elapsed_time(end) for _, forward, end in events),
                        statistics.mean(start.elapsed_time(end) for start, _, end in events),
                    ]
                )
        print(
            json.dumps(
                dict(
                    grid=grid,
                    batch=batch,
                    specialized=specialized,
                    training=training,
                    replay=replay,
                    case=name,
                    forward_ms=statistics.median(s[0] for s in samples),
                    backward_ms=statistics.median(s[1] for s in samples),
                    total_ms=statistics.median(s[2] for s in samples),
                    samples_ms=[s[2] for s in samples],
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, choices=(8, 14, 16), required=True)
    parser.add_argument(
        "--fusion-only",
        nargs="?",
        const="both",
        choices=("both", "indexed", "fused"),
        help="Time one or both indexed training paths",
    )
    parser.add_argument("--replay", action="store_true", help="Time CUDA graph replay with --fusion-only")
    parser.add_argument("--reverse", action="store_true", help="Run the layer cases in reverse order")
    args = parser.parse_args()
    if args.replay and not args.fusion_only:
        parser.error("--replay requires --fusion-only")
    if not args.fusion_only:
        measure_projection(args.grid)
    for training in (True,) if args.fusion_only else (True, False):
        for specialized in (True, False):
            # Capture, warmup and replay must share a non-default stream.
            with torch.cuda.stream(torch.cuda.Stream() if args.replay else None):
                measure(
                    args.grid,
                    specialized,
                    training,
                    fusion_only=args.fusion_only,
                    replay=args.replay,
                    reverse=args.reverse,
                )
