"""Compare specialized ViT-S MLP compilation and SwiGLU dropout fusion."""

import argparse
import json
import statistics

import torch

from vit.fused import _HAS_TRITON, NormMLP, _compiled_specialized_mlp


GEMM_CASES = ("tuned", "fc1", "backward", "fc2", "epilogue", "combined")


def measure(case: str, grid: int) -> None:
    torch.manual_seed(3)
    batch = 460 if grid == 8 else 115
    length = grid**2 // 2 + 8
    if case in GEMM_CASES:
        from .swiglu_gemm import GemmTrial

        layer = GemmTrial(case)
    else:
        layer = NormMLP(
            384,
            1536,
            activation="swiglu",
            norm_type="layernorm",
            num_global_tokens=8,
            dropout=0.1,
            device=torch.device("cuda"),
        ).train()
    x = torch.randn(batch, length, 384, device="cuda", requires_grad=True)
    if case == "production":
        assert isinstance(layer, NormMLP)
        with torch.autocast("cuda", torch.bfloat16):
            if not layer._can_fuse_gemm(x):
                raise RuntimeError("Production SwiGLU epilogues are unavailable for this device and configuration")
    dy = torch.randn_like(x, dtype=torch.bfloat16)
    samples = []
    peaks = []
    for group in range(5):
        events = []
        layer.zero_grad(set_to_none=True)
        x.grad = None
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        for _ in range(25 if group else 6):
            layer.zero_grad(set_to_none=True)
            x.grad = None
            start, forward, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            start.record()
            with torch.autocast("cuda", torch.bfloat16):
                if case == "split":
                    assert isinstance(layer, NormMLP)
                    y = layer._forward_impl(x, None, None, None)
                elif case in ("compiled", "fused"):
                    assert isinstance(layer, NormMLP)
                    y = _compiled_specialized_mlp(layer, x, None, None, None, case == "fused")
                else:
                    y = layer(x)
            forward.record()
            y.backward(dy)
            end.record()
            del y
            events.append((start, forward, end))
        torch.cuda.synchronize()
        if group:
            peaks.append((torch.cuda.max_memory_allocated() - initial) / 2**20)
            samples.append(
                [statistics.mean(e[i].elapsed_time(e[j]) for e in events) for i, j in [(0, 1), (1, 2), (0, 2)]]
            )
    fwd, bwd, total = map(statistics.median, zip(*samples, strict=True))
    print(
        json.dumps(
            dict(
                case=case,
                grid=grid,
                batch=batch,
                forward_ms=fwd,
                backward_ms=bwd,
                total_ms=total,
                peak_mib=max(peaks),
                samples_ms=samples,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=("split", "compiled", "fused", "production", *GEMM_CASES),
        default=["split", "compiled", "fused"],
    )
    args = parser.parse_args()
    if not _HAS_TRITON and set(args.cases).difference({"split", "compiled"}):
        parser.error("Fused training requires CUDA Triton")
    for case in args.cases:
        torch.compiler.reset()
        for grid in (8, 14, 16):
            measure(case, grid)
