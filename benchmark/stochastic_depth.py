"""Time one complete ViT-S residual branch, including stochastic depth and backward."""

import argparse
import json
import statistics

import torch

from vit.rope import IndexedRotations, RopePositionEmbedding
from vit.transformer import TransformerEncoderLayer, _merge_residual_subset, _select_residual_subset


def reference(layer: TransformerEncoderLayer, x: torch.Tensor, rope: IndexedRotations | None) -> torch.Tensor:
    selected, ids, scale = _select_residual_subset(x, layer.drop_path_rate, True)
    assert ids is not None
    if rope is None:
        residual = layer.layer_scale_mlp(layer.mlp(selected))
    else:
        subset = IndexedRotations(rope.grid, rope.indices.index_select(0, ids))
        residual = layer.layer_scale_attn(layer.self_attention(selected, rope=subset))
    return _merge_residual_subset(x, residual, ids, scale)


def measure(grid: int, branch: str, case: str, replay: bool) -> None:
    torch.manual_seed(37)
    device = torch.device("cuda")
    batch = 512 if grid == 8 else 128
    visible = grid**2 // 2
    layer = TransformerEncoderLayer(
        384,
        1536,
        12,
        attention_bias=False,
        activation="swiglu",
        drop_path_rate=0.1,
        layer_scale=1e-5,
        norm_type="layernorm",
        qk_normalization=True,
        num_global_tokens=8,
        specialize_global_token_norms=True,
        specialize_global_token_qkv=branch == "specialized",
        device=device,
    ).train()
    with torch.no_grad():
        layer.self_attention.out_proj.weight.normal_(std=0.02)
        layer.mlp.fc2.weight.normal_(std=0.02)
    x = torch.randn(batch, visible + 8, 384, device=device, requires_grad=True)
    dy = torch.randn_like(x)
    rope = None
    if branch != "mlp":
        pos = RopePositionEmbedding(384, num_heads=12, variant="compass", device=device)
        ids = torch.rand(batch, grid**2, device=device).argsort(1)[:, :visible].sort(1).values + 1
        coords = torch.nn.functional.pad(pos.coordinates(grid, grid), (0, 0, 1, 0))
        table = pos.compass_grid(coords)[0].detach().requires_grad_()
        rope = IndexedRotations(table, ids)

    def forward() -> torch.Tensor:
        with torch.autocast("cuda", torch.bfloat16):
            if case == "reference":
                return reference(layer, x, rope)
            if rope is None:
                return layer._mlp_residual(x, None)
            return layer._attention_residual(x, rope)

    def clear() -> None:
        layer.zero_grad(set_to_none=True)
        x.grad = None
        if rope is not None:
            rope.grid.grad = None

    samples = []
    peaks = []
    graphs = None
    for group in range(5):
        events = []
        if group == 1 and replay:
            clear()
            fwd, bwd = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(fwd, stream=torch.cuda.current_stream()):
                captured = forward()
            with torch.cuda.graph(bwd, stream=torch.cuda.current_stream()):
                captured.backward(dy)
            graphs = fwd, bwd
            fwd.replay()
            bwd.replay()
        if graphs is None:
            clear()
        torch.cuda.reset_peak_memory_stats()
        initial = torch.cuda.memory_allocated()
        for _ in range(25 if group else 6):
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            if graphs is None:
                clear()
                a.record()
                y = forward()
                b.record()
                y.backward(dy)
                c.record()
                del y
            else:
                a.record()
                graphs[0].replay()
                b.record()
                graphs[1].replay()
                c.record()
            events.append((a, b, c))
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
                branch=branch,
                batch=batch,
                forward_ms=fwd,
                backward_ms=bwd,
                total_ms=total,
                replay=replay,
                peak_mib=None if replay else max(peaks),
                samples_ms=samples,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=("reference", "production"), default=["reference", "production"])
    parser.add_argument("--replay", action="store_true", help="Measure CUDA graph replay after warmup")
    args = parser.parse_args()
    for branch in ("mlp", "specialized", "shared"):
        torch.compiler.reset()
        for grid in (8, 14, 16):
            for case in args.cases:
                with torch.cuda.stream(torch.cuda.Stream() if args.replay else None):
                    measure(grid, branch, case, args.replay)
