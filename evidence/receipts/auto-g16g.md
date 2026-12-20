# MLX automatic dispatch on Mac mini with Apple M4

Apple M4 (`applegpu_g16g`), macOS 27.0.1, MLX 0.32.5.
[Raw pairs](auto-g16g.json) from Python and kernel source SHA-256
`a61915feeb8bf73b442be39b94ea1e903612bbc3b5b4ff04e3cde22853d08b74`.

| Operation | Baseline, median µs (range) | Auto, median µs (range) | Median change | Auto wins |
| --- | ---: | ---: | ---: | ---: |
| BF16 vocabulary projection and sampling | 3706.23 (3657.14–3941.88) | 3338.27 (3295.44–3508.73) | −9.93% | 40/40 |
| Paged attention, 8192 tokens | 951.70 (797.11–1125.80) | 490.95 (476.01–536.50) | −48.41% | 40/40 |

Each row compares two MetalInfer paths on the same synthetic inputs with 40
alternating AB and BA pairs under both Metal locks. Host time includes
dispatch, temporary allocations and one `mx.eval` per queue. Values are
amortized per call. Compilation and warmup are excluded. The measurements
cover these operations only. They do not measure full-model throughput.

## Vocabulary projection and sampling

Both arms use the same BF16 weight matrix of shape `[151936, 1024]` and
four distinct hidden rows drawn with MLX seed 142. Each queue contains four
independent single-row projections, each followed by an FP32 cast and
`sample_topkp_gpu` with k=40, p=0.95 and temperature 0.7. The baseline uses
`selection="full"`. Auto selects parallel probability sums with bounded
top-k selection. Token IDs stay on the GPU during timing.

At seed 42 and positions 100 through 103, auto, parallel, full and the host
sampler all returned `[126263, 29622, 112501, 82410]`. Repeats of
[sampling alone](topk-adaptive-g16g.md) showed unstable latency. The result
above covers projection through selection together.

## Paged attention

Both arms use resident BF16 pages with 16 tokens per page, batch 1,
48 query heads, 8 KV heads and head dimension 128. The live context fills
the 8192-token table. The queue contains 12 calls. The baseline uses
`splits=1`. Auto matches explicit `splits=4` exactly and uses 99,840 bytes
of FP32 scratch. The largest absolute error across the two paths against
gathered MLX SDPA was 0.000031. See the [split sweep](paged-g16g.md)
for other layouts and slower partition counts.

## Reproduction

Run from the repository root with exclusive GPU access.

```bash
./scripts/verify.sh
uv run --locked metalinfer tune --op auto --lock /tmp/enginetailor-metal.lock
```
