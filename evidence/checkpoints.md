# Local checkpoint measurements

Each link opens the raw 40-pair AB/BA receipt for that row. Values are
warm median wall time. Except for the Mac mini section, runs use Apple
M5 Ultra (`applegpu_g17d`), macOS 27.2.1,
MLX 0.32.5 and MLX-LM 0.32.2 for the MLX probes or PyTorch 2.15.0
for the MPS probes. Each comparison uses the
same local weights in both arms. Inputs are synthetic unless a text
prompt is specified. A negative change
means less time. **†** marks an inconclusive comparison under the rule of
at least 30 wins and a 5% lower median. All changes use the two arms of
one receipt. See [reproduction steps](../doc/local-models.md) and the
[measurement contract](../doc/measure.md).

## Mac mini M4 text generation

These measurements use Apple M4 (`applegpu_g16g`), macOS 27.0.1, MLX
0.32.5 and MLX-LM 0.32.2. Both arms run all language layers using the
same frozen checkpoint. Batch size is one. Model and tokenizer loading
are outside timing. Each request runs
`generate_step` through a fixed number of outputs, including lookahead
and final synchronization. Generated IDs, per-step log probabilities
and final cache tensors matched exactly.

The packed Qwen3 comparisons used source `a0cd25803563` and harness
`73a13a04253c`. The sampling-only and prefix tables used the earlier
source `1524c1e34825` and harness `71e3bc03496f`. Each percentage uses
only the two arms of its own receipt. All rows used guard `878c2047d8df`.

### Qwen3-0.6B with lossless BF16 weights

On this M4, [`optimize(model, pack=True)`](../doc/local-models.md#pack-frozen-bf16-projections)
prepares the gate and up projections of all 28 layers and the tied
vocabulary matrix. The original weights remain available for prefill.
Storage shows retained bytes and the peak increase in active MLX memory
above the loaded model. Each arm starts with an empty cache.

The first row compares stock MLX-LM with MetalInfer full sorting against
the prepared view with automatic sampling. It includes encoding the
[Chinese question](../doc/local-models.md#measure-raw-text-through-decoded-output)
and decoding all 32 output IDs. The [phase measurements](receipts/qwen3_g16g_sampled_optimized_p23_n32_textc845fcc14dc7_w010ee864aad3.md)
show a median first ID at 47.50 ms versus 45.09 ms. Subsequent output
rose from 73.94 to 88.57 tokens/s. The greedy controls isolate the model
change on 128 synthetic IDs. Only the last row includes packing in each
timed request.

| Request · prompt → outputs · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Text, prepared weights and auto sampling · 23 → 32 · 488.76 MiB / 508.77 MiB](receipts/qwen3_g16g_sampled_optimized_p23_n32_textc845fcc14dc7_w010ee864aad3.json) | 476.84 | 405.10 | -15.04% | 40/40 |
| [Greedy, prepared weights · 128 → 32 · 488.76 MiB / 508.77 MiB](receipts/qwen3_g16g_packed_stock_p128_n32_w67fe922338ff.json) | 492.99 | 431.38 | -12.50% | 40/40 |
| [Greedy, prepare per request · 128 → 32 · 488.76 MiB / 508.77 MiB](receipts/qwen3_g16g_packed_once_p128_n32_w67fe922338ff.json) | 491.36 | 449.46 | -8.53% | 40/40 |

### Sampling alone on the original model

Both arms encode the [same Chinese question](../doc/local-models.md#measure-raw-text-through-decoded-output)
and decode the generated IDs. The benchmark uses the checkpoint tokenizer
without a chat template, extra special tokens or EOS stopping. It compares
MetalInfer full sorting with automatic bounded selection at k=20, p=0.95,
temperature 0.6 and seed 42. Each JSON includes raw first-ID and subsequent
emission times. The Markdown beside it reports their medians and ranges.

| Model · prompt → outputs | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B BF16 · 23 → 32](receipts/qwen3_stock_g16g_sampled_p23_n32_textc845fcc14dc7_w010ee864aad3.json) † | 490.31 | 477.73 | -2.57% | 38/40 |
| [Clef Flash 4-bit · 19 → 32](receipts/qwen3_5_q4g64_stock_g16g_sampled_p19_n32_textc845fcc14dc7_w284cc16dfbcf.json) † | 1794.00 | 1777.63 | -0.91% | 36/40 |
| [Clef Flash 4-bit · 19 → 16](receipts/qwen3_5_q4g64_stock_g16g_sampled_p19_n16_textc845fcc14dc7_w284cc16dfbcf.json) † | 1007.93 | 999.58 | -0.83% | 29/40 |

### Fixed input length

This repeats the sampler comparison with 128 consecutive synthetic IDs
from zero. Encoding and decoding text are excluded.

| Model · prompt → outputs | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B BF16 · 128 → 32](receipts/qwen3_stock_g16g_sampled_p128_n32_w67fe922338ff.json) † | 519.72 | 508.25 | -2.21% | 37/40 |
| [Clef Flash 4-bit · 128 → 16](receipts/qwen3_5_q4g64_stock_g16g_sampled_p128_n16_we3d50960af12.json) † | 1404.94 | 1395.11 | -0.70% | 30/40 |

### Repeated prefix

Both arms return greedy IDs for the same 513 synthetic prompt IDs.
The baseline starts empty. The candidate forks a snapshot of the first
512 IDs and processes the one remaining ID. This avoids repeating the
512-token prefill. The table includes the fork and lists retained cache
storage. It excludes the initial snapshot build and applies only to
requests sharing that prefix.

| Model · prompt → outputs · cache | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B BF16 · 513 → 32 · 56.00 MiB](receipts/qwen3_stock_g16g_prefix_p513_n32_shared512_w67fe922338ff.json) | 624.70 | 470.88 | -24.62% | 40/40 |
| [Clef Flash 4-bit · 513 → 16 · 65.12 MiB](receipts/qwen3_5_q4g64_stock_g16g_prefix_p513_n16_shared512_we3d50960af12.json) | 3121.97 | 839.26 | -73.12% | 40/40 |

## Warm text requests

Stock MLX-LM and the optional MetalInfer inference view both run
`generate_step`, batch size 1, BF16, prompt IDs `arange(L)`, fresh cache
and greedy decoding. The measured request includes prompt processing,
lookahead, stream synchronization and ID checking. It excludes tokenization,
loading, compilation, warmup and EOS stopping. Every greedy ID, per-step
log probability and final cache tensor matched. D3-Lite uses its Qwen3.5
text backbone only. MiniCPM5-2B uses its checkpoint's Llama implementation.
The OCR and ASR rows measure the language backbone with synthetic IDs.
They exclude image and audio processing. These are complete text request timings. They do not measure an individual kernel
or isolate token throughput.

| Model · prompt → outputs | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 32 → 32](receipts/qwen3_5_generate_p32_n32.json) | 107.08 | 93.00 | -13.14% | 40/40 |
| [Qwen3.5-0.8B · 2048 → 32](receipts/qwen3_5_generate_p2048_n32.json) | 158.77 | 136.31 | -14.15% | 40/40 |
| [Qwen3.5-0.8B · 128 → 128](receipts/qwen3_5_generate_p128_n128.json) | 406.18 | 353.00 | -13.09% | 40/40 |
| [D3-Lite text · 32 → 32](receipts/d3_text_generate_p32_n32.json) | 105.99 | 92.92 | -12.34% | 40/40 |
| [D3-Lite text · 2048 → 32](receipts/d3_text_generate_p2048_n32.json) | 156.65 | 136.30 | -12.99% | 40/40 |
| [MiniCPM5-2B · 32 → 32](receipts/minicpm5_2b_generate_p32_n32.json) | 245.32 | 215.01 | -12.36% | 40/40 |
| [MiniCPM5-2B · 2048 → 32](receipts/minicpm5_2b_generate_p2048_n32.json) | 332.33 | 312.86 | -5.86% | 40/40 |
| [Qwen3-0.6B · 32 → 32](receipts/qwen3_generate_p32_n32.json) † | 87.68 | 85.78 | -2.17% | 40/40 |
| [Qwen3-0.6B · 128 → 128](receipts/qwen3_generate_p128_n128.json) † | 336.37 | 328.44 | -2.36% | 40/40 |
| [MiniCPM-OCR-1.0 text · 32 → 32](receipts/minicpm_ocr_text_generate_p32_n32.json) | 106.10 | 92.98 | -12.36% | 40/40 |
| [MiniCPM-OCR-1.0 text · 2048 → 32](receipts/minicpm_ocr_text_generate_p2048_n32.json) | 156.72 | 136.28 | -13.04% | 40/40 |
| [Qwen3-ASR-1.7B text · 32 → 32](receipts/qwen3_asr_text_generate_p32_n32.json) | 193.94 | 169.31 | -12.70% | 40/40 |
| [Qwen3-ASR-1.7B text · 2048 → 32](receipts/qwen3_asr_text_generate_p2048_n32.json) | 267.49 | 243.61 | -8.93% | 40/40 |

### Lossless BF16 projections

The packed view prepares extra copies of eligible single-token projections.
All vocabulary logits remain available. The two memory columns in each
label give the persistent packed bytes and the peak increase in active MLX
memory during preparation. Both exclude the original model. Neither counts
the allocator's free cache or host memory. Packing is outside the timed
interval unless the comparison explicitly includes it. Complete requests check every ID, log probability and final cache
tensor. See [how to enable packing](../doc/local-models.md#pack-frozen-bf16-projections).

The first comparison measures the packed view against stock MLX-LM with
the same fresh-cache greedy request as above.

| Stock vs packed · prompt → outputs · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 32 → 32 · 856.51 MiB / 887.60 MiB](receipts/qwen3_5_packed_stock_p32_n32.json) | 107.09 | 83.38 | -22.14% | 40/40 |
| [Qwen3.5-0.8B · 2048 → 32 · 856.51 MiB / 887.60 MiB](receipts/qwen3_5_packed_stock_p2048_n32.json) | 154.10 | 124.68 | -19.09% | 40/40 |
| [D3-Lite text · 32 → 32 · 856.37 MiB / 887.41 MiB](receipts/d3_text_packed_stock_p32_n32.json) | 106.14 | 84.21 | -20.66% | 40/40 |
| [D3-Lite text · 2048 → 32 · 856.37 MiB / 887.41 MiB](receipts/d3_text_packed_stock_p2048_n32.json) | 152.58 | 124.87 | -18.16% | 40/40 |
| [MiniCPM5-2B · 32 → 32 · 1950.54 MiB / 1982.85 MiB](receipts/minicpm5_2b_packed_stock_p32_n32.json) | 246.49 | 195.32 | -20.76% | 40/40 |
| [MiniCPM5-2B · 2048 → 32 · 1950.54 MiB / 1982.85 MiB](receipts/minicpm5_2b_packed_stock_p2048_n32.json) | 332.46 | 291.75 | -12.24% | 40/40 |
| [MiniCPM-OCR-1.0 text · 32 → 32 · 856.92 MiB / 888.08 MiB](receipts/minicpm_ocr_text_packed_stock_p32_n32.json) | 106.25 | 83.99 | -20.95% | 40/40 |
| [MiniCPM-OCR-1.0 text · 2048 → 32 · 856.92 MiB / 888.08 MiB](receipts/minicpm_ocr_text_packed_stock_p2048_n32.json) | 154.83 | 126.36 | -18.38% | 40/40 |
| [Qwen3-ASR-1.7B text · 32 → 32 · 1496.38 MiB / 1533.86 MiB](receipts/qwen3_asr_text_packed_stock_p32_n32.json) | 197.27 | 148.91 | -24.51% | 40/40 |
| [Qwen3-ASR-1.7B text · 2048 → 32 · 1496.38 MiB / 1533.86 MiB](receipts/qwen3_asr_text_packed_stock_p2048_n32.json) | 273.99 | 230.77 | -15.77% | 40/40 |

These pairs **include packing on each request**. Both arms start from
the same loaded model. The candidate constructs the packed view inside
each timed call. The baseline is stock MLX-LM. Compilation and loading
are excluded. This comparison applies to a one-off request where no
prepared view exists. MLX-LM clears cached allocations during generation.
On 32 → 32 requests, Qwen3.5, D3-Lite and OCR preparation varied with
the order of the two arms. Their median changes did not meet the
paired win requirement.

| Stock vs prepare and run · prompt → outputs · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 32 → 32 · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_packed_once_p32_n32.json) † | 109.14 | 98.47 | -9.78% | 25/40 |
| [Qwen3.5-0.8B · 128 → 128 · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_packed_once_p128_n128.json) | 409.94 | 332.93 | -18.78% | 40/40 |
| [D3-Lite text · 32 → 32 · 856.37 MiB / 872.14 MiB](receipts/d3_text_packed_once_p32_n32.json) † | 108.25 | 99.51 | -8.07% | 20/40 |
| [D3-Lite text · 128 → 128 · 856.37 MiB / 872.14 MiB](receipts/d3_text_packed_once_p128_n128.json) | 405.71 | 335.61 | -17.28% | 40/40 |
| [MiniCPM5-2B · 32 → 32 · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_packed_once_p32_n32.json) | 249.12 | 218.11 | -12.45% | 40/40 |
| [MiniCPM5-2B · 128 → 128 · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_packed_once_p128_n128.json) | 947.37 | 780.66 | -17.60% | 40/40 |
| [MiniCPM-OCR-1.0 text · 32 → 32 · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_packed_once_p32_n32.json) † | 108.55 | 100.21 | -7.69% | 20/40 |
| [MiniCPM-OCR-1.0 text · 128 → 128 · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_packed_once_p128_n128.json) | 405.95 | 336.20 | -17.18% | 40/40 |
| [Qwen3-ASR-1.7B text · 32 → 32 · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_packed_once_p32_n32.json) | 196.15 | 167.51 | -14.60% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 128 · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_packed_once_p128_n128.json) | 754.16 | 590.62 | -21.68% | 40/40 |

The next rows time **preparation alone** on the loaded matrices.
The baseline constructs each projection individually. The candidate
uses `LosslessBF16.prepare_many`. Both arms include allocation and
synchronization. The projections retained the same number of bytes
and produced identical outputs for every test vector. The label
shows the batched peak, with the separate peak in the raw receipt.

| Individual vs batch · projections · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 61 · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_pack_prepare.json) | 22.08 | 3.84 | -82.61% | 40/40 |
| [D3-Lite text · 61 · 856.37 MiB / 872.14 MiB](receipts/d3_text_pack_prepare.json) | 22.11 | 3.86 | -82.56% | 40/40 |
| [MiniCPM5-2B · 43 · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_pack_prepare.json) | 21.60 | 6.70 | -68.98% | 40/40 |
| [MiniCPM-OCR-1.0 text · 61 · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_pack_prepare.json) | 22.06 | 3.87 | -82.47% | 40/40 |
| [Qwen3-ASR-1.7B text · 29 · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_pack_prepare.json) | 15.07 | 5.17 | -65.66% | 40/40 |

The next comparison isolates packing. The baseline runs the same
MetalInfer operator substitutions on the original BF16 layout. Each
request has 32 prompt IDs and 32 greedy outputs.

| Unpacked view vs packed view · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 856.51 MiB / 887.60 MiB](receipts/qwen3_5_packed_p32_n32.json) | 92.95 | 83.54 | -10.12% | 40/40 |
| [D3-Lite text · 856.37 MiB / 887.41 MiB](receipts/d3_text_packed_p32_n32.json) | 93.11 | 83.51 | -10.31% | 40/40 |
| [MiniCPM5-2B · 1950.54 MiB / 1982.85 MiB](receipts/minicpm5_2b_packed_p32_n32.json) | 213.56 | 195.41 | -8.50% | 40/40 |
| [MiniCPM-OCR-1.0 text · 856.92 MiB / 888.08 MiB](receipts/minicpm_ocr_text_packed_p32_n32.json) | 93.07 | 83.55 | -10.23% | 40/40 |
| [Qwen3-ASR-1.7B text · 1496.38 MiB / 1533.86 MiB](receipts/qwen3_asr_text_packed_p32_n32.json) | 171.67 | 147.47 | -14.10% | 40/40 |

The last comparison isolates the full output projection, including
dispatch and evaluation. Each sample queues 32 calls on the last precomputed
hidden row for 128 synthetic prompt IDs. The reference uses an ordinary
MLX BF16 matrix-vector product. All logits match at the first, middle and
last prompt positions. The Qwen3-0.6B projection is available as an operator.
The M5 Ultra keeps the original output projection for complete Qwen3-0.6B requests.

| Full logits · retained / peak | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 374.54 MiB / 404.97 MiB](receipts/qwen3_5_packed_logits_p128.json) | 478.36 | 409.57 | -14.38% | 40/40 |
| [D3-Lite text · 374.42 MiB / 404.85 MiB](receipts/d3_text_packed_logits_p128.json) | 474.63 | 408.73 | -13.88% | 40/40 |
| [MiniCPM5-2B · 394.12 MiB / 426.10 MiB](receipts/minicpm5_2b_packed_logits_p128.json) | 498.52 | 411.54 | -17.45% | 40/40 |
| [Qwen3-0.6B · 229.21 MiB / 247.88 MiB](receipts/qwen3_packed_logits_p128.json) | 286.53 | 245.28 | -14.40% | 40/40 |
| [MiniCPM-OCR-1.0 text · 375.04 MiB / 405.52 MiB](receipts/minicpm_ocr_text_packed_logits_p128.json) | 477.30 | 409.69 | -14.17% | 40/40 |
| [Qwen3-ASR-1.7B text · 458.10 MiB / 495.33 MiB](receipts/qwen3_asr_text_packed_logits_p128.json) | 600.02 | 501.77 | -16.37% | 40/40 |

### Reuse resident weights

The shared layout reads exceptional groups from the original frozen
BF16 weights. Each group of 128 elements uses 193 additional bytes
regardless of the exponent range. The two memory figures on each line
give extra packed bytes and the peak increase in active MLX memory for
the shared layout. Both exclude the original model. The receipts also
record the independent layout's storage and peak for the first two
comparisons. See [usage and commands](../doc/local-models.md#reuse-resident-weights).

First compare batch preparation with independent raw groups against
batch preparation with shared sources. The inputs are the same loaded
matrices. Both arms allocate, dispatch and synchronize. We compare
every projection on a seeded BF16 vector. Neither arm runs a request.

| Independent vs shared · projections · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 61 · 836.08 MiB / 836.28 MiB](receipts/qwen3_5_shared_prepare.json) | 4.92 | 2.37 | -51.87% | 40/40 |
| [D3-Lite text · 61 · 836.08 MiB / 836.28 MiB](receipts/d3_text_shared_prepare.json) | 5.01 | 2.43 | -51.41% | 40/40 |
| [MiniCPM5-2B · 43 · 1904.37 MiB / 1904.38 MiB](receipts/minicpm5_2b_shared_prepare.json) | 8.19 | 4.86 | -40.72% | 40/40 |
| [MiniCPM-OCR-1.0 text · 61 · 835.76 MiB / 835.98 MiB](receipts/minicpm_ocr_text_shared_prepare.json) | 4.98 | 2.43 | -51.23% | 40/40 |
| [Qwen3-ASR-1.7B text · 29 · 1460.69 MiB / 1460.70 MiB](receipts/qwen3_asr_text_shared_prepare.json) | 5.28 | 3.62 | -31.42% | 40/40 |

The next comparison uses those two prepared views with identical
operators and a fresh prompt cache. It excludes preparation and tests
whether the layout change affects warm greedy requests. Both request
comparisons check all IDs, per-step log probabilities and final cache
tensors, using the same timing boundary as the warm text results.

| Independent vs shared · prompt → outputs · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 32 → 32 · 836.08 MiB / 836.28 MiB](receipts/qwen3_5_shared_warm_p32_n32.json) † | 85.53 | 85.32 | -0.24% | 28/40 |
| [D3-Lite text · 32 → 32 · 836.08 MiB / 836.28 MiB](receipts/d3_text_shared_warm_p32_n32.json) † | 85.36 | 85.46 | +0.11% | 16/40 |
| [MiniCPM5-2B · 32 → 32 · 1904.37 MiB / 1904.38 MiB](receipts/minicpm5_2b_shared_warm_p32_n32.json) † | 198.20 | 199.93 | +0.87% | 6/40 |
| [MiniCPM-OCR-1.0 text · 32 → 32 · 835.76 MiB / 835.98 MiB](receipts/minicpm_ocr_text_shared_warm_p32_n32.json) † | 85.68 | 85.69 | +0.01% | 16/40 |
| [Qwen3-ASR-1.7B text · 32 → 32 · 1460.69 MiB / 1460.70 MiB](receipts/qwen3_asr_text_shared_warm_p32_n32.json) † | 148.45 | 148.72 | +0.18% | 12/40 |

For a single request on a loaded checkpoint, the next comparison
includes preparing a new shared layout on each candidate call. The
baseline uses stock MLX-LM without any packing. MLX-LM clears cached
allocations during generation. On short requests the cost of new
allocations can depend on the preceding arm. Both AB and BA orders
are present in the raw samples.

| Stock vs prepare and run · prompt → outputs · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 32 → 32 · 836.08 MiB / 836.28 MiB](receipts/qwen3_5_shared_once_p32_n32.json) | 110.92 | 103.46 | -6.73% | 39/40 |
| [D3-Lite text · 32 → 32 · 836.08 MiB / 836.28 MiB](receipts/d3_text_shared_once_p32_n32.json) | 109.31 | 96.07 | -12.11% | 40/40 |
| [MiniCPM5-2B · 32 → 32 · 1904.37 MiB / 1904.38 MiB](receipts/minicpm5_2b_shared_once_p32_n32.json) | 254.77 | 223.33 | -12.34% | 40/40 |
| [MiniCPM-OCR-1.0 text · 32 → 32 · 835.76 MiB / 835.98 MiB](receipts/minicpm_ocr_text_shared_once_p32_n32.json) | 108.71 | 94.20 | -13.34% | 40/40 |
| [Qwen3-ASR-1.7B text · 32 → 32 · 1460.69 MiB / 1460.70 MiB](receipts/qwen3_asr_text_shared_once_p32_n32.json) | 199.51 | 169.22 | -15.19% | 40/40 |

### Requests with seeded sampling

Both arms use the same MetalInfer inference view. The baseline uses
MetalInfer's full sort. The candidate uses the auto-selected sampler.
Each request processes 128 IDs, then returns 32 IDs with seed 42, k=20,
p=0.95 and temperature 0.6. All IDs, per-step log probabilities and final
cache tensors matched. The timing includes MLX-LM lookahead. These pairs
isolate the sampling change within a request. They use a different baseline
from the greedy requests above.

| Model · prompt → outputs | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 128 → 32](receipts/qwen3_5_sampled_p128_n32.json) | 110.00 | 97.34 | -11.52% | 40/40 |
| [D3-Lite text · 128 → 32](receipts/d3_text_sampled_p128_n32.json) | 110.52 | 97.97 | -11.35% | 40/40 |
| [MiniCPM5-2B · 128 → 32](receipts/minicpm5_2b_sampled_p128_n32.json) † | 234.72 | 228.13 | -2.81% | 40/40 |
| [Qwen3-0.6B · 128 → 32](receipts/qwen3_sampled_p128_n32.json) | 99.57 | 90.79 | -8.82% | 40/40 |
| [MiniCPM-OCR-1.0 text · 128 → 32](receipts/minicpm_ocr_text_sampled_p128_n32.json) | 110.17 | 98.02 | -11.04% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 32](receipts/qwen3_asr_text_sampled_p128_n32.json) † | 182.93 | 175.20 | -4.22% | 40/40 |

These pairs keep the same inference view, seed, starting position and
temperature. They exercise the wider block merge with the indicated
k and p. The control sorts the complete vocabulary. Both arms return
identical IDs, per-step log probabilities and final cache states.

| Model · prompt → outputs · k / p | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · 128 → 32 · 64 / 0.95](receipts/d3_text_sampled_p128_n32_k64_p95.json) | 110.91 | 98.94 | -10.79% | 40/40 |
| [MiniCPM5-2B · 128 → 32 · 64 / 0.95](receipts/minicpm5_2b_sampled_p128_n32_k64_p95.json) † | 234.98 | 228.22 | -2.88% | 40/40 |
| [MiniCPM-OCR-1.0 text · 128 → 32 · 64 / 0.95](receipts/minicpm_ocr_text_sampled_p128_n32_k64_p95.json) | 110.11 | 98.84 | -10.23% | 40/40 |
| [Clef Flash 4-bit · 128 → 32 · 64 / 0.95](receipts/qwen3_5_q4g64_sampled_p128_n32_k64_p95.json) | 231.18 | 218.41 | -5.53% | 40/40 |
| [Qwen3.5-0.8B · 128 → 32 · 64 / 0.95](receipts/qwen3_5_sampled_p128_n32_k64_p95.json) | 110.60 | 98.16 | -11.25% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 32 · 64 / 0.95](receipts/qwen3_asr_text_sampled_p128_n32_k64_p95.json) † | 185.63 | 177.91 | -4.16% | 40/40 |
| [Qwen3-0.6B · 128 → 32 · 64 / 0.95](receipts/qwen3_sampled_p128_n32_k64_p95.json) | 99.91 | 91.64 | -8.28% | 40/40 |

### Combined sampled requests

The following pairs measure the full request with several changes enabled
together. The control runs stock MLX-LM with MetalInfer's full-sort
sampler. The candidate uses the optimized view, its qualified lossless
projections and automatic sampling. Both use seed 42, absolute position
equal to the full prompt length, temperature 0.6, k=20 and p=0.95.
Every output ID, per-step log probability and final cache tensor matched.
Each pair measures the same token sequence and includes the MLX-LM
lookahead. The results apply to the complete configuration. Use the
preceding table to isolate sampling.

The first set processes 128 input IDs and generates 32 outputs with a
fresh cache. Preparation is excluded. Sizes show extra persistent packed
storage and the peak active memory increase during preparation. Qwen3
keeps the ordinary BF16 layout.

| Model · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_sampled_optimized_p128_n32.json) | 122.89 | 89.45 | -27.21% | 40/40 |
| [D3-Lite text · 856.37 MiB / 872.14 MiB](receipts/d3_text_sampled_optimized_p128_n32.json) | 121.95 | 89.39 | -26.69% | 40/40 |
| [MiniCPM5-2B · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_sampled_optimized_p128_n32.json) | 260.12 | 207.93 | -20.06% | 40/40 |
| [Qwen3-0.6B · unpacked](receipts/qwen3_sampled_optimized_p128_n32.json) | 101.94 | 91.02 | -10.72% | 40/40 |
| [MiniCPM-OCR-1.0 text · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_sampled_optimized_p128_n32.json) | 121.89 | 89.90 | -26.25% | 40/40 |
| [Qwen3-ASR-1.7B text · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_sampled_optimized_p128_n32.json) | 205.42 | 153.58 | -25.24% | 40/40 |

In the second set, the reference prefills 2080 IDs from scratch.
The candidate forks a prepared 2048-ID prefix and processes the 32-ID
suffix. Both produce 32 sampled outputs. The table excludes building the
prefix and packing weights. It includes the fork and shows the prefix
cache size separately. The setup is useful for repeated prompts.

| Model · retained / peak · prefix | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 856.51 MiB / 872.33 MiB · 42.63 MiB](receipts/qwen3_5_sampled_optimized_p2080_n32_shared2048.json) | 174.66 | 88.67 | -49.23% | 40/40 |
| [D3-Lite text · 856.37 MiB / 872.14 MiB · 42.63 MiB](receipts/d3_text_sampled_optimized_p2080_n32_shared2048.json) | 173.03 | 88.14 | -49.06% | 40/40 |
| [MiniCPM5-2B · 1950.54 MiB / 1966.81 MiB · 84.00 MiB](receipts/minicpm5_2b_sampled_optimized_p2080_n32_shared2048.json) | 355.17 | 214.73 | -39.54% | 40/40 |
| [Qwen3-0.6B · unpacked · 224.00 MiB](receipts/qwen3_sampled_optimized_p2080_n32_shared2048.json) | 154.92 | 104.55 | -32.51% | 40/40 |
| [MiniCPM-OCR-1.0 text · 856.92 MiB / 872.80 MiB · 42.63 MiB](receipts/minicpm_ocr_text_sampled_optimized_p2080_n32_shared2048.json) | 173.30 | 88.52 | -48.92% | 40/40 |
| [Qwen3-ASR-1.7B text · 1496.38 MiB / 1525.70 MiB · 224.00 MiB](receipts/qwen3_asr_text_sampled_optimized_p2080_n32_shared2048.json) | 290.55 | 165.07 | -43.18% | 40/40 |

The next pairs combine bounded sampling with the optimized inference
view and lossless preparation where eligible. Each side has a fresh
cache, seed 42, temperature 0.6 and the k and p shown. The control uses
stock MLX-LM with MetalInfer full sorting. Preparation is excluded.

| Model · prompt → outputs · k / p · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · 128 → 32 · 64 / 0.95 · 856.37 MiB / 872.14 MiB](receipts/d3_text_sampled_optimized_p128_n32_k64_p95.json) | 122.72 | 90.96 | -25.88% | 40/40 |
| [MiniCPM5-2B · 128 → 32 · 64 / 0.95 · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_sampled_optimized_p128_n32_k64_p95.json) | 262.97 | 213.67 | -18.75% | 40/40 |
| [MiniCPM-OCR-1.0 text · 128 → 32 · 64 / 0.95 · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_sampled_optimized_p128_n32_k64_p95.json) | 121.67 | 90.25 | -25.82% | 40/40 |
| [Clef Flash 4-bit · 128 → 32 · 64 / 0.95 · unpacked](receipts/qwen3_5_q4g64_sampled_optimized_p128_n32_k64_p95.json) | 244.99 | 220.47 | -10.01% | 40/40 |
| [Qwen3.5-0.8B · 128 → 32 · 64 / 0.95 · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_sampled_optimized_p128_n32_k64_p95.json) | 122.94 | 90.03 | -26.77% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 32 · 64 / 0.95 · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_sampled_optimized_p128_n32_k64_p95.json) | 206.21 | 154.99 | -24.84% | 40/40 |
| [Qwen3-0.6B · 128 → 32 · 64 / 0.95 · unpacked](receipts/qwen3_sampled_optimized_p128_n32_k64_p95.json) | 101.72 | 91.41 | -10.13% | 40/40 |

### Greedy token ID without log probabilities

Both arms return an ID on the GPU. The baseline computes the full BF16
projection and MLX argmax. The candidate uses a 4-bit estimate for
1024-wide inputs and a 5-bit estimate at width 2048. It checks a
provisional winner and reprojects every remaining possible winner
from the same BF16 matrix. These cases
exclude one-time preparation, host ID readback and tokenizer work.
Storage is the size of the extra persistent tensors, excluding the original
output matrix and temporary buffers. For Qwen3-ASR the default groups
columns of the screening copy by standard deviation. The rows labeled
original order use `--no-group-columns`. Both layouts recheck winners
in the original order. Each receipt compares against its own full BF16
baseline.

The first comparison starts with the last hidden row for 128 prompt IDs.
Each sample queues 32 projections. The gate also checks the first and
middle positions of the prompt.

| Projection and selection · extra storage | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 145.18 MiB](receipts/qwen3_5_head_p128.json) | 486.01 | 233.42 | -51.97% | 40/40 |
| [D3-Lite text · 145.18 MiB](receipts/d3_text_head_p128.json) | 480.39 | 237.57 | -50.55% | 40/40 |
| [MiniCPM5-2B · 184.03 MiB](receipts/minicpm5_2b_head_p128.json) | 499.61 | 260.86 | -47.79% | 40/40 |
| [Qwen3-0.6B · 88.93 MiB](receipts/qwen3_head_p128.json) | 292.92 | 147.17 | -49.76% | 40/40 |
| [MiniCPM-OCR-1.0 text · 145.05 MiB](receipts/minicpm_ocr_text_head_p128.json) | 481.40 | 241.18 | -49.90% | 40/40 |
| [Qwen3-ASR-1.7B text · grouped · 214.13 MiB](receipts/qwen3_asr_text_head_p128_grouped.json) | 592.73 | 292.79 | -50.60% | 40/40 |
| [Qwen3-ASR-1.7B text · original order · 214.12 MiB](receipts/qwen3_asr_text_head_p128.json) | 589.43 | 294.20 | -50.09% | 40/40 |

The second comparison times a sweep of eight independent single-row
projections at prompt positions 0, 18, 36, 54, 72, 90, 108 and 127.
Each sample queues four sweeps. The time is for one complete sweep,
including argmax. The selected ID matched at all eight positions.

| Eight projections · extra storage | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 145.18 MiB](receipts/qwen3_5_head_sweep_p128.json) | 3282.00 | 1942.71 | -40.81% | 40/40 |
| [D3-Lite text · 145.18 MiB](receipts/d3_text_head_sweep_p128.json) | 3211.80 | 1930.52 | -39.89% | 40/40 |
| [MiniCPM5-2B · 184.03 MiB](receipts/minicpm5_2b_head_sweep_p128.json) | 3904.19 | 2099.22 | -46.23% | 40/40 |
| [Qwen3-0.6B · 88.93 MiB](receipts/qwen3_head_sweep_p128.json) | 1960.05 | 1212.10 | -38.16% | 40/40 |
| [MiniCPM-OCR-1.0 text · 145.05 MiB](receipts/minicpm_ocr_text_head_sweep_p128.json) | 3259.54 | 2055.46 | -36.94% | 40/40 |
| [Qwen3-ASR-1.7B text · grouped · 214.13 MiB](receipts/qwen3_asr_text_head_sweep_p128_grouped.json) | 4446.29 | 2359.90 | -46.92% | 40/40 |
| [Qwen3-ASR-1.7B text · original order · 214.12 MiB](receipts/qwen3_asr_text_head_sweep_p128.json) | 4594.85 | 2394.51 | -47.89% | 40/40 |

The next comparison includes the full incremental forward pass on the
same inference view. Each call forks a 128-token prefix, processes token
128 and selects the next token. Each sample queues four independent
calls, amortized per call. The gate checks the chosen ID and every
updated cache tensor. Neither arm returns the log probabilities produced
by the generation API.

| Incremental step · extra storage | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 145.18 MiB](receipts/qwen3_5_head_step_p129.json) | 1.98 | 1.77 | -10.62% | 37/40 |
| [D3-Lite text · 145.18 MiB](receipts/d3_text_head_step_p129.json) | 1.95 | 1.75 | -10.04% | 35/40 |
| [MiniCPM5-2B · 184.03 MiB](receipts/minicpm5_2b_head_step_p129.json) | 4.28 | 4.03 | -6.03% | 40/40 |
| [Qwen3-0.6B · 88.93 MiB](receipts/qwen3_head_step_p129.json) | 2.43 | 2.26 | -7.19% | 30/40 |
| [MiniCPM-OCR-1.0 text · 145.05 MiB](receipts/minicpm_ocr_text_head_step_p129.json) | 1.91 | 1.74 | -9.08% | 36/40 |
| [Qwen3-ASR-1.7B text · grouped · 214.13 MiB](receipts/qwen3_asr_text_head_step_p129_grouped.json) | 3.03 | 2.67 | -11.86% | 40/40 |
| [Qwen3-ASR-1.7B text · original order · 214.12 MiB](receipts/qwen3_asr_text_head_step_p129.json) | 2.90 | 2.61 | -10.14% | 40/40 |

With a 2048-token prefix, the single incremental input is ID 2048.
Both arms use the same cache capacity and the same inference view.
The storage column still counts the additional projection tensors only.

| Longer prefix step · extra storage | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 145.18 MiB](receipts/qwen3_5_head_step_p2049.json) | 2.06 | 1.84 | -10.94% | 40/40 |
| [D3-Lite text · 145.18 MiB](receipts/d3_text_head_step_p2049.json) | 1.99 | 1.80 | -9.56% | 40/40 |
| [MiniCPM5-2B · 184.03 MiB](receipts/minicpm5_2b_head_step_p2049.json) | 4.50 | 4.25 | -5.66% | 40/40 |
| [Qwen3-0.6B · 88.93 MiB](receipts/qwen3_head_step_p2049.json) | 2.59 | 2.46 | -5.27% | 34/40 |
| [MiniCPM-OCR-1.0 text · 145.05 MiB](receipts/minicpm_ocr_text_head_step_p2049.json) | 1.97 | 1.82 | -7.37% | 39/40 |
| [Qwen3-ASR-1.7B text · grouped · 214.13 MiB](receipts/qwen3_asr_text_head_step_p2049_grouped.json) | 3.86 | 3.62 | -6.25% | 40/40 |
| [Qwen3-ASR-1.7B text · original order · 214.12 MiB](receipts/qwen3_asr_text_head_step_p2049.json) † | 3.90 | 3.93 | +0.70% | 8/40 |

### Repeated requests with a fixed prefix

Both arms use the same inference view, prompt IDs 0 through 2079 and
32 greedy outputs. The baseline rebuilds the full prompt cache. The
candidate forks the state for 2048 IDs and processes the 32-token suffix.
Timing includes the fork, suffix, generation and synchronization. It
excludes the one-time preparation of the shared state. Each gate checks
every ID, log probability and final cache tensor. The cache size shown
counts the shared tensors, including capacity. It excludes working memory
for individual requests. These are warm reuse measurements.

| Model · shared cache | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 42.63 MiB](receipts/qwen3_5_prefix_p2080_n32_shared2048.json) | 137.23 | 95.16 | -30.66% | 40/40 |
| [D3-Lite text · 42.63 MiB](receipts/d3_text_prefix_p2080_n32_shared2048.json) | 137.96 | 94.89 | -31.22% | 40/40 |
| [MiniCPM5-2B · 84.00 MiB](receipts/minicpm5_2b_prefix_p2080_n32_shared2048.json) | 324.85 | 232.71 | -28.36% | 40/40 |
| [Qwen3-0.6B · 224.00 MiB](receipts/qwen3_prefix_p2080_n32_shared2048.json) | 137.46 | 104.04 | -24.31% | 40/40 |
| [MiniCPM-OCR-1.0 text · 42.63 MiB](receipts/minicpm_ocr_text_prefix_p2080_n32_shared2048.json) | 137.22 | 94.95 | -30.81% | 40/40 |
| [Qwen3-ASR-1.7B text · 224.00 MiB](receipts/qwen3_asr_text_prefix_p2080_n32_shared2048.json) | 253.46 | 185.97 | -26.63% | 40/40 |

### Extend a prepared prefix

These pairs time preparation of a reusable 2080-token cache. The baseline
prefills 2048 IDs then 32 more on the same inference view. The candidate
forks an existing 2048-token cache and prefills only the 32 new IDs.
The size is the parent's allocated cache, excluding the newly created
snapshot. Every final cache tensor and the next-token logits matched.
Preparation of the parent and decoding are outside this measurement.

| Model · shared cache | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 42.63 MiB](receipts/qwen3_5_prefix_extend_p2080_shared2048.json) | 42.21 | 4.10 | -90.29% | 40/40 |
| [D3-Lite text · 42.63 MiB](receipts/d3_text_prefix_extend_p2080_shared2048.json) | 42.22 | 4.11 | -90.25% | 40/40 |
| [MiniCPM5-2B · 84.00 MiB](receipts/minicpm5_2b_prefix_extend_p2080_shared2048.json) | 102.16 | 15.97 | -84.36% | 40/40 |
| [Qwen3-0.6B · 224.00 MiB](receipts/qwen3_prefix_extend_p2080_shared2048.json) | 37.53 | 9.77 | -73.96% | 40/40 |
| [MiniCPM-OCR-1.0 text · 42.63 MiB](receipts/minicpm_ocr_text_prefix_extend_p2080_shared2048.json) | 42.23 | 4.13 | -90.23% | 40/40 |
| [Qwen3-ASR-1.7B text · 224.00 MiB](receipts/qwen3_asr_text_prefix_extend_p2080_shared2048.json) | 71.78 | 11.51 | -83.96% | 40/40 |

### Single-substitution controls and prompt caches

The first two rows enable only one operator family throughout the request.
They are independent comparisons against stock. The prefill rows time
fresh cache creation and evaluation of the cache states. Parity also
checks the unused prompt logits.

| Workload | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5 · 32 → 32 · GDN only](receipts/qwen3_5_generate_p32_n32_gdn_only.json) † | 107.25 | 103.65 | -3.35% | 40/40 |
| [Qwen3.5 · 32 → 32 · dense only](receipts/qwen3_5_generate_p32_n32_mlp_only.json) † | 107.17 | 103.84 | -3.11% | 40/40 |
| [Qwen3.5 · cache prefill 2048](receipts/qwen3_5_prefill_p2048.json) | 40.89 | 37.96 | -7.16% | 40/40 |
| [D3-Lite text · cache prefill 2048](receipts/d3_text_prefill_p2048.json) | 42.20 | 38.00 | -9.95% | 40/40 |
| [MiniCPM-OCR text · cache prefill 2048](receipts/minicpm_ocr_text_prefill_p2048.json) | 42.20 | 37.98 | -10.01% | 40/40 |

## Uncapped top-p sampling

Use a 128-token prompt, temperature 1, p=0.95, no top-k filter, seed 42
and starting position 128. The extra Qwen3.5-0.8B weight set is identified
by its file suffix. Each comparison uses identical weights in both arms. See the [reproduction commands](../doc/local-models.md#uncapped-top-p).

The first comparison uses a precomputed BF16 log-probability row. The
reference expands the row to FP32 and performs a stable full sort. The
candidate sorts by byte and evaluates the nucleus in parallel. Every
sorted ID, the FP32 maximum and denominator and 32 seeded tokens agreed.
Measurements include dispatch, allocations and one evaluation per queue
of 32 calls, amortized per call. They exclude model execution, normalization
and host token readback.

| Model · vocabulary | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · V=248320](receipts/d3_text_nucleus_p128.json) | 962.23 | 124.48 | -87.06% | 40/40 |
| [MiniCPM5-2B · V=130560](receipts/minicpm5_2b_nucleus_p128.json) | 257.43 | 76.92 | -70.12% | 40/40 |
| [MiniCPM-OCR-1.0 text · V=248100](receipts/minicpm_ocr_text_nucleus_p128.json) | 457.31 | 127.53 | -72.11% | 40/40 |
| [Qwen3.5-0.8B · V=248320](receipts/qwen3_5_nucleus_p128.json) | 486.22 | 148.02 | -69.56% | 40/40 |
| [Qwen3.5-0.8B · e9e32c2b0cd6 · V=248320](receipts/qwen3_5_nucleus_p128_we9e32c2b0cd6.json) | 487.60 | 143.92 | -70.48% | 40/40 |
| [Clef Flash 4-bit · V=248320](receipts/qwen3_5_q4g64_nucleus_p128.json) | 454.41 | 124.90 | -72.51% | 40/40 |
| [Qwen3-ASR-1.7B text · V=151936](receipts/qwen3_asr_text_nucleus_p128.json) | 310.74 | 87.39 | -71.88% | 40/40 |
| [Qwen3-0.6B · V=151936](receipts/qwen3_nucleus_p128.json) | 310.16 | 86.58 | -72.09% | 40/40 |

The following pairs isolate the sampler on the same inference view.
Both arms use a fresh prompt cache and run the entire generation request,
including MLX-LM lookahead and ID checks. Only the sampling implementation
changes. The gate checks every ID, step log probability and cache tensor.

| Model · prompt → outputs | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · 128 → 32](receipts/d3_text_nucleus_request_p128_n32.json) | 236.78 | 112.23 | -52.60% | 40/40 |
| [MiniCPM5-2B · 128 → 32](receipts/minicpm5_2b_nucleus_request_p128_n32.json) † | 235.55 | 232.68 | -1.22% | 40/40 |
| [MiniCPM-OCR-1.0 text · 128 → 32](receipts/minicpm_ocr_text_nucleus_request_p128_n32.json) † | 110.82 | 110.84 | +0.01% | 19/40 |
| [Qwen3.5-0.8B · 128 → 32](receipts/qwen3_5_nucleus_request_p128_n32.json) † | 110.72 | 110.68 | -0.04% | 24/40 |
| [Qwen3.5-0.8B · e9e32c2b0cd6 · 128 → 32](receipts/qwen3_5_nucleus_request_p128_n32_we9e32c2b0cd6.json) † | 112.85 | 110.44 | -2.14% | 40/40 |
| [Clef Flash 4-bit · 128 → 32](receipts/qwen3_5_q4g64_nucleus_request_p128_n32.json) | 263.84 | 230.87 | -12.49% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 32](receipts/qwen3_asr_text_nucleus_request_p128_n32.json) † | 190.95 | 185.23 | -3.00% | 40/40 |
| [Qwen3-0.6B · 128 → 32](receipts/qwen3_nucleus_request_p128_n32.json) † | 100.89 | 98.82 | -2.05% | 40/40 |

The next pairs compare the full-sort control on stock MLX-LM against
the model view with automatic sampling. Eligible models use lossless
projections prepared before timing. The label gives additional retained
and peak storage. All IDs, log probabilities and cache tensors agreed.
These are complete requests with multiple substitutions.

| Model · prompt → outputs · optional storage | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · 128 → 32 · 856.37 MiB / 872.14 MiB](receipts/d3_text_nucleus_optimized_p128_n32.json) | 248.57 | 105.20 | -57.68% | 40/40 |
| [MiniCPM5-2B · 128 → 32 · 1950.54 MiB / 1966.81 MiB](receipts/minicpm5_2b_nucleus_optimized_p128_n32.json) | 264.28 | 217.24 | -17.80% | 40/40 |
| [MiniCPM-OCR-1.0 text · 128 → 32 · 856.92 MiB / 872.80 MiB](receipts/minicpm_ocr_text_nucleus_optimized_p128_n32.json) | 122.60 | 103.93 | -15.23% | 40/40 |
| [Qwen3.5-0.8B · 128 → 32 · 856.51 MiB / 872.33 MiB](receipts/qwen3_5_nucleus_optimized_p128_n32.json) | 123.44 | 103.69 | -16.00% | 40/40 |
| [Qwen3.5-0.8B · e9e32c2b0cd6 · 128 → 32 · 856.59 MiB / 872.42 MiB](receipts/qwen3_5_nucleus_optimized_p128_n32_we9e32c2b0cd6.json) | 125.50 | 104.13 | -17.03% | 40/40 |
| [Clef Flash 4-bit · 128 → 32](receipts/qwen3_5_q4g64_nucleus_optimized_p128_n32.json) | 276.81 | 232.94 | -15.85% | 40/40 |
| [Qwen3-ASR-1.7B text · 128 → 32 · 1496.38 MiB / 1525.70 MiB](receipts/qwen3_asr_text_nucleus_optimized_p128_n32.json) | 213.44 | 163.75 | -23.28% | 40/40 |
| [Qwen3-0.6B · 128 → 32](receipts/qwen3_nucleus_optimized_p128_n32.json) † | 103.87 | 99.76 | -3.96% | 40/40 |

## Clef Flash 4-bit

This Qwen3.5 checkpoint has 32 layers, width 4096 and 24 Gated DeltaNet
layers. It uses affine Q4 projections with 64 weights per group and BF16
scales, offsets and activations. Each GDN has 16 key and 32 value heads.
Both arms keep the original quantized projections. The inference view
fuses the GDN work between projections. No BF16 packing is used.

The greedy pairs start with an empty cache and include prompt processing.
The sampled pair uses full-sort sampling on stock MLX-LM versus automatic
selection on the view with identical random numbers, k=20, p=0.95 and
temperature 0.6. Prefill times cache construction alone and verifies every
prompt logit as well as all cache tensors.

| Workload | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Greedy · 32 → 32](receipts/qwen3_5_q4g64_generate_p32_n32.json) | 215.50 | 203.38 | -5.63% | 40/40 |
| [Greedy · 2048 → 32](receipts/qwen3_5_q4g64_generate_p2048_n32.json) † | 479.48 | 459.29 | -4.21% | 40/40 |
| [Sampled · 128 → 32](receipts/qwen3_5_q4g64_sampled_optimized_p128_n32.json) | 241.48 | 216.10 | -10.51% | 40/40 |
| [Cache prefill · 2048](receipts/qwen3_5_q4g64_prefill_p2048.json) † | 256.87 | 260.31 | +1.34% | 0/40 |

The following first-layer controls include all five projections. Each
call starts with the same 32-token history. At 128 input tokens the
fused path regressed. The one-token result does not generalize to
every prompt length.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [First GDN · L=1](receipts/qwen3_5_q4g64_gdn_p1.json) | 93.45 | 69.43 | -25.70% | 40/40 |
| [First GDN · L=128](receipts/qwen3_5_q4g64_gdn_p128.json) | 376.74 | 420.35 | +11.58% | 0/40 |
| [First GDN · L=2048](receipts/qwen3_5_q4g64_gdn_p2048.json) | 3310.94 | 2920.23 | -11.80% | 40/40 |

## GDN decode gate projections

With the same MetalInfer decode step on both sides, the baseline
projects A and B separately in MLX. The candidate computes both inside
the convolution stage. Each independent layer starts with the same
precomputed QKV, Z, history and state in both arms. The output projection
is excluded. Readout, convolution history and FP32 state matched exactly.
Qwen3.5-0.8B here uses a second local checkpoint (weight SHA-256 prefix
`9a52e9fb1552`). Its weights differ from the other 0.8B above
(`04b1c301231d`). Qwen4 uses compiled calls on both sides.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · second checkpoint · 18 layers](receipts/qwen3_5_gdn_gates_p1.json) | 341.81 | 225.48 | -34.03% | 40/40 |
| [D3-Lite text · 18 layers](receipts/d3_text_gdn_gates_p1.json) | 333.03 | 221.93 | -33.36% | 40/40 |
| [Clef Flash 4-bit · 24 layers](receipts/qwen3_5_q4g64_gdn_gates_p1.json) | 448.85 | 352.56 | -21.45% | 40/40 |
| [Qwen4 · 30 layers](receipts/qwen4_all30_r1_gdn_gates.json) | 502.13 | 388.33 | -22.66% | 40/40 |

For the following complete requests, both arms use the same inference
view without packing. Only the inline A/B projections change. All IDs,
per-step log probabilities and final cache tensors matched. None cleared
the adoption rule. The default view keeps separate gate projections.

| Workload | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D3-Lite text · 32 → 32](receipts/d3_text_gates_request_p32_n32_w71769a7e7f4b.json) † | 92.35 | 92.98 | +0.68% | 13/40 |
| [Qwen3.5-0.8B · second checkpoint · 32 → 32](receipts/qwen3_5_gates_request_p32_n32_we9e32c2b0cd6.json) † | 92.48 | 92.96 | +0.51% | 9/40 |
| [Clef Flash 4-bit · 32 → 32](receipts/qwen3_5_q4g64_gates_request_p32_n32_we3d50960af12.json) † | 204.42 | 205.54 | +0.55% | 3/40 |

## Layers and projections

The baseline uses the corresponding MLX-LM operations. The GDN layer
starts with a 32-ID history and includes the input and output projections.
Each MLP includes its down projection. These are queued measurements
with repeated access to one layer. The projection sweep uses 18 GDN
weight sets and the same separately normalized embedding. Q/K comparisons
start after projection with a reusable FP32 RoPE table and position 32.
The four-way projection and split Q/K kernels remain standalone options.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5 · first GDN · L=1](receipts/qwen3_5_gdn_p1.json) | 79.97 | 39.89 | -50.13% | 40/40 |
| [Qwen3.5 · first GDN · L=2048](receipts/qwen3_5_gdn_p2048.json) | 1355.12 | 964.54 | -28.82% | 40/40 |
| [Qwen3.5-0.8B · first MLP · L=1](receipts/qwen3_5_mlp_p1.json) | 14.53 | 12.91 | -11.14% | 40/40 |
| [D3-Lite text · first MLP · L=1](receipts/d3_text_mlp_p1.json) | 14.94 | 12.77 | -14.50% | 40/40 |
| [MiniCPM5-2B · first MLP · L=1](receipts/minicpm5_2b_mlp_p1.json) | 62.95 | 74.95 | +19.07% | 0/40 |
| [Qwen3-0.6B · first MLP · L=1](receipts/qwen3_mlp_p1.json) | 14.15 | 12.18 | -13.94% | 40/40 |
| [MiniCPM-OCR-1.0 text · first MLP · L=1](receipts/minicpm_ocr_text_mlp_p1.json) | 14.28 | 12.49 | -12.54% | 40/40 |
| [Qwen3-ASR-1.7B text · first MLP · L=1](receipts/qwen3_asr_text_mlp_p1.json) | 65.03 | 79.01 | +21.50% | 0/40 |
| [Qwen3.5 · GDN projection sweep](receipts/qwen3_5_projections_p1.json) † | 421.30 | 421.06 | -0.06% | 19/40 |
| [D3-Lite text · GDN projection sweep](receipts/d3_text_projections_p1.json) † | 393.20 | 393.06 | -0.04% | 21/40 |
| [Qwen3-0.6B · Q/K norm and rotation · L=1](receipts/qwen3_qk_p1.json) | 11.09 | 10.45 | -5.80% | 33/40 |
| [Qwen3-0.6B · Q/K norm and rotation · L=2048](receipts/qwen3_qk_p2048.json) | 97.59 | 60.74 | -37.76% | 40/40 |
| [Qwen3.5-0.8B · Q/K norm and rotation · L=1](receipts/qwen3_5_qk_p1.json) | 13.50 | 10.22 | -24.32% | 39/40 |
| [Qwen3.5-0.8B · Q/K norm and rotation · L=2048](receipts/qwen3_5_qk_p2048.json) | 91.67 | 57.31 | -37.49% | 40/40 |

### One pass over dense MLX-LM layers

The rows below time every MLP in the text backbone once per sweep. Each
layer receives its own normalized copy of one token embedding. The
baseline uses each original MLX-LM MLP and the candidate uses the
inference view. Both arms return all down projections. These sweeps
change weight sets between calls, unlike repeated first-layer timings.
No attention, embedding lookup or input normalization is timed.

| Workload | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · 24 layers](receipts/qwen3_5_mlp_sweep_p1.json) † | 0.66 | 0.64 | -2.83% | 26/40 |
| [D3-Lite text · 24 layers](receipts/d3_text_mlp_sweep_p1.json) † | 0.69 | 0.69 | -0.22% | 23/40 |
| [MiniCPM5-2B · 42 layers](receipts/minicpm5_2b_mlp_sweep_p1.json) † | 3.25 | 3.38 | +3.86% | 10/40 |
| [Qwen3-0.6B · 28 layers](receipts/qwen3_mlp_sweep_p1.json) † | 0.66 | 0.66 | -0.39% | 22/40 |
| [MiniCPM-OCR-1.0 text · 24 layers](receipts/minicpm_ocr_text_mlp_sweep_p1.json) † | 0.66 | 0.64 | -3.16% | 27/40 |
| [Qwen3-ASR-1.7B text · 28 layers](receipts/qwen3_asr_text_mlp_sweep_p1.json) † | 2.15 | 2.25 | +4.69% | 10/40 |

### Gated DeltaNet output

Layer 0 uses identical precomputed recurrent outputs and gate tensors
from synthetic prompt IDs. The candidate fuses weighted RMSNorm and
an FP32 SiLU gate. The baseline is MLX-LM RMSNormGated. All BF16 output
elements matched. These timings exclude input and output projections,
convolution and recurrence.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · L=2](receipts/qwen3_5_gdn_output_p2.json) | 7.32 | 5.00 | -31.78% | 40/40 |
| [Qwen3.5-0.8B · L=32](receipts/qwen3_5_gdn_output_p32.json) | 6.94 | 6.07 | -12.50% | 40/40 |
| [Qwen3.5-0.8B · L=128](receipts/qwen3_5_gdn_output_p128.json) | 8.09 | 6.63 | -17.96% | 40/40 |
| [Qwen3.5-0.8B · L=512](receipts/qwen3_5_gdn_output_p512.json) | 22.78 | 9.77 | -57.10% | 40/40 |
| [Qwen3.5-0.8B · L=2048](receipts/qwen3_5_gdn_output_p2048.json) | 96.04 | 33.01 | -65.63% | 40/40 |
| [Qwen3.5-0.8B · L=4096](receipts/qwen3_5_gdn_output_p4096.json) | 191.98 | 67.60 | -64.79% | 40/40 |
| [D3-Lite text · L=2048](receipts/d3_text_gdn_output_p2048.json) | 58.86 | 32.47 | -44.84% | 40/40 |
| [MiniCPM-OCR-1.0 text · L=2048](receipts/minicpm_ocr_text_gdn_output_p2048.json) | 58.07 | 31.77 | -45.30% | 40/40 |

### BF16 matrix projections for prefill

The MPP kernel combines the first layer's gate and up projections with
SwiGLU. The baseline computes these separately in MLX-LM. Both exclude
the down projection, embedding and input normalization. The result varies
with prompt length and width. The inference view keeps stock prefill MLPs.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.5-0.8B · L=1024](receipts/qwen3_5_mpp_p1024.json) † | 178.40 | 184.62 | +3.48% | 5/40 |
| [Qwen3.5-0.8B · L=2048](receipts/qwen3_5_mpp_p2048.json) † | 321.25 | 305.29 | -4.97% | 38/40 |
| [Qwen3.5-0.8B · L=4096](receipts/qwen3_5_mpp_p4096.json) † | 602.38 | 610.04 | +1.27% | 15/40 |
| [Qwen3.5-0.8B · L=8192](receipts/qwen3_5_mpp_p8192.json) † | 1157.12 | 1157.26 | +0.01% | 24/40 |
| [MiniCPM5-2B · L=2048](receipts/minicpm5_2b_mpp_p2048.json) | 976.71 | 1043.91 | +6.88% | 2/40 |
| [Qwen3-0.6B · L=2048](receipts/qwen3_mpp_p2048.json) † | 276.75 | 269.20 | -2.73% | 36/40 |
| [Qwen3-0.6B · L=4096](receipts/qwen3_mpp_p4096.json) | 520.53 | 482.04 | -7.40% | 40/40 |

### Dense layer sweeps

Each row times one sweep over separate BF16 gate, up and down matrices.
Inputs are independent synthetic normal vectors. The baseline uses MLX
and MLX-LM SwiGLU. The candidate fuses gate and up with `swiglu_gemv`.
Both use the same MLX down projection. All activations and down projections
matched exactly. For Qwen4 and MiniCPM5-15B, only the shared expert
matrices are included. DFlash2 uses the five draft layers. Routing, the shared gate and weighted addition are excluded.
No model graph, audio, image or score computation is timed.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-TTS talker · 28 layers](receipts/tts_talker_dense.json) † | 2237.74 | 2360.79 | +5.50% | 14/40 |
| [Qwen3-TTS predictor · 5 layers](receipts/tts_predictor_dense.json) † | 98.60 | 95.02 | -3.63% | 37/40 |
| [MiniCPM-OCR-Jev · 24 layers](receipts/ocr_jev_dense.json) † | 1923.03 | 1981.78 | +3.06% | 16/40 |
| [D1 text · 24 layers](receipts/d1_text_dense.json) | 2299.31 | 2499.82 | +8.72% | 6/40 |
| [Qwen4 shared expert · 40 layers](receipts/qwen4_shared_dense.json) | 602.35 | 471.09 | -21.79% | 40/40 |
| [MiniCPM5-15B shared expert · 27 layers](receipts/minicpm5_shared_dense.json) | 424.42 | 335.90 | -20.86% | 40/40 |
| [LFM3-1.7B · 24 layers](receipts/lfm3_dense.json) | 2273.90 | 2493.28 | +9.65% | 5/40 |
| [Qwen4 DFlash2 · 5 layers](receipts/dflash2_dense.json) † | 407.92 | 389.21 | -4.59% | 27/40 |

For the following pairs the candidate uses lossless gate and up
projections. The ordinary BF16 down projection and the stock MLX
baseline are unchanged. Preparation is outside the sweep. The two
sizes give extra retained storage and the increase in peak active
MLX memory above the loaded matrices.

| Layer sweep · retained / peak | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-TTS talker · 28 layers · 1038.14 MiB / 1048.88 MiB](receipts/tts_talker_dense_packed.json) | 2181.66 | 2039.33 | -6.52% | 36/40 |
| [Qwen3-TTS predictor · 5 layers · 46.35 MiB / 59.14 MiB](receipts/tts_predictor_dense_packed.json) | 282.29 | 257.56 | -8.76% | 30/40 |
| [MiniCPM-OCR-Jev · 24 layers · 889.76 MiB / 940.93 MiB](receipts/ocr_jev_dense_packed.json) | 1883.28 | 1769.82 | -6.02% | 39/40 |
| [D1 text · 24 layers · 1111.95 MiB / 1175.90 MiB](receipts/d1_text_dense_packed.json) | 2286.26 | 2077.76 | -9.12% | 39/40 |
| [Qwen4 shared expert · 40 layers · 124.27 MiB / 129.83 MiB](receipts/qwen4_shared_dense_packed.json) | 588.77 | 476.17 | -19.13% | 40/40 |
| [MiniCPM5-15B shared expert · 27 layers · 83.65 MiB / 87.42 MiB](receipts/minicpm5_shared_dense_packed.json) | 429.42 | 336.34 | -21.67% | 40/40 |
| [LFM3-1.7B · 24 layers · 1112.07 MiB / 1125.41 MiB](receipts/lfm3_dense_packed.json) | 2306.82 | 2079.85 | -9.84% | 38/40 |
| [Qwen4 DFlash2 · 5 layers · 185.36 MiB / 192.91 MiB](receipts/dflash2_dense_packed.json) † | 376.38 | 399.57 | +6.16% | 17/40 |

## PyTorch MPS projections

Each time covers eight independent synthetic BF16 vectors. A single
projection uses the same weight or gate/up pair for all vectors. Layer
sweeps use a different pair for every vector, in order. Both arms
queue the same number of sweeps before synchronization. The baseline is
`F.linear` for one weight or `F.silu(F.linear(x, gate)) * F.linear(x, up)`
for a pair. The candidate uses `metalinfer.torch.LosslessBF16` with the
extra storage shown in each label. Loading and preparation are excluded.
Weight storage is lossless. Floating-point reduction and activation
rounding can change output values. The checks require all linear argmax
IDs to match and test every output at absolute tolerance 0.001, with
relative tolerance 0.01 for linear or 0.02 for SwiGLU.

- D1 text · SwiGLU · layer 0 · 2048 → 7680 · 46.29 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 16/61440 values differ.

- MiniCPM5-2B · linear · 2048 → 130560 · 394.12 MiB · All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 122/1044480 values differ, all argmax IDs equal.

- MiniCPM5-2B · SwiGLU · layer 0 · 2048 → 6144 · 37.06 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.001953125, 11/49152 values differ.

- MiniCPM5-2B · SwiGLU · layers 0–7 · 2048 → 6144 · 296.36 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00390625, 10/49152 values differ.

- Qwen3.5-0.8B · linear · 1024 → 248320 · 374.54 MiB · All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 221/1986560 values differ, all argmax IDs equal.

- Qwen3.5-0.8B · SwiGLU · layers 0–7 · 1024 → 3584 · 86.47 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 1.5258789e-05, 6/28672 values differ.

- Qwen3.5-0.8B · SwiGLU · layer 0 · 1024 → 3584 · 10.81 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00012207031, 8/28672 values differ.

- Qwen3-ASR · linear · 2048 → 151936 · 458.10 MiB · All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.015625, 182/1215488 values differ, all argmax IDs equal.

- Qwen3-ASR · SwiGLU · layers 0–7 · 2048 → 6144 · 296.62 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.0078125, 19/49152 values differ.

- Qwen3-0.6B · linear · 1024 → 151936 · 229.21 MiB · All outputs within rtol 0.01, atol 0.001, maximum absolute difference 0.0078125, 154/1215488 values differ, all argmax IDs equal.

- Qwen3-0.6B · SwiGLU · layers 0–7 · 1024 → 3072 · 74.15 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 4/24576 values differ.

- Qwen3-TTS predictor · SwiGLU · layer 0 · 1024 → 3072 · 9.27 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00012207031, 4/24576 values differ.

- Qwen3-TTS talker · SwiGLU · layer 0 · 2048 → 6144 · 37.10 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.0029296875, 12/49152 values differ.

- Qwen4-35B-A3B shared expert · SwiGLU · layers 0–7 · 2048 → 512 · 24.88 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.0009765625, 2/4096 values differ.

- Qwen4-35B-A3B shared expert · SwiGLU · layer 0 · 2048 → 512 · 3.10 MiB · All outputs within rtol 0.02, atol 0.001, maximum absolute difference 0.00048828125, 2/4096 values differ.

| Checkpoint · projection · width → outputs · extra storage | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [D1 text · SwiGLU · layer 0 · 2048 → 7680 · 46.29 MiB](receipts/mps_lfm3_vl_swiglu_b7c7e9fa05.json) | 308.87 | 328.68 | +6.41% | 0/40 |
| [MiniCPM5-2B · linear · 2048 → 130560 · 394.12 MiB](receipts/mps_llama_linear_5a3cae7b23.json) | 3877.71 | 3550.92 | -8.43% | 40/40 |
| [MiniCPM5-2B · SwiGLU · layer 0 · 2048 → 6144 · 37.06 MiB](receipts/mps_llama_swiglu_89af9ed124.json) † | 267.72 | 274.72 | +2.61% | 7/40 |
| [MiniCPM5-2B · SwiGLU · layers 0–7 · 2048 → 6144 · 296.36 MiB](receipts/mps_llama_swiglu_b2a8fbfad1.json) | 569.50 | 442.23 | -22.35% | 40/40 |
| [Qwen3.5-0.8B · linear · 1024 → 248320 · 374.54 MiB](receipts/mps_qwen3_5_linear_596e47be88.json) | 3667.41 | 3257.26 | -11.18% | 40/40 |
| [Qwen3.5-0.8B · SwiGLU · layers 0–7 · 1024 → 3584 · 86.47 MiB](receipts/mps_qwen3_5_swiglu_c24497afab.json) | 207.42 | 137.59 | -33.67% | 40/40 |
| [Qwen3.5-0.8B · SwiGLU · layer 0 · 1024 → 3584 · 10.81 MiB](receipts/mps_qwen3_5_swiglu_d960e5e00b.json) | 152.65 | 103.74 | -32.04% | 40/40 |
| [Qwen3-ASR · linear · 2048 → 151936 · 458.10 MiB](receipts/mps_qwen3_asr_linear_fb31aae5c9.json) | 4485.47 | 4022.95 | -10.31% | 40/40 |
| [Qwen3-ASR · SwiGLU · layers 0–7 · 2048 → 6144 · 296.62 MiB](receipts/mps_qwen3_asr_swiglu_27f7827347.json) | 565.49 | 452.06 | -20.06% | 40/40 |
| [Qwen3-0.6B · linear · 1024 → 151936 · 229.21 MiB](receipts/mps_qwen3_linear_a512146409.json) | 2267.14 | 2144.34 | -5.42% | 36/40 |
| [Qwen3-0.6B · SwiGLU · layers 0–7 · 1024 → 3072 · 74.15 MiB](receipts/mps_qwen3_swiglu_b2a8fbfad1.json) | 181.79 | 123.76 | -31.92% | 40/40 |
| [Qwen3-TTS predictor · SwiGLU · layer 0 · 1024 → 3072 · 9.27 MiB](receipts/mps_qwen3_tts_swiglu_5c3b44468a.json) | 143.10 | 93.61 | -34.58% | 40/40 |
| [Qwen3-TTS talker · SwiGLU · layer 0 · 2048 → 6144 · 37.10 MiB](receipts/mps_qwen3_tts_swiglu_e8235bf009.json) † | 268.86 | 276.69 | +2.91% | 4/40 |
| [Qwen4-35B-A3B shared expert · SwiGLU · layers 0–7 · 2048 → 512 · 24.88 MiB](receipts/mps_qwen4_moe_swiglu_3f49adb3dd.json) | 135.94 | 100.58 | -26.01% | 40/40 |
| [Qwen4-35B-A3B shared expert · SwiGLU · layer 0 · 2048 → 512 · 3.10 MiB](receipts/mps_qwen4_moe_swiglu_5cdd281312.json) | 122.58 | 84.22 | -31.30% | 40/40 |

## Sampling

Both arms use MetalInfer `sample_topkp_gpu` on the same precomputed final
logits from 128 IDs. The baseline uses a stable full sort and the candidate
uses fused block selection. One FP32 row, k=20, p=0.95, temperature 0.6
and seed 42. The ordered prefix and sampled IDs for 32 seeds matched.
Each sample includes dispatch and evaluation of eight calls, divided by
eight. It excludes inference, the cast and host token readback.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B · V=151936](receipts/qwen3_sample_p128.json) | 363.54 | 58.39 | -83.94% | 40/40 |
| [Qwen3.5-0.8B · V=248320](receipts/qwen3_5_sample_p128.json) | 533.11 | 76.15 | -85.72% | 40/40 |
| [D3-Lite text · V=248320](receipts/d3_text_sample_p128.json) | 526.21 | 74.40 | -85.86% | 40/40 |
| [MiniCPM-OCR-1.0 text · V=248100](receipts/minicpm_ocr_text_sample_p128.json) | 526.69 | 73.60 | -86.03% | 40/40 |

The next comparison uses the fused sampler as its baseline. The candidate
collects partial probability masses during block selection. It reverts to
the original FP32 sum for a row close to a cutoff. These are new pairs at
the same prompt length, sampling settings and timing boundary. Reproduce
with `--case mass --prompt 128`.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B · V=151936](receipts/qwen3_mass_p128.json) | 54.77 | 36.62 | -33.14% | 40/40 |
| [Qwen3.5-0.8B · V=248320](receipts/qwen3_5_mass_p128.json) | 71.33 | 39.73 | -44.30% | 40/40 |
| [D3-Lite text · V=248320](receipts/d3_text_mass_p128.json) | 71.06 | 39.18 | -44.87% | 40/40 |
| [MiniCPM-OCR-1.0 text · V=248100](receipts/minicpm_ocr_text_mass_p128.json) | 69.88 | 37.50 | -46.33% | 40/40 |
| [MiniCPM5-2B · V=130560](receipts/minicpm5_2b_mass_p128.json) | 54.78 | 36.55 | -33.28% | 40/40 |

## Qwen-Image MFLUX text encoder

The index of the local Qwen-Image-2.1-MLX-4bit export names eight
complete text shards and 36 layers. The measured projection tensors are
BF16. The encoder has no config file. These independent operator probes
use the stored FP32 inverse frequencies, synthetic 4096-wide inputs and
128-wide heads (32 Q and 8 KV). RMS epsilon 1e-6, half-split rotation,
causal masking and SwiGLU are test settings. They do not establish a full
image model configuration or measure image generation.

The baseline computes MLX RMSNorm and RoPE for Q and K separately. The
candidate uses `split_qk_norm_rope`, except that the 4096-row timings
that include projections use one Metal 4 dispatch for Q/K projection,
normalization and rotation. Q/K and Q/K + attention start from
precomputed projections. The projection rows include the indicated
linear maps. Both arms exclude input normalization, FP32 rotary table
preparation and the output projection. Every BF16 result matched.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · Q/K · 1024 rows](receipts/mflux_l0_text_qk_r1024.json) | 80.27 | 48.62 | -39.43% | 40/40 |
| [Layer 35 · Q/K · 512 rows](receipts/mflux_l35_text_qk_r512.json) | 40.62 | 26.93 | -33.70% | 40/40 |
| [Layer 0 · Q + K projections and Q/K · 1024 rows](receipts/mflux_l0_text_project_r1024.json) | 511.62 | 485.42 | -5.12% | 38/40 |
| [Layer 0 · Q + K projections and Q/K · 4096 rows](receipts/mflux_l0_text_project_r4096.json) | 1858.04 | 1569.45 | -15.53% | 40/40 |
| [Layer 0 · Q/K + attention · 1024 rows](receipts/mflux_l0_text_attention_r1024.json) | 196.06 | 161.11 | -17.82% | 40/40 |
| [Layer 35 · Q/K + attention · 512 rows](receipts/mflux_l35_text_attention_r512.json) | 76.53 | 58.40 | -23.68% | 40/40 |
| [Layer 0 · QKV projections + Q/K + attention · 1024 rows](receipts/mflux_l0_text_qkv_attention_r1024.json) | 773.43 | 720.04 | -6.90% | 38/40 |
| [Layer 0 · QKV projections + Q/K + attention · 4096 rows](receipts/mflux_l0_text_qkv_attention_r4096.json) | 3711.79 | 3273.48 | -11.81% | 40/40 |

The separate SwiGLU measurement compares MLX gate and up projections
plus the MLX-LM activation with MetalInfer's fused Metal 4 projection.
The intermediate width is 12288. Both arms exclude the down projection.
The ordinary MLX-LM view keeps the stock multi-row MLP.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · SwiGLU · 1024 rows](receipts/mflux_l0_text_mlp_r1024.json) † | 2029.96 | 2057.01 | +1.33% | 17/40 |
| [Layer 0 · SwiGLU · 128 rows](receipts/mflux_l0_text_mlp_r128.json) | 349.08 | 385.67 | +10.48% | 3/40 |
| [Layer 0 · SwiGLU · 2048 rows](receipts/mflux_l0_text_mlp_r2048.json) † | 4000.61 | 4027.91 | +0.68% | 16/40 |
| [Layer 0 · SwiGLU · 256 rows](receipts/mflux_l0_text_mlp_r256.json) † | 595.57 | 624.19 | +4.81% | 4/40 |
| [Layer 0 · SwiGLU · 512 rows](receipts/mflux_l0_text_mlp_r512.json) | 971.15 | 1029.98 | +6.06% | 1/40 |

## SwiGLU tile order

These pairs isolate scheduling in the Metal 4 projection. The baseline
visits output columns for one input tile at a time. The candidate
processes successive input tiles for the same output column together.
Both arms use the same BF16 weights and fused SwiGLU kernel. All
outputs matched the MLX reference. The tables for each encoder compare
the candidate with MLX in separate pairs.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen-Image · layer 0 · 128 rows](receipts/mflux_l0_text_mlp_tiles_r128.json) | 492.17 | 384.73 | -21.83% | 40/40 |
| [Qwen-Image · layer 0 · 256 rows](receipts/mflux_l0_text_mlp_tiles_r256.json) | 847.00 | 620.97 | -26.69% | 40/40 |
| [Qwen-Image · layer 0 · 512 rows](receipts/mflux_l0_text_mlp_tiles_r512.json) | 1728.24 | 1031.12 | -40.34% | 40/40 |
| [Qwen-Image · layer 0 · 1024 rows](receipts/mflux_l0_text_mlp_tiles_r1024.json) | 3055.49 | 2034.22 | -33.42% | 40/40 |
| [Qwen-Image · layer 0 · 2048 rows](receipts/mflux_l0_text_mlp_tiles_r2048.json) | 5948.28 | 4118.59 | -30.76% | 40/40 |
| [MiniMax-H3 · layer 0 · 512 rows](receipts/h3_l0_text_mlp_tiles_r512.json) | 5519.02 | 3011.34 | -45.44% | 40/40 |
| [MiniMax-H3 · layer 0 · 1024 rows](receipts/h3_l0_text_mlp_tiles_r1024.json) | 9207.15 | 5750.40 | -37.54% | 40/40 |
| [MiniMax-H3 · layer 0 · 2048 rows](receipts/h3_l0_text_mlp_tiles_r2048.json) | 15715.10 | 11111.11 | -29.30% | 37/40 |

## Fused Q/K projection

The baseline uses separate MLX projections followed by
`split_qk_norm_rope`. The candidate uses `project_qk_norm_rope` with a
single Metal 4 dispatch on these shapes. Both arms use the same stored
weights, normalized input and FP32 rotary table. Every output matched
the MLX reference. These pairs exclude V projection and attention.
The encoder tables include separate direct comparisons with MLX.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Qwen-Image · layer 0 · 4096 rows](receipts/mflux_l0_text_project_steps_r4096.json) | 1745.67 | 1575.33 | -9.76% | 40/40 |
| [MiniMax-H3 · layer 0 · 2048 rows](receipts/h3_l0_text_project_steps_r2048.json) | 1892.19 | 1654.40 | -12.57% | 39/40 |
| [MiniMax-H3 · layer 0 · 4096 rows](receipts/h3_l0_text_project_steps_r4096.json) | 3699.90 | 3308.39 | -10.58% | 40/40 |

## MiniMax-H3 Qwen3-VL text encoder

Layer 0 uses 64 query heads, 8 key/value heads, 128 channels per head and
5120 input channels. The baseline applies MLX RMSNorm and RoPE separately
to each projection. The candidate uses `split_qk_norm_rope` with a reusable
FP32 table. At 2048 and 4096 rows, cases that include projections
use a single Metal 4 dispatch for Q/K projection, normalization and
rotation. Each gate compares all BF16 outputs exactly. Rows are synthetic
text positions starting at zero. The benchmark excludes image processing,
table preparation, input normalization and all other layers.

Q/K starts at the two projections. Projection + Q/K includes their matrix
multiplications. Q/K + attention starts at precomputed Q, K and V and
includes causal MLX attention. The QKV row also includes all three linear
projections. The table reports separate comparisons.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Q/K · 128 rows](receipts/h3_l0_text_qk_r128.json) | 26.53 | 19.80 | -25.38% | 40/40 |
| [Q/K · 1024 rows](receipts/h3_l0_text_qk_r1024.json) | 119.57 | 66.30 | -44.56% | 40/40 |
| [Q/K · 4096 rows](receipts/h3_l0_text_qk_r4096.json) | 399.21 | 251.16 | -37.09% | 40/40 |
| [Projection + Q/K · 1024 rows](receipts/h3_l0_text_project_r1024.json) † | 999.46 | 951.97 | -4.75% | 37/40 |
| [Projection + Q/K · 2048 rows](receipts/h3_l0_text_project_r2048.json) | 1998.62 | 1644.71 | -17.71% | 39/40 |
| [Projection + Q/K · 4096 rows](receipts/h3_l0_text_project_r4096.json) | 4039.01 | 3369.41 | -16.58% | 40/40 |
| [Q/K + attention · 1024 rows](receipts/h3_l0_text_attention_r1024.json) | 306.66 | 258.20 | -15.80% | 40/40 |
| [Q/K + attention · 4096 rows](receipts/h3_l0_text_attention_r4096.json) | 3198.88 | 2975.27 | -6.99% | 38/40 |
| [QKV projections + Q/K + attention · 1024 rows](receipts/h3_l0_text_qkv_attention_r1024.json) | 1394.96 | 1306.74 | -6.32% | 38/40 |
| [QKV projections + Q/K + attention · 2048 rows](receipts/h3_l0_text_qkv_attention_r2048.json) | 2898.95 | 2668.24 | -7.96% | 39/40 |
| [QKV projections + Q/K + attention · 4096 rows](receipts/h3_l0_text_qkv_attention_r4096.json) † | 7009.95 | 6719.96 | -4.14% | 35/40 |

The SwiGLU rows compare separate MLX gate and up projections and
the MLX-LM activation with the fused Metal 4 projection. Both use
25600 intermediate channels and exclude the down projection.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · SwiGLU · 1024 rows](receipts/h3_l0_text_mlp_r1024.json) | 5477.83 | 5827.28 | +6.38% | 8/40 |
| [Layer 0 · SwiGLU · 2048 rows](receipts/h3_l0_text_mlp_r2048.json) † | 10653.41 | 10920.39 | +2.51% | 8/40 |
| [Layer 0 · SwiGLU · 512 rows](receipts/h3_l0_text_mlp_r512.json) | 2803.71 | 2962.47 | +5.66% | 10/40 |

## MiniMax-H3 DiT projections and modulation

The first three cases use block 0 of the BF16 FL2VA transformer, 56 heads
of dimension 128, a 5376-wide input and contiguous Q, K and V. Synthetic
normal vectors pass through the saved input RMSNorm. Synthetic positions
repeat the saved rotary frequencies in four bands. The baseline uses
compiled MLX split, weighted RMSNorm and rotation. The candidate uses
`h3_qkv_rope_bf16(norm_mode="mlx")`. Both use the checkpoint's 1e-5
epsilon. Only the operations listed below are timed. Every output matched
element by element.

- **QKV** starts with precomputed projections and ends at Q, K and V.
- **Projection + QKV** includes the same BF16 matrix multiplication in
  both arms and ends at Q, K and V.
- **QKV + attention** starts with precomputed projections and includes
  unmasked scaled dot product attention. It excludes output projection.

These are separate comparisons. They exclude the remaining DiT operations
and media generation.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [QKV · 256 rows](receipts/h3_l0_qkv_r256.json) | 158.02 | 32.18 | -79.63% | 40/40 |
| [QKV · 1024 rows](receipts/h3_l0_qkv_r1024.json) | 564.78 | 91.78 | -83.75% | 40/40 |
| [QKV · 2048 rows](receipts/h3_l0_qkv_r2048.json) | 1197.62 | 203.91 | -82.97% | 40/40 |
| [QKV · 4096 rows](receipts/h3_l0_qkv_r4096.json) | 2481.76 | 434.16 | -82.51% | 40/40 |
| [Projection + QKV · 256 rows](receipts/h3_l0_project_r256.json) | 816.85 | 641.69 | -21.44% | 40/40 |
| [Projection + QKV · 1024 rows](receipts/h3_l0_project_r1024.json) | 2676.95 | 2305.29 | -13.88% | 40/40 |
| [Projection + QKV · 2048 rows](receipts/h3_l0_project_r2048.json) | 5667.17 | 4735.56 | -16.44% | 40/40 |
| [Projection + QKV · 4096 rows](receipts/h3_l0_project_r4096.json) | 11504.61 | 9508.53 | -17.35% | 40/40 |
| [QKV + attention · 256 rows](receipts/h3_l0_attention_r256.json) | 176.44 | 53.90 | -69.45% | 40/40 |
| [QKV + attention · 1024 rows](receipts/h3_l0_attention_r1024.json) | 930.98 | 413.65 | -55.57% | 40/40 |
| [QKV + attention · 2048 rows](receipts/h3_l0_attention_r2048.json) | 2447.08 | 1440.66 | -41.13% | 40/40 |
| [QKV + attention · 4096 rows](receipts/h3_l0_attention_r4096.json) | 7622.56 | 5173.46 | -32.13% | 40/40 |

The following pairs isolate INT8 quantization fusion. Both arms use
MetalInfer and the same 5376-wide residual and branch inputs. Two
synthetic condition vectors pass through the block's AdaLN projection
before timing. The baseline runs BF16 gating and modulation, then a
second kernel quantizes the rows. The candidate combines these steps.
The gated residuals, quantized rows and FP32 scales match exactly.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Gate, AdaLN and INT8 · 256 rows](receipts/h3_l0_quant_r256.json) † | 30.05 | 30.45 | +1.34% | 22/40 |
| [Gate, AdaLN and INT8 · 1024 rows](receipts/h3_l0_quant_r1024.json) | 82.71 | 68.80 | -16.82% | 40/40 |
| [Gate, AdaLN and INT8 · 2048 rows](receipts/h3_l0_quant_r2048.json) | 171.51 | 133.49 | -22.17% | 40/40 |
| [Gate, AdaLN and INT8 · 4096 rows](receipts/h3_l0_quant_r4096.json) | 362.81 | 281.16 | -22.51% | 40/40 |

## Qwen4-35B-A3B FP8 expert projections

The baseline uses three MLX `gather_mm` calls on BF16 weights and compiled
SwiGLU. The candidate decodes E4M3 bytes in the projections with one FP32
multiplier per 128 × 128 block and rounds the scaled weights to BF16.
The baseline's weight conversion is outside timing. Each arm uses the
same expert IDs, with eight of 256 experts per row, 2048 input columns
and a 512-wide intermediate. SwiGLU and down projection outputs match
element by element.

Each sweep runs all 40 sets of expert matrices on the same synthetic BF16
input, with each layer's own router selecting the weights before timing.
The single-layer rows use block 0. Neither scope includes routing,
shared experts, weighted combination or a full inference request.

Direct routing processes one pair at a time. Shared routing groups
up to four pairs per expert and includes building the group plan. Correlated
inputs use the first random row plus 0.1 times each random row. The router
sees the same input in both arms. Only the selected weights are resident.

The next table isolates E4M3 decoding. Both arms use MetalInfer and
identical projection tiles, selected raw weights, scales and routes.
The baseline converts one byte at a time. The candidate converts four
adjacent bytes together. The MLX expansion runs only in the parity
check. Shared routing includes building the grouping plan in both arms.

| Vector vs scalar | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [40 layers · R=1 · independent · direct](receipts/qwen4_all40_r1_block_fp8_vector_vs_scalar.json) † | 1.19 | 1.18 | -0.94% | 28/40 |
| [40 layers · R=8 · correlated · shared](receipts/qwen4_all40_r8_block_fp8_correlated_shared_vector_vs_scalar.json) | 3.47 | 2.72 | -21.54% | 40/40 |
| [40 layers · R=8 · independent · shared](receipts/qwen4_all40_r8_block_fp8_independent_shared_vector_vs_scalar.json) † | 6.43 | 6.31 | -1.97% | 40/40 |
| [40 layers · R=8 · independent · direct](receipts/qwen4_all40_r8_block_fp8_vector_vs_scalar.json) † | 6.78 | 6.65 | -2.02% | 39/40 |

The following rows compare scalar-decoded MetalInfer projections with
the expanded MLX baseline described above.

| Workload | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [40 layers · R=1 · independent · direct](receipts/qwen4_all40_r1_block_fp8.json) | 2.35 | 1.22 | -48.01% | 40/40 |
| [40 layers · R=4 · independent · direct](receipts/qwen4_all40_r4_block_fp8.json) | 7.42 | 3.95 | -46.79% | 40/40 |
| [40 layers · R=8 · independent · direct](receipts/qwen4_all40_r8_block_fp8.json) | 14.54 | 6.96 | -52.13% | 40/40 |
| [40 layers · R=8 · correlated · direct](receipts/qwen4_all40_r8_block_fp8_correlated_direct.json) | 6.31 | 5.14 | -18.45% | 40/40 |
| [40 layers · R=8 · correlated · shared](receipts/qwen4_all40_r8_block_fp8_correlated_shared.json) | 6.27 | 3.53 | -43.67% | 40/40 |
| [40 layers · R=8 · independent · shared](receipts/qwen4_all40_r8_block_fp8_independent_shared.json) | 14.56 | 6.59 | -54.74% | 40/40 |

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · R=1 · independent · direct](receipts/qwen4_l0_r1_block_fp8.json) | 29.90 | 26.63 | -10.94% | 40/40 |
| [Layer 0 · R=4 · independent · direct](receipts/qwen4_l0_r4_block_fp8.json) | 144.64 | 93.86 | -35.11% | 40/40 |
| [Layer 0 · R=8 · independent · direct](receipts/qwen4_l0_r8_block_fp8.json) | 267.54 | 182.00 | -31.97% | 40/40 |
| [Layer 0 · R=8 · correlated · direct](receipts/qwen4_l0_r8_block_fp8_correlated_direct.json) † | 173.33 | 164.93 | -4.85% | 27/40 |
| [Layer 0 · R=8 · correlated · shared](receipts/qwen4_l0_r8_block_fp8_correlated_shared.json) | 173.29 | 105.07 | -39.37% | 40/40 |
| [Layer 0 · R=8 · independent · shared](receipts/qwen4_l0_r8_block_fp8_independent_shared.json) | 269.83 | 178.03 | -34.02% | 40/40 |

### Router through the shared expert

Both compiled arms keep all 256 experts of one Qwen4 layer in memory.
They compute BF16 router logits, select eight routes, normalize the
selected logits in FP32 and retain BF16 scores. The baseline uses
stable MLX sorting, expanded BF16 expert weights and `gather_mm`.
The candidate uses MetalInfer selection, raw E4M3 weights with FP32
block scales and row-order reduction. Both weight and reduce expert
outputs in FP32, round to BF16, then add the gated shared expert.
The gate checks IDs, scores, every routed output, the weighted sum and
the shared branch and the final result. For one row the candidate
also fuses gate and up in that branch. Weight expansion and other
layers are excluded.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · R=1 · independent · direct](receipts/qwen4_l0_r1_routed_independent_direct.json) | 129.31 | 64.24 | -50.32% | 40/40 |
| [Layer 0 · R=8 · correlated · shared](receipts/qwen4_l0_r8_routed_correlated_shared.json) | 224.06 | 121.48 | -45.78% | 40/40 |
| [Layer 0 · R=8 · independent · direct](receipts/qwen4_l0_r8_routed_independent_direct.json) | 288.08 | 180.94 | -37.19% | 40/40 |
| [Layer 0 · R=8 · independent · shared](receipts/qwen4_l0_r8_routed_independent_shared.json) | 286.93 | 184.98 | -35.53% | 40/40 |
| [Layer 39 · R=1 · independent · direct](receipts/qwen4_l39_r1_routed_independent_direct.json) | 129.40 | 63.57 | -50.88% | 40/40 |
| [Layer 39 · R=8 · correlated · shared](receipts/qwen4_l39_r8_routed_correlated_shared.json) | 229.96 | 144.51 | -37.16% | 40/40 |

For the 40-layer sweep, both arms retain all 256 experts in raw
FP8 for every layer. The MLX reference expands the selected weights
in route order, one layer at a time, outside timing. Each layer
processes the same synthetic BF16 rows independently.

The following pair uses shared routing in both arms. Only the
candidate decodes four adjacent E4M3 codes together. The comparison
includes all operations from the router through the shared branch.

| Vector vs scalar | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [40 layers · R=8 · correlated · shared](receipts/qwen4_all40_r8_routed_correlated_shared_vector_vs_scalar.json) | 3.91 | 3.43 | -12.36% | 40/40 |
| [40 layers · R=8 · independent · shared](receipts/qwen4_all40_r8_routed_independent_shared_vector_vs_scalar.json) † | 7.19 | 7.06 | -1.82% | 38/40 |

The next pair compares shared four-code decoding with direct
scalar decoding. Each arm uses the complete bank and runs the same
router, weighting, reduction and shared branch.

| Shared vector vs direct scalar | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [40 layers · R=8 · correlated · shared](receipts/qwen4_all40_r8_routed_correlated_shared_vector_vs_direct.json) | 6.41 | 3.50 | -45.36% | 40/40 |
| [40 layers · R=8 · independent · shared](receipts/qwen4_all40_r8_routed_independent_shared_vector_vs_direct.json) | 7.53 | 7.06 | -6.21% | 40/40 |

The following pairs isolate the cost of grouping routes. The baseline
uses direct MetalInfer projections. The candidate constructs the plan
and reuses each weight for up to four rows. All other operators are
identical. Both paths passed the MLX checks above.

| Shared vs direct | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [40 layers · R=8 · correlated](receipts/qwen4_all40_r8_routed_correlated_shared_vs_direct.json) | 6440.21 | 3982.74 | -38.16% | 40/40 |
| [40 layers · R=8 · independent](receipts/qwen4_all40_r8_routed_independent_shared_vs_direct.json) | 7565.66 | 7186.21 | -5.02% | 40/40 |
| [Layer 0 · R=8 · correlated](receipts/qwen4_l0_r8_routed_correlated_shared_vs_direct.json) | 169.05 | 119.99 | -29.02% | 40/40 |
| [Layer 0 · R=8 · independent](receipts/qwen4_l0_r8_routed_independent_shared_vs_direct.json) † | 172.42 | 174.25 | +1.06% | 17/40 |

## MiniCPM5-15B-A2.5B BF16 expert projections

The indexed checkpoint contains one dense layer and 27 MoE layers.
Each layer selects 16 of 160 experts with a learned FP32 correction to
sigmoid scores. The synthetic BF16 input is 2048 wide and each expert
has an intermediate width of 512. Independent and correlated inputs
use the same construction as the Qwen4 probes. The shared routing mode
groups up to four rows per expert for weight reuse. It includes the cost
of building the grouping plan.

### Indexed weights with routing before timing

These sweeps keep the selected matrices resident. The baseline uses
three BF16 MLX `gather_mm` calls and compiled SwiGLU. All activations and
down projections matched exactly. Both arms exclude routing, the
shared expert and weighted reduction.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [27 layers · R=1 · independent · direct](receipts/minicpm5_moe_all27_router_r1_bf16_independent_direct.json) | 2870.35 | 2674.44 | -6.83% | 36/40 |
| [27 layers · R=8 · correlated · shared](receipts/minicpm5_moe_all27_router_r8_bf16_correlated_shared.json) | 10963.66 | 3766.56 | -65.65% | 40/40 |
| [27 layers · R=8 · independent · direct](receipts/minicpm5_moe_all27_router_r8_bf16_independent_direct.json) † | 19107.67 | 20047.80 | +4.92% | 2/40 |
| [27 layers · R=8 · independent · shared](receipts/minicpm5_moe_all27_router_r8_bf16_independent_shared.json) | 19065.83 | 12656.06 | -33.62% | 40/40 |

### Indexed weights with full routing

Both arms include the FP32 router projection, corrected sigmoid selection,
normalization of the original scores with the configured multiplier,
expert projections, FP32 weighted reduction, shared branch and final sum.
The candidate pairs ranks eight positions apart before summing the eight
partials, matching MLX. It fuses the shared branch addition and for one
row also fuses that branch's gate and up projections. IDs, scores, routed
rows, weighted sum, shared output and final sum were checked elementwise.
All 160 experts per layer are resident. Layers 1 through 27 run on the
same synthetic input with no propagation between layers.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [27 layers · R=1 · independent · direct](receipts/minicpm5_moe_all27_r1_routed_independent_direct.json) | 4756.99 | 3777.46 | -20.59% | 40/40 |
| [27 layers · R=8 · correlated · direct](receipts/minicpm5_moe_all27_r8_routed_correlated_direct.json) † | 13451.86 | 13643.59 | +1.43% | 12/40 |
| [27 layers · R=8 · correlated · shared](receipts/minicpm5_moe_all27_r8_routed_correlated_shared.json) | 13138.46 | 5475.11 | -58.33% | 40/40 |
| [27 layers · R=8 · independent · direct](receipts/minicpm5_moe_all27_r8_routed_independent_direct.json) † | 21691.95 | 21844.64 | +0.70% | 14/40 |
| [27 layers · R=8 · independent · shared](receipts/minicpm5_moe_all27_r8_routed_independent_shared.json) | 21770.60 | 14612.76 | -32.88% | 40/40 |
| [Layer 1 · R=1 · independent · direct](receipts/minicpm5_moe_l1_r1_routed_independent_direct.json) | 103.68 | 76.15 | -26.55% | 40/40 |
| [Layer 1 · R=8 · correlated · shared](receipts/minicpm5_moe_l1_r8_routed_correlated_shared.json) | 461.56 | 202.47 | -56.13% | 40/40 |
| [Layer 27 · R=8 · independent · direct](receipts/minicpm5_moe_l27_r8_routed_independent_direct.json) † | 700.07 | 715.79 | +2.24% | 14/40 |

The following pairs isolate the cost of grouping routes. The baseline
uses direct MetalInfer projections. The candidate constructs the plan
and reuses each weight for up to four rows. All other operators are
identical. Both paths passed the MLX checks above.

| Shared vs direct | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [27 layers · R=8 · correlated](receipts/minicpm5_moe_all27_r8_routed_correlated_shared_vs_direct.json) | 13613.88 | 5502.69 | -59.58% | 40/40 |
| [27 layers · R=8 · independent](receipts/minicpm5_moe_all27_r8_routed_independent_shared_vs_direct.json) | 21929.82 | 14766.94 | -32.66% | 40/40 |
| [Layer 1 · R=8 · independent](receipts/minicpm5_moe_l1_r8_routed_independent_shared_vs_direct.json) | 710.48 | 496.49 | -30.12% | 40/40 |

### Single shard with synthetic routing

This independent control uses the second shard of a separate partial
download. It contains complete expert matrices for layers 14 and 15
but lacks their routers. Seeded synthetic scores select the experts
before timing. Both inputs and scores follow the same correlation rule.
The boundary and exactness checks match the projection-only sweeps.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 14 · R=16 · correlated · shared](receipts/minicpm5_moe_l14_r16_bf16_correlated_shared.json) | 583.08 | 267.08 | -54.19% | 40/40 |
| [Layer 14 · R=1 · independent · direct](receipts/minicpm5_moe_l14_r1_bf16_independent_direct.json) | 57.65 | 53.08 | -7.93% | 40/40 |
| [Layer 14 · R=4 · independent · direct](receipts/minicpm5_moe_l14_r4_bf16_independent_direct.json) † | 334.77 | 344.50 | +2.91% | 21/40 |
| [Layer 14 · R=4 · independent · shared](receipts/minicpm5_moe_l14_r4_bf16_independent_shared.json) | 329.15 | 299.71 | -8.94% | 31/40 |
| [Layer 14 · R=8 · correlated · direct](receipts/minicpm5_moe_l14_r8_bf16_correlated_direct.json) † | 409.95 | 401.62 | -2.03% | 23/40 |
| [Layer 14 · R=8 · correlated · shared](receipts/minicpm5_moe_l14_r8_bf16_correlated_shared.json) | 364.88 | 155.34 | -57.43% | 40/40 |
| [Layer 14 · R=8 · independent · direct](receipts/minicpm5_moe_l14_r8_bf16_independent_direct.json) † | 700.06 | 690.88 | -1.31% | 24/40 |
| [Layer 14 · R=8 · independent · shared](receipts/minicpm5_moe_l14_r8_bf16_independent_shared.json) | 762.64 | 542.34 | -28.89% | 40/40 |
| [Layer 15 · R=1 · independent · direct](receipts/minicpm5_moe_l15_r1_bf16_independent_direct.json) | 58.29 | 52.98 | -9.11% | 40/40 |
| [Layer 15 · R=8 · correlated · direct](receipts/minicpm5_moe_l15_r8_bf16_correlated_direct.json) † | 390.25 | 396.42 | +1.58% | 15/40 |
| [Layer 15 · R=8 · correlated · shared](receipts/minicpm5_moe_l15_r8_bf16_correlated_shared.json) | 367.90 | 154.71 | -57.95% | 40/40 |
| [Layer 15 · R=8 · independent · shared](receipts/minicpm5_moe_l15_r8_bf16_independent_shared.json) | 724.94 | 531.19 | -26.73% | 40/40 |

## Qwen4 vocabulary projection

The checkpoint stores its `[248320, 2048]` output projection in BF16.
These probes time eight independent synthetic normal vectors. The full
logits row compares a packed projection with the raw MLX matvec, checking
every score. The ID-only row compares five-bit screening and exact BF16
rechecks against a full matvec and argmax, checking every selected ID.
Preparation is excluded. The sizes give extra persistent storage and,
for the full logits, peak additional active MLX memory. These rows use
synthetic hidden inputs and do not include transformer layers.

| 8 independent rows · retained / peak | Baseline ms | Candidate ms | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Full logits · 749.45 MiB / 810.24 MiB](receipts/qwen4_r8_packed_logits.json) | 7.36 | 5.76 | -21.69% | 40/40 |
| [Greedy ID · 349.79 MiB](receipts/qwen4_r8_head.json) | 7.46 | 3.43 | -54.10% | 40/40 |

## Qwen4 hybrid operators

These operator measurements use Qwen4-35B-A3B local BF16 weights. Both
arms are compiled with MLX. Each layer takes the same synthetic input
independently. No output is fed to a subsequent layer. The first table
covers the attention hyper-connection read from four 2048-wide streams,
and stable top 8 over 256 router logits. The router rows identify whether
the input projection is timed. Expert computation is excluded.
The residual-update rows also inject a precomputed BF16 attention output
into the four streams and read them with the MLP hyper-connection weights.
The injection gates come from the saved attention weights before timing.
Every output, including the updated residual, matched MLX elementwise.
Single-token reads use two fused projection kernels after normalization.
For multiple rows the candidate normalizes all streams in one kernel.
At 128, 256, 512, 1024, 2048 and 4096 rows, a Metal 4 kernel also fuses
the up projection, sigmoid and stream mean. Other multi-row shapes use
compiled MLX for all projections and mixing.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [1 layer · R=1 · hyper read](receipts/qwen4_l0_r1_hyper.json) | 24.95 | 13.34 | -46.54% | 40/40 |
| [40 layers · R=1 · hyper read](receipts/qwen4_all40_r1_hyper.json) | 1001.87 | 572.12 | -42.90% | 40/40 |
| [40 layers · R=8 · hyper read](receipts/qwen4_all40_r8_hyper.json) | 1010.93 | 843.10 | -16.60% | 39/40 |
| [40 layers · R=32 · hyper read](receipts/qwen4_all40_r32_hyper.json) | 1248.16 | 1024.92 | -17.88% | 40/40 |
| [40 layers · R=64 · hyper read](receipts/qwen4_all40_r64_hyper.json) | 1435.89 | 1153.04 | -19.70% | 40/40 |
| [40 layers · R=128 · hyper read](receipts/qwen4_all40_r128_hyper.json) | 3433.82 | 2585.62 | -24.70% | 40/40 |
| [40 layers · R=256 · hyper read](receipts/qwen4_all40_r256_hyper.json) | 5171.56 | 4473.15 | -13.50% | 40/40 |
| [40 layers · R=512 · hyper read](receipts/qwen4_all40_r512_hyper.json) | 8262.96 | 3847.32 | -53.44% | 40/40 |
| [40 layers · R=1024 · hyper read](receipts/qwen4_all40_r1024_hyper.json) | 14688.06 | 6563.07 | -55.32% | 40/40 |
| [40 layers · R=2048 · hyper read](receipts/qwen4_all40_r2048_hyper.json) | 29835.47 | 12898.57 | -56.77% | 40/40 |
| [40 layers · R=4096 · hyper read](receipts/qwen4_all40_r4096_hyper.json) | 59001.12 | 22852.12 | -61.27% | 40/40 |
| [40 layers · R=1 · residual update + hyper read](receipts/qwen4_all40_r1_hyper_add.json) | 1201.46 | 658.01 | -45.23% | 40/40 |
| [40 layers · R=8 · residual update + hyper read](receipts/qwen4_all40_r8_hyper_add.json) | 1269.38 | 970.37 | -23.56% | 40/40 |
| [40 layers · R=32 · residual update + hyper read](receipts/qwen4_all40_r32_hyper_add.json) | 1377.96 | 1003.63 | -27.17% | 40/40 |
| [40 layers · R=128 · residual update + hyper read](receipts/qwen4_all40_r128_hyper_add.json) | 3705.33 | 2756.07 | -25.62% | 40/40 |
| [40 layers · R=256 · residual update + hyper read](receipts/qwen4_all40_r256_hyper_add.json) | 6895.85 | 4597.63 | -33.33% | 40/40 |
| [40 layers · R=512 · residual update + hyper read](receipts/qwen4_all40_r512_hyper_add.json) | 9728.05 | 4287.05 | -55.93% | 40/40 |
| [40 layers · R=1024 · residual update + hyper read](receipts/qwen4_all40_r1024_hyper_add.json) | 17432.43 | 7557.28 | -56.65% | 40/40 |
| [40 layers · R=2048 · residual update + hyper read](receipts/qwen4_all40_r2048_hyper_add.json) | 34562.53 | 14855.86 | -57.02% | 40/40 |
| [40 layers · R=4096 · residual update + hyper read](receipts/qwen4_all40_r4096_hyper_add.json) | 68567.40 | 25943.42 | -62.16% | 40/40 |
| [40 layers · R=1 · router only](receipts/qwen4_all40_r1_router.json) | 490.20 | 170.68 | -65.18% | 40/40 |
| [40 layers · R=8 · router only](receipts/qwen4_all40_r8_router.json) | 488.04 | 180.99 | -62.92% | 40/40 |
| [40 layers · R=32 · router only](receipts/qwen4_all40_r32_router.json) | 490.48 | 216.48 | -55.86% | 40/40 |
| [40 layers · R=1 · router with projection](receipts/qwen4_all40_r1_router_project.json) | 604.65 | 290.03 | -52.03% | 40/40 |
| [40 layers · R=8 · router with projection](receipts/qwen4_all40_r8_router_project.json) | 592.38 | 306.13 | -48.32% | 40/40 |
| [40 layers · R=32 · router with projection](receipts/qwen4_all40_r32_router_project.json) | 625.97 | 317.62 | -49.26% | 40/40 |

### Gated DeltaNet

These comparisons use Qwen4 linear-attention weights with 16 key heads,
32 value heads, four convolution taps and a sigmoid output gate. Operands
are BF16, with FP32 normalized Q/K, softplus, decay and recurrent state.
Both arms use the same synthetic activations, convolution history and
initial state for each pair. Every output element, history and final
state matched.

The baseline uses compiled MLX and MLX-LM 0.32.2's packed recurrence.
For one token the candidate fuses all stages from convolution through
the output gate. For chunks it fuses input preparation and the final
normalization and gating. The 30-layer chunk sweeps use eight lanes per
state row for the recurrence. Single-layer chunk controls retain MLX-LM's
recurrence. The recurrence-only rows start after convolution, normalization
and gate preparation, ending with BF16 readout and the final FP32 state.
GDN rows span convolution through the output gate. Projection rows also
include QKV, Z, A, B and the final output projection. Each sweep uses
independent inputs to the listed layers. These measurements exclude all other Qwen4 operations.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [1 layer · R=1 · GDN](receipts/qwen4_l0_r1_gdn.json) | 34.27 | 13.68 | -60.07% | 40/40 |
| [1 layer · R=1 · with projections](receipts/qwen4_l0_r1_gdn_project.json) | 122.90 | 85.38 | -30.53% | 40/40 |
| [1 layer · R=128 · GDN](receipts/qwen4_l0_r128_gdn.json) | 181.62 | 69.75 | -61.60% | 40/40 |
| [1 layer · R=1024 · GDN](receipts/qwen4_l0_r1024_gdn.json) | 1017.57 | 588.47 | -42.17% | 40/40 |
| [30 layers · R=1 · GDN](receipts/qwen4_all30_r1_gdn.json) | 1099.97 | 409.50 | -62.77% | 40/40 |
| [30 layers · R=1 · with projections](receipts/qwen4_all30_r1_gdn_project.json) | 3869.73 | 2555.58 | -33.96% | 40/40 |
| [30 layers · R=128 · GDN](receipts/qwen4_all30_r128_gdn.json) | 6093.76 | 2214.44 | -63.66% | 40/40 |
| [30 layers · R=128 · with projections](receipts/qwen4_all30_r128_gdn_project.json) | 11245.68 | 5839.41 | -48.07% | 40/40 |
| [30 layers · R=128 · recurrence only](receipts/qwen4_all30_r128_gdn_recurrence.json) | 1692.32 | 1318.72 | -22.08% | 40/40 |
| [30 layers · R=1024 · GDN](receipts/qwen4_all30_r1024_gdn.json) | 27602.76 | 12890.22 | -53.30% | 40/40 |
| [30 layers · R=1024 · with projections](receipts/qwen4_all30_r1024_gdn_project.json) | 43545.21 | 30579.46 | -29.78% | 40/40 |
| [30 layers · R=1024 · recurrence only](receipts/qwen4_all30_r1024_gdn_recurrence.json) | 12325.28 | 11553.39 | -6.26% | 40/40 |
| [30 layers · R=2048 · GDN](receipts/qwen4_all30_r2048_gdn.json) | 59797.93 | 27594.44 | -53.85% | 40/40 |
| [30 layers · R=2048 · with projections](receipts/qwen4_all30_r2048_gdn_project.json) | 86376.52 | 61110.67 | -29.25% | 40/40 |
| [30 layers · R=2048 · recurrence only](receipts/qwen4_all30_r2048_gdn_recurrence.json) | 28490.03 | 24787.20 | -13.00% | 40/40 |

### Sparse attention index scores

The input projection, RMSNorm and mean pooling use the local indexer
weights before timing. Four BF16 query heads share one key per four
tokens. Both arms compute FP32 dot products, clamp at zero, sum heads,
scale and apply the causal mask. The Metal 4 operator skips future
tiles and stores a single score per query and key. MLX uses a batched
FP32 matmul and compiled pointwise operations. The gate compares the
scores, the exact mask and the first eight block IDs. It excludes sorting
from timing. Single-layer rows use layer 3. The sweep covers all ten
full-attention layers.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=4096](receipts/qwen4_all10_r4096_indexer.json) | 2724.91 | 464.12 | -82.97% | 40/40 |
| [1 layer · R=512](receipts/qwen4_l3_r512_indexer.json) | 24.59 | 8.03 | -67.37% | 40/40 |
| [1 layer · R=2048](receipts/qwen4_l3_r2048_indexer.json) | 85.64 | 21.69 | -74.68% | 40/40 |
| [1 layer · R=4096](receipts/qwen4_l3_r4096_indexer.json) | 374.68 | 78.00 | -79.18% | 40/40 |
| [1 layer · R=8192](receipts/qwen4_l3_r8192_indexer.json) | 1361.24 | 247.52 | -81.82% | 40/40 |

### Sparse attention block selection

The selection budget is an explicit number of four-token blocks for these
tests. The masks include only complete blocks visible at each query row.
The MLX reference uses a stable sort, scatter and repeat. The candidate
writes the Boolean mask directly using radix selection and skips selection
where every valid block fits. All mask elements matched exactly. Mask-only
rows start with identical FP32 scores. Joint rows start with normalized
queries and pooled keys and include both scoring and mask construction.
Attention itself is outside these measurements.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=4096 · score + mask · k=512](receipts/qwen4_all10_r4096_index_mask_k512.json) | 6180.44 | 815.19 | -86.81% | 40/40 |
| [10 layers · R=4096 · mask · k=512](receipts/qwen4_all10_r4096_mask_k512.json) | 3584.27 | 442.96 | -87.64% | 40/40 |
| [1 layer · R=4096 · score + mask · k=512](receipts/qwen4_l3_r4096_index_mask_k512.json) | 759.87 | 122.00 | -83.94% | 40/40 |
| [1 layer · R=4096 · mask · k=512](receipts/qwen4_l3_r4096_mask_k512.json) | 397.92 | 70.64 | -82.25% | 40/40 |
| [1 layer · R=8192 · score + mask · k=512](receipts/qwen4_l3_r8192_index_mask_k512.json) | 2809.90 | 387.19 | -86.22% | 40/40 |

### Gated Q/K preparation and single-query selection

The Q/K rows start with the projected query-gate pairs and keys. The
baseline uses FP32 RMSNorm, explicit half-split rotation and contiguous
head-major output. The candidate fuses them. Both round to BF16 before
rotating the first 64 channels. Every output matched. Positions here
are synthetic one-dimensional indices.

Decode rows take the last projected index query and the preceding full
four-token keys, already normalized, rotated and pooled. Score-only
checks require close FP32 scores and matching top eight block IDs.
Mask checks require exact Boolean equality, including the incomplete
final block. These cases time query normalization and rotation. They
exclude projection, key preparation and attention. Each receipt records
the queue depth. Short mask cases queue twelve sweeps per arm to keep
the measurement interval stable.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [1 layer · R=4096 · Q/K preparation](receipts/qwen4_l3_r4096_qk.json) | 900.45 | 141.94 | -84.24% | 40/40 |
| [10 layers · R=1 · Q/K preparation](receipts/qwen4_all10_r1_qk.json) | 603.40 | 106.55 | -82.34% | 40/40 |
| [10 layers · R=2048 · Q/K preparation](receipts/qwen4_all10_r2048_qk.json) | 3829.29 | 470.28 | -87.72% | 40/40 |

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=4097 · decode scores](receipts/qwen4_all10_r4097_decode_scores.json) | 474.38 | 113.67 | -76.04% | 40/40 |
| [10 layers · R=16384 · decode scores](receipts/qwen4_all10_r16384_decode_scores.json) | 468.83 | 123.33 | -73.69% | 40/40 |

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=4097 · decode mask · k=512](receipts/qwen4_all10_r4097_decode_mask_k512.json) | 694.25 | 62.28 | -91.03% | 40/40 |
| [10 layers · R=8192 · decode mask · k=512](receipts/qwen4_all10_r8192_decode_mask_k512.json) | 640.28 | 64.20 | -89.97% | 40/40 |
| [10 layers · R=16384 · decode mask · k=512](receipts/qwen4_all10_r16384_decode_mask_k512.json) | 674.94 | 64.78 | -90.40% | 40/40 |
| [10 layers · R=32768 · decode mask · k=512](receipts/qwen4_all10_r32768_decode_mask_k512.json) | 698.52 | 74.18 | -89.38% | 40/40 |
| [10 layers · R=65539 · decode mask · k=512](receipts/qwen4_all10_r65539_decode_mask_k512.json) | 1035.98 | 178.13 | -82.81% | 40/40 |

### One gated attention query

The MLX arm uses `mx.fast.scaled_dot_product_attention` with a separate
BF16 sigmoid gate. MetalInfer uses partitioned attention and applies the
gate during the merge. Both start with the same BF16 Q/K/V and interleaved
query-gate projection, with 16 query heads, two KV heads, width 256 and
scale 1/16. All BF16 outputs matched exactly. The probe explicitly selects
128, 512 or 1024 partitions, switching at 16384 and 65536 tokens to preserve
rounding. Dense cases at and above 16384 remain on stock MLX in auto mode.

Masks keep up to 512 complete four-token blocks and any trailing tokens.
Masked attention starts with the mask already prepared. The last table
also times normalization and rotation of the index query, the compressed
scores and mask selection. Main projection, Q/K preparation and pooled
key construction are excluded. A sweep runs ten independent layers on
one synthetic input. A single-layer case uses layer 3.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [1 layer · R=131072 · masked attention](receipts/qwen4_l3_r131072_attention_mask_k512.json) | 193.74 | 40.67 | -79.01% | 40/40 |
| [10 layers · R=2048 · masked attention](receipts/qwen4_all10_r2048_attention_mask_k512.json) | 233.22 | 173.92 | -25.42% | 40/40 |
| [10 layers · R=4096 · masked attention](receipts/qwen4_all10_r4096_attention_mask_k512.json) | 278.20 | 179.04 | -35.64% | 40/40 |
| [10 layers · R=8192 · masked attention](receipts/qwen4_all10_r8192_attention_mask_k512.json) | 272.76 | 150.51 | -44.82% | 40/40 |
| [10 layers · R=16384 · masked attention](receipts/qwen4_all10_r16384_attention_mask_k512.json) | 401.13 | 207.24 | -48.34% | 40/40 |
| [10 layers · R=32768 · masked attention](receipts/qwen4_all10_r32768_attention_mask_k512.json) | 620.80 | 212.10 | -65.83% | 40/40 |
| [10 layers · R=65536 · masked attention](receipts/qwen4_all10_r65536_attention_mask_k512.json) | 1177.65 | 378.51 | -67.86% | 40/40 |

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=1024 · dense attention](receipts/qwen4_all10_r1024_attention.json) | 207.72 | 140.28 | -32.46% | 40/40 |
| [10 layers · R=2048 · dense attention](receipts/qwen4_all10_r2048_attention.json) | 208.53 | 155.27 | -25.54% | 40/40 |
| [10 layers · R=4096 · dense attention](receipts/qwen4_all10_r4096_attention.json) | 264.85 | 180.17 | -31.97% | 40/40 |
| [10 layers · R=8192 · dense attention](receipts/qwen4_all10_r8192_attention.json) | 291.21 | 262.73 | -9.78% | 40/40 |
| [10 layers · R=16383 · dense attention](receipts/qwen4_all10_r16383_attention.json) | 493.29 | 412.19 | -16.44% | 40/40 |
| [10 layers · R=16384 · dense attention](receipts/qwen4_all10_r16384_attention.json) † | 495.04 | 487.69 | -1.48% | 28/40 |
| [10 layers · R=65536 · dense attention](receipts/qwen4_all10_r65536_attention.json) † | 1514.08 | 1450.65 | -4.19% | 35/40 |

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [10 layers · R=2049 · index + mask + attention](receipts/qwen4_all10_r2049_sparse_step_k512.json) | 653.81 | 147.96 | -77.37% | 40/40 |
| [10 layers · R=8192 · index + mask + attention](receipts/qwen4_all10_r8192_sparse_step_k512.json) | 846.77 | 157.85 | -81.36% | 40/40 |
| [10 layers · R=16384 · index + mask + attention](receipts/qwen4_all10_r16384_sparse_step_k512.json) | 1011.36 | 281.56 | -72.16% | 40/40 |
| [10 layers · R=32768 · index + mask + attention](receipts/qwen4_all10_r32768_sparse_step_k512.json) | 1363.08 | 293.81 | -78.44% | 40/40 |
| [10 layers · R=65536 · index + mask + attention](receipts/qwen4_all10_r65536_sparse_step_k512.json) | 1915.40 | 479.10 | -74.99% | 40/40 |

## Inkling-2 expert projections

Inkling-2 Small oQ4e, layer 0, NVFP4 group 16, hidden width 4608,
intermediate width 2304, 384 experts and top 8. The probe uses the local
router with synthetic BF16 inputs and loads only the selected expert
slices. Both arms use the same compact IDs. The baseline runs two MLX
`gather_qmm` calls with a compiled activation. The candidate uses
`moe_m4_swiglu_down`. Both include capped SwiGLU. Router selection and the
final weighted combination are excluded. This measures the two projections,
without running the full model. Correlated inputs add 0.1 times each row
to the first input.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [R=12 · correlated · 13 active · shared](receipts/inkling2_l0_r12_correlated_shared.json) | 1110.69 | 783.42 | -29.47% | 40/40 |
| [R=16 · correlated · 10 active · shared](receipts/inkling2_l0_r16_correlated_shared.json) | 1428.47 | 990.96 | -30.63% | 40/40 |
| [R=1 · independent · 8 active · direct](receipts/inkling2_l0_r1_independent_direct.json) | 104.82 | 95.99 | -8.42% | 40/40 |
| [R=1 · independent · 8 active · shared](receipts/inkling2_l0_r1_independent_shared.json) | 104.53 | 98.60 | -5.67% | 40/40 |
| [R=4 · independent · 31 active · direct](receipts/inkling2_l0_r4_independent_direct.json) † | 531.30 | 535.88 | +0.86% | 14/40 |
| [R=4 · independent · 31 active · shared](receipts/inkling2_l0_r4_independent_shared.json) † | 534.02 | 521.69 | -2.31% | 33/40 |
| [R=6 · correlated · 10 active · direct](receipts/inkling2_l0_r6_correlated_direct.json) | 549.03 | 519.25 | -5.43% | 40/40 |
| [R=6 · correlated · 10 active · shared](receipts/inkling2_l0_r6_correlated_shared.json) | 548.72 | 356.51 | -35.03% | 40/40 |
| [R=6 · independent · 45 active · direct](receipts/inkling2_l0_r6_independent_direct.json) † | 837.38 | 802.64 | -4.15% | 34/40 |
| [R=6 · independent · 45 active · shared](receipts/inkling2_l0_r6_independent_shared.json) | 832.82 | 753.31 | -9.55% | 40/40 |
| [R=8 · correlated · 12 active · shared](receipts/inkling2_l0_r8_correlated_shared.json) | 752.49 | 508.31 | -32.45% | 40/40 |
| [R=8 · independent · 61 active · shared](receipts/inkling2_l0_r8_independent_shared.json) | 1095.70 | 1014.68 | -7.39% | 38/40 |

### Four-product FP4 sums

These pairs compare the two MetalInfer dot product variants directly.
Both arms use the same routing plan and selected experts. The candidate
combines FP4 multiplication and addition within each group of four
products. The FP32 scale is applied before adding to the lane sum in
both arms. The gate checks both against MLX. These rows have a different
baseline from the preceding table.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 0 · R=12 · correlated · shared](receipts/inkling2_l0_r12_correlated_shared_dot.json) | 775.43 | 696.12 | -10.23% | 40/40 |
| [Layer 0 · R=16 · correlated · shared](receipts/inkling2_l0_r16_correlated_shared_dot.json) | 981.65 | 879.44 | -10.41% | 40/40 |
| [Layer 0 · R=1 · independent · direct](receipts/inkling2_l0_r1_independent_direct_dot.json) † | 96.11 | 93.61 | -2.60% | 39/40 |
| [Layer 0 · R=4 · independent · shared](receipts/inkling2_l0_r4_independent_shared_dot.json) † | 522.35 | 519.77 | -0.49% | 19/40 |
| [Layer 0 · R=6 · correlated · shared](receipts/inkling2_l0_r6_correlated_shared_dot.json) | 391.48 | 352.25 | -10.02% | 40/40 |
| [Layer 0 · R=8 · correlated · shared](receipts/inkling2_l0_r8_correlated_shared_dot.json) | 506.24 | 456.95 | -9.74% | 40/40 |
| [Layer 0 · R=8 · independent · shared](receipts/inkling2_l0_r8_independent_shared_dot.json) † | 997.56 | 1011.57 | +1.40% | 21/40 |
| [Layer 23 · R=8 · correlated · shared](receipts/inkling2_l23_r8_correlated_shared_dot.json) | 654.00 | 610.61 | -6.64% | 40/40 |

### Affine Q4 projections

The same checkpoint uses affine group-64 weights with separate BF16 scales
and biases in layers 40–47. These pairs cover both ends of that range.
The baseline is MLX `gather_qmm` with a compiled unscaled capped activation.
The candidate uses the same interleaved layout and expert ordering as the
NVFP4 path. Independent rows can have little weight reuse. At four such
rows, both MetalInfer strategies were slower than MLX.

| Workload | Baseline µs | Candidate µs | Change | Wins |
| --- | ---: | ---: | ---: | ---: |
| [Layer 40 · R=8 · correlated · 14 active · shared](receipts/inkling2_l40_r8_correlated_shared_affine.json) | 670.52 | 520.15 | -22.43% | 40/40 |
| [Layer 47 · R=1 · independent · 8 active · direct](receipts/inkling2_l47_r1_independent_direct_affine.json) † | 95.14 | 95.93 | +0.83% | 14/40 |
| [Layer 47 · R=4 · independent · 32 active · direct](receipts/inkling2_l47_r4_independent_direct_affine.json) | 525.95 | 575.60 | +9.44% | 5/40 |
| [Layer 47 · R=4 · independent · 32 active · shared](receipts/inkling2_l47_r4_independent_shared_affine.json) | 529.01 | 582.40 | +10.09% | 1/40 |
| [Layer 47 · R=6 · correlated · 10 active · shared](receipts/inkling2_l47_r6_correlated_shared_affine.json) | 479.92 | 406.97 | -15.20% | 40/40 |
| [Layer 47 · R=8 · correlated · 12 active · shared](receipts/inkling2_l47_r8_correlated_shared_affine.json) | 658.57 | 521.99 | -20.74% | 40/40 |
| [Layer 47 · R=8 · independent · 55 active · direct](receipts/inkling2_l47_r8_independent_direct_affine.json) | 1068.05 | 1136.12 | +6.37% | 7/40 |
| [Layer 47 · R=8 · independent · 55 active · shared](receipts/inkling2_l47_r8_independent_shared_affine.json) | 1067.21 | 996.71 | -6.61% | 37/40 |
