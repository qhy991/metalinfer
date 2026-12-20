# Measurement contract

A kernel's performance claim in this repo follows four rules.

1. Report raw paired samples. Each arm runs inside one process, one after
   another, under the same locks. The bench writes every sample. Do not
   report only a mean or a median.
2. Bind the claim to its environment. Record the Metal architecture string,
   the macOS version, the chip, and the source revision. A claim from another
   device or revision is a different claim.
3. Do not do speedup arithmetic across runs. Two numbers measured on different
   occasions are not a pair. Only the paired samples in one receipt are a
   pair.
4. Name the timing boundary. State what starts and stops the clock, and
   whether allocation, compilation, or host synchronization sits inside it.

A paired receipt has this shape. The bench binary writes it.

```
device: applegpu_g16g
os: 26.1
chip: M4
revision: 3a33231
boundary: one kernel launch, GPU to completion, no allocation
samples_ms: { stock: [...], candidate: [...] }
```

## Correctness before timing

A kernel passes its correctness gate first. The gate compares outputs against
an independent reference at every shape the kernel advertises. The reference
is a host implementation or another engine's op. A kernel whose gate fails
has no timing result in this repo.

## Qualification per architecture

Apple GPUs differ by generation. A geometry or tiling that wins on one
architecture can lose on another. A kernel gates its enablement on the
architecture string. Each accepted value comes from a paired receipt on a
device of that architecture.

A kernel that changes reduction order or rounding also needs the numerical
qualification on that architecture. A kernel that only changes geometry
keeps the paired timing gate. Output tiling, threadgroup shape, and
independent column splits fall in this second class.

## Python paired runs

The MLX, PyTorch MPS, tuning and local checkpoint commands share
`python/metalinfer/_measurement.py`. They take the shared Metal lock
(default `/tmp/enginetailor-metal.lock`) and the per-user lock
`~/.cache/enginetailor/metal-measure.lock`. Pass the same `--lock` as other
workers on a shared host. If either lock is busy, the Python harness
releases any partial acquisition before retrying. This lets other
workers take the locks in either order. Check for active Metal work before starting.
Each series requires three GPU utilization readings at or below 2% and
no identified competing process before and after timing. A missing GPU
reading fails the check. The preflight can wait up to 15 seconds for
idle readings. A failed post-run check discards the entire series.
When macOS reports a relative executable name,
the Python guard also checks its working directory for concurrent runs
under `apxel/runs/`. It does not inspect command-line arguments.
During in-process Python measurements the guard also checks the process
list at one-second intervals. If it sees a competing process, it discards
the entire series even when the GPU is idle again after the last pair.
Native child processes use the before and after checks. A brief workload
can still escape polling. Discard any run with observed contention.

For queued GPU calls, the harness warms at measurement depth for at least
0.5 seconds after the parity check. It alternates AB and BA order. Each
arm records all 40 samples, with the boundary and queue depth in the receipt.
Discard a series if either arm has missing, nonfinite or nonpositive samples,
a maximum over 1.5 times its median, or a ratio over 1.15 between the highest
and lowest consecutive eight-sample window medians. An observed stall or
inflated floor also invalidates the series. Never trim pairs or combine arms
from separate runs. The local recommendation needs at least 75% paired
wins and a median at least 5% lower. Small consistent changes can still
fall below this threshold.

The source digest covers the Python package, GPU shader bodies and shared
headers. The checkpoint tools additionally fingerprint the measurement
script and the files or tensor slices used. They record the model and
version without saving weights. See [local checkpoint measurements](local-models.md).
Report complete generation requests, cache prefill, isolated layers and
sampling separately. Comparisons between two MetalInfer strategies must
identify both strategies.

For `metalinfer tune --op nucleus`, compare the uncapped top-p sampler
with `selection="full"` on the same scores. Record rows, vocabulary size,
dtype, p, temperature and distribution. Draw normal scores with MLX seed
14. For `peaked`, add 24, 23, 22 and 21 to the first four scores before
casting. Check all ordered IDs, the FP32 maximum and denominator, and
sampled IDs for seeds 32 through 63. Time seed 42 at position 100 with
32 queued calls. Require both distributions to qualify independently for
automatic selection. These synthetic rows measure sampler latency. Use
the checkpoint cases below for performance on model outputs.

## What does not count

A model level result where the candidate and the baseline differ in more than
the kernel. The Clef GPU plus ANE 1.56 times against mlx-clef is this kind of
result. The apxinf pure GPU reference in that same table is 0.959 times. It is
a system result, not a kernel result.

A comparison against a baseline that is not the current stock. The reference
arm is whatever the target engine ships on the measured day.

A measurement with the wrong boundary. Construction, compilation, and warming
are reported separately from warm inference.

## Power receipts

Power is a second axis, measured apart from timing. `tools/power_bench.py`
takes a receipt for one kernel with the load from `metalinfer-bench power-loop`.
It samples the machine rails with `tools/power.py`, subtracts an idle window,
and divides by the number of kernel calls in the load window.

A power receipt is a whole-machine reading. The number includes the CPU, the
GPU, and the ANE rail together, so it counts only while nothing else uses them.

- Hold both measurement locks (`/tmp/enginetailor-metal.lock` and
  `~/.cache/enginetailor/metal-measure.lock`) for the whole run. A run that
  could not take both locks is not a receipt.
- Refuse the run when a foreign benchmark process is present. The tool checks
  before it starts and leaves any process it finds alone.
- Require at least 98 % sample coverage on every window. A stalled sampler
  leaves gaps, and the gap is not energy.
- Require the idle GPU rail below 2 W. Above that, the baseline is not idle.
- Subtract the idle baseline, then report the energy above it per call. Do not
  read precision into the digits.
- Compare power numbers only within one run and one machine. The A/A spread on
  this hardware is about 7 % at the joules-per-request level, so a smaller
  difference between two arms is not a difference.
- Read per-call energy against the loop's call time. A kernel that runs far
  below a millisecond leaves most of the load window in host launch, not GPU
  work, so the CPU rail carries the number. Prefer kernels with real GPU time
  per call, or compare one kernel against an alternative implementation of it
  inside the same run.
- Report energy-delay product as energy per call times latency per call, both
  from the same window.

The receipt carries the schema tag `metalinfer-power.v1` and a `valid` flag. A
receipt with `"valid": false` stays out of `evidence/receipts/`.

## Native command encoding

After the Rust gates and Python parity suite pass, run the guarded native
comparison from the checkout on an idle GPU.

```bash
PYTHONPATH=python python3 tools/bench_native.py --lock /tmp/enginetailor-metal.lock \
  --save-dir target/receipts
```

This builds the locked release binary. The Rust worker compiles the two
pipelines once, checks BF16 results from both paths, then warms both arms
for at least half a second. Every buffer starts from the same inputs and
performs 64 dependent add and RMSNorm stages with width 2048. Only the
encoder lifetime changes. The baseline creates 128 compute encoders. The
candidate uses one serial encoder. Every pair averages 12 completed
command buffers per arm.

The 40 alternating AB/BA pairs record three clocks on the same buffers.
Host encoding includes stream construction and final encoder closure.
Host wall time includes encoding, submission, waiting and timestamp access.
GPU time is the driver's end timestamp minus its start timestamp. The
clocks overlap. Report them separately. A stall or drift on any clock
invalidates the whole run. Source binding includes the Rust sources,
manifests, lockfile, Python harnesses and shader sources. The receipt
also records a hash of the executable. See the
[recorded comparison](../evidence/receipts/native_batch.md).

Use `tools/bench_native.py --case bindings --lock /tmp/enginetailor-metal.lock`
to isolate [fixed buffer binding](../evidence/receipts/native_bindings.md)
within one serial compute encoder. Each command buffer executes 64
dependent Gated DeltaNet steps on synthetic data with 16 heads of width
128. Both arms start from the same immutable state, then alternate two
banks of convolution histories and FP32 recurrent states. The candidate
prepares three fixed bindings outside the timing loop for the first step
and the two subsequent directions. The baseline binds all 11 inputs and
three outputs individually. Before timing, overwrite the output buffers
after the baseline, then compare both final banks bit for bit. Warm both
arms for at least 2.5 seconds. Apply the same 12 repeats, 40 pairs and
three clocks as the encoder comparison. Report host time separately.

Use `tools/bench_native.py --case cache --lock /tmp/enginetailor-metal.lock`
for a [host-only cache comparison](../evidence/receipts/native_cache.md).
The checkout must contain Git object `4a7d98f9a12cd536d3876e5f2056d93c888aaa20`.
The harness reads that launcher's Rust source into a temporary build
directory. It links both launchers with the same wrapper, specs and
dependencies. Each side warms both pipelines and runs both cached
launches on identical synthetic inputs. Require equal, finite, nonzero
BF16 outputs, clearing the output buffers between arms.

Each timed arm resolves 2048 cache hits alternating FP8 expert SwiGLU
and down projections. Include the cost of dropping each returned
`Launch`. Exclude shader compilation, tensor preparation, encoding and
GPU work. Callers that already retain a `Launch` and call `encode`
directly skip this lookup.

Use `tools/bench_native.py --case prepare` to measure preparation from
four pairs of synthetic BF16 matrices. The CPU baseline starts with host
weights and includes uploading the packed buffers. The GPU candidate
starts with the same data in resident Metal tensors. Both time the
production of ready-to-use device buffers, including allocation. Exclude
input placement, shader compilation, inference and final buffer release.
Check the descriptors, raw groups and all used payload and exponent words
before the warmup. Keep the same locking and source checks as the encoder
comparison.

See the [resident weight comparison](../evidence/receipts/native_prepare.md)
for the preparation workload. This result describes setup costs only.

For `tools/bench_native.py --case shared`, use the same four resident pairs
as input to both arms. Compare the independent GPU preparation with
the one-pass layout retaining the original matrices. Check the encoded
planes, byte descriptors and source handles. Time preparation, including
allocation and a wait for the results. Exclude the original weights from
both retained byte counts. See the [shared layout comparison](../evidence/receipts/native_shared.md).

## Local weights and repeated prompts

For paired checkpoint runs, identify the exact model, tensor format and
scope. Use the [local measurement commands](local-models.md). The
checkpoint guard hashes the operator sources, the active benchmark script
and the guard itself. Loading and warmup precede timing. The MLX-LM
request gate compares IDs, per-step log probabilities and all final cache
states. The `prefix` case runs the same model on both sides.
One arm starts with a new cache, the other forks a prepared prefix. The
reported prefix bytes include the allocated cache capacity. Its one-time
preparation is outside the measured interval. Use this case only to
describe repeated prompt reuse.
The `prefix_extend` case measures a new snapshot built by extending
an existing prefix or by processing the entire sequence. Match prefill
chunk boundaries, materialize all cache tensors and verify their values,
storage and subsequent logits. Exclude parent preparation and generation.

For `--weight-id`, hash the compact UTF-8 JSON map of filenames to SHA-256
digests with sorted keys and no whitespace. For raw text requests the
map also includes `tokenizer.json`. Use its first 12 hex characters
after `_w`. For quantized GDN cases record mode, bit width, group size,
key heads and value heads. The `gdn_gates` comparison holds QKV, Z and
state fixed and includes both A/B projections and the single-token step.
Only the candidate projects A/B inside the kernel. The `gates_request`
control uses otherwise identical unpacked views. Count the layers using
inline projections and run the normal whole-request parity gate.

The `sampled_optimized` case compares complete configurations. Use
MetalInfer's deterministic full-sort sampler with stock MLX-LM as the
reference. Use the auto-selected sampler and inference view in the
candidate, enabling lossless weights where qualified. Both arms start at
the full prompt length, with seed 42 and temperature 0.6. The default
settings are k=20 and p=0.95. For both `sampled` and `sampled_optimized`,
use `--top-k` and `--top-p` to specify a measured alternative in both
arms. Record the settings and FP32 sampler dtype in the receipt. Append
`_k<K>_p<100*P>` for nondefault settings before any prefix or weight tag.
When a prefix is supplied, the reference processes the entire sequence
and the candidate forks a prepared prefix and processes only the suffix.
Record cache and weight storage independently. Require identical IDs,
step scores and final caches. Keep preparation out of both timed arms.
Use these measurements for request latency only. The separate `sampled`
case isolates sampling on the same model.

For `--prompt-text`, include tokenization with the local `tokenizer.json`
and final text decoding in each timed request. Hash the UTF-8 input and
tokenizer file, record the tokenizer library version and check decoded
text equality. Do not add a chat template, add special tokens, filter
output IDs or stop on EOS. Measure time to the first returned ID from
the start of encoding. Measure subsequent emission from that return to
iterator exhaustion, before final synchronization and text decoding.
The per-request rate is `(generated_ids - 1) / emission_seconds`.
MLX-LM schedules one token ahead. These clocks describe host-visible
delivery with that lookahead. Check both phase series for stability and
require their sum to fit within each corresponding total time. Report
the median of the per-request rates, separate from complete request time.

For `nucleus`, compare stable full sorting and the parallel radix sampler
on one precomputed BF16 log-probability row. Set temperature 1, p=0.95,
no top-k cap, seed 42 and the position equal to the full prompt length.
Require identical order for the full vocabulary, identical FP32 maximum
and probability denominator, and identical tokens for seeds 32 through 63.
The `nucleus_request` case changes just the sampler on one inference view.
The `nucleus_optimized` case follows the same request and memory rules as
`sampled_optimized`, using the uncapped policy. Both cases require
identical generated IDs, per-step scores and final caches.

In `packed_stock` and `packed`, compare full greedy requests with a
losslessly packed inference view. Use stock MLX-LM as the reference
for `packed_stock` and the unpacked inference view for `packed`. Both
cases require identical IDs, per-step scores and final cache tensors.
The separate `packed_logits` case checks the entire output vector on
precomputed hidden rows. Qwen4 uses synthetic normal vectors in this
case. The dense `--pack` sweep checks every gate/up activation and
down projection. Record persistent packed buffer bytes and
the peak increase in active MLX memory above the loaded input tensors.
Measure preparation outside the timed samples for the warm comparisons.
In the separate `packed_once` case, build a new packed inference view
inside each candidate call and compare one complete request against
stock MLX-LM. Both arms start from loaded weights after compilation and
warmup. This case includes preparing the extra projections. It excludes
disk loading. Active MLX bytes exclude the allocator's free cache,
driver overhead and host allocations.

For `pack_prepare`, use the same list of resident matrices in both arms.
Compare a call to `LosslessBF16.prepare_many` with separate constructors,
including synchronization. Check the output and retained size of every
projection. Report both preparation peaks in the receipt. This measurement
excludes model execution. An allocator can reuse buffers across calls.
MLX-LM also clears cached allocations during generation. Inspect alternating
orders in `packed_once` before drawing conclusions about a short request.

For `shared_prepare`, compare batch preparation of the same resident
matrices with and without sharing the original raw groups. Check every
projection against the independent layout, including the pairs. Use
`shared_warm` to compare those layouts on complete greedy requests with
packing excluded. For `shared_once`, compare stock MLX-LM and a new
shared-weight view prepared inside each request. Both request cases
use fresh caches and verify IDs, step log probabilities and final cache
tensors. Report bytes for the additional packed planes and peak active
MLX memory, excluding weights already resident.

The PyTorch MPS checkpoint probe reads one BF16 matrix, one gate and
up pair or eight gate and up pairs. Hash the selected tensor bytes.
In `--sweep` mode, apply the pairs from layers 0 through 7 to one
vector each. Otherwise reuse the same weights. Compare eight independent
BF16 vectors against `F.linear`, with `F.silu` and a second projection
for a pair. Check every value at absolute tolerance 0.001 and relative
tolerance 0.01 for linear or 0.02 for SwiGLU. Require matching argmax IDs
for the linear probe. Report the maximum absolute error and number of
differing values. Both arms include submission and synchronization over
the same queue depth. Exclude preparation and checkpoint loading.

For an indexed text encoder without a model config, verify MFLUX metadata,
shard completeness, dimensions and per-tensor dtypes. Record the index
hash and hashes of the actual tensor bytes. Treat RMS epsilon, activation
and masking as explicit probe settings. Use the stored inverse frequency
vector to build the shared rotary table. Verify every BF16 value against
the reference and distinguish projection, Q/K processing, causal attention
and SwiGLU measurements from complete model requests. For `text_mlp`
use MLX projections and activation as the baseline. For `text_mlp_tiles`
use the same fused Metal 4 projection in both arms with different tile
orders. Require both schedules to match the MLX reference exactly.
For `text_project_steps`, start from identical normalized inputs. Time
a single Metal 4 Q/K projection against MLX projections followed by
`split_qk_norm_rope`. Verify both sets of outputs against independent
MLX projections, RMSNorm and RoPE. The `text_project` and
`text_qkv_attention` cases time the automatically chosen operator
against MLX directly. Only the latter includes V and attention.

The `head`, `head_sweep` and `head_step` cases measure greedy token IDs
without log probabilities. The baseline projects all rows in BF16.
The candidate screens with packed weights and rechecks in BF16. Record
its screening bit width and extra resident bytes. Both arms exclude
preparation and return device IDs. `head_sweep` times eight independent
projections on precomputed hidden vectors, including the first and last
prompt positions. `head_step` also times the prefix fork and incremental
forward. Check all IDs and, for the latter, all updated cache tensors.

For Qwen4, pass `--rows 1 --all-layers` to `tools/bench_experts.py` to
sweep independent expert projections. For each layer, the receipt stores
a SHA-256 hash of the sorted tensor-name-to-byte-digest JSON map encoded
as UTF-8 with compact separators. Router IDs and active expert lists
are recorded separately. The MLX arm uses weights expanded to BF16 prior
to timing. With `--compare-decode`, both projection arms use identical
raw FP8 weights and routing. Pair four-code and scalar E4M3 decoding,
checking the SwiGLU activation and down projection of both against the
expanded MLX weights before timing.

For a separate `--routed` comparison, select one layer and
keep all 256 experts in both banks. Include BF16 router projection,
top-k, normalization over the selected logits, every expert projection,
FP32 weighting and the gated shared expert. Compare all selected IDs,
probabilities, expert rows, their weighted sum and the final output.
The receipt hashes the complete layer and records the input seed.

The Qwen4 routing comparison can sweep the full bank of every layer
with `--all-layers --routed --routing shared --compare-routing`. Hold
all E4M3 expert weights and FP32 scales in memory for both arms. Keep
the untimed MLX reference small by expanding only the selected pairs
in their original order, including duplicates, one layer at a time.
Record `reference_expansion=selected_for_parity` for this case.
The timed baseline uses direct MetalInfer routing. The candidate
also builds the grouped plan. Include the router, expert computations,
weighted reduction and shared branch in both arms.

With `--routed --compare-decode`, use identical routes and a scalar
MetalInfer baseline. Keep the untimed per-layer expansion for full
Qwen4 sweeps. Adding `--routing shared --compare-routing` changes the
baseline to direct scalar routing and the candidate to grouped vector
decoding. Report the pair as a combined change. Do not attribute its
result to either implementation detail alone.

For indexed MiniCPM5-15B-A2.5B, use the same probe and layer digest
format. The projection-only arm preselects from real router scores.
With `--routed` include the FP32 router projection, the corrected
sigmoid ranking, normalization of the 16 uncorrected scores and
the configured multiplier. Both arms retain all 160 experts per
layer and compare the shared expert in addition to every routed
intermediate. Accumulate weighted rows in FP32 and round to BF16
before adding the shared branch. `--all-layers` skips the initial dense
layer and evaluates each MoE layer on the same synthetic input.
An incomplete `--shard` uses synthetic routing scores, excludes the
router and shared expert, and has a separate receipt name.
With `--routed --routing shared --compare-routing` the baseline uses
direct MetalInfer projections and the candidate includes slot planning.
Verify both against MLX. Label these pairs separately from MLX baselines.

Other Qwen4 operators use `tools/bench_hybrid.py` and retain
individual tensor digests. The `gdn_recurrence` pair starts with identical
FP32 normalized Q/K and decay, BF16 V and beta and FP32 state. Compare
both the BF16 readout and final FP32 state exactly to MLX-LM's packed
recurrence. The `gdn` and `gdn_project` cases also check convolution
history and gated outputs. Only `gdn_project` includes the projections.
The four-head causal scorer checks all scores
within relative tolerance 1e-5 and absolute tolerance 2e-5, exact masks
and the first eight block IDs. Sorting is excluded from `indexer`. The
`mask` and `index_mask` cases compare every Boolean token against MLX
stable selection. They record the number of four-token blocks retained.
Each sweep reuses
the same synthetic input at each layer. These results are specific to
the named operators and do not measure full-model generation.
