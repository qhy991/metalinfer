# Use local checkpoints with MetalInfer

The optional integration wraps selected operators of an existing MLX-LM
model. MLX-LM owns the model, tokenizer, cache and generation API.
The default inference view shares its weights. Optional lossless decode
projections and the ID-only greedy head use extra buffers in memory.
All checkpoint files stay unchanged.

## Find local weights

From the checkout, scan one or more checkpoint directories, model folders
or Hugging Face `hub` directories. This step needs only the Python standard
library. It reads local configuration, shard indexes and safetensors headers.
It never downloads files, executes checkpoint code or loads tensor payloads.
For models split into components, it also finds `transformer` and
`text_encoder` directories under a variant or a cached snapshot.

```bash
PYTHONPATH=python python3 -m metalinfer models /path/to/models ~/.cache/huggingface/hub
PYTHONPATH=python python3 -m metalinfer models "$MODEL" --json
```

The output lists the model type, number of available and expected shards,
and matching commands to run from this checkout. JSON includes each probe
as a list of arguments starting with the script path. The command exits
with status 1 if no probe matches. Check the GPU and run verification
before running a timed probe.

`complete` describes the file layout. A model still needs a matching
loader, supported layers and a qualified runtime. Use `--case inspect` for
the strict MLX-LM check. An operator probe covers selected tensors only.
For example, a partial MiniCPM5-MoE download can supply a complete bank of
expert matrices for one layer. The scanner suggests a layer only when
every expert has BF16 gate, up and down weights in the same shard.

## Check the runtime

Use Python 3.11 or later on Apple Silicon. Run this from the checkout.

```bash
uv run --locked --extra mlx-lm --python 3.12 metalinfer doctor --backend mlx-lm
```

For an existing environment, install `pip install '.[mlx-lm]'`. The inference
view supports Apple M5 Ultra (`applegpu_g17d`) and an opt-in packed
Qwen3-0.6B layout on Apple M4 (`applegpu_g16g`) with MLX 0.32.5 and
MLX-LM 0.32.2. The doctor command runs a Metal smoke test and reports the
runtime checks. It does not load a model. The core package, MLX operators,
PyTorch MPS and native Metal can be used independently of MLX-LM.

On the same pinned versions, `sampled`, `prefix` and `prefix_extend`
can also compare two requests on the original model when no layer
substitution qualifies. For example, on Apple M4 the sampler can change
while all transformer layers stay on MLX-LM. The `sampled` command
requires an automatic path distinct from full sorting. Cases measuring
layer substitutions still require a qualified inference view.

## Share a loaded model

```python
from pathlib import Path
from mlx_lm import load
from metalinfer.mlx_lm import inspect_model, optimize

path = Path("/path/to/local/checkpoint").resolve(strict=True)
model, tokenizer = load(str(path))
model.eval()
plan = inspect_model(model)
print(plan.reason or (plan.gdn_layers, plan.swiglu_layers))
fast = optimize(model)
```

`inspect_model` uses module metadata. It returns the zero-based layer
indices that would change, the layer count and a reason if there are
no new matches. The plan is independent of any particular prompt.
The cache and input conditions in the table below still apply at runtime.

To inspect a local checkpoint, set `MODEL` to the checkpoint directory.
`metalinfer inspect` asks the strict MLX-LM loader for a lazy model,
prints JSON and exits before any timing. The `pack_eligible` flag indicates
whether lossless projections are available. The `pack_min_nbytes` and
`pack_max_nbytes` fields bound the extra packed buffers before allocation.
The minimum allows one placeholder raw group per projection. The maximum
assumes every group needs a raw copy. The `pack_shared_nbytes` field gives
the exact size of the three encoded planes for `pack="shared"`.
These figures exclude temporary storage and any copies of strided sources.
The `selection_k20_p095` and `selection_k40_p095` fields describe top-k
20 and 40 with top-p 0.95 on a single FP32 row. The [text backbone options](#text-backbones-of-multimodal-checkpoints)
also work here. ASR still compares any saved tied output weights.
Use `--only gdn` or `--only mlp` to inspect a subset.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 metalinfer inspect "$MODEL"
```

The same report is available from `metalinfer.mlx_lm.inspect_local(path)`
and `tools/bench_mlx_lm.py --model "$MODEL" --case inspect`. To use
pre-tokenized IDs with a local text backbone, load it directly. This
entry point uses strict parameter matching, requires a local directory,
rejects custom checkpoint code and skips tokenizer loading.

```python
from metalinfer.mlx_lm import load_text_model, optimize

model = load_text_model("/path/to/local/checkpoint")
fast = optimize(model, pack=True)
```

Pass `fast` wherever you normally pass `model` to MLX-LM. Finish loading
adapters and weights first. The view reuses parameter objects and paths,
copies only the affected module hierarchy and leaves the original model
available. Use a fresh prompt cache when switching. Keep training, weight
updates and adapter changes on the original model and recreate the view
afterwards. Calling `optimize` on the same fully optimized view is idempotent.

| Operator | Conditions | Behavior |
| --- | --- | --- |
| Dense SwiGLU | BF16, ordinary bias-free linear layers, batch 1, one token, Qwen3 1024 → 3072 or 2048 → 6144, Qwen3.5 1024 → 3584 or Llama 2048 → 6144 | Fuses the gate and up projections with SiLU and multiplication. Preserves the down projection. |
| Qwen3.5 Gated DeltaNet | BF16, 16 key and value heads of width 128, four convolution taps, unsharded, batch 1, no mask, unpadded `ArraysCache` | For one token, updates convolution history and FP32 state and applies output gating in one kernel. Longer inputs fuse preparation, use the MLX-LM recurrence, then combine RMSNorm and the FP32 SiLU gate in `gdn_output`. |
| Qwen3.5 grouped Gated DeltaNet | 16 key and 32 value heads, affine Q4 with group size 64, U32 weights and BF16 scales, biases and activations. Same head width, convolution, cache and mask requirements. | Leaves the original quantized projections in place. Operates on their BF16 outputs, preserving FP32 recurrent state. No extra packed copy. See the [Clef Flash results](../evidence/checkpoints.md#clef-flash-4-bit), including the slower 128-token layer control. |

The view checks each layer separately. Unsupported models, runtime versions,
devices and training mode keep the original model. Ineligible calls on
a wrapped layer use its normal implementation. Quantized projections stay
on their original path. Use `optimize(model, gdn=False)` or
`optimize(model, swiglu=False)` to isolate one change. Setting
`MLX_GDN_PACKED=0` before creating the view disables the GDN substitution.
Standalone projection, Q/K rotation, sampling and paged-cache operators are
separate APIs. The view does not change sampling or the KV-cache layout.

## Pack frozen BF16 projections

For repeated single-sequence requests that return full logits or sample
tokens, use `pack=True` when memory permits. This prepares a second layout
for the dense gate and up projections, the Qwen3.5 linear attention QKV
and Z projections, and the output projection. The ordinary weights stay
available for embeddings and multi-token calls. The output still covers
every vocabulary entry. Build the view once, after loading the final weights.

```python
from metalinfer.mlx_lm import inspect_model, optimize, packed_nbytes

plan = inspect_model(model, pack=True)
fast = optimize(model, pack=True)
print(plan.pack, packed_nbytes(fast) / 2**20, "MiB extra")
```

On Apple M4, use `pack=True` with the frozen BF16 Qwen3-0.6B model.
It packs all 28 gate/up pairs (1024 to 3072) and the tied 151936 × 1024
vocabulary matrix. The [Mac mini run](../evidence/checkpoints.md#mac-mini-m4-text-generation)
used 488.76 MiB of extra storage. Check `pack_eligible` in `metalinfer inspect`.
The default view, `pack="shared"`, disabled SwiGLU, partial matches and
M4 Pro or Max chips keep the original model. Only single-token decode
uses the new buffers. Reuse the prepared view across requests.

On M5 Ultra the qualified layouts are the 24-layer Qwen3.5 text backbones with
width 1024 and vocabulary 248320 or 248100, the 42-layer MiniCPM5
Llama layout with width 2048 and vocabulary 130560, and the 28-layer
Qwen3 ASR backbone with width 2048 and vocabulary 151936. Other layouts
keep the ordinary inference view. `optimize(fast, pack=True)` can also
upgrade a shared-weight view. To release the extra memory, drop all
references to the packed view and any pending computations that use it.
Rebuild after any change to the parameters.

The [paired results](../evidence/checkpoints.md#lossless-bf16-projections)
record the retained bytes and the additional peak active MLX memory
during preparation, above the already loaded model. Budget for the
ordinary model, decoding cache and runtime temporaries as well.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case packed_stock --prompt 32 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

`packed_stock` compares the packed view with unmodified MLX-LM.
`packed` isolates the effect of packing on the existing inference view.
`packed_logits` compares one output projection with a raw BF16 matrix-vector
product. Each case excludes layout preparation.

Use `--case packed_once` to include the preparation of a new packed view
inside each request. This helps decide whether to use packing for one
request on an already loaded model. It still excludes disk loading, shader
compilation and tokenization.

For individual operators, call `metalinfer.LosslessBF16(weight)` or
`metalinfer.LosslessBF16(gate, up)` and reuse the returned callable.
Weights must be BF16 matrices of shape `[N, K]` with K divisible by 128.
A BF16 input `[..., K]` returns `[..., N]`. Each input row is processed
as an independent vector. Multi-row GEMM can round differently. Groups
of 128 weights share a base exponent. The sign and mantissa remain
intact and four bits encode the exponent offset. Groups spanning more
than 15 exponent steps use their original BF16 bits. The extra buffers
can exceed the original matrix size for wide exponent spreads. Check
`projection.nbytes` for the actual size. Native Metal callers can use
`metalinfer::LosslessBf16::new`, upload the result and reuse its four
buffers with the BF16 input as the fifth binding.

### Reuse resident weights

When the original matrices stay resident and frozen, the shared layout
can skip the prefix scan and the copy into a separate raw buffer. It
retains 193 bytes per 128 BF16 elements. A one-byte descriptor holds
either the base exponent or 255 to read that group from its original
matrix. This applies to the same model layouts as `pack=True`.

```python
from metalinfer.mlx_lm import inspect_model, optimize, packed_nbytes

plan = inspect_model(model, pack="shared")
fast = optimize(model, pack="shared")
print(plan.pack, packed_nbytes(fast) / 2**20, "MiB extra")
```

Start from the original model or an unpacked view. Calling `optimize`
on an already prepared projection keeps the existing layout. For a
standalone MLX operator, use `LosslessBF16(weight, share_weights=True)`
or `LosslessBF16.prepare_many(matrices, share_weights=True)`. The reported
byte count excludes the source weights. Noncontiguous weights can need
a retained contiguous copy. Use the default independent layout if the
operator must outlive the original storage.

For the [paired measurements](../evidence/checkpoints.md#reuse-resident-weights),
run the command above with `--case shared_prepare` for setup, or
`--case shared_warm` for warm requests. Both compare against independent
packed buffers. Use `--case shared_once` to include preparing the shared
layout inside one request and compare against stock MLX-LM.

### Prepare several matrices

If the model is already resident, avoid a round trip to the CPU for
each matrix. The MLX and native interfaces below accept a mix of single
matrices and SwiGLU pairs and preserve input order. The encoders read
gate and up from separate inputs. The packed buffers are independent
of their sources.

```python
from metalinfer import LosslessBF16

ffn, logits = LosslessBF16.prepare_many([(gate, up), output_weight])
hidden = ffn(x)
scores = logits(x)
```

The example assumes matching input widths. The matrices may otherwise
have different shapes. MLX batches up to 32 MiB of rank and descriptor
scratch space at a time, with larger individual matrices processed alone.
The limit excludes output storage, alignment copies and other allocations.
Use `--case pack_prepare` with `tools/bench_mlx_lm.py` for a paired
comparison against individual constructors on every eligible projection.

With Rust, pass existing contiguous BF16 tensors on the launcher's device.
Finish pending writes before preparing a group and retain the resulting
buffers for reuse. Split long lists if temporary storage is limited.

```rust
use metalinfer::PreparedBf16;

let packed = PreparedBf16::prepare_many(
    &launcher, &[(&gate, Some(&up)), (&output_weight, None)],
)?;
let (spec, grid, group) = packed[0].spec(1);
let mut inputs = Vec::from(packed[0].buffers().clone());
inputs.push(x); // [1, width] BF16
launcher.launch(&mut stream, &spec, &inputs, &[out], grid, group)?;
```

For the shared layout use `metalinfer::SharedBf16` in place of
`PreparedBf16`. The call pattern is identical. Its five input buffers
include handles to both original matrices, with the BF16 activation
appended as the sixth binding. Keep both weights unchanged throughout
the lifetime of the projection. See the [native paired timings](../evidence/receipts/native_shared.md).

### PyTorch MPS projections

On a PyTorch build with `torch.mps.compile_shader`, use BF16 tensors on
the MPS device. This projection is inference-only. The stored weights
retain every BF16 bit. Float accumulation order and the SiLU evaluation
can change individual rounded values compared with PyTorch.

```python
import torch
import metalinfer.torch as mit

with torch.inference_mode():
    ffn = mit.LosslessBF16(gate, up)
    logits = mit.LosslessBF16(output_weight)
    hidden = ffn(x)
    scores = logits(x)
```

To compare with PyTorch on a checkpoint, use its exact safetensors
keys. The following example uses MiniCPM5-2B. For a single projection,
use `--weight lm_head.weight` and omit `--up`.

```bash
uv run --locked --no-dev --extra torch --python 3.12 python tools/bench_mps_projection.py \
  --model "$MODEL" --weight model.layers.0.mlp.gate_proj.weight \
  --up model.layers.0.mlp.up_proj.weight \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

The default applies one weight or pair to eight independent inputs.
Add `--sweep` to the gate/up example to apply a different pair to each
input, from layer 0 through layer 7. This checks the effect of weight
reuse. The eight vectors do not depend on one another. See the
[measured errors and timings](../evidence/checkpoints.md#pytorch-mps-projections).

## Reuse a fixed prompt prefix

For repeated requests with identical leading token IDs, prepare a prefix
once on a loaded evaluation model or its inference view. A snapshot holds
the MLX-LM `KVCache` and `ArraysCache` states in memory. Nothing is saved to
disk. Fork it once per request. Each call returns a new list with its own
mutable state, including the GDN history and recurrent tensors.

```python
import mlx.core as mx
from mlx_lm.generate import generate_step
from metalinfer.mlx_lm import PromptPrefix

# Example IDs stand in for the shared beginning of each tokenized prompt.
prefix = PromptPrefix(fast, mx.arange(2048))
print(prefix.length, prefix.nbytes)
suffix = mx.arange(2048, 2080)
tokens = list(generate_step(suffix, fast, prompt_cache=prefix.fork(), max_tokens=32))
```

Split the complete token sequence at the last shared ID. The suffix
must contain at least one token. Rebuild the snapshot after changing
weights, adapters, the model view or any prefix token. Keep the prefix
private to requests allowed to reuse that context. Release it when done.
`prefix.nbytes` counts cache tensors, including allocated KV capacity.
On the pinned runtime, each fork gets independent MLX array handles and
shares the original storage until an update. Budget additional memory for
the active requests' cache updates.

The default prefill chunk size is 2048. For an exact comparison with a
fresh request, use the same chunk boundaries. A different boundary can
change floating-point results. MLX-LM sees only suffix tokens in a
forked call. Logits processors that need the entire token history must
also be given the prefix history by the caller.

Measure warm reuse against the same model processing the complete prompt.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case prefix --prompt 2080 --prefix-length 2048 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

The measured request includes the fork, suffix, decoding and host
synchronization. Preparation of the shared state is excluded. The
command compares every ID, log probability and final cache tensor.
Use this comparison for repeated requests with a known common prefix.

### Branch a longer prefix

If several requests share another section after the initial prompt,
prepare that section once with `extend`. Each call processes only the
additional token IDs. The parent and sibling snapshots remain usable.
Keep the evaluation model alive for as long as you plan to extend its
prefixes. A snapshot holds a weak reference to the model.

```python
section = prefix.extend(mx.arange(2048, 2080))
other = prefix.extend(mx.arange(3000, 3016))
assert (prefix.length, section.length, other.length) == (2048, 2080, 2064)
tokens = list(generate_step(mx.array([2080]), fast,
                            prompt_cache=section.fork(), max_tokens=32))
```

The child inherits the parent's prefill chunk size unless you pass a
different `prefill_step_size`. A new chunk starts at the branch point.
Each snapshot retains its cache. Check `nbytes` and release unused branches.
The `prefix_extend` benchmark compares preparing the child with rebuilding
it in full, using the parent length as the chunk size on both sides.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case prefix_extend --prompt 2080 --prefix-length 2048 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

## Sample one request

For reproducible top-k / top-p decoding, give the existing MLX-LM generator
a fresh sampler per request.

```python
from mlx_lm import generate
from metalinfer.mlx_lm import make_sampler

sampler = make_sampler(seed=42, temperature=0.6, top_k=20, top_p=0.95)
answer = generate(fast, tokenizer, prompt="Explain how a cache works.",
                  sampler=sampler, max_tokens=32)
```

The callback accepts one log-probability row `[1, vocab]`. It computes
probability weights in FP32 on the GPU and advances a SplitMix64 position
on each invocation, including MLX-LM lookahead. Set `base_pos` to the first desired
RNG position. A second request with the same position and seed needs a
new sampler. The nucleus denominator covers the whole vocabulary before
restriction to the best k. MLX's built-in sampler has its own random
stream and filtering policy. Use `selection="full"` as a stable-sort control
for the same MetalInfer sampling policy. Omit the sampler entirely for
MLX-LM's default greedy mode.

To compare full configurations, run a seeded request on the stock model
with the full-sort control and on the inference view with automatic
sampling. The candidate uses lossless projections where qualified. Add
`--prefix-length` for the repeated-context case. Prefix preparation
and packing are outside these measurements. See the
[request results](../evidence/checkpoints.md#combined-sampled-requests).

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case sampled_optimized --prompt 128 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case sampled_optimized --prompt 2080 --prefix-length 2048 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Keep the RNG position aligned with the original prompt when reusing
a prefix. For a suffix of 32 IDs after a shared 2048-ID prefix, pass
`base_pos=2080` to both samplers.

### Uncapped top-p

Omit `top_k` when the sampling policy specifies only a temperature and
a cumulative probability threshold. The set of eligible tokens can then
span most of the vocabulary.

```python
sampler = make_sampler(seed=42, temperature=1.0, top_p=0.95)
```

On `applegpu_g17d` with MLX 0.32.5, automatic radix selection covers one
BF16, FP16 or FP32 row of 130560, 151936, 201024, 248100 or 248320 scores.
The [measured settings](../evidence/receipts/nucleus-g17d.md) are the
example above, p=0.95 at temperature 0.6, and p=0.9 at temperature 0.7.
See `selection_uncapped_p095_bf16` and `selection_uncapped_p095_f32`
in `metalinfer inspect` for the temperature 1 settings. The fraction
of the vocabulary retained can vary even at a fixed p. See the
[checkpoint results](../evidence/checkpoints.md#uncapped-top-p-sampling)
for the effect on whole requests.

To compare implementations directly, use `selection="full"` or
`selection="radix"`. Rows of up to 262144 scores take two stable byte
passes for BF16 and FP16, or four for FP32. Ties retain ascending token ID
order. As in the MLX Metal reference, both signs of zero and values that
are subnormal after promotion to FP32 tie. Nonfinite scores are ineligible.
The GPU computes the mass of
each 32-token block in parallel, then accumulates the block totals in
the same FP32 order as the full-sort control. Noise depends on the token
ID and position, so parallel execution leaves the seed stream unchanged.

Use the same local checkpoint for both arms. Each command takes both
Metal locks. The first measures sampling from one precomputed row and
checks all sorted IDs, the denominator and 32 seeds. The second runs the
same inference view twice and switches only the sampler. The third also
changes model operators and uses eligible packed weights.

```bash
for trial in nucleus nucleus_request nucleus_optimized; do
  uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
    --model "$MODEL" --case "$trial" --prompt 128 --tokens 32 \
    --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
done
```

To measure the sampler without a model, pass rows, vocabulary size, dtype
(`bf16`, `f16` or `f32`), p, temperature and the input distribution.
The `peaked` case raises the first four logits of the `normal` case.

```bash
for pattern in normal peaked; do
  uv run --locked metalinfer tune --op nucleus --case 1 151936 f32 0.95 1 "$pattern" \
    --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
done
```

For [bounded sampling](../evidence/receipts/topk-adaptive-g17d.md), the following command compares compact selection
with full sorting on synthetic FP32 logits. The four values specify the
row count, vocabulary size, k and p. Use `--op merge` to compare fused
and blocked selection or `--op mass` to isolate parallel normalization.

```bash
PYTHONPATH=python python3 -m metalinfer tune --op adaptive --case 1 248320 40 0.95 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/profiles
```

## Select only the greedy token

Use `make_greedy_head` when a caller needs the next token ID and already
has access to final hidden states. Prepare it once after loading the
weights. The ordinary `optimize` view and MLX-LM generation API continue
to return full logits and log probabilities. They never prepare this
additional data automatically.

```python
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from metalinfer.mlx_lm import make_greedy_head

head = make_greedy_head(fast)
print(head.screened, head.nbytes / 2**20)  # extra persistent MiB
cache = make_prompt_cache(fast)
hidden = fast.model(mx.arange(128)[None], cache=cache)
next_id = head(hidden[:, -1:])  # uint32, shape [1, 1]
mx.eval(next_id)
```

The input to `fast.model` in this example consists of synthetic token IDs.
For a bias-free BF16 matrix `w` of shape `[vocab, width]`, the standalone
equivalent is `mi.GreedyHead(w)`. Calling the resulting object on `x`
returns the same shape as `mx.argmax(x @ w.T, axis=-1)`. It cannot supply
probabilities or apply logit processors. Use the ordinary output layer for
sampling, beam search or scoring. Recreate the prepared object after
weight or adapter changes.

The screen uses a 4-bit estimate per weight at width 1024 and 5 bits
at width 2048. For each group of 64 weights, the product of the input
and reconstruction-error L2 norms bounds the dot product error. An
extra allowance covers FP32 accumulation and BF16 storage. The screen
recomputes the top estimate with the original weights and lowers the
threshold by a full BF16 bin plus an arithmetic allowance. The exact pass
reads original BF16 rows for all possible winners and chooses the lowest
token ID among equal scores. Candidate storage covers the full vocabulary.
With many ties the screen can keep all rows and cost more than a full
projection. No candidate count or intermediate score travels to the CPU.

The automatic path is qualified on MLX 0.32.5 and `applegpu_g17d` for the
single-row BF16 projections in the [paired results](../evidence/checkpoints.md#greedy-token-id-without-log-probabilities).
The standalone operator also recognizes the
[Qwen4 output matrix](../evidence/checkpoints.md#qwen4-vocabulary-projection)
of shape `[248320, 2048]`, measured with synthetic rows. The six
MLX-LM text backbones have separate comparisons for incremental steps
with 128 and 2048 cached tokens. For Qwen3-ASR's `[151936, 2048]`
projection the packed copy groups channels by standard deviation across
the first 16384 rows. This keeps high-variation channels together and
limits extra rechecks on long prompts. The exact pass uses the original
order. Set `group_columns=False` on `mi.GreedyHead` or pass
`--no-group-columns` to a head probe to compare the original order.
Other layouts and multi-row calls use MLX. Pass `implementation="full"`
to disable screening or `"screen"` to measure it explicitly on the
qualified runtime with width 1024 or 2048 and 4096–262144 vocabulary rows.
Preparation is synchronous. The receipts report the extra persistent
tensors separately from temporary preparation memory.

## Reproduce a request

Run `./scripts/verify.sh` first. Check for other Metal work and use an idle
GPU. Set `MODEL` to a local directory containing `config.json` and
`model*.safetensors`. This probe uses MLX-LM's strict weight loader with
remote code disabled. The default input is a sequence of integer token IDs.

```bash
export MODEL=/path/to/local/checkpoint
export HF_HUB_OFFLINE=1
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case generate --prompt 2048 --tokens 32 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Both arms use the same parameters and synthetic prompt `arange(L)`.
The test compares every greedy ID, per-step log probability and final cache
tensor. Each timed request starts with a fresh cache, exhausts
`generate_step`, synchronizes the stream and checks IDs. Weight loading,
compilation, warming, tokenization and EOS stopping are outside the boundary.
Use `--only gdn` or `--only mlp` for single-substitution controls. The default
uses all matching layers.
When benchmarking multiple checkpoints of one model type, add `--weight-id`
to the MLX-LM measurement. Its receipt name includes the first 12 hex
digits of a SHA-256 digest over the sorted config and weight file hashes,
including the tokenizer file for raw text runs.
Choose distinct output directories for repeated runs on the same weights.

To isolate sampling, use `--case sampled --prompt 128 --tokens 32`.
Both arms use the same model and MetalInfer sampling settings
(seed 42, initial position L, temperature 0.6, k=20 and p=0.95).
The comparison changes only the selection method, from `full` to `auto`.
To exercise the wider merge, add `--top-k 64 --top-p 0.95`. Both
`sampled` and `sampled_optimized` accept k in {20, 40, 50, 64} and p
in {0.9, 0.95, 1}. The second case also includes model-level changes.
Nondefault settings appear in the receipt filename.

### Measure raw text through decoded output

Pass `--prompt-text` instead of `--prompt` for a local model with
`tokenizer.json`. The benchmark uses the checkpoint tokenizer directly,
without a chat template or automatic special tokens. Each timed request
encodes the input, creates a fresh cache, generates a fixed number of IDs,
synchronizes and decodes the output including special tokens. It keeps the
model and tokenizer loaded. The command hashes the text in the receipt.
Use a public prompt because command arguments can appear in process listings.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
  --model "$MODEL" --case sampled --weight-id --tokens 32 \
  --prompt-text '请用简短的中文解释，为什么大语言模型在生成文本时要使用 KV 缓存？' \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Use `--case sampled_optimized` for Qwen3-0.6B on M4 to compare stock
layers and full sorting with the prepared view and automatic sampling.
The two sides start with empty caches. Use at least two output tokens.
The receipt reports time to the first
returned ID and the subsequent emission rate separately. The same text
input works with `generate` on devices with qualified layer substitutions.
See the [clock boundaries](measure.md#local-weights-and-repeated-prompts).

### Text backbones of multimodal checkpoints

The local probe recognizes MiniCPM-OCR and Qwen3-ASR from their model
types, and D3-Lite from its Qwen3.5 model configuration and separate
`readout.safetensors`. The options below override this detection. They map the saved
tensor names to the corresponding stock text loader with strict weight
checks. Every timing uses synthetic text IDs.

| Option | Text loader | Excluded |
| --- | --- | --- |
| `--text-backbone d3` (alias `--d3-text`) | Qwen3.5 with D3-Lite tensor names | Separate readout and image processing |
| `--text-backbone minicpm-ocr` | Qwen3.5 using MiniCPM-OCR-1.0 language weights | Vision tower and image merger |
| `--text-backbone qwen3-asr` | Qwen3 using the thinker's text configuration and weights | Audio encoder and transcription pipeline |

For Qwen3-ASR, the loader verifies equality if the checkpoint stores a
separate output projection while declaring tied embeddings. No custom model
code is executed. The two-class MiniCPM-OCR-Jev scoring checkpoint has a
different output contract.

### Other measurement boundaries

| Other case | Input | Scope |
| --- | --- | --- |
| `prefill` | e.g. `--prompt 2048` | Fresh cache through evaluation of all cache states. The parity gate also verifies every prompt logit. |
| `gdn` | `--prompt 1` or `2048` | First GDN layer including projections, starting from a 32-ID cache. |
| `gdn_gates` | `--prompt 1` | A/B projections and decode, with QKV and Z already computed. Checks every independent layer's output and both cache tensors. |
| `gates_request` | `--prompt 32 --tokens 32` | Greedy requests on the same unpacked inference view with separate or inline A/B projections. The inline path is experimental. |
| `gdn_output` | `--prompt 2048` | First layer RMSNorm and SiLU gate. Both arms start with the same precomputed recurrence output and gate. |
| `mlp` | `--prompt 1` | First dense feed-forward layer, reusing the same weights across 128 calls per sample. |
| `mlp_sweep` | `--prompt 1` | Every dense feed-forward layer once with its own weights and input. Four sweeps per sample. |
| `head` | `--prompt 128` | Screened versus full projection and argmax on the last precomputed hidden row. 32 calls per sample. |
| `head_sweep` | `--prompt 128` | Eight independent single-row projections spread across the prompt. Four sweeps per sample. |
| `head_step` | `--prompt 129` or `2049` | One incremental forward returning an ID, including a fork of the cache for all preceding inputs. Four independent calls per sample. |
| `qk` | `--prompt 1` or `2048` | First attention module's projected Q/K tensors, excluding reusable table construction. |
| `projections` | `--prompt 1` | Four projections for each GDN layer on separately normalized copies of one embedding. |
| `mpp` | e.g. `--prompt 4096` | Layer 0 gate and up projections with SwiGLU, excluding the down projection. |
| `sample` | `--prompt 128` | Fused and full-sort MetalInfer sampling on a fixed final logit vector. Checks top 20 and 32 seeds. |

All three `head` probes explicitly request screening to make the comparison
reproducible even for shapes where automatic selection keeps the full
projection. The warm boundary excludes preparation and reading back the
ID. The `head_step` parity check also compares all updated cache tensors.

Both MLP cases include the gate, up and down projections, SwiGLU, dispatch,
allocations and `mx.eval`. Each layer gets its own precomputed normalization
of the same embedding. These inputs are independent, so the sweep omits
attention and the dependency between successive layers. Repeating one
layer can reuse cached weights. Use `generate` to evaluate the effect on a
request with interleaved attention and a growing cache.

```bash
for case_name in mlp mlp_sweep; do
  uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_mlx_lm.py \
    --model "$MODEL" --case "$case_name" --prompt 1 \
    --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
done
```

The `mass` case uses the same logits and parity gate as `sample` and
compares `selection="parallel"` with `selection="fused"`. To compare the
same strategies on synthetic FP32 logits, run
`uv run metalinfer tune --op mass --case 1 248320 20 0.95 --lock /tmp/enginetailor-metal.lock`.

## Measure prefill and dense projections

On a Metal 4 device, `mi.mpp_swiglu_gemm(gate, up, x)` combines gate and up
projections with SwiGLU. It expects BF16 matrices of shape `[N, K]` and a
BF16 input `[..., K]` with M flattened rows. M, N and K must be positive
multiples of 64. The output has shape `[..., N]`. Gains depend on the
shape, so the inference view keeps the original prefill MLP.

The dense sweep reads specific safetensors matrices directly. Each set
gets an independent synthetic input. It checks both the activation and
the down projection against MLX-LM. Set `MODEL` to the matching checkpoint.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_dense.py \
  --model "$MODEL" --component tts-predictor \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Choose the component matching the local weights.

| Component | BF16 matrices |
| --- | --- |
| `tts-predictor`, `tts-talker` | Qwen3-TTS-12Hz-1.7B predictor or talker |
| `ocr-jev` | MiniCPM-OCR-Jev |
| `d1-text`, `lfm3` | D1-2B text or LFM3-1.7B feed-forward matrices |
| `dflash2` | Qwen4 DFlash2 draft layers only |
| `qwen4-shared`, `minicpm5-shared` | Qwen4-35B-A3B-FP8 or MiniCPM5-15B-A2.5B shared experts |

Pass `--pack`
to use a `LosslessBF16(gate, up)` projection per layer and keep each
ordinary BF16 down projection. These [matrix comparisons](../evidence/checkpoints.md#dense-layer-sweeps)
exclude the rest of each model and all media processing. In particular,
the shared expert cases skip routing, any shared output gate and the
weighted sum with routed experts. The LFM3 sweep benefits from packing
at the cost of additional memory. Neither DFlash2 variant cleared the
adoption threshold on the tested device.

On `applegpu_g17d`, the 512-output, 2048-input shared expert uses one
SIMD group per gate/up pair with `swiglu_gemv`. The packed version assigns
one SIMD group to each projection and exchanges a single BF16 value.
Start with the ordinary BF16 weights when memory is limited.

## Inspect Inkling-2 expert weights

The Inkling-2 Small oQ4e probe uses the checkpoint's quantization defaults
and per-layer overrides. It reads the router and slices only the chosen
experts from each tensor. Layers 0–39 of the measured checkpoint use
group-16 NVFP4. Layers 40–47 use group-64 affine Q4.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_inkling.py \
  --model "$MODEL" --layer 0 --rows 6 --correlated --routing shared \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Omit `--correlated` for independent synthetic inputs. Try `--routing direct`
to skip slot construction. Both arms use the same compact expert indices.
The router is checked against a full sort before timing. Only the gate/up
projection, capped activation and down projection are timed.

For NVFP4, `--compare-dot` compares the FP4 inner product with and without
fused multiply-add. The default selects FMA on MLX 0.32.5 and
`applegpu_g17d` for shared BF16 inputs with 384 experts, 6, 8, 12 or 16 rows,
top 8, output width 4608 and input width 4608 or 2304. Both versions round the
scaled product to FP32 before accumulation. Independent rows share fewer
weights, so compare against your own routing distribution.

For affine Q4, try `--layer 47 --rows 8 --correlated`. Supply both bias
tensors when calling the operator. The gate/up rows must be interleaved.
`x` is BF16, `w13` and `w2` are U32-packed, and each scale or bias is BF16
with shape `[experts, output_width, input_width // 64]`.

```python
import metalinfer as mi

y = mi.moe_m4_swiglu_down(
    x, w13, s13, w2, s2, ids, group_size=64,
    gate_up_biases=b13, down_biases=b2, gate_cap=4.0, up_cap=25.0,
)
```

Each successful run records 40 alternating AB/BA pairs in JSON and a
Markdown summary. Choose a distinct output directory for repeat runs with
the same case name. The [measurement rules](measure.md) describe stability
checks and the [results](../evidence/checkpoints.md) include inconclusive
cases and the exact timing boundaries.

## Measure MiniCPM5 experts

For a complete indexed MiniCPM5-15B-A2.5B directory, run the full expert
path on one layer first. The 27-layer sweep keeps the BF16 banks for
layers 1 through 27 resident. Layer 0 is dense. Leave room for the
original tensors, stacked matrices and working memory.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --routed --layer 1 --rows 1 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --routed --all-layers --rows 8 --correlated --routing shared \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Both arms compute the FP32 router projection, rank sigmoid scores with
the learned correction, then normalize and scale the original scores.
The input has 2048 channels and each of the 160 routed experts has
512 hidden channels. The sweep compares IDs, scores, all 16 selected
outputs per row, their weighted reduction, the shared branch and the
sum. Each layer sees the same synthetic input. Omit `--routed` to pick
the routes before timing and retain only the selected weights.

```python
ids, scores = mi.moe_router_sigmoid_topk(logits, correction, 16, scale=cfg["routed_scaling_factor"])
rows = mi.bf16_swiglu_down(x, gate, up, down, ids)
output = mi.moe_combine_shared(rows, scores, shared_output)
```

Supply finite FP32 logits and correction. The reduction pairs ranks
`i` and `i + 8` before summing the eight partials in FP32. It rounds to
BF16 before adding the BF16 shared output. For Qwen4, pass eight
routes and the raw BF16 shared gate logits as the fourth argument.

For a partial MiniCPM5-15B-A2.5B checkpoint, set `MODEL` to the directory
containing its configuration and a shard with complete expert matrices.
The second local shard has layers 14 and 15. The router is missing, so
this example uses seeded synthetic scores to pick 16 of 160 experts.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --shard model-00002-of-00006.safetensors \
  --layer 14 --rows 8 --correlated --routing shared \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

In Python, pass BF16 `x[R,K]`, `gate[E,H,K]`, `up[E,H,K]`, `down[E,K,H]`
and uint32 `ids[R,top_k]` to
`mi.bf16_swiglu_down(x, gate, up, down, ids, routing="shared")`. The
result has shape `[R,top_k,1,K]`. For BF16, the Python default `auto`
selects shared routing for a full bank of 160 experts, 8 rows, 16 routes,
K=2048 and H=512 on `applegpu_g17d` with MLX 0.32.5. Other inputs use
`direct`. The CLI defaults to `direct` for reproducible comparisons.
The `shared` mode includes grouping in the timed call. The projection-only
benchmark keeps the selected experts resident and remaps the IDs accordingly.
The same options apply to the Qwen4 FP8 probe below. Omit `--correlated`
to use independent inputs. With it, each input is the first row plus 0.1
times the corresponding random row. Synthetic router scores follow the
same rule. A partial shard supports only the projection comparison.
For a direct comparison of the grouping strategy, use `--routed`
with `--routing shared --compare-routing`. This keeps the other
MetalInfer operators fixed. Both paths must still match MLX.

## Measure Qwen4 operators

Set `MODEL` to a local Qwen4-35B-A3B-FP8 directory with its config, index
and all shards needed by the selected layers. The commands below work
directly on local tensors. They do not require a Qwen4 model implementation.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --rows 1 --all-layers \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts

uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_hybrid.py \
  --model "$MODEL" --case hyper --all-layers --rows 1024 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Choose `--layer 0` to measure one layer. The first command checks exact BF16
SwiGLU and down projection equality for each selected expert. Both arms
use the same precomputed routes. The candidate reads raw E4M3 bytes and
FP32 scales. For weights `[E, out, in]` the scales have shape
`[E, out // 128, in // 128]`. Gate and up are separate matrices.
MLX expands the selected matrices to BF16 before timing. The sweep
excludes shared experts, the final reduction and the router.

To measure E4M3 decoding alone, use the following pair with the same
selected raw weights and routes. Both implementations scale each block
in FP32 and round to BF16 before multiplication. One converts four
adjacent codes together. Both must match the MLX check exactly.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --all-layers --rows 8 --routing shared --correlated --compare-decode \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

In Python, pass `vectorized=True` to `mi.block_fp8_swiglu_down`. In Rust,
apply `specs::with_vectorized_fp8` to the spec from `specs::block_fp8_moe`
for both projections. The [projection measurements](../evidence/checkpoints.md#qwen4-35b-a3b-fp8-expert-projections)
show the largest reduction for eight correlated rows with shared routing.
On `applegpu_g17d` with MLX 0.32.5 the default `routing="auto"` uses
the grouped plan and vector decoder for gate weights [256, 512, 2048]
and expert IDs [8, 8]. The shape comes from the
[full-bank comparisons](../evidence/checkpoints.md#router-through-the-shared-expert).
Other shapes use direct scalar decoding. An explicit `routing` of
`"direct"` or `"shared"` uses the scalar decoder unless overridden.

Use `--routed` with one layer to include the router, weighted combination
and gated shared expert. Both arms hold the complete 256-expert bank.
Expect a higher setup cost and memory footprint than the probe that loads
only selected weights. This [operator comparison](../evidence/checkpoints.md#router-through-the-shared-expert)
uses the same BF16 router and shared weights on both sides. It normalizes
selected logits in FP32, stores BF16 scores and combines routed outputs
in FP32 before rounding to BF16.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --routed --layer 0 --rows 8 --routing shared --correlated \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

To compare routing across all 40 layers, keep all 256 experts per layer
in FP8 and expand only the selected matrices in the untimed MLX check.
The two timed arms use the same raw weights and differ only in whether
they build and reuse a grouped plan. Allow about 30 GiB for the expert
arrays, plus scales, shared weights and transient allocations. Each layer
runs independently on the same input. Omit `--correlated` for independent
rows.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_experts.py \
  --model "$MODEL" --routed --all-layers --rows 8 --routing shared --compare-routing \
  --correlated --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Add `--compare-decode` to this command for shared vector decoding
against direct scalar decoding. Drop `--compare-routing` while keeping
`--compare-decode` to measure only the decoder change in the same MoE
workload. Both checks include all 40 banks and compare all six
intermediate and final outputs with MLX.

The `hyper` command compares compiled MLX and compiled MetalInfer layer
operators. For the separate vocabulary probes, omit layer selection and use
`--rows 8`. Each sample queues independent synthetic hidden vectors.
The output matrix stays in BF16 in this otherwise FP8 checkpoint.

| Case | Scope |
| --- | --- |
| `packed_logits` | Compute all vocabulary scores from the raw BF16 output matrix or a lossless copy. |
| `head` | Compare BF16 projection and argmax with a screened, exactly rechecked token ID. Both arms return device IDs. |
| `hyper` | Each BF16 row packs four 2048-wide streams. Pass the FP32 scale `1 + hc_norm.weight.astype(mx.float32)` and the separate BF16 down, injection and up matrices to `mi.hyper_read`. The outputs are the mixed vector and four injection gates per row. |
| `hyper_add` | Inject a precomputed attention branch and read the updated streams with the MLP hyper-connection weights. The attention gates are computed from the checkpoint before timing. |
| `router` | Top 8 of 256 BF16 logits, smaller ID first for ties. FP32 softmax over the selected logits, then BF16 weights. |
| `router_project` | Also includes the BF16 projection from 2048 input channels. |
| `gdn` | Linear-attention operators from the precomputed QKV, Z, A and B projections through gated normalization. One token uses fused decode. More rows use the chunked path. |
| `gdn_recurrence` | Only the recurrence, starting with precomputed normalized Q/K, values, decay, update gate and state. Returns BF16 readout and FP32 state. |
| `gdn_gates` | Single-token decode with inline A/B projections versus separate MLX A/B projections on the same MetalInfer step. QKV and Z are precomputed. |
| `gdn_project` | Adds the four input projections and the output projection to `gdn`. |
| `indexer` | Four BF16 query heads of width 128 and one shared bank of compressed keys. Use `--rows 2048`. The probe projects, normalizes and mean-pools before timing. Only causal scores are timed. |
| `mask` | Stable selection and Boolean expansion from precomputed causal scores. Use `--rows 4096 --top-k 512`. |
| `index_mask` | Includes causal scoring, selection and mask construction. The input projection and preparation stay outside timing. |
| `qk` | Interleaved Q/gate, K, RMSNorm, 64-channel rotation and contiguous head-major output. Projections are precomputed. |
| `decode_scores` | Normalize and rotate the last raw index query, then score the complete pooled keys. Use `--rows 4097` for a 4097-token history. |
| `decode_mask` | Adds top-k block selection and Boolean expansion to `decode_scores`. |
| `attention` | One dense query over `--rows` keys with BF16 sigmoid gating, including the two-pass merge. |
| `attention_mask` | Both arms have the same precomputed token mask. Measures the masked attention and output gate alone. |
| `sparse_step` | Times index-query normalization, rotation, scoring, block selection, masked attention and the output gate. Main Q, K, V and pooled index keys are prepared beforehand. |

### Four-stream read

Use `--case hyper --rows 1` for decode or supply the prefill row count.
`mi.hyper_read` returns `(mixed, gate)` with last dimensions 2048 and 4.
Single rows use fused vector projections. On MLX 0.32.5 and
`applegpu_g17d`, prefill with 128, 256, 512, 1024, 2048 or 4096 rows
uses Metal 4 for the up projection and mixing. The four projected
streams stay in registers until their mean is written. Pass
`implementation="matmul"` to keep the MLX projections for prefill.
Auto also keeps MLX for smaller matrices where the accumulation order
can affect BF16 rounding.

When a branch and its four gates are ready, fold the update into
normalization for the next read. The branch has width 2048 and the
gates have width 4. Leading dimensions must match the residual.

```python
residual, mixed, next_gates = mi.hyper_add_read(
    residual, branch, gates, next_scale, next_down, next_inject, next_up,
)
```

The returned residual includes the update. Supply the weights of the
next read and keep the incoming gates from the previous one. The call
leaves the input arrays unchanged.

### Linear attention

Use `--case gdn_project --all-layers --rows 1` or `--rows 1024` to
[measure the 30 linear-attention layers](../evidence/checkpoints.md#gated-deltanet)
independently. The baseline uses MLX-LM's packed recurrence. The probes
compare every element of the output, three-token convolution history
and FP32 state. No cross-layer state is carried between calls.

```python
y, history, state = mi.gdn_decode_step(
    qkv, z, a, b, history, conv_weight.swapaxes(1, 2), state,
    a_log, dt_bias, norm_weight, eps=1e-6, variant="qwen4",
)
```

The example starts with the stored convolution weight `[8192, 1, 4]`,
BF16 history `[1, 3, 8192]` and an MLX-layout FP32 state
`[1, 32, 128, 128]` indexed by value channel then key channel.
For chunks, pass the same variant to `gdn_prefill_inputs` and
`gdn_output`. It preserves FP32 normalized Q/K and softplus and selects a
sigmoid gate. The default `qwen3_5` uses BF16 normalized Q/K and softplus
and a SiLU gate. In Rust the three corresponding `_with_variant` builders
accept `specs::GdnVariant::Qwen4`.

For single-token inputs, `mi.gdn_decode_step(..., gate_input=x)` accepts
the two A/B weight matrices in place of projected A/B activations. Use
BF16 `x[1,1,K]` with 16 key heads. The allowed gate matrices are
BF16 `[16,1024]` for Qwen3.5 or `[32,2048]` for Qwen4. With 32 value
heads and K=4096 on Qwen3.5, supply a `(weight, scales, biases)` triple
for each affine Q4 gate. The group size is 64. The Rust builder is
`specs::gdn_decode_with_gates`. The [paired controls](../evidence/checkpoints.md#gdn-decode-gate-projections)
show why the MLX-LM view keeps its separate A/B calls.

```python
q, k, v, g, beta, history = mi.gdn_prefill_inputs(
    qkv, a, b, history, conv_weight.swapaxes(1, 2), a_log, dt_bias, variant="qwen4",
)
y, state = mi.gated_delta_prefill(q, k, v, g, beta, state)
y = mi.gdn_output(y, z, norm_weight, eps=1e-6, variant="qwen4")
```

On `applegpu_g17d` with MLX 0.32.5, batch one, 16 key heads, 32 value
heads and FP32 Q/K, the default uses eight lanes per state row at
128, 1024 and 2048 tokens. Other shapes use four. Pass `lanes=4`, `8`,
`16` or `32` to measure a specific mapping. The hybrid benchmark pins
eight lanes for its chunked candidate.

### Sparse attention

The indexer accepts a BF16 query tensor `[4, M, 128]` and keys `[N, 128]`.
It returns FP32 `[M, N]` scores. `first_query` is the absolute position of
row 0. A key is visible only once its full block has arrived. A masked
score is the most negative finite FP32 value. `implementation="simd"`
supports tails. The Metal 4 implementation requires multiples of 32
queries and 64 keys. On `applegpu_g17d` with MLX 0.32.5, the auto path
selects Metal 4 for 512, 2048, 4096 or 8192 queries starting at zero
with `compression=4` and `N=M/4`. Other layouts use SIMD. To request
Metal 4 explicitly for a full tile, set `implementation="mpp"`.

```python
scores = mi.qsa_indexer_scores(q, pooled_keys, first_query=0)
mask = mi.qsa_block_mask(scores, top_k=512)
```

Pass a budget of 1 to N **blocks** for N complete four-token blocks, up
to 32768 blocks. The selection ignores nonfinite and masked scores and
breaks ties by earlier block ID. With one decode query, pass `tail=1`,
`2` or `3` for an incomplete current block. These extra tokens are visible
in **every** row. For causal prefill, leave the tail at zero. The output
is a Boolean array of shape `[M,4*N+tail]`. The budget is an explicit
operator parameter, independent of any model-specific budget units.

Attention cases default to layer 3, or use the ten full-attention
layers with `--all-layers`. The other cases default to layer 0.
Each layer sees the same synthetic input independently. Timings exclude
the rest of inference. To include the index and attention in one run, use

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_hybrid.py \
  --model "$MODEL" --case sparse_step --all-layers --rows 16384 --top-k 512 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

For Q/K preparation, `mi.qsa_prep_qk` takes a BF16 projection
`[L,Hq,512]` with the gate in each head's second half, BF16 K
`[L,Hkv,256]`, two FP32 scales `[256]`, uint32 positions `[L]`
and 32 FP32 inverse frequencies. The probe uses one-dimensional
positions. Supply scales with the checkpoint's offset already applied.
Normalization rounds to BF16 before rotating the first 64 channels.
The fused rotation in `qsa_prep_qk` and `qsa_decode_scores` requires
MLX 0.32.5 on the `applegpu_g17d` GPU. Other configurations use MLX
operations to preserve the reference rounding and block ranking.

For one decode step with a populated cache, use

```python
scores = mi.qsa_decode_scores(raw_query, pooled_keys, index_scale, pos, inv_freq)
mask = mi.qsa_block_mask(scores, top_k=512, tail=keys.shape[2] % 4)
output = mi.qsa_gated_attention(query, keys, values, query_gate, mask)
```

Here `raw_query` is `[4,128]`, `pooled_keys` has one row per complete
block, `index_scale` is FP32 `[128]` and `pos` is uint32 `[1]`. Supply
at least 512 complete blocks for this example. The main query is
`[1,Hq,1,256]`, keys and values are `[1,Hkv,N,256]`, and `query_gate`
is the original `[1,Hq,512]` projection. Omitting the mask selects all
keys. The result is BF16 `[1,1,Hq*256]`. Explicit `splits` values
from 32 through 1024 in multiples of 32 force the two-pass operator.
Changing that number can change BF16 rounding of partial results.

The default on `applegpu_g17d` with MLX 0.32.5 uses MetalInfer for
16 query heads, two KV heads, scale 1/16 and 1024–16383 keys without
a mask, or 2048–131072 keys with a mask. Long masked runs used a budget
of 512 blocks. The operator does not read the mask back to check density.
Use the dense call when all keys are visible. Other valid configurations
use MLX attention and the separate BF16 sigmoid gate.

## Measure the MiniMax-H3 text encoder

Set `MODEL` to `FL2VA/text_encoder` for the Qwen3-VL weights.
The probe reads selected tensors for one layer. It uses synthetic
activations and consecutive one-dimensional text positions.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_h3.py \
  --model "$MODEL" --case text_attention --rows 1024 --layer 0 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Use `text_qk` for RMSNorm and RoPE on precomputed Q and K, `text_project`
to include the Q and K projections or `text_attention` to include causal
attention on precomputed Q, K and V. The candidate reuses an FP32 table
for `mi.split_qk_norm_rope`. These [operator measurements](../evidence/checkpoints.md#minimax-h3-qwen3-vl-text-encoder)
exclude image encoding and other layers.

### Fuse the Q and K projections with normalization and rotation

If your pipeline already has the normalized BF16 input `x`, pass it in
shape `[B,L,K]` with the two BF16 projection matrices `[H*128,K]`, two
length-128 RMSNorm weights and a shared FP32 cosine/sine table `[L,128]`.

```python
import metalinfer as mi

q, k = mi.project_qk_norm_rope(x, proj_q, proj_k, q_norm, k_norm, table, eps=1e-6)
```

Each result is head-major `[B,H,L,128]`. On `applegpu_g17d` with MLX
0.32.5, the following batch-one shapes use one Metal 4 dispatch.

| Input width | Q / KV heads | Sequence lengths |
| ---: | ---: | ---: |
| 4096 | 32 / 8 | 4096 |
| 5120 | 64 / 8 | 2048, 4096 |

Other inputs, including partial rotation with a 64-wide table, use MLX
projections followed by `split_qk_norm_rope`. Shorter inputs can use a
different MLX reduction order for the smaller K matrix. The raw Rust
`specs::mpp_project_qk_norm_rope` builder requests Metal 4 directly.
Use `tools/bench_text_encoder.py --case text_project_steps` for the
[direct comparison](../evidence/checkpoints.md#fused-qk-projection) with
separate projections plus `split_qk_norm_rope`. Use `text_project` or
`text_qkv_attention` for comparisons with MLX.

## Measure BF16 text encoder projections

For Qwen-Image, set `MODEL` to the MFLUX `text_encoder` directory. The
probe accepts an index-only export after checking the MFLUX metadata
and the projection shapes and dtypes in every shard. The local 4-bit
export has BF16 text projections. Its FP32 `rotary_emb.inv_freq` tensor
supplies the one-dimensional rotary frequencies. RMS epsilon 1e-6,
SwiGLU and causal masking are explicit test settings. The loader does
not construct a model or require the image transformer's shards.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_text_encoder.py \
  --model "$MODEL" --case text_qkv_attention --rows 1024 --layer 0 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

This entry point also accepts the MiniMax-H3 Qwen3-VL text encoder above.
Use `text_qkv_attention` for Q, K and V projections, Q/K normalization
and rotation, and causal attention. The output projection is excluded.
The narrower `text_qk`, `text_project` and `text_attention` cases have
the same boundaries as the H3 probe. The separate `text_mlp` case times
gate and up projections with SwiGLU, excluding the down projection.
Use one row for GEMV or a multiple of 64 for Metal 4 MPP.
For a [tile scheduling comparison](../evidence/checkpoints.md#swiglu-tile-order),
use `--case text_mlp_tiles` with 512, 1024 or 2048 rows on either
encoder. Qwen-Image also accepts 128 and 256 rows. This pair isolates
the change in tile order within MetalInfer. Use `--case text_mlp` for
a direct comparison with MLX.

## Measure MiniMax-H3 on local DiT weights

Point `MODEL` at the `FL2VA/transformer` directory containing
`config.json`, `model.safetensors.index.json` and the referenced shards.

```bash
uv run --locked --no-dev --extra mlx-lm --python 3.12 python tools/bench_h3.py \
  --model "$MODEL" --case project --rows 1024 --layer 0 \
  --lock /tmp/enginetailor-metal.lock --save-dir target/receipts
```

Use `--case qkv` to start after QKV projection, `--case project` to include
projection, or `--case attention` for split, normalization, rotation and
unmasked attention on precomputed QKV. These comparisons use compiled MLX as
the baseline. Choose `--case quant` for one fused gate, AdaLN and INT8 launch
against two separate MetalInfer launches. Row indices must point at valid
condition groups. Inputs and position IDs are synthetic. The probe uses
only selected transformer weights. See the
[separate timing boundaries](../evidence/checkpoints.md#minimax-h3-dit-projections-and-modulation).

For existing integrations, `mi.h3_qkv_rope_bf16` keeps its serial H3 norm
by default. Pass `norm_mode="mlx"` to use the MLX BF16 rounding boundaries
and parallel SIMD reduction in either Python backend. In Rust use
`specs::h3_qkv_rope_bf16_simd`. The rotary half width must be divisible by
four and at most 64. Choose the norm convention required by your model.
