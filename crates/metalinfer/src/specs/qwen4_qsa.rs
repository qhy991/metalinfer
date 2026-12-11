//! Qwen4 sparse-attention (QSA) spec builders.
//!
//! The bodies under `kernels/gpu/qsa_*.metal` and the headers under
//! `kernels/include/qwen4_qsa_*.h` come from EngineTailor's qwen4 engine
//! (`attn_fused.py`, `qsa_fast.py`); `qsa_indexer_scores` is ApxInf's body,
//! which the engine reaches through its native `sparse_index` bridge. Each
//! builder below declares one of them.
//!
//! Every builder takes the geometry the kernel needs as arguments. The Qwen4
//! values live in [`crate::shapes::qwen4`]; the constants here are the rotary,
//! partition and dispatch numbers that describe how a kernel runs rather than
//! what the workload looks like.
//!
//! No builder declares [`crate::ExactnessClass::BitExactMlx`]. EngineTailor's
//! `qwen4-native-tip-reprofile-graph` run at candidate `37b80cc5` compared
//! composed pipelines with stock MLX, with `mx.array_equal` on `uint16`
//! patterns for a BF16 output: the index score with its mask on 30 trials,
//! and each SDPA Pass 1 with Pass 2 and its gate on 120. `qsa_fast.py` and
//! `attn_fused.py` are unchanged since. Each arm ran its own first stage, so
//! no comparison isolates one body.

use crate::shapes::qwen4;
use crate::{DType, KernelSpec, OutputSpec, TemplateArg};

/// Rotary width the checkpoint rotates, `head_dim * partial_rotary_factor`
/// (256 * 0.25). The engine passes `rotary.dim`; `qsa_fast.py` pins the
/// indexer's `inv_freq` at 32 entries, which is half of this.
pub const ROTARY_DIM: usize = qwen4::HEAD_DIM / 4;

/// Query heads per key/value head.
pub const GQA: usize = qwen4::ATTN_HEADS / qwen4::KV_HEADS;

/// Partition count of the dense path (`attn_fused._TWO_PASS_BLOCKS`).
pub const DENSE_BLOCKS: usize = 128;

/// Partition counts `qsa_fast._two_pass_blocks` picks on a 'd'-class GPU with
/// at least six simdgroups: below 16384 keys, below 65536, and above.
pub const MASKED_BLOCKS: [usize; 3] = [128, 512, 1024];

/// Thread count of `qsa_decode_select_mask`, both its grid and its threadgroup.
pub const SELECT_THREADS: usize = 1024;

/// Largest block count per thread `qsa_decode_select_mask` accepts.
pub const SELECT_MAX_PER_THREAD: usize = 32;

/// The architecture the engine verified these bodies on. No paired
/// metalinfer receipt exists for this family.
const QUALIFIED: &[&str] = &["applegpu_g17d"];

/// `qsa_prep_qk`: the q/k RMS norms and half-split MRoPE of `rows` projected rows.
///
/// Inputs `q_proj` `T [rows, heads * 2 * head_dim]` (each head's query then its
/// gate), `k_proj` `T [rows, kv_heads * head_dim]`, `q_scale` `F32 [head_dim]`,
/// `k_scale` `F32 [head_dim]`, `eps` `F32 [1]`, `position_ids` `I32` of rank
/// `pos_ndim`, `inv_freq` `F32 [rotary_dim / 2]`, `position_selector`
/// `I32 [rotary_dim / 2]`, `rope_scale` `F32 [1]`.
/// Outputs `queries` `T [1, heads, rows, head_dim]`, `keys`
/// `T [1, kv_heads, rows, head_dim]`.
/// Templates `T`, `QH`, `KH`, `D`, `ROT`, `POS_NDIM`.
/// Dispatch `[64 * (heads + kv_heads), rows, 1]` over `[64, 1, 1]`.
///
/// The body hard-codes `N_READS = 4` against a 64-thread group, so `head_dim`
/// is 256. `pos_ndim` is 3 for multimodal positions, where the body picks the
/// MRoPE axis through `position_selector`, and 2 otherwise. A `rope_scale`
/// other than 1 takes the YaRN path, which rotates in `T` under
/// `#pragma clang fp contract(off)`.
///
/// Exactness: `Unspecified`. `attn_fused.py`'s module docstring says the
/// kernels replace the MLX ops "with the same float operations in the same
/// order" and the norms follow MLX's `rms_single_row` "lane for lane". The
/// `qsa_prep_qk` gates match a host model of the body bit for bit. Neither is
/// a comparison with MLX.
pub fn qsa_prep_qk(
    dtype: DType,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_ndim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("qsa_prep_qk", gpu_body!("qsa_prep_qk.metal"));
    spec.inputs = vec![
        "q_proj".into(),
        "k_proj".into(),
        "q_scale".into(),
        "k_scale".into(),
        "eps".into(),
        "position_ids".into(),
        "inv_freq".into(),
        "position_selector".into(),
        "rope_scale".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("QH", TemplateArg::Int(heads as i32)),
        ("KH", TemplateArg::Int(kv_heads as i32)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("ROT", TemplateArg::Int(rotary_dim as i32)),
        ("POS_NDIM", TemplateArg::Int(pos_ndim as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "queries".into(),
            shape: vec![1, heads, rows, head_dim],
            dtype,
        },
        OutputSpec {
            name: "keys".into(),
            shape: vec![1, kv_heads, rows, head_dim],
            dtype,
        },
    ];
    spec.qualified_architectures = QUALIFIED;
    spec.fp_contract_off = true;
    (spec, [64 * (heads + kv_heads), rows, 1], [64, 1, 1])
}

/// `qsa_decode_index_score`: one decode step's indexer query norm, MRoPE and
/// pooled-block scores, emitted as sortable order keys.
///
/// Inputs `qk_raw` `BF16 [4 * 128]` (the four indexer query heads),
/// `q_scale` `F32 [128]`, `eps` `F32 [1]`, `pos_id` `I32` of rank `pos_ndim`,
/// `inv_freq` `F32 [32]`, `position_selector` `I32 [32]`, `rope_scale`
/// `F32 [1]`, `pooled_keys` `BF16 [blocks, 128]`, `divisor` `F32 [1]` (the
/// engine passes `sqrt(128)`).
/// Output `order_keys` `U32 [blocks]`, the score's bit pattern with NaN mapped
/// to `0xFFFFFFFF`, so a descending integer sort is a descending score sort.
/// Template `POS_NDIM`.
/// Dispatch `[ceil(blocks / 4) * 128, 1, 1]` over `[128, 1, 1]`: one
/// threadgroup per four blocks, one simdgroup per block.
///
/// The four heads and the 128 width are fixed by the body. `inv_freq` and
/// `position_selector` are indexed by `thread_index_in_simdgroup`, so 32
/// entries is the whole table; the engine rejects any other width.
///
/// Exactness: `Unspecified`. The 30/30 comparison the run records for the
/// index score with its mask is of the mask, which [`qsa_decode_select_mask`]
/// describes. The mask depends on the ranking of these order keys, not on
/// their bit patterns, and no comparison of the keys themselves exists. The
/// `qsa_decode_index_score` gate agrees with its host model on the ranking
/// and on the bits of a minority of keys.
pub fn qsa_decode_index_score(
    blocks: usize,
    pos_ndim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new(
        "qsa_decode_index_score",
        gpu_body!("qsa_decode_index_score.metal"),
    );
    spec.header =
        include_hdr!("mlx_preamble.h").to_string() + include_hdr!("qwen4_qsa_index_score.h");
    spec.inputs = vec![
        "qk_raw".into(),
        "q_scale".into(),
        "eps".into(),
        "pos_id".into(),
        "inv_freq".into(),
        "position_selector".into(),
        "rope_scale".into(),
        "pooled_keys".into(),
        "divisor".into(),
    ];
    spec.templates = vec![("POS_NDIM", TemplateArg::Int(pos_ndim as i32))];
    spec.output_shapes = vec![OutputSpec {
        name: "order_keys".into(),
        shape: vec![blocks],
        dtype: DType::U32,
    }];
    spec.qualified_architectures = QUALIFIED;
    spec.fp_contract_off = true;
    (spec, [blocks.div_ceil(4) * 128, 1, 1], [128, 1, 1])
}

/// `qsa_decode_select_mask`: the top-`block_topk` blocks of `order_keys`
/// widened to a per-token key mask, plus the causal tail.
///
/// Inputs `order_keys` `U32 [blocks]`, `tail_arr` `I32 [1]`.
/// Output `mask` `Bool [1, 1, 1, blocks * compress_ratio + tail]`.
/// Templates `K` (`block_topk`), `R` (`compress_ratio`), `PER` (keys per thread).
/// Dispatch `[SELECT_THREADS, 1, 1]` over `[SELECT_THREADS, 1, 1]`, which no
/// argument changes, so this builder returns the spec alone.
///
/// The host contract is `PER = ceil(blocks / SELECT_THREADS) <=
/// SELECT_MAX_PER_THREAD`, `0 < block_topk < blocks` and
/// `0 <= tail < compress_ratio`. A four-pass radix select finds the `K`-th
/// largest key and breaks ties by ascending block index, so the selected set
/// is the last `K` of a stable ascending sort of the keys.
///
/// The histogram counters are `threadgroup` atomics, so the output stays a
/// plain `device bool*` and the spec sets neither `atomic_outputs` nor
/// `init_value`: every mask byte is written.
///
/// Exactness: `Unspecified`. `qsa_fast.py`'s `decode_index_score_and_mask`
/// records "Isolated 10L exactness 30/30 array_equal across random and
/// hard-magnitude (1e-2, 1.0, 1e2) trials", and the run's RESULT says what
/// that compared: the mask, against the MLX path's mask. The mask is this
/// kernel's own output, but each arm's mask came from its own scores, so the
/// comparison does not isolate this body from [`qsa_decode_index_score`].
/// `qsa_fast.py` adds that it "selects exactly the same set (argpartition's
/// [-k:] is the last k of MLX's stable ascending merge sort)". The
/// `qsa_decode_select_mask` gate matches a host sort on every mask byte.
pub fn qsa_decode_select_mask(
    blocks: usize,
    block_topk: usize,
    compress_ratio: usize,
    tail: usize,
) -> KernelSpec {
    let mut spec = KernelSpec::new(
        "qsa_decode_select_mask",
        gpu_body!("qsa_decode_select_mask.metal"),
    );
    spec.inputs = vec!["order_keys".into(), "tail_arr".into()];
    spec.templates = vec![
        ("K", TemplateArg::Int(block_topk as i32)),
        ("R", TemplateArg::Int(compress_ratio as i32)),
        (
            "PER",
            TemplateArg::Int(blocks.div_ceil(SELECT_THREADS) as i32),
        ),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "mask".into(),
        shape: vec![1, 1, 1, blocks * compress_ratio + tail],
        dtype: DType::Bool,
    }];
    spec.qualified_architectures = QUALIFIED;
    spec
}

/// `qsa_dense_sdpa_pass1`: the partial online-softmax state of the two-pass
/// dense SDPA, one partition per `blocks`.
///
/// Inputs `queries` `T [1, heads, rows, head_dim]`, `keys` and `values`
/// `T [1, kv_heads, n_keys, head_dim]`, `n_keys` `I32 [1]`, `scale` `F32 [1]`.
/// Outputs `partials` `T [rows * heads * blocks * head_dim]`, `sums` and
/// `maxs` `F32 [rows * heads * blocks]`.
/// Templates `T`, `D`, `GQA`, `BLOCKS`.
/// Dispatch `[32 * kv_heads, heads / kv_heads, blocks * rows]` over
/// `[32, heads / kv_heads, 1]`.
///
/// Key `i` lands in partition `i % blocks`; row `r` of `rows` sees
/// `n_keys - rows + r + 1` keys, so a causal row set is one launch. The body
/// walks its partition's keys four ahead of the state updates
/// (`qwen4_qsa_dense_chain.h`) and reads the cache through `keys_strides` and
/// `values_strides`. `queries` is indexed without strides, so it must be
/// row-contiguous in `[1, heads, rows, head_dim]`.
///
/// Exactness: `Unspecified`. `qsa_fast.py` calls `dense_decode_sdpa_gate`
/// "Bit-exact 2-pass dense SDPA", but the 120/120 count in its docstring
/// belongs to the Pass-2 gate kernel, and this Pass 1 has no comparison of its
/// own. `attn_fused.py` says only that its kernels use "the same float
/// operations in the same order".
pub fn qsa_dense_sdpa_pass1(
    dtype: DType,
    rows: usize,
    head_dim: usize,
    heads: usize,
    kv_heads: usize,
    blocks: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let gqa = heads / kv_heads;
    let mut spec = KernelSpec::new(
        "qsa_dense_sdpa_pass1",
        gpu_body!("qsa_dense_sdpa_pass1.metal"),
    );
    spec.header =
        include_hdr!("qwen4_qsa_dense_chain.h").to_string() + include_hdr!("limits.h");
    spec.inputs = vec![
        "queries".into(),
        "keys".into(),
        "values".into(),
        "n_keys".into(),
        "scale".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("GQA", TemplateArg::Int(gqa as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "partials".into(),
            shape: vec![rows * heads * blocks * head_dim],
            dtype,
        },
        OutputSpec {
            name: "sums".into(),
            shape: vec![rows * heads * blocks],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "maxs".into(),
            shape: vec![rows * heads * blocks],
            dtype: DType::F32,
        },
    ];
    spec.row_contiguous = false;
    spec.qualified_architectures = QUALIFIED;
    (spec, [32 * kv_heads, gqa, blocks * rows], [32, gqa, 1])
}

/// `qsa_masked_sdpa_pass1`: the partial online-softmax state of the two-pass
/// masked SDPA, visiting only the unmasked keys of each partition.
///
/// Inputs `queries` `T [1, heads, 1, head_dim]`, `keys` and `values`
/// `T [1, kv_heads, n_keys, head_dim]`, `mask` `Bool [1, 1, 1, n_keys]`,
/// `scale` `F32 [1]`.
/// Outputs `partials` `T [heads, blocks, value_dim]`, `sums` and `maxs`
/// `F32 [heads, blocks]`.
/// Templates `T`, `D`, `V`, `BLOCKS`.
/// Dispatch `[32 * kv_heads, heads / kv_heads, blocks]` over
/// `[32, heads / kv_heads, 1]`.
///
/// Key `i` lands in partition `i % blocks`, as in MLX's `sdpa_vector_2pass_1`;
/// each partition ballots its mask bytes 32 at a time and visits only the
/// selected keys, in increasing order. The body reads `keys_shape`,
/// `keys_strides`, `values_strides`, `mask_strides` and `queries_strides`, so
/// the cache views need only be contiguous along `head_dim`.
///
/// Exactness: `Unspecified`. `qsa_fast.py` describes this kernel as MLX's two
/// passes "transcribed, except that a partition first ballots its mask bytes
/// 32 at a time ... same partitions, same visiting order, same float
/// operations, same bits". The 120/120 `uint16` `array_equal` in
/// `masked_decode_sdpa_gate` compares the output of this kernel composed with
/// [`qsa_sdpa_pass2_gate`], not the partials, sums and maxs this kernel
/// writes.
pub fn qsa_masked_sdpa_pass1(
    dtype: DType,
    head_dim: usize,
    value_dim: usize,
    heads: usize,
    kv_heads: usize,
    blocks: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let gqa = heads / kv_heads;
    let mut spec = KernelSpec::new(
        "qsa_masked_sdpa_pass1",
        gpu_body!("qsa_masked_sdpa_pass1.metal"),
    );
    spec.header = include_hdr!("limits.h").to_string();
    spec.inputs = vec![
        "queries".into(),
        "keys".into(),
        "values".into(),
        "mask".into(),
        "scale".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("V", TemplateArg::Int(value_dim as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "partials".into(),
            shape: vec![heads, blocks, value_dim],
            dtype,
        },
        OutputSpec {
            name: "sums".into(),
            shape: vec![heads, blocks],
            dtype: DType::F32,
        },
        OutputSpec {
            name: "maxs".into(),
            shape: vec![heads, blocks],
            dtype: DType::F32,
        },
    ];
    spec.row_contiguous = false;
    spec.qualified_architectures = QUALIFIED;
    (spec, [32 * kv_heads, gqa, blocks], [32, gqa, 1])
}

/// `qsa_sdpa_pass2_gate`: the merge of one decode row's partitions, fused with
/// the exact BF16 `sigmoid(gate)` epilogue.
///
/// Inputs `partials` `T [heads, blocks, head_dim]`, `sums` and `maxs`
/// `F32 [heads, blocks]`, `q_proj` `BF16 [heads * 2 * head_dim]` (the gate half
/// starts at offset `head_dim`).
/// Output `out` `T [1, 1, heads * head_dim]`.
/// Templates `T`, `D`, `BLOCKS`; `blocks` must be a multiple of 32.
/// Dispatch `[heads * 1024, 1, 1]` over `[1024, 1, 1]`: one threadgroup per
/// query head, one simdgroup per eight output channels.
///
/// `T` may be BF16 or F16 for the pass-1 partials, but the gate itself is read
/// and rounded as BF16 by `qwen4_qsa_sdpa_gate.h`, whose `bfloat` overloads
/// come from `mlx_preamble.h`. The body also needs `Limits<U>::finite_min`,
/// which that header does not supply, so this spec adds `limits.h`.
///
/// Exactness: `Unspecified`. `qsa_fast.py`'s `masked_decode_sdpa_gate` records
/// "Hard-magnitude exactness 120/120 uint16 array_equal (1e-3..1e3)". That
/// comparison is of the composed Pass 1, Pass 2 and gate. It shows the pair
/// is bit-exact as a pipeline, not that this kernel's output is bit-exact for
/// any partials it is handed.
pub fn qsa_sdpa_pass2_gate(
    dtype: DType,
    head_dim: usize,
    heads: usize,
    blocks: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("qsa_sdpa_pass2_gate", gpu_body!("qsa_sdpa_pass2_gate.metal"));
    spec.header = include_hdr!("mlx_preamble.h").to_string()
        + include_hdr!("qwen4_qsa_sdpa_gate.h")
        + include_hdr!("limits.h");
    spec.inputs = vec![
        "partials".into(),
        "sums".into(),
        "maxs".into(),
        "q_proj".into(),
    ];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("D", TemplateArg::Int(head_dim as i32)),
        ("BLOCKS", TemplateArg::Int(blocks as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, 1, heads * head_dim],
        dtype,
    }];
    spec.qualified_architectures = QUALIFIED;
    spec.fp_contract_off = true;
    (spec, [heads * 1024, 1, 1], [1024, 1, 1])
}

/// `qsa_indexer_scores`: the prefill indexer block scorer, from ApxInf.
///
/// Inputs `q` `BF16 [1, 4, rows, 128]`, `k` `BF16 [1, keys, 128]`, `params`
/// `I32 [4]` holding `rows, keys, compress_ratio, q_offset`.
/// Output `out` `F32 [1, rows, keys]`; a column past
/// `(q_offset + row + 1) / compress_ratio` gets `-FLT_MAX`, which is how the
/// pooled-causal mask reaches the top-k.
/// No templates.
/// Dispatch `[ceil(keys / 8) * 32, ceil(rows / 2), 1]` over `[32, 1, 1]`: one
/// simdgroup per 2x8 tile of the score sheet.
///
/// The score is the sum over the four heads of `max(q_h . k, 0)`, over
/// `sqrt(128)`, accumulated through `simdgroup_bfloat8x8` into
/// `simdgroup_float8x8`.
///
/// The engine uses it only for `rows >= 32`, below which it takes the MLX
/// path.
///
/// Exactness: ApxInf's `qsa_indexer.rs` says the MMA "preserves the exact FP32
/// K-accumulation order of the reference prefill indexer". The engine names
/// that reference, `_portable_indexer_scores`, a float32 MLX sum, but the
/// `qsa_indexer_scores` gate agrees with a host sum only to FP32 rounding, so
/// this spec declares no bit-exact MLX contract. Neither the body nor
/// `qwen4_qsa_indexer.h` carries an `fp contract(off)` pragma, so the flag
/// stays clear.
pub fn qsa_indexer_scores(rows: usize, keys: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let mut spec = KernelSpec::new("qsa_indexer_scores", gpu_body!("qsa_indexer_scores.metal"));
    spec.header =
        include_hdr!("mlx_preamble.h").to_string() + include_hdr!("qwen4_qsa_indexer.h");
    spec.inputs = vec!["q".into(), "k".into(), "params".into()];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![1, rows, keys],
        dtype: DType::F32,
    }];
    spec.qualified_architectures = QUALIFIED;
    (spec, [keys.div_ceil(8) * 32, rows.div_ceil(2), 1], [32, 1, 1])
}
