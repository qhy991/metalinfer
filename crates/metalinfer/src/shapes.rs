//! Fixture dimensions for the compile-contract tests, gates, and benches.
//!
//! A kernel takes its geometry at launch, so nothing here is part of the kernel
//! API. The constants exist so a dimension the repository verifies at appears
//! once: the spec builders in [`crate::specs`], the compile-contract tests, the
//! gates, and the benches read a name instead of a bare literal.
//!
//! Each submodule is one lane of the apxinf ingest (PR #270 / #271). Only the
//! workload geometry lives here. Dispatch-only numbers (threadgroup size, block
//! count, chunk size, quantization `bits`, NVFP4 group size) stay at the call
//! site: they describe how a kernel runs, not what the workload looks like.

/// Row width of the fused residual + RMSNorm kernel. The body stores the
/// normalized half at offset `2048` and scales the variance by `1/2048`, so the
/// width is fixed by the kernel rather than chosen by the caller. The
/// `rmsnorm_bf16` and `add_bf16` baseline arms are compiled at the same width so
/// the paired bench compares equal work.
pub const PACKED_RMS_WIDTH: usize = 2048;

/// Packed output row length of the fused residual + RMSNorm kernel, the residual
/// followed by the normalized values.
pub const PACKED_RMS_LEN: usize = 2 * PACKED_RMS_WIDTH;

/// The Inkling-2 lane: the Tier-1 GPU kernels apxinf ran for Inkling-2 decode and
/// prefill.
pub mod inkling2 {
    // -- residual stream and row-GEMV geometry ----------------------------------

    /// Residual-stream width. Row-GEMV input width, the RMSNorm row width, and
    /// the `K` of the loopmix GEMVs.
    pub const HIDDEN: usize = 2048;

    /// Row-GEMV output width of the out-projection and LM-head kernels (twice
    /// [`HIDDEN`]).
    pub const OUT_DIM: usize = 4096;

    /// Fused QKV projection output width (three times [`HIDDEN`]).
    pub const QKV_OUT: usize = 6144;

    /// `multirow_gemv_qkv3` slice boundaries: Q ends at [`QKV_Q_END`], K at
    /// [`QKV_K_END`], V at [`QKV_OUT`].
    pub const QKV_Q_END: usize = 4096;
    pub const QKV_K_END: usize = 5120;

    /// Decode row count for the multi-row and slot kernels.
    pub const DECODE_ROWS: usize = 4;

    /// Row width of the L2-clip, fused RMSNorm, and attn-residual kernels.
    pub const ROW_DIM: usize = 4096;

    // -- attention -------------------------------------------------------------

    /// Attention head width (`xattn_*`, `nax_full_attention`, `prefill_mix_*`,
    /// `prefill_gate_out`).
    pub const HEAD_DIM: usize = 128;

    /// Verify-attention query head count.
    pub const XATTN_HQ: usize = 32;

    /// Verify-attention query-per-KV group size.
    pub const XATTN_GQA: usize = 8;

    /// Verify-attention KV head count.
    pub const XATTN_KV_HEADS: usize = XATTN_HQ / XATTN_GQA;

    /// Verify-attention key/value sequence length.
    pub const XATTN_SEQ: usize = 64;

    /// Relative-position table width.
    pub const XATTN_REL_WIDTH: usize = 16;

    /// Sliding verify window.
    pub const XATTN_WINDOW: usize = 4096;

    /// Query head count of the gated verify reduction.
    pub const XATTN_GATE_HQ: usize = 4;

    /// Row count of the gated verify reduction.
    pub const XATTN_GATE_ROWS: usize = 3;

    /// Full-attention sequence length of the NAX kernel.
    pub const NAX_LENGTH: usize = 64;

    /// L2-clip head count.
    pub const L2_CLIP_HEADS: usize = 8;

    /// L2-clip sequence length.
    pub const L2_CLIP_LENGTH: usize = 32;

    /// L2-clip row count.
    pub const L2_CLIP_ROWS: usize = 2;

    /// Attn-residual mixed-block count.
    pub const ATTN_RES_BLOCKS: usize = 2;

    /// Attn-residual query count.
    pub const ATTN_RES_QUERIES: usize = 32;

    /// Attn-residual batch length.
    pub const ATTN_RES_BATCH: usize = 3;

    // -- MoE -------------------------------------------------------------------

    /// Expert count of the MoE routing.
    pub const EXPERTS: usize = 64;

    /// Routing pairs per decode step.
    pub const MOE_PAIRS: usize = 32;

    /// Slot capacity of the M4 planner's plan table.
    pub const MOE_PLAN_CAP: usize = 32;

    /// Slot capacity of the M4 QMV kernels.
    pub const MOE_SLOTS: usize = 16;

    /// Active experts per token.
    pub const MOE_TOP_K: usize = 8;

    /// M4 QMV input width.
    pub const MOE_IN: usize = 512;

    /// M4 QMV output width, the gate/up half after SwiGLU.
    pub const MOE_OUT: usize = 256;

    /// M4 QMV+Swiglu gate-and-up output width (twice [`MOE_OUT`]).
    pub const MOE_UP: usize = 512;

    /// MoE combine and router row width.
    pub const MOE_COMBINE_HD: usize = 128;

    /// Router GEMV input width.
    pub const ROUTER_IN: usize = 256;

    /// Router GEMV output width (the expert count of that projection).
    pub const ROUTER_OUT: usize = 128;

    // -- sampling and LM head --------------------------------------------------

    /// Vocabulary width of the sampling lanes' logits rows.
    pub const VOCAB: usize = 131_072;

    /// LM-head padded output width.
    pub const LM_VOCAB: usize = 4096;

    /// LM-head unpadded vocabulary width.
    pub const LM_VOCAB_UNPADDED: usize = 4000;

    /// Chunk width the chunked samplers split the vocabulary into.
    pub const SAMPLE_CHUNK: usize = 2048;

    /// Sparse nucleus capacity of the top-k/top-p compaction.
    pub const TOPKP_CAP: usize = 512;

    /// Candidate capacity of the Q8 screen gather and final argmax.
    pub const GATHER_CAP: usize = 256;

    /// Speculative lookahead length of `accept_len`.
    pub const SPEC_LEN: usize = 7;

    // -- short conv ------------------------------------------------------------

    /// Short-conv channel count of the decode conv kernels.
    pub const CONV_CHANNELS: usize = 64;

    /// Short-conv tap count.
    pub const CONV_TAPS: usize = 4;

    // -- prefill mixing --------------------------------------------------------

    /// Stack count of the prefill unit-RMS and tail-mix kernels.
    pub const PREFILL_N: usize = 2;

    /// Prefill sequence length used by the mixing and gate kernels.
    pub const PREFILL_LENGTH: usize = 5;

    /// Prefill row count of the residual kernel.
    pub const PREFILL_ROWS: usize = 3;

    /// Prefill attention head count of the output gate.
    pub const PREFILL_HEADS: usize = 4;

    /// Prefill conv head count.
    pub const PREFILL_CONV_HEADS: usize = 8;

    // -- loopmix ---------------------------------------------------------------

    /// Loopmix column count (`N`).
    pub const LOOPMIX_N: usize = 1024;

    /// Loopmix batch-tile flag: row count of `loopmix_gemv_t`'s `V`.
    pub const WIDE_ROWS: usize = 2;

    // -- gather-QMV tiles ------------------------------------------------------

    /// Gather-QMV tile top-k.
    pub const QMV_TILE_TOP_K: usize = 2;

    /// Gather-QMV tile input width.
    pub const QMV_TILE_IN: usize = 512;

    /// Gather-QMV tile output width.
    pub const QMV_TILE_OUT: usize = 256;

    /// Pair count of the fused prefill MoE SwiGLU.
    pub const MOE_SWIGLU_PAIRS: usize = 8;
}

/// The MiniMax-H3 DiT lane (`h3-metal` fused BF16 shaders).
pub mod minimax_h3 {
    /// DiT hidden width (must fit in threadgroup BF16 cache; H3 uses 5376 or 3072).
    pub const DIT_WIDTH: usize = 3072;
    /// Modulation slot count per condition row (shift, scale, gate for attn + MLP).
    pub const MOD_SLOTS: usize = 6;
    /// Attention head count for cooperative QKV+RoPE.
    pub const ATTN_HEADS: usize = 24;
    /// Attention head dimension (fixed to 128 in `h3_qkv_rope_bf16_coop`).
    pub const HEAD_DIM: usize = 128;
    /// Split-half RoPE half-dimension (`HEAD_DIM / 2`).
    pub const ROPE_HALF: usize = 64;
    /// Fixture sequence length for compile contracts and gates.
    pub const GATE_SEQ: usize = 16;
}

/// PagedAttention lane (in-place KV cache scatter & online-softmax GQA decode).
pub mod paged_attn {
    pub const BLOCK_SIZE: usize = 16;
    pub const NUM_BLOCKS: usize = 64;
    pub const MAX_BLOCKS_PER_SEQ: usize = 32;
    pub const HQ: usize = 16;
    pub const HKV: usize = 4;
    pub const HEAD_DIM: usize = 128;
    pub const BATCH: usize = 4;
}

/// The Qwen4-35B-A3B-FP8 lane. The values are the checkpoint pins asserted by
/// EngineTailor's `enginetailor/models/qwen4/contracts.py`, except
/// [`HC_LOWRANK`], which is the value the hyper-connection megakernel requires.
pub mod qwen4 {
    /// Residual-stream width, and the width of one hyper-connection stream.
    pub const HIDDEN: usize = 2048;
    /// Hyper-connection streams per site.
    pub const HC_COUNT: usize = 4;
    /// Rank of the hyper-connection down projection.
    pub const HC_LOWRANK: usize = 256;
    /// Routed experts.
    pub const NUM_EXPERTS: usize = 256;
    /// Experts selected per token.
    pub const TOP_K: usize = 8;
    /// Routed-expert intermediate width.
    pub const MOE_INTERMEDIATE: usize = 512;
    /// Shared-expert intermediate width.
    pub const SHARED_EXPERT_INTERMEDIATE: usize = 512;
    /// Query heads of the sparse-attention layers.
    pub const ATTN_HEADS: usize = 16;
    /// Key/value heads of the sparse-attention layers.
    pub const KV_HEADS: usize = 2;
    /// Head dimension of the sparse-attention layers.
    pub const HEAD_DIM: usize = 256;
    /// Token vocabulary.
    pub const VOCAB: usize = 248_320;
    /// Sparse-attention indexer head dimension.
    pub const INDEXER_HEAD_DIM: usize = 128;
    /// Keys pooled per indexer block.
    pub const INDEXER_COMPRESS_RATIO: usize = 4;
}
