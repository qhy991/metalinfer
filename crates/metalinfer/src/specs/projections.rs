use crate::{device::system_is_g17d, DType, ExactnessClass, KernelSpec, OutputSpec, TemplateArg};
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Deserialize)]
struct Profile {
    gemv: Gemv,
    gdn_tm: usize,
    swiglu_tm: usize,
    mpp_tile: [usize; 4],
    lossless: Lossless,
    g17d: G17d,
}

#[derive(Deserialize)]
struct Gemv {
    default: [usize; 6],
    wide_output_min: usize,
    wide_output_bm: usize,
    short_k_max: usize,
    short_k: [usize; 6],
    split_k_ratio: usize,
    split_k: [usize; 6],
}

#[derive(Deserialize)]
struct Lossless {
    paired_min_k: usize,
    paired_tm: usize,
    wide_min_n: usize,
    wide_tm: usize,
}

#[derive(Deserialize)]
struct G17d {
    split_pair: [usize; 2],
    encoder_stripes: Vec<Stripe>,
}

#[derive(Deserialize)]
struct Stripe {
    n: usize,
    k: usize,
    rows: Vec<usize>,
}

fn profile() -> &'static Profile {
    static PROFILE: OnceLock<Profile> = OnceLock::new();
    PROFILE.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../kernels/projections.json"))
            .expect("invalid bundled projection geometry")
    })
}

/// Return BM, BN, SM, SN, TM and TN for the Metal GEMV reduction tree.
pub fn gemv_params(n_out: usize, k: usize) -> (usize, usize, usize, usize, usize, usize) {
    let p = &profile().gemv;
    let [bm, bn, sm, sn, tm, tn] = if k <= p.short_k_max {
        p.short_k
    } else if n_out <= k / p.split_k_ratio {
        p.split_k
    } else {
        let mut tile = p.default;
        if n_out >= p.wide_output_min {
            tile[0] = p.wide_output_bm;
        }
        tile
    };
    (bm, bn, sm, sn, if n_out < tm { 1 } else { tm }, tn)
}

enum Routing {
    Dense,
    Router16,
    Qkv([usize; 3]),
}

fn multirow(
    dtype: DType,
    rows: usize,
    k: usize,
    n: usize,
    routing: Routing,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (bm, bn, sm, sn, mut tm, tn) = gemv_params(n, k);
    let (name, body) = match routing {
        Routing::Dense => ("multirow_gemv_bf16", gpu_body!("multirow_gemv_bf16.metal")),
        Routing::Router16 => {
            tm = 1;
            (
                "multirow_gemv_router16",
                gpu_body!("multirow_gemv_router16.metal"),
            )
        }
        Routing::Qkv(cuts) => {
            if cuts.iter().any(|c| c % tm != 0) {
                tm = 1;
            }
            ("multirow_gemv_qkv3", gpu_body!("multirow_gemv_qkv3.metal"))
        }
    };
    let mut spec = KernelSpec::new(name, body).with_exactness(ExactnessClass::BitExactMlx);
    spec.header = include_hdr!("multirow_gemv.h").into();
    spec.inputs = vec!["mat".into(), "vec".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("R", TemplateArg::Int(rows as i32)),
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(n as i32)),
    ];
    if let Routing::Qkv(cuts) = routing {
        spec.templates.extend(
            ["C0", "C1", "C2"]
                .into_iter()
                .zip(cuts)
                .map(|(key, c)| (key, TemplateArg::Int(c as i32))),
        );
    }
    spec.templates.extend(
        [
            ("BM", bm),
            ("BN", bn),
            ("SM", sm),
            ("SN", sn),
            ("TM", tm),
            ("TN", tn),
        ]
        .map(|(key, v)| (key, TemplateArg::Int(v as i32))),
    );
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows, n],
        dtype,
    }];
    let threads = 32 * bn * bm;
    (
        spec,
        [n.div_ceil(bm * sm * tm) * threads, 1, 1],
        [threads, 1, 1],
    )
}

/// Decode-bit-exact multi-row GEMV (`kernels/gpu/multirow_gemv_bf16.metal`).
/// Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_bf16(
    dtype: DType,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    multirow(dtype, rows, in_dim, out_dim, Routing::Dense)
}

/// 3-way routed sliding-attention `in_proj` GEMV (`kernels/gpu/multirow_gemv_qkv3.metal`).
/// Routes rows `[0..c0)`, `[c0..c1)`, `[c1..c2)` to the 3 input slices of `vec` `[3, R, IN]`.
/// Any trailing rows from c2 to out_dim use the first slice.
/// Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_qkv3(
    dtype: DType,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    c0: usize,
    c1: usize,
    c2: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    multirow(dtype, rows, in_dim, out_dim, Routing::Qkv([c0, c1, c2]))
}

/// F32 router GEMV over an exact BF16 weight copy
/// (`kernels/gpu/multirow_gemv_router16.metal`). Uses TM = 1. Returns `(spec, grid, threadgroup)`.
pub fn multirow_gemv_router16(
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    multirow(DType::F32, rows, in_dim, out_dim, Routing::Router16)
}

/// Wide GEMV for looped-pass `in_proj` (`kernels/gpu/wide_gemv.metal`).
/// One SIMD group per row, `SGS` groups and `RPS` rows per threadgroup.
/// Returns `(spec, grid, threadgroup)`.
pub fn wide_gemv(
    dtype: DType,
    rows_in: usize,
    in_dim: usize,
    out_dim: usize,
    sgs: usize,
    rps: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let per_tg = sgs * rps;
    let n_tg = out_dim.div_ceil(per_tg);
    let mut spec = KernelSpec::new("wide_gemv", gpu_body!("wide_gemv.metal"))
        .with_exactness(ExactnessClass::ReorderedFp32);
    spec.inputs = vec!["mat".into(), "xv".into()];
    spec.templates = vec![
        ("T", TemplateArg::DType(dtype)),
        ("V", TemplateArg::Int(rows_in as i32)),
        ("K", TemplateArg::Int(in_dim as i32)),
        ("N", TemplateArg::Int(out_dim as i32)),
        ("SGS", TemplateArg::Int(sgs as i32)),
        ("RPS", TemplateArg::Int(rps as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "out".into(),
        shape: vec![rows_in, out_dim],
        dtype,
    }];
    (spec, [n_tg * 32 * sgs, 1, 1], [32 * sgs, 1, 1])
}

/// Four BF16 GDN projections of one input. The last two are small enough
/// for MLX's eight-way K split. QKV and Z rows keep the standard SIMD tree.
pub fn gdn_input_gemv(width: usize, hk: usize, hv: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(hk > 0 && hv >= 4 && hv % hk == 0);
    assert!(width % 128 == 0 && width >= 16 * hv && width < 16 * hv * 128);
    let channels = (2 * hk + hv) * 128;
    let tm = profile().gdn_tm;
    let mut spec = KernelSpec::new("gdn_input_gemv", gpu_body!("gdn_input_gemv.metal"))
        .with_exactness(ExactnessClass::BitExactMlx);
    spec.header = include_hdr!("multirow_gemv.h").into();
    spec.inputs = ["x", "w_qkv", "w_z", "w_a", "w_b"]
        .map(String::from)
        .to_vec();
    spec.templates = vec![
        ("IN", TemplateArg::Int(width as i32)),
        ("HK", TemplateArg::Int(hk as i32)),
        ("HV", TemplateArg::Int(hv as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "qkv".into(),
            shape: vec![1, 1, channels],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "z".into(),
            shape: vec![1, 1, hv, 128],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "a_out".into(),
            shape: vec![1, 1, hv],
            dtype: DType::BF16,
        },
        OutputSpec {
            name: "b_out".into(),
            shape: vec![1, 1, hv],
            dtype: DType::BF16,
        },
    ];
    let groups = (channels + hv * 128) / (8 * tm) + 2 * hv.div_ceil(4);
    (spec, [256 * groups, 1, 1], [256, 1, 1])
}

/// Two BF16 projections [out_dim, k] and a shared [rows, k] input.
/// Outputs the SwiGLU activation with BF16 rounding after each projection.
pub fn swiglu_gemv(rows: usize, k: usize, out_dim: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && k > 0 && k % 128 == 0 && out_dim > 0);
    let mut spec = KernelSpec::new("swiglu_gemv", gpu_body!("swiglu_gemv.metal"))
        .with_exactness(ExactnessClass::BitExactMlx);
    spec.header = include_hdr!("bf16_math.h").to_string();
    spec.inputs = ["gate", "up", "x"].map(String::from).to_vec();
    let profile = profile();
    let tm = if [out_dim, k] == profile.g17d.split_pair && system_is_g17d() {
        1
    } else {
        profile.swiglu_tm
    };
    spec.templates = vec![
        ("IN", TemplateArg::Int(k as i32)),
        ("OUT", TemplateArg::Int(out_dim as i32)),
        ("TM", TemplateArg::Int(tm as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![rows, out_dim],
        dtype: DType::BF16,
    }];
    (spec, [32, out_dim.div_ceil(tm), rows], [32, 4, 1])
}

/// Encode groups of 128 BF16 values. Descriptors equal to 256 must
/// be remapped to their offset in the raw group buffer before GEMV.
pub fn lossless_bf16_pack(groups: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(groups > 0 && groups <= i32::MAX as usize / 128);
    let mut spec = KernelSpec::new("lossless_bf16_pack", gpu_body!("lossless_bf16_pack.metal"));
    spec.header = include_hdr!("lossless_bf16.h").into();
    spec.inputs = vec!["weight".into()];
    spec.output_shapes = [("payload", 32), ("exponent", 16), ("descriptors", 1)]
        .map(|(key, size)| OutputSpec {
            name: key.into(),
            shape: vec![groups * size],
            dtype: DType::U32,
        })
        .to_vec();
    (spec, [32 * groups, 1, 1], [256, 1, 1])
}

/// Pack two [N,K] gate and up weights in alternating row order, without
/// first allocating the combined matrix.
pub fn lossless_bf16_pack_pair(k: usize, n: usize) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / 2 / k);
    let (mut spec, grid, group) = lossless_bf16_pack(n * 2 * (k / 128));
    spec.name = "lossless_bf16_pack_pair".into();
    spec.source = gpu_body!("lossless_bf16_pack_pair.metal").into();
    spec.inputs.push("up".into());
    spec.templates = vec![("G", TemplateArg::Int((k / 128) as i32))];
    (spec, grid, group)
}

/// Finalize descriptors and gather uncompressed groups from [weight, up,
/// bases, ranks]. Pass weight again for up in the single-matrix case.
/// Ranks are the inclusive prefix sum of (bases == 256), ending at raw.
pub fn lossless_bf16_compact(
    k: usize,
    n: usize,
    swiglu: bool,
    raw: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let planes = if swiglu { 2 } else { 1 };
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / planes / k);
    let groups = n * planes * (k / 128);
    assert!((1..=groups).contains(&raw));
    let mut spec = KernelSpec::new(
        "lossless_bf16_compact",
        gpu_body!("lossless_bf16_compact.metal"),
    );
    spec.header = include_hdr!("lossless_bf16.h").into();
    spec.inputs = ["weight", "up", "bases", "ranks"]
        .map(String::from)
        .to_vec();
    spec.templates = vec![
        ("G", TemplateArg::Int((k / 128) as i32)),
        ("SWIGLU", TemplateArg::Int(swiglu as i32)),
    ];
    spec.output_shapes = vec![
        OutputSpec {
            name: "descriptors".into(),
            shape: vec![groups],
            dtype: DType::U32,
        },
        OutputSpec {
            name: "overflow".into(),
            shape: vec![raw, 128],
            dtype: DType::BF16,
        },
    ];
    (spec, [groups, 1, 1], [256, 1, 1])
}

/// Lossless BF16 vector projection using separate sign/mantissa bytes,
/// exponent nibbles, group descriptors and uncompressed fallback groups.
pub fn lossless_bf16_gemv(
    rows: usize,
    k: usize,
    n: usize,
    swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(rows > 0 && n > 0 && k > 0 && k % 128 == 0);
    assert!(n
        .checked_mul(k)
        .and_then(|m| m.checked_mul(if swiglu { 2 } else { 1 }))
        .is_some_and(|m| m <= i32::MAX as usize));
    let profile = profile();
    let policy = &profile.lossless;
    let split = swiglu && [n, k] == profile.g17d.split_pair && system_is_g17d();
    let tm = if swiglu && k >= policy.paired_min_k && !split {
        policy.paired_tm
    } else if !swiglu && n >= policy.wide_min_n {
        policy.wide_tm
    } else {
        1
    };
    let mut spec = KernelSpec::new("lossless_bf16_gemv", gpu_body!("lossless_bf16_gemv.metal"))
        .with_exactness(ExactnessClass::BitExactMlx);
    spec.header = include_hdr!("bf16_math.h").into();
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![rows, n],
        dtype: DType::BF16,
    }];
    spec.inputs = ["payload", "exponent", "descriptors", "overflow", "x"]
        .map(String::from)
        .to_vec();
    spec.templates = [
        ("IN", k),
        ("OUT", n),
        ("TM", tm),
        ("SWIGLU", swiglu as usize),
        ("FUSED_SILU", 0),
        ("SPLIT_PAIR", split as usize),
    ]
    .map(|(key, value)| (key.into(), TemplateArg::Int(value as i32)))
    .to_vec();
    let group = if split { [64, 1, 1] } else { [32, 4, 1] };
    (spec, [group[0], n.div_ceil(tm), rows], group)
}

/// Pack one frozen projection or a pair in one pass. Keep the sources for
/// use with `lossless_bf16_shared_gemv`. Descriptor 255 selects a raw group.
pub fn lossless_bf16_shared_pack(
    k: usize,
    n: usize,
    swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    assert!(k > 0 && k % 128 == 0 && n > 0 && n <= i32::MAX as usize / k);
    let (mut spec, grid, group) = if swiglu {
        lossless_bf16_pack_pair(k, n)
    } else {
        lossless_bf16_pack(n * (k / 128))
    };
    spec.name.push_str("_shared");
    spec.output_shapes[2].dtype = DType::U8;
    (spec, grid, group)
}

/// Project from the three shared planes and the original frozen weights.
/// Bind [payload, exponent, descriptors, weight, up, x]. Repeat weight for
/// up in the single-projection case.
pub fn lossless_bf16_shared_gemv(
    rows: usize,
    k: usize,
    n: usize,
    swiglu: bool,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let (mut spec, grid, group) = lossless_bf16_gemv(rows, k, n, swiglu);
    spec.name.push_str("_shared");
    spec.header
        .push_str("\n#define MI_BF16_SOURCE_FALLBACK 1\n");
    spec.inputs = ["payload", "exponent", "descriptors", "weight", "up", "x"]
        .map(String::from)
        .to_vec();
    (spec, grid, group)
}

/// Metal 4 BF16 SwiGLU prefill. Inputs [gate, up, x] with gate and up
/// [out_dim, k] and x [rows, k]. All dimensions are multiples of 64.
pub fn mpp_swiglu_gemm(
    rows: usize,
    k: usize,
    out_dim: usize,
) -> (KernelSpec, [usize; 3], [usize; 3]) {
    let policy = profile();
    let [bm, bn, bk, sg] = policy.mpp_tile;
    assert!(rows > 0 && k > 0 && out_dim > 0 && rows % bm == 0 && out_dim % bn == 0 && k % bk == 0);
    let stripe = if policy
        .g17d
        .encoder_stripes
        .iter()
        .any(|entry| entry.n == out_dim && entry.k == k && entry.rows.contains(&rows))
        && system_is_g17d()
    {
        rows / bm
    } else {
        1
    };
    let mut spec = KernelSpec::new("mpp_swiglu_gemm", gpu_body!("mpp_swiglu_gemm.metal"))
        .with_exactness(ExactnessClass::ReorderedFp32);
    spec.header = [
        include_hdr!("metal_tensor_mpp.h"),
        include_hdr!("bf16_math.h"),
    ]
    .join("\n");
    spec.inputs = ["gate", "up", "x"].map(String::from).to_vec();
    spec.templates = vec![
        ("M", TemplateArg::Int(rows as i32)),
        ("K", TemplateArg::Int(k as i32)),
        ("N", TemplateArg::Int(out_dim as i32)),
        ("BM", TemplateArg::Int(bm as i32)),
        ("BN", TemplateArg::Int(bn as i32)),
        ("BK", TemplateArg::Int(bk as i32)),
        ("SG", TemplateArg::Int(sg as i32)),
        ("STRIPE", TemplateArg::Int(stripe as i32)),
    ];
    spec.output_shapes = vec![OutputSpec {
        name: "y".into(),
        shape: vec![rows, out_dim],
        dtype: DType::BF16,
    }];
    (
        spec,
        [sg * 32 * (out_dim / bn) * stripe, rows / (bm * stripe), 1],
        [sg * 32, 1, 1],
    )
}
