use metalinfer::{
    specs,
    wrapper::{self, Binding},
    DType, KernelSpec, TemplateArg, Tensor,
};
use serde_json::{json, Value};

fn describe((spec, grid, group): (KernelSpec, [usize; 3], [usize; 3])) -> Value {
    // wrapper::build only needs the ranks and types to lay out the argument slots.
    let device = metal::Device::system_default().expect("Metal device");
    let buffer = Tensor::allocate(&device, &[1], DType::F32).unwrap();
    let built = wrapper::build(
        &spec,
        &vec![buffer.clone(); spec.inputs.len()],
        &vec![buffer; spec.output_shapes.len()],
    )
    .unwrap();
    let bindings: Vec<_> = built
        .bindings
        .into_iter()
        .map(|binding| match binding {
            Binding::InputData(i) => spec.inputs[i].clone(),
            Binding::InputShape(i) => format!("{}_shape", spec.inputs[i]),
            Binding::InputStrides(i) => format!("{}_strides", spec.inputs[i]),
            Binding::InputNdim(i) => format!("{}_ndim", spec.inputs[i]),
            Binding::OutputData(i) => spec.output_shapes[i].name.clone(),
        })
        .collect();
    let desc = spec.to_mlx_descriptor(grid, group);
    let templates: Vec<_> = desc
        .templates
        .iter()
        .map(|(name, arg)| {
            let value = match arg {
                TemplateArg::DType(t) => json!(t.msl_name()),
                TemplateArg::Int(n) => json!(n),
                TemplateArg::Bool(b) => json!(b),
            };
            (name, value)
        })
        .collect();
    let outputs: Vec<_> = desc
        .output_names
        .iter()
        .zip(&desc.output_shapes)
        .zip(&desc.output_dtypes)
        .map(|((name, shape), dtype)| (name, shape, dtype.msl_name()))
        .collect();
    json!({
        "name": desc.name, "bindings":bindings, "inputs": desc.input_names, "outputs": outputs, "templates": templates,
        "grid": desc.grid, "threadgroup": desc.threadgroup, "header": desc.header, "source": desc.source,
        "exactness": format!("{:?}", desc.exactness), "fp_contract_off": desc.fp_contract_off,
        "row_contiguous": desc.row_contiguous, "atomic_outputs": desc.atomic_outputs, "init_value": desc.init_value,
    })
}

fn main() {
    let mut paged = Vec::new();
    for (dtype, hq, hkv, dim, splits) in [
        (DType::BF16, 8, 2, 128, 1),
        (DType::BF16, 8, 2, 128, 32),
        (DType::F16, 8, 2, 256, 7),
        (DType::F32, 3, 1, 512, 256),
    ] {
        let passes = if splits == 1 {
            vec![describe(specs::paged_attention_decode(
                dtype, 3, hq, hkv, dim, 16, 41,
            ))]
        } else {
            specs::paged_attention_decode_split(dtype, 3, hq, hkv, dim, 16, 41, splits)
                .map(describe)
                .to_vec()
        };
        paged.push(json!([
            [3, hq, hkv, dim, 16, 41, splits, dtype.msl_name()],
            passes
        ]));
    }
    use specs::{
        MoeRouting::{Direct, Slots},
        MoeStage::{Down, SwiGLU},
    };
    let (fp8, grid, group) = specs::block_fp8_moe(SwiGLU, 8, 8, 2048, 512, Slots(42));
    let mut cases = json!({
        "gdn_prefill": describe(specs::gated_delta_prefill(1,128,16,32,8)),
        "qsa_mask": describe(specs::qsa_block_mask(3,32768,512,2)),
        "qsa_mpp": describe(specs::qsa_indexer_scores_mpp(512,128,128)),
        "qsa_simd": describe(specs::qsa_indexer_scores(35,17,128)),
        "qsa_qk": describe(specs::qsa_prep_qk(21,16,2)),
        "qsa_decode": describe(specs::qsa_decode_scores(157)),
        "qsa_dense": describe(specs::qsa_attention_pass1(16,2,128,false)),
        "qsa_masked": describe(specs::qsa_attention_pass1(16,2,512,true)),
        "qsa_merge": describe(specs::qsa_attention_pass2(16,512)),
        "expert_bf16": describe(specs::bf16_moe(SwiGLU, 8,16,2048,512,Direct)),
        "expert_down": describe(specs::bf16_moe(Down, 8,16,512,2048,Slots(45))),
        "fp8_vector": describe((specs::with_vectorized_fp8(fp8),grid,group)),
        "fp8_scalar": describe(specs::block_fp8_moe(Down,8,8,512,2048,Direct)),
        "quantize": describe(specs::h3_quantize_bf16_int8_rows(5, 257)),
        "adaln": describe(specs::h3_gate_adaln_bf16_exact_simd(5, 257, 6, 2, 3, 4)),
        "adaln_int8": describe(specs::h3_gate_adaln_quantize_int8(5, 257, 6, 2, 3, 4)),
        "qkv_coop": describe(specs::h3_qkv_rope_bf16_coop(3, 7, 10, false)),
        "qkv_simd": describe(specs::h3_qkv_rope_bf16_simd(3, 7, 16, true)),
        "moe": describe(specs::moe_swiglu_scaled(DType::BF16, 64, 576, true)),
        "moe_tail": describe(specs::moe_swiglu_scaled(DType::F32, 7, 19, false)),
        "conv": describe(specs::causal_depthwise_conv_launch(17, 33)),
        "mix": describe((specs::attn_res(3, 2, 2304, 5, 256, true), [1280, 1, 1], [256, 1, 1])),
        "sample": describe((specs::sample_gumbel_p1(3, 4097, 2048, 256), [768, 3, 1], [256, 1, 1])),
        "argmax": describe((specs::argmax_p2(3, 3, 256), [256, 3, 1], [256, 1, 1])),
        "wide": describe(specs::wide_gemv(DType::BF16, 3, 512, 19, 4, 2)),
        "router": describe(specs::multirow_gemv_router16(3, 512, 19)),
        "routed": describe(specs::multirow_gemv_qkv3(DType::BF16, 5, 128, 32, 4, 16, 28)),
        "uneven": describe(specs::multirow_gemv_qkv3(DType::F32, 5, 128, 32, 4, 13, 28)),
        "gdn": describe(specs::gdn_input_gemv(2048, 16, 32)),
        "swiglu": describe(specs::swiglu_gemv(3, 2048, 512)),
        "mpp": describe(specs::mpp_swiglu_gemm(1024, 4096, 12288)),
        "pack": describe(specs::lossless_bf16_pack(48)),
        "pair": describe(specs::lossless_bf16_pack_pair(256, 24)),
        "shared_pack": describe(specs::lossless_bf16_shared_pack(256, 24, true)),
        "compact": describe(specs::lossless_bf16_compact(256, 24, true, 13)),
        "shared": describe(specs::lossless_bf16_shared_gemv(3, 2048, 512, true)),
        "lossless": describe(specs::lossless_bf16_gemv(5, 128, 65536, false)),
    });
    for (n, k) in [
        (1, 1),
        (15, 64),
        (13, 65),
        (8, 128),
        (4095, 256),
        (4096, 256),
    ] {
        cases[format!("dense_{n}_{k}")] = describe(specs::multirow_gemv_bf16(DType::BF16, 4, k, n));
    }
    println!("{}", json!({"paged": paged, "cases": cases}));
}
