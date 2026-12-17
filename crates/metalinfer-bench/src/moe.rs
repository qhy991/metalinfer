//! Numerical gate for both M=4 epilogues and both routing formats.
use super::{bf16_bytes, read_u16, upload_bf16, upload_f32, upload_u32};
use metalinfer::{
    specs::{self, MoeRouting, MoeStage},
    DType, Launcher, Tensor,
};

pub(super) fn gate() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    for routing in [MoeRouting::Slots(3), MoeRouting::Direct] {
        for (width, bits, group) in [(4608, 4, 16), (2304, 4, 16), (96, 4, 32), (256, 8, 32)] {
            for swiglu in [false, true] {
                check(&launcher, routing, width, bits, group, swiglu, false)?;
                if bits == 4 {
                    check(&launcher, routing, width, bits, group, swiglu, true)?;
                }
            }
        }
    }
    println!("GATE PASS moe_slot_m4_qmv, direct and shared FP4/FP8 with and without capped SwiGLU");
    Ok(())
}

fn check(
    launcher: &Launcher,
    routing: MoeRouting,
    k: usize,
    bits: i32,
    group: i32,
    swiglu: bool,
    fused: bool,
) -> Result<(), String> {
    let dev = launcher.device().device();
    let (experts, rows, top_k) = (3, 4, 2);
    let n = if swiglu { 10 } else { 11 };
    let pf = 32 / bits as usize;
    // All weights are +1 or -1, with a unit scale. A single nonzero input
    // at the final position exercises the partial block of every output.
    let mut weights = Vec::new();
    for r in 0..experts * n {
        let word = match (bits, r % 3) {
            (4, 0) => 0xAAAA_AAAA,
            (4, _) => 0x2222_2222,
            (8, 0) => 0xB8B8_B8B8,
            _ => 0x3838_3838,
        };
        weights.extend(vec![word; k / pf]);
    }
    let scales = vec![if group == 16 { 0x38u8 } else { 0x7f }; experts * n * k / group as usize];
    let buffer = dev.new_buffer_with_data(
        scales.as_ptr().cast(),
        scales.len() as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    let mut x = vec![0.0; rows * k];
    for r in 0..rows {
        x[(r + 1) * k - 1] = (r + 1) as f32 * 0.25;
    }
    let ids = [0, 1, 2, 0, 0, 1, 0, 1];
    let pad = u32::MAX;
    let plan = match routing {
        MoeRouting::Direct => upload_u32(dev, &ids, &[ids.len()]),
        MoeRouting::Slots(_) => upload_u32(
            dev,
            &[0, 0, 3, 4, 6, 1, 1, 5, 7, pad, 2, 2, pad, pad, pad],
            &[3, 5],
        ),
    };
    let mut inputs = vec![
        upload_u32(dev, &weights, &[experts, n, k / pf]),
        Tensor::new(buffer, &[experts, n, k / group as usize], DType::U8),
        upload_bf16(dev, &bf16_bytes(&x), &[rows, k]),
        plan,
    ];
    let spec = if swiglu {
        inputs.extend([
            upload_f32(dev, &[0.5, 1.0, 2.0], &[3]),
            upload_f32(dev, &[0.5], &[1]),
            upload_f32(dev, &[4.0], &[1]),
            upload_f32(dev, &[25.0], &[1]),
        ]);
        specs::moe_slot_m4_qmv_swiglu(DType::BF16, bits, group, k, n, rows, top_k, routing, true)
    } else {
        specs::moe_slot_m4_qmv(DType::BF16, bits, group, k, n, rows, top_k, 1, routing)
    };
    let spec = if fused {
        specs::with_moe_fused_dot(spec)
    } else {
        spec
    };
    let result = Tensor::allocate(dev, &spec.output_shapes[0].shape, DType::BF16)
        .map_err(|e| e.to_string())?;
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            &inputs,
            std::slice::from_ref(&result),
            routing.grid(ids.len(), n),
            [32, 4, 1],
        )
        .map_err(|e| e.to_string())?;
    stream.run().ok_or("MoE projection failed")?;
    let mut expected = Vec::new();
    for (p, &e) in ids.iter().enumerate() {
        let value = x[(p / top_k + 1) * k - 1];
        let dot = |r| {
            if (e as usize * n + r) % 3 == 0 {
                -value
            } else {
                value
            }
        };
        if swiglu {
            let scale = [0.25, 0.5, 1.0][e as usize];
            for r in (0..n).step_by(2) {
                let g: f32 = dot(r) * scale;
                let u: f32 = dot(r + 1) * scale;
                expected
                    .push((g / 4.0).tanh() * 4.0 / (1.0 + (-g).exp()) * ((u / 25.0).tanh() * 25.0));
            }
        } else {
            expected.extend((0..n).map(dot));
        }
    }
    if read_u16(&result.buffer, expected.len()) != bf16_bytes(&expected) {
        return Err(format!(
            "MoE mismatch {routing:?} K={k} bits={bits} swiglu={swiglu}"
        ));
    }
    Ok(())
}

pub(super) fn gate_affine() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let ids = [1u32, 0, 0, 1, 1, 1];
    let (rows, top_k) = (3, 2);
    for (stage, k, n) in [(MoeStage::SwiGLU, 4608, 12), (MoeStage::Down, 2304, 11)] {
        let swiglu = stage == MoeStage::SwiGLU;
        let count = if swiglu { rows } else { ids.len() };
        let mut x = vec![0.0; count * k];
        for r in 0..count {
            x[r * k] = -0.25;
            x[(r + 1) * k - 1] = (r + 1) as f32 * 0.125;
        }
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        for r in 0..2 * n {
            for group in 0..k / 64 {
                scales.push(if r % 3 == 0 { 0.5 } else { 0.25 });
                biases.push(if group == 0 { 0.25 } else { -0.5 });
            }
        }
        let mut expected = Vec::new();
        for (p, &e) in ids.iter().enumerate() {
            let input = if swiglu { p / top_k } else { p };
            let dot = |r: usize| {
                let first = (e as usize * n + r) * (k / 64);
                let last = first + k / 64 - 1;
                x[input * k] * (3.0 * scales[first] + biases[first])
                    + x[(input + 1) * k - 1] * (3.0 * scales[last] + biases[last])
            };
            if swiglu {
                for r in (0..n).step_by(2) {
                    let g: f32 = dot(r);
                    let u: f32 = dot(r + 1);
                    expected.push(
                        (g / 4.0).tanh() * 4.0 / (1.0 + (-g).exp()) * ((u / 25.0).tanh() * 25.0),
                    );
                }
            } else {
                expected.extend((0..n).map(dot));
            }
        }
        for routing in [MoeRouting::Direct, MoeRouting::Slots(2)] {
            let pad = u32::MAX;
            let plan = match routing {
                MoeRouting::Direct => upload_u32(dev, &ids, &[ids.len()]),
                MoeRouting::Slots(_) => {
                    upload_u32(dev, &[0, 1, 2, pad, pad, 1, 0, 3, 4, 5], &[2, 5])
                }
            };
            let mut inputs = vec![
                upload_u32(dev, &vec![0x3333_3333; 2 * n * k / 8], &[2, n, k / 8]),
                upload_bf16(dev, &bf16_bytes(&scales), &[2, n, k / 64]),
                upload_bf16(dev, &bf16_bytes(&biases), &[2, n, k / 64]),
                upload_bf16(dev, &bf16_bytes(&x), &[count, k]),
                plan,
            ];
            if swiglu {
                inputs.extend([
                    upload_f32(dev, &[4.0], &[1]),
                    upload_f32(dev, &[25.0], &[1]),
                ]);
            }
            let (spec, grid, group) = specs::moe_affine_q4(stage, rows, top_k, k, n, routing);
            let out = Tensor::allocate(dev, &spec.output_shapes[0].shape, DType::BF16)
                .map_err(|e| e.to_string())?;
            let mut stream = launcher.device().stream();
            launcher
                .launch(
                    &mut stream,
                    &spec,
                    &inputs,
                    std::slice::from_ref(&out),
                    grid,
                    group,
                )
                .map_err(|e| e.to_string())?;
            stream.run().ok_or("affine Q4 projection failed")?;
            if read_u16(&out.buffer, expected.len()) != bf16_bytes(&expected) {
                return Err(format!("affine Q4 mismatch {stage:?} {routing:?}"));
            }
        }
    }
    println!("GATE PASS moe_affine_q4, direct and shared BF16 projections and capped SwiGLU");
    Ok(())
}
