//! Independent sparse-vector reference for routed block-scaled E4M3 and BF16 GEMV.
use super::{bf16_bytes, bf16_to_f32, read_u16, upload_bf16, upload_f32, upload_u32};
use metalinfer::{
    specs::{self, MoeStage},
    DType, Launcher, Tensor,
};
use std::slice::from_ref;

fn decode(byte: u8) -> f32 {
    let exponent = ((byte >> 3) & 15) as i32;
    let fraction = (byte & 7) as f32 / 8.0;
    let v = if exponent == 0 {
        fraction * 2.0_f32.powi(-6)
    } else {
        (1.0 + fraction) * 2.0_f32.powi(exponent - 7)
    };
    if byte & 128 == 0 {
        v
    } else {
        -v
    }
}

pub(super) fn gate() -> Result<(), String> {
    verify(true)?;
    println!("GATE PASS block_fp8_moe, E4M3 gate/up and down, direct and shared");
    Ok(())
}

pub(super) fn gate_bf16() -> Result<(), String> {
    verify(false)?;
    println!("GATE PASS bf16_moe, BF16 gate/up and down, direct and shared");
    Ok(())
}

fn verify(fp8: bool) -> Result<(), String> {
    use specs::MoeRouting;
    use MoeStage::{Down, SwiGLU};
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let ids = [1, 0, 1, 1, 1, 0];
    let (rows, top_k, experts) = (2, 3, 2);
    for (stage, k, n) in [(SwiGLU, 2048, 512), (Down, 512, 2048)] {
        let x_rows = if stage == SwiGLU { rows } else { ids.len() };
        let mut x = vec![0.0; x_rows * k];
        let col = |r: usize| (r * 129 + k - 1) % k;
        for r in 0..x_rows {
            x[r * k + col(r)] = 0.5;
        }
        let mut inputs = vec![
            upload_bf16(dev, &bf16_bytes(&x), &[x_rows, k]),
            upload_u32(dev, &ids, &[rows, top_k]),
        ];
        // Exercise positive and negative finite codes, including subnormals.
        let code = |matrix: usize, row: usize, column: usize| {
            let i = (row * 67 + column * 13 + matrix * 79) % 254;
            (i + i / 127) as u8
        };
        let scale = |m: usize, block: usize| (1 + (block + m) % 7) as f32 / 2048.0;
        let bf = |matrix: usize, row: usize, column: usize| {
            ((matrix * 27 + row * 17 + column * 11) % 127) as f32 / 128. - 0.5
        };
        for m in 0..if stage == SwiGLU { 2 } else { 1 } {
            if !fp8 {
                let data: Vec<_> = (0..experts * n * k).map(|i| bf(m, i / k, i % k)).collect();
                inputs.push(upload_bf16(dev, &bf16_bytes(&data), &[experts, n, k]));
                continue;
            }
            let data: Vec<u8> = (0..experts * n * k)
                .map(|i| code(m, i / k, i % k))
                .collect();
            let buf = dev.new_buffer_with_data(
                data.as_ptr().cast(),
                data.len() as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            inputs.push(Tensor::new(buf, &[experts, n, k], DType::U8));
            let scales: Vec<_> = (0..experts * (n / 128) * (k / 128))
                .map(|b| scale(m, b))
                .collect();
            inputs.push(upload_f32(dev, &scales, &[experts, n / 128, k / 128]));
        }
        for routing in [MoeRouting::Direct, MoeRouting::Slots(3)] {
            if routing != MoeRouting::Direct {
                let pad = u32::MAX;
                inputs[1] = upload_u32(
                    dev,
                    &[0, 1, 5, pad, pad, 1, 0, 2, 3, 4, pad, pad, pad, pad, pad],
                    &[3, 5],
                );
            }
            let builder = if fp8 {
                specs::block_fp8_moe
            } else {
                specs::bf16_moe
            };
            let (spec, grid, tg) = builder(stage, rows, top_k, k, n, routing);
            let out = Tensor::allocate(dev, &spec.output_shapes[0].shape, DType::BF16)
                .map_err(|e| e.to_string())?;
            let mut stream = launcher.device().stream();
            launcher
                .launch(&mut stream, &spec, &inputs, from_ref(&out), grid, tg)
                .map_err(|e| e.to_string())?;
            stream.run().ok_or("expert projection launch failed")?;
            let got = read_u16(&out.buffer, ids.len() * n);
            if fp8 {
                let vectorized = specs::with_vectorized_fp8(spec);
                let mut stream = launcher.device().stream();
                launcher
                    .launch(&mut stream, &vectorized, &inputs, from_ref(&out), grid, tg)
                    .map_err(|e| e.to_string())?;
                stream.run().ok_or("vector FP8 projection launch failed")?;
                if got != read_u16(&out.buffer, ids.len() * n) {
                    return Err(format!("FP8 decode differs for {routing:?} {stage:?}"));
                }
            }
            let round = |v| bf16_to_f32(bf16_bytes(&[v])[0]);
            for (p, &e) in ids.iter().enumerate() {
                let j = col(if stage == SwiGLU { p / top_k } else { p });
                for r in 0..n {
                    let row = e as usize * n + r;
                    let b = row / 128 * (k / 128) + j / 128;
                    let dot = |m| {
                        if fp8 {
                            round(0.5 * round(decode(code(m, row, j)) * scale(m, b)))
                        } else {
                            0.5 * bf(m, row, j)
                        }
                    };
                    let gate = dot(0);
                    let want = if stage == SwiGLU {
                        round(round(gate * round(1.0 / (1.0 + (-gate).exp()))) * dot(1))
                    } else {
                        gate
                    };
                    let actual = bf16_to_f32(got[p * n + r]);
                    let tol = if stage == Down { 0.0 } else { 0.002 };
                    if !actual.is_finite() || (actual - want).abs() > tol {
                        return Err(format!(
                        "projection fp8={fp8} {routing:?} {stage:?} at pair {p}, row {r}: {actual} vs {want}"
                    ));
                    }
                }
            }
        }
    }
    Ok(())
}
