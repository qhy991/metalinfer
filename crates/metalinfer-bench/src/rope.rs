//! Check head order, weighting, rotary pairs and the untouched partial suffix.
use super::{bf16_bytes, read_u16, upload_bf16, upload_f32};
use metalinfer::{specs, Launcher, Tensor};

pub(super) fn gate() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for (batch, len, hq, hkv, d, rot) in [
        (2, 5, 16, 8, 128, 128),
        (2, 5, 8, 2, 256, 64),
        (1, 64, 4, 2, 128, 128),
    ] {
        let (spec, grid, group) = specs::split_qk_norm_rope(batch, len, hq, hkv, d, rot);
        let signs = |n, seed| -> Vec<f32> {
            (0..n)
                .map(|i: usize| if (i * seed) % 29 < 13 { -1.0 } else { 1.0 })
                .collect()
        };
        let q = signs(batch * len * hq * d, 3usize);
        let k = signs(batch * len * hkv * d, 5usize);
        let wq = signs(d, 11usize);
        let wk = signs(d, 7usize);
        let mut table = vec![0.0; len * rot];
        for p in 0..len {
            for i in 0..rot / 2 {
                let angle = (p * rot + i) as f32 * 0.03125;
                table[p * rot + i] = angle.cos();
                table[p * rot + rot / 2 + i] = angle.sin();
            }
        }
        let inputs = [
            upload_bf16(dev, &bf16_bytes(&q), &[batch, len, hq, d]),
            upload_bf16(dev, &bf16_bytes(&k), &[batch, len, hkv, d]),
            upload_bf16(dev, &bf16_bytes(&wq), &[d]),
            upload_bf16(dev, &bf16_bytes(&wk), &[d]),
            upload_f32(dev, &table, &[len, rot]),
            upload_f32(dev, &[1e-6], &[1]),
        ];
        let outputs = spec
            .output_shapes
            .iter()
            .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, &outputs, grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("split QK command failed")?;
        if batch == 1 && dev.supports_family(metal::MTLGPUFamily::Metal4) {
            // An identity input selects rows of the two transposed projections.
            let mut x = vec![0.0; len * len];
            for i in 0..len {
                x[i * (len + 1)] = 1.0;
            }
            let projection = |data: &[f32], width: usize| {
                let transposed = (0..data.len())
                    .map(|i| data[(i % len) * width + i / len])
                    .collect::<Vec<_>>();
                upload_bf16(dev, &bf16_bytes(&transposed), &[width, len])
            };
            let mut weights = vec![
                upload_bf16(dev, &bf16_bytes(&x), &[len, len]),
                projection(&q, hq * d),
                projection(&k, hkv * d),
            ];
            weights.extend_from_slice(&inputs[2..]);
            let y = super::launch_gate(
                &launcher,
                specs::mpp_project_qk_norm_rope(len, len, hq, hkv),
                &weights,
            )?;
            for (i, size) in [q.len(), k.len()].into_iter().enumerate() {
                if read_u16(&y[i].buffer, size) != read_u16(&outputs[i].buffer, size) {
                    return Err(format!("projected QK differs at output {i}"));
                }
            }
        }
        // Each row has RMS 1 and normalization rounds to +/-1 in BF16.
        for (i, heads, data, w) in [(0, hq, &q, &wq), (1, hkv, &k, &wk)] {
            let mut reference = Vec::with_capacity(data.len());
            for b in 0..batch {
                for h in 0..heads {
                    for p in 0..len {
                        let base = ((b * len + p) * heads + h) * d;
                        let mut v: Vec<f32> = (0..d).map(|c| data[base + c] * w[c]).collect();
                        for c in 0..rot / 2 {
                            let (a, b) = (v[c], v[c + rot / 2]);
                            let (cos, sin) = (table[p * rot + c], table[p * rot + rot / 2 + c]);
                            v[c] = a * cos - b * sin;
                            v[c + rot / 2] = a * sin + b * cos;
                        }
                        reference.extend(v);
                    }
                }
            }
            if read_u16(&outputs[i].buffer, reference.len()) != bf16_bytes(&reference) {
                return Err(format!("split_qk_norm_rope differs at output {i}, D={d}"));
            }
        }
    }
    println!("GATE PASS split_qk_norm_rope, full and partial half-split rotation");
    Ok(())
}
