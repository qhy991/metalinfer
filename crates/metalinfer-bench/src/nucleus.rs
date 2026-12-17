use super::{
    bf16_to_f32, launch_gate, read_u32, specs, upload_bf16, upload_f32, upload_u32, Launcher,
};

pub(super) fn gate_sample_radix() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let rows = 2;
    for n in [1, 33, 255, 256, 257, 130560, 248320, 262144] {
        let scores: Vec<u16> = (0..rows * n)
            .map(|i| match i % 47 {
                0 => 0x8000,
                1 => 0,
                2 => 0x7fc1,
                3 => 0x7f80,
                4 => 0xff80,
                5 => 0x007f,
                6 => 0x8001,
                7 => 0x0080,
                _ => (((i * 313 % 3001) as f32 - 1500.0).to_bits() >> 16) as u16,
            })
            .collect();
        for bytes in [2, 4] {
            let wide: Vec<_> = scores
                .iter()
                .enumerate()
                .map(|(i, &bits)| {
                    let v = bf16_to_f32(bits);
                    if bytes == 4 && i % 47 > 4 {
                        f32::from_bits(v.to_bits() | (i.wrapping_mul(31451) as u16 as u32))
                    } else {
                        v
                    }
                })
                .collect();
            let x = if bytes == 2 {
                upload_bf16(dev, &scores, &[rows, n])
            } else {
                upload_f32(dev, &wide, &[rows, n])
            };
            let mut order = upload_u32(dev, &[0], &[1]);
            for byte in 0..bytes {
                let [bins, offsets, scatter] = specs::sample_radix_byte(rows, n, byte);
                let b = launch_gate(&launcher, bins, &[x.clone(), order.clone()])?;
                let c = launch_gate(&launcher, offsets, &b[..1])?;
                order = launch_gate(
                    &launcher,
                    scatter,
                    &[order, b[1].clone(), c[0].clone(), c[1].clone()],
                )?
                .remove(0);
            }
            let got = read_u32(&order.buffer, scores.len());
            for (r, row) in wide.chunks_exact(n).enumerate() {
                let value = |i: u32| {
                    let z = row[i as usize];
                    // The full MLX Metal sort compares widened logits
                    // with FP32 subnormals flushed to zero.
                    if z.is_subnormal() {
                        0.0
                    } else if z.is_finite() {
                        z
                    } else {
                        f32::NEG_INFINITY
                    }
                };
                let mut ids: Vec<_> = (0..n as u32).collect();
                ids.sort_by(|&a, &b| value(b).partial_cmp(&value(a)).unwrap());
                let actual = &got[r * n..(r + 1) * n];
                if let Some(at) = actual.iter().zip(&ids).position(|(a, b)| a != b) {
                    let describe = |token: u32| {
                        let bits = row.get(token as usize).map(|x| x.to_bits());
                        format!("token {token} bits {bits:08x?}")
                    };
                    return Err(format!(
                        "GATE FAIL sample_radix bytes={bytes} row {r} width {n} rank {at}: {} vs {}",
                        describe(actual[at]), describe(ids[at])
                    ));
                }
            }
        }
    }
    println!("GATE PASS sample_radix, exact BF16 and FP32 order on 8 widths through 262144");
    Ok(())
}

pub(super) fn gate_sample_nucleus() -> Result<(), String> {
    use super::read_i32;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let rows = 4;
    for n in [33, 2048, 4099, 130560, 248320] {
        let scores: Vec<_> = (0..rows * n)
            .map(|i| match i / n {
                0 => 0.0,
                1 => ((i * 313 % 512) as f32 - 310.0) / 128.0,
                2 => {
                    if i % 67 == 0 {
                        f32::NEG_INFINITY
                    } else {
                        -9.0
                    }
                }
                _ => f32::NEG_INFINITY,
            })
            .collect();
        let mut ids = Vec::with_capacity(scores.len());
        for row in scores.chunks_exact(n) {
            let mut order: Vec<_> = (0..n as u32).collect();
            order.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
            ids.extend(order);
        }
        let x = upload_f32(dev, &scores, &[rows, n]);
        let order = upload_u32(dev, &ids, &[rows, n]);
        for (p, pos) in [(0.95, 0), (0.5, 100), (0.007, u32::MAX - 2)] {
            let params = upload_f32(dev, &[1.5, p], &[2]);
            let meta = upload_u32(dev, &[0x12345678, 0xdeadbeef, pos], &[3]);
            let stats = launch_gate(
                &launcher,
                (
                    specs::sample_topkp_stats(rows, n, 256),
                    [256, rows, 1],
                    [256, 1, 1],
                ),
                &[x.clone(), params.clone()],
            )?
            .remove(0);
            let [sums, prefix, p1, p2] = specs::sample_nucleus(rows, n);
            let totals = launch_gate(&launcher, sums, &[x.clone(), order.clone(), params.clone()])?;
            let mass = launch_gate(&launcher, prefix, &totals)?.remove(0);
            let parts = launch_gate(
                &launcher,
                p1,
                &[
                    x.clone(),
                    meta.clone(),
                    params.clone(),
                    order.clone(),
                    stats.clone(),
                    mass,
                ],
            )?;
            let got = launch_gate(&launcher, p2, &parts)?;
            let reference = launch_gate(
                &launcher,
                (
                    specs::sample_topkp_select(rows, n, n),
                    [32, rows, 1],
                    [32, 1, 1],
                ),
                &[x.clone(), order.clone(), stats, params, meta],
            )?;
            if read_i32(&got[0].buffer, rows) != read_i32(&reference[0].buffer, rows) {
                return Err(format!("GATE FAIL sample_nucleus, width {n} p={p}"));
            }
        }
    }
    println!("GATE PASS sample_nucleus, exact IDs vs one SIMD group on 5 widths and 3 cutoffs");
    Ok(())
}
