//! Independent checks for the four-stream read, expert selection and causal index scores.
use super::{
    bf16_bytes, launch_gate, read_f32, read_u16, read_u32, upload_bf16, upload_f32, upload_u32,
};
use metalinfer::{specs, Launcher, Tensor};

fn check_bf16(t: &Tensor, values: &[f32], stage: &str) -> Result<(), String> {
    if read_u16(&t.buffer, values.len()) != bf16_bytes(values) {
        return Err(format!("unexpected {stage} values"));
    }
    Ok(())
}

pub(super) fn hyper() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let bf = |x: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(x), shape);
    // A different constant amplitude in each stream makes the normalized
    // BF16 channels equal to their individual scales.
    let x: Vec<_> = (0..8192).map(|j| (1 + j / 2048) as f32).collect();
    let scale: Vec<_> = (0..8192).map(|j| [1., 2., 0.5, 0.25][j / 2048]).collect();
    let norm = launch_gate(
        &launcher,
        specs::hyper_norm(4, 2048),
        &[
            bf(&x, &[1, 1, 8192]),
            upload_f32(dev, &scale, &[8192]),
            upload_f32(dev, &[1e-6], &[1]),
        ],
    )?;
    check_bf16(&norm[0], &scale, "hyper RMSNorm")?;
    let signed: Vec<_> = x.iter().copied().chain(x.iter().map(|a| -a)).collect();
    let normalized = launch_gate(
        &launcher,
        specs::hyper_norm_rows(2, 4, 2048),
        &[
            bf(&signed, &[1, 2, 8192]),
            upload_f32(dev, &scale, &[8192]),
            upload_f32(dev, &[1e-6], &[1]),
        ],
    )?;
    let expected: Vec<_> = scale
        .iter()
        .copied()
        .chain(scale.iter().map(|a| -a))
        .collect();
    check_bf16(&normalized[0], &expected, "hyper prefill RMSNorm")?;
    let updated = launch_gate(
        &launcher,
        specs::hyper_add_norm(2),
        &[
            bf(&vec![0.; 2 * 8192], &[1, 2, 8192]),
            upload_f32(dev, &scale, &[8192]),
            upload_f32(dev, &[1e-6], &[1]),
            bf(&[vec![1.; 2048], vec![-2.; 2048]].concat(), &[2, 2048]),
            bf(&[1., 2., 3., 4., 0.5, 1., 1.5, 2.], &[2, 4]),
        ],
    )?;
    check_bf16(&updated[0], &expected, "injected RMSNorm")?;
    check_bf16(&updated[1], &signed, "updated residual")?;
    // Sigmoid(0) and sigmoid(16) round to exactly 0.5 and 1 in BF16.
    let mut down = vec![0.; 256 * 8192];
    let mut inject = vec![0.; 4 * 8192];
    for r in (1..256).step_by(2) {
        down[r * 8192 + 8191] = 256.;
    }
    for r in [0, 3] {
        inject[r * 8192 + 2048] = 32.;
    }
    let projections = launch_gate(
        &launcher,
        specs::hyper_down_act(8192, 260, 4),
        &[
            norm[0].clone(),
            bf(&down, &[256, 8192]),
            bf(&inject, &[4, 8192]),
        ],
    )?;
    check_bf16(&projections[0], &[0., 16.].repeat(128), "hyper SiLU")?;
    check_bf16(&projections[1], &[2., 1., 1., 2.], "injection gate")?;
    let mut up = vec![0.; 8192 * 256];
    let mut expected = vec![0.0; 2048];
    for j in 0..8192 {
        up[j * 256 + j % 256] = 1.;
        expected[j % 2048] += scale[j] * if j % 2 == 0 { 0.125 } else { 0.25 };
    }
    let result = launch_gate(
        &launcher,
        specs::hyper_up_mix(256, 4, 2048),
        &[
            projections[0].clone(),
            bf(&up, &[8192, 256]),
            norm[0].clone(),
        ],
    )?;
    check_bf16(&result[0], &expected, "stream mean")?;
    if dev.supports_family(metal::MTLGPUFamily::Metal4) {
        let prefill = launch_gate(
            &launcher,
            specs::hyper_up_mix_mpp(64),
            &[
                bf(&[0., 16.].repeat(128 * 64), &[64, 256]),
                bf(&up, &[8192, 256]),
                bf(&scale.repeat(64), &[64, 8192]),
            ],
        )?;
        check_bf16(&prefill[0], &expected.repeat(64), "Metal 4 stream mean")?;
    }
    println!("GATE PASS hyper_read, grouped RMSNorm, two projections, gates and mixed output");
    Ok(())
}

pub(super) fn router() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for (n, k) in [(1, 1), (33, 7), (160, 16), (256, 8), (1024, 32)] {
        let logits: Vec<f32> = (0..n)
            .map(|j| ((j * 119) % 83) as f32 * 0.25 - 30.)
            .collect();
        let result = launch_gate(
            &launcher,
            specs::moe_router_softmax_topk(n, k),
            &[upload_f32(dev, &logits, &[1, n])],
        )?;
        let mut indices: Vec<u32> = (0..n as u32).collect();
        indices.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]));
        indices.truncate(k);
        if read_u32(&result[0].buffer, k) != indices {
            return Err(format!("wrong top-{k} indices"));
        }
        let max = logits[indices[0] as usize];
        let mut probs: Vec<_> = indices
            .iter()
            .map(|&i| (logits[i as usize] - max).exp())
            .collect();
        let total: f32 = probs.iter().sum();
        for prob in &mut probs {
            *prob /= total;
        }
        check_bf16(&result[1], &probs, "renormalized scores")?;
    }
    println!("GATE PASS moe_router_softmax_topk, stable ties, expert tails and BF16 scores");
    Ok(())
}

pub(super) fn sigmoid_router() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for (n, k) in [(1, 1), (33, 7), (160, 16), (1024, 32)] {
        let logits: Vec<f32> = (0..n * 3)
            .map(|i| {
                if i < n {
                    (i % 17) as f32 * 0.25 - 2.0
                } else if i < 2 * n {
                    0.0
                } else {
                    -1000.0
                }
            })
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i % 11) as f32 * 0.0625).collect();
        let result = launch_gate(
            &launcher,
            specs::moe_router_sigmoid_topk(3, n, k),
            &[
                upload_f32(dev, &logits, &[3, n]),
                upload_f32(dev, &bias, &[n]),
                upload_f32(dev, &[3.66], &[1]),
            ],
        )?;
        let ids = read_u32(&result[0].buffer, 3 * k);
        let scores = read_f32(&result[1].buffer, 3 * k);
        for (row, values) in logits.chunks_exact(n).enumerate() {
            let probs: Vec<f32> = values.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
            let rank = |i: usize| probs[i] + bias[i];
            let mut indices: Vec<usize> = (0..n).collect();
            indices.sort_by(|&a, &b| rank(b).total_cmp(&rank(a)));
            let sum = indices[..k].iter().map(|&i| probs[i]).sum::<f32>() + 1e-20;
            for (j, &i) in indices.iter().take(k).enumerate() {
                let got = scores[row * k + j];
                if ids[row * k + j] != i as u32
                    || !got.is_finite()
                    || (got - probs[i] / sum * 3.66).abs() > 1e-6
                {
                    return Err(format!("corrected routing mismatch at row {row}, rank {j}"));
                }
            }
        }
    }
    println!("GATE PASS moe_router_sigmoid_topk, correction, ties, saturation and FP32 scales");
    Ok(())
}

pub(super) fn combine_shared() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let bf = |x: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(x), shape);
    for (k, gated) in [(8, true), (16, false)] {
        let mut scores = vec![0.125; 2 * k];
        if k == 16 {
            // Pairing routes 0 and 8 preserves the seven smaller terms.
            scores[0] = 1e10;
            scores[8] = -1e10;
        }
        let experts: Vec<_> = (0..2 * k * 2048).map(|j| (1 + j % 4) as f32).collect();
        let result = launch_gate(
            &launcher,
            specs::moe_combine_shared(2, k, gated),
            &[
                bf(&experts, &[2, k, 2048]),
                if gated {
                    bf(&scores, &[2, k])
                } else {
                    upload_f32(dev, &scores, &[2, k])
                },
                bf(&vec![2.; 4096], &[2, 2048]),
                bf(&[0., 16.], &[2, 1]),
            ],
        )?;
        let expected: Vec<_> = (0..4096)
            .map(|j| {
                let multiplier = if gated {
                    1.0
                } else if j < 2048 {
                    1.75
                } else {
                    2.0
                };
                let shared = if gated && j < 2048 { 1.0 } else { 2.0 };
                experts[j] * multiplier + shared
            })
            .collect();
        check_bf16(&result[0], &expected, "weighted routes with shared expert")?;
    }
    println!("GATE PASS moe_combine_shared, paired FP32 accumulation and BF16 shared gate");
    Ok(())
}

pub(super) fn indexer() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let metal4 = dev.supports_family(metal::MTLGPUFamily::Metal4);
    for (m, n, mpp) in [(17, 11, false), (128, 64, metal4), (128, 128, metal4)] {
        let mut q = vec![0.; 4 * m * 128];
        let mut k = vec![0.; n * 128];
        for h in 0..4 {
            for r in 0..m {
                q[(h * m + r) * 128 + 127 - h] = (r + 1) as f32;
            }
            for c in 0..n {
                k[c * 128 + 127 - h] = (c + 1) as f32 * if h == 0 { -1. } else { 1. };
            }
        }
        for start in [0, 31, 512] {
            let scores = launch_gate(
                &launcher,
                if mpp {
                    specs::qsa_indexer_scores_mpp(m, n, 128)
                } else {
                    specs::qsa_indexer_scores(m, n, 128)
                },
                &[
                    upload_bf16(dev, &bf16_bytes(&q), &[4, m, 128]),
                    upload_bf16(dev, &bf16_bytes(&k), &[n, 128]),
                    upload_u32(dev, &[m as u32, n as u32, 4, start as u32], &[4]),
                ],
            )?;
            for (i, score) in read_f32(&scores[0].buffer, m * n).into_iter().enumerate() {
                let (r, c) = (i / n, i % n);
                let expected = if c < (r + 1 + start) / 4 {
                    (3 * (r + 1) * (c + 1)) as f32 / 128f32.sqrt()
                } else {
                    -f32::MAX
                };
                if !score.is_finite() || (expected - score).abs() > 2e-7 * expected.abs().max(1.) {
                    return Err(format!("index score at {r},{c}: {score} vs {expected}"));
                }
            }
        }
    }
    println!("GATE PASS qsa_indexer_scores, causal tails and query offsets, tested MPP={metal4}");
    Ok(())
}

pub(super) fn block_mask() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for (n, k, tail) in [(3, 3, 1), (177, 49, 0), (1025, 11, 3), (32768, 512, 2)] {
        let mut scores = vec![f32::MIN; 3 * n];
        for i in 0..n {
            scores[i] = ((i * 19) % 53) as f32 - 27.;
            scores[n + i] = if i & 1 == 0 { -0. } else { 0. };
        }
        scores[0] = f32::NAN;
        scores[1] = f32::INFINITY;
        let out = launch_gate(
            &launcher,
            specs::qsa_block_mask(3, n, k, tail),
            &[upload_f32(dev, &scores, &[3, n])],
        )?;
        let width = 4 * n + tail;
        let mask = super::read_i8(&out[0].buffer, 3 * width);
        for (row, values) in scores.chunks_exact(n).enumerate() {
            let mut ids: Vec<_> = (0..n)
                .filter(|&i| values[i].is_finite() && values[i] > f32::MIN)
                .collect();
            ids.sort_by(|&i, &j| values[j].partial_cmp(&values[i]).unwrap());
            let mut reference = vec![0; width];
            for i in ids.into_iter().take(k) {
                reference[4 * i..4 * i + 4].fill(1);
            }
            reference[4 * n..].fill(1);
            if mask[row * width..(row + 1) * width] != reference {
                return Err(format!(
                    "block mask mismatch, n={n} k={k} tail={tail} row={row}"
                ));
            }
        }
    }
    println!("GATE PASS qsa_block_mask, causal exclusions, stable ties and partial blocks");
    Ok(())
}

pub(super) fn prep_qk() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let (rows, qh, kh) = (5, 4, 2);
    let sign = |r: usize, h: usize, i: usize| {
        if (r + h + i / 32) % 3 == 1 {
            -1.0f32
        } else {
            1.
        }
    };
    let projection = |heads: usize, width: usize| {
        let mut data = vec![37.; rows * heads * width];
        for r in 0..rows {
            for h in 0..heads {
                for i in 0..256 {
                    data[(r * heads + h) * width + i] = sign(r, h, i) * (1 + r) as f32;
                }
            }
        }
        upload_bf16(dev, &bf16_bytes(&data), &[rows, heads, width])
    };
    let freq = std::f32::consts::FRAC_PI_4;
    let out = launch_gate(
        &launcher,
        specs::qsa_prep_qk(rows, qh, kh),
        &[
            projection(qh, 512),
            projection(kh, 256),
            upload_f32(dev, &[0.5; 256], &[256]),
            upload_f32(dev, &[2.; 256], &[256]),
            upload_u32(dev, &[0, 1, 2, 3, 4], &[rows]),
            upload_f32(dev, &[freq; 32], &[32]),
            upload_f32(dev, &[1e-6], &[1]),
        ],
    )?;
    for (tensor, heads, scale) in [(&out[0], qh, 0.5), (&out[1], kh, 2.)] {
        let actual = read_u16(&tensor.buffer, heads * rows * 256);
        for (j, bits) in actual.into_iter().enumerate() {
            let (h, r, i) = (j / 256 / rows, j / 256 % rows, j % 256);
            let (sin, cos) = (r as f32 * freq).sin_cos();
            let expected = scale
                * match i {
                    0..=31 => sign(r, h, i) * cos - sign(r, h, i + 32) * sin,
                    32..=63 => sign(r, h, i) * cos + sign(r, h, i - 32) * sin,
                    _ => sign(r, h, i),
                };
            let value = f32::from_bits((bits as u32) << 16);
            if !value.is_finite() || (expected - value).abs() > 0.008 {
                return Err(format!(
                    "QSA preparation mismatch at head {h}, row {r}, channel {i}"
                ));
            }
        }
    }
    println!(
        "GATE PASS qsa_prep_qk, interleaved gate, head-major transpose and 64 rotary channels"
    );
    Ok(())
}

pub(super) fn decode_scores() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for n in [1, 7, 1025] {
        let mut q = vec![1.; 4 * 128];
        q[2 * 128..].fill(-1.);
        let keys: Vec<f32> = (0..n * 128).map(|i| ((i / 128) % 7) as f32 - 3.).collect();
        let out = launch_gate(
            &launcher,
            specs::qsa_decode_scores(n),
            &[
                upload_bf16(dev, &bf16_bytes(&q), &[4, 128]),
                upload_bf16(dev, &bf16_bytes(&keys), &[n, 128]),
                upload_f32(dev, &[0.5; 128], &[128]),
                upload_u32(dev, &[1], &[1]),
                upload_f32(dev, &[std::f32::consts::FRAC_PI_2; 32], &[32]),
                upload_f32(dev, &[1e-6], &[1]),
            ],
        )?;
        for (i, score) in read_f32(&out[0].buffer, n).into_iter().enumerate() {
            // The two rotated 32-wide halves cancel. Two of four heads
            // have positive dot products from the remaining 64 channels.
            let expected = keys[i * 128].abs() * 64. / 128f32.sqrt();
            if !score.is_finite() || (score - expected).abs() > 2e-5 {
                return Err(format!(
                    "QSA decode score mismatch at {i}, {score} vs {expected}"
                ));
            }
        }
    }
    println!("GATE PASS qsa_decode_scores, partial rotation and ReLU over compressed keys");
    Ok(())
}

pub(super) fn attention() -> Result<(), String> {
    use metalinfer::DType;
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let bf = |data: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(data), shape);
    let (hq, hk) = (16, 2);
    for (n, splits, masked, empty) in [
        (17, 32, false, false),
        (773, 128, false, false),
        (1061, 512, false, false),
        (127, 96, true, false),
        (789, 128, true, false),
        (65, 32, true, true),
    ] {
        let mut q = vec![0.; hq * 256];
        let mut projection = vec![0.; hq * 512];
        for h in 0..hq {
            q[h * 256] = h as f32 - 4.;
            projection[h * 512..h * 512 + 256].fill(30.);
        }
        let mut k = vec![0.; hk * n * 256];
        let mut v = k.clone();
        for h in 0..hk {
            for t in 0..n {
                let at = (h * n + t) * 256;
                k[at] = (t % 9) as f32 - 4.;
                for c in 0..256 {
                    v[at + c] = (1 + h * 3 + t % 5 + c % 7) as f32 / 16.;
                }
            }
        }
        let keep: Vec<u8> = (0..n)
            .map(|t| u8::from(!empty && (!masked || t % 11 < 4)))
            .collect();
        let mut inputs = vec![
            bf(&q, &[1, hq, 1, 256]),
            bf(&k, &[1, hk, n, 256]),
            bf(&v, &[1, hk, n, 256]),
            upload_f32(dev, &[0.0625], &[1]),
        ];
        if masked {
            let buf = dev.new_buffer_with_data(
                keep.as_ptr().cast(),
                n as u64,
                metal::MTLResourceOptions::StorageModeShared,
            );
            inputs.push(Tensor::new(buf, &[n], DType::Bool));
        }
        let mut merged = launch_gate(
            &launcher,
            specs::qsa_attention_pass1(hq, hk, splits, masked),
            &inputs,
        )?;
        merged.push(bf(&projection, &[1, hq, 512]));
        let out = launch_gate(&launcher, specs::qsa_attention_pass2(hq, splits), &merged)?;
        let actual = read_u16(&out[0].buffer, hq * 256);
        for h in 0..hq {
            let mut sum = 0.;
            let mut expected = [0.; 256];
            for (t, &flag) in keep.iter().enumerate() {
                if flag == 0 {
                    continue;
                }
                let at = (h / (hq / hk) * n + t) * 256;
                let w = (0.0625f32 * q[h * 256] * k[at]).exp();
                sum += w;
                for c in 0..256 {
                    expected[c] += w * v[at + c];
                }
            }
            for c in 0..256 {
                let y = super::bf16_to_f32(actual[h * 256 + c]);
                let z = if empty { 0. } else { 0.5 * expected[c] / sum };
                if !y.is_finite() || (empty && y != 0.) || (y - z).abs() > 0.002 {
                    return Err(format!("gated attention n={n} h={h} c={c}, {y} vs {z}"));
                }
            }
        }
    }
    println!("GATE PASS qsa_gated_attention, dense, irregular mask and fully masked queries");
    Ok(())
}
