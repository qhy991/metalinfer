//! Independent scalar check for the fused single-token GDN operator.
use super::{
    bf16_bytes, bf16_to_f32, launch_gate, read_f32, read_u16, upload_bf16, upload_f32, upload_u32,
};
use metalinfer::specs::GdnVariant;
use metalinfer::{specs, DType, Launcher, Tensor};

pub(super) fn gate() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    for (hk, hv, dtype) in [(2, 4, DType::BF16), (16, 16, DType::F32)] {
        check(&launcher, hk, hv, dtype, GdnVariant::Qwen35)?;
    }
    check(&launcher, 16, 32, DType::BF16, GdnVariant::Qwen4)?;
    for (k, variant) in [
        (1024, GdnVariant::Qwen35),
        (2048, GdnVariant::Qwen4),
        (4096, GdnVariant::Qwen35),
    ] {
        check_fused_gates(&launcher, k, variant)?;
    }
    println!(
        "GATE PASS gdn_decode_step, BF16/Q4 gates, output, convolution history and FP32 state"
    );
    Ok(())
}

fn check_fused_gates(launcher: &Launcher, k: usize, variant: GdnVariant) -> Result<(), String> {
    let dev = launcher.device().device();
    let bf = |x: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(x), shape);
    let hv = if k == 1024 { 16 } else { 32 };
    let channels = (32 + hv) * 128;
    let mut x = vec![0.; k];
    x[0] = 1.;
    x[k - 1] = 2.;
    let a: Vec<_> = (0..hv).map(|i| (i % 8) as f32 * 0.125 - 0.5).collect();
    let b: Vec<_> = (0..hv).map(|i| (i % 4) as f32 * 0.25 - 0.25).collect();
    let state_size = hv * 128 * 128;
    let mut inputs = vec![
        bf(&vec![0.5; channels], &[1, 1, channels]),
        bf(&vec![1.; hv * 128], &[1, 1, hv, 128]),
        bf(&a, &[1, 1, hv]),
        bf(&b, &[1, 1, hv]),
        bf(&vec![0.; 3 * channels], &[1, 3, channels]),
        bf(&vec![1.; 4 * channels], &[channels, 4]),
        upload_f32(dev, &vec![0.125; state_size], &[1, hv, 128, 128]),
        bf(&vec![0.; hv], &[hv]),
        bf(&vec![0.; hv], &[hv]),
        bf(&[1.; 128], &[128]),
        upload_f32(dev, &[1e-6], &[1]),
    ];
    let launch =
        |spec, data: &[Tensor]| launch_gate(launcher, (spec, [512, 1, hv], [512, 1, 1]), data);
    let reference = launch(
        specs::gdn_decode_step_with_variant(16, hv, DType::BF16, variant),
        &inputs,
    )?;
    inputs.push(bf(&x, &[1, 1, k]));
    if k == 4096 {
        let mut wa = vec![0; hv * k / 8];
        let mut wb = wa.clone();
        let mut ba = vec![0.; hv * k / 64];
        let mut bb = ba.clone();
        for i in 0..hv {
            wa[i * k / 8] = (i % 8) as u32;
            wb[(i + 1) * k / 8 - 1] = ((i % 4) as u32) << 28;
            ba[i * k / 64] = -0.5;
            bb[(i + 1) * k / 64 - 1] = -0.125;
        }
        inputs[2] = upload_u32(dev, &wa, &[hv, k / 8]);
        inputs[3] = upload_u32(dev, &wb, &[hv, k / 8]);
        for bias in [ba, bb] {
            inputs.push(bf(&vec![0.125; bias.len()], &[hv, k / 64]));
            inputs.push(bf(&bias, &[hv, k / 64]));
        }
    } else {
        let mut wa = vec![0.; hv * k];
        let mut wb = wa.clone();
        for i in 0..hv {
            wa[i * k] = a[i];
            wb[(i + 1) * k - 1] = b[i] * 0.5;
        }
        inputs[2] = bf(&wa, &[hv, k]);
        inputs[3] = bf(&wb, &[hv, k]);
    }
    let projected = launch(
        specs::gdn_decode_with_gates(k, DType::BF16, variant),
        &inputs,
    )?;
    for (i, count) in [hv * 128, 3 * channels, 2 * state_size]
        .into_iter()
        .enumerate()
    {
        if read_u16(&projected[i].buffer, count) != read_u16(&reference[i].buffer, count) {
            return Err(format!("inline gate mismatch for K={k}, output {i}"));
        }
    }
    Ok(())
}

fn check(
    launcher: &Launcher,
    hk: usize,
    hv: usize,
    dtype: DType,
    variant: GdnVariant,
) -> Result<(), String> {
    let dev = launcher.device().device();
    let channels = (2 * hk + hv) * 128;
    let bf = |data: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(data), shape);
    let tensor = |data: &[f32]| match dtype {
        DType::F32 => upload_f32(dev, data, &[data.len()]),
        _ => bf(data, &[data.len()]),
    };

    // Convolution selects a single basis vector per Q/K head. The reference
    // can then evaluate every recurrent state entry without a parallel sum.
    let mut x = vec![0.0; channels];
    for h in 0..hk {
        x[h * 128 + h] = 1.0;
        x[(hk + h) * 128 + h] = 1.0;
    }
    x[2 * hk * 128..].fill(1.0);
    let history: Vec<f32> = (0..3 * channels).map(|i| (i / channels) as f32).collect();
    let taps: Vec<f32> = [0.0, -0.5, 0.25, 1.0].repeat(channels);
    let state = vec![0.125; hv * 128 * 128];
    let gate = vec![
        if variant == GdnVariant::Qwen4 {
            -1.0
        } else {
            1.0
        };
        hv * 128
    ];
    let zeros = vec![0.0; hv];
    let inputs = [
        bf(&x, &[1, 1, channels]),
        bf(&gate, &[1, 1, hv, 128]),
        bf(&zeros, &[1, 1, hv]),
        bf(&zeros, &[1, 1, hv]),
        bf(&history, &[1, 3, channels]),
        bf(&taps, &[channels, 4]),
        upload_f32(dev, &state, &[1, hv, 128, 128]),
        tensor(&zeros),
        bf(&zeros, &[hv]),
        tensor(&[1.0; 128]),
        upload_f32(dev, &[1e-6], &[1]),
    ];
    let spec = specs::gdn_decode_step_with_variant(hk, hv, dtype, variant);
    let outputs = spec
        .output_shapes
        .iter()
        .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            &inputs,
            &outputs,
            [512, 1, hv],
            [512, 1, 1],
        )
        .map_err(|e| e.to_string())?;
    stream.run().ok_or("gdn_decode_step command failed")?;

    let next = read_u16(&outputs[1].buffer, history.len());
    if next[..2 * channels] != bf16_bytes(&history[channels..])
        || next[2 * channels..] != bf16_bytes(&x)
    {
        return Err("incorrect GDN history shift".into());
    }
    let round = |x| bf16_to_f32(bf16_bytes(&[x])[0]);
    let sigmoid = 1.0 / (1.0 + 1.0_f32.exp().recip());
    let v = round(sigmoid);
    let projection = |x| {
        if variant == GdnVariant::Qwen4 {
            x
        } else {
            round(x)
        }
    };
    let normalized = projection(v * (128.0 / (v * v + 1e-6)).sqrt());
    let q = projection(normalized / 128.0);
    let k = projection(normalized * projection(128.0_f32.sqrt().recip()));
    let decayed = 0.125 * (-projection(std::f32::consts::LN_2)).exp();
    let updated = decayed + k * ((v - k * decayed) * 0.5);
    for (i, got) in read_f32(&outputs[2].buffer, state.len())
        .into_iter()
        .enumerate()
    {
        let key_head = i / (128 * 128) / (hv / hk);
        let expected = if i % 128 == key_head {
            updated
        } else {
            decayed
        };
        if !got.is_finite() || (got - expected).abs() > 1e-6 {
            return Err(format!("GDN state[{i}]: {got} expected {expected}"));
        }
    }
    let y = round(q * updated);
    let norm = y / (y * y + 1e-6).sqrt();
    let activation = if variant == GdnVariant::Qwen4 {
        1.0 - sigmoid
    } else {
        sigmoid
    };
    let expected = round(
        activation
            * if dtype == DType::F32 {
                norm
            } else {
                round(norm)
            },
    );
    for bits in read_u16(&outputs[0].buffer, gate.len()) {
        if bf16_to_f32(bits) != expected {
            return Err(format!(
                "GDN output: {} expected {expected}",
                bf16_to_f32(bits)
            ));
        }
    }
    Ok(())
}

pub(super) fn gate_prefill() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    // Dyadic values keep this independent scalar recurrence exact. Move
    // across all four-product chains and read both changed and untouched keys.
    let (batch, length, hk, hv) = (2, 23, 2, 4);
    let mut q = vec![0.0; batch * length * hk * 128];
    let mut k = q.clone();
    let mut v = vec![0.0; batch * length * hv * 128];
    let mut expected = v.clone();
    let mut state = vec![0.25; batch * hv * 128 * 128];
    let bf = |data: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(data), shape);
    let initial = upload_f32(dev, &state, &[batch, hv, 128, 128]);
    for b in 0..batch {
        for t in 0..length {
            for h in 0..hv {
                let head = h / (hv / hk);
                let qi = ((b * length + t) * hk + head) * 128;
                let col = (head + t * 11) % 128;
                let read = if t % 2 == 0 { col } else { 127 - col };
                k[qi + col] = 1.0;
                q[qi + read] = 0.5;
                for row in 0..128 {
                    let vi = ((b * length + t) * hv + h) * 128 + row;
                    let si = ((b * hv + h) * 128 + row) * 128;
                    v[vi] = ((b + t + row + h) % 8) as f32 / 8.0;
                    let s = &mut state[si..si + 128];
                    for x in s.iter_mut() {
                        *x *= 0.5;
                    }
                    s[col] += 0.5 * (v[vi] - s[col]);
                    expected[vi] = 0.5 * s[read];
                }
            }
        }
    }
    let gates = vec![0.5; batch * length * hv];
    let inputs = [
        bf(&q, &[batch, length, hk, 128]),
        bf(&k, &[batch, length, hk, 128]),
        bf(&v, &[batch, length, hv, 128]),
        upload_f32(dev, &gates, &[batch, length, hv]),
        bf(&gates, &[batch, length, hv]),
        initial,
    ];
    for lanes in [4, 8, 16, 32] {
        let (spec, grid, group) = specs::gated_delta_prefill(batch, length, hk, hv, lanes);
        let outputs = spec
            .output_shapes
            .iter()
            .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, &outputs, grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("gated_delta_prefill command failed")?;
        if read_u16(&outputs[0].buffer, v.len()) != bf16_bytes(&expected)
            || read_f32(&outputs[1].buffer, state.len()) != state
        {
            return Err(format!("gated_delta_prefill mismatch with {lanes} lanes"));
        }
    }
    println!("GATE PASS gated_delta_prefill, batched grouped heads, output and FP32 state");
    Ok(())
}

pub(super) fn gate_inputs() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let bf = |data: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(data), shape);
    for (batch, length, hk, hv) in [(1, 1, 1, 1), (2, 2, 2, 4), (1, 17, 16, 16)] {
        let c = (2 * hk + hv) * 128;
        let mut past = Vec::new();
        let mut qkv = Vec::new();
        let mut next = Vec::new();
        for b in 0..batch {
            let mut sequence = vec![0.0; (length + 3) * c];
            for t in 0..length + 3 {
                for h in 0..2 * hk + hv {
                    sequence[t * c + h * 128 + (b + h + t) % 128] = 1.0;
                }
            }
            past.extend_from_slice(&sequence[..3 * c]);
            qkv.extend_from_slice(&sequence[3 * c..]);
            next.extend_from_slice(&sequence[length * c..]);
        }
        let zeros = vec![0.0; batch * length * hv];
        let inputs = [
            bf(&qkv, &[batch, length, c]),
            bf(&zeros, &[batch, length, hv]),
            bf(&zeros, &[batch, length, hv]),
            bf(&past, &[batch, 3, c]),
            bf(&[1.0, 0.0, 0.0, 0.0].repeat(c), &[c, 4]),
            upload_f32(dev, &zeros[..hv], &[hv]),
            bf(&zeros[..hv], &[hv]),
        ];
        let (spec, grid, group) = specs::gdn_prefill_inputs(batch, length, hk, hv);
        let outputs = spec
            .output_shapes
            .iter()
            .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, &outputs, grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("gdn_prefill_inputs command failed")?;
        let round = |x| bf16_to_f32(bf16_bytes(&[x])[0]);
        let decay = (-round(std::f32::consts::LN_2)).exp();
        if read_u16(&outputs[5].buffer, next.len()) != bf16_bytes(&next)
            || read_u16(&outputs[4].buffer, zeros.len()) != bf16_bytes(&vec![0.5; zeros.len()])
            || !read_f32(&outputs[3].buffer, zeros.len())
                .iter()
                .all(|x| (x - decay).abs() < 1e-6)
        {
            return Err("GDN prefill history or gate mismatch".into());
        }
        for (index, heads, start, value) in [
            (0, hk, 0, round(128.0_f32.sqrt().recip())),
            (1, hk, hk, 1.0),
            (2, hv, 2 * hk, round(1.0 / (1.0 + (-1.0_f32).exp()))),
        ] {
            let mut expected = vec![0.0; batch * length * heads * 128];
            for row in 0..batch * length * heads {
                let b = row / (length * heads);
                let t = (row / heads) % length;
                expected[row * 128 + (b + start + row % heads + t) % 128] = value;
            }
            if read_u16(&outputs[index].buffer, expected.len()) != bf16_bytes(&expected) {
                return Err(format!(
                    "GDN prefill projection {index} mismatch at L={length}"
                ));
            }
        }
    }
    println!("GATE PASS gdn_prefill_inputs, grouped heads and short history");
    Ok(())
}

pub(super) fn gate_projections() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    for (width, hk, hv) in [(1024, 16, 16), (384, 2, 6)] {
        let (spec, grid, group) = specs::gdn_input_gemv(width, hk, hv);
        let x: Vec<f32> = (0..width).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut inputs = vec![upload_bf16(dev, &bf16_bytes(&x), &[1, 1, width])];
        let mut expected = Vec::new();
        for (index, n) in [(2 * hk + hv) * 128, hv * 128, hv, hv]
            .into_iter()
            .enumerate()
        {
            let w: Vec<f32> = (0..n * width)
                .map(|i| ((17 * i + index) % 31) as f32 - 15.0)
                .collect();
            let dots: Vec<f32> = w
                .chunks_exact(width)
                .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum())
                .collect();
            inputs.push(upload_bf16(dev, &bf16_bytes(&w), &[n, width]));
            expected.push(bf16_bytes(&dots));
        }
        let outputs = spec
            .output_shapes
            .iter()
            .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, &outputs, grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("GDN input GEMV command failed")?;
        for (i, (buffer, reference)) in outputs.iter().zip(expected).enumerate() {
            if read_u16(&buffer.buffer, reference.len()) != reference {
                return Err(format!(
                    "GDN input projection {i} differs at K={width}, Hv={hv}"
                ));
            }
        }
    }
    println!("GATE PASS gdn_input_gemv, four BF16 projections including partial gate tiles");
    Ok(())
}

pub(super) fn gate_output() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let shape = [2, 13, 5, 128];
    let n = shape.iter().product();
    let x: Vec<f32> = (0..n).map(|i| if i % 7 == 0 { -1. } else { 1. }).collect();
    let z: Vec<f32> = (0..n).map(|i| (i % 11) as f32 - 5.).collect();
    let w: Vec<f32> = (0..128).map(|i| 0.5 + i as f32 / 128.).collect();
    for (dtype, variant) in [
        (DType::BF16, GdnVariant::Qwen35),
        (DType::F32, GdnVariant::Qwen35),
        (DType::BF16, GdnVariant::Qwen4),
        (DType::F32, GdnVariant::Qwen4),
    ] {
        let reference: Vec<_> = (0..n)
            .map(|i| {
                let gate = if variant == GdnVariant::Qwen4 {
                    1.0
                } else {
                    z[i]
                };
                x[i] * w[i % 128] * (gate / (1. + (-z[i]).exp()))
            })
            .collect();
        let weight = if dtype == DType::BF16 {
            upload_bf16(dev, &bf16_bytes(&w), &[128])
        } else {
            upload_f32(dev, &w, &[128])
        };
        let inputs = [
            upload_bf16(dev, &bf16_bytes(&x), &shape),
            upload_bf16(dev, &bf16_bytes(&z), &shape),
            weight,
            upload_f32(dev, &[1e-8], &[1]),
        ];
        let (spec, grid, group) = specs::gdn_output_with_variant(2, 13, 5, dtype, variant);
        let outputs = [Tensor::allocate(dev, &shape, DType::BF16).map_err(|e| e.to_string())?];
        let mut stream = launcher.device().stream();
        launcher
            .launch(&mut stream, &spec, &inputs, &outputs, grid, group)
            .map_err(|e| e.to_string())?;
        stream.run().ok_or("gdn_output command failed")?;
        if read_u16(&outputs[0].buffer, n) != bf16_bytes(&reference) {
            return Err(format!("gdn_output mismatch for {dtype:?}"));
        }
    }
    println!("GATE PASS gdn_output, BF16 and FP32 scales, SiLU, sigmoid and partial groups");
    Ok(())
}
