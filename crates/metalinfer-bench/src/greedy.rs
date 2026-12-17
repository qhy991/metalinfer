//! Candidate screening and exact BF16 argmax.
use super::{
    bf16_bytes, bf16_to_f32, launch_gate, read_f32, read_i32, read_u32, upload_bf16, upload_f32,
    upload_u32,
};
use metalinfer::{specs, DType, Launcher};

pub(super) fn gate() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    for (hidden, rows, zero, cap) in [
        (1024, 1, false, 4102),
        (2048, 1, true, 4102),
        (1024, 6, false, 4102),
        (1024, 1, false, 2),
    ] {
        check(&launcher, hidden, rows, zero, cap)?;
    }
    for h in [1024, 2048] {
        for bits in 4..=5 {
            compact(&launcher, h, bits)?;
        }
    }
    println!("GATE PASS greedy_head, compact and Q8 screens, exact ties, padding and overflow");
    Ok(())
}

fn compact(launcher: &Launcher, h: usize, bits: usize) -> Result<(), String> {
    const V: usize = 19;
    let dev = launcher.device().device();
    let bf = |x: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(x), shape);
    let g = h / 64;
    let x: Vec<_> = (0..h).map(|i| if i % 5 == 0 { -1. } else { 1. }).collect();
    let sums: Vec<_> = x.chunks_exact(64).map(|a| a.iter().sum()).collect();
    let mut codes = vec![0u32; V * h * bits / 32];
    let mut scales = vec![0.; V * g];
    let mut reference = [0f32; V];
    for (r, row) in codes.chunks_exact_mut(h * bits / 32).enumerate() {
        for p in 0..h / 8 {
            let mut packet = 0u64;
            for k in 0..8 {
                let col = p * 8 + k;
                let q = (r * 11 + col * 7 + col / 13) % (1 << bits);
                let scale = if (r + col / 64) % 3 == 0 { -0.5 } else { 0.25 };
                scales[r * g + col / 64] = scale;
                reference[r] += (q as f32 * scale - 2.) * x[col];
                packet |= (q as u64) << (k * bits);
            }
            row[p] = packet as u32;
            if bits > 4 {
                let start = 8 * (bits - 4) * p;
                row[h / 8 + start / 32] |= ((packet >> 32) as u32) << (start % 32);
            }
        }
    }
    let out = launch_gate(
        launcher,
        specs::compact_screen_lm_head(h, V, bits),
        &[
            upload_u32(dev, &codes, &[V, h * bits / 32]),
            bf(&scales, &[V, g]),
            bf(&vec![-2.; V * g], &[V, g]),
            bf(&vec![0.125; V * g], &[V, g]),
            bf(&x, &[h]),
            upload_f32(dev, &sums, &[g]),
            upload_f32(dev, &vec![8.; g], &[g]),
        ],
    )?;
    if read_f32(&out[0].buffer, V) != reference
        || read_f32(&out[1].buffer, V) != reference.map(|value| value + g as f32)
    {
        return Err(format!(
            "compact {bits}-bit estimates or upper bounds disagree, width {h}"
        ));
    }
    Ok(())
}

fn check(launcher: &Launcher, h: usize, r: usize, zero: bool, cap: usize) -> Result<(), String> {
    const V: usize = 4102;
    const VALID: usize = 4099;
    const TG: usize = 256;
    let dev = launcher.device().device();
    let groups = V * (h / 64);
    let bf = |x: &[f32], shape: &[usize]| upload_bf16(dev, &bf16_bytes(x), shape);
    let mut x = vec![0.0; r * h];
    if !zero {
        for row in x.chunks_mut(h) {
            row[h - 1] = 1.0;
        }
    }
    // The approximate winner is 7. The two exact winners tie, including
    // one in a partial SIMD tile. A higher-scoring padding row must lose.
    let mut q = vec![0x80808080u32; V * h / 4];
    let mut errors = vec![0.0; groups];
    let mut weights = vec![0.0; V * h];
    for (i, approx, exact) in [(7, 10, 8), (39, 8, 9), (VALID - 1, 9, 9), (VALID, 127, 127)] {
        q[(i + 1) * h / 4 - 1] += approx << 24;
        errors[(i + 1) * h / 64 - 1] = (approx as f32 - exact as f32).abs();
        weights[(i + 1) * h - 1] = exact as f32;
    }
    let x = bf(&x, &[r, h]);
    let screen = launch_gate(
        launcher,
        specs::q8_screen_lm_head(DType::BF16, r, h, V, VALID),
        &[
            upload_u32(dev, &q, &[V, h / 4]),
            bf(&vec![1.; groups], &[V, h / 64]),
            bf(&vec![-128.; groups], &[V, h / 64]),
            bf(&errors, &[V, h / 64]),
            x.clone(),
            upload_f32(dev, &[0.], &[1]),
        ],
    )?;
    let ntg = V.div_ceil(if r > 4 { 8 } else { 16 });
    let table: Vec<_> = (0..=u16::MAX).map(bf16_to_f32).collect();
    let prev: Vec<_> = (0..=u16::MAX)
        .map(|i| match i {
            0 | 32768 => -1e-20,
            1..=32767 => bf16_to_f32(i - 1),
            _ => bf16_to_f32(i.saturating_add(1)),
        })
        .collect();
    let threshold = launch_gate(
        launcher,
        (specs::screen_lstar(r, ntg, TG), [TG, r, 1], [TG, 1, 1]),
        &[screen[1].clone(), upload_f32(dev, &prev, &[65536])],
    )?;
    let selected = launch_gate(
        launcher,
        (specs::q8_screen_select(r, V, cap), [V, 1, 1], [TG, 1, 1]),
        &[screen[0].clone(), threshold[0].clone()],
    )?;
    let count = read_u32(&selected[0].buffer, 1)[0] as usize;
    if count != if zero { VALID } else { 3 } {
        return Err(format!("greedy_head selected {count} rows, zero={zero}"));
    }
    let dots = launch_gate(
        launcher,
        specs::gather_gemv(DType::BF16, r, h, cap),
        &[
            bf(&weights, &[V, h]),
            x,
            selected[1].clone(),
            selected[0].clone(),
        ],
    )?;
    let result = launch_gate(
        launcher,
        (specs::screen_final(r, cap, TG), [TG, r, 1], [TG, 1, 1]),
        &[
            dots[0].clone(),
            selected[1].clone(),
            selected[0].clone(),
            upload_f32(dev, &table, &[65536]),
            upload_f32(dev, &[0.; V], &[V]),
            threshold[0].clone(),
        ],
    )?;
    let want = if count > cap {
        -1
    } else if zero {
        0
    } else {
        39
    };
    let got = read_i32(&result[0].buffer, r);
    if got != vec![want; r] {
        return Err(format!("greedy_head got {got:?}, expected {want}"));
    }
    Ok(())
}
