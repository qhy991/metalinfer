//! Minimal zero-MLX native Rust Metal example.
//!
//! Run from repo root:
//!   cargo run --release --example native_quickstart -p metalinfer

use metal::MTLResourceOptions;
use metalinfer::{specs, DType, Launcher, Tensor};

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let mut b = bits >> 16;
    let rem = bits & 0xFFFF;
    if rem > 0x8000 || (rem == 0x8000 && (b & 1) == 1) {
        b += 1;
    }
    b as u16
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let launcher = Launcher::system_default()?;
    let dev = launcher.device();
    println!("Device: {} ({:?})", dev.device().name(), dev.architecture());

    let rows = 64usize;
    let width = 3072usize;
    let data: Vec<u16> = (0..rows * width)
        .map(|i| f32_to_bf16((((i * 19 + 5) % 131) as f32 - 65.0) * 0.05))
        .collect();
    let buf = dev.device().new_buffer_with_data(
        data.as_ptr().cast(),
        (data.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let input = Tensor::new(buf, &[rows, width], DType::BF16);
    let out_q = Tensor::allocate(dev.device(), &[rows, width], DType::I8)?;
    let out_s = Tensor::allocate(dev.device(), &[rows], DType::F32)?;

    let (spec, grid, tg) = specs::h3_quantize_bf16_int8_rows(rows, width);
    let ins = [input];
    let outs = [out_q, out_s];
    let compiled = launcher.compile(&spec, &ins, &outs)?;

    let mut stream = dev.stream();
    launcher.encode(&mut stream, &compiled, &ins, &outs, grid, tg)?;
    let gpu_s = stream.run().map(|(s, e)| e - s).unwrap_or(0.0);
    let scales = unsafe { std::slice::from_raw_parts(outs[1].buffer.contents() as *const f32, rows) };
    println!(
        "h3_quantize_bf16_int8_rows ({rows}x{width}): GPU time = {:.2} us, scale[0] = {:.6}",
        gpu_s * 1e6,
        scales[0]
    );
    Ok(())
}
