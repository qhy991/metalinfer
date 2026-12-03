//! End to end smoke test: compile a real kernel through the raw Metal
//! launcher and compare against a host reference bit for bit.

use metal_kernels::{DType, Device, KernelSpec, Launcher, TemplateArg, Tensor};

const CONV: &str = include_str!("../../../kernels/gpu/causal_depthwise_conv.metal");

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let mut b = bits >> 16;
    let rem = bits & 0xFFFF;
    // Round to nearest even, matching Metal's bfloat conversion.
    if rem > 0x8000 || (rem == 0x8000 && b & 1 == 1) {
        b += 1;
    }
    b as u16
}

fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn causal_depthwise_conv_matches_host() {
    let length: usize = 16;
    let channels: usize = 64;
    let taps: usize = 3;

    let device = Device::system_default().expect("metal device");
    let launcher = Launcher::new(device);

    let x_f32: Vec<f32> = (0..length * channels)
        .map(|i| (i as f32) * 0.01 - 0.5)
        .collect();
    let w_f32: Vec<f32> = (0..channels * taps).map(|i| (i as f32) * 0.03 - 0.2).collect();

    let x_bf16: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
    let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();

    let dev = launcher.device().device();
    let x_tensor = Tensor::new(
        dev.new_buffer_with_data(x_bf16.as_ptr().cast(), (x_bf16.len() * 2) as u64, metal::MTLResourceOptions::StorageModeShared),
        &[1, length, channels],
        DType::BF16,
    );
    let w_tensor = Tensor::new(
        dev.new_buffer_with_data(w_bf16.as_ptr().cast(), (w_bf16.len() * 2) as u64, metal::MTLResourceOptions::StorageModeShared),
        &[channels, taps, 1],
        DType::BF16,
    );
    let length_scalar = Tensor::new(
        dev.new_buffer_with_data(&[length as i32] as *const i32 as *const _, 4, metal::MTLResourceOptions::StorageModeShared),
        &[],
        DType::I32,
    );
    let taps_scalar = Tensor::new(
        dev.new_buffer_with_data(&[taps as i32] as *const i32 as *const _, 4, metal::MTLResourceOptions::StorageModeShared),
        &[],
        DType::I32,
    );
    let out = Tensor::allocate(dev, &[1, length, channels], DType::BF16).unwrap();

    let mut spec = KernelSpec::new("causal_depthwise_conv", CONV.to_string());
    spec.inputs = vec![
        "x".to_string(),
        "weight".to_string(),
        "length".to_string(),
        "kernel_size".to_string(),
    ];
    spec.output_shapes = vec![metal_kernels::OutputSpec {
        name: "out".to_string(),
        shape: vec![1, length, channels],
        dtype: DType::BF16,
    }];
    spec.templates = vec![
        ("InT", TemplateArg::DType(DType::BF16)),
        ("C", TemplateArg::Int(channels as i32)),
    ];

    let inputs = [x_tensor, w_tensor, length_scalar, taps_scalar];
    let time = 1usize << length.ilog2().min(5);
    let mut stream = launcher.device().stream();
    launcher
        .launch(
            &mut stream,
            &spec,
            &inputs,
            std::slice::from_ref(&out),
            [channels, length, 1],
            [1024 / time, time, 1],
        )
        .expect("compile and encode");
    stream.run();

    let out_ptr = out.buffer.contents() as *const u16;
    let out_bits: Vec<u16> = unsafe { std::slice::from_raw_parts(out_ptr, length * channels) }.to_vec();

    let mut mismatches = 0;
    let mut max_abs = 0f32;
    for t in 0..length {
        for c in 0..channels {
            let mut acc = 0.0f32;
            for i in 0..taps {
                let row = t as isize + i as isize - (taps as isize - 1);
                if row >= 0 {
                    let xv = bf16_bits_to_f32(x_bf16[row as usize * channels + c]);
                    let wv = bf16_bits_to_f32(w_bf16[c * taps + i]);
                    acc += xv * wv;
                }
            }
            let expected = f32_to_bf16_bits(acc);
            let got = out_bits[t * channels + c];
            if expected != got {
                mismatches += 1;
                let d = (bf16_bits_to_f32(expected) - bf16_bits_to_f32(got)).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
        }
    }

    assert_eq!(mismatches, 0, "{mismatches} mismatches, max abs diff {max_abs}");
}
