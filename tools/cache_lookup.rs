//! Built only for bench_native.py --case cache. The reference launcher
//! comes from the pinned Git revision. Both sides share today's wrapper,
//! Metal device, kernel specs and input tensors.
use metalinfer::{specs, wrapper, DType, Error, KernelSpec, Launcher, Result, Tensor};
use serde_json::json;
use std::time::{Duration, Instant};

mod device {
    pub use metalinfer::{Device, Stream};
}
mod tensor {
    pub use metalinfer::Tensor;
}
#[allow(dead_code)]
mod baseline;

struct Projection {
    spec: KernelSpec,
    inputs: Vec<Tensor>,
    outputs: [Tensor; 1],
    grid: [usize; 3],
    group: [usize; 3],
}

fn projection(device: &metal::Device, stage: specs::MoeStage) -> Projection {
    use DType::{BF16, F32, U32, U8};
    let swiglu = stage == specs::MoeStage::SwiGLU;
    let (k, n) = if swiglu { (2048, 512) } else { (512, 2048) };
    let (spec, grid, group) = specs::block_fp8_moe(stage, 8, 8, k, n, specs::MoeRouting::Direct);
    let filled = |shape: &[usize], dtype, byte| {
        let t = Tensor::allocate(device, shape, dtype).unwrap();
        // The new shared buffer is not in flight. Every element is initialized.
        unsafe {
            t.buffer
                .contents()
                .cast::<u8>()
                .write_bytes(byte, t.elements() * t.dtype.size());
        }
        t
    };
    let ids = filled(&[8, 8], U32, 0);
    for i in 0..64 {
        unsafe {
            *ids.buffer.contents().cast::<u32>().add(i) = (i % 8) as u32;
        }
    }
    let mut inputs = vec![filled(&[if swiglu { 8 } else { 64 }, k], BF16, 0x3a), ids];
    for _ in 0..if swiglu { 2 } else { 1 } {
        inputs.push(filled(&[8, n, k], U8, 0x38));
        inputs.push(filled(&[8, n / 128, k / 128], F32, 0x3d));
    }
    let outputs = [filled(&spec.output_shapes[0].shape, BF16, 0)];
    Projection {
        spec,
        inputs,
        outputs,
        grid,
        group,
    }
}

fn output(p: &Projection) -> Vec<u16> {
    let y = &p.outputs[0];
    // The command buffer has completed and y is a contiguous shared BF16 tensor.
    unsafe { std::slice::from_raw_parts(y.buffer.contents().cast::<u16>(), y.elements()).to_vec() }
}

fn time(mut lookup: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..1024 {
        lookup();
    }
    start.elapsed().as_secs_f64() * 1e6
}

fn main() {
    let current = Launcher::system_default().unwrap();
    let device = current.device();
    let old = baseline::Launcher::new(device.clone());
    let projections = [specs::MoeStage::SwiGLU, specs::MoeStage::Down]
        .map(|stage| projection(device.device(), stage));
    // Exercise the hit path on both sides, including real Metal dispatches,
    // before timing only compile calls on the two already resident pipelines.
    for p in &projections {
        macro_rules! run {
            ($lib:ident) => {{
                let mut stream = device.stream();
                $lib.compile(&p.spec, &p.inputs, &p.outputs).unwrap();
                let hit = $lib.compile(&p.spec, &p.inputs, &p.outputs).unwrap();
                $lib.encode(&mut stream, &hit, &p.inputs, &p.outputs, p.grid, p.group)
                    .unwrap();
                stream.run().expect("projection failed");
                output(p)
            }};
        }
        let expected = run!(old);
        assert!(expected.iter().all(|&v| v != 0 && v & 0x7f80 != 0x7f80));
        let y = &p.outputs[0];
        unsafe {
            y.buffer
                .contents()
                .cast::<u16>()
                .write_bytes(0, y.elements());
        }
        assert_eq!(expected, run!(current));
    }
    macro_rules! measure {
        ($lib:ident) => {
            time(|| {
                for p in &projections {
                    std::hint::black_box($lib.compile(&p.spec, &p.inputs, &p.outputs).unwrap());
                }
            })
        };
    }
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(600) {
        measure!(current);
        measure!(old);
    }
    let mut arms = [Vec::new(), Vec::new()];
    for i in 0..40 {
        for j in [i % 2, 1 - i % 2] {
            let us = if j == 0 {
                measure!(current)
            } else {
                measure!(old)
            };
            arms[j].push(json!({"cache":us}));
        }
    }
    println!(
        "{}",
        json!({
            "device":device.device().name(),"architecture":device.architecture().name,
            "blocks":40,"inner_repeats":1, "arms":arms,
            "shape":{"lookups":2048,"rows":8,"top_k":8,"width":2048,"hidden":512}
        })
    );
}
