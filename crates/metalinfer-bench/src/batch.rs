//! Raw samples for tools/bench_native.py, which owns locking, idle checks,
//! source binding, stability checks and publication.

use super::{make_inputs, read_u16, EPSILON, THREADGROUP, WIDTH};
use metal::objc::rc::autoreleasepool;
use metalinfer::{specs, DType, Launch, Launcher, Tensor};
use serde::Serialize;
use std::slice::from_ref;
use std::time::{Duration, Instant};

const STAGES: usize = 64;
const BLOCKS: usize = 40;
const REPEATS: usize = 12;
const GROUP: [usize; 3] = [THREADGROUP, 1, 1];

#[derive(Default, Serialize)]
struct Timings {
    encode: f64,
    wall: f64,
    gpu: f64,
}

pub fn run() -> Result<(), String> {
    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let inputs = make_inputs(&launcher);
    let allocate = || Tensor::allocate(dev, &[WIDTH], DType::BF16).map_err(|e| e.to_string());
    let sum = allocate()?;
    let state = allocate()?;
    let first = [inputs.x, inputs.delta.clone()];
    let next = [state.clone(), inputs.delta];
    let norm = [sum.clone(), inputs.weight];
    let add = launcher
        .compile(&specs::add_bf16(), &first, from_ref(&sum))
        .map_err(|e| e.to_string())?;
    let rms = launcher
        .compile(
            &specs::rmsnorm_bf16(EPSILON).map_err(|e| e.to_string())?,
            &norm,
            from_ref(&state),
        )
        .map_err(|e| e.to_string())?;

    // Both paths use the same tensors, dependency chain and compiled pipelines.
    // The first stage always starts from the original input.
    let chain = |encode: &mut dyn FnMut(
        &Launch,
        &[Tensor],
        &[Tensor],
        [usize; 3],
    ) -> metalinfer::Result<()>| {
        for i in 0..STAGES {
            let add_inputs = if i == 0 { &first } else { &next };
            encode(&add, add_inputs, from_ref(&sum), [WIDTH, 1, 1])?;
            encode(&rms, &norm, from_ref(&state), GROUP)?;
        }
        Ok::<(), metalinfer::Error>(())
    };
    let encode = |candidate, stream: &mut metalinfer::Stream| {
        if candidate {
            let mut batch = launcher.batch(stream);
            chain(&mut |k, inputs, outputs, grid| batch.encode(k, inputs, outputs, grid, GROUP))
        } else {
            chain(&mut |k, inputs, outputs, grid| {
                launcher.encode(stream, k, inputs, outputs, grid, GROUP)
            })
        }
    };
    let shape = serde_json::json!({"width": WIDTH, "stages": STAGES, "dtype": "BF16", "dispatches": STAGES * 2});
    measure(
        &launcher,
        shape,
        Duration::from_millis(500),
        encode,
        &[&sum, &state],
    )
}

pub fn bindings() -> Result<(), String> {
    use super::{bf16_bytes, upload_bf16, upload_f32};
    const HEADS: usize = 16;
    const CHANNELS: usize = HEADS * 128 * 3;
    const GRID: [usize; 3] = [512, 1, HEADS];
    const TG: [usize; 3] = [512, 1, 1];

    let launcher = Launcher::system_default().map_err(|e| e.to_string())?;
    let dev = launcher.device().device();
    let bf = |shape: &[usize], value| {
        upload_bf16(
            dev,
            &bf16_bytes(&vec![value; shape.iter().product()]),
            shape,
        )
    };
    let first = [
        bf(&[1, 1, CHANNELS], 0.125),
        bf(&[1, 1, HEADS, 128], 1.),
        bf(&[1, 1, HEADS], 0.25),
        bf(&[1, 1, HEADS], -0.25),
        bf(&[1, 3, CHANNELS], 0.),
        bf(&[CHANNELS, 4], 0.25),
        upload_f32(dev, &vec![0.125; HEADS * 128 * 128], &[1, HEADS, 128, 128]),
        bf(&[HEADS], 0.),
        bf(&[HEADS], 0.),
        bf(&[128], 1.),
        upload_f32(dev, &[1e-6], &[1]),
    ];
    let spec = specs::gdn_decode_step(HEADS, HEADS, DType::BF16);
    let allocate = || {
        spec.output_shapes
            .iter()
            .map(|s| Tensor::allocate(dev, &s.shape, s.dtype).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()
    };
    let outputs = [allocate()?, allocate()?];
    // First step always reads the immutable initial state. Later steps
    // alternate the two convolution histories and recurrent states.
    let next = |prev: &[Tensor]| {
        let mut inputs = first.clone();
        inputs[4] = prev[1].clone();
        inputs[6] = prev[2].clone();
        inputs
    };
    let steps = [
        (first.clone(), &outputs[0]),
        (next(&outputs[0]), &outputs[1]),
        (next(&outputs[1]), &outputs[0]),
    ];
    let kernel = launcher
        .compile(&spec, &first, &outputs[0])
        .map_err(|e| e.to_string())?;
    let bound = steps
        .iter()
        .map(|(src, dst)| kernel.bind(src, dst, GRID, TG))
        .collect::<metalinfer::Result<Vec<_>>>()
        .map_err(|e| e.to_string())?;
    let encode = |candidate, stream: &mut metalinfer::Stream| {
        let mut batch = launcher.batch(stream);
        for i in 0..STAGES {
            let index = if i == 0 { 0 } else { 2 - (i & 1) };
            if candidate {
                batch.encode_bound(&bound[index])?;
            } else {
                let (src, dst) = &steps[index];
                batch.encode(&kernel, src, dst, GRID, TG)?;
            }
        }
        Ok(())
    };
    let shape =
        serde_json::json!({"heads":HEADS,"width":128,"dispatches":STAGES,"inputs":11,"outputs":3});
    measure(
        &launcher,
        shape,
        Duration::from_millis(2500),
        encode,
        &outputs.iter().flatten().collect::<Vec<_>>(),
    )
}

fn measure(
    launcher: &Launcher,
    shape: serde_json::Value,
    warmup_time: Duration,
    encode: impl Fn(bool, &mut metalinfer::Stream) -> metalinfer::Result<()>,
    outputs: &[&Tensor],
) -> Result<(), String> {
    let submit = |candidate: bool| {
        autoreleasepool(|| {
            let start = Instant::now();
            let mut stream = launcher.device().stream();
            encode(candidate, &mut stream).map_err(|e| e.to_string())?;
            let encode = start.elapsed().as_secs_f64();
            let (begin, end) = stream.run().ok_or("command buffer did not complete")?;
            let wall = start.elapsed().as_secs_f64();
            if !begin.is_finite() || !end.is_finite() || begin <= 0.0 || end <= begin {
                return Err("invalid GPU timestamps".to_owned());
            }
            Ok(Timings {
                encode,
                wall,
                gpu: end - begin,
            })
        })
    };
    let snapshot = || {
        outputs
            .iter()
            .map(|t| read_u16(&t.buffer, t.elements() * t.dtype.size() / 2))
            .collect::<Vec<_>>()
    };
    submit(false)?;
    let reference = snapshot();
    // Make a missing candidate write visible even when both arms bind
    // the same scratch buffers. The reset is outside all timed samples.
    let reset = launcher.device().stream();
    let blit = reset.command_buffer().new_blit_command_encoder();
    for tensor in outputs {
        blit.fill_buffer(
            &tensor.buffer,
            metal::NSRange::new(0, tensor.buffer.length()),
            0xff,
        );
    }
    blit.end_encoding();
    reset.run().ok_or("output reset did not complete")?;
    submit(true)?;
    if reference != snapshot() {
        return Err("batched outputs differed".to_owned());
    }
    let warmup = Instant::now();
    let mut warmups = 0;
    while warmup.elapsed() < warmup_time {
        submit(false)?;
        submit(true)?;
        warmups += 1;
    }
    let mut arms = [Vec::with_capacity(BLOCKS), Vec::with_capacity(BLOCKS)];
    let scale = 1e6 / REPEATS as f64;
    for block in 0..BLOCKS {
        for arm in [block % 2, 1 - block % 2] {
            let mut t = Timings::default();
            for _ in 0..REPEATS {
                let sample = submit(arm == 0)?;
                t.encode += sample.encode * scale;
                t.gpu += sample.gpu * scale;
                t.wall += sample.wall * scale;
            }
            arms[arm].push(t);
        }
    }
    if reference != snapshot() {
        return Err("output changed during measurement".to_owned());
    }
    println!(
        "{}",
        serde_json::json!({
            "device": launcher.device().device().name(), "architecture": launcher.device().architecture().name,
            "shape": shape,
            "inner_repeats": REPEATS, "warmups_per_arm": warmups, "blocks": BLOCKS, "arms": arms,
        })
    );
    Ok(())
}
