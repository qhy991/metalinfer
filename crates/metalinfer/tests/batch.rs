//! Code reuse and ordering across serial compute passes and initialization blits.
use metalinfer::{shapes::PACKED_RMS_WIDTH as WIDTH, specs, DType, Launcher, Tensor};
use std::slice::from_ref;

fn filled(launcher: &Launcher, value: f32) -> Tensor {
    filled_shape(launcher, value, &[WIDTH])
}

fn filled_shape(launcher: &Launcher, value: f32, shape: &[usize]) -> Tensor {
    let bits = vec![(value.to_bits() >> 16) as u16; shape.iter().product()];
    let buf = launcher.device().device().new_buffer_with_data(
        bits.as_ptr().cast(),
        (bits.len() * 2) as u64,
        metal::MTLResourceOptions::StorageModeShared,
    );
    Tensor::new(buf, shape, DType::BF16)
}

fn verify(tensor: &Tensor, first: f32, rest: f32) {
    let values = unsafe {
        std::slice::from_raw_parts(tensor.buffer.contents().cast::<u16>(), tensor.elements())
    };
    assert_eq!(values[0], (first.to_bits() >> 16) as u16);
    assert!(values[1..]
        .iter()
        .all(|&v| v == (rest.to_bits() >> 16) as u16));
}

#[test]
fn repeated_bindings_observe_writes_and_initialization() {
    let launcher = Launcher::system_default().unwrap();
    let source = [filled(&launcher, 1.), filled(&launcher, 2.)];
    let sum = filled(&launcher, 0.);
    let dst = filled(&launcher, 0.);
    let inputs = [sum.clone(), source[1].clone()];
    let spec = specs::add_bf16();
    let add = launcher.compile(&spec, &source, from_ref(&sum)).unwrap();
    let grid = [WIDTH, 1, 1];
    let group = [256, 1, 1];
    assert!(add.bind(&source[..1], from_ref(&sum), grid, group).is_err());
    assert!(add.bind(&source, from_ref(&sum), [0; 3], group).is_err());
    let first = add.bind(&source, from_ref(&sum), grid, group).unwrap();
    let second = add.bind(&inputs, from_ref(&dst), grid, group).unwrap();
    let init = launcher
        .compile(&spec.with_init_value(5.), &source, from_ref(&sum))
        .unwrap();
    let clear = init.bind(&source, from_ref(&sum), [1; 3], group).unwrap();
    for partial in [false, true, false] {
        let mut stream = launcher.device().stream();
        {
            let mut batch = launcher.batch(&mut stream);
            batch.encode_bound(&first).unwrap();
            if partial {
                batch.encode_bound(&clear).unwrap();
            }
            batch.encode_bound(&second).unwrap();
        }
        stream.run().expect("completion");
        verify(&dst, 5., if partial { 7. } else { 5. });
    }
}

#[test]
fn bound_expert_preserves_shape_and_output_indices() {
    let launcher = Launcher::system_default().unwrap();
    let device = launcher.device().device();
    let (spec, grid, group) = specs::bf16_moe(
        specs::MoeStage::Down,
        1,
        1,
        128,
        128,
        specs::MoeRouting::Direct,
    );
    let inputs = [
        filled_shape(&launcher, 1., &[1, 128]),
        Tensor::allocate(device, &[1, 1], DType::U32).unwrap(),
        filled_shape(&launcher, 2., &[1, 128, 128]),
    ];
    let dst = filled_shape(&launcher, 0., &[1, 1, 1, 128]);
    let kernel = launcher.compile(&spec, &inputs, from_ref(&dst)).unwrap();
    let bound = kernel.bind(&inputs, from_ref(&dst), grid, group).unwrap();
    let mut stream = launcher.device().stream();
    launcher.batch(&mut stream).encode_bound(&bound).unwrap();
    stream.run().expect("completion");
    verify(&dst, 256., 256.);
}

#[test]
fn serial_dependencies_and_initialization_are_ordered() {
    let launcher = Launcher::system_default().unwrap();
    let source = [filled(&launcher, 1.), filled(&launcher, 2.)];
    let a = filled(&launcher, -1.);
    let b = filled(&launcher, -1.);
    let result = filled(&launcher, -1.);
    let inputs = [a.clone(), source[1].clone()];
    let spec = specs::add_bf16();
    let launch = launcher.compile(&spec, &source, from_ref(&a)).unwrap();
    let mut stream = launcher.device().stream();
    let grid = [WIDTH, 1, 1];
    let group = [256, 1, 1];
    {
        let mut batch = launcher.batch(&mut stream);
        batch
            .encode(&launch, &source, from_ref(&a), grid, group)
            .unwrap();
        batch
            .encode(&launch, &inputs, from_ref(&result), grid, group)
            .unwrap();
        batch
            .launch(&spec, &inputs, from_ref(&b), grid, group)
            .unwrap();
        // Initialize after the earlier writes. Only element zero is overwritten
        // by each partial dispatch, exposing misordered or missing blits.
        for (dst, value) in [(&a, 0.), (&b, 7.)] {
            let init = specs::add_bf16().with_init_value(value);
            batch
                .launch(&init, &source, from_ref(dst), [1; 3], [1; 3])
                .unwrap();
        }
    }
    let check = filled(&launcher, 0.);
    launcher
        .encode(
            &mut stream,
            &launch,
            &[a.clone(), b.clone()],
            from_ref(&check),
            grid,
            group,
        )
        .unwrap();
    stream.run().expect("completion");
    verify(&result, 5., 5.);
    verify(&a, 3., 0.);
    verify(&b, 3., 7.);
    verify(&check, 6., 7.);
}

#[test]
fn failed_dispatch_leaves_batch_usable() {
    let launcher = Launcher::system_default().unwrap();
    let mut inputs = [filled(&launcher, 2.), filled(&launcher, 4.)];
    let mut out = filled(&launcher, 0.);
    let spec = specs::add_bf16();
    let launch = launcher.compile(&spec, &inputs, from_ref(&out)).unwrap();
    let mut stream = launcher.device().stream();
    let grid = [WIDTH, 1, 1];
    let group = [256, 1, 1];
    {
        let mut batch = launcher.batch(&mut stream);
        batch
            .encode(&launch, &inputs, from_ref(&out), grid, group)
            .unwrap();
        inputs[0].dtype = DType::F16;
        assert!(batch
            .encode(&launch, &inputs, from_ref(&out), grid, group)
            .is_err());
        inputs[0].dtype = DType::BF16;
        inputs[0].shape.clear();
        assert!(batch
            .encode(&launch, &inputs, from_ref(&out), grid, group)
            .is_err());
        inputs[0].shape.push(WIDTH);
        out.dtype = DType::I32;
        assert!(batch
            .launch(&spec, &inputs, from_ref(&out), grid, group)
            .is_err());
        out.dtype = DType::BF16;
        batch
            .encode(&launch, &inputs, from_ref(&out), grid, group)
            .unwrap();
    }
    stream.run().expect("completion");
    verify(&out, 6., 6.);
}
