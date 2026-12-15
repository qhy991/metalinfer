use metalinfer::{wrapper, KernelSpec, Launcher, Tensor};

pub fn check_mpp(launcher: &Launcher, spec: &KernelSpec, inputs: &[Tensor], outputs: &[Tensor]) {
    let device = launcher.device().device();
    if device.supports_family(metal::MTLGPUFamily::Metal4) {
        launcher
            .compile(spec, inputs, outputs)
            .unwrap_or_else(|error| panic!("compile {} pipeline: {error:?}", spec.name));
        return;
    }

    let built = wrapper::build(spec, inputs, outputs).expect("build MPP source");
    let library = device
        .new_library_with_source(&built.source, &metal::CompileOptions::new())
        .unwrap_or_else(|error| panic!("compile {} library: {error}", spec.name));
    library
        .get_function(&built.entry, None)
        .unwrap_or_else(|error| panic!("resolve {}: {error}", built.entry));
    println!(
        "{}: {} lacks Metal 4; verified MSL and entry only",
        spec.name,
        device.name()
    );
}
