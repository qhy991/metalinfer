//! Compiles kernels, caches libraries, and encodes launches.

use crate::device::{Device, Stream};
use crate::wrapper::{self, Binding};
use crate::{DType, Error, KernelSpec, Result, TemplateArg};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

pub use crate::tensor::Tensor;

/// A compiled kernel, ready to dispatch.
pub struct Launch {
    compiled: Arc<Compiled>,
    init_value: Option<f32>,
}

/// A validated dispatch borrowing fixed tensor bindings. The tensor handles,
/// shapes and strides stay fixed, while their buffer contents may change
/// between uses. Submit it with [`ComputeBatch::encode_bound`].
pub struct BoundLaunch<'a> {
    launch: &'a Launch,
    inputs: &'a [Tensor],
    outputs: &'a [Tensor],
    grid: [usize; 3],
    group: [usize; 3],
    buffers: Box<[Option<&'a metal::BufferRef>]>,
}

const ZERO_OFFSETS: [u64; 32] = [0; 32];

impl Launch {
    /// Prepare a repeated dispatch without copying weights or allocating
    /// buffers. Borrowing the tensors prevents stale shape or dtype metadata.
    pub fn bind<'a>(
        &'a self,
        inputs: &'a [Tensor],
        outputs: &'a [Tensor],
        grid: [usize; 3],
        group: [usize; 3],
    ) -> Result<BoundLaunch<'a>> {
        self.compiled.validate(inputs, outputs, grid, group)?;
        // Keep the wrapper's exact order. Metadata needs set_bytes, so
        // those dispatches retain the indexed binding path.
        let bindings = &self.compiled.bindings;
        let buffers = if bindings.len() <= ZERO_OFFSETS.len()
            && bindings.len() == inputs.len() + outputs.len()
        {
            bindings
                .iter()
                .map(|b| match *b {
                    Binding::InputData(i) => Some(inputs[i].buffer.as_ref()),
                    Binding::OutputData(i) => Some(outputs[i].buffer.as_ref()),
                    _ => unreachable!("metadata adds bindings"),
                })
                .collect()
        } else {
            Box::default()
        };
        Ok(BoundLaunch {
            launch: self,
            inputs,
            outputs,
            grid,
            group,
            buffers,
        })
    }
}

struct Compiled {
    entry: String,
    bindings: Vec<Binding>,
    pipeline: metal::ComputePipelineState,
    max_threads: usize,
    inputs: Box<[(DType, bool)]>,
    outputs: Box<[DType]>,
}

// Only hash the short specialization. Kernel bodies and headers can span
// many kilobytes, and the same template often runs once per layer. The
// bucket still compares the full source and binding signature on every hit.
#[derive(PartialEq, Eq, Hash)]
struct Specialization<'a> {
    name: Cow<'a, str>,
    templates: Cow<'a, [(&'static str, TemplateArg)]>,
    atomic_outputs: bool,
}

impl<'a> Specialization<'a> {
    fn new(spec: &'a KernelSpec) -> Self {
        Self {
            name: Cow::Borrowed(&spec.name),
            templates: Cow::Borrowed(&spec.templates),
            atomic_outputs: spec.atomic_outputs,
        }
    }

    fn into_owned(self) -> Specialization<'static> {
        Specialization {
            name: Cow::Owned(self.name.into_owned()),
            templates: Cow::Owned(self.templates.into_owned()),
            atomic_outputs: self.atomic_outputs,
        }
    }
}

struct PipelineEntry {
    source: Box<str>,
    header: Box<str>,
    input_names: Box<[String]>,
    output_names: Box<[String]>,
    compiled: Arc<Compiled>,
}

impl PipelineEntry {
    // Match wrapper::build. A scalar changes a pointer to a reference,
    // while dimensions, strides and output initialization stay dynamic.
    fn matches(&self, spec: &KernelSpec, inputs: &[Tensor]) -> bool {
        self.compiled.inputs.len() == inputs.len()
            && self.compiled.outputs.len() == spec.output_shapes.len()
            && self.input_names.as_ref() == spec.inputs
            && self
                .compiled
                .inputs
                .iter()
                .copied()
                .eq(inputs.iter().map(|t| (t.dtype, t.shape.is_empty())))
            && self
                .output_names
                .iter()
                .zip(self.compiled.outputs.iter())
                .eq(spec.output_shapes.iter().map(|o| (&o.name, &o.dtype)))
            && self.source.as_ref() == spec.source
            && self.header.as_ref() == spec.header
    }
}

/// Owns the device and the compiled library cache.
///
/// One `Launcher` per device. Compilation happens on the first launch of a
/// kernel spec. Later launches reuse the cached pipeline.
pub struct Launcher {
    device: Device,
    cache: RefCell<HashMap<Specialization<'static>, Vec<PipelineEntry>>>,
    trace_bindings: bool,
}

impl Launcher {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            cache: RefCell::new(HashMap::new()),
            trace_bindings: std::env::var_os("METALINFER_TRACE_BINDING").is_some(),
        }
    }

    /// The default system device and launcher.
    pub fn system_default() -> Result<Self> {
        Ok(Self::new(Device::system_default()?))
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Compile `spec` and return a dispatchable kernel.
    pub fn compile(
        &self,
        spec: &KernelSpec,
        inputs: &[Tensor],
        outputs: &[Tensor],
    ) -> Result<Launch> {
        let key = Specialization::new(spec);
        if let Some(hit) = self
            .cache
            .borrow()
            .get(&key)
            .and_then(|bucket| bucket.iter().find(|p| p.matches(spec, inputs)))
        {
            hit.compiled.check_bindings(inputs, outputs)?;
            return Ok(Launch {
                compiled: Arc::clone(&hit.compiled),
                init_value: spec.init_value,
            });
        }
        let built = wrapper::build(spec, inputs, outputs)?;
        let pipeline = self.compile_source(&built.source, &built.entry, &spec.name)?;
        let compiled = Arc::new(Compiled {
            entry: built.entry,
            bindings: built.bindings,
            max_threads: pipeline.max_total_threads_per_threadgroup() as usize,
            pipeline,
            inputs: inputs
                .iter()
                .map(|t| (t.dtype, t.shape.is_empty()))
                .collect(),
            outputs: spec
                .output_shapes
                .iter()
                .map(|output| output.dtype)
                .collect(),
        });
        compiled.check_bindings(inputs, outputs)?;
        self.cache
            .borrow_mut()
            .entry(key.into_owned())
            .or_default()
            .push(PipelineEntry {
                source: spec.source.as_str().into(),
                header: spec.header.as_str().into(),
                input_names: spec.inputs.clone().into_boxed_slice(),
                output_names: spec.output_shapes.iter().map(|o| o.name.clone()).collect(),
                compiled: Arc::clone(&compiled),
            });
        Ok(Launch {
            compiled,
            init_value: spec.init_value,
        })
    }

    fn compile_source(
        &self,
        source: &str,
        entry: &str,
        name: &str,
    ) -> Result<metal::ComputePipelineState> {
        if std::env::var_os("METALINFER_DUMP_SOURCE").is_some() {
            eprintln!("=== entry: {entry} ===\n{source}");
        }
        let options = metal::CompileOptions::new();
        let library = self
            .device
            .device()
            .new_library_with_source(source, &options)
            .map_err(|e| Error::Compile {
                name: name.to_string(),
                message: format!("{}", e),
            })?;
        let function = match library.get_function(entry, None) {
            Ok(f) => f,
            Err(e) => {
                return Err(Error::Compile {
                    name: name.to_string(),
                    message: format!("entry point `{entry}` not found: {e}"),
                })
            }
        };
        Ok(self
            .device
            .device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| Error::Compile {
                name: name.to_string(),
                message: format!("{}", e),
            })?)
    }

    /// Start a serial sequence of dispatches on a stream. Drop the batch to
    /// finish encoding before calling `stream.run()` or `stream.commit()`.
    pub fn batch<'a>(&'a self, stream: &'a mut Stream) -> ComputeBatch<'a> {
        ComputeBatch {
            launcher: self,
            stream,
            encoder: None,
        }
    }

    /// Encode a launch of `launch` into `stream`.
    pub fn encode(
        &self,
        stream: &mut Stream,
        launch: &Launch,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        threadgroup: [usize; 3],
    ) -> Result<()> {
        launch
            .compiled
            .validate(inputs, outputs, grid, threadgroup)?;
        if let Some(init) = launch.init_value {
            self.initialize_outputs(stream, outputs, init)?;
        }
        let encoder = stream.command_buffer().new_compute_command_encoder();
        self.dispatch(
            encoder,
            &launch.compiled,
            inputs,
            outputs,
            grid,
            threadgroup,
        );
        encoder.end_encoding();
        Ok(())
    }

    fn initialize_outputs(&self, stream: &Stream, outputs: &[Tensor], init: f32) -> Result<()> {
        // A nonzero CPU write to an output could be overwritten by an earlier
        // launch in this same command buffer. Stage it as an ordered GPU copy.
        let mut staging = Vec::new();
        for out in outputs {
            let size = out
                .shape
                .iter()
                .try_fold(out.dtype.size(), |n, &dim| n.checked_mul(dim));
            if !matches!(size, Some(n) if n as u64 <= out.buffer.length()) {
                return Err(Error::BufferTooSmall {
                    name: "init_value".to_owned(),
                });
            }
            if init != 0.0 {
                let src = Tensor::allocate(self.device.device(), &out.shape, out.dtype)?;
                fill_shared_output(&src, init)?;
                staging.push(src);
            }
        }
        let blit = stream.command_buffer().new_blit_command_encoder();
        for (i, out) in outputs.iter().enumerate() {
            let bytes = (out.elements() * out.dtype.size()) as u64;
            if bytes == 0 {
                continue;
            }
            if init == 0.0 {
                blit.fill_buffer(&out.buffer, metal::NSRange::new(0, bytes), 0);
            } else {
                blit.copy_from_buffer(&staging[i].buffer, 0, &out.buffer, 0, bytes);
            }
        }
        blit.end_encoding();
        Ok(())
    }

    fn dispatch(
        &self,
        encoder: &metal::ComputeCommandEncoderRef,
        compiled: &Compiled,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        tg: [usize; 3],
    ) {
        encoder.set_compute_pipeline_state(&compiled.pipeline);

        let trace = self.trace_bindings;
        if trace {
            eprintln!(
                "encode: bindings={} inputs={} outputs={}",
                compiled.bindings.len(),
                inputs.len(),
                outputs.len()
            );
        }
        for (i, &binding) in compiled.bindings.iter().enumerate() {
            match binding {
                Binding::InputData(idx) | Binding::OutputData(idx) => {
                    let tensor = if matches!(binding, Binding::InputData(_)) {
                        &inputs[idx]
                    } else {
                        &outputs[idx]
                    };
                    if trace {
                        let ptr = metal::foreign_types::ForeignType::as_ptr(&tensor.buffer);
                        eprintln!("iter={i} binding={binding:?} buf_idx={i} ptr={ptr:?}");
                    }
                    encoder.set_buffer(i as u64, Some(&tensor.buffer), 0);
                }
                Binding::InputShape(idx) => {
                    let tensor = &inputs[idx];
                    let mut local = [0i32; 8];
                    let mut heap;
                    let shape_i32 = if tensor.rank() <= local.len() {
                        &mut local[..tensor.rank()]
                    } else {
                        heap = vec![0i32; tensor.rank()];
                        heap.as_mut_slice()
                    };
                    for (dst, &dim) in shape_i32.iter_mut().zip(&tensor.shape) {
                        *dst = dim as i32;
                    }
                    encoder.set_bytes(
                        i as u64,
                        std::mem::size_of_val(shape_i32) as u64,
                        shape_i32.as_ptr().cast::<c_void>(),
                    );
                }
                Binding::InputStrides(idx) => {
                    let tensor = &inputs[idx];
                    encoder.set_bytes(
                        i as u64,
                        (tensor.strides.len() * std::mem::size_of::<i64>()) as u64,
                        tensor.strides.as_ptr().cast::<c_void>(),
                    );
                }
                Binding::InputNdim(idx) => {
                    let tensor = &inputs[idx];
                    let ndim = tensor.rank() as i32;
                    encoder.set_bytes(
                        i as u64,
                        std::mem::size_of::<i32>() as u64,
                        &ndim as *const i32 as *const c_void,
                    );
                }
            }
        }

        dispatch_threads(encoder, grid, tg);
    }

    /// Compile and encode in one call.
    pub fn launch(
        &self,
        stream: &mut Stream,
        spec: &KernelSpec,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        threadgroup: [usize; 3],
    ) -> Result<()> {
        let launch = self.compile(spec, inputs, outputs)?;
        self.encode(stream, &launch, inputs, outputs, grid, threadgroup)
    }
}

fn dispatch_threads(encoder: &metal::ComputeCommandEncoderRef, grid: [usize; 3], tg: [usize; 3]) {
    let group = metal::MTLSize::new(
        tg[0].min(grid[0]) as u64,
        tg[1].min(grid[1]) as u64,
        tg[2].min(grid[2]) as u64,
    );
    let size = metal::MTLSize::new(grid[0] as u64, grid[1] as u64, grid[2] as u64);
    encoder.dispatch_threads(size, group);
}

/// A serial Metal compute encoder shared by successive launches. A required
/// initialization blit ends the current encoder and the next launch opens a
/// new one. The exclusive borrow keeps other encoders off this stream.
pub struct ComputeBatch<'a> {
    launcher: &'a Launcher,
    stream: &'a mut Stream,
    encoder: Option<metal::ComputeCommandEncoder>,
}

impl ComputeBatch<'_> {
    fn close(&mut self) {
        if let Some(encoder) = self.encoder.take() {
            encoder.end_encoding();
        }
    }

    /// Encode a previously compiled launch. All tensor bindings are refreshed.
    pub fn encode(
        &mut self,
        launch: &Launch,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        threadgroup: [usize; 3],
    ) -> Result<()> {
        launch
            .compiled
            .validate(inputs, outputs, grid, threadgroup)?;
        if let Some(init) = launch.init_value {
            self.close();
            self.launcher
                .initialize_outputs(self.stream, outputs, init)?;
        }
        self.launcher.dispatch(
            self.encoder(),
            &launch.compiled,
            inputs,
            outputs,
            grid,
            threadgroup,
        );
        Ok(())
    }

    fn encoder(&mut self) -> &metal::ComputeCommandEncoderRef {
        self.encoder.get_or_insert_with(|| {
            self.stream
                .command_buffer()
                .new_compute_command_encoder()
                .to_owned()
        })
    }

    /// Encode a validated dispatch. Fixed buffer lists use one Metal call.
    /// Metadata, tracing and ordered initialization use the normal encoder.
    pub fn encode_bound(&mut self, bound: &BoundLaunch<'_>) -> Result<()> {
        if bound.buffers.is_empty()
            || self.launcher.trace_bindings
            || bound.launch.init_value.is_some()
        {
            return self.encode(
                bound.launch,
                bound.inputs,
                bound.outputs,
                bound.grid,
                bound.group,
            );
        }
        let encoder = self.encoder();
        encoder.set_compute_pipeline_state(&bound.launch.compiled.pipeline);
        encoder.set_buffers(0, &bound.buffers, &ZERO_OFFSETS[..bound.buffers.len()]);
        dispatch_threads(encoder, bound.grid, bound.group);
        Ok(())
    }

    /// Resolve a kernel through the launcher's cache and append it to the batch.
    pub fn launch(
        &mut self,
        spec: &KernelSpec,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        threadgroup: [usize; 3],
    ) -> Result<()> {
        let launch = self.launcher.compile(spec, inputs, outputs)?;
        self.encode(&launch, inputs, outputs, grid, threadgroup)
    }
}

impl Drop for ComputeBatch<'_> {
    fn drop(&mut self) {
        self.close();
    }
}

impl Compiled {
    fn validate(
        &self,
        inputs: &[Tensor],
        outputs: &[Tensor],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        self.check_bindings(inputs, outputs)?;
        let threads = tg.into_iter().try_fold(1usize, usize::checked_mul);
        if grid.contains(&0) || !matches!(threads, Some(n) if (1..=self.max_threads).contains(&n)) {
            return Err(Error::Compile {
                name: self.entry.clone(),
                message: format!(
                    "invalid grid {grid:?} or threadgroup {tg:?} (maxTotalThreadsPerThreadgroup {})",
                    self.max_threads
                ),
            });
        }

        Ok(())
    }

    fn check_bindings(&self, inputs: &[Tensor], outputs: &[Tensor]) -> Result<()> {
        if inputs.len() != self.inputs.len() || outputs.len() != self.outputs.len() {
            return Err(Error::MissingArgument {
                name: format!(
                    "`{}` expects {} inputs and {} outputs, got {} and {}",
                    self.entry,
                    self.inputs.len(),
                    self.outputs.len(),
                    inputs.len(),
                    outputs.len()
                ),
            });
        }
        for (i, (tensor, &(dtype, scalar))) in inputs.iter().zip(&self.inputs).enumerate() {
            if tensor.dtype != dtype || tensor.shape.is_empty() != scalar {
                return Err(Error::Compile {
                    name: self.entry.clone(),
                    message: format!(
                        "input {i} must match compiled dtype {dtype:?} and scalar={scalar}"
                    ),
                });
            }
        }
        for (i, (tensor, &dtype)) in outputs.iter().zip(&self.outputs).enumerate() {
            if tensor.dtype != dtype {
                return Err(Error::DTypeMismatch {
                    name: format!("{} output {i}", self.entry),
                    expected: crate::error::DTypeName(dtype.msl_name()),
                    actual: crate::error::DTypeName(tensor.dtype.msl_name()),
                });
            }
        }
        Ok(())
    }
}

fn fill_shared_output(out: &Tensor, value: f32) -> Result<()> {
    let n = out.elements();
    if n == 0 {
        return Ok(());
    }
    let ptr = out.buffer.contents();
    if ptr.is_null() {
        return Err(Error::Compile {
            name: "init_value".to_string(),
            message: "non-zero init_value requires StorageModeShared output buffer".to_string(),
        });
    }
    match out.dtype {
        crate::DType::F32 => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<f32>(), n) };
            slice.fill(value);
        }
        crate::DType::I32 => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<i32>(), n) };
            slice.fill(value as i32);
        }
        crate::DType::U32 => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u32>(), n) };
            slice.fill(value as u32);
        }
        crate::DType::U8 => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), n) };
            slice.fill(value as u8);
        }
        crate::DType::I8 => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<i8>(), n) };
            slice.fill(value as i8);
        }
        crate::DType::Bool => {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), n) };
            slice.fill(if value != 0.0 { 1 } else { 0 });
        }
        crate::DType::BF16 => {
            let bits = value.to_bits();
            let mut b = bits >> 16;
            let rem = bits & 0xFFFF;
            if rem > 0x8000 || (rem == 0x8000 && (b & 1) == 1) {
                b += 1;
            }
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u16>(), n) };
            slice.fill(b as u16);
        }
        crate::DType::F16 => {
            return Err(Error::Compile {
                name: "init_value".to_string(),
                message: "non-zero init_value for F16 is not supported yet".to_string(),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::specs;

    #[test]
    fn compares_source_and_header_within_a_specialization() {
        let launcher = Launcher::system_default().unwrap();
        let dev = launcher.device().device();
        let inputs = [
            Tensor::allocate(dev, &[4], DType::I32).unwrap(),
            Tensor::allocate(dev, &[4], DType::I32).unwrap(),
        ];
        let outputs = [Tensor::allocate(dev, &[1], DType::I32).unwrap()];
        let mut spec = specs::accept_len(2);
        spec.source.push(' ');
        spec.header.push(' ');
        let lookup =
            |spec: &KernelSpec| launcher.compile(spec, &inputs, &outputs).unwrap().compiled;
        let first = lookup(&spec);
        spec.source.pop();
        spec.source.push('\n');
        let different_body = lookup(&spec);
        assert!(!Arc::ptr_eq(&first, &different_body));
        spec.header.pop();
        spec.header.push('\n');
        let different_header = lookup(&spec);
        assert!(!Arc::ptr_eq(&different_body, &different_header));
        spec.header.pop();
        spec.header.push(' ');
        assert!(Arc::ptr_eq(&different_body, &lookup(&spec)));
    }

    #[test]
    fn reuses_code_but_keeps_runtime_arguments_separate() {
        let launcher = Launcher::system_default().unwrap();
        let dev = launcher.device().device();
        let mut inputs = [
            Tensor::allocate(dev, &[4], DType::I32).unwrap(),
            Tensor::allocate(dev, &[4], DType::I32).unwrap(),
        ];
        let outputs = [Tensor::allocate(dev, &[1], DType::I32).unwrap()];
        let mut spec = specs::accept_len(2);
        let first = launcher.compile(&spec, &inputs, &outputs).unwrap();
        inputs[0].shape = vec![2];
        spec.init_value = Some(0.0);
        let second = launcher.compile(&spec, &inputs, &outputs).unwrap();
        assert!(Arc::ptr_eq(&first.compiled, &second.compiled));
        assert_eq!(first.init_value, None);
        assert_eq!(second.init_value, Some(0.0));
        assert!(launcher.compile(&spec, &inputs, &[]).is_err());

        let different_k = launcher
            .compile(&specs::accept_len(1), &inputs, &outputs)
            .unwrap();
        assert!(!Arc::ptr_eq(&first.compiled, &different_k.compiled));
        inputs[0].dtype = DType::U32;
        let different_type = launcher.compile(&spec, &inputs, &outputs).unwrap();
        assert!(!Arc::ptr_eq(&first.compiled, &different_type.compiled));

        let mut stream = launcher.device().stream();
        assert!(launcher
            .encode(&mut stream, &second, &[], &outputs, [1; 3], [1; 3])
            .is_err());
        for tg in [[0, 1, 1], [usize::MAX, 2, 1], [1025, 1, 1]] {
            assert!(launcher
                .encode(&mut stream, &different_type, &inputs, &outputs, [1; 3], tg)
                .is_err());
        }
        launcher
            .encode(
                &mut stream,
                &different_type,
                &inputs,
                &outputs,
                [1; 3],
                [1; 3],
            )
            .unwrap();
        assert!(stream.run().is_some());
    }
}
