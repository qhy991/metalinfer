//! Compiles kernels, caches libraries, and encodes launches.

use crate::device::{Device, Stream};
use crate::wrapper::{self, Binding, Built};
use crate::{Error, KernelSpec, Result};
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};

pub use crate::tensor::Tensor;

/// A compiled kernel, ready to dispatch.
pub struct Launch {
    built: Built,
    pipeline: metal::ComputePipelineState,
    init_value: Option<f32>,
}

/// Owns the device and the compiled library cache.
///
/// One `Launcher` per device. Compilation happens on the first launch of a
/// kernel spec. Later launches reuse the cached pipeline.
pub struct Launcher {
    device: Device,
    cache: RefCell<HashMap<String, metal::ComputePipelineState>>,
}

impl Launcher {
    pub fn new(device: Device) -> Self {
        Self {
            device,
            cache: RefCell::new(HashMap::new()),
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
    pub fn compile(&self, spec: &KernelSpec, inputs: &[Tensor], outputs: &[Tensor]) -> Result<Launch> {
        let built = wrapper::build(spec, inputs, outputs)?;
        let mut hasher = DefaultHasher::new();
        built.entry.hash(&mut hasher);
        built.source.hash(&mut hasher);
        let key = format!("{}:{}:{:016x}", spec.name, built.entry, hasher.finish());
        if let Some(pipeline) = self.cache.borrow().get(&key) {
            return Ok(Launch {
                built,
                pipeline: pipeline.clone(),
                init_value: spec.init_value,
            });
        }
        let pipeline = self.compile_source(&built.source, &built.entry, &spec.name)?;
        self.cache.borrow_mut().insert(key, pipeline.clone());
        Ok(Launch {
            built,
            pipeline,
            init_value: spec.init_value,
        })
    }

    fn compile_source(&self, source: &str, entry: &str, name: &str) -> Result<metal::ComputePipelineState> {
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
        Ok(self.device.device().new_compute_pipeline_state_with_function(&function).map_err(
            |e| Error::Compile {
                name: name.to_string(),
                message: format!("{}", e),
            },
        )?)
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
        if let Some(init) = launch.init_value {
            if init == 0.0 {
                let blit = stream.command_buffer().new_blit_command_encoder();
                for out in outputs {
                    let bytes = out.elements() * out.dtype.size();
                    if bytes > 0 {
                        blit.fill_buffer(&out.buffer, metal::NSRange::new(0, bytes as u64), 0);
                    }
                }
                blit.end_encoding();
            } else {
                for out in outputs {
                    fill_shared_output(out, init)?;
                }
            }
        }

        let encoder = stream.command_buffer().new_compute_command_encoder();
        encoder.set_compute_pipeline_state(&launch.pipeline);

        let mut buffer = 0usize;
        if std::env::var_os("METALINFER_TRACE_BINDING").is_some() {
            eprintln!(
                "encode: bindings={} inputs={} outputs={}",
                launch.built.bindings.len(),
                inputs.len(),
                outputs.len()
            );
        }
        for (i, &binding) in launch.built.bindings.iter().enumerate() {
            match binding {
                Binding::InputData(idx) => {
                    let tensor = &inputs[idx];
                    if std::env::var_os("METALINFER_TRACE_BINDING").is_some() {
                        let ptr = metal::foreign_types::ForeignType::as_ptr(&tensor.buffer);
                        eprintln!("iter={i} binding={binding:?} buf_idx={buffer} ptr={ptr:?}");
                    }
                    encoder.set_buffer(buffer as u64, Some(&tensor.buffer), 0);
                    buffer += 1;
                }
                Binding::InputShape(idx) => {
                    let tensor = &inputs[idx];
                    let shape_i32: Vec<i32> = tensor.shape.iter().map(|&d| d as i32).collect();
                    encoder.set_bytes(
                        buffer as u64,
                        (shape_i32.len() * std::mem::size_of::<i32>()) as u64,
                        shape_i32.as_ptr().cast::<c_void>(),
                    );
                    buffer += 1;
                }
                Binding::InputStrides(idx) => {
                    let tensor = &inputs[idx];
                    encoder.set_bytes(
                        buffer as u64,
                        (tensor.strides.len() * std::mem::size_of::<i64>()) as u64,
                        tensor.strides.as_ptr().cast::<c_void>(),
                    );
                    buffer += 1;
                }
                Binding::InputNdim(idx) => {
                    let tensor = &inputs[idx];
                    let ndim = tensor.rank() as i32;
                    encoder.set_bytes(
                        buffer as u64,
                        std::mem::size_of::<i32>() as u64,
                        &ndim as *const i32 as *const c_void,
                    );
                    buffer += 1;
                }
                Binding::OutputData(idx) => {
                    let tensor = &outputs[idx];
                    if std::env::var_os("METALINFER_TRACE_BINDING").is_some() {
                        let ptr = metal::foreign_types::ForeignType::as_ptr(&tensor.buffer);
                        eprintln!("iter={i} binding={binding:?} buf_idx={buffer} ptr={ptr:?}");
                    }
                    encoder.set_buffer(buffer as u64, Some(&tensor.buffer), 0);
                    buffer += 1;
                }
            }
        }

        let tg = threadgroup;
        let max = launch.pipeline.max_total_threads_per_threadgroup() as usize;
        if tg[0] * tg[1] * tg[2] > max {
            return Err(Error::Compile {
                name: launch.built.entry.clone(),
                message: format!(
                    "threadgroup {} exceeds maxTotalThreadsPerThreadgroup {}",
                    tg[0] * tg[1] * tg[2],
                    max
                ),
            });
        }

        let group_dims = metal::MTLSize::new(
            tg[0].min(grid[0]) as u64,
            tg[1].min(grid[1]) as u64,
            tg[2].min(grid[2]) as u64,
        );
        let grid_dims = metal::MTLSize::new(grid[0] as u64, grid[1] as u64, grid[2] as u64);
        encoder.dispatch_threads(grid_dims, group_dims);
        encoder.end_encoding();
        Ok(())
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
