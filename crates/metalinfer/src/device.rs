use crate::{Error, Result};
use objc::{msg_send, sel, sel_impl};
use std::sync::{Arc, OnceLock};

/// A Metal device, its default command queue, and the architecture string.
///
/// The architecture string is what Apple reports for the GPU family, for
/// example `applegpu_g16g`. A kernel gates its enablement on this string.
/// An empty string means the kernel must not assume a qualified
/// architecture.
#[derive(Clone, Debug)]
pub struct Device {
    device: Arc<metal::Device>,
    queue: Arc<metal::CommandQueue>,
    architecture: Architecture,
}

/// The GPU family string plus the raw report from Metal.
#[derive(Clone, Debug)]
pub struct Architecture {
    /// Apple's reported family name, for example `applegpu_g16g`.
    pub name: String,
    /// The chip's advertised core count, if Metal reports one.
    pub core_count: usize,
}

pub(crate) const G17D: &str = "applegpu_g17d";

/// Shape-only spec builders target the same system device as Launcher.
/// Avoid creating a queue and querying Metal on every projection.
pub(crate) fn system_is_g17d() -> bool {
    static IS_G17D: OnceLock<bool> = OnceLock::new();
    *IS_G17D.get_or_init(|| {
        metal::Device::system_default()
            .as_ref()
            .is_some_and(|device| architecture_string(device) == G17D)
    })
}

impl Device {
    /// Create the default Metal device and its command queue.
    pub fn system_default() -> Result<Self> {
        let device = metal::Device::system_default().ok_or(Error::NoDevice)?;
        let queue = device.new_command_queue();
        let architecture = Architecture {
            name: architecture_string(&device),
            core_count: 0,
        };
        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            architecture,
        })
    }

    pub fn device(&self) -> &metal::Device {
        &self.device
    }

    pub fn queue(&self) -> &metal::CommandQueue {
        &self.queue
    }

    pub fn architecture(&self) -> &Architecture {
        &self.architecture
    }

    /// True when the kernel has a paired receipt on this architecture.
    pub fn is_qualified(&self, names: &[&str]) -> bool {
        names.is_empty() || names.contains(&self.architecture.name.as_str())
    }
}

/// A stream is a device plus a command buffer under construction.
///
/// A launch records its work into a stream. One stream is one command buffer.
/// Call [`Stream::commit`] to submit it and [`Stream::run`] to submit and
/// wait for the GPU to finish.
pub struct Stream {
    device: Device,
    buffer: metal::CommandBuffer,
}

impl Device {
    /// Begin a command buffer for a batch of launches.
    pub fn stream(&self) -> Stream {
        let buffer = self.queue.new_command_buffer().to_owned();
        Stream {
            device: self.clone(),
            buffer,
        }
    }
}

impl Stream {
    /// The device that owns this stream.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Submit the command buffer.
    pub fn commit(self) {
        self.buffer.commit();
    }

    /// Submit once and wait for completion. Returns the GPU start and
    /// end timestamps in seconds when the driver reports them.
    /// Use a fresh stream for subsequent work on the same device.
    ///
    /// ```compile_fail,E0382
    /// fn resubmit(stream: metalinfer::Stream) {
    ///     stream.run();
    ///     stream.run();
    /// }
    /// ```
    pub fn run(self) -> Option<(f64, f64)> {
        self.buffer.commit();
        self.buffer.wait_until_completed();
        self.gpu_times()
    }

    /// The command buffer under construction. Used by the launcher.
    pub fn command_buffer(&self) -> &metal::CommandBuffer {
        &self.buffer
    }

    /// GPU start and end timestamps in seconds. Read after the command
    /// buffer completes. Used by the paired bench.
    ///
    /// Returns `None` when the command buffer has not completed yet.
    pub fn gpu_times(&self) -> Option<(f64, f64)> {
        unsafe {
            let status: u64 = msg_send![&*self.buffer, status];
            // MTLCommandBufferStatus::Completed == 4.
            if status != 4 {
                return None;
            }
            let start: f64 = msg_send![&*self.buffer, GPUStartTime];
            let end: f64 = msg_send![&*self.buffer, GPUEndTime];
            Some((start, end))
        }
    }
}

/// Architecture string from `MTLDevice.architecture.name`.
///
/// This is the same call MLX uses in `device.cpp:591`. An empty string means
/// the device did not report an architecture. An unqualified kernel must not
/// run on an empty architecture.
///
/// macOS 14.0 exposes `-architecture`. The `respondsToSelector:` check keeps
/// older systems from raising an unrecognized selector exception.
fn architecture_string(device: &metal::Device) -> String {
    unsafe {
        let responds: bool = msg_send![&**device, respondsToSelector: sel!(architecture)];
        if !responds {
            return String::new();
        }
        let arch: *mut objc::runtime::Object = msg_send![&**device, architecture];
        if arch.is_null() {
            return String::new();
        }
        let name: *mut objc::runtime::Object = msg_send![arch, name];
        if name.is_null() {
            return String::new();
        }
        let utf8: *const std::ffi::c_char = msg_send![name, UTF8String];
        if utf8.is_null() {
            return String::new();
        }
        std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
    }
}
