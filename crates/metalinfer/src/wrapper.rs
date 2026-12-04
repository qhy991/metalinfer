//! Builds the full MSL source for a kernel launch.
//!
//! The rules here mirror MLX v0.32.3 `fast::metal_kernel` so that a kernel
//! spec carried from apxinf compiles unchanged. The reference is
//! `doc/reference/metal_kernel.cpp`.
//!
//! An input gains a `<name>_shape`, `<name>_strides` or `<name>_ndim`
//! parameter only when the source text names it. A built-in Metal attribute
//! such as `thread_position_in_grid` becomes a signature parameter only when
//! the source uses it. A template is exported under `custom_kernel_<name>`.

use crate::{KernelSpec, TemplateArg, Tensor};

/// Built-in Metal attributes that the wrapper may inject. The value is the MSL
/// type of the attribute.
const BUILTIN_ATTRIBUTES: &[(&str, &str)] = &[
    ("dispatch_quadgroups_per_threadgroup", "uint"),
    ("dispatch_simdgroups_per_threadgroup", "uint"),
    ("dispatch_threads_per_threadgroup", "uint3"),
    ("grid_origin", "uint3"),
    ("grid_size", "uint3"),
    ("quadgroup_index_in_threadgroup", "uint"),
    ("quadgroups_per_threadgroup", "uint"),
    ("simdgroup_index_in_threadgroup", "uint"),
    ("simdgroups_per_threadgroup", "uint"),
    ("thread_execution_width", "uint"),
    ("thread_index_in_quadgroup", "uint"),
    ("thread_index_in_simdgroup", "uint"),
    ("thread_index_in_threadgroup", "uint"),
    ("thread_position_in_grid", "uint3"),
    ("thread_position_in_threadgroup", "uint3"),
    ("threadgroup_position_in_grid", "uint3"),
    ("threadgroups_per_grid", "uint3"),
    ("threads_per_grid", "uint3"),
    ("threads_per_simdgroup", "uint"),
    ("threads_per_threadgroup", "uint3"),
];

/// How one input or output reaches the kernel.
///
/// Each variant carries its index into `inputs` or `outputs` so metadata
/// bindings (`_shape`, `_strides`, `_ndim`) never shift subsequent tensor slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// A `device` or `constant` pointer for `inputs[idx]`.
    InputData(usize),
    /// A `constant int*` shape array for `inputs[idx]`.
    InputShape(usize),
    /// A `constant int64_t*` strides array for `inputs[idx]`.
    InputStrides(usize),
    /// A `constant int&` rank for `inputs[idx]`.
    InputNdim(usize),
    /// A `device` (or `device atomic<T>`) pointer for `outputs[idx]`.
    OutputData(usize),
}

/// The result of building a launch.
pub struct Built {
    /// MSL source ready to compile into an `MTLLibrary`.
    pub source: String,
    /// Entry point name to use with `newFunctionWithName`.
    pub entry: String,
    /// Buffers, in `[[buffer(n)]]` order.
    pub bindings: Vec<Binding>,
    /// Template instantiations appended after the kernel body.
    pub template_args: Vec<(&'static str, TemplateArg)>,
}

/// Build the full MSL source for `spec` bound to `inputs` and `outputs`.
///
/// # Errors
///
/// Returns an error when a declared input is missing from `inputs`, when an
/// output shape is empty, or when an output has an unknown dtype.
pub fn build(spec: &KernelSpec, inputs: &[Tensor], outputs: &[Tensor]) -> crate::Result<Built> {
    if inputs.len() != spec.inputs.len() {
        return Err(crate::Error::MissingArgument {
            name: format!(
                "expected {} inputs for `{}`, got {}",
                spec.inputs.len(),
                spec.name,
                inputs.len()
            ),
        });
    }
    if outputs.len() != spec.output_shapes.len() {
        return Err(crate::Error::MissingArgument {
            name: format!(
                "expected {} outputs for `{}`, got {}",
                spec.output_shapes.len(),
                spec.name,
                outputs.len()
            ),
        });
    }

    let entry = entry_name(spec);
    let mut source = String::with_capacity(spec.header.len() + spec.source.len() + 4096);
    source.push_str("#include <metal_stdlib>\n#include <metal_atomic>\nusing namespace metal;\n");
    source.push_str(&spec.header);

    if !spec.templates.is_empty() {
        source.push_str("template <");
        for (i, (name, arg)) in spec.templates.iter().enumerate() {
            if i > 0 {
                source.push_str(", ");
            }
            source.push_str(match arg {
                TemplateArg::Int(_) => "int ",
                TemplateArg::Bool(_) => "bool ",
                TemplateArg::DType(_) => "typename ",
            });
            source.push_str(name);
        }
        source.push_str(">\n");
    }

    source.push_str("[[kernel]] void ");
    source.push_str(&entry);
    source.push_str("(\n");

    let mut bindings = Vec::new();
    let mut buffer = 0usize;
    for (input_idx, (name, tensor)) in spec.inputs.iter().zip(inputs).enumerate() {
        // Always bind input data in the `device` address space. MLX's
        // constant-array optimization (small tensors in `constant`) cannot
        // work here: launcher.encode() always calls set_buffer(), and Metal
        // rejects a buffer-backed pointer declared `constant`. apxinf's
        // MetalKernel passes every input as `device`.
        let location = "device";
        let dtype = tensor.dtype.msl_name();
        let reference = if tensor.shape.is_empty() { "&" } else { "*" };
        source.push_str(&format!(
            "  const {location} {dtype}{reference} {name} [[buffer({buffer})]],\n"
        ));
        bindings.push(Binding::InputData(input_idx));
        buffer += 1;

        if !tensor.shape.is_empty() {
            if spec.source.contains(&format!("{name}_shape")) {
                source.push_str(&format!(
                    "  const constant int* {name}_shape [[buffer({buffer})]],\n"
                ));
                bindings.push(Binding::InputShape(input_idx));
                buffer += 1;
            }
            if spec.source.contains(&format!("{name}_strides")) {
                source.push_str(&format!(
                    "  const constant int64_t* {name}_strides [[buffer({buffer})]],\n"
                ));
                bindings.push(Binding::InputStrides(input_idx));
                buffer += 1;
            }
            if spec.source.contains(&format!("{name}_ndim")) {
                source.push_str(&format!(
                    "  const constant int& {name}_ndim [[buffer({buffer})]],\n"
                ));
                bindings.push(Binding::InputNdim(input_idx));
                buffer += 1;
            }
        }
    }

    let attributes = used_attributes(spec);
    let total = buffer + outputs.len();
    for (i, (decl, _tensor)) in spec.output_shapes.iter().zip(outputs).enumerate() {
        if spec.atomic_outputs {
            let atomic_ty = decl.dtype.msl_atomic_name().ok_or_else(|| crate::Error::Compile {
                name: spec.name.clone(),
                message: format!(
                    "output `{}` dtype {:?} does not support atomic_outputs",
                    decl.name, decl.dtype
                ),
            })?;
            source.push_str(&format!(
                "  device atomic<{atomic_ty}>* {name} [[buffer({buffer})]]",
                name = decl.name,
            ));
        } else {
            source.push_str(&format!(
                "  device {dtype}* {name} [[buffer({buffer})]]",
                dtype = decl.dtype.msl_name(),
                name = decl.name,
            ));
        }
        bindings.push(Binding::OutputData(i));
        let last = i == spec.output_shapes.len() - 1 && attributes.is_empty();
        source.push_str(if last { ") {\n" } else { ",\n" });
        buffer += 1;
    }

    for (i, (attr, ty)) in attributes.iter().enumerate() {
        source.push_str(&format!("  {ty} {attr} [[{attr}]]"));
        let last = i == attributes.len() - 1;
        source.push_str(if last { ") {\n" } else { ",\n" });
    }

    source.push_str(&spec.source);
    source.push_str("\n}\n");

    if !spec.templates.is_empty() {
        let template_def = instantiate(&spec.templates);
        let hash = template_hash(&template_def);
        source.push_str(&format!(
            "\ntemplate [[host_name(\"{entry}_{hash}\")]] [[kernel]] decltype({entry}{template_def}) {entry}{template_def};\n",
            entry = entry
        ));
    }

    let _ = total;
    Ok(Built {
        source,
        entry: if spec.templates.is_empty() {
            entry
        } else {
            format!("{}_{}", entry, template_hash(&instantiate(&spec.templates)))
        },
        bindings,
        template_args: spec.templates.clone(),
    })
}

/// `custom_kernel_<name>`, the entry name MLX uses for a custom kernel.
pub fn entry_name(spec: &KernelSpec) -> String {
    format!("custom_kernel_{}", spec.name)
}

/// `<bfloat16, 64, true>` style instantiation for the template argument list.
pub fn instantiate(args: &[(&'static str, TemplateArg)]) -> String {
    let mut out = String::from("<");
    for (i, (_, arg)) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&match arg {
            TemplateArg::Int(v) => v.to_string(),
            TemplateArg::Bool(v) => v.to_string(),
            TemplateArg::DType(d) => d.msl_name().to_string(),
        });
    }
    out.push('>');
    out
}

/// Replace `<`, `>` and `, ` with `_` and drop the trailing character. This
/// is the kernel name suffix MLX derives from a template instantiation.
pub fn template_hash(def: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = def.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '<' | '>' => out.push('_'),
            ',' if i + 1 < chars.len() && chars[i + 1] == ' ' => {
                out.push('_');
                i += 1;
            }
            c => out.push(c),
        }
        i += 1;
    }
    out.pop();
    out
}

fn used_attributes(spec: &KernelSpec) -> Vec<(&'static str, &'static str)> {
    BUILTIN_ATTRIBUTES
        .iter()
        .copied()
        .filter(|(name, _)| spec.source.contains(name))
        .collect()
}
