// MLX 0.32.x implicit preamble bits metalinfer's wrapper does not emit.
// MLX's custom_kernel builder prepends metal::utils() plus its kernel
// namespace; this header supplies the three identifiers general-lane bodies
// reference but that metal_stdlib alone does not define.

#ifndef METALINFER_MLX_PREAMBLE_H
#define METALINFER_MLX_PREAMBLE_H

// mlx/include/mlx/backend/metal/kernels/bf16.h
typedef bfloat bfloat16_t;

// mlx/include/mlx/backend/metal/kernels/utils.h
typedef half float16_t;

#define MLX_MTL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

#endif
