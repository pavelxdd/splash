#pragma once

// Parameters of a residual LoRA update (kernels/shared/residual_lora.metal,
// ops/ResidualLora.cpp): branch += up (down branch), in place, over a
// block's bf16 output rows branch [rows][hidden], of down [rank][hidden] and
// up [hidden][rank], both fp32.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// A threadgroup a row, of eight simdgroups.
#define RESIDUAL_LORA_THREADS 256u
#define RESIDUAL_LORA_MAXIMUM_RANK 8u

struct ResidualLoraParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t rank;
};

static_assert(sizeof(ResidualLoraParams) == 12, "residual LoRA parameters are 12 bytes on both sides");
