#pragma once

// Parameters of a head's LoRA update (kernels/shared/head_lora.metal,
// ops/HeadLora.cpp): logits += scale * B (A x) over a head's fp32 logits, of
// its bf16 input rows x [rows][hidden], A [rank][hidden] and B
// [vocabulary][rank], both bf16.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define HEAD_LORA_THREADS 256u
// The tokens a threadgroup updates, HEAD_LORA_THREADS apart.
#define HEAD_LORA_TOKENS 2048u
// The rows a threadgroup projects through A at once, in threadgroup memory.
#define HEAD_LORA_ROWS 32u
#define HEAD_LORA_MAXIMUM_RANK 64u

struct HeadLoraParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t vocabulary;
  uint32_t rank;
  float scale;
};

static_assert(sizeof(HeadLoraParams) == 20, "head LoRA parameters are 20 bytes on both sides");
