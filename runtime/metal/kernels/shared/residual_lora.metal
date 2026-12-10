#include "metal/abi/KernelABI.h"
#include "metal/abi/ResidualLora.h"

#include <metal_stdlib>

using namespace metal;

// A residual LoRA update (metal/abi/ResidualLora.h), in place, a threadgroup
// a row: each thread sums its values' share of down's rank products, the
// simdgroups' sums meet in threadgroup memory, then each thread adds up's
// rows times them to the same values it read, so no value is written before
// every thread has read the row.
kernel void residual_lora(device bfloat *branch [[buffer(0)]], device const float *down [[buffer(1)]],
                          device const float *up [[buffer(2)]], constant ResidualLoraParams &p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kSimdgroups = RESIDUAL_LORA_THREADS / 32;
  threadgroup float partial[kSimdgroups * RESIDUAL_LORA_MAXIMUM_RANK];
  threadgroup float t[RESIDUAL_LORA_MAXIMUM_RANK];
  device bfloat *values = branch + ulong(row) * p.hidden;
  float sums[RESIDUAL_LORA_MAXIMUM_RANK] = {};
  for (uint c = tid; c < p.hidden; c += RESIDUAL_LORA_THREADS) {
    const float value = float(values[c]);
    for (uint k = 0; k < p.rank; ++k) sums[k] += down[ulong(k) * p.hidden + c] * value;
  }
  for (uint k = 0; k < p.rank; ++k) {
    const float sum = simd_sum(sums[k]);
    if (lane == 0) partial[simdgroup * RESIDUAL_LORA_MAXIMUM_RANK + k] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < p.rank) {
    float sum = 0.0f;
    for (uint s = 0; s < kSimdgroups; ++s) sum += partial[s * RESIDUAL_LORA_MAXIMUM_RANK + tid];
    t[tid] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint c = tid; c < p.hidden; c += RESIDUAL_LORA_THREADS) {
    float value = float(values[c]);
    for (uint k = 0; k < p.rank; ++k) value += up[ulong(c) * p.rank + k] * t[k];
    values[c] = bfloat(value);
  }
}
