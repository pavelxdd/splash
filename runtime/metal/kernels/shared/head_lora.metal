#include "metal/abi/HeadLora.h"
#include "metal/abi/KernelABI.h"

#include <metal_stdlib>

using namespace metal;

// The inputs a threadgroup stages of x and A at once.
constant constexpr uint kSlice = 64;
// The rows a thread adds a token's update to at once.
constant constexpr uint kGroupRows = 8;

// A head's LoRA update (metal/abi/HeadLora.h), in place, HEAD_LORA_TOKENS
// tokens a threadgroup. For each HEAD_LORA_ROWS rows, every threadgroup
// computes scale * A x itself, from x and A staged kSlice inputs at a time,
// so that the update takes no scratch between two dispatches; then
// each thread adds B's row of a token times those rows to the token's logits,
// kGroupRows rows at a time. A [k][c] stages as [c][k], so that a
// simdgroup's threads, of consecutive ranks, read consecutive banks.
kernel void head_lora(device const bfloat *x [[buffer(0)]], device const bfloat *a [[buffer(1)]],
                      device const bfloat *b [[buffer(2)]], device float *logits [[buffer(3)]],
                      constant HeadLoraParams &p [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kPairs = HEAD_LORA_ROWS * HEAD_LORA_MAXIMUM_RANK / HEAD_LORA_THREADS;
  threadgroup bfloat xs[HEAD_LORA_ROWS * kSlice];
  threadgroup bfloat as[kSlice * HEAD_LORA_MAXIMUM_RANK];
  threadgroup float t[HEAD_LORA_ROWS * HEAD_LORA_MAXIMUM_RANK];
  for (uint first = 0; first < p.rows; first += HEAD_LORA_ROWS) {
    const uint rows = min(HEAD_LORA_ROWS, p.rows - first), pairs = rows * p.rank;
    float sums[kPairs] = {};
    for (uint k0 = 0; k0 < p.hidden; k0 += kSlice) {
      for (uint i = tid; i < rows * kSlice; i += HEAD_LORA_THREADS)
        xs[i] = x[ulong(first + i / kSlice) * p.hidden + k0 + i % kSlice];
      for (uint i = tid; i < p.rank * kSlice; i += HEAD_LORA_THREADS)
        as[(i % kSlice) * HEAD_LORA_MAXIMUM_RANK + i / kSlice] = a[ulong(i / kSlice) * p.hidden + k0 + i % kSlice];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint j = 0; j < kPairs; ++j) {
        const uint pair = tid + j * HEAD_LORA_THREADS;
        if (pair >= pairs) break;
        const uint r = pair / p.rank, k = pair % p.rank;
        float sum = sums[j];
        for (uint c = 0; c < kSlice; ++c)
          sum += float(xs[r * kSlice + c]) * float(as[c * HEAD_LORA_MAXIMUM_RANK + k]);
        sums[j] = sum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j < kPairs; ++j) {
      const uint pair = tid + j * HEAD_LORA_THREADS;
      if (pair >= pairs) break;
      t[pair / p.rank * HEAD_LORA_MAXIMUM_RANK + pair % p.rank] = sums[j] * p.scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < HEAD_LORA_TOKENS / HEAD_LORA_THREADS; ++j) {
      const uint token = group * HEAD_LORA_TOKENS + j * HEAD_LORA_THREADS + tid;
      if (token >= p.vocabulary) break;
      device const bfloat *row = b + ulong(token) * p.rank;
      for (uint g = 0; g < rows; g += kGroupRows) {
        float acc[kGroupRows] = {};
        for (uint k = 0; k < p.rank; ++k) {
          const float bk = float(row[k]);
          for (uint r = 0; r < kGroupRows; ++r) acc[r] += bk * t[(g + r) * HEAD_LORA_MAXIMUM_RANK + k];
        }
        for (uint r = 0; r < kGroupRows && g + r < rows; ++r)
          logits[ulong(first + g + r) * p.vocabulary + token] += acc[r];
      }
    }
    // The next rows' update rewrites t.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
