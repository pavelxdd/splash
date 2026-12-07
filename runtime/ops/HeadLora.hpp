#pragma once

// A LoRA update of a vocabulary head (kernels/shared/head_lora.metal): its
// fp32 logits plus scale * B (A x), of the head's bf16 input rows x, which a
// head adds after its projection and before its finish (ops/LogitFinish.hpp),
// so that selection, sampling and scores read the updated logits. The head's
// weights stay as they loaded: the update is too small for a quantized
// weight's own rounding to hold.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::ops {

// A [rank][hidden] and B [vocabulary][rank], bf16, and the adapter's scale;
// a rank of 0 is none.
struct HeadLoraWeights final {
  metal::MetalBuffer down;
  metal::MetalBuffer up;
  uint32_t rank = 0;
  float scale = 0.0f;
};

struct HeadLora final {
  // Whether the kernel takes a head of `hidden` inputs with an update of `rank`.
  [[nodiscard]] static bool takes(uint32_t hidden, uint32_t rank) noexcept;
  // logits[r] += scale * B (A input[r]) for `rows` rows of `hidden` bf16
  // inputs and `vocabulary` fp32 logits.
  static void add(metal::CommandGraph &graph, const HeadLoraWeights &weights, metal::MetalBuffer input,
                  metal::MetalBuffer logits, uint32_t hidden, uint32_t vocabulary, uint32_t rows);
};

} // namespace splash::ops
