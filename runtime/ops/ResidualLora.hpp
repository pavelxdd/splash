#pragma once

// A LoRA update of a block's output by itself (kernels/shared/residual_lora.metal):
// its bf16 rows branch plus up (down branch), in place, which a target adds
// before the output joins the residual. A llama.cpp LoRA of a layer's
// residual writers whose updates are each Q K Q^T of the writer's weights
// (an abliteration's, dev/tools/residual_lora.py) moves the block's output
// y by Q K Q^T y, whatever experts it routed: down is Q^T, up Q K.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::ops {

// down [rank][hidden] and up [hidden][rank], fp32; a rank of 0 is none.
struct ResidualLoraWeights final {
  metal::MetalBuffer down;
  metal::MetalBuffer up;
  uint32_t rank = 0;
};

struct ResidualLora final {
  // Whether the kernel takes an update of `rank` over rows of `hidden` values.
  [[nodiscard]] static bool takes(uint32_t hidden, uint32_t rank) noexcept;
  // branch[r] += up (down branch[r]) for `rows` rows of `hidden` bf16 values.
  static void add(metal::CommandGraph &graph, const ResidualLoraWeights &weights, metal::MetalBuffer branch,
                  uint32_t hidden, uint32_t rows);
};

} // namespace splash::ops
