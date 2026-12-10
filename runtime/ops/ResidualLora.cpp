#include "ops/ResidualLora.hpp"

#include "metal/abi/ResidualLora.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

bool ResidualLora::takes(uint32_t hidden, uint32_t rank) noexcept {
  return hidden && rank && rank <= RESIDUAL_LORA_MAXIMUM_RANK;
}

void ResidualLora::add(metal::CommandGraph &graph, const ResidualLoraWeights &weights, metal::MetalBuffer branch,
                       uint32_t hidden, uint32_t rows) {
  if (!rows || !takes(hidden, weights.rank)) throw std::invalid_argument("invalid residual LoRA update");
  requireBytes(branch, uint64_t{rows} * hidden * 2, "residual LoRA rows");
  requireBytes(weights.down, uint64_t{weights.rank} * hidden * sizeof(float), "residual LoRA down");
  requireBytes(weights.up, uint64_t{hidden} * weights.rank * sizeof(float), "residual LoRA up");
  graph.add("residual_lora", {std::move(branch), weights.down, weights.up}, ResidualLoraParams{rows, hidden, weights.rank},
            {rows, 1, 1}, {RESIDUAL_LORA_THREADS, 1, 1});
}

} // namespace splash::ops
