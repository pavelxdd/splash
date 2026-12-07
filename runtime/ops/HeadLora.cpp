#include "ops/HeadLora.hpp"

#include "metal/abi/HeadLora.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {

bool HeadLora::takes(uint32_t hidden, uint32_t rank) noexcept {
  // The kernel stages 64 inputs at a time.
  return hidden && hidden % 64 == 0 && rank && rank <= HEAD_LORA_MAXIMUM_RANK;
}

void HeadLora::add(metal::CommandGraph &graph, const HeadLoraWeights &weights, metal::MetalBuffer input,
                   metal::MetalBuffer logits, uint32_t hidden, uint32_t vocabulary, uint32_t rows) {
  if (!rows || !vocabulary || !takes(hidden, weights.rank)) throw std::invalid_argument("invalid head LoRA update");
  requireBytes(input, uint64_t{rows} * hidden * 2, "head LoRA input");
  requireBytes(logits, uint64_t{rows} * vocabulary * sizeof(float), "head LoRA logits");
  requireBytes(weights.down, uint64_t{weights.rank} * hidden * 2, "head LoRA A");
  requireBytes(weights.up, uint64_t{vocabulary} * weights.rank * 2, "head LoRA B");
  graph.add("head_lora", {std::move(input), weights.down, weights.up, std::move(logits)},
            HeadLoraParams{rows, hidden, vocabulary, weights.rank, weights.scale},
            {(vocabulary + HEAD_LORA_TOKENS - 1) / HEAD_LORA_TOKENS, 1, 1}, {HEAD_LORA_THREADS, 1, 1});
}

} // namespace splash::ops
