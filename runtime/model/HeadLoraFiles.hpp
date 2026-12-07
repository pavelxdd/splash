#pragma once

// A PEFT LoRA adapter of a target's vocabulary head alone (`lm_head`), as
// LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA's peft/ folder holds it:
// adapter_config.json, which withHeadLora (model/ModelDescriptor.hpp) reads,
// and adapter_model.safetensors, its A [rank][hidden] and B
// [vocabulary][rank] in BF16, which load as one image, head-lora/adapter.bin,
// that the target's head adds to its logits (ops/HeadLora.hpp).

#include "metal/MetalBackend.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"
#include "ops/HeadLora.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace splash::model {

struct QwenTargetWeightsBase;

inline constexpr std::string_view kHeadLoraConfig = "adapter_config.json";
inline constexpr std::string_view kHeadLoraWeights = "adapter_model.safetensors";

// The bytes of the image of the adapter in `directory`, of `rank`, over a
// head of `vocabulary` rows of `hidden` inputs; WeightStoreError where its
// weights hold another tensor, or its tensors another format or shape.
[[nodiscard]] uint64_t headLoraImageBytes(const std::filesystem::path &directory, uint32_t vocabulary,
                                          uint32_t hidden, uint32_t rank);
// Loads `adapter`'s image into `images` and gives `weights`' head, of
// `vocabulary` rows of `hidden` inputs, its update, adding the image's record
// to its files.
void loadHeadLora(metal::MetalBackend &backend, WeightImages &images, const HeadLoraAdapter &adapter,
                  uint32_t vocabulary, uint32_t hidden, QwenTargetWeightsBase &weights);

} // namespace splash::model
