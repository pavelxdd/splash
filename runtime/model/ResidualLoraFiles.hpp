#pragma once

// A residual LoRA of a Qwen4 target (ops/ResidualLora.hpp), as
// dev/tools/residual_lora.py converts a llama.cpp LoRA of its residual
// writers into one: a folder of residual_lora.safetensors, whose fp32
// blk.L.mixer.down [rank][hidden] and blk.L.mixer.up [hidden][rank] update
// weight layer L's mixer output, and blk.L.ffn.down and blk.L.ffn.up its FFN
// output; blk.L.ple.down and blk.L.ple.up the PLE layer's value projection's
// output, and token_embd.down and token_embd.up the embedding's rows. They
// load as one image, residual-lora/adapter.bin, each pass of a loop updating
// its weight layer's outputs.

#include "metal/MetalBackend.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightStore.hpp"

#include <cstdint>
#include <filesystem>
#include <string_view>

namespace splash::model {

struct Qwen4ExpLayout;
struct Qwen4ExpWeights;

inline constexpr std::string_view kResidualLoraWeights = "residual_lora.safetensors";

// The bytes of the image of the residual LoRA in `directory` over `layout`;
// WeightStoreError where it holds another tensor, a tensor of another
// format or shape, a layer past the layout's weight layers, a PLE update of
// another layer than the PLE layer, a rank past ops::ResidualLora's, or a
// down without its up.
[[nodiscard]] uint64_t residualLoraImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout);
// Loads the residual LoRA in `directory` into `images` and gives `weights`'
// layers their updates, adding the image's record to its files.
void loadResidualLora(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                      Qwen4ExpWeights &weights);

} // namespace splash::model
