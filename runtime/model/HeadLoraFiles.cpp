#include "model/HeadLoraFiles.hpp"

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/QwenTarget.hpp"
#include "model/SafetensorsCheckpoint.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// PEFT's names of the head's A and B.
constexpr std::string_view kDown = "base_model.model.lm_head.lora_A.weight";
constexpr std::string_view kUp = "base_model.model.lm_head.lora_B.weight";

struct Planned final {
  explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
  SafetensorsCheckpoint checkpoint;
  gguf::Image image;
};

// A of [rank][hidden], then B of [vocabulary][rank], each copied as stored.
gguf::Image planImage(const SafetensorsCheckpoint &checkpoint, uint32_t vocabulary, uint32_t hidden,
                      uint32_t rank) {
  for (const std::string &name : checkpoint.names(""))
    if (name != kDown && name != kUp)
      throw WeightStoreError("the head LoRA adapter holds a tensor of another module than lm_head: " + name);
  gguf::ImageBuilder image("adapter.bin", 0, 0);
  const auto copy = [&](std::string_view name, uint64_t rows, uint64_t columns) {
    const SourceTensor &tensor = checkpoint.require(name);
    if (tensor.dtype != "BF16") throw WeightStoreError("head LoRA tensor is not BF16: " + std::string(name));
    if (tensor.shape != std::vector<uint64_t>{rows, columns})
      throw WeightStoreError("head LoRA tensor " + std::string(name) + " is not [" + std::to_string(rows) + ", " +
                             std::to_string(columns) + "], the rank and the target's head's");
    image.copy({std::string(name), ggml::kBF16, tensor.offset, rows, tensor.bytes / rows, {}, tensor.file});
  };
  copy(kDown, rank, hidden);
  copy(kUp, vocabulary, rank);
  return image.finish();
}

} // namespace

uint64_t headLoraImageBytes(const std::filesystem::path &directory, uint32_t vocabulary, uint32_t hidden,
                            uint32_t rank) {
  return planImage(SafetensorsCheckpoint(directory), vocabulary, hidden, rank).bytes;
}

void loadHeadLora(metal::MetalBackend &backend, WeightImages &images, const HeadLoraAdapter &adapter,
                  uint32_t vocabulary, uint32_t hidden, QwenTargetWeightsBase &weights) {
  const auto planned = std::make_shared<Planned>(adapter.directory);
  planned->image = planImage(planned->checkpoint, vocabulary, hidden, adapter.rank);
  WeightFile file = loadImage(backend, images, "head-lora/", {planned, &planned->image},
                              [planned] { planned->checkpoint.checkUnchanged(); });
  weights.headLora.down = file.section(uint64_t{adapter.rank} * hidden * 2, "head-lora-a");
  weights.headLora.up = file.section(uint64_t{vocabulary} * adapter.rank * 2, "head-lora-b");
  weights.headLora.rank = adapter.rank;
  weights.headLora.scale = adapter.scale;
  file.finish();
  weights.files.push_back(file.record());
}

} // namespace splash::model
