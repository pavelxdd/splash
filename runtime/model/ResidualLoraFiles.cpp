#include "model/ResidualLoraFiles.hpp"

#include "metal/abi/ResidualLora.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "ops/ResidualLora.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

// The embedding's rows, or a layer's mixer output, PLE value projection or
// FFN output.
enum class Site : uint8_t { Embedding, Mixer, Ple, Ffn };

// An update of one site's output, of `rank`; the embedding's of layer 0.
struct Update final {
  uint32_t layer = 0;
  Site site = Site::Mixer;
  uint32_t rank = 0;
};

constexpr std::string_view siteName(Site site) {
  switch (site) {
  case Site::Embedding:
    return "token_embd.";
  case Site::Mixer:
    return ".mixer.";
  case Site::Ple:
    return ".ple.";
  case Site::Ffn:
    return ".ffn.";
  }
  return {};
}

struct Planned final {
  explicit Planned(const std::filesystem::path &directory) : checkpoint(directory) {}
  SafetensorsCheckpoint checkpoint;
  std::vector<Update> updates;
  gguf::Image image;
};

std::string tensorName(const Update &update, std::string_view half) {
  const std::string site(siteName(update.site));
  if (update.site == Site::Embedding) return site + std::string(half);
  return "blk." + std::to_string(update.layer) + site + std::string(half);
}

// The updates the checkpoint holds, the embedding's and then in layer and
// site order, each of a down and an up of `hidden` values; and its image:
// each update's down, then its up, copied as stored.
std::vector<Update> planUpdates(const SafetensorsCheckpoint &checkpoint, const Qwen4ExpLayout &layout,
                                gguf::ImageBuilder &image) {
  const uint32_t hidden = layout.hiddenSize, layers = layout.loop().weightLayers;
  std::map<std::pair<uint32_t, Site>, uint32_t> halves;
  for (const std::string &name : checkpoint.names("")) {
    const auto refuse = [&] {
      throw WeightStoreError("the residual LoRA holds a tensor of no embedding, mixer, PLE or FFN: " + name);
    };
    const auto half = [](std::string_view tail, std::string_view site) {
      return tail.starts_with(site) && (tail.substr(site.size()) == "down" || tail.substr(site.size()) == "up");
    };
    if (half(name, siteName(Site::Embedding))) {
      ++halves[{0, Site::Embedding}];
      continue;
    }
    if (!name.starts_with("blk.")) refuse();
    uint32_t layer = 0;
    const char *begin = name.data() + 4, *end = name.data() + name.size();
    const auto [rest, error] = std::from_chars(begin, end, layer);
    if (error != std::errc{} || rest == begin) refuse();
    const std::string_view tail(rest, end);
    static constexpr std::array kLayerSites{Site::Mixer, Site::Ple, Site::Ffn};
    const auto site = std::ranges::find_if(kLayerSites, [&](Site each) { return half(tail, siteName(each)); });
    if (site == kLayerSites.end()) refuse();
    if (layer >= layers)
      throw WeightStoreError("the residual LoRA updates layer " + std::to_string(layer) + " of a target of " +
                             std::to_string(layers));
    if (*site == Site::Ple && (!layout.pleWidth() || layer != layout.pleLayer))
      throw WeightStoreError("the residual LoRA updates the PLE of layer " + std::to_string(layer) +
                             ", not the target's PLE layer");
    ++halves[{layer, *site}];
  }
  std::vector<Update> updates;
  for (const auto &[key, count] : halves) {
    Update update{key.first, key.second, 0};
    const SourceTensor *down = checkpoint.find(tensorName(update, "down"));
    const SourceTensor *up = checkpoint.find(tensorName(update, "up"));
    if (count != 2 || !down || !up)
      throw WeightStoreError("the residual LoRA holds one of " + tensorName(update, "down") + " and up");
    update.rank = down->shape.empty() ? 0 : static_cast<uint32_t>(down->shape.front());
    if (!ops::ResidualLora::takes(hidden, update.rank) || down->shape != std::vector<uint64_t>{update.rank, hidden} ||
        up->shape != std::vector<uint64_t>{hidden, update.rank})
      throw WeightStoreError("the residual LoRA's " + tensorName(update, "down") + " and up are not [r, " +
                             std::to_string(hidden) + "] and [" + std::to_string(hidden) + ", r] of r 1 to " +
                             std::to_string(RESIDUAL_LORA_MAXIMUM_RANK));
    for (const SourceTensor *tensor : {down, up}) {
      if (tensor->dtype != "F32") throw WeightStoreError("the residual LoRA's tensors are not F32");
      image.copy({tensor == down ? tensorName(update, "down") : tensorName(update, "up"), ggml::kF32, tensor->offset,
                  tensor->shape[0], tensor->bytes / tensor->shape[0], {}, tensor->file});
    }
    updates.push_back(update);
  }
  if (updates.empty()) throw WeightStoreError("the residual LoRA updates no layer");
  return updates;
}

} // namespace

uint64_t residualLoraImageBytes(const std::filesystem::path &directory, const Qwen4ExpLayout &layout) {
  const SafetensorsCheckpoint checkpoint(directory);
  gguf::ImageBuilder image("adapter.bin", 0, 0);
  static_cast<void>(planUpdates(checkpoint, layout, image));
  return image.finish().bytes;
}

void loadResidualLora(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &directory,
                      Qwen4ExpWeights &weights) {
  const auto planned = std::make_shared<Planned>(directory);
  gguf::ImageBuilder image("adapter.bin", 0, 0);
  planned->updates = planUpdates(planned->checkpoint, weights.layout, image);
  planned->image = image.finish();
  WeightFile file = loadImage(backend, images, "residual-lora/", {planned, &planned->image},
                              [planned] { planned->checkpoint.checkUnchanged(); });
  const uint64_t hidden = weights.layout.hiddenSize;
  for (const Update &update : planned->updates) {
    Qwen4ExpLayerWeights &layer = weights.layers.at(update.layer);
    ops::ResidualLoraWeights &target = update.site == Site::Embedding ? weights.embeddingLora
                                       : update.site == Site::Mixer   ? layer.mixerLora
                                       : update.site == Site::Ple     ? layer.pleLora
                                                                      : layer.ffnLora;
    target.down = file.section(update.rank * hidden * sizeof(float), "residual-lora-down");
    target.up = file.section(update.rank * hidden * sizeof(float), "residual-lora-up");
    target.rank = update.rank;
  }
  file.finish();
  weights.files.push_back(file.record());
}

} // namespace splash::model
