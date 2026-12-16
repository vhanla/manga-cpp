#pragma once

// Host loader for weights_fp16.bin: parses FP16 tensors, optionally folds
// every BatchNorm2d into its preceding Conv2d on the CPU (FP32 math, rounded
// back to FP16), then uploads the surviving tensors into a GpuArena.
// After loading, no BN tensor remains and inference runs zero BN kernels.

#include "tensor.hpp"

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace manga {

namespace detail {
// Transparent hash so lookups accept std::string_view without allocating.
struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view sv) const noexcept {
        return std::hash<std::string_view>{}(sv);
    }
};
}  // namespace detail

struct LoadOptions {
    float bn_eps = 1e-5f;        // PyTorch BatchNorm2d default eps
    bool fuse_batchnorm = true;  // false keeps the *.bn* tensors untouched
};

// Non-owning store: every GpuTensor points into the GpuArena passed to
// load(). The store is valid only while that arena lives and is not rewound
// below the post-weights checkpoint / reset. Load once per store; on a
// failed load the arena bump pointer may have advanced (rewind/reset it).
class WeightStore {
public:
    using TensorMap = std::unordered_map<std::string, GpuTensor, detail::StringHash,
                                           std::equal_to<>>;

    WeightStore() = default;
    WeightStore(const std::filesystem::path& path, GpuArena& arena,
                LoadOptions options = {}) {
        load(path, arena, options);
    }

    void load(const std::filesystem::path& path, GpuArena& arena,
              LoadOptions options = {});

    bool contains(std::string_view name) const {
        return tensors_.find(name) != tensors_.end();
    }
    const GpuTensor* find(std::string_view name) const {
        const auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const GpuTensor& at(std::string_view name) const {
        const GpuTensor* tensor = find(name);
        if (tensor == nullptr) {
            throw std::out_of_range("WeightStore: missing tensor '" +
                                    std::string(name) + "'");
        }
        return *tensor;
    }

    std::size_t size() const noexcept { return tensors_.size(); }
    std::size_t source_tensors() const noexcept { return source_tensors_; }
    std::size_t fused_batchnorms() const noexcept { return fused_batchnorms_; }
    const std::vector<std::string>& names() const noexcept { return names_; }
    GpuArena* arena() const noexcept { return arena_; }

private:
    GpuArena* arena_ = nullptr;
    TensorMap tensors_;
    std::vector<std::string> names_;
    std::size_t source_tensors_ = 0;
    std::size_t fused_batchnorms_ = 0;
};

// Exact VRAM bytes load() will consume from the arena for this file (256-byte
// alignment per tensor, BN fusion applied). Parses and fuses on the host
// only -- no GPU allocation -- so a single arena can be sized up front:
//   GpuArena arena(weights_arena_bytes(path) + activation_workspace);
// Costs one extra host parse of the file at startup.
std::size_t weights_arena_bytes(const std::filesystem::path& path,
                                LoadOptions options = {});

}  // namespace manga