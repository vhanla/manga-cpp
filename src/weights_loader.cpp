// weights_fp16.bin layout (dump_weight.py, little-endian):
//   uint32 num_tensors
//   per tensor: uint32 name_len, char[name_len], uint32 ndim,
//               uint32[ndim] shape, __half[numel(shape)] data
// Scalar tensors (ndim==0, e.g. BN num_batches_tracked) hold 1 element.

#include "weights_loader.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <utility>

static_assert(std::endian::native == std::endian::little,
              "weights_fp16.bin is little-endian; byteswap needed on BE hosts");

namespace manga {
namespace {

struct HostTensor {
    std::string name;
    std::vector<int> shape;
    std::vector<__half> data;
};

struct HostWeights {
    std::unordered_map<std::string, HostTensor, detail::StringHash,
                       std::equal_to<>>
        tensors;
    std::vector<std::string> order;
    std::size_t source_count = 0;
    std::size_t fused = 0;
};

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& msg) {
    throw std::runtime_error("weights_loader: '" + path.string() + "': " + msg);
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

std::string shape_to_string(std::span<const int> shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) out += ",";
        out += std::to_string(shape[i]);
    }
    return out + "]";
}

void read_exact(std::ifstream& in, void* dst, std::size_t bytes, const char* what,
                const std::filesystem::path& path) {
    if (bytes == 0) return;
    if (bytes > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        fail(path, std::string("implausible size while reading ") + what);
    }
    if (!in.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes))) {
        fail(path, std::string("truncated file while reading ") + what);
    }
}

std::uint32_t read_u32(std::ifstream& in, const char* what,
                       const std::filesystem::path& path) {
    std::uint32_t value = 0;
    read_exact(in, &value, sizeof(value), what, path);
    return value;
}

std::size_t checked_numel(std::span<const int> shape, const std::string& name,
                          const std::filesystem::path& path) {
    if (shape.empty()) return 1;  // scalar
    std::size_t result = 1;
    for (const int d : shape) {
        if (d == 0) return 0;
        const auto ud = static_cast<std::size_t>(d);
        if (result > std::numeric_limits<std::size_t>::max() / ud ||
            result > std::numeric_limits<std::size_t>::max() / ud / sizeof(__half)) {
            fail(path, "tensor '" + name + "': numel overflow for shape " +
                           shape_to_string(shape));
        }
        result *= ud;
    }
    return result;
}

HostWeights parse_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open file");

    const std::uint32_t count = read_u32(in, "tensor count", path);
    if (count > 1'000'000) {
        fail(path, "implausible tensor count " + std::to_string(count));
    }

    HostWeights hw;
    hw.tensors.reserve(count);
    hw.order.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::string where = "tensor #" + std::to_string(i);
        const std::uint32_t name_len = read_u32(in, "name length", path);
        if (name_len == 0 || name_len > 4096) {
            fail(path, where + ": implausible name length " +
                           std::to_string(name_len));
        }
        std::string name(name_len, '\0');
        read_exact(in, name.data(), name_len, "tensor name", path);

        const std::uint32_t ndim = read_u32(in, "tensor ndim", path);
        if (ndim > 4) {
            fail(path, "tensor '" + name + "': unsupported ndim " +
                           std::to_string(ndim) + " (expected <= 4)");
        }
        std::vector<int> shape;
        shape.reserve(ndim);
        for (std::uint32_t j = 0; j < ndim; ++j) {
            const std::uint32_t d = read_u32(in, "tensor shape", path);
            if (d > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
                fail(path, "tensor '" + name + "': dim too large");
            }
            shape.push_back(static_cast<int>(d));
        }

        const std::size_t numel = checked_numel(shape, name, path);
        HostTensor tensor;
        tensor.name = name;
        tensor.shape = std::move(shape);
        tensor.data.resize(numel);
        read_exact(in, tensor.data.data(), numel * sizeof(__half),
                   ("data of tensor '" + name + "'").c_str(), path);

        if (hw.tensors.contains(name)) {
            fail(path, "duplicate tensor '" + name + "'");
        }
        hw.order.push_back(name);
        hw.tensors.emplace(std::move(name), std::move(tensor));
    }

    char extra = 0;
    if (in.get(extra)) fail(path, "trailing bytes after last tensor");
    return hw;
}

// 1-D BN parameter as floats. Missing gamma/beta default to 1/0 (affine-free
// BN); running_mean/running_var are required and validated by the caller.
std::vector<float> read_bn_param(const HostWeights& hw, const std::string& name,
                                 std::size_t channels, float default_if_missing,
                                 const std::string& bn_prefix,
                                 const std::filesystem::path& path) {
    const auto it = hw.tensors.find(name);
    if (it == hw.tensors.end()) return std::vector<float>(channels, default_if_missing);
    const HostTensor& t = it->second;
    if (t.shape.size() != 1 || t.shape[0] < 0 ||
        static_cast<std::size_t>(t.shape[0]) != channels) {
        fail(path, "BatchNorm '" + bn_prefix + "': '" + name + "' has shape " +
                       shape_to_string(t.shape) + ", expected [" +
                       std::to_string(channels) + "]");
    }
    std::vector<float> out(channels);
    for (std::size_t i = 0; i < channels; ++i) out[i] = __half2float(t.data[i]);
    return out;
}

// Preceding Conv2d of a BN prefix, by naming convention on its last
// component (parent kept intact, so top-level "bn" -> "conv" also works):
//   bn1 -> conv1, bn2 -> conv2, bn3 -> conv3, bn -> conv
//   <pre>.1 -> <pre>.0   (Sequential index, e.g. downsample.1 -> downsample.0)
std::string resolve_conv_prefix(const HostWeights& hw, const std::string& bn_prefix,
                                const std::filesystem::path& path) {
    std::vector<std::string> candidates;
    const auto add = [&candidates](std::string candidate) {
        if (std::find(candidates.begin(), candidates.end(), candidate) ==
            candidates.end()) {
            candidates.push_back(std::move(candidate));
        }
    };

    const std::size_t dot = bn_prefix.rfind('.');
    const std::string parent =
        dot == std::string::npos ? std::string() : bn_prefix.substr(0, dot + 1);
    const std::string leaf =
        dot == std::string::npos ? bn_prefix : bn_prefix.substr(dot + 1);

    if (leaf == "bn1") {
        add(parent + "conv1");
    } else if (leaf == "bn2") {
        add(parent + "conv2");
    } else if (leaf == "bn3") {
        add(parent + "conv3");
    } else if (leaf == "bn") {
        add(parent + "conv");
    }

    const bool numeric =
        !leaf.empty() &&
        std::all_of(leaf.begin(), leaf.end(),
                    [](unsigned char ch) { return ch >= '0' && ch <= '9'; });
    if (numeric) {
        try {
            const int index = std::stoi(leaf);
            if (index > 0) add(parent + std::to_string(index - 1));
        } catch (const std::exception&) {
            // Absurd index: convention simply yields no candidate.
        }
    }

    for (const std::string& candidate : candidates) {
        if (hw.tensors.contains(candidate + ".weight")) return candidate;
    }
    std::string tried;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (i != 0) tried += ", ";
        tried += "'" + candidates[i] + ".weight'";
    }
    fail(path, "cannot fuse BatchNorm '" + bn_prefix +
                   "': no preceding Conv2d found (tried " + tried + ")");
}

// Folds y = gamma*(conv(x)-mean)/sqrt(var+eps)+beta into the conv:
//   W'[oc] = scale[oc]*W[oc],  b'[oc] = beta[oc] + scale[oc]*(b[oc]-mean[oc])
// with scale = gamma/sqrt(var+eps), computed in FP32 and rounded to FP16.
// Regular Conv2d weights scale on dim 0; a ConvTranspose2d-like layout
// [in,out,kh,kw] scales on dim 1. Creates the conv bias when absent
// (all encoder convs here are bias-free) and drops every BN tensor.
void fuse_batchnorms(HostWeights& hw, float eps, const std::filesystem::path& path) {
    constexpr std::string_view kRunningMean = ".running_mean";
    std::vector<std::string> bn_prefixes;
    for (const std::string& name : hw.order) {
        if (ends_with(name, kRunningMean)) {
            bn_prefixes.push_back(name.substr(0, name.size() - kRunningMean.size()));
        }
    }

    for (const std::string& prefix : bn_prefixes) {
        const std::string mean_name = prefix + ".running_mean";
        const std::string var_name = prefix + ".running_var";
        const auto mean_it = hw.tensors.find(mean_name);
        const auto var_it = hw.tensors.find(var_name);
        if (mean_it == hw.tensors.end()) {
            fail(path, "cannot fuse BatchNorm '" + prefix + "': missing '" +
                           mean_name + "'");
        }
        if (var_it == hw.tensors.end()) {
            fail(path, "cannot fuse BatchNorm '" + prefix + "': missing '" +
                           var_name + "'");
        }
        if (mean_it->second.shape.size() != 1 || mean_it->second.shape[0] <= 0) {
            fail(path, "BatchNorm '" + prefix + "': running_mean must be 1-D, got " +
                           shape_to_string(mean_it->second.shape));
        }
        const std::size_t channels =
            static_cast<std::size_t>(mean_it->second.shape[0]);
        if (var_it->second.shape.size() != 1 ||
            static_cast<std::size_t>(var_it->second.shape[0]) != channels) {
            fail(path, "BatchNorm '" + prefix + "': running_var shape " +
                           shape_to_string(var_it->second.shape) +
                           " != running_mean shape " +
                           shape_to_string(mean_it->second.shape));
        }
        const std::vector<float> gamma =
            read_bn_param(hw, prefix + ".weight", channels, 1.0f, prefix, path);
        const std::vector<float> beta =
            read_bn_param(hw, prefix + ".bias", channels, 0.0f, prefix, path);
        const std::vector<float> mean =
            read_bn_param(hw, prefix + ".running_mean", channels, 0.0f, prefix, path);
        const std::vector<float> var =
            read_bn_param(hw, prefix + ".running_var", channels, 0.0f, prefix, path);

        const std::string conv = resolve_conv_prefix(hw, prefix, path);
        HostTensor& weight = hw.tensors.at(conv + ".weight");
        if (weight.shape.empty()) {
            fail(path, "cannot fuse BatchNorm '" + prefix + "': '" + conv +
                           ".weight' is a scalar");
        }
        int scaled_dim = -1;
        if (weight.shape[0] == static_cast<int>(channels)) {
            scaled_dim = 0;
        } else if (weight.shape.size() >= 2 &&
                   weight.shape[1] == static_cast<int>(channels)) {
            scaled_dim = 1;  // ConvTranspose2d layout [in, out/groups, kh, kw]
        } else {
            fail(path, "cannot fuse BatchNorm '" + prefix + "': conv weight '" +
                           conv + ".weight' shape " +
                           shape_to_string(weight.shape) +
                           " has no dim with BatchNorm channels " +
                           std::to_string(channels));
        }

        std::vector<float> old_bias =
            read_bn_param(hw, conv + ".bias", channels, 0.0f, prefix, path);
        std::vector<float> scale(channels), fused_bias(channels);
        for (std::size_t oc = 0; oc < channels; ++oc) {
            scale[oc] = gamma[oc] / std::sqrt(var[oc] + eps);
            fused_bias[oc] = beta[oc] + scale[oc] * (old_bias[oc] - mean[oc]);
        }

        const std::size_t numel = weight.data.size();
        if (scaled_dim == 0) {
            const std::size_t per_channel = numel / channels;
            for (std::size_t i = 0; i < numel; ++i) {
                const std::size_t oc = i / per_channel;
                weight.data[i] = __float2half(__half2float(weight.data[i]) * scale[oc]);
            }
        } else {
            if (weight.shape.size() != 4) {
                fail(path, "cannot fuse BatchNorm '" + prefix +
                               "': transposed conv weight must be 4-D, got " +
                               shape_to_string(weight.shape));
            }
            const std::size_t per_channel =
                static_cast<std::size_t>(weight.shape[2]) *
                static_cast<std::size_t>(weight.shape[3]);
            for (std::size_t i = 0; i < numel; ++i) {
                const std::size_t oc = (i / per_channel) % channels;
                weight.data[i] = __float2half(__half2float(weight.data[i]) * scale[oc]);
            }
        }

        std::vector<__half> fused_bias_half(channels);
        for (std::size_t oc = 0; oc < channels; ++oc) {
            fused_bias_half[oc] = __float2half(fused_bias[oc]);
        }
        const std::string bias_name = conv + ".bias";
        if (hw.tensors.contains(bias_name)) {
            hw.tensors.at(bias_name).data = std::move(fused_bias_half);
        } else {
            HostTensor bias;
            bias.name = bias_name;
            bias.shape = {static_cast<int>(channels)};
            bias.data = std::move(fused_bias_half);
            const auto weight_pos =
                std::find(hw.order.begin(), hw.order.end(), conv + ".weight");
            hw.tensors.emplace(bias_name, std::move(bias));
            if (weight_pos == hw.order.end()) {
                hw.order.push_back(bias_name);
            } else {
                hw.order.insert(weight_pos + 1, bias_name);
            }
        }

        for (const char* suffix :
             {".weight", ".bias", ".running_mean", ".running_var",
              ".num_batches_tracked"}) {
            hw.tensors.erase(prefix + suffix);
        }
        ++hw.fused;
    }

    hw.order.erase(std::remove_if(hw.order.begin(), hw.order.end(),
                                  [&hw](const std::string& name) {
                                      return hw.tensors.find(name) == hw.tensors.end();
                                  }),
                   hw.order.end());
}

HostWeights load_host_weights(const std::filesystem::path& path, LoadOptions options) {
    if (!(options.bn_eps >= 0.0f)) {  // also rejects NaN
        throw std::invalid_argument("weights_loader: bn_eps must be >= 0");
    }
    HostWeights hw = parse_file(path);
    hw.source_count = hw.tensors.size();
    if (options.fuse_batchnorm) fuse_batchnorms(hw, options.bn_eps, path);
    return hw;
}

std::size_t aligned_bytes(std::size_t numel) {
    return detail::align_up(numel * sizeof(__half), GpuArena::kAlignment);
}

}  // namespace

std::size_t weights_arena_bytes(const std::filesystem::path& path, LoadOptions options) {
    const HostWeights hw = load_host_weights(path, options);
    std::size_t total = 0;
    for (const std::string& name : hw.order) {
        const std::size_t chunk = aligned_bytes(hw.tensors.at(name).data.size());
        if (total > std::numeric_limits<std::size_t>::max() - chunk) {
            throw std::overflow_error("weights_arena_bytes: size overflow");
        }
        total += chunk;
    }
    return total;
}

void WeightStore::load(const std::filesystem::path& path, GpuArena& arena,
                       LoadOptions options) {
    if (arena_ != nullptr) {
        throw std::logic_error(
            "WeightStore: already loaded; create a new WeightStore per load");
    }
    HostWeights hw = load_host_weights(path, options);

    TensorMap tensors;
    tensors.reserve(hw.order.size());
    std::vector<std::string> names;
    names.reserve(hw.order.size());
    for (const std::string& name : hw.order) {
        const HostTensor& host = hw.tensors.at(name);
        GpuTensor gpu = arena.alloc_tensor(
            std::span<const int>(host.shape.data(), host.shape.size()));
        if (gpu.bytes() != host.data.size() * sizeof(__half)) {
            throw std::runtime_error("weights_loader: internal size mismatch for '" +
                                     name + "'");
        }
        if (gpu.bytes() > 0) {
            CUDA_CHECK(cudaMemcpy(gpu.data, host.data.data(), gpu.bytes(),
                                  cudaMemcpyHostToDevice));
        }
        names.push_back(name);
        tensors.emplace(name, gpu);
    }

    arena_ = &arena;
    tensors_ = std::move(tensors);
    names_ = std::move(names);
    source_tensors_ = hw.source_count;
    fused_batchnorms_ = hw.fused;
}

}  // namespace manga