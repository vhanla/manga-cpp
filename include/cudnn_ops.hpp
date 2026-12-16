#pragma once

// cuDNN FP16 convolution/pooling operators for sm_75 (Turing Tensor Cores).
// Descriptors and the chosen forward algorithm are cached per problem shape
// in CudnnContext, so algorithm search runs once per shape, not per image.

#include "tensor.hpp"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <cublas_v2.h>
#include <cudnn.h>

#ifndef CUDNN_CHECK
#define CUDNN_CHECK(expr)                                                    \
    do {                                                                     \
        const cudnnStatus_t status_ = (expr);                                \
        if (status_ != CUDNN_STATUS_SUCCESS) {                               \
            throw std::runtime_error(                                        \
                std::string(__FILE__) + ":" + std::to_string(__LINE__) +     \
                " CUDNN_CHECK failed: " + cudnnGetErrorString(status_) +     \
                " [" #expr "]");                                             \
        }                                                                    \
    } while (0)
#endif

namespace manga {

enum class Activation { None, ReLU };

struct ConvParams {
    int pad_h = 0;
    int pad_w = 0;
    int stride_h = 1;
    int stride_w = 1;
    int dilation_h = 1;
    int dilation_w = 1;
    int groups = 1;
    Activation activation = Activation::None;  // fused via cuDNN when ReLU
};

// Cached cuDNN problem: descriptors + algorithm for one
// (input shape, filter shape, pad/stride/dilation/groups, activation, bias?).
struct ConvKey {
    int n = 0, cin = 0, h = 0, w = 0;
    int cout = 0, kh = 0, kw = 0;
    int pad_h = 0, pad_w = 0, stride_h = 1, stride_w = 1;
    int dilation_h = 1, dilation_w = 1, groups = 1;
    int activation = 0;  // Activation enum as int
    int has_bias = 0;
    bool operator==(const ConvKey&) const = default;
};
struct ConvKeyHash {
    std::size_t operator()(const ConvKey& k) const noexcept {
        // FNV-1a style mix over the key fields.
        std::size_t hash = 1469598103934665603ull;
        const auto mix = [&hash](int v) {
            hash ^= static_cast<std::size_t>(static_cast<unsigned>(v));
            hash *= 1099511628211ull;
        };
        mix(k.n); mix(k.cin); mix(k.h); mix(k.w); mix(k.cout); mix(k.kh);
        mix(k.kw); mix(k.pad_h); mix(k.pad_w); mix(k.stride_h); mix(k.stride_w);
        mix(k.dilation_h); mix(k.dilation_w); mix(k.groups); mix(k.activation);
        mix(k.has_bias);
        return hash;
    }
};
struct ConvCacheEntry {
    cudnnTensorDescriptor_t in_desc = nullptr;
    cudnnTensorDescriptor_t out_desc = nullptr;
    cudnnFilterDescriptor_t filter_desc = nullptr;
    cudnnConvolutionDescriptor_t conv_desc = nullptr;
    cudnnTensorDescriptor_t bias_desc = nullptr;      // null when no bias
    cudnnActivationDescriptor_t act_desc = nullptr;
    cudnnConvolutionFwdAlgo_t algo = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    std::size_t workspace_needed = 0;
    int winner = 0;  // 0 = cuDNN algorithm above, 1 = grouped_conv3x3 kernel
    float cudnn_us = 0.0f, custom_us = 0.0f;
};

// Persistent (on-disk) record per ConvKey: chosen cuDNN algorithm enum,
// winner kind, its workspace need, and the measured micro-times that
// decided the winner (custom_us stays 0 when not applicable).
struct AlgoCacheEntry {
    int algo = 0;
    int winner = 0;
    std::size_t workspace_needed = 0;
    float cudnn_us = 0.0f;
    float custom_us = 0.0f;
};

// RAII owner of the cuDNN handle, one reusable workspace carved from the
// GpuArena, and the convolution descriptor/algorithm cache. Non-movable:
// construct it in place (member) after the persistent weights are loaded.
class CudnnContext {
public:
    static constexpr std::size_t kDefaultWorkspaceBytes = 32u * 1024 * 1024;

    // algo_cache_path: when non-empty and not retune, algorithms persisted
    // by a previous process (validated against cuDNN version + GPU name)
    // are loaded instead of re-running cudnnFindConvolutionForwardAlgorithm.
    // Newly tuned shapes are appended and saved back after each discovery.
    explicit CudnnContext(GpuArena& arena,
                          std::size_t workspace_bytes = kDefaultWorkspaceBytes,
                          const std::filesystem::path& algo_cache_path = {},
                          bool retune_algo_cache = false);
    ~CudnnContext();
    CudnnContext(const CudnnContext&) = delete;
    CudnnContext& operator=(const CudnnContext&) = delete;
    CudnnContext(CudnnContext&&) = delete;
    CudnnContext& operator=(CudnnContext&&) = delete;

    cudnnHandle_t handle() noexcept { return handle_; }
    void* workspace() noexcept { return workspace_; }
    std::size_t workspace_size() const noexcept { return workspace_size_; }
    std::size_t cached_convolutions() const noexcept { return cache_.size(); }
    std::size_t disk_cached_algorithms() const noexcept { return disk_.size(); }
    const std::filesystem::path& algo_cache_path() const noexcept {
        return algo_cache_path_;
    }

private:
    friend void conv2d_fp16(CudnnContext&, const GpuTensor&, const GpuTensor&,
                            const GpuTensor*, GpuTensor&, const ConvParams&,
                            cudaStream_t);
    void destroy_entry(ConvCacheEntry& entry) noexcept;
    // Dense 3x3 stride-1/pad-1 path: tiled im2col + cuBLAS FP16 GEMM
    // (winner==2). Lazily allocates its im2col scratch from the arena.
    void run_cublas_conv(const GpuTensor& input, const GpuTensor& weight,
                         const GpuTensor* bias, GpuTensor& output,
                         const ConvParams& params, cudaStream_t stream);
    bool load_algo_cache();
    void save_algo_cache() const;

    cudnnHandle_t handle_ = nullptr;
    GpuArena* arena_ = nullptr;
    void* workspace_ = nullptr;
    std::size_t workspace_size_ = 0;
    std::unordered_map<ConvKey, ConvCacheEntry, ConvKeyHash> cache_;
    std::unordered_map<ConvKey, AlgoCacheEntry, ConvKeyHash> disk_;
    std::filesystem::path algo_cache_path_;
    cublasHandle_t cublas_ = nullptr;
    __half* cublas_scratch_ = nullptr;
    cudaStream_t cublas_stream_ = nullptr;  // last stream set on the handle
};

// y = Act(conv(x, W) + bias). All tensors NCHW FP16; weight layout is
// [cout, cin/groups, kh, kw]. CUDNN_TENSOR_OP_MATH + CUDNN_DATA_HALF so
// sm_75 dispatches mma.sync Tensor Core kernels. `bias` may be nullptr
// (bias-free convs, e.g. ResNeXt bottlenecks). Activation::ReLU is fused
// through cudnnConvolutionBiasActivationForward; LeakyReLU has no cuDNN
// mode and is applied by the caller with leaky_relu_fp16().
void conv2d_fp16(CudnnContext& ctx, const GpuTensor& input, const GpuTensor& weight,
                 const GpuTensor* bias, GpuTensor& output,
                 const ConvParams& params = {}, cudaStream_t stream = 0);

// y = maxpool(x) with cudnn pooling (stem-style 3x3/stride2/pad1 by default
// arguments at the call site). Descriptors are built per call: pooling is
// not on the hot path of this graph (see colorizer.cpp note on the stem).
void maxpool2d_fp16(CudnnContext& ctx, const GpuTensor& input, GpuTensor& output,
                    int kernel_h, int kernel_w, int pad_h, int pad_w, int stride_h,
                    int stride_w, cudaStream_t stream = 0);

}  // namespace manga