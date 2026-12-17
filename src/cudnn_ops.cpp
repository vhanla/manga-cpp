// Classic cuDNN API (deprecated in 9.x in favour of the graph API, still
// fully functional). Algorithm choice uses the _v7 heuristic query (no
// benchmarking run) filtered by the reusable workspace, then cached.

#include "cudnn_ops.hpp"

#include "grouped_conv_hfma2.cuh"
#include "kernels.cuh"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <utility>

namespace manga {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("cudnn_ops: " + msg);
}

void require_4d(const GpuTensor& t, const char* what) {
    if (t.ndim != 4 || t.data == nullptr) {
        fail(std::string(what) + " must be a non-empty 4-D NCHW tensor");
    }
}

int conv_out_dim(int in, int kernel, int pad, int stride, int dilation,
                 const char* what) {
    const int out = (in + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1;
    if (out <= 0) fail(std::string(what) + ": non-positive output size");
    return out;
}

cudnnTensorDescriptor_t make_tensor_desc(const GpuTensor& t, const char* what) {
    require_4d(t, what);
    cudnnTensorDescriptor_t desc = nullptr;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
    const std::array<int, 4> dims{t.n, t.c, t.h, t.w};
    try {
        CUDNN_CHECK(cudnnSetTensorNdDescriptorEx(desc, CUDNN_TENSOR_NCHW,
                                                 CUDNN_DATA_HALF, 4, dims.data()));
    } catch (...) {
        cudnnDestroyTensorDescriptor(desc);
        throw;
    }
    return desc;
}

cudnnFilterDescriptor_t make_filter_desc(const GpuTensor& weight) {
    require_4d(weight, "conv weight");
    cudnnFilterDescriptor_t desc = nullptr;
    CUDNN_CHECK(cudnnCreateFilterDescriptor(&desc));
    const std::array<int, 4> dims{weight.shape[0], weight.shape[1], weight.shape[2],
                                  weight.shape[3]};
    try {
        CUDNN_CHECK(cudnnSetFilterNdDescriptor(desc, CUDNN_DATA_HALF,
                                               CUDNN_TENSOR_NCHW, 4, dims.data()));
    } catch (...) {
        cudnnDestroyFilterDescriptor(desc);
        throw;
    }
    return desc;
}

}  // namespace

CudnnContext::CudnnContext(GpuArena& arena, std::size_t workspace_bytes,
                           const std::filesystem::path& algo_cache_path,
                           bool retune_algo_cache)
    : arena_(&arena),
      workspace_size_(workspace_bytes),
      algo_cache_path_(algo_cache_path) {
    CUDNN_CHECK(cudnnCreate(&handle_));
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
        cudnnDestroy(handle_);
        handle_ = nullptr;
        throw std::runtime_error("cudnn_ops: cublasCreate failed");
    }
    try {
        if (workspace_bytes > 0) {
            workspace_ = arena.alloc_bytes(workspace_bytes);
        }
        // Pre-allocate the cuBLAS im2col scratch NOW, at a fixed arena
        // offset. Allocating it lazily inside a forward pass would shift
        // every later arena allocation between graph warmup and capture,
        // and CUDA-graph replay would then read/write wrong buffers.
        cublas_scratch_ = arena.alloc_bytes(64ull * 1024 * 1024);
        if (!algo_cache_path_.empty() && !retune_algo_cache) {
            (void)load_algo_cache();
        }
    } catch (...) {
        cublasDestroy(cublas_);
        cublas_ = nullptr;
        cudnnDestroy(handle_);
        handle_ = nullptr;
        throw;
    }
}

namespace {

std::string algo_cache_gpu_name() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return {};
    cudaDeviceProp props{};
    if (cudaGetDeviceProperties(&props, device) != cudaSuccess) return {};
    return props.name;
}

bool stream_is_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) return false;
    return status != cudaStreamCaptureStatusNone;
}

// Mean microseconds per call over 'reps' (after one warmup call).
float bench_us(const std::function<void()>& fn, cudaStream_t stream, int reps) {
    cudaEvent_t begin = nullptr, end = nullptr;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    fn();
    CUDA_CHECK(cudaEventRecord(begin, stream));
    for (int i = 0; i < reps; ++i) fn();
    CUDA_CHECK(cudaEventRecord(end, stream));
    CUDA_CHECK(cudaEventSynchronize(end));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
    return ms * 1000.0f / static_cast<float>(reps);
}

std::array<std::int32_t, 16> key_to_array(const ConvKey& k) {
    return {k.n, k.cin, k.h, k.w, k.cout, k.kh, k.kw, k.pad_h,
            k.pad_w, k.stride_h, k.stride_w, k.dilation_h, k.dilation_w,
            k.groups, k.activation, k.has_bias};
}
ConvKey array_to_key(const std::array<std::int32_t, 16>& a) {
    return ConvKey{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                   a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]};
}

}  // namespace

bool CudnnContext::load_algo_cache() {
    std::ifstream in(algo_cache_path_, std::ios::binary);
    if (!in) return false;
    const auto read_exact = [&in](void* dst, std::size_t bytes) {
        return static_cast<bool>(
            in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes)));
    };
    char magic[4] = {};
    std::uint32_t format = 0, cudnn_version = 0, count = 0;
    char gpu[128] = {};
    if (!read_exact(magic, 4) || !read_exact(&format, 4) ||
        !read_exact(&cudnn_version, 4) || !read_exact(gpu, 128) ||
        !read_exact(&count, 4)) {
        return false;
    }
    std::string expected_gpu(128, '\0');
    const std::string actual_gpu = algo_cache_gpu_name();
    std::memcpy(expected_gpu.data(), actual_gpu.c_str(),
                std::min<std::size_t>(actual_gpu.size(), 127));
    if (std::memcmp(magic, "MCAC", 4) != 0 || format != 1 ||
        cudnn_version != static_cast<std::uint32_t>(cudnnGetVersion()) ||
        std::memcmp(gpu, expected_gpu.data(), 128) != 0) {
        std::fprintf(stderr,
                     "cudnn algo cache ignored (version/hardware mismatch): %s\n",
                     algo_cache_path_.string().c_str());
        return false;
    }
    disk_.clear();
    for (std::uint32_t i = 0; i < count; ++i) {
        std::array<std::int32_t, 16> key_arr{};
        std::int32_t algo = 0, winner = 0;
        std::uint64_t ws = 0;
        float cudnn_us = 0.0f, custom_us = 0.0f;
        if (!read_exact(key_arr.data(), sizeof(key_arr)) ||
            !read_exact(&algo, 4) || !read_exact(&winner, 4) ||
            !read_exact(&ws, 8) || !read_exact(&cudnn_us, 4) ||
            !read_exact(&custom_us, 4)) {
            disk_.clear();
            return false;
        }
        disk_[array_to_key(key_arr)] = AlgoCacheEntry{
            algo, winner, static_cast<std::size_t>(ws), cudnn_us, custom_us};
    }
    return true;
}

void CudnnContext::save_algo_cache() const {
    if (algo_cache_path_.empty()) return;
    std::filesystem::path tmp = algo_cache_path_;
    tmp += ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    const auto write_exact = [&out](const void* src, std::size_t bytes) {
        out.write(reinterpret_cast<const char*>(src),
                  static_cast<std::streamsize>(bytes));
    };
    const std::uint32_t format = 1;
    const std::uint32_t cudnn_version =
        static_cast<std::uint32_t>(cudnnGetVersion());
    const std::uint32_t count = static_cast<std::uint32_t>(disk_.size());
    char gpu[128] = {};
    const std::string gpu_name = algo_cache_gpu_name();
    std::memcpy(gpu, gpu_name.c_str(), std::min<std::size_t>(gpu_name.size(), 127));
    write_exact("MCAC", 4);
    write_exact(&format, 4);
    write_exact(&cudnn_version, 4);
    write_exact(gpu, 128);
    write_exact(&count, 4);
    for (const auto& [key, entry] : disk_) {
        const auto key_arr = key_to_array(key);
        const std::int32_t algo = entry.algo;
        const std::int32_t winner = entry.winner;
        const std::uint64_t ws = entry.workspace_needed;
        write_exact(key_arr.data(), sizeof(key_arr));
        write_exact(&algo, 4);
        write_exact(&winner, 4);
        write_exact(&ws, 8);
        write_exact(&entry.cudnn_us, 4);
        write_exact(&entry.custom_us, 4);
    }
    out.close();
    if (out) {
        std::error_code ec;
        std::filesystem::rename(tmp, algo_cache_path_, ec);
    }
}

void CudnnContext::destroy_entry(ConvCacheEntry& e) noexcept {
    if (e.in_desc != nullptr) cudnnDestroyTensorDescriptor(e.in_desc);
    if (e.out_desc != nullptr) cudnnDestroyTensorDescriptor(e.out_desc);
    if (e.filter_desc != nullptr) cudnnDestroyFilterDescriptor(e.filter_desc);
    if (e.conv_desc != nullptr) cudnnDestroyConvolutionDescriptor(e.conv_desc);
    if (e.bias_desc != nullptr) cudnnDestroyTensorDescriptor(e.bias_desc);
    if (e.act_desc != nullptr) cudnnDestroyActivationDescriptor(e.act_desc);
    e = ConvCacheEntry{};
}

CudnnContext::~CudnnContext() {
    for (auto& [key, entry] : cache_) {
        (void)key;
        destroy_entry(entry);
    }
    cache_.clear();
    if (cublas_ != nullptr) cublasDestroy(cublas_);
    if (handle_ != nullptr) cudnnDestroy(handle_);
}

void conv2d_fp16(CudnnContext& ctx, const GpuTensor& input, const GpuTensor& weight,
                 const GpuTensor* bias, GpuTensor& output, const ConvParams& params,
                 cudaStream_t stream) {
    require_4d(input, "conv input");
    require_4d(weight, "conv weight");
    require_4d(output, "conv output");
    if (params.stride_h <= 0 || params.stride_w <= 0 || params.dilation_h <= 0 ||
        params.dilation_w <= 0 || params.groups <= 0 || params.pad_h < 0 ||
        params.pad_w < 0) {
        fail("invalid conv params (stride/dilation/groups must be > 0, pad >= 0)");
    }
    // OIHW weight: [cout, cin/groups, kh, kw]
    if (weight.shape[1] * params.groups != input.c) {
        fail("conv weight in-channels/groups does not match input channels");
    }
    if (bias != nullptr && (bias->ndim != 1 || bias->shape[0] != output.c)) {
        fail("conv bias must be 1-D with size == output channels");
    }
    const int out_h = conv_out_dim(input.h, weight.shape[2], params.pad_h,
                                   params.stride_h, params.dilation_h, "conv");
    const int out_w = conv_out_dim(input.w, weight.shape[3], params.pad_w,
                                   params.stride_w, params.dilation_w, "conv");
    if (output.n != input.n || output.c != weight.shape[0] || output.h != out_h ||
        output.w != out_w) {
        fail("conv output shape mismatch: expected [1," +
             std::to_string(weight.shape[0]) + "," + std::to_string(out_h) + "," +
             std::to_string(out_w) + "]-style dims, got c=" +
             std::to_string(output.c) + " h=" + std::to_string(output.h) +
             " w=" + std::to_string(output.w));
    }
    if (input.data == output.data) {
        fail("conv input and output must not alias (cuDNN forbids in-place conv)");
    }

    const ConvKey key{input.n, input.c, input.h, input.w, weight.shape[0],
                      weight.shape[2], weight.shape[3], params.pad_h, params.pad_w,
                      params.stride_h, params.stride_w, params.dilation_h,
                      params.dilation_w, params.groups,
                      static_cast<int>(params.activation), bias != nullptr ? 1 : 0};
    // cuDNN execution for a prepared entry (status returned, not thrown,
    // so the micro-benchmark below can reuse it verbatim).
    const auto run_cudnn = [&ctx, &input, &weight, bias, &output, &params,
                            stream](const ConvCacheEntry& entry) {
        // Always bind the handle to the requested stream (including the
        // legacy default): after a CUDA-graph capture the handle points at
        // the capture stream, and skipping this for stream==0 would run
        // fallback convolutions unordered against pack/LAB kernels.
        CUDNN_CHECK(cudnnSetStream(ctx.handle(), stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;  // alpha2 for z (=y): cuDNN 9 rejects null z
        // The fused op requires a bias tensor on cuDNN 9; bias-free convs
        // (tunnel bottlenecks) go through the plain entry point.
        cudnnStatus_t status;
        if (bias != nullptr) {
            status = cudnnConvolutionBiasActivationForward(
                ctx.handle(), &alpha, entry.in_desc, input.data, entry.filter_desc,
                weight.data, entry.conv_desc, entry.algo, ctx.workspace(),
                entry.workspace_needed, &beta, entry.out_desc, output.data,
                entry.bias_desc, bias->data, entry.act_desc, entry.out_desc,
                output.data);
        } else {
            status = cudnnConvolutionForward(
                ctx.handle(), &alpha, entry.in_desc, input.data, entry.filter_desc,
                weight.data, entry.conv_desc, entry.algo, ctx.workspace(),
                entry.workspace_needed, &beta, entry.out_desc, output.data);
            if (status == CUDNN_STATUS_SUCCESS &&
                params.activation == Activation::ReLU) {
                status = cudnnActivationForward(ctx.handle(), entry.act_desc, &alpha,
                                                entry.out_desc, output.data, &beta,
                                                entry.out_desc, output.data);
            }
        }
        return status;
    };

    auto it = ctx.cache_.find(key);
    if (it == ctx.cache_.end()) {
        ConvCacheEntry entry;
        try {
            entry.in_desc = make_tensor_desc(input, "conv input");
            entry.out_desc = make_tensor_desc(output, "conv output");
            entry.filter_desc = make_filter_desc(weight);

            CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&entry.conv_desc));
            const std::array<int, 2> pads{params.pad_h, params.pad_w};
            const std::array<int, 2> strides{params.stride_h, params.stride_w};
            const std::array<int, 2> dilations{params.dilation_h, params.dilation_w};
            // cuDNN 9: kernel size comes from the filter descriptor; groups
            // are set separately (arrayLength = nbDims - 2).
            CUDNN_CHECK(cudnnSetConvolutionNdDescriptor(
                entry.conv_desc, 2, pads.data(), strides.data(), dilations.data(),
                CUDNN_CROSS_CORRELATION, CUDNN_DATA_HALF));
            CUDNN_CHECK(cudnnSetConvolutionGroupCount(entry.conv_desc,
                                                      params.groups));
            // Tensor Core math on Turing (sm_75).
            CUDNN_CHECK(cudnnSetConvolutionMathType(entry.conv_desc,
                                                    CUDNN_TENSOR_OP_MATH));

            CUDNN_CHECK(cudnnCreateActivationDescriptor(&entry.act_desc));
            const cudnnActivationMode_t mode =
                params.activation == Activation::ReLU ? CUDNN_ACTIVATION_RELU
                                                      : CUDNN_ACTIVATION_IDENTITY;
            CUDNN_CHECK(cudnnSetActivationDescriptor(entry.act_desc, mode,
                                                     CUDNN_PROPAGATE_NAN, 0.0));

            if (bias != nullptr) {
                CUDNN_CHECK(cudnnCreateTensorDescriptor(&entry.bias_desc));
                const std::array<int, 4> bias_dims{1, output.c, 1, 1};
                CUDNN_CHECK(cudnnSetTensorNdDescriptorEx(entry.bias_desc,
                                                         CUDNN_TENSOR_NCHW,
                                                         CUDNN_DATA_HALF, 4,
                                                         bias_dims.data()));
            }

            const auto disk_it = ctx.disk_.find(key);
            if (disk_it != ctx.disk_.end()) {
                // Persisted winner from a previous process: no Find.
                entry.algo =
                    static_cast<cudnnConvolutionFwdAlgo_t>(disk_it->second.algo);
                entry.workspace_needed = disk_it->second.workspace_needed;
                entry.winner = disk_it->second.winner;
                entry.cudnn_us = disk_it->second.cudnn_us;
                entry.custom_us = disk_it->second.custom_us;
            } else {
                // Benchmarked search (once per shape, then persisted):
                // Find runs the candidate kernels and reports measured
                // times. (NHWC was measured to have zero viable FP16
                // algorithms on this TU116/GTX 1650 driver -- no Tensor
                // Cores -- so the graph stays NCHW.)
                std::array<cudnnConvolutionFwdAlgoPerf_t, 8> perf{};
                int returned = 0;
                // Always bind the handle to the requested stream (including
                // the legacy default): after a CUDA-graph capture the handle
                // points at the capture stream, and skipping this for
                // stream==0 would run fallback convolutions unordered
                // against pack/LAB kernels.
                CUDNN_CHECK(cudnnSetStream(ctx.handle(), stream));
                cudnnStatus_t find_status = cudnnFindConvolutionForwardAlgorithm(
                    ctx.handle(), entry.in_desc, entry.filter_desc, entry.conv_desc,
                    entry.out_desc, static_cast<int>(perf.size()), &returned,
                    perf.data());
                if (find_status != CUDNN_STATUS_SUCCESS) {
                    // Benchmarking Find allocates candidate workspaces
                    // internally and can fail with
                    // INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED when the
                    // arena + desktop leave little free VRAM (observed on
                    // first 1024packed / square shapes). The preset
                    // heuristic query allocates nothing: fall back to it
                    // and let the selection + validation below decide.
                    returned = 0;
                    const cudnnStatus_t heur_status =
                        cudnnGetConvolutionForwardAlgorithm_v7(
                            ctx.handle(), entry.in_desc, entry.filter_desc,
                            entry.conv_desc, entry.out_desc,
                            static_cast<int>(perf.size()), &returned, perf.data());
                    if (heur_status != CUDNN_STATUS_SUCCESS || returned <= 0) {
                        fail(std::string("cuDNN algorithm search failed: find=") +
                             cudnnGetErrorString(find_status) + " heuristic=" +
                             cudnnGetErrorString(heur_status));
                    }
                    for (int i = 0; i < returned; ++i) perf[i].time = 0.0f;
                }
                bool found = false;
                // GEMM-family only: the fused bias op rejects other
                // families, and IMPLICIT_PRECOMP_GEMM entries fail with
                // BAD_PARAM at execution time on grouped/dilated convs
                // (even given a large workspace) despite Find reporting
                // success -- never select it.
                for (int pass = 0; pass < 2 && !found; ++pass) {
                    for (int i = 0; i < returned; ++i) {
                        const bool gemm_family =
                            perf[i].algo ==
                                CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM ||
                            perf[i].algo == CUDNN_CONVOLUTION_FWD_ALGO_GEMM;
                        if (pass == 0 && !gemm_family) continue;
                        if (perf[i].algo ==
                            CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM) {
                            continue;
                        }
                        if (perf[i].status == CUDNN_STATUS_SUCCESS &&
                            perf[i].memory <= ctx.workspace_size_) {
                            entry.algo = perf[i].algo;
                            entry.workspace_needed = perf[i].memory;
                            entry.cudnn_us = perf[i].time * 1000.0f;
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    std::size_t smallest = std::numeric_limits<std::size_t>::max();
                    for (int i = 0; i < returned; ++i) {
                        if (perf[i].status == CUDNN_STATUS_SUCCESS &&
                            perf[i].memory < smallest) {
                            smallest = perf[i].memory;
                        }
                    }
                    fail("no cuDNN convolution algorithm fits the " +
                         std::to_string(ctx.workspace_size_) +
                         "-byte workspace (smallest success needs " +
                         std::to_string(smallest) + " bytes, returned=" +
                         std::to_string(returned) + ") for in=[1," +
                         std::to_string(input.c) + "," +
                         std::to_string(input.h) + "," +
                         std::to_string(input.w) + "] w=[" +
                         std::to_string(weight.shape[0]) + "," +
                         std::to_string(weight.shape[3]) + "," +
                         std::to_string(weight.shape[1]) + "x" +
                         std::to_string(weight.shape[2]) + "] groups=" +
                         std::to_string(params.groups));
                }
                // Micro-benchmark the custom grouped kernel against the
                // cuDNN winner on this very problem (never during graph
                // capture; warmup runs uncaptured) and persist the winner.
                const bool custom_ok = grouped_conv3x3_applicable(
                    input.c, output.c, weight.shape[2], weight.shape[3],
                    params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                    params.dilation_h, params.dilation_w, params.groups);
                const bool cublas_ok =
                    params.groups == 1 && weight.shape[2] == 3 &&
                    weight.shape[3] == 3 && params.stride_h == 1 &&
                    params.stride_w == 1 && params.pad_h == 1 && params.pad_w == 1 &&
                    params.dilation_h == 1 && params.dilation_w == 1;
                if ((custom_ok || cublas_ok) && !stream_is_capturing(stream)) {
                    entry.cudnn_us =
                        bench_us([&]() { (void)run_cudnn(entry); }, stream, 10);
                    float best_custom_us = 0.0f;
                    int best_winner = 0;
                    if (custom_ok) {
                        const auto run_custom = [&]() {
                            grouped_conv3x3_hfma2_fp16(
                                input, weight, bias, output, params.dilation_h,
                                params.activation == Activation::ReLU, params.groups,
                                stream);
                        };
                        best_custom_us = bench_us(run_custom, stream, 10);
                        best_winner = 1;
                    }
                    if (cublas_ok) {
                        const float cublas_us = bench_us(
                            [&]() {
                                ctx.run_cublas_conv(input, weight, bias, output, params,
                                                    stream);
                            },
                            stream, 3);  // slow path here; 3 reps enough
                        if (best_winner == 0 || cublas_us < best_custom_us) {
                            best_custom_us = cublas_us;
                            best_winner = 2;
                        }
                    }
                    entry.custom_us = best_custom_us;
                    entry.winner =
                        (best_winner != 0 && best_custom_us < entry.cudnn_us)
                            ? best_winner
                            : 0;
                }
                std::fprintf(stderr,
                             "tune in=[1,%d,%d,%d] w=[%d,%d,%dx%d] g=%d dil=%d "
                             "cudnn=%.1fus custom=%.1fus winner=%d\n",
                             input.c, input.h, input.w, weight.shape[0],
                             weight.shape[1], weight.shape[2], weight.shape[3],
                             params.groups, params.dilation_h, entry.cudnn_us,
                             entry.custom_us, entry.winner);
                ctx.disk_[key] = AlgoCacheEntry{
                    static_cast<int>(entry.algo), entry.winner,
                    entry.workspace_needed, entry.cudnn_us, entry.custom_us};
                ctx.save_algo_cache();
            }
        } catch (...) {
            ctx.destroy_entry(entry);
            throw;
        }
        it = ctx.cache_.emplace(key, entry).first;
    }
    const ConvCacheEntry& entry = it->second;

    if (entry.winner == 2 && params.groups == 1 && weight.shape[2] == 3 &&
        weight.shape[3] == 3 && params.stride_h == 1 && params.stride_w == 1 &&
        params.pad_h == 1 && params.pad_w == 1 && params.dilation_h == 1 &&
        params.dilation_w == 1) {
        ctx.run_cublas_conv(input, weight, bias, output, params, stream);
        return;
    }
    if (entry.winner == 1 &&
        grouped_conv3x3_applicable(input.c, output.c, weight.shape[2],
                                   weight.shape[3], params.stride_h, params.stride_w,
                                   params.pad_h, params.pad_w, params.dilation_h,
                                   params.dilation_w, params.groups)) {
        grouped_conv3x3_hfma2_fp16(input, weight, bias, output,
                                   params.dilation_h,
                                   params.activation == Activation::ReLU,
                                   params.groups, stream);
        return;
    }
    const cudnnStatus_t status = run_cudnn(entry);
    if (status != CUDNN_STATUS_SUCCESS) {
        std::fprintf(stderr,
                     "conv2d_fp16 FAIL in=[%d,%d,%d,%d] w=[%d,%d,%d,%d] "
                     "pad=%d,%d stride=%d,%d dil=%d,%d groups=%d bias=%d act=%d "
                     "algo=%d ws_needed=%zu ws_avail=%zu status=%d\n",
                     input.n, input.c, input.h, input.w, weight.shape[0],
                     weight.shape[1], weight.shape[2], weight.shape[3], params.pad_h,
                     params.pad_w, params.stride_h, params.stride_w, params.dilation_h,
                     params.dilation_w, params.groups, bias != nullptr ? 1 : 0,
                     static_cast<int>(params.activation), static_cast<int>(entry.algo),
                     entry.workspace_needed, ctx.workspace_size(),
                     static_cast<int>(status));
        CUDNN_CHECK(status);
    }
}

void CudnnContext::run_cublas_conv(const GpuTensor& input, const GpuTensor& weight,
                                   const GpuTensor* bias, GpuTensor& output,
                                   const ConvParams& params, cudaStream_t stream) {
    // Scratch for one im2col tile, allocated once from the arena (host bump
    // only, so this is also safe before graph capture completes; warmup
    // performs the allocation before any capture).
    constexpr std::size_t kScratchBytes = 64ull * 1024 * 1024;
    if (cublas_scratch_ == nullptr) {
        cublas_scratch_ = arena_->alloc_bytes(kScratchBytes);
    }
    if (cublas_stream_ != stream) {
        if (cublasSetStream(cublas_, stream) != CUBLAS_STATUS_SUCCESS) {
            fail("cublasSetStream failed");
        }
        cublas_stream_ = stream;
    }
    const int cin = input.c, cout = output.c, hw = input.h * input.w;
    const int kdim = cin * 9;
    long long tile_ll = static_cast<long long>(kScratchBytes / sizeof(__half)) / kdim;
    int tile_cols = static_cast<int>(std::min<long long>(tile_ll, hw));
    tile_cols = std::max(256, (tile_cols / 256) * 256);
    if (tile_cols > hw) tile_cols = hw;
    if (static_cast<std::size_t>(kdim) * tile_cols * sizeof(__half) > kScratchBytes) {
        fail("cublas path: im2col tile exceeds scratch buffer");
    }
    const __half alpha = __float2half(1.0f);
    const __half beta = __float2half(0.0f);
    for (int col0 = 0; col0 < hw; col0 += tile_cols) {
        const int cols = std::min(tile_cols, hw - col0);
        im2col_3x3_fp16(input, cublas_scratch_, col0, cols, stream);
        // Row-major C[M,N] = A[M,K] x B[K,N] via the column-major trick:
        // C^T = B^T x A^T with A^T/B^T being the same bytes read column-major.
        // A (weights, OIHW flat) needs no repacking: row-major [Cout, Cin*9].
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_N, CUBLAS_OP_N, cols, cout, kdim, &alpha,
            cublas_scratch_, CUDA_R_16F, cols, weight.data, CUDA_R_16F, kdim, &beta,
            output.data + col0, CUDA_R_16F, hw, CUBLAS_COMPUTE_16F,
            CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fail(std::string("cublasGemmEx failed: ") + cublasGetStatusString(st));
        }
    }
    if (bias != nullptr || params.activation == Activation::ReLU) {
        conv_bias_epilogue_fp16(output, bias,
                                params.activation == Activation::ReLU, stream);
    }
}

void maxpool2d_fp16(CudnnContext& ctx, const GpuTensor& input, GpuTensor& output,
                    int kernel_h, int kernel_w, int pad_h, int pad_w, int stride_h,
                    int stride_w, cudaStream_t stream) {
    require_4d(input, "pool input");
    require_4d(output, "pool output");
    if (kernel_h <= 0 || kernel_w <= 0 || stride_h <= 0 || stride_w <= 0 ||
        pad_h < 0 || pad_w < 0) {
        fail("invalid pooling params");
    }
    const int out_h = conv_out_dim(input.h, kernel_h, pad_h, stride_h, 1, "pool");
    const int out_w = conv_out_dim(input.w, kernel_w, pad_w, stride_w, 1, "pool");
    if (output.n != input.n || output.c != input.c || output.h != out_h ||
        output.w != out_w) {
        fail("pool output shape mismatch");
    }

    cudnnTensorDescriptor_t in_desc = make_tensor_desc(input, "pool input");
    cudnnTensorDescriptor_t out_desc = nullptr;
    cudnnPoolingDescriptor_t pool_desc = nullptr;
    cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
    try {
        out_desc = make_tensor_desc(output, "pool output");
        CUDNN_CHECK(cudnnCreatePoolingDescriptor(&pool_desc));
        const std::array<int, 2> win{kernel_h, kernel_w};
        const std::array<int, 2> pads{pad_h, pad_w};
        const std::array<int, 2> strides{stride_h, stride_w};
        // nbDims counts spatial dims only (2 for NCHW), like the conv desc.
        CUDNN_CHECK(cudnnSetPoolingNdDescriptor(pool_desc, CUDNN_POOLING_MAX,
                                                CUDNN_NOT_PROPAGATE_NAN, 2, win.data(),
                                                pads.data(), strides.data()));
        CUDNN_CHECK(cudnnSetStream(ctx.handle(), stream));
        const float alpha = 1.0f;
        const float beta = 0.0f;
        status = cudnnPoolingForward(ctx.handle(), pool_desc, &alpha, in_desc,
                                     input.data, &beta, out_desc, output.data);
    } catch (...) {
        if (in_desc != nullptr) cudnnDestroyTensorDescriptor(in_desc);
        if (out_desc != nullptr) cudnnDestroyTensorDescriptor(out_desc);
        if (pool_desc != nullptr) cudnnDestroyPoolingDescriptor(pool_desc);
        throw;
    }
    cudnnDestroyTensorDescriptor(in_desc);
    cudnnDestroyTensorDescriptor(out_desc);
    cudnnDestroyPoolingDescriptor(pool_desc);
    CUDNN_CHECK(status);
}

}  // namespace manga