#pragma once

// Lightweight FP16 GPU tensor + single-allocation VRAM arena (GTX 1650 / sm_75).
//
// Memory discipline: one cudaMalloc at startup, then bump
// allocation only. Zero per-frame cudaMalloc/cudaFree. Activations are
// recycled by rewinding to a Checkpoint taken after the persistent weights.

#include <array>
#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr)                                                     \
    do {                                                                     \
        const cudaError_t err_ = (expr);                                     \
        if (err_ != cudaSuccess) {                                           \
            throw std::runtime_error(std::string(__FILE__) + ":" +           \
                                     std::to_string(__LINE__) +              \
                                     " CUDA_CHECK failed: " +                \
                                     cudaGetErrorString(err_) + " [" #expr \
                                     "]");                                   \
        }                                                                    \
    } while (0)
#endif

namespace manga {

namespace detail {
inline constexpr std::size_t align_up(std::size_t value, std::size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}
}  // namespace detail

// Non-owning view of one FP16 tensor in VRAM. `data` points into a GpuArena.
//
// Canonical descriptor is `shape`/`ndim` (ndim <= 4 covers every tensor in
// this model: NCHW activations, [out,in/groups,kh,kw] conv weights, 1-D
// biases). `n,c,h,w` mirror shape[0..3] for the usual NCHW case; for ndim < 4
// the trailing dims are reported as 1 (e.g. a 1-D bias of size C has
// n=C, c=h=w=1). Always prefer shape/ndim/numel() over n/c/h/w for weights.
struct GpuTensor {
    __half* data = nullptr;
    int n = 0, c = 0, h = 0, w = 0;
    std::array<int, 4> shape{0, 0, 0, 0};
    int ndim = 0;

    GpuTensor() = default;
    GpuTensor(__half* ptr, int n_, int c_, int h_, int w_)
        : data(ptr), n(n_), c(c_), h(h_), w(w_), shape{n_, c_, h_, w_}, ndim(4) {}
    GpuTensor(__half* ptr, std::span<const int> dims) : data(ptr) { init(dims); }

    std::span<const int> dims() const noexcept {
        return {shape.data(), static_cast<std::size_t>(ndim)};
    }
    int dim(int i) const noexcept {
        return (i >= 0 && i < ndim) ? shape[static_cast<std::size_t>(i)] : 0;
    }

    // Element count for a shape; ndim==0 (scalar) counts as 1 element.
    static std::size_t numel_of(std::span<const int> dims) {
        if (dims.size() > 4) {
            throw std::invalid_argument("GpuTensor: ndim > 4 is not supported");
        }
        if (dims.empty()) return 1;
        std::size_t result = 1;
        for (const int d : dims) {
            if (d < 0) throw std::invalid_argument("GpuTensor: negative dim");
            if (d == 0) return 0;
            const auto ud = static_cast<std::size_t>(d);
            if (result > std::numeric_limits<std::size_t>::max() / ud) {
                throw std::overflow_error("GpuTensor: numel overflow");
            }
            result *= ud;
        }
        return result;
    }
    std::size_t numel() const {
        if (ndim == 0) return data != nullptr ? 1 : 0;  // scalar vs empty
        return numel_of(dims());
    }
    std::size_t bytes() const { return numel() * sizeof(__half); }
    bool empty() const { return data == nullptr || numel() == 0; }
    explicit operator bool() const { return !empty(); }

private:
    void init(std::span<const int> dims) {
        if (dims.size() > 4) {
            throw std::invalid_argument("GpuTensor: ndim > 4 is not supported");
        }
        ndim = static_cast<int>(dims.size());
        shape.fill(0);
        for (std::size_t i = 0; i < dims.size(); ++i) {
            if (dims[i] < 0) throw std::invalid_argument("GpuTensor: negative dim");
            shape[i] = dims[i];
        }
        switch (ndim) {
            case 4: n = shape[0]; c = shape[1]; h = shape[2]; w = shape[3]; break;
            case 3: n = shape[0]; c = shape[1]; h = shape[2]; w = 1; break;
            case 2: n = shape[0]; c = shape[1]; h = 1; w = 1; break;
            case 1: n = shape[0]; c = 1; h = 1; w = 1; break;
            default: n = c = h = w = 0; break;  // scalar
        }
    }
};

// Single reusable VRAM arena: one cudaMalloc for the whole capacity, then
// linear bump allocation with 256-byte alignment (Tensor Core friendly).
// Not thread-safe; inference is assumed single-stream/single-threaded here.
class GpuArena {
public:
    static constexpr std::size_t kAlignment = 256;

    struct Checkpoint {
        std::size_t offset = 0;
    };

    explicit GpuArena(std::size_t capacity_bytes) : capacity_(capacity_bytes) {
        if (capacity_bytes == 0) {
            throw std::invalid_argument("GpuArena: capacity must be > 0");
        }
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, capacity_bytes));
        base_ = static_cast<__half*>(ptr);
    }
    ~GpuArena() {
        if (base_ != nullptr) cudaFree(base_);
    }
    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;
    GpuArena(GpuArena&& other) noexcept
        : base_(other.base_), capacity_(other.capacity_), used_(other.used_),
          high_water_(other.high_water_) {
        other.base_ = nullptr;
        other.capacity_ = other.used_ = other.high_water_ = 0;
    }
    GpuArena& operator=(GpuArena&& other) noexcept {
        if (this != &other) {
            if (base_ != nullptr) cudaFree(base_);
            base_ = other.base_;
            capacity_ = other.capacity_;
            used_ = other.used_;
            high_water_ = other.high_water_;
            other.base_ = nullptr;
            other.capacity_ = other.used_ = other.high_water_ = 0;
        }
        return *this;
    }

    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t used() const noexcept { return used_; }
    std::size_t remaining() const noexcept { return capacity_ - used_; }
    std::size_t high_water_mark() const noexcept { return high_water_; }
    __half* base() noexcept { return base_; }
    const __half* base() const noexcept { return base_; }

    Checkpoint mark() const noexcept { return Checkpoint{used_}; }
    // Recycle everything allocated after `cp` (e.g. per-frame activations).
    void rewind(Checkpoint cp) {
        if (cp.offset > used_) {
            throw std::invalid_argument("GpuArena::rewind: checkpoint ahead of bump pointer");
        }
        used_ = cp.offset;
    }
    // Back to 0. Invalidates every tensor handed out so far (weights too),
    // unless rewound to a checkpoint taken after them. Prefer rewind().
    void reset() noexcept { used_ = 0; }

    // Zero bytes returns the current bump pointer without consuming space.
    __half* alloc_bytes(std::size_t bytes) {
        if (bytes == 0) return ptr_at(used_);
        if (bytes > std::numeric_limits<std::size_t>::max() - kAlignment) {
            throw std::overflow_error("GpuArena: size overflow");
        }
        const std::size_t aligned = detail::align_up(bytes, kAlignment);
        if (aligned > remaining()) {
            throw std::runtime_error("GpuArena exhausted: requested " +
                                     std::to_string(aligned) + " bytes (raw " +
                                     std::to_string(bytes) + "), remaining " +
                                     std::to_string(remaining()) + " of capacity " +
                                     std::to_string(capacity_));
        }
        __half* ptr = ptr_at(used_);
        used_ += aligned;
        if (used_ > high_water_) high_water_ = used_;
        return ptr;
    }
    __half* alloc_elems(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(__half)) {
            throw std::overflow_error("GpuArena: element count overflow");
        }
        return alloc_bytes(count * sizeof(__half));
    }
    GpuTensor alloc_tensor(std::span<const int> shape) {
        return GpuTensor(alloc_elems(GpuTensor::numel_of(shape)), shape);
    }
    GpuTensor alloc_tensor(int n_, int c_, int h_, int w_) {
        if (n_ <= 0 || c_ <= 0 || h_ <= 0 || w_ <= 0) {
            throw std::invalid_argument("GpuArena::alloc_tensor: dims must be > 0");
        }
        const std::array<int, 4> s{n_, c_, h_, w_};
        return GpuTensor(alloc_elems(GpuTensor::numel_of(s)), n_, c_, h_, w_);
    }

private:
    __half* ptr_at(std::size_t byte_offset) const noexcept {
        return base_ + byte_offset / sizeof(__half);
    }
    __half* base_ = nullptr;
    std::size_t capacity_ = 0;
    std::size_t used_ = 0;
    std::size_t high_water_ = 0;
};

}  // namespace manga