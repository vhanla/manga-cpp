#include "kernels.cuh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace manga {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("kernels: " + msg);
}

int blocks_for(std::size_t numel) {
    if (numel > static_cast<std::size_t>(std::numeric_limits<int>::max()) * 256ull) {
        fail("tensor too large for single-index kernel launch");
    }
    return static_cast<int>((numel + 255) / 256);
}

void require_same_shape(const GpuTensor& a, const GpuTensor& b, const char* what) {
    if (a.ndim != b.ndim || a.shape != b.shape) {
        fail(std::string(what) + ": shape mismatch");
    }
}

__device__ inline __half2 u32_to_half2(std::uint32_t w) {
    union { std::uint32_t u; __half2 h; } v;
    v.u = w;
    return v.h;
}
__device__ inline std::uint32_t half2_to_u32(__half2 h) {
    union { std::uint32_t u; __half2 h; } v;
    v.h = h;
    return v.u;
}

// ------------------------- elementwise activations -------------------------
template <int MODE>
__global__ void act_kernel(const __half* __restrict__ in, __half* __restrict__ out,
                           std::size_t numel, float alpha) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += stride) {
        const float v = __half2float(in[i]);
        float r;
        if (MODE == 0) {
            r = v >= 0.0f ? v : alpha * v;
        } else if (MODE == 1) {
            r = v > 0.0f ? v : 0.0f;
        } else {
            r = tanhf(v);
        }
        out[i] = __float2half(r);
    }
}

// 128-bit PTX path: one thread handles 8 halves via ld.global.v4.u32.
template <int MODE>
__global__ void act_vec8_kernel(const std::uint32_t* __restrict__ in,
                                std::uint32_t* __restrict__ out, std::size_t vec_numel,
                                float alpha) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= vec_numel) return;
    std::uint32_t w0, w1, w2, w3;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                 : "l"(in + i * 4));
    const auto proc = [](std::uint32_t w, float alpha_) -> std::uint32_t {
        const float2 f = __half22float2(u32_to_half2(w));
        float2 r;
        if (MODE == 0) {
            r = make_float2(f.x >= 0.0f ? f.x : alpha_ * f.x,
                            f.y >= 0.0f ? f.y : alpha_ * f.y);
        } else if (MODE == 1) {
            r = make_float2(f.x > 0.0f ? f.x : 0.0f, f.y > 0.0f ? f.y : 0.0f);
        } else {
            r = make_float2(tanhf(f.x), tanhf(f.y));
        }
        return half2_to_u32(__floats2half2_rn(r.x, r.y));
    };
    w0 = proc(w0, alpha);
    w1 = proc(w1, alpha);
    w2 = proc(w2, alpha);
    w3 = proc(w3, alpha);
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(out + i * 4), "r"(w0), "r"(w1), "r"(w2), "r"(w3));
}

void launch_act(const GpuTensor& in, GpuTensor& out, int mode, float alpha,
                cudaStream_t stream, const char* what) {
    require_same_shape(in, out, what);
    if (in.data == nullptr || out.data == nullptr) fail(std::string(what) + ": null tensor");
    const std::size_t numel = in.numel();
    if (numel == 0) return;
    if (numel % 8 == 0) {
        const std::size_t vec = numel / 8;
        const auto* in32 = reinterpret_cast<const std::uint32_t*>(in.data);
        auto* out32 = reinterpret_cast<std::uint32_t*>(out.data);
        switch (mode) {
            case 0:
                act_vec8_kernel<0><<<blocks_for(vec), 256, 0, stream>>>(in32, out32, vec,
                                                                         alpha);
                break;
            case 1:
                act_vec8_kernel<1><<<blocks_for(vec), 256, 0, stream>>>(in32, out32, vec,
                                                                         alpha);
                break;
            default:
                act_vec8_kernel<2><<<blocks_for(vec), 256, 0, stream>>>(in32, out32, vec,
                                                                         alpha);
                break;
        }
        return;
    }
    std::size_t blocks = (numel + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    switch (mode) {
        case 0: act_kernel<0><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                    in.data, out.data, numel, alpha); break;
        case 1: act_kernel<1><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                    in.data, out.data, numel, alpha); break;
        default: act_kernel<2><<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
                    in.data, out.data, numel, alpha); break;
    }
}

// ------------------------------- pack input -------------------------------
__global__ void pack_kernel(const std::uint8_t* __restrict__ gray, int src_h,
                            int src_w, const ColorHint* __restrict__ hints,
                            int hint_count, int dst_h, int dst_w,
                            __half* __restrict__ out5, __half* __restrict__ gray1) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = dst_h * dst_w;
    if (idx >= total) return;
    const int y = idx / dst_w;
    const int x = idx % dst_w;

    const float fy = (y + 0.5f) * (static_cast<float>(src_h) / dst_h) - 0.5f;
    const float fx = (x + 0.5f) * (static_cast<float>(src_w) / dst_w) - 0.5f;
    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(src_h - 1));
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(src_w - 1));
    const int y0 = static_cast<int>(floorf(cy));
    const int x0 = static_cast<int>(floorf(cx));
    const int y1 = min(y0 + 1, src_h - 1);
    const int x1 = min(x0 + 1, src_w - 1);
    const float wy = cy - static_cast<float>(y0);
    const float wx = cx - static_cast<float>(x0);
    const float v00 = gray[y0 * src_w + x0], v01 = gray[y0 * src_w + x1];
    const float v10 = gray[y1 * src_w + x0], v11 = gray[y1 * src_w + x1];
    const float gray01 = ((v00 * (1.0f - wx) + v01 * wx) * (1.0f - wy) +
                          (v10 * (1.0f - wx) + v11 * wx) * wy) *
                         (1.0f / 255.0f);

    float hr = 0.0f, hg = 0.0f, hb = 0.0f, mask = 0.0f;
    const float scale_x = static_cast<float>(dst_w) / src_w;
    const float scale_y = static_cast<float>(dst_h) / src_h;
    for (int i = 0; i < hint_count; ++i) {
        const ColorHint& hint = hints[i];
        const float cxh = (hint.x + 0.5f) * scale_x - 0.5f;
        const float cyh = (hint.y + 0.5f) * scale_y - 0.5f;
        const float rx = fmaxf(static_cast<float>(hint.radius) * scale_x, 0.5f);
        const float ry = fmaxf(static_cast<float>(hint.radius) * scale_y, 0.5f);
        const double dx = static_cast<double>(x) - static_cast<double>(cxh);
        const double dy = static_cast<double>(y) - static_cast<double>(cyh);
        const double ex = dx * dx * ry * ry + dy * dy * rx * rx;
        if (ex <= static_cast<double>(rx) * rx * ry * ry) {
            hr = hint.r * (2.0f / 255.0f) - 1.0f;
            hg = hint.g * (2.0f / 255.0f) - 1.0f;
            hb = hint.b * (2.0f / 255.0f) - 1.0f;
            mask = 1.0f;
        }
    }

    const int base = y * dst_w + x;
    const int hw = total;
    out5[base] = __float2half(gray01);
    out5[hw + base] = __float2half(hr * mask);
    out5[2 * hw + base] = __float2half(hg * mask);
    out5[3 * hw + base] = __float2half(hb * mask);
    out5[4 * hw + base] = __float2half(mask);
    gray1[base] = __float2half(gray01);
}

// --------------------------------- SE block --------------------------------
__global__ void se_gap_kernel(const __half* __restrict__ x, float* __restrict__ gap,
                              int channels, int hw) {
    const int nc = blockIdx.x;
    const __half* plane = x + static_cast<std::size_t>(nc) * hw;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < hw; i += blockDim.x) {
        sum += __half2float(plane[i]);
    }
    __shared__ float shared[256];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < static_cast<unsigned>(stride)) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) gap[nc] = shared[0] / static_cast<float>(hw);
    (void)channels;
}

__global__ void se_fc1_relu_kernel(const float* __restrict__ gap,
                                   const __half* __restrict__ w1,
                                   const __half* __restrict__ b1,
                                   float* __restrict__ hidden, int n, int channels,
                                   int hidden_channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * hidden_channels;
    if (idx >= total) return;
    const int sample = idx / hidden_channels;
    const int oc = idx % hidden_channels;
    float acc = __half2float(b1[oc]);
    const float* grow = gap + static_cast<std::size_t>(sample) * channels;
    const __half* wrow = w1 + static_cast<std::size_t>(oc) * channels;
    for (int c = 0; c < channels; ++c) acc += __half2float(wrow[c]) * grow[c];
    hidden[idx] = acc > 0.0f ? acc : 0.0f;
}

__global__ void se_fc2_sigmoid_kernel(const float* __restrict__ hidden,
                                      const __half* __restrict__ w2,
                                      const __half* __restrict__ b2,
                                      float* __restrict__ scale, int n, int channels,
                                      int hidden_channels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n * channels;
    if (idx >= total) return;
    const int sample = idx / channels;
    const int oc = idx % channels;
    float acc = __half2float(b2[oc]);
    const float* hrow = hidden + static_cast<std::size_t>(sample) * hidden_channels;
    const __half* wrow = w2 + static_cast<std::size_t>(oc) * hidden_channels;
    for (int j = 0; j < hidden_channels; ++j) acc += __half2float(wrow[j]) * hrow[j];
    scale[idx] = 1.0f / (1.0f + expf(-acc));
}

// Fused epilogue: out = act(branch * scale[c] (+ residual)).
template <bool HAS_RES, bool RELU>
__global__ void se_apply_kernel(const __half* __restrict__ branch,
                                const __half* __restrict__ residual,
                                __half* __restrict__ out,
                                const float* __restrict__ scale, int channels, int hw,
                                std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += stride) {
        const std::size_t sample = i / (static_cast<std::size_t>(channels) * hw);
        const int c = static_cast<int>((i / hw) % channels);
        float v = __half2float(branch[i]) * scale[sample * channels + c];
        if (HAS_RES) v += __half2float(residual[i]);
        if (RELU && v < 0.0f) v = 0.0f;
        out[i] = __float2half(v);
    }
}

void do_se(const GpuTensor& branch, const GpuTensor* residual, GpuTensor& out,
           bool relu_after, const GpuTensor& conv1_w, const GpuTensor& conv1_b,
           const GpuTensor& conv2_w, const GpuTensor& conv2_b, GpuArena& arena,
           cudaStream_t stream) {
    if (branch.ndim != 4 || branch.data == nullptr || out.data == nullptr) {
        fail("se: branch/out must be 4-D");
    }
    require_same_shape(branch, out, "se_block");
    if (residual != nullptr) require_same_shape(branch, *residual, "se_residual");
    const int n = branch.n, channels = branch.c, hw = branch.h * branch.w;
    if (conv1_w.ndim != 4 || conv2_w.ndim != 4 || conv1_w.shape[2] != 1 ||
        conv1_w.shape[3] != 1 || conv2_w.shape[2] != 1 || conv2_w.shape[3] != 1 ||
        conv1_w.shape[1] != channels || conv2_w.shape[0] != channels ||
        conv2_w.shape[1] != conv1_w.shape[0]) {
        fail("se: FC weight shapes inconsistent with x channels");
    }
    const int hidden = conv1_w.shape[0];
    if (conv1_b.numel() != static_cast<std::size_t>(hidden) ||
        conv2_b.numel() != static_cast<std::size_t>(channels)) {
        fail("se: FC bias sizes inconsistent");
    }

    const auto mark = arena.mark();
    float* gap = reinterpret_cast<float*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * channels * sizeof(float)));
    float* fc_hidden = reinterpret_cast<float*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * hidden * sizeof(float)));
    float* scale = reinterpret_cast<float*>(
        arena.alloc_bytes(static_cast<std::size_t>(n) * channels * sizeof(float)));

    se_gap_kernel<<<n * channels, 256, 0, stream>>>(branch.data, gap, channels, hw);
    se_fc1_relu_kernel<<<blocks_for(static_cast<std::size_t>(n) * hidden), 256, 0,
                         stream>>>(gap, conv1_w.data, conv1_b.data, fc_hidden, n,
                                   channels, hidden);
    se_fc2_sigmoid_kernel<<<blocks_for(static_cast<std::size_t>(n) * channels), 256, 0,
                          stream>>>(fc_hidden, conv2_w.data, conv2_b.data, scale, n,
                                    channels, hidden);
    const std::size_t total = branch.numel();
    std::size_t blocks = (total + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    const unsigned grid = static_cast<unsigned>(blocks);
    const __half* res_ptr = residual != nullptr ? residual->data : nullptr;
    if (residual != nullptr && relu_after) {
        se_apply_kernel<true, true><<<grid, 256, 0, stream>>>(
            branch.data, res_ptr, out.data, scale, channels, hw, total);
    } else if (residual != nullptr) {
        se_apply_kernel<true, false><<<grid, 256, 0, stream>>>(
            branch.data, res_ptr, out.data, scale, channels, hw, total);
    } else if (relu_after) {
        se_apply_kernel<false, true><<<grid, 256, 0, stream>>>(
            branch.data, res_ptr, out.data, scale, channels, hw, total);
    } else {
        se_apply_kernel<false, false><<<grid, 256, 0, stream>>>(
            branch.data, res_ptr, out.data, scale, channels, hw, total);
    }
    arena.rewind(mark);
}

// ------------------------------ add / concat ------------------------------
__global__ void add_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                           __half* __restrict__ out, std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += stride) {
        out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
    }
}

__global__ void add_vec8_kernel(const std::uint32_t* __restrict__ a,
                                const std::uint32_t* __restrict__ b,
                                std::uint32_t* __restrict__ out, std::size_t vec_numel) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= vec_numel) return;
    std::uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "l"(a + i * 4));
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                 : "l"(b + i * 4));
    const auto proc = [](std::uint32_t x, std::uint32_t y) -> std::uint32_t {
        return half2_to_u32(__hadd2(u32_to_half2(x), u32_to_half2(y)));
    };
    a0 = proc(a0, b0);
    a1 = proc(a1, b1);
    a2 = proc(a2, b2);
    a3 = proc(a3, b3);
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(out + i * 4), "r"(a0), "r"(a1), "r"(a2), "r"(a3));
}

__global__ void concat_copy_kernel(const __half* __restrict__ src,
                                   __half* __restrict__ dst, int sc, int sh, int sw,
                                   int out_c, int c_off, int oh, int ow,
                                   std::size_t numel) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const std::size_t per_sample = static_cast<std::size_t>(sc) * sh * sw;
    const int n = static_cast<int>(idx / per_sample);
    const std::size_t rem = idx % per_sample;
    const int c = static_cast<int>(rem / (sh * sw));
    const std::size_t hw_rem = rem % (static_cast<std::size_t>(sh) * sw);
    const int y = static_cast<int>(hw_rem / sw);
    const int x = static_cast<int>(hw_rem % sw);
    const std::size_t dst_idx =
        (static_cast<std::size_t>(n * out_c + (c_off + c)) * oh + y) * ow + x;
    dst[dst_idx] = src[idx];
}

// ----------------------------- pixel shuffle ------------------------------
__global__ void pixel_shuffle_kernel(const __half* __restrict__ in,
                                     __half* __restrict__ out, int out_c, int in_h,
                                     int in_w, std::size_t numel) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const int out_h = in_h * 2;
    const int out_w = in_w * 2;
    const std::size_t per_sample = static_cast<std::size_t>(out_c) * out_h * out_w;
    const int n = static_cast<int>(idx / per_sample);
    std::size_t rem = idx % per_sample;
    const int c = static_cast<int>(rem / (static_cast<std::size_t>(out_h) * out_w));
    rem %= static_cast<std::size_t>(out_h) * out_w;
    const int y = static_cast<int>(rem / out_w);
    const int x = static_cast<int>(rem % out_w);
    const int src_c = c * 4 + (y % 2) * 2 + (x % 2);
    const std::size_t src_idx =
        (static_cast<std::size_t>(n * out_c * 4 + src_c) * in_h + y / 2) * in_w + x / 2;
    out[idx] = in[src_idx];
}

// --------------------------- transposed conv ------------------------------
__global__ void conv_transpose_kernel(const __half* __restrict__ in,
                                      const __half* __restrict__ weight,
                                      const __half* __restrict__ bias,
                                      __half* __restrict__ out, int cin, int cout,
                                      int hin, int win, int kh, int kw, int sh, int sw,
                                      int ph, int pw, int oh, int ow, std::size_t numel) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const std::size_t per_sample = static_cast<std::size_t>(cout) * oh * ow;
    const int n = static_cast<int>(idx / per_sample);
    std::size_t rem = idx % per_sample;
    const int co = static_cast<int>(rem / (static_cast<std::size_t>(oh) * ow));
    rem %= static_cast<std::size_t>(oh) * ow;
    const int y = static_cast<int>(rem / ow);
    const int x = static_cast<int>(rem % ow);
    float acc = bias != nullptr ? __half2float(bias[co]) : 0.0f;
    for (int i = 0; i < kh; ++i) {
        const int dy = y + ph - i;
        if (dy < 0 || dy % sh != 0) continue;
        const int iy = dy / sh;
        if (iy >= hin) continue;
        for (int j = 0; j < kw; ++j) {
            const int dx = x + pw - j;
            if (dx < 0 || dx % sw != 0) continue;
            const int ix = dx / sw;
            if (ix >= win) continue;
            for (int ci = 0; ci < cin; ++ci) {
                const float iv = __half2float(
                    in[(static_cast<std::size_t>(n * cin + ci) * hin + iy) * win + ix]);
                const float wv = __half2float(
                    weight[((static_cast<std::size_t>(ci) * cout + co) * kh + i) * kw + j]);
                acc += iv * wv;
            }
        }
    }
    out[idx] = __float2half(acc);
}

// ------------------------------ levels (pre) ------------------------------
__global__ void levels_kernel(const std::uint8_t* __restrict__ in,
                              std::uint8_t* __restrict__ out, std::size_t numel,
                              float black_point, float white_point, float gamma) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float inv_range = 1.0f / (white_point - black_point);
    const float inv_gamma = 1.0f / gamma;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += stride) {
        float v = in[i] * (1.0f / 255.0f);
        float t = fminf(fmaxf((v - black_point) * inv_range, 0.0f), 1.0f);
        t = powf(t, inv_gamma);
        out[i] = static_cast<std::uint8_t>(rintf(t * 255.0f));
    }
}

// --------------------------------- LAB fuse --------------------------------
__device__ inline float srgb_to_linear(float c) {
    return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}
__device__ inline float linear_to_srgb(float c) {
    c = fmaxf(c, 0.0f);
    return c <= 0.0031308f ? 12.92f * c : 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}
__device__ inline float lab_f(float t) {
    constexpr float kDelta = 6.0f / 29.0f;
    return t > kDelta * kDelta * kDelta ? cbrtf(t) : t / (3.0f * kDelta * kDelta) + 4.0f / 29.0f;
}
__device__ inline float lab_f_inv(float t) {
    constexpr float kDelta = 6.0f / 29.0f;
    return t > kDelta ? t * t * t : 3.0f * kDelta * kDelta * (t - 4.0f / 29.0f);
}
__device__ inline void rgb_to_lab(float r, float g, float b, float& L, float& A,
                                  float& B) {
    const float rl = srgb_to_linear(r), gl = srgb_to_linear(g), bl = srgb_to_linear(b);
    const float X = 0.4124564f * rl + 0.3575761f * gl + 0.1804375f * bl;
    const float Y = 0.2126729f * rl + 0.7151522f * gl + 0.0721750f * bl;
    const float Z = 0.0193339f * rl + 0.1191920f * gl + 0.9503041f * bl;
    const float fx = lab_f(X / 0.95047f), fy = lab_f(Y), fz = lab_f(Z / 1.08883f);
    L = 116.0f * fy - 16.0f;
    A = 500.0f * (fx - fy);
    B = 200.0f * (fy - fz);
}
__device__ inline void lab_to_rgb(float L, float A, float B, float& r, float& g,
                                  float& b) {
    const float fy = (L + 16.0f) / 116.0f;
    const float X = 0.95047f * lab_f_inv(fy + A / 500.0f);
    const float Y = lab_f_inv(fy);
    const float Z = 1.08883f * lab_f_inv(fy - B / 200.0f);
    const float rl = 3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z;
    const float gl = -0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z;
    const float bl = 0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z;
    r = linear_to_srgb(rl);
    g = linear_to_srgb(gl);
    b = linear_to_srgb(bl);
}

__device__ inline float smoothstepf(float a, float b, float x) {
    const float t = fminf(fmaxf((x - a) / (b - a), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Perceptual pastel revival in OkLch: soft-mask light, low/mid-chroma
// pixels (pastels), push their chroma along a curve toward the mid range
// (C ~ 0.16) with a tiny luminance-dependent hue twist, tame over-vivid
// chroma back toward C ~ 0.24, and compress out-of-gamut results by
// pulling lightness toward mid (Ottosson-style) instead of clipping RGB.
// Operates on finished sRGB floats; only called when strength > 0.
__device__ inline void oklch_pastel_revive(float& r, float& g, float& b,
                                           float strength) {
    r = fminf(fmaxf(r, 0.0f), 1.0f);
    g = fminf(fmaxf(g, 0.0f), 1.0f);
    b = fminf(fmaxf(b, 0.0f), 1.0f);
    const float rl = srgb_to_linear(r), gl = srgb_to_linear(g), bl = srgb_to_linear(b);
    const float l = cbrtf(0.4122214708f * rl + 0.5363325363f * gl + 0.0514459929f * bl);
    const float m = cbrtf(0.2119034982f * rl + 0.6806995451f * gl + 0.1073969566f * bl);
    const float s = cbrtf(0.0883024619f * rl + 0.2817188376f * gl + 0.6299787005f * bl);
    const float L = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
    const float a = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
    const float bb = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
    const float C = sqrtf(a * a + bb * bb);
    const float mask_l = smoothstepf(0.55f, 0.75f, L) * (1.0f - smoothstepf(0.93f, 1.0f, L));
    const float mask_c = smoothstepf(0.015f, 0.05f, C) * (1.0f - smoothstepf(0.13f, 0.20f, C));
    const float amt_p = strength * mask_l * mask_c;
    const float amt_v = strength * smoothstepf(0.20f, 0.30f, C);
    if (amt_p <= 0.0f && amt_v <= 0.0f) return;
    float c_new = C;
    if (amt_p > 0.0f) {
        c_new = C + (0.16f - C) * 0.85f * amt_p + C * 0.35f * amt_p;
    }
    if (amt_v > 0.0f) {
        c_new += (0.24f - c_new) * amt_v * 0.7f;
    }
    float hue = atan2f(bb, a) + amt_p * 0.07f * (L - 0.75f);
    float a2 = c_new * cosf(hue);
    float b2 = c_new * sinf(hue);
    // Gamut compression preserving hue/chroma (Ottosson): pull lightness
    // toward mid in fine steps until the color enters the sRGB gamut.
    // Fine steps land near the boundary instead of overshooting into
    // muddy dark tones; at L~0.95 the gamut admits little chroma, so a
    // vivid pastel necessarily costs some lightness (perceived as depth).
    float l_use = L;
    float lr = 0.0f, lg = 0.0f, lb = 0.0f;
    for (int iter = 0; iter < 48; ++iter) {
        float ll = l_use + 0.3963377774f * a2 + 0.2158037573f * b2;
        float mm = l_use - 0.1055613458f * a2 - 0.0638541728f * b2;
        float ss = l_use - 0.0894841775f * a2 - 1.2914855480f * b2;
        ll = ll * ll * ll;
        mm = mm * mm * mm;
        ss = ss * ss * ss;
        lr = 4.0767416621f * ll - 3.3077115913f * mm + 0.2309699292f * ss;
        lg = -1.2684380046f * ll + 2.6097574011f * mm - 0.3413193965f * ss;
        lb = -0.0041960863f * ll - 0.7034186147f * mm + 1.7076147010f * ss;
        if (lr >= -0.001f && lr <= 1.001f && lg >= -0.001f && lg <= 1.001f &&
            lb >= -0.001f && lb <= 1.001f) {
            break;
        }
        l_use = 0.5f + (l_use - 0.5f) * 0.97f;
    }
    r = linear_to_srgb(lr);
    g = linear_to_srgb(lg);
    b = linear_to_srgb(lb);
}

// Bilinear LAB sample of the low-res network output. Vibrance scales A/B
// here (shared by the main sample and the color-hold ring), with skin-tone
// protection in LAB ranges so faces are not oversaturated.
__device__ inline float3 sample_low_lab(const __half* __restrict__ low, int low_h,
                                        int low_w, float fy, float fx, float vibrance) {
    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(low_h - 1));
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(low_w - 1));
    const int y0 = static_cast<int>(floorf(cy));
    const int x0 = static_cast<int>(floorf(cx));
    const int y1 = min(y0 + 1, low_h - 1);
    const int x1 = min(x0 + 1, low_w - 1);
    const float wy = cy - static_cast<float>(y0);
    const float wx = cx - static_cast<float>(x0);
    const int ys[2] = {y0, y1};
    const int xs[2] = {x0, x1};
    const float ws[2] = {1.0f - wy, wy};
    const float wt[2] = {1.0f - wx, wx};
    float L = 0.0f, A = 0.0f, B = 0.0f;
    const int hw = low_h * low_w;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int base = ys[i] * low_w + xs[j];
            float r = __half2float(low[base]) * 0.5f + 0.5f;
            float g = __half2float(low[hw + base]) * 0.5f + 0.5f;
            float b = __half2float(low[2 * hw + base]) * 0.5f + 0.5f;
            r = fminf(fmaxf(r, 0.0f), 1.0f);
            g = fminf(fmaxf(g, 0.0f), 1.0f);
            b = fminf(fmaxf(b, 0.0f), 1.0f);
            float li = 0.0f, ai = 0.0f, bi = 0.0f;
            rgb_to_lab(r, g, b, li, ai, bi);
            const float w = ws[i] * wt[j];
            L += w * li;
            A += w * ai;
            B += w * bi;
        }
    }
    if (vibrance != 0.0f) {
        const float scale = 1.0f + vibrance;
        const float skin = smoothstepf(4.0f, 12.0f, A) * smoothstepf(8.0f, 20.0f, B) *
                           (1.0f - smoothstepf(85.0f, 100.0f, L)) *
                           (1.0f - smoothstepf(35.0f, 50.0f, A));
        const float eff = scale + (1.0f - scale) * skin * 0.8f;
        A *= eff;
        B *= eff;
    }
    return make_float3(L, A, B);
}

__global__ void lab_kernel(const __half* __restrict__ low, int low_h, int low_w,
                           const std::uint8_t* __restrict__ gray_orig, int orig_h,
                           int orig_w, std::uint8_t* __restrict__ out_bgr,
                           std::size_t numel, float lab_intensity, float ink_strength,
                           float color_hold, float vibrance, float brightness,
                           float contrast, float pastel_revive) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    const int y = static_cast<int>(idx / orig_w);
    const int x = static_cast<int>(idx % orig_w);

    const float fy = (y + 0.5f) * (static_cast<float>(low_h) / orig_h) - 0.5f;
    const float fx = (x + 0.5f) * (static_cast<float>(low_w) / orig_w) - 0.5f;
    const float3 main_lab = sample_low_lab(low, low_h, low_w, fy, fx, vibrance);
    float a_acc = main_lab.y, b_acc = main_lab.z;

    const float v = gray_orig[idx] * (1.0f / 255.0f);
    float L_orig = 0.0f, a_gray = 0.0f, b_gray = 0.0f;
    rgb_to_lab(v, v, v, L_orig, a_gray, b_gray);
    float L_use = L_orig;

    // Ink mask from the (preprocessed) high-res grayscale: 0 on paper, 1 on
    // solid black. Drives both the Multiply finish and Color Hold tinting.
    float ink = fminf(fmaxf(((1.0f - v) - 0.12f) / 0.75f, 0.0f), 1.0f);
    ink = ink * ink * (3.0f - 2.0f * ink);

    // Color Hold: thin/mid ink lines take a darkened, saturated tint from
    // the surrounding ring (3 px out); the densest contours stay pure black
    // because the factor fades out again as ink approaches 1.
    if (color_hold > 0.0f && ink > 0.02f && ink < 0.98f) {
        const float dy = 3.0f * static_cast<float>(low_h) / orig_h;
        const float dx = 3.0f * static_cast<float>(low_w) / orig_w;
        const float3 s0 = sample_low_lab(low, low_h, low_w, fy - dy, fx, vibrance);
        const float3 s1 = sample_low_lab(low, low_h, low_w, fy + dy, fx, vibrance);
        const float3 s2 = sample_low_lab(low, low_h, low_w, fy, fx - dx, vibrance);
        const float3 s3 = sample_low_lab(low, low_h, low_w, fy, fx + dx, vibrance);
        const float rl = (s0.x + s1.x + s2.x + s3.x) * 0.25f;
        const float ra = (s0.y + s1.y + s2.y + s3.y) * 0.25f;
        const float rb = (s0.z + s1.z + s2.z + s3.z) * 0.25f;
        const float factor = color_hold * smoothstepf(0.05f, 0.5f, ink) *
                             (1.0f - smoothstepf(0.78f, 1.0f, ink));
        a_acc = a_acc + (ra * 1.3f - a_acc) * factor;
        b_acc = b_acc + (rb * 1.3f - b_acc) * factor;
        L_use = L_use + (rl * 0.75f - L_use) * factor * 0.6f;
    }

    float r, g, b;
    lab_to_rgb(L_use, a_acc, b_acc, r, g, b);
    const float mul = 1.0f - ink_strength * ink;
    const bool has_grade = brightness != 0.0f || contrast != 1.0f;
    const auto finishf = [v, lab_intensity, mul, brightness, contrast,
                          has_grade](float c) -> float {
        const float blended = (v + lab_intensity * (c - v)) * mul;
        // Brightness/contrast grade the finished pixel; skipped entirely at
        // the defaults (0 / 1) so the legacy output stays bit-identical.
        float graded = blended;
        if (has_grade) {
            graded = (blended - 0.5f) * contrast + 0.5f + brightness;
        }
        return graded;
    };
    float fr = finishf(r), fg = finishf(g), fb = finishf(b);
    if (pastel_revive > 0.0f) {
        oklch_pastel_revive(fr, fg, fb, pastel_revive);
    }
    out_bgr[idx * 3 + 0] =
        static_cast<std::uint8_t>(rintf(fminf(fmaxf(fb, 0.0f), 1.0f) * 255.0f));
    out_bgr[idx * 3 + 1] =
        static_cast<std::uint8_t>(rintf(fminf(fmaxf(fg, 0.0f), 1.0f) * 255.0f));
    out_bgr[idx * 3 + 2] =
        static_cast<std::uint8_t>(rintf(fminf(fmaxf(fr, 0.0f), 1.0f) * 255.0f));
}

__global__ void im2col_kernel(const __half* __restrict__ in, __half* __restrict__ col,
                              int cin, int h, int w, int col_start, int col_count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(cin) * 9 * col_count;
    if (idx >= total) return;
    const int pix_local = static_cast<int>(idx % col_count);
    std::size_t rem = idx / col_count;
    const int kw = static_cast<int>(rem % 3);
    rem /= 3;
    const int kh = static_cast<int>(rem % 3);
    const int c = static_cast<int>(rem / 3);
    const int pix = col_start + pix_local;
    const int y = pix / w, x = pix % w;
    const int iy = y + kh - 1, ix = x + kw - 1;
    __half v = __float2half(0.0f);
    if (iy >= 0 && iy < h && ix >= 0 && ix < w) {
        v = in[(static_cast<std::size_t>(c) * h + iy) * w + ix];
    }
    col[idx] = v;
}

__global__ void conv_bias_epilogue_kernel(__half* __restrict__ io,
                                          const __half* __restrict__ bias,
                                          bool relu, int hw, std::size_t numel) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < numel; i += stride) {
        float v = __half2float(io[i]);
        if (bias != nullptr) {
            v += __half2float(bias[static_cast<int>(i / hw)]);
        }
        if (relu && v < 0.0f) v = 0.0f;
        io[i] = __float2half(v);
    }
}

}  // namespace

PackedInput pack_input_5ch_fp16(const std::uint8_t* gray_device, int src_h, int src_w,
                                const ColorHint* hints_device, int hint_count,
                                GpuArena& arena, int max_long_side, cudaStream_t stream) {
    if (gray_device == nullptr || src_h <= 0 || src_w <= 0) fail("pack: bad source image");
    if (hint_count < 0 || (hint_count > 0 && hints_device == nullptr)) {
        fail("pack: bad hints");
    }
    double scale = 1.0;
    if (max_long_side > 0) {
        scale = std::min(1.0, static_cast<double>(max_long_side) /
                                  static_cast<double>(std::max(src_h, src_w)));
    }
    const auto round32 = [](double v) {
        const int r = static_cast<int>(std::floor(v / 32.0 + 0.5)) * 32;
        return std::max(r, 32);
    };
    PackedInput packed;
    packed.src_h = src_h;
    packed.src_w = src_w;
    packed.dst_h = round32(src_h * scale);
    packed.dst_w = round32(src_w * scale);
    packed.input = arena.alloc_tensor(1, 5, packed.dst_h, packed.dst_w);
    packed.gray = arena.alloc_tensor(1, 1, packed.dst_h, packed.dst_w);
    const std::size_t numel = static_cast<std::size_t>(packed.dst_h) * packed.dst_w;
    pack_kernel<<<blocks_for(numel), 256, 0, stream>>>(
        gray_device, src_h, src_w, hints_device, hint_count, packed.dst_h,
        packed.dst_w, packed.input.data, packed.gray.data);
    return packed;
}

void leaky_relu_fp16(const GpuTensor& in, GpuTensor& out, float alpha,
                     cudaStream_t stream) {
    launch_act(in, out, 0, alpha, stream, "leaky_relu_fp16");
}
void relu_fp16(const GpuTensor& in, GpuTensor& out, cudaStream_t stream) {
    launch_act(in, out, 1, 0.0f, stream, "relu_fp16");
}
void tanh_fp16(const GpuTensor& in, GpuTensor& out, cudaStream_t stream) {
    launch_act(in, out, 2, 0.0f, stream, "tanh_fp16");
}

void se_block_fp16(GpuTensor& x, const GpuTensor& conv1_w, const GpuTensor& conv1_b,
                   const GpuTensor& conv2_w, const GpuTensor& conv2_b, GpuArena& arena,
                   cudaStream_t stream) {
    do_se(x, nullptr, x, false, conv1_w, conv1_b, conv2_w, conv2_b, arena, stream);
}

void se_residual_fp16(const GpuTensor& branch, const GpuTensor& residual,
                      GpuTensor& out, bool relu_after, const GpuTensor& conv1_w,
                      const GpuTensor& conv1_b, const GpuTensor& conv2_w,
                      const GpuTensor& conv2_b, GpuArena& arena, cudaStream_t stream) {
    do_se(branch, &residual, out, relu_after, conv1_w, conv1_b, conv2_w, conv2_b,
          arena, stream);
}

void add_residual_fp16(const GpuTensor& a, const GpuTensor& b, GpuTensor& out,
                       cudaStream_t stream) {
    require_same_shape(a, b, "add_residual_fp16");
    require_same_shape(a, out, "add_residual_fp16");
    if (a.data == nullptr || b.data == nullptr || out.data == nullptr) {
        fail("add_residual_fp16: null tensor");
    }
    const std::size_t numel = a.numel();
    if (numel == 0) return;
    if (numel % 8 == 0) {
        const std::size_t vec = numel / 8;
        add_vec8_kernel<<<blocks_for(vec), 256, 0, stream>>>(
            reinterpret_cast<const std::uint32_t*>(a.data),
            reinterpret_cast<const std::uint32_t*>(b.data),
            reinterpret_cast<std::uint32_t*>(out.data), vec);
        return;
    }
    std::size_t blocks = (numel + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    add_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(a.data, b.data,
                                                                  out.data, numel);
}

void concat_channels_fp16(std::span<const GpuTensor* const> inputs, GpuTensor& out,
                          cudaStream_t stream) {
    if (out.ndim != 4 || out.data == nullptr) fail("concat: output must be 4-D");
    int total_c = 0;
    for (const GpuTensor* in : inputs) {
        if (in == nullptr || in->ndim != 4 || in->data == nullptr) {
            fail("concat: bad input");
        }
        if (in->n != out.n || in->h != out.h || in->w != out.w) {
            fail("concat: inputs must share N,H,W with output");
        }
        total_c += in->c;
    }
    if (total_c != out.c) fail("concat: output channels != sum of input channels");
    int c_off = 0;
    for (const GpuTensor* in : inputs) {
        concat_copy_kernel<<<blocks_for(in->numel()), 256, 0, stream>>>(
            in->data, out.data, in->c, in->h, in->w, out.c, c_off, out.h, out.w,
            in->numel());
        c_off += in->c;
    }
}

void pixel_shuffle_2x_fp16(const GpuTensor& in, GpuTensor& out, cudaStream_t stream) {
    if (in.ndim != 4 || out.ndim != 4 || in.data == nullptr || out.data == nullptr) {
        fail("pixel_shuffle: bad tensors");
    }
    if (in.c != 4 * out.c || in.n != out.n || out.h != 2 * in.h || out.w != 2 * in.w) {
        fail("pixel_shuffle: expected [N,4C,H,W] -> [N,C,2H,2W]");
    }
    pixel_shuffle_kernel<<<blocks_for(out.numel()), 256, 0, stream>>>(
        in.data, out.data, out.c, in.h, in.w, out.numel());
}

void conv_transpose2d_fp16(const GpuTensor& in, const GpuTensor& weight,
                           const GpuTensor* bias, GpuTensor& out, int stride_h,
                           int stride_w, int pad_h, int pad_w, int out_pad_h,
                           int out_pad_w, cudaStream_t stream) {
    if (in.ndim != 4 || weight.ndim != 4 || out.ndim != 4 || in.data == nullptr ||
        weight.data == nullptr || out.data == nullptr) {
        fail("conv_transpose: bad tensors");
    }
    if (stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 || out_pad_h < 0 ||
        out_pad_w < 0) {
        fail("conv_transpose: bad params");
    }
    if (weight.shape[0] != in.c || weight.shape[1] != out.c) {
        fail("conv_transpose: weight must be [Cin,Cout,KH,KW] (groups=1)");
    }
    const int oh = (in.h - 1) * stride_h - 2 * pad_h + weight.shape[2] + out_pad_h;
    const int ow = (in.w - 1) * stride_w - 2 * pad_w + weight.shape[3] + out_pad_w;
    if (oh <= 0 || ow <= 0 || out.n != in.n || out.h != oh || out.w != ow) {
        fail("conv_transpose: output shape mismatch");
    }
    if (bias != nullptr && bias->numel() != static_cast<std::size_t>(out.c)) {
        fail("conv_transpose: bias size mismatch");
    }
    conv_transpose_kernel<<<blocks_for(out.numel()), 256, 0, stream>>>(
        in.data, weight.data, bias != nullptr ? bias->data : nullptr, out.data, in.c,
        out.c, in.h, in.w, weight.shape[2], weight.shape[3], stride_h, stride_w, pad_h,
        pad_w, oh, ow, out.numel());
}

void im2col_3x3_fp16(const GpuTensor& input, __half* col, int col_start,
                     int col_count, cudaStream_t stream) {
    if (input.ndim != 4 || input.n != 1 || input.data == nullptr || col == nullptr ||
        col_start < 0 || col_count <= 0) {
        fail("im2col: bad args");
    }
    const std::size_t total =
        static_cast<std::size_t>(input.c) * 9 * static_cast<std::size_t>(col_count);
    im2col_kernel<<<blocks_for(total), 256, 0, stream>>>(
        input.data, col, input.c, input.h, input.w, col_start, col_count);
}

void conv_bias_epilogue_fp16(GpuTensor& io, const GpuTensor* bias, bool relu,
                             cudaStream_t stream) {
    if (io.ndim != 4 || io.data == nullptr) fail("conv_bias_epilogue: bad tensor");
    const std::size_t numel = io.numel();
    if (numel == 0) return;
    std::size_t blocks = (numel + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    conv_bias_epilogue_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        io.data, bias != nullptr ? bias->data : nullptr, relu, io.h * io.w, numel);
}

void levels_adjust_u8(const std::uint8_t* in, std::uint8_t* out, int numel,
                      float black_point, float white_point, float gamma,
                      cudaStream_t stream) {
    if (in == nullptr || out == nullptr || numel <= 0) fail("levels: bad args");
    if (!(white_point > black_point) || !(gamma > 0.0f)) {
        fail("levels: need white_point > black_point and gamma > 0");
    }
    std::size_t blocks = (static_cast<std::size_t>(numel) + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    levels_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        in, out, static_cast<std::size_t>(numel), black_point, white_point, gamma);
}

namespace {

template <int R>
__device__ inline int dog_binom_weight(int i) {
    if constexpr (R == 2) {
        constexpr int kW[5] = {1, 4, 6, 4, 1};
        return kW[i];
    } else {
        constexpr int kW[13] = {1, 12, 66, 220, 495, 792, 924,
                                792, 495, 220, 66, 12, 1};
        return kW[i];
    }
}

template <int R>
__global__ void dog_blur_h_kernel(const std::uint8_t* __restrict__ src,
                                  uint8_t* __restrict__ dst, int w, int h) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = static_cast<int>(blockIdx.y);
    if (x >= w || y >= h) return;
    const std::uint8_t* row = src + static_cast<std::size_t>(y) * w;
    int acc = 0;
#pragma unroll
    for (int k = -R; k <= R; ++k) {
        const int xx = min(max(x + k, 0), w - 1);
        acc += dog_binom_weight<R>(k + R) * row[xx];
    }
    dst[static_cast<std::size_t>(y) * w + x] =
        static_cast<std::uint8_t>((acc + (1 << (2 * R - 1))) >> (2 * R));
}

template <int R>
__global__ void dog_blur_v_kernel(const std::uint8_t* __restrict__ src,
                                  uint8_t* __restrict__ dst, int w, int h) {
    const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int y = static_cast<int>(blockIdx.y);
    if (x >= w || y >= h) return;
    int acc = 0;
#pragma unroll
    for (int k = -R; k <= R; ++k) {
        const int yy = min(max(y + k, 0), h - 1);
        acc += dog_binom_weight<R>(k + R) *
               src[static_cast<std::size_t>(yy) * w + x];
    }
    dst[static_cast<std::size_t>(y) * w + x] =
        static_cast<std::uint8_t>((acc + (1 << (2 * R - 1))) >> (2 * R));
}

__global__ void dog_combine_kernel(const std::uint8_t* __restrict__ blur_a,
                                   const std::uint8_t* __restrict__ blur_b,
                                   uint8_t* __restrict__ dst, std::size_t numel,
                                   float strength) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         i < numel; i += stride) {
        const float a = static_cast<float>(blur_a[i]);
        const float b = static_cast<float>(blur_b[i]);
        const float d = a - b;
        float edge = fminf(fmaxf(-d * (1.0f / 24.0f), 0.0f), 1.0f);
        edge = edge * edge * (3.0f - 2.0f * edge);
        const float line_val = 255.0f * (1.0f - edge);
        const float flat =
            fminf(fmaxf(1.0f - fabsf(d) * (1.0f / 24.0f), 0.0f), 1.0f);
        float q = a;
        if (a > 150.0f) {
            float t = fminf((a - 150.0f) * (1.0f / 70.0f), 1.0f);
            t = t * t * (3.0f - 2.0f * t);
            q = a + (255.0f - a) * flat * t;
        } else if (a < 90.0f) {
            float t = fminf((90.0f - a) * (1.0f / 70.0f), 1.0f);
            t = t * t * (3.0f - 2.0f * t);
            q = a - a * flat * t;
        }
        const float cleaned = a + (q - a) * strength;
        const float line_mixed = 255.0f + (line_val - 255.0f) * strength;
        dst[i] = static_cast<std::uint8_t>(
            rintf(fminf(cleaned, line_mixed)));
    }
}

}  // namespace

void dog_lineart_u8(const std::uint8_t* src, std::uint8_t* tmp1, std::uint8_t* tmp2,
                    std::uint8_t* dst, int w, int h, float strength,
                    cudaStream_t stream) {
    if (src == nullptr || tmp1 == nullptr || tmp2 == nullptr || dst == nullptr ||
        w <= 0 || h <= 0) {
        fail("dog_lineart: bad args");
    }
    strength = fminf(fmaxf(strength, 0.0f), 1.0f);
    if (strength <= 0.0f) return;
    const dim3 block(256);
    const dim3 grid_h(static_cast<unsigned>((w + 255) / 256),
                      static_cast<unsigned>(h));
    dog_blur_h_kernel<2><<<grid_h, block, 0, stream>>>(src, tmp1, w, h);
    dog_blur_v_kernel<2><<<grid_h, block, 0, stream>>>(tmp1, tmp2, w, h);
    dog_blur_h_kernel<6><<<grid_h, block, 0, stream>>>(src, tmp1, w, h);
    dog_blur_v_kernel<6><<<grid_h, block, 0, stream>>>(tmp1, dst, w, h);
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    std::size_t blocks = (numel + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    dog_combine_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        tmp2, dst, dst, numel, strength);
}

namespace {

__global__ void sauvola_stats_kernel(const std::uint8_t* __restrict__ src, int w,
                                     int h, int gw, int gh, float* __restrict__ mean_out,
                                     float* __restrict__ std_out) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= gw * gh) return;
    const int cx = idx % gw;
    const int cy = idx / gw;
    const int x0 = cx * 16;
    const int y0 = cy * 16;
    const int x1 = min(x0 + 16, w);
    const int y1 = min(y0 + 16, h);
    float sum = 0.0f;
    float sumsq = 0.0f;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
        const std::uint8_t* row = src + static_cast<std::size_t>(y) * w;
        for (int x = x0; x < x1; ++x) {
            const float v = static_cast<float>(row[x]);
            sum += v;
            sumsq += v * v;
            ++n;
        }
    }
    const float mean = sum / static_cast<float>(max(n, 1));
    const float var = fmaxf(sumsq / static_cast<float>(max(n, 1)) - mean * mean, 0.0f);
    mean_out[idx] = mean;
    std_out[idx] = sqrtf(var);
}

__device__ inline float sauvola_sample_grid(const float* __restrict__ grid, int gw,
                                            int gh, float gx, float gy) {
    const float cx = fminf(fmaxf(gx, 0.0f), static_cast<float>(gw - 1));
    const float cy = fminf(fmaxf(gy, 0.0f), static_cast<float>(gh - 1));
    const int x0 = static_cast<int>(floorf(cx));
    const int y0 = static_cast<int>(floorf(cy));
    const int x1 = min(x0 + 1, gw - 1);
    const int y1 = min(y0 + 1, gh - 1);
    const float wx = cx - static_cast<float>(x0);
    const float wy = cy - static_cast<float>(y0);
    const float top = grid[y0 * gw + x0] * (1.0f - wx) + grid[y0 * gw + x1] * wx;
    const float bot = grid[y1 * gw + x0] * (1.0f - wx) + grid[y1 * gw + x1] * wx;
    return top * (1.0f - wy) + bot * wy;
}

__global__ void sauvola_apply_kernel(const std::uint8_t* __restrict__ src,
                                     const float* __restrict__ grid_mean,
                                     const float* __restrict__ grid_std, int gw,
                                     int gh, uint8_t* __restrict__ dst, int w, int h,
                                     std::size_t numel, float strength) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         i < numel; i += stride) {
        const int x = static_cast<int>(i % static_cast<std::size_t>(w));
        const int y = static_cast<int>(i / static_cast<std::size_t>(w));
        const float gx = (static_cast<float>(x) + 0.5f) * (1.0f / 16.0f) - 0.5f;
        const float gy = (static_cast<float>(y) + 0.5f) * (1.0f / 16.0f) - 0.5f;
        const float mean = sauvola_sample_grid(grid_mean, gw, gh, gx, gy);
        const float stddev = sauvola_sample_grid(grid_std, gw, gh, gx, gy);
        const float pix = static_cast<float>(src[i]);
        const float thresh = mean * (1.0f + 0.25f * (stddev * (1.0f / 128.0f) - 1.0f));
        const float above = smoothstepf(thresh - 10.0f, thresh + 26.0f, pix) *
                            smoothstepf(120.0f, 180.0f, pix);
        float gain = 242.0f / fmaxf(mean, 1.0f);
        gain = fminf(fmaxf(gain, 1.0f), 1.6f);
        // Protect solid mid-gray fills: only brighten where the local
        // mean itself is paper-like (a uniform tone patch has mean ~ its
        // own gray and must not be flat-fielded into paper white).
        const float mean_gate = smoothstepf(140.0f, 175.0f, mean);
        gain = 1.0f + (gain - 1.0f) * mean_gate;
        const float flat = fminf(pix * gain, 255.0f);
        const float cleaned = flat + (242.0f - flat) * above;
        const float out = pix + (cleaned - pix) * strength;
        dst[i] = static_cast<std::uint8_t>(
            rintf(fminf(fmaxf(out, 0.0f), 255.0f)));
    }
}

}  // namespace

void sauvola_clean_u8(const std::uint8_t* src, float* grid_mean, float* grid_std,
                      std::uint8_t* dst, int w, int h, float strength,
                      cudaStream_t stream) {
    if (src == nullptr || grid_mean == nullptr || grid_std == nullptr ||
        dst == nullptr || w <= 0 || h <= 0) {
        fail("sauvola_clean: bad args");
    }
    strength = fminf(fmaxf(strength, 0.0f), 1.0f);
    if (strength <= 0.0f) return;
    const int gw = (w + 15) / 16;
    const int gh = (h + 15) / 16;
    const std::size_t cells = static_cast<std::size_t>(gw) * gh;
    std::size_t blocks = (cells + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    sauvola_stats_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(
        src, w, h, gw, gh, grid_mean, grid_std);
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    std::size_t apply_blocks = (numel + 255) / 256;
    if (apply_blocks > 65535) apply_blocks = 65535;
    sauvola_apply_kernel<<<static_cast<unsigned>(apply_blocks), 256, 0, stream>>>(
        src, grid_mean, grid_std, gw, gh, dst, w, h, numel, strength);
}

void lab_fuse_highres_u8(const GpuTensor& low_rgb, const std::uint8_t* gray_orig_device,
                         int orig_h, int orig_w, std::uint8_t* out_bgr_device,
                         LabFuseParams params, cudaStream_t stream) {
    if (low_rgb.ndim != 4 || low_rgb.n != 1 || low_rgb.c != 3 ||
        low_rgb.data == nullptr || gray_orig_device == nullptr ||
        out_bgr_device == nullptr || orig_h <= 0 || orig_w <= 0) {
        fail("lab_fuse: bad inputs (low_rgb must be [1,3,Hl,Wl])");
    }
    const std::size_t numel = static_cast<std::size_t>(orig_h) * orig_w;
    lab_kernel<<<blocks_for(numel), 256, 0, stream>>>(
        low_rgb.data, low_rgb.h, low_rgb.w, gray_orig_device, orig_h, orig_w,
        out_bgr_device, numel, params.lab_intensity, params.ink_strength,
        params.color_hold, params.vibrance, params.brightness, params.contrast,
        params.pastel_revive);
}

namespace {

__device__ inline int ak_clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float ak_smoothstep(float lo, float hi, float x) {
    const float t = fminf(fmaxf((x - lo) / (hi - lo), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// BT.601 luma of one BGR8 pixel with edge-clamped coordinates.
__device__ inline float ak_luma_at(const std::uint8_t* src, int w, int h, int x,
                                   int y) {
    const int cx = ak_clampi(x, 0, w - 1);
    const int cy = ak_clampi(y, 0, h - 1);
    const std::uint8_t* p = src + (static_cast<std::size_t>(cy) * w + cx) * 3;
    return (114.0f * p[0] + 587.0f * p[1] + 299.0f * p[2]) * (1.0f / 1000.0f);
}

__device__ inline float3 ak_sample_bilinear_bgr(const std::uint8_t* src, int w,
                                                int h, float fx, float fy) {
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(w - 1));
    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(h - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = (x0 + 1 < w) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < h) ? y0 + 1 : y0;
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const std::size_t stride = static_cast<std::size_t>(w) * 3;
    const std::uint8_t* p00 = src + static_cast<std::size_t>(y0) * stride + x0 * 3;
    const std::uint8_t* p10 = src + static_cast<std::size_t>(y0) * stride + x1 * 3;
    const std::uint8_t* p01 = src + static_cast<std::size_t>(y1) * stride + x0 * 3;
    const std::uint8_t* p11 = src + static_cast<std::size_t>(y1) * stride + x1 * 3;
    float3 out;
    const float w00 = (1.0f - tx) * (1.0f - ty), w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty, w11 = tx * ty;
    out.x = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    out.y = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    out.z = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
    return out;
}

// Keys cubic weight (a = -0.5, Catmull-Rom) for bicubic sampling.
__device__ inline float ak_cubic_weight(float x) {
    const float ax = fabsf(x);
    if (ax <= 1.0f) return 1.5f * ax * ax * ax - 2.5f * ax * ax + 1.0f;
    if (ax < 2.0f) return -0.5f * ax * ax * ax + 2.5f * ax * ax - 4.0f * ax + 2.0f;
    return 0.0f;
}

__device__ inline float3 ak_sample_bicubic_bgr(const std::uint8_t* src, int w,
                                               int h, float fx, float fy) {
    const int cx = static_cast<int>(floorf(fx));
    const int cy = static_cast<int>(floorf(fy));
    // Separable weights once per pixel (the four Catmull-Rom weights sum
    // to 1 for any phase, clamped taps included, so no renormalization).
    float wx[4], wy[4];
    for (int i = 0; i < 4; ++i)
        wx[i] = ak_cubic_weight(fx - static_cast<float>(cx - 1 + i));
    for (int j = 0; j < 4; ++j)
        wy[j] = ak_cubic_weight(fy - static_cast<float>(cy - 1 + j));
    float3 acc{0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int yy = ak_clampi(cy - 1 + j, 0, h - 1);
        const std::uint8_t* row =
            src + (static_cast<std::size_t>(yy) * w) * 3;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int xx = ak_clampi(cx - 1 + i, 0, w - 1);
            const float ww = wy[j] * wx[i];
            const std::uint8_t* p = row + xx * 3;
            acc.x += ww * static_cast<float>(p[0]);
            acc.y += ww * static_cast<float>(p[1]);
            acc.z += ww * static_cast<float>(p[2]);
        }
    }
    return acc;
}

__device__ inline std::uint8_t ak_clamp_u8(float v) {
    return static_cast<std::uint8_t>(rintf(fminf(fmaxf(v, 0.0f), 255.0f)));
}

// Sobel luminance gradient -> edge-aware directional deblur: sharpen only
// along the gradient direction (across the edge), only where the gradient
// magnitude says there is an edge. Flat areas are copied untouched.
__global__ void anime4k_sharpen_kernel(const std::uint8_t* __restrict__ src,
                                       int w, int h, float strength,
                                       std::uint8_t* __restrict__ dst) {
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         idx < numel; idx += step) {
        const int x = static_cast<int>(idx % static_cast<std::size_t>(w));
        const int y = static_cast<int>(idx / static_cast<std::size_t>(w));
        std::uint8_t* out = dst + idx * 3;
        const std::uint8_t* ctr = src + idx * 3;
        const float l00 = ak_luma_at(src, w, h, x - 1, y - 1);
        const float l01 = ak_luma_at(src, w, h, x, y - 1);
        const float l02 = ak_luma_at(src, w, h, x + 1, y - 1);
        const float l10 = ak_luma_at(src, w, h, x - 1, y);
        const float l12 = ak_luma_at(src, w, h, x + 1, y);
        const float l20 = ak_luma_at(src, w, h, x - 1, y + 1);
        const float l21 = ak_luma_at(src, w, h, x, y + 1);
        const float l22 = ak_luma_at(src, w, h, x + 1, y + 1);
        const float gx = (l02 + 2.0f * l12 + l22) - (l00 + 2.0f * l10 + l20);
        const float gy = (l20 + 2.0f * l21 + l22) - (l00 + 2.0f * l01 + l02);
        const float mag = sqrtf(gx * gx + gy * gy);
        // Sobel step-edge response tops out at 4*255; normalize to [0,1].
        const float edge = ak_smoothstep(0.03f, 0.25f, mag * (1.0f / 1020.0f));
        if (strength <= 0.0f || edge <= 0.0f || mag < 1e-4f) {
            out[0] = ctr[0];
            out[1] = ctr[1];
            out[2] = ctr[2];
            continue;
        }
        const float dx = gx / mag, dy = gy / mag;
        const float3 pp = ak_sample_bilinear_bgr(src, w, h,
                                                 static_cast<float>(x) + dx,
                                                 static_cast<float>(y) + dy);
        const float3 pm = ak_sample_bilinear_bgr(src, w, h,
                                                 static_cast<float>(x) - dx,
                                                 static_cast<float>(y) - dy);
        const float alpha = strength * edge * 2.0f;
        const float c0 = static_cast<float>(ctr[0]);
        const float c1 = static_cast<float>(ctr[1]);
        const float c2 = static_cast<float>(ctr[2]);
        // Bound the deblur delta and fade it near white so bright skies /
        // paper highlights are sharpened without clipping to pure white.
        const float lim = 40.0f * strength;
        const auto sharpen_ch = [lim, alpha](float c, float pp_c, float pm_c) {
            float d = alpha * (2.0f * c - pp_c - pm_c);
            d = fminf(fmaxf(d, -lim), lim);
            if (d > 0.0f) {
                d *= fminf(fmaxf((255.0f - c) * (1.0f / 48.0f), 0.0f), 1.0f);
            }
            return c + d;
        };
        out[0] = ak_clamp_u8(sharpen_ch(c0, pp.x, pm.x));
        out[1] = ak_clamp_u8(sharpen_ch(c1, pp.y, pm.y));
        out[2] = ak_clamp_u8(sharpen_ch(c2, pp.z, pm.z));
    }
}

// 2x Catmull-Rom bicubic upscale (BGR8 -> BGR8 at 2w x 2h).
__global__ void anime4k_upscale2x_kernel(const std::uint8_t* __restrict__ src,
                                         int w, int h,
                                         std::uint8_t* __restrict__ dst) {
    const int ow = w * 2, oh = h * 2;
    const std::size_t numel = static_cast<std::size_t>(ow) * oh;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         idx < numel; idx += step) {
        const int ox = static_cast<int>(idx % static_cast<std::size_t>(ow));
        const int oy = static_cast<int>(idx / static_cast<std::size_t>(ow));
        const float fx = (static_cast<float>(ox) + 0.5f) * 0.5f - 0.5f;
        const float fy = (static_cast<float>(oy) + 0.5f) * 0.5f - 0.5f;
        const float3 c = ak_sample_bicubic_bgr(src, w, h, fx, fy);
        std::uint8_t* out = dst + idx * 3;
        out[0] = ak_clamp_u8(c.x);
        out[1] = ak_clamp_u8(c.y);
        out[2] = ak_clamp_u8(c.z);
    }
}

void ak_launch_sharpen(const std::uint8_t* src, int w, int h, float strength,
                       std::uint8_t* dst, cudaStream_t stream) {
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    anime4k_sharpen_kernel<<<blocks_for(numel), 256, 0, stream>>>(
        src, w, h, strength, dst);
}

void ak_launch_upscale2x(const std::uint8_t* src, int w, int h,
                         std::uint8_t* dst, cudaStream_t stream) {
    const std::size_t numel = static_cast<std::size_t>(w * 2) * (h * 2);
    anime4k_upscale2x_kernel<<<blocks_for(numel), 256, 0, stream>>>(src, w, h,
                                                                    dst);
}

}  // namespace

Anime4kOutput anime4k_finish_u8(const std::uint8_t* src_bgr, int w, int h,
                                float strength, int upscale_factor,
                                GpuArena& arena, cudaStream_t stream) {
    Anime4kOutput result{src_bgr, w, h};
    if (src_bgr == nullptr || w <= 0 || h <= 0) return result;
    strength = fminf(fmaxf(strength, 0.0f), 1.0f);
    const int upscale = upscale_factor >= 2 ? 2 : 1;
    if (strength <= 0.0f && upscale == 1) return result;

    if (upscale == 2) {
        const int ow = w * 2, oh = h * 2;
        const std::size_t out_bytes =
            static_cast<std::size_t>(ow) * oh * 3;
        std::uint8_t* tmp = nullptr;
        try {
            tmp = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(out_bytes));
        } catch (...) {
            return result;  // no room: degrade to the un-upscaled finish
        }
        ak_launch_upscale2x(src_bgr, w, h, tmp, stream);
        result = Anime4kOutput{tmp, ow, oh};
        if (strength <= 0.0f) return result;
        try {
            auto* dst =
                reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(out_bytes));
            ak_launch_sharpen(tmp, ow, oh, strength, dst, stream);
            return Anime4kOutput{dst, ow, oh};
        } catch (...) {
            return result;  // upscaled but unsharpened beats failing
        }
    }

    const std::size_t in_bytes = static_cast<std::size_t>(w) * h * 3;
    std::uint8_t* dst = nullptr;
    try {
        dst = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes));
    } catch (...) {
        return result;
    }
    ak_launch_sharpen(src_bgr, w, h, strength, dst, stream);
    return Anime4kOutput{dst, w, h};
}

namespace {

__device__ inline float ak_sample_channel_bilinear(const std::uint8_t* src, int w,
                                                   int h, int c, float fx,
                                                   float fy) {
    const float cx = fminf(fmaxf(fx, 0.0f), static_cast<float>(w - 1));
    const float cy = fminf(fmaxf(fy, 0.0f), static_cast<float>(h - 1));
    const int x0 = static_cast<int>(cx);
    const int y0 = static_cast<int>(cy);
    const int x1 = (x0 + 1 < w) ? x0 + 1 : x0;
    const int y1 = (y0 + 1 < h) ? y0 + 1 : y0;
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);
    const std::size_t stride = static_cast<std::size_t>(w) * 3;
    const float v00 = src[static_cast<std::size_t>(y0) * stride + x0 * 3 + c];
    const float v10 = src[static_cast<std::size_t>(y0) * stride + x1 * 3 + c];
    const float v01 = src[static_cast<std::size_t>(y1) * stride + x0 * 3 + c];
    const float v11 = src[static_cast<std::size_t>(y1) * stride + x1 * 3 + c];
    return (v00 * (1.0f - tx) + v10 * tx) * (1.0f - ty) +
           (v01 * (1.0f - tx) + v11 * tx) * ty;
}

// Radial chromatic aberration: R/B channels sampled along the offset
// from the image center, growing with the squared distance (max shift
// 5 px at the corners at strength 1). Green stays put.
__global__ void print_ca_kernel(const std::uint8_t* __restrict__ src, int w,
                                int h, float strength,
                                std::uint8_t* __restrict__ dst) {
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const float cx = static_cast<float>(w - 1) * 0.5f;
    const float cy = static_cast<float>(h - 1) * 0.5f;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         idx < numel; idx += step) {
        const int x = static_cast<int>(idx % static_cast<std::size_t>(w));
        const int y = static_cast<int>(idx / static_cast<std::size_t>(w));
        const float nx = (static_cast<float>(x) - cx) / fmaxf(cx, 1.0f);
        const float ny = (static_cast<float>(y) - cy) / fmaxf(cy, 1.0f);
        const float shift = strength * 5.0f * 0.5f * (nx * nx + ny * ny);
        const float ox = nx * shift, oy = ny * shift;
        const float fx = static_cast<float>(x), fy = static_cast<float>(y);
        std::uint8_t* out = dst + idx * 3;
        out[0] = ak_clamp_u8(ak_sample_channel_bilinear(src, w, h, 0, fx + ox, fy + oy));
        out[1] = src[idx * 3 + 1];
        out[2] = ak_clamp_u8(ak_sample_channel_bilinear(src, w, h, 2, fx - ox, fy - oy));
    }
}

// Rotated Ben-Day screen: per rotated cell, sample the color at the dot
// center, size the dot by that color's darkness (slight overlap for a
// gooey ink feel), and blend the halftone rendering over the source.
__global__ void print_halftone_kernel(const std::uint8_t* __restrict__ src,
                                      int w, int h, float strength,
                                      std::uint8_t* __restrict__ dst) {
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    constexpr float kCell = 7.0f;
    constexpr float kCos = 0.9659258f;  // 15 degrees
    constexpr float kSin = 0.2588190f;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         idx < numel; idx += step) {
        const int x = static_cast<int>(idx % static_cast<std::size_t>(w));
        const int y = static_cast<int>(idx / static_cast<std::size_t>(w));
        const float fx = static_cast<float>(x), fy = static_cast<float>(y);
        const float u = (fx * kCos + fy * kSin) / kCell;
        const float v = (-fx * kSin + fy * kCos) / kCell;
        const float iu = floorf(u), iv = floorf(v);
        const float du = (u - iu - 0.5f) * kCell;
        const float dv = (v - iv - 0.5f) * kCell;
        const float dist = sqrtf(du * du + dv * dv);
        const float cu = (iu + 0.5f) * kCell, cv = (iv + 0.5f) * kCell;
        const float center_x = cu * kCos - cv * kSin;
        const float center_y = cu * kSin + cv * kCos;
        const float3 cc = ak_sample_bilinear_bgr(src, w, h, center_x, center_y);
        const float lum = (114.0f * cc.x + 587.0f * cc.y + 299.0f * cc.z) *
                          (1.0f / 255000.0f);
        const float coverage = fminf(fmaxf((1.0f - lum) * 1.25f, 0.0f), 1.0f);
        const float radius = kCell * 0.5f * sqrtf(coverage) * 1.15f;
        const float inside = 1.0f - ak_smoothstep(radius - 0.8f, radius + 0.8f, dist);
        const std::uint8_t* ctr = src + idx * 3;
        std::uint8_t* out = dst + idx * 3;
        for (int c = 0; c < 3; ++c) {
            const float orig = static_cast<float>(ctr[c]);
            const float paper = orig * 0.25f + 235.0f * 0.75f;
            const float dot = (c == 0 ? cc.x : (c == 1 ? cc.y : cc.z)) * 0.92f;
            const float ht = paper + (dot - paper) * inside;
            out[c] = ak_clamp_u8(orig + (ht - orig) * strength);
        }
    }
}

__device__ inline std::uint32_t ak_hash2(int x, int y, std::uint32_t seed) {
    std::uint32_t h = seed ^ static_cast<std::uint32_t>(x * 374761393) ^
                      static_cast<std::uint32_t>(y * 668265263);
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

__device__ inline float ak_value_noise(float x, float y, std::uint32_t seed) {
    const int xi = static_cast<int>(floorf(x));
    const int yi = static_cast<int>(floorf(y));
    const float tx = x - static_cast<float>(xi);
    const float ty = y - static_cast<float>(yi);
    const float sx = tx * tx * (3.0f - 2.0f * tx);
    const float sy = ty * ty * (3.0f - 2.0f * ty);
    const float v00 = static_cast<float>(ak_hash2(xi, yi, seed)) *
                      (1.0f / 4294967295.0f) * 2.0f - 1.0f;
    const float v10 = static_cast<float>(ak_hash2(xi + 1, yi, seed)) *
                      (1.0f / 4294967295.0f) * 2.0f - 1.0f;
    const float v01 = static_cast<float>(ak_hash2(xi, yi + 1, seed)) *
                      (1.0f / 4294967295.0f) * 2.0f - 1.0f;
    const float v11 = static_cast<float>(ak_hash2(xi + 1, yi + 1, seed)) *
                      (1.0f / 4294967295.0f) * 2.0f - 1.0f;
    return (v00 * (1.0f - sx) + v10 * sx) * (1.0f - sy) +
           (v01 * (1.0f - sx) + v11 * sx) * sy;
}

// Procedural paper grain: fine noise plus elongated horizontal fibers,
// multiplied stronger on paper (bright) than on ink.
__global__ void print_grain_kernel(const std::uint8_t* __restrict__ src, int w,
                                   int h, float strength,
                                   std::uint8_t* __restrict__ dst) {
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         idx < numel; idx += step) {
        const int x = static_cast<int>(idx % static_cast<std::size_t>(w));
        const int y = static_cast<int>(idx / static_cast<std::size_t>(w));
        const std::uint8_t* ctr = src + idx * 3;
        const float lum = (114.0f * ctr[0] + 587.0f * ctr[1] + 299.0f * ctr[2]) *
                          (1.0f / 255000.0f);
        const float paper_mask = ak_smoothstep(0.2f, 0.85f, lum);
        const float fx = static_cast<float>(x), fy = static_cast<float>(y);
        const float fine = ak_value_noise(fx * 0.4f, fy * 0.4f, 12345u);
        const float fiber = ak_value_noise(fx * 0.08f, fy * 0.3f, 6789u);
        const float g = fminf(fmaxf(0.75f * fine + 0.55f * fiber, -1.0f), 1.0f);
        const float factor = 1.0f + strength * 0.32f * g *
                                     (0.30f + 0.70f * paper_mask);
        std::uint8_t* out = dst + idx * 3;
        out[0] = ak_clamp_u8(static_cast<float>(ctr[0]) * factor);
        out[1] = ak_clamp_u8(static_cast<float>(ctr[1]) * factor);
        out[2] = ak_clamp_u8(static_cast<float>(ctr[2]) * factor);
    }
}

}  // namespace

PrintFinishOutput print_finish_u8(const std::uint8_t* src_bgr, int w, int h,
                                  PrintFinishParams params, GpuArena& arena,
                                  cudaStream_t stream) {
    PrintFinishOutput result{src_bgr, w, h};
    if (src_bgr == nullptr || w <= 0 || h <= 0) return result;
    const float ca = fminf(fmaxf(params.chromatic_aberration, 0.0f), 1.0f);
    const float ht = fminf(fmaxf(params.halftone, 0.0f), 1.0f);
    const float grain = fminf(fmaxf(params.paper_grain, 0.0f), 1.0f);
    if (ca <= 0.0f && ht <= 0.0f && grain <= 0.0f) return result;

    const std::size_t bytes = static_cast<std::size_t>(w) * h * 3;
    const auto stage = [&](const std::uint8_t* in, auto launch) {
        std::uint8_t* dst = nullptr;
        try {
            dst = reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(bytes));
        } catch (...) {
            return in;  // degrade: keep the previous stage's buffer
        }
        launch(in, dst);
        return static_cast<const std::uint8_t*>(dst);
    };

    // Sanitize the requested permutation (fall back to CA -> halftone ->
    // grain for anything that is not a true permutation of {0,1,2}).
    int order[3] = {params.order[0], params.order[1], params.order[2]};
    {
        bool seen[3] = {false, false, false};
        bool valid = true;
        for (int id : order) {
            if (id < 0 || id > 2 || seen[id]) valid = false;
            else seen[id] = true;
        }
        if (!valid) { order[0] = 0; order[1] = 1; order[2] = 2; }
    }
    const std::uint8_t* cur = src_bgr;
    for (int id : order) {
        if (id == 0 && ca > 0.0f) {
            cur = stage(cur, [&](const std::uint8_t* in, std::uint8_t* dst) {
                const std::size_t numel = static_cast<std::size_t>(w) * h;
                print_ca_kernel<<<blocks_for(numel), 256, 0, stream>>>(in, w, h, ca, dst);
            });
        } else if (id == 1 && ht > 0.0f) {
            cur = stage(cur, [&](const std::uint8_t* in, std::uint8_t* dst) {
                const std::size_t numel = static_cast<std::size_t>(w) * h;
                print_halftone_kernel<<<blocks_for(numel), 256, 0, stream>>>(in, w, h, ht, dst);
            });
        } else if (id == 2 && grain > 0.0f) {
            cur = stage(cur, [&](const std::uint8_t* in, std::uint8_t* dst) {
                const std::size_t numel = static_cast<std::size_t>(w) * h;
                print_grain_kernel<<<blocks_for(numel), 256, 0, stream>>>(in, w, h, grain, dst);
            });
        }
    }
    return PrintFinishOutput{cur, w, h};
}

namespace {

__global__ void bgr_to_rgba_kernel(const std::uint8_t* __restrict__ src,
                                   std::uint8_t* __restrict__ dst,
                                   std::size_t numel) {
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                               threadIdx.x;
         i < numel; i += step) {
        const std::uint8_t* s = src + i * 3;
        std::uint8_t* d = dst + i * 4;
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = 255;
    }
}

}  // namespace

void bgr_to_rgba_u8(const std::uint8_t* src_bgr_device,
                    std::uint8_t* dst_rgba_device, int w, int h,
                    cudaStream_t stream) {
    if (src_bgr_device == nullptr || dst_rgba_device == nullptr || w <= 0 || h <= 0) {
        fail("bgr_to_rgba_u8: bad args");
    }
    const std::size_t numel = static_cast<std::size_t>(w) * h;
    bgr_to_rgba_kernel<<<blocks_for(numel), 256, 0, stream>>>(
        src_bgr_device, dst_rgba_device, numel);
}

}  // namespace manga