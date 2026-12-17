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
                           float color_hold, float vibrance) {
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
    const auto finish = [v, lab_intensity, mul](float c) -> std::uint8_t {
        const float blended = (v + lab_intensity * (c - v)) * mul;
        return static_cast<std::uint8_t>(rintf(fminf(fmaxf(blended, 0.0f), 1.0f) * 255.0f));
    };
    out_bgr[idx * 3 + 0] = finish(b);
    out_bgr[idx * 3 + 1] = finish(g);
    out_bgr[idx * 3 + 2] = finish(r);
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
        params.color_hold, params.vibrance);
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
        const float edge = ak_smoothstep(0.03f, 0.30f, mag * (1.0f / 1020.0f));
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
        const float alpha = strength * edge * 1.25f;
        const float c0 = static_cast<float>(ctr[0]);
        const float c1 = static_cast<float>(ctr[1]);
        const float c2 = static_cast<float>(ctr[2]);
        out[0] = ak_clamp_u8(c0 + alpha * (2.0f * c0 - pp.x - pm.x));
        out[1] = ak_clamp_u8(c1 + alpha * (2.0f * c1 - pp.y - pm.y));
        out[2] = ak_clamp_u8(c2 + alpha * (2.0f * c2 - pp.z - pm.z));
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

}  // namespace manga