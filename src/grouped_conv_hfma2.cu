#include "grouped_conv_hfma2.cuh"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace manga {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::invalid_argument("grouped_conv_hfma2: " + msg);
}

constexpr int kTile = 16;       // spatial tile per block (16x16 pixels)
constexpr int kThreads = 256;   // one thread per tile pixel

template <bool RELU>
__global__ void grouped_conv3x3_kernel(const __half* __restrict__ in,
                                       const __half* __restrict__ weight,
                                       const __half* __restrict__ bias,
                                       __half* __restrict__ out, int cin, int cout,
                                       int h, int w, int groups, int cpg, int cog,
                                       int dil, int tile_h, int tile_w) {
    extern __shared__ __align__(16) __half smem[];
    const int g = blockIdx.z % groups;
    const int n = blockIdx.z / groups;
    const int x0 = blockIdx.x * kTile;
    const int y0 = blockIdx.y * kTile;
    const int tid = threadIdx.x;

    __half* in_s = smem;  // [cpg][tile_h][tile_w]
    __half2* w_s = reinterpret_cast<__half2*>(smem + cpg * tile_h * tile_w);
    // w_s layout: [co_pair][ci][kh][kw] as packed half2 (co, co+1).

    // Cooperative input tile load (zero halo outside the image).
    const int in_elems = cpg * tile_h * tile_w;
    for (int idx = tid; idx < in_elems; idx += kThreads) {
        const int c = idx / (tile_h * tile_w);
        const int rem = idx % (tile_h * tile_w);
        const int sy = rem / tile_w;
        const int sx = rem % tile_w;
        const int gy = y0 + sy - dil;
        const int gx = x0 + sx - dil;
        __half v = __float2half(0.0f);
        if (gy >= 0 && gy < h && gx >= 0 && gx < w) {
            v = in[((static_cast<std::size_t>(n * cin + g * cpg + c) * h + gy) * w) + gx];
        }
        in_s[idx] = v;
    }
    // Cooperative weight load, repacked into half2 pairs along cout.
    const int w_elems = cog * cpg * 9;
    for (int idx = tid; idx < w_elems; idx += kThreads) {
        const int co = idx / (cpg * 9);
        const int rem = idx % (cpg * 9);
        const int ci = rem / 9;
        const int kh = (rem % 9) / 3;
        const int kw = rem % 3;
        const int pair = co / 2;
        const int lane = co % 2;
        const std::size_t widx =
            (((static_cast<std::size_t>(g * cog + co) * cpg + ci) * 3 + kh) * 3 + kw);
        __half* wflat = reinterpret_cast<__half*>(w_s);
        wflat[((pair * cpg + ci) * 9 + kh * 3 + kw) * 2 + lane] = weight[widx];
    }
    __syncthreads();

    const int tx = tid % kTile;
    const int ty = tid / kTile;
    const int ox = x0 + tx;
    const int oy = y0 + ty;
    if (ox >= w || oy >= h) return;

    const int pairs = cog / 2;
    for (int p = 0; p < pairs; ++p) {
        const int co0 = g * cog + 2 * p;
        float acc0 = bias != nullptr ? __half2float(bias[co0]) : 0.0f;
        float acc1 = bias != nullptr ? __half2float(bias[co0 + 1]) : 0.0f;
        for (int ci = 0; ci < cpg; ++ci) {
            const __half* in_row_base =
                in_s + (ci * tile_h + ty) * tile_w + tx;
            const __half2* wrow =
                w_s + (p * cpg + ci) * 9;
            for (int kh = 0; kh < 3; ++kh) {
                const __half* in_row = in_row_base + kh * dil * tile_w;
                for (int kw = 0; kw < 3; ++kw) {
                    const float iv = __half2float(in_row[kw * dil]);
                    const float2 wf = __half22float2(wrow[kh * 3 + kw]);
                    acc0 = __fmaf_rn(iv, wf.x, acc0);
                    acc1 = __fmaf_rn(iv, wf.y, acc1);
                }
            }
        }
        if (RELU) {
            acc0 = acc0 > 0.0f ? acc0 : 0.0f;
            acc1 = acc1 > 0.0f ? acc1 : 0.0f;
        }
        const std::size_t oidx = static_cast<std::size_t>(oy) * w + ox;
        out[(static_cast<std::size_t>(n * cout + co0) * h * w) + oidx] =
            __float2half(acc0);
        out[(static_cast<std::size_t>(n * cout + co0 + 1) * h * w) + oidx] =
            __float2half(acc1);
    }
}

}  // namespace

void grouped_conv3x3_hfma2_fp16(const GpuTensor& input, const GpuTensor& weight,
                                const GpuTensor* bias, GpuTensor& output, int dilation,
                                bool relu_fused, int groups, cudaStream_t stream) {
    if (input.ndim != 4 || weight.ndim != 4 || output.ndim != 4 ||
        input.data == nullptr || weight.data == nullptr || output.data == nullptr) {
        fail("bad tensors");
    }
    if (!grouped_conv3x3_applicable(input.c, output.c, weight.shape[2],
                                    weight.shape[3], 1, 1, dilation, dilation,
                                    dilation, dilation, groups)) {
        fail("problem shape not applicable (need 3x3, stride1, pad==dilation in "
             "{1,2,4}, groups=32, C_per_group in {4,8,16}, cout/group == cin/group)");
    }
    if (weight.shape[0] != output.c || weight.shape[1] != input.c / groups ||
        weight.shape[2] != 3 || weight.shape[3] != 3 || output.n != input.n ||
        output.h != input.h || output.w != input.w) {
        fail("shape mismatch");
    }
    if (bias != nullptr && bias->numel() != static_cast<std::size_t>(output.c)) {
        fail("bias size mismatch");
    }

    const int cpg = input.c / groups;
    const int cog = output.c / groups;
    const int tile_h = kTile + 2 * dilation;
    const int tile_w = kTile + 2 * dilation;
    const std::size_t smem_elems =
        static_cast<std::size_t>(cpg) * tile_h * tile_w +
        static_cast<std::size_t>(cog) * cpg * 9;
    const std::size_t smem_bytes = smem_elems * sizeof(__half);
    if (smem_bytes > 48 * 1024) fail("shared memory budget exceeded");

    const dim3 grid((input.w + kTile - 1) / kTile, (input.h + kTile - 1) / kTile,
                    static_cast<unsigned>(input.n * groups));
    const dim3 block(kThreads);
    if (relu_fused) {
        grouped_conv3x3_kernel<true><<<grid, block,
                                       static_cast<unsigned>(smem_bytes), stream>>>(
            input.data, weight.data, bias != nullptr ? bias->data : nullptr,
            output.data, input.c, output.c, input.h, input.w, groups, cpg, cog,
            dilation, tile_h, tile_w);
    } else {
        grouped_conv3x3_kernel<false><<<grid, block,
                                        static_cast<unsigned>(smem_bytes), stream>>>(
            input.data, weight.data, bias != nullptr ? bias->data : nullptr,
            output.data, input.c, output.c, input.h, input.w, groups, cpg, cog,
            dilation, tile_h, tile_w);
    }
}

}  // namespace manga