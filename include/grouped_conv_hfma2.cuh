#pragma once

// Specialized NCHW Conv2D 3x3, groups=32 kernel for TU116 (sm_75).
// cuDNN's grouped FP16 kernels under-parallelize per group on this device
// (C_per_group is only 4/8/16), so this kernel tiles one group per block:
// input tile (with dilation halo) and halved2-packed weights live in
// __shared__ memory, accumulation is FP32 via FMA, output FP16.

#include "tensor.hpp"

#include <cuda_runtime.h>

namespace manga {

// Host-side applicability predicate (also used by the cuDNN dispatcher to
// decide whether to micro-benchmark this kernel against cuDNN).
inline bool grouped_conv3x3_applicable(int cin, int cout, int kh, int kw,
                                       int stride_h, int stride_w, int pad_h,
                                       int pad_w, int dil_h, int dil_w, int groups) {
    if (groups != 32 || kh != 3 || kw != 3 || stride_h != 1 || stride_w != 1) {
        return false;
    }
    if (dil_h != dil_w || pad_h != dil_h || pad_w != dil_w) return false;
    if (dil_h != 1 && dil_h != 2 && dil_h != 4) return false;
    if (cin % groups != 0 || cout % groups != 0) return false;
    const int cpg = cin / groups;
    const int cog = cout / groups;
    return (cpg == 4 || cpg == 8 || cpg == 16) && cog == cpg;
}

// y = act(conv3x3_grouped(x, W) + bias). NCHW, stride 1, pad == dilation,
// groups == 32, weight OIHW [cout, cin/groups, 3, 3]. `relu_fused` applies
// ReLU in the epilogue (encoder conv2); LeakyReLU stays a separate kernel.
void grouped_conv3x3_hfma2_fp16(const GpuTensor& input, const GpuTensor& weight,
                                const GpuTensor* bias, GpuTensor& output,
                                int dilation, bool relu_fused, int groups,
                                cudaStream_t stream = 0);

}  // namespace manga