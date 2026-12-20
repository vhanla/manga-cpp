#pragma once

// Custom sm_75 kernels. Layout stays NCHW: Phase 3 measured that cuDNN
// NHWC FP16 has zero viable algorithms on this GTX 1650 (TU116 has no
// Tensor Cores; NHWC kernels are tensor-core only), so activations/weights
// remain NCHW/OIHW and the wins come from benchmarked algorithm selection,
// CUDA graphs, fused SE epilogues and 128-bit vectorized elementwise ops.

#include "tensor.hpp"

#include <cstdint>
#include <cuda_runtime.h>
#include <span>

namespace manga {

struct ColorHint {
    int x = 0;
    int y = 0;
    int radius = 1;
    std::uint8_t r = 255;
    std::uint8_t g = 255;
    std::uint8_t b = 255;
    std::uint8_t reserved = 0;
};

struct PackedInput {
    GpuTensor input;  // [1,5,H,W] NCHW FP16 network input
    GpuTensor gray;   // [1,1,H,W] contiguous channel-0 view for the encoder
    int src_h = 0, src_w = 0;
    int dst_h = 0, dst_w = 0;
};

// ch0 = gray/255 in [0,1] (upstream), ch1..3 = hint RGB [-1,1]*mask, ch4 = mask.
PackedInput pack_input_5ch_fp16(const std::uint8_t* gray_device, int src_h, int src_w,
                                const ColorHint* hints_device, int hint_count,
                                GpuArena& arena, int max_long_side = 576,
                                cudaStream_t stream = 0);

void leaky_relu_fp16(const GpuTensor& in, GpuTensor& out, float alpha = 0.2f,
                     cudaStream_t stream = 0);
void relu_fp16(const GpuTensor& in, GpuTensor& out, cudaStream_t stream = 0);
void tanh_fp16(const GpuTensor& in, GpuTensor& out, cudaStream_t stream = 0);

// SE in place: GAP -> FC1+ReLU -> FC2+Sigmoid -> x *= scale.
void se_block_fp16(GpuTensor& x, const GpuTensor& conv1_w, const GpuTensor& conv1_b,
                   const GpuTensor& conv2_w, const GpuTensor& conv2_b,
                   GpuArena& arena, cudaStream_t stream = 0);

// SE + residual fused epilogue: out = act(branch*scale + residual), replacing
// se_block + add_residual + relu launches in SE-ResNeXt blocks.
void se_residual_fp16(const GpuTensor& branch, const GpuTensor& residual,
                      GpuTensor& out, bool relu_after, const GpuTensor& conv1_w,
                      const GpuTensor& conv1_b, const GpuTensor& conv2_w,
                      const GpuTensor& conv2_b, GpuArena& arena,
                      cudaStream_t stream = 0);

void add_residual_fp16(const GpuTensor& a, const GpuTensor& b, GpuTensor& out,
                       cudaStream_t stream = 0);
void concat_channels_fp16(std::span<const GpuTensor* const> inputs, GpuTensor& out,
                          cudaStream_t stream = 0);
void pixel_shuffle_2x_fp16(const GpuTensor& in, GpuTensor& out,
                           cudaStream_t stream = 0);

// Direct gather transposed conv for the deconv guide branch (groups=1,
// weight [Cin,Cout,KH,KW] PyTorch layout), no fused activation.
void conv_transpose2d_fp16(const GpuTensor& in, const GpuTensor& weight,
                           const GpuTensor* bias, GpuTensor& out, int stride_h,
                           int stride_w, int pad_h, int pad_w, int out_pad_h,
                           int out_pad_w, cudaStream_t stream = 0);

// im2col for dense 3x3 stride-1 pad-1 convs: fills col[K][cols] row-major
// (K = Cin*9, k = ((cin*3)+kh)*3+kw) for pixel columns [col_start,
// col_start+col_count) of the [1,Cin,H,W] input (output HxW == input HxW).
void im2col_3x3_fp16(const GpuTensor& input, __half* col, int col_start,
                     int col_count, cudaStream_t stream = 0);

// In-place epilogue over a conv output: v += bias[c] (when bias != null),
// then optional ReLU. Used after the cuBLAS GEMM path.
void conv_bias_epilogue_fp16(GpuTensor& io, const GpuTensor* bias, bool relu,
                             cudaStream_t stream = 0);

// Levels pre-processing on a grayscale u8 buffer (in-place-safe):
// t = clamp((v - black_point) / (white_point - black_point)); out = t^(1/gamma).
void levels_adjust_u8(const std::uint8_t* in, std::uint8_t* out, int numel,
                      float black_point, float white_point, float gamma,
                      cudaStream_t stream = 0);

// Difference-of-Gaussians lineart cleanup on a grayscale u8 buffer:
// separable binomial blurs (sigma ~1 vs ~1.7), edge strengthening on the
// dark side of edges (thick lines are preserved via min with the lightly
// blurred gray) and soft paper flattening in flat areas. tmp1/tmp2 are
// full-size scratch buffers; dst may alias src. strength in [0,1].
void dog_lineart_u8(const std::uint8_t* src, std::uint8_t* tmp1, std::uint8_t* tmp2,
                    std::uint8_t* dst, int w, int h, float strength,
                    cudaStream_t stream = 0);

// Soft Sauvola-style paper flattening on a grayscale u8 buffer: local
// mean/std on a 16 px grid (grid_mean/grid_std hold one float per cell),
// flat-field gain toward paper white, and paper-side pixels (above the
// Sauvola threshold T = mean*(1 + k*(std/R - 1))) pulled to uniform paper,
// which removes illumination gradients, spine shadow and faint
// bleed-through while leaving ink and tones intact. dst may alias src.
void sauvola_clean_u8(const std::uint8_t* src, float* grid_mean, float* grid_std,
                      std::uint8_t* dst, int w, int h, float strength,
                      cudaStream_t stream = 0);

struct LabFuseParams {
    float lab_intensity = 1.0f;  // 0 = original gray, 1 = full LAB-fused color
    float ink_strength = 0.0f;   // multiply ink mask from the preprocessed gray
    float color_hold = 0.0f;     // ring-sampled dark+saturated line tint
    float vibrance = 0.0f;       // LAB saturation scale (skin tones protected)
    float brightness = 0.0f;     // [-0.5, 0.5] additive offset on the final RGB
    float contrast = 1.0f;       // [0.5, 1.5] contrast around mid-grey
    float pastel_revive = 0.0f;  // [0,1] OkLch pastel chroma revival (0 = off)
};

void lab_fuse_highres_u8(const GpuTensor& low_rgb,
                         const std::uint8_t* gray_orig_device, int orig_h, int orig_w,
                         std::uint8_t* out_bgr_device,
                         LabFuseParams params = {}, cudaStream_t stream = 0);

// Optional Anime4K-style finish over a BGR8 buffer: Sobel luminance
// gradient + directional (along-gradient) deblur sharpening, optionally
// preceded by a 2x Catmull-Rom bicubic upscale with sharpening applied at
// the upscaled resolution. Buffers are allocated from the caller's arena
// at exactly w*upscale x h*upscale (no fixed caps); when strength == 0 and
// upscale == 1 the source buffer is returned untouched, and when the
// arena cannot hold an intermediate the finish degrades gracefully to
// the previous stage instead of failing the whole job.
struct Anime4kOutput {
    const std::uint8_t* data = nullptr;
    int w = 0, h = 0;
};
Anime4kOutput anime4k_finish_u8(const std::uint8_t* src_bgr, int w, int h,
                                float strength, int upscale_factor,
                                GpuArena& arena, cudaStream_t stream = 0);

// Optional print finish over a BGR8 buffer, applied after the Anime4K
// stage: radial chromatic aberration, rotated Ben-Day halftone screen,
// and procedural paper grain (all strengths in [0,1], 0 = stage skipped
// and buffers untouched). Arena-backed like anime4k_finish_u8, with the
// same graceful degradation when an intermediate does not fit.
struct PrintFinishParams {
    float paper_grain = 0.0f;
    float halftone = 0.0f;
    float chromatic_aberration = 0.0f;
    int order[3] = {0, 1, 2};  // stage ids: 0=CA, 1=halftone, 2=grain
};
struct PrintFinishOutput {
    const std::uint8_t* data = nullptr;
    int w = 0, h = 0;
};
PrintFinishOutput print_finish_u8(const std::uint8_t* src_bgr, int w, int h,
                                  PrintFinishParams params, GpuArena& arena,
                                  cudaStream_t stream = 0);

// BGR8 -> RGBA8 device-to-device conversion (for zero-copy display interop).
void bgr_to_rgba_u8(const std::uint8_t* src_bgr_device,
                    std::uint8_t* dst_rgba_device, int w, int h,
                    cudaStream_t stream = 0);

}  // namespace manga