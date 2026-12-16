#pragma once

// Exact Generator graph (ref/manga-colorization-v2/networks/models.py):
//   to0..to3 hint branch, SE-ResNeXt encoder (stem + layer1..3, NO maxpool
//   in SEResNeXt_Origin.forward), tunnel4 -> tunnel3 -> tunnel2 -> exit,
//   with skip concatenation. tunnel1 is constructed by the reference module
//   but never called in forward(), and to4 is likewise unused; both are
//   skipped here exactly as in models.py. deconv_for_decoder produces the
//   second (guide) output that upstream inference discards -- computed only
//   when ColorizeOptions::with_guide is set.

#include "cudnn_ops.hpp"
#include "kernels.cuh"
#include "weights_loader.hpp"

#include <array>
#include <cuda_runtime.h>
#include <span>
#include <unordered_map>
#include <string>
#include <vector>

namespace manga {

struct ColorizeOptions {
    int max_long_side = 576;      // packed-input long side cap (task spec)
    bool with_guide = false;      // also run deconv_for_decoder (guide head)
    float leaky_alpha = 0.2f;     // F.leaky_relu(..., 0.2) everywhere
    bool profile = false;         // per-stage cudaEvent timings (disables graphs)
    bool use_cuda_graphs = true;  // capture/replay the forward per packed size
};

// Per-stage forward timings (ms), filled when options.profile is set.
struct StageTimes {
    double to_ms = 0.0, stem_ms = 0.0, layer1_ms = 0.0, layer2_ms = 0.0,
           layer3_ms = 0.0, tunnel4_ms = 0.0, tunnel3_ms = 0.0, tunnel2_ms = 0.0,
           exit_ms = 0.0, guide_ms = 0.0;
};

// One profiled convolution (filled when options.profile is set).
struct ConvProfileEntry {
    std::string name;
    int cin = 0, cout = 0, h = 0, w = 0;
    int kernel = 0, groups = 1, dilation = 1;
    double ms = 0.0;
    int ev0 = -1, ev1 = -1;  // cudaEvent indices in the profile pool
};

struct ForwardOutput {
    GpuTensor color;  // [1,3,H,W] tanh output in [-1,1]
    GpuTensor guide;  // [1,3,H,W] deconv output, empty unless with_guide
};

class Colorizer {
public:
    Colorizer(const WeightStore& weights, GpuArena& arena, CudnnContext& cudnn,
              ColorizeOptions options = {});
    ~Colorizer();
    Colorizer(const Colorizer&) = delete;
    Colorizer& operator=(const Colorizer&) = delete;

    const StageTimes& last_profile() const noexcept { return last_profile_; }
    const std::vector<ConvProfileEntry>& conv_profile() const noexcept {
        return conv_profile_;
    }

    // Uploads hints (host -> device) and packs the 5-channel input. All
    // buffers come from the arena above the caller's session mark.
    PackedInput prepare(const std::uint8_t* gray_device, int src_h, int src_w,
                        std::span<const ColorHint> hints, cudaStream_t stream = 0);

    // Runs the network. Internal activations are allocated above the arena
    // position on entry and rewound on exit, except the returned color (and
    // optional guide) buffers, which stay valid until the caller rewinds
    // its own mark taken before prepare().
    // When use_cuda_graphs and not profiling, the first call for a packed
    // size runs a warmup forward (populating the cuDNN algorithm cache),
    // captures the identical allocation sequence into a cudaGraphExec_t and
    // launches it; later calls replay the graph in one launch. The graph
    // is valid only when the arena offset at entry matches the captured
    // one (the normal session-mark flow guarantees this); on mismatch the
    // plain implementation runs instead.
    ForwardOutput forward(const PackedInput& packed, cudaStream_t stream = 0);

private:
    ForwardOutput forward_impl(const PackedInput& packed, cudaStream_t stream);
    struct GraphEntry {
        cudaGraphExec_t exec = nullptr;
        std::size_t entry_offset = 0;
        ForwardOutput tensors;
    };
    enum class PostActivation { None, LeakyReLU };

    const GpuTensor& wt(const std::string& name) const;
    const GpuTensor* bias_of(const std::string& module_prefix) const;
    void run_conv(const GpuTensor& in, const std::string& module_prefix,
                  GpuTensor& out, const ConvParams& params, PostActivation post);
    void leaky_inplace(GpuTensor& t) const;

    GpuTensor to_block(const GpuTensor& x, const std::string& prefix, int first_stride);
    GpuTensor encoder_stem(const GpuTensor& gray);
    void encoder_block(const GpuTensor& x, const std::string& prefix, int stride,
                       GpuTensor& out);
    GpuTensor encoder_stage(const GpuTensor& x, const std::string& layer_prefix,
                            int first_stride);
    void resnext_block(const GpuTensor& x, GpuTensor& out, const std::string& prefix,
                       int dilate, int groups);
    GpuTensor run_tunnel(std::span<const GpuTensor* const> inputs,
                         const std::string& name, std::span<const int> dilates,
                         int groups);
    void run_deconv(const GpuTensor& x, GpuTensor& guide_out);

    int count_tunnel_bottlenecks(const std::string& tunnel_name) const;
    int count_encoder_blocks(const std::string& layer_prefix) const;
    static GpuArena::Checkpoint keep_after(GpuArena& arena, const GpuTensor& t);

    const WeightStore& weights_;
    GpuArena& arena_;
    CudnnContext& cudnn_;
    ColorizeOptions options_;
    cudaStream_t stream_ = 0;  // set by forward(); single-stream assumption
    StageTimes last_profile_{};
    std::array<cudaEvent_t, 11> prof_events_{};
    bool prof_ready_ = false;
    cudaStream_t capture_stream_ = nullptr;
    std::unordered_map<long long, GraphEntry> graphs_;
    std::vector<ConvProfileEntry> conv_profile_;
    std::vector<cudaEvent_t> conv_events_;
    int conv_ev_next_ = 0;
};

}  // namespace manga