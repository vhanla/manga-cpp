// Exact Generator graph (networks/models.py):
//   sketch --to0--> x0 --to1--> --to2--> --to3--> aux (128ch, H/8)
//          --encoder--> x1(H/2,64) x2(H/2,256) x3(H/4,512) x4(H/8,1024)
//   tunnel4(cat[x4,aux]) -> tunnel3(cat[out,x3]) -> tunnel2(cat[x,x2,x1])
//   -> exit(cat[x,x0]) + tanh   (tunnel1 and to4 are never called upstream)
// Arena discipline: every block allocates its persistent output FIRST and
// rewrites temps above a mark, then rewinds to just past that output. Peak
// activation memory is therefore ~2 live tensors per level, not the
// cumulative sum of all intermediates. forward() itself returns with the
// arena rewound to just past the color buffer (allocated first).

#include "colorizer.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>
#include <vector>

namespace manga {
namespace {

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("colorizer: " + msg);
}

// Output size of one conv axis: floor((in + 2*pad - dil*(k-1) - 1)/stride) + 1
int out_dim(int in, int kernel, int pad, int stride, int dilation = 1) {
    return (in + 2 * pad - dilation * (kernel - 1) - 1) / stride + 1;
}

ConvParams conv_params(int pad, int stride, int dilation = 1, int groups = 1,
                       Activation activation = Activation::None) {
    ConvParams p;
    p.pad_h = p.pad_w = pad;
    p.stride_h = p.stride_w = stride;
    p.dilation_h = p.dilation_w = dilation;
    p.groups = groups;
    p.activation = activation;
    return p;
}

}  // namespace

Colorizer::Colorizer(const WeightStore& weights, GpuArena& arena, CudnnContext& cudnn,
                     ColorizeOptions options)
    : weights_(weights), arena_(arena), cudnn_(cudnn), options_(options) {
    if (options_.profile) {
        for (auto& ev : prof_events_) CUDA_CHECK(cudaEventCreate(&ev));
        conv_events_.resize(1024);
        for (auto& ev : conv_events_) CUDA_CHECK(cudaEventCreate(&ev));
        prof_ready_ = true;
    }
}

Colorizer::~Colorizer() {
    if (prof_ready_) {
        for (auto& ev : prof_events_) cudaEventDestroy(ev);
        for (auto& ev : conv_events_) {
            if (ev != nullptr) cudaEventDestroy(ev);
        }
    }
    for (auto& [key, entry] : graphs_) {
        (void)key;
        if (entry.exec != nullptr) cudaGraphExecDestroy(entry.exec);
    }
    if (capture_stream_ != nullptr) cudaStreamDestroy(capture_stream_);
}

GpuArena::Checkpoint Colorizer::keep_after(GpuArena& arena, const GpuTensor& t) {
    const std::size_t offset =
        static_cast<std::size_t>(reinterpret_cast<const char*>(t.data) -
                                 reinterpret_cast<const char*>(arena.base())) +
        detail::align_up(t.bytes(), GpuArena::kAlignment);
    return GpuArena::Checkpoint{offset};
}

const GpuTensor& Colorizer::wt(const std::string& name) const {
    return weights_.at(name);
}

const GpuTensor* Colorizer::bias_of(const std::string& module_prefix) const {
    return weights_.find(module_prefix + ".bias");
}

void Colorizer::run_conv(const GpuTensor& in, const std::string& module_prefix,
                         GpuTensor& out, const ConvParams& params,
                         PostActivation post) {
    const GpuTensor& weight = wt(module_prefix + ".weight");
    int ev0 = -1, ev1 = -1;
    if (options_.profile && conv_ev_next_ + 1 < static_cast<int>(conv_events_.size())) {
        ev0 = 2 * conv_ev_next_;
        ev1 = ev0 + 1;
        ++conv_ev_next_;
        CUDA_CHECK(cudaEventRecord(conv_events_[ev0], stream_));
        conv_profile_.push_back(ConvProfileEntry{module_prefix, in.c, out.c, in.h,
                                                 in.w, weight.shape[2],
                                                 params.groups, params.dilation_h,
                                                 0.0, ev0, ev1});
    }
    conv2d_fp16(cudnn_, in, weight, bias_of(module_prefix), out, params, stream_);
    if (ev0 >= 0) CUDA_CHECK(cudaEventRecord(conv_events_[ev1], stream_));
    if (post == PostActivation::LeakyReLU) leaky_inplace(out);
}

void Colorizer::leaky_inplace(GpuTensor& t) const {
    leaky_relu_fp16(t, t, options_.leaky_alpha, stream_);
}

int Colorizer::count_tunnel_bottlenecks(const std::string& tunnel_name) const {
    int count = 0;
    while (weights_.contains(tunnel_name + ".2." + std::to_string(count) +
                             ".conv_reduce.weight")) {
        ++count;
    }
    return count;
}

int Colorizer::count_encoder_blocks(const std::string& layer_prefix) const {
    int count = 0;
    while (weights_.contains(layer_prefix + "." + std::to_string(count) +
                             ".conv1.weight")) {
        ++count;
    }
    return count;
}

// toN blocks: [0] conv (stride = first_stride) + Leaky, [2] conv 3x3 s1 + Leaky.
GpuTensor Colorizer::to_block(const GpuTensor& x, const std::string& prefix,
                              int first_stride) {
    const int planes = wt(prefix + ".2.weight").shape[0];
    const int mid_c = wt(prefix + ".0.weight").shape[0];
    const int hout = out_dim(x.h, 3, 1, first_stride);
    const int wout = out_dim(x.w, 3, 1, first_stride);

    GpuTensor out = arena_.alloc_tensor(1, planes, hout, wout);
    const auto keep = keep_after(arena_, out);
    GpuTensor tmp = arena_.alloc_tensor(1, mid_c, hout, wout);
    run_conv(x, prefix + ".0", tmp, conv_params(1, first_stride),
             PostActivation::LeakyReLU);
    run_conv(tmp, prefix + ".2", out, conv_params(1, 1), PostActivation::LeakyReLU);
    arena_.rewind(keep);
    return out;
}

// encoder.conv1 (BN already fused at load) + fused ReLU. SEResNeXt_Origin
// has NO maxpool: x1 is the stride-2 stem output itself.
GpuTensor Colorizer::encoder_stem(const GpuTensor& gray) {
    const int cout = wt("encoder.conv1.weight").shape[0];
    const int hout = out_dim(gray.h, 7, 3, 2);
    const int wout = out_dim(gray.w, 7, 3, 2);
    GpuTensor out = arena_.alloc_tensor(1, cout, hout, wout);
    const auto keep = keep_after(arena_, out);
    run_conv(gray, "encoder.conv1", out,
             conv_params(3, 2, 1, 1, Activation::ReLU), PostActivation::None);
    arena_.rewind(keep);
    return out;
}

// BottleneckX_Origin block. `out` (preallocated by the stage ping-pong) is
// written as relu(selayer(bn3(conv3)) + residual); temps live above `mark`.
void Colorizer::encoder_block(const GpuTensor& x, const std::string& prefix,
                              int stride, GpuTensor& out) {
    const int c1out = wt(prefix + ".conv1.weight").shape[0];
    const int c3out = wt(prefix + ".conv3.weight").shape[0];
    const int hout = out_dim(x.h, 3, 1, stride);
    const int wout = out_dim(x.w, 3, 1, stride);
    // conv2 weight is [c1out, c1out/groups, 3, 3] -> groups = c1out / shape[1].
    const int groups = c1out / wt(prefix + ".conv2.weight").shape[1];

    const auto mark = arena_.mark();
    GpuTensor t1 = arena_.alloc_tensor(1, c1out, x.h, x.w);
    run_conv(x, prefix + ".conv1", t1, conv_params(0, 1, 1, 1, Activation::ReLU),
             PostActivation::None);
    GpuTensor t2 = arena_.alloc_tensor(1, c1out, hout, wout);
    run_conv(t1, prefix + ".conv2", t2,
             conv_params(1, stride, 1, groups, Activation::ReLU),
             PostActivation::None);
    run_conv(t2, prefix + ".conv3", out, conv_params(0, 1), PostActivation::None);

    const GpuTensor* residual = &x;
    GpuTensor residual_tmp;
    if (weights_.contains(prefix + ".downsample.0.weight")) {
        residual_tmp = arena_.alloc_tensor(1, c3out, hout, wout);
        run_conv(x, prefix + ".downsample.0", residual_tmp, conv_params(0, stride),
                 PostActivation::None);
        residual = &residual_tmp;
    }
    // Fused: out = ReLU(out * SEscale(out) + residual), no extra passes.
    se_residual_fp16(out, *residual, out, /*relu_after=*/true,
                     wt(prefix + ".selayer.conv1.weight"),
                     wt(prefix + ".selayer.conv1.bias"),
                     wt(prefix + ".selayer.conv2.weight"),
                     wt(prefix + ".selayer.conv2.bias"), arena_, stream_);
    arena_.rewind(mark);  // out was allocated by the caller, below mark
}

GpuTensor Colorizer::encoder_stage(const GpuTensor& x, const std::string& layer_prefix,
                                   int first_stride) {
    const int blocks = count_encoder_blocks(layer_prefix);
    if (blocks == 0) fail("no encoder blocks found under " + layer_prefix);
    const int out_c = wt(layer_prefix + "." + std::to_string(blocks - 1) +
                         ".conv3.weight")
                          .shape[0];
    const int hout = out_dim(x.h, 3, 1, first_stride);
    const int wout = out_dim(x.w, 3, 1, first_stride);
    GpuTensor buf_a = arena_.alloc_tensor(1, out_c, hout, wout);
    GpuTensor buf_b = arena_.alloc_tensor(1, out_c, hout, wout);
    const GpuTensor* cur = &x;
    for (int i = 0; i < blocks; ++i) {
        GpuTensor& dst = (i % 2 == 0) ? buf_a : buf_b;
        encoder_block(*cur, layer_prefix + "." + std::to_string(i),
                      i == 0 ? first_stride : 1, dst);
        cur = &dst;
    }
    return *cur;
}

// Tunnel ResNeXtBottleneck (models.py): conv_reduce -> Leaky -> conv_conv
// (3x3, pad=dilation=dilate, groups) -> Leaky -> conv_expand -> SE -> +x.
// `out` is preallocated by the tunnel ping-pong.
void Colorizer::resnext_block(const GpuTensor& x, GpuTensor& out,
                              const std::string& prefix, int dilate, int groups) {
    const int channels = x.c;
    const int reduced = channels / 2;
    const auto mark = arena_.mark();
    GpuTensor t1 = arena_.alloc_tensor(1, reduced, x.h, x.w);
    run_conv(x, prefix + ".conv_reduce", t1, conv_params(0, 1),
             PostActivation::LeakyReLU);
    GpuTensor t2 = arena_.alloc_tensor(1, reduced, x.h, x.w);
    run_conv(t1, prefix + ".conv_conv", t2,
             conv_params(dilate, 1, dilate, groups), PostActivation::LeakyReLU);
    run_conv(t2, prefix + ".conv_expand", out, conv_params(0, 1),
             PostActivation::None);
    // Fused: out = out * SEscale(out) + x (no activation, as in models.py).
    se_residual_fp16(out, x, out, /*relu_after=*/false,
                     wt(prefix + ".selayer.conv1.weight"),
                     wt(prefix + ".selayer.conv1.bias"),
                     wt(prefix + ".selayer.conv2.weight"),
                     wt(prefix + ".selayer.conv2.bias"), arena_, stream_);
    arena_.rewind(mark);
}

// tunnelN = Conv(cat -> cmid) + Leaky + bottlenecks[.2.*] + Conv(cmid ->
// 4*cout) + PixelShuffle(2) + Leaky. The PixelShuffle output is allocated
// first so the closing rewind frees the concat and both ping-pong buffers.
GpuTensor Colorizer::run_tunnel(std::span<const GpuTensor* const> inputs,
                                const std::string& name, std::span<const int> dilates,
                                int groups) {
    const int probed = count_tunnel_bottlenecks(name);
    if (static_cast<int>(dilates.size()) != probed) {
        fail("run_tunnel(" + name + "): dilation list size " +
             std::to_string(dilates.size()) + " != bottleneck count " +
             std::to_string(probed));
    }
    const int cmid = wt(name + ".0.weight").shape[0];
    const int exit_out_c = wt(name + ".3.weight").shape[0];
    const int ps_c = exit_out_c / 4;
    const int h = inputs[0]->h;
    const int w = inputs[0]->w;
    int cat_c = 0;
    for (const GpuTensor* in : inputs) {
        if (in->h != h || in->w != w) fail("run_tunnel(" + name + "): input H/W mismatch");
        cat_c += in->c;
    }
    if (cat_c != wt(name + ".0.weight").shape[1]) {
        fail("run_tunnel(" + name + "): concat channels mismatch with entry conv");
    }

    GpuTensor ps_out = arena_.alloc_tensor(1, ps_c, 2 * h, 2 * w);
    const auto keep = keep_after(arena_, ps_out);
    GpuTensor cat = arena_.alloc_tensor(1, cat_c, h, w);
    concat_channels_fp16(inputs, cat, stream_);
    GpuTensor buf_a = arena_.alloc_tensor(1, cmid, h, w);
    GpuTensor buf_b = arena_.alloc_tensor(1, cmid, h, w);
    run_conv(cat, name + ".0", buf_a, conv_params(1, 1), PostActivation::LeakyReLU);

    GpuTensor* cur = &buf_a;
    for (std::size_t i = 0; i < dilates.size(); ++i) {
        GpuTensor& dst = (cur == &buf_a) ? buf_b : buf_a;
        resnext_block(*cur, dst, name + ".2." + std::to_string(i), dilates[i], groups);
        cur = &dst;
    }

    GpuTensor pre = arena_.alloc_tensor(1, exit_out_c, h, w);
    run_conv(*cur, name + ".3", pre, conv_params(1, 1), PostActivation::None);
    pixel_shuffle_2x_fp16(pre, ps_out, stream_);
    leaky_inplace(ps_out);
    arena_.rewind(keep);
    return ps_out;
}

// deconv_for_decoder guide head: ConvTranspose x2 (s2) + Leaky, x2 (s1) with
// Leaky after the first three, Tanh at the end. Written into `guide_out`.
void Colorizer::run_deconv(const GpuTensor& x, GpuTensor& guide_out) {
    const auto mark = arena_.mark();
    const auto step = [&](const GpuTensor& in, const char* module, GpuTensor& out,
                          int stride, int out_pad, bool leaky) {
        conv_transpose2d_fp16(in, wt(std::string(module) + ".weight"),
                              bias_of(module), out, stride, stride, 1, 1, out_pad,
                              out_pad, stream_);
        if (leaky) leaky_inplace(out);
    };
    GpuTensor t1 = arena_.alloc_tensor(1, wt("deconv_for_decoder.0.weight").shape[1],
                                       2 * x.h, 2 * x.w);
    step(x, "deconv_for_decoder.0", t1, 2, 1, true);
    GpuTensor t2 = arena_.alloc_tensor(1, wt("deconv_for_decoder.2.weight").shape[1],
                                       2 * t1.h, 2 * t1.w);
    step(t1, "deconv_for_decoder.2", t2, 2, 1, true);
    GpuTensor t3 = arena_.alloc_tensor(1, wt("deconv_for_decoder.4.weight").shape[1],
                                       t2.h, t2.w);
    step(t2, "deconv_for_decoder.4", t3, 1, 0, true);
    step(t3, "deconv_for_decoder.6", guide_out, 1, 0, false);
    tanh_fp16(guide_out, guide_out, stream_);
    arena_.rewind(mark);
}

PackedInput Colorizer::prepare(const std::uint8_t* gray_device, int src_h, int src_w,
                               std::span<const ColorHint> hints, cudaStream_t stream) {
    // Fixed-size hints scratch (always allocated, always 4096 bytes): the
    // CUDA graph captured by forward() bakes in arena addresses, so the
    // allocation layout before the packed tensors must not depend on the
    // hint count (or on levels being enabled in the engine). A variable
    // size here shifts every later allocation and the graph replay then
    // reads/writes the wrong buffers.
    constexpr std::size_t kHintsScratchBytes = 4096;
    if (hints.size() * sizeof(ColorHint) > kHintsScratchBytes) {
        throw std::runtime_error("prepare: too many color hints (max 256)");
    }
    const ColorHint* hints_device = reinterpret_cast<const ColorHint*>(
        arena_.alloc_bytes(kHintsScratchBytes));
    if (!hints.empty()) {
        CUDA_CHECK(cudaMemcpy(const_cast<ColorHint*>(hints_device), hints.data(),
                              hints.size() * sizeof(ColorHint),
                              cudaMemcpyHostToDevice));
    }
    return pack_input_5ch_fp16(gray_device, src_h, src_w, hints_device,
                               static_cast<int>(hints.size()), arena_,
                               options_.max_long_side, stream);
}

ForwardOutput Colorizer::forward_impl(const PackedInput& packed, cudaStream_t stream) {
    stream_ = stream;
    const auto rec = [this](int i) {
        if (options_.profile) CUDA_CHECK(cudaEventRecord(prof_events_[i], stream_));
    };
    rec(0);
    if (options_.profile) {
        conv_profile_.clear();
        conv_ev_next_ = 0;
    }
    const int h = packed.dst_h;
    const int w = packed.dst_w;

    const auto frame_mark = arena_.mark();
    (void)frame_mark;  // caller owns the session mark; see header contract
    GpuTensor color = arena_.alloc_tensor(1, 3, h, w);
    GpuTensor guide;
    if (options_.with_guide) guide = arena_.alloc_tensor(1, 3, h, w);

    // Hint branch. to4 is built by the reference module but not called.
    GpuTensor x0 = to_block(packed.input, "to0", 1);
    GpuTensor aux = to_block(x0, "to1", 2);
    aux = to_block(aux, "to2", 2);
    aux = to_block(aux, "to3", 2);
    rec(1);  // to0..to3 done

    // Grayscale encoder (channel 0 only). Layer counts probed from weights:
    // layer1=3 (s1), layer2=4 (s2), layer3=6 (s2) -- no layer4 in this dump.
    GpuTensor x1 = encoder_stem(packed.gray);
    rec(2);  // stem done
    GpuTensor x2 = encoder_stage(x1, "encoder.layer1", 1);
    rec(3);
    GpuTensor x3 = encoder_stage(x2, "encoder.layer2", 2);
    rec(4);
    GpuTensor x4 = encoder_stage(x3, "encoder.layer3", 2);
    rec(5);

    // Tunnels. Dilation schedules from Generator.__init__ in models.py.
    const std::vector<int> dilates_t4(20, 1);
    const std::vector<int> dilates_mixed{1, 1, 2, 2, 4, 4, 2, 1};
    const std::array<const GpuTensor*, 2> in_t4{&x4, &aux};
    GpuTensor t4 = run_tunnel(in_t4, "tunnel4", dilates_t4, 32);
    rec(6);
    const std::array<const GpuTensor*, 2> in_t3{&t4, &x3};
    GpuTensor t3 = run_tunnel(in_t3, "tunnel3", dilates_mixed, 32);
    rec(7);
    const std::array<const GpuTensor*, 3> in_t2{&t3, &x2, &x1};
    GpuTensor t2 = run_tunnel(in_t2, "tunnel2", dilates_mixed, 32);
    rec(8);
    // tunnel1 is constructed upstream but never used in forward().

    // exit = Conv1x1 head over cat[tunnel2, x0], then tanh.
    const int exit_mid_c = wt("exit.0.weight").shape[0];
    const int exit_in_c = wt("exit.0.weight").shape[1];
    const auto exit_mark = arena_.mark();
    GpuTensor cat = arena_.alloc_tensor(1, exit_in_c, h, w);
    const std::array<const GpuTensor*, 2> in_exit{&t2, &x0};
    concat_channels_fp16(in_exit, cat, stream_);
    GpuTensor tmp = arena_.alloc_tensor(1, exit_mid_c, h, w);
    run_conv(cat, "exit.0", tmp, conv_params(1, 1), PostActivation::LeakyReLU);
    run_conv(tmp, "exit.2", color, conv_params(0, 1), PostActivation::None);
    tanh_fp16(color, color, stream_);
    arena_.rewind(exit_mark);
    rec(9);  // exit done

    if (options_.with_guide) run_deconv(t4, guide);
    rec(10);

    // Everything below the color buffer was scratch; guide (allocated right
    // after color) survives together with it when requested.
    arena_.rewind(options_.with_guide ? keep_after(arena_, guide)
                                      : keep_after(arena_, color));
    if (options_.profile) {
        CUDA_CHECK(cudaEventSynchronize(prof_events_[10]));
        const auto elapsed = [this](int a, int b) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, prof_events_[a], prof_events_[b]));
            return static_cast<double>(ms);
        };
        last_profile_ = StageTimes{elapsed(0, 1), elapsed(1, 2), elapsed(2, 3),
                                   elapsed(3, 4), elapsed(4, 5), elapsed(5, 6),
                                   elapsed(6, 7), elapsed(7, 8), elapsed(8, 9),
                                   elapsed(9, 10)};
        for (auto& entry : conv_profile_) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, conv_events_[entry.ev0],
                                            conv_events_[entry.ev1]));
            entry.ms = static_cast<double>(ms);
        }
    }
    return ForwardOutput{color, guide};
}

ForwardOutput Colorizer::forward(const PackedInput& packed, cudaStream_t stream) {
    if (options_.profile || !options_.use_cuda_graphs) {
        return forward_impl(packed, stream);
    }
    const long long key = (static_cast<long long>(packed.dst_h) << 32) |
                          static_cast<unsigned>(packed.dst_w) |
                          (options_.with_guide ? (1LL << 62) : 0);
    const std::size_t entry_offset = arena_.used();
    const auto found = graphs_.find(key);
    if (const char* dbg = std::getenv("MANGA_GRAPH_DEBUG"); dbg != nullptr && *dbg != '\0') {
        std::fprintf(stderr,
                     "[graph] key=%llx entry=%zu hit=%d exec=%p packed=%dx%d\n",
                     (unsigned long long)key, entry_offset,
                     found != graphs_.end() ? 1 : 0,
                     found != graphs_.end() ? (void*)found->second.exec : nullptr,
                     packed.dst_w, packed.dst_h);
    }
    if (found != graphs_.end() && found->second.entry_offset == entry_offset &&
        found->second.exec != nullptr) {
        const ForwardOutput& tensors = found->second.tensors;
        std::size_t retained = detail::align_up(tensors.color.bytes(),
                                                GpuArena::kAlignment);
        if (options_.with_guide) {
            retained += detail::align_up(tensors.guide.bytes(),
                                         GpuArena::kAlignment);
        }
        (void)arena_.alloc_bytes(retained);  // advance bump past live outputs
        CUDA_CHECK(cudaGraphLaunch(found->second.exec, stream));
        return tensors;
    }
    if (found != graphs_.end()) {
        return forward_impl(packed, stream);  // offset mismatch: safe fallback
    }

    // First sight of this packed size: warmup (fills the cuDNN algorithm
    // cache; benchmarking inside a capture is illegal), then capture the
    // byte-identical allocation sequence at the same arena offset.
    const auto entry_mark = arena_.mark();
    (void)forward_impl(packed, stream);
    arena_.rewind(entry_mark);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (capture_stream_ == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&capture_stream_,
                                             cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaStreamBeginCapture(capture_stream_,
                                       cudaStreamCaptureModeGlobal));
    ForwardOutput captured;
    try {
        captured = forward_impl(packed, capture_stream_);
    } catch (...) {
        cudaGraph_t raw = nullptr;
        cudaStreamEndCapture(capture_stream_, &raw);
        if (raw != nullptr) cudaGraphDestroy(raw);
        arena_.rewind(entry_mark);
        throw;
    }
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(capture_stream_, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    graphs_.emplace(key, GraphEntry{exec, entry_offset, captured});
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    return captured;
}

}  // namespace manga