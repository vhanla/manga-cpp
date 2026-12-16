// manga_colorizer CLI.
//   Single file: --input in.png --output out.png [--hint ...] [--repeat N]
//   Batch:       --input-dir DIR --output-dir DIR [--format png|jpg|webp]
//                [--workers N]
// Native codecs (turbojpeg/libwebp/spng) write/read pinned memory directly.

#include "batch_pipeline.hpp"
#include "manga_engine.hpp"
#include "colorizer.hpp"
#include "cudnn_ops.hpp"
#include "image_io.hpp"
#include "kernels.cuh"
#include "tensor.hpp"
#include "weights_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
    std::string weights;
    std::string input;
    std::string output;
    std::string input_dir;
    std::string output_dir;
    std::string format = "png";
    int workers = 3;
    int size = 576;
    int repeat = 1;
    bool guide = false;
    bool profile = false;
    bool no_graph = false;
    bool retune = false;
    bool help = false;
    std::vector<manga::ColorHint> hints;
    bool batch() const { return !input_dir.empty(); }
};

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

// RAII pinned host buffer (cudaMallocHost).
struct PinnedBuffer {
    std::uint8_t* data = nullptr;
    explicit PinnedBuffer(std::size_t bytes) {
        CUDA_CHECK(cudaMallocHost(&data, bytes));
    }
    ~PinnedBuffer() {
        if (data != nullptr) cudaFreeHost(data);
    }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

void print_usage(const char* prog) {
    std::fprintf(
        stdout,
        "usage: %s --input in.png --output out.png [--weights weights_fp16.bin]\n"
        "            [--size 576] [--repeat N] [--guide] [--profile] [--no-graph] [--retune]\n"
        "            [--hint x,y,r,g,b,radius]...\n"
        "       %s --input-dir DIR --output-dir DIR [--format png|jpg|webp] [--workers N]\n"
        "            [--size 576] [--weights weights_fp16.bin] [--retune]\n",
        prog, prog);
}

manga::ColorHint parse_hint(const std::string& text) {
    int x = 0, y = 0, r = 0, g = 0, b = 0, radius = 0;
    if (std::sscanf(text.c_str(), "%d,%d,%d,%d,%d,%d", &x, &y, &r, &g, &b, &radius) !=
        6) {
        fail("bad --hint format '" + text + "' (expected x,y,r,g,b,radius)");
    }
    if (r < 0 || r > 255 || g < 0 || g > 255 || b < 0 || b > 255 || radius < 0) {
        fail("bad --hint values '" + text + "' (rgb en 0..255, radius >= 0)");
    }
    manga::ColorHint hint;
    hint.x = x;
    hint.y = y;
    hint.radius = radius;
    hint.r = static_cast<std::uint8_t>(r);
    hint.g = static_cast<std::uint8_t>(g);
    hint.b = static_cast<std::uint8_t>(b);
    return hint;
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--weights") {
            args.weights = value();
        } else if (arg == "--input") {
            args.input = value();
        } else if (arg == "--output") {
            args.output = value();
        } else if (arg == "--input-dir") {
            args.input_dir = value();
        } else if (arg == "--output-dir") {
            args.output_dir = value();
        } else if (arg == "--format") {
            args.format = value();
        } else if (arg == "--workers") {
            args.workers = std::stoi(value());
        } else if (arg == "--size") {
            args.size = std::stoi(value());
        } else if (arg == "--repeat") {
            args.repeat = std::stoi(value());
        } else if (arg == "--hint") {
            args.hints.push_back(parse_hint(value()));
        } else if (arg == "--guide") {
            args.guide = true;
        } else if (arg == "--profile") {
            args.profile = true;
        } else if (arg == "--no-graph") {
            args.no_graph = true;
        } else if (arg == "--retune") {
            args.retune = true;
        } else if (arg == "--help" || arg == "-h") {
            args.help = true;
        } else {
            fail("unknown argument '" + arg + "'");
        }
    }
    if (args.size <= 0) fail("--size must be > 0");
    if (args.repeat < 1) fail("--repeat must be >= 1");
    if (args.workers < 1) fail("--workers must be >= 1");
    std::string fmt = args.format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (fmt != "png" && fmt != "jpg" && fmt != "jpeg" && fmt != "webp") {
        fail("--format must be png|jpg|webp");
    }
    args.format = fmt;
    return args;
}

std::string resolve_weights(const Args& args) {
    return manga::MangaEngine::resolve_weights_path(args.weights).string();
}

std::string format_from_extension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".jpg" || ext == ".jpeg") return "jpg";
    if (ext == ".webp") return "webp";
    return "png";
}

void run(const Args& args, const char* prog) {
    if (args.help) {
        print_usage(prog);
        return;
    }
    if (args.batch()) {
        if (args.output_dir.empty()) {
            print_usage(prog);
            fail("--output-dir is required with --input-dir");
        }
    } else if (args.input.empty() || args.output.empty()) {
        print_usage(prog);
        fail("--input/--output (single) or --input-dir/--output-dir (batch) required");
    }

    const std::string weights_path = resolve_weights(args);

    // Single-file mode decodes up front into pinned memory.
    PinnedBuffer pinned_in(64ull * 1024 * 1024);
    int orig_w = 0, orig_h = 0;
    if (!args.batch()) {
        std::string error;
        if (!manga::decode_gray_to_buffer(args.input, pinned_in.data,
                                          64ull * 1024 * 1024, orig_w, orig_h, error)) {
            fail("cannot decode '" + args.input + "': " + error);
        }
    }

    constexpr std::size_t kActivationBudget = 768ull * 1024 * 1024;
    constexpr std::size_t kWorkspaceBytes = 128ull * 1024 * 1024;  // NHWC precomp-GEMM
    const std::size_t arena_bytes = manga::weights_arena_bytes(weights_path) +
                                    kWorkspaceBytes + kActivationBudget;
    manga::GpuArena arena(arena_bytes);
    manga::WeightStore weights;
    weights.load(weights_path, arena);
    const std::filesystem::path cache_path =
        std::filesystem::path(weights_path).parent_path() /
        "cudnn_algo_cache.bin";
    manga::CudnnContext cudnn(arena, kWorkspaceBytes, cache_path, args.retune);
    manga::ColorizeOptions options;
    options.max_long_side = args.size;
    options.with_guide = args.guide;
    options.profile = args.profile;
    options.use_cuda_graphs = !args.no_graph && !args.profile;
    manga::Colorizer colorizer(weights, arena, cudnn, options);

    if (args.batch()) {
        if (!args.hints.empty()) {
            std::fprintf(stderr, "warning: --hint ignored in batch mode\n");
        }
        manga::BatchConfig config;
        config.input_dir = args.input_dir;
        config.output_dir = args.output_dir;
        config.format = args.format;
        config.decode_workers = args.workers;
        config.encode_workers = args.workers;
        config.max_long_side = args.size;
        manga::BatchPipeline pipeline(colorizer, arena, config);
        const manga::BatchResult result = pipeline.run();
        std::printf("batch: %zu pages processed (%zu failed) in %.3f s = %.2f pages/s\n",
                    result.processed, result.failed, result.seconds,
                    result.pages_per_sec);
        std::printf("decode: %.3f ms/page, gpu: %.3f ms/page, encode: %.3f ms/page\n",
                    result.decode_ms_per_page, result.gpu_ms_per_page,
                    result.encode_ms_per_page);
        if (result.failed > 0) {
            throw std::runtime_error(std::to_string(result.failed) +
                                     " page(s) failed in batch");
        }
        return;
    }

    cudaEvent_t e_start = nullptr, e_pre = nullptr, e_fwd = nullptr, e_lab = nullptr;
    CUDA_CHECK(cudaEventCreate(&e_start));
    CUDA_CHECK(cudaEventCreate(&e_pre));
    CUDA_CHECK(cudaEventCreate(&e_fwd));
    CUDA_CHECK(cudaEventCreate(&e_lab));

    PinnedBuffer pinned_out(static_cast<std::size_t>(orig_w) * orig_h * 3);
    double sum_pre = 0.0, sum_fwd = 0.0, sum_lab = 0.0;
    int packed_h = 0, packed_w = 0;
    const std::size_t in_bytes = static_cast<std::size_t>(orig_w) * orig_h;
    for (int round = 0; round < args.repeat; ++round) {
        const auto session = arena.mark();  // pesos/workspace quedan bajo la marca
        cudaEventRecord(e_start, 0);
        auto* gray_dev =
            reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes));
        CUDA_CHECK(cudaMemcpy(gray_dev, pinned_in.data, in_bytes,
                              cudaMemcpyHostToDevice));
        manga::PackedInput packed =
            colorizer.prepare(gray_dev, orig_h, orig_w, args.hints, 0);
        packed_h = packed.dst_h;
        packed_w = packed.dst_w;
        cudaEventRecord(e_pre, 0);

        manga::ForwardOutput fwd = colorizer.forward(packed, 0);
        if (args.guide) {
            std::fprintf(stderr, "guide: [1,3,%d,%d]\n", fwd.guide.h, fwd.guide.w);
        }
        cudaEventRecord(e_fwd, 0);

        auto* out_dev =
            reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes * 3));
        manga::lab_fuse_highres_u8(fwd.color, gray_dev, orig_h, orig_w, out_dev,
                                   manga::LabFuseParams{}, 0);
        cudaEventRecord(e_lab, 0);
        CUDA_CHECK(cudaEventSynchronize(e_lab));

        float ms_pre = 0.0f, ms_fwd = 0.0f, ms_lab = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_pre, e_start, e_pre));
        CUDA_CHECK(cudaEventElapsedTime(&ms_fwd, e_pre, e_fwd));
        CUDA_CHECK(cudaEventElapsedTime(&ms_lab, e_fwd, e_lab));
        sum_pre += ms_pre;
        sum_fwd += ms_fwd;
        sum_lab += ms_lab;

        CUDA_CHECK(cudaMemcpy(pinned_out.data, out_dev, in_bytes * 3,
                              cudaMemcpyDeviceToHost));
        arena.rewind(session);
    }
    CUDA_CHECK(cudaEventDestroy(e_start));
    CUDA_CHECK(cudaEventDestroy(e_pre));
    CUDA_CHECK(cudaEventDestroy(e_fwd));
    CUDA_CHECK(cudaEventDestroy(e_lab));

    {
        std::string error;
        if (!manga::encode_bgr_to_file(args.output, pinned_out.data, orig_w, orig_h,
                                       format_from_extension(args.output), 92, error)) {
            fail("cannot encode output '" + args.output + "': " + error);
        }
    }
    const double n = static_cast<double>(args.repeat);
    std::fprintf(stderr, "input %dx%d -> packed %dx%d, weights=%zu tensors (%zu BN fused, cudnn cache=%zu, disk cache=%zu)\n",
                 orig_w, orig_h, packed_w, packed_h, weights.size(),
                 weights.fused_batchnorms(), cudnn.cached_convolutions(),
                 cudnn.disk_cached_algorithms());
    std::printf("preprocess: %.3f ms\n", sum_pre / n);
    std::printf("forward: %.3f ms\n", sum_fwd / n);
    std::printf("lab_fuse: %.3f ms\n", sum_lab / n);
    std::printf("total: %.3f ms\n", (sum_pre + sum_fwd + sum_lab) / n);
    if (args.profile) {
        const manga::StageTimes& p = colorizer.last_profile();
        std::printf("[profile] to0..to3=%.3f stem=%.3f layer1=%.3f layer2=%.3f "
                    "layer3=%.3f tunnel4=%.3f tunnel3=%.3f tunnel2=%.3f "
                    "exit=%.3f guide=%.3f\n",
                    p.to_ms, p.stem_ms, p.layer1_ms, p.layer2_ms, p.layer3_ms,
                    p.tunnel4_ms, p.tunnel3_ms, p.tunnel2_ms, p.exit_ms,
                    p.guide_ms);
        std::vector<manga::ConvProfileEntry> top = colorizer.conv_profile();
        std::sort(top.begin(), top.end(), [](const manga::ConvProfileEntry& a,
                                             const manga::ConvProfileEntry& b) {
            return a.ms > b.ms;
        });
        const std::size_t shown = std::min<std::size_t>(top.size(), 10);
        for (std::size_t i = 0; i < shown; ++i) {
            const manga::ConvProfileEntry& e = top[i];
            std::printf("[top10] %-30s cin=%d cout=%d %dx%d k=%d g=%d dil=%d %.3f ms\n",
                        e.name.c_str(), e.cin, e.cout, e.h, e.w, e.kernel,
                        e.groups, e.dilation, e.ms);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse_args(argc, argv), argv[0]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}