// manga_colorizer CLI.
//   Single file: --input in.png --output out.png [--hint ...] [--repeat N]
//   Batch:       --input-dir DIR --output-dir DIR [--format png|jpg|webp]
//                [--workers N]
// Native codecs (turbojpeg/libwebp/spng) write/read pinned memory directly.

#include "archive_reader.hpp"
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

#ifndef MANGA_COLORIZER_VERSION
#define MANGA_COLORIZER_VERSION "dev"
#endif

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
    float anime4k = 0.0f;
    int upscale = 1;
    float paper_grain = 0.0f;
    float halftone = 0.0f;
    float chromatic = 0.0f;
    int print_order[3] = {0, 1, 2};  // 0=CA, 1=halftone, 2=grain
    float lab_intensity = 1.0f;
    float ink = 0.0f;
    float hold = 0.0f;
    float vibrance = 0.0f;
    float brightness = 0.0f;
    float contrast = 1.0f;
    float black_point = 0.0f;
    float white_point = 1.0f;
    float gamma = 1.0f;
    float dog_clean = 0.0f;  // DoG lineart clean strength [0,1] (0 = off)
    float pastel_revive = 0.0f;  // OkLch pastel revival [0,1] (0 = off)
    float paper_clean = 0.0f;  // Sauvola paper flatten [0,1] (0 = off)
    bool guide = false;
    bool profile = false;
    bool no_graph = false;
    bool retune = false;
    bool help = false;
    bool show_version = false;
    std::vector<manga::ColorHint> hints;
    bool batch() const { return !input_dir.empty(); }
};

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

// RAII pinned host buffer (cudaMallocHost).
struct PinnedBuffer {
    std::uint8_t* data = nullptr;
    std::size_t capacity = 0;
    explicit PinnedBuffer(std::size_t bytes) { ensure(bytes); }
    void ensure(std::size_t bytes) {
        if (bytes <= capacity) return;
        if (data != nullptr) cudaFreeHost(data);
        CUDA_CHECK(cudaMallocHost(&data, bytes));
        capacity = bytes;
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
        "            [--anime4k 0..1] [--upscale 1|2] [--paper-grain 0..1] [--halftone 0..1] [--chromatic 0..1] [--order ca,ht,grain] [--hint ...]\n"
        "       %s --input-dir DIR --output-dir DIR [--format png|jpg|webp] [--workers N]\n"
        "            [--size 576] [--weights weights_fp16.bin] [--retune] [--anime4k 0..1] [--upscale 1|2] [--dog-clean 0..1] [--pastel-revive 0..1] [--paper-clean 0..1]\n"
        "       %s --version\n",
        prog, prog, prog);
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
        } else if (arg == "--anime4k") {
            args.anime4k = std::stof(value());
        } else if (arg == "--upscale") {
            args.upscale = std::stoi(value());
        } else if (arg == "--paper-grain") {
            args.paper_grain = std::stof(value());
        } else if (arg == "--halftone") {
            args.halftone = std::stof(value());
        } else if (arg == "--chromatic") {
            args.chromatic = std::stof(value());
        } else if (arg == "--lab-intensity") {
            args.lab_intensity = std::stof(value());
        } else if (arg == "--ink") {
            args.ink = std::stof(value());
        } else if (arg == "--color-hold") {
            args.hold = std::stof(value());
        } else if (arg == "--vibrance") {
            args.vibrance = std::stof(value());
        } else if (arg == "--brightness") {
            args.brightness = std::stof(value());
        } else if (arg == "--contrast") {
            args.contrast = std::stof(value());
        } else if (arg == "--black-point") {
            args.black_point = std::stof(value());
        } else if (arg == "--white-point") {
            args.white_point = std::stof(value());
        } else if (arg == "--gamma") {
            args.gamma = std::stof(value());
        } else if (arg == "--dog-clean") {
            args.dog_clean = std::stof(value());
        } else if (arg == "--pastel-revive") {
            args.pastel_revive = std::stof(value());
        } else if (arg == "--paper-clean") {
            args.paper_clean = std::stof(value());
        } else if (arg == "--order") {
            const std::string spec = value();
            int ids[3] = {-1, -1, -1};
            int cnt = 0;
            std::size_t pos = 0;
            while (pos <= spec.size()) {
                const std::size_t comma = spec.find(',', pos);
                std::string tok = spec.substr(
                    pos, comma == std::string::npos ? std::string::npos : comma - pos);
                const std::size_t b = tok.find_first_not_of(" \t");
                const std::size_t e = tok.find_last_not_of(" \t");
                tok = b == std::string::npos ? "" : tok.substr(b, e - b + 1);
                const int id = (tok == "ca" || tok == "chromatic")    ? 0
                               : (tok == "ht" || tok == "halftone") ? 1
                               : (tok == "grain")                   ? 2
                                                                    : -1;
                if (cnt < 3) ids[cnt] = id;
                ++cnt;
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
            if (cnt != 3 || ids[0] < 0 || ids[1] < 0 || ids[2] < 0 ||
                ids[0] == ids[1] || ids[0] == ids[2] || ids[1] == ids[2]) {
                fail("--order must be a permutation like ca,ht,grain");
            }
            args.print_order[0] = ids[0];
            args.print_order[1] = ids[1];
            args.print_order[2] = ids[2];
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
        } else if (arg == "--version" || arg == "-V") {
            args.show_version = true;
        } else if (arg == "--help" || arg == "-h") {
            args.help = true;
        } else {
            fail("unknown argument '" + arg + "'");
        }
    }
    if (args.size <= 0) fail("--size must be > 0");
    if (args.repeat < 1) fail("--repeat must be >= 1");
    if (!(args.anime4k >= 0.0f && args.anime4k <= 1.0f)) {
        fail("--anime4k must be in [0,1]");
    }
    if (args.upscale != 1 && args.upscale != 2) fail("--upscale must be 1 or 2");
    if (!(args.paper_grain >= 0.0f && args.paper_grain <= 1.0f) ||
        !(args.halftone >= 0.0f && args.halftone <= 1.0f) ||
        !(args.chromatic >= 0.0f && args.chromatic <= 1.0f)) {
        fail("--paper-grain/--halftone/--chromatic must be in [0,1]");
    }
    if (!(args.white_point > args.black_point) || !(args.gamma > 0.0f)) {
        fail("--black-point/--white-point/--gamma out of range");
    }
    if (!(args.dog_clean >= 0.0f && args.dog_clean <= 1.0f)) {
        fail("--dog-clean must be in [0,1]");
    }
    if (!(args.pastel_revive >= 0.0f && args.pastel_revive <= 1.0f)) {
        fail("--pastel-revive must be in [0,1]");
    }
    if (!(args.paper_clean >= 0.0f && args.paper_clean <= 1.0f)) {
        fail("--paper-clean must be in [0,1]");
    }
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
    const bool archive_mode =
        !args.batch() && manga::is_comic_archive_path(args.input);
    if (args.batch()) {
        if (args.output_dir.empty()) {
            print_usage(prog);
            fail("--output-dir is required with --input-dir");
        }
    } else if (args.input.empty() || (args.output.empty() && !archive_mode)) {
        print_usage(prog);
        fail("--input/--output (single) or --input-dir/--output-dir (batch) required");
    }
    if (archive_mode && args.output_dir.empty()) {
        fail("--output-dir is required with --input <comic archive>");
    }
    if (!args.batch() && !archive_mode && !args.output_dir.empty()) {
        fail("--output-dir is only valid with batch or archive input");
    }

    const std::string weights_path = resolve_weights(args);

    // Single-file mode decodes up front into pinned memory.
    PinnedBuffer pinned_in(64ull * 1024 * 1024);
    int orig_w = 0, orig_h = 0;
    if (!args.batch() && !archive_mode) {
        std::string error;
        if (!manga::decode_gray_to_buffer(args.input, pinned_in.data,
                                          64ull * 1024 * 1024, orig_w, orig_h, error)) {
            fail("cannot decode '" + args.input + "': " + error);
        }
    }

    constexpr std::size_t kActivationBudget = 1152ull * 1024 * 1024;
    constexpr std::size_t kWorkspaceBytes = 128ull * 1024 * 1024;  // NHWC precomp-GEMM
    const std::size_t arena_bytes = manga::weights_arena_bytes(weights_path) +
                                    kWorkspaceBytes + kActivationBudget;
    manga::GpuArena arena(arena_bytes);
    manga::WeightStore weights;
    weights.load(weights_path, arena);
    const std::filesystem::path cache_path =
        manga::MangaEngine::algo_cache_path_for(weights_path);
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
        config.dog_clean = args.dog_clean;
        config.pastel_revive = args.pastel_revive;
        config.paper_clean = args.paper_clean;
        config.anime4k_strength = args.anime4k;
        config.upscale_factor = args.upscale;
        config.paper_grain = args.paper_grain;
        config.halftone = args.halftone;
        config.chromatic_aberration = args.chromatic;
        config.print_order[0] = args.print_order[0];
        config.print_order[1] = args.print_order[1];
        config.print_order[2] = args.print_order[2];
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

    cudaEvent_t e_start = nullptr, e_pre = nullptr, e_fwd = nullptr, e_lab = nullptr,
              e_anime = nullptr;
    CUDA_CHECK(cudaEventCreate(&e_start));
    CUDA_CHECK(cudaEventCreate(&e_pre));
    CUDA_CHECK(cudaEventCreate(&e_fwd));
    CUDA_CHECK(cudaEventCreate(&e_lab));
    CUDA_CHECK(cudaEventCreate(&e_anime));

    PinnedBuffer pinned_out(
        archive_mode ? 1
                     : static_cast<std::size_t>(orig_w) * orig_h * 3 *
                           static_cast<std::size_t>(args.upscale * args.upscale));
    double sum_pre = 0.0, sum_fwd = 0.0, sum_lab = 0.0, sum_anime = 0.0;
    int packed_h = 0, packed_w = 0;
    int result_w = 0, result_h = 0;
    const auto run_once = [&]() {
        const std::size_t in_bytes = static_cast<std::size_t>(orig_w) * orig_h;
        const auto session = arena.mark();  // pesos/workspace quedan bajo la marca
        cudaEventRecord(e_start, 0);
        auto* gray_dev =
            reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes));
        CUDA_CHECK(cudaMemcpy(gray_dev, pinned_in.data, in_bytes,
                              cudaMemcpyHostToDevice));
        std::uint8_t* gray_src = gray_dev;
        const bool levels_on = args.black_point > 0.0f || args.white_point < 1.0f ||
                               args.gamma != 1.0f;
        if (levels_on || args.dog_clean > 0.0f || args.paper_clean > 0.0f) {
            auto* gray_pre =
                reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes));
            if (levels_on) {
                manga::levels_adjust_u8(gray_dev, gray_pre, static_cast<int>(in_bytes),
                                        args.black_point, args.white_point, args.gamma, 0);
            } else {
                CUDA_CHECK(cudaMemcpy(gray_pre, gray_dev, in_bytes,
                                      cudaMemcpyDeviceToDevice));
            }
            if (args.paper_clean > 0.0f) {
                const std::size_t cells =
                    static_cast<std::size_t>((orig_w + 15) / 16) *
                    ((orig_h + 15) / 16);
                auto* smean = reinterpret_cast<float*>(
                    arena.alloc_bytes(cells * sizeof(float)));
                auto* sstd = reinterpret_cast<float*>(
                    arena.alloc_bytes(cells * sizeof(float)));
                manga::sauvola_clean_u8(gray_pre, smean, sstd, gray_pre, orig_w,
                                        orig_h, args.paper_clean, 0);
            }
            if (args.dog_clean > 0.0f) {
                auto* dog_tmp =
                    reinterpret_cast<std::uint8_t*>(arena.alloc_bytes(in_bytes));
                manga::dog_lineart_u8(gray_pre, dog_tmp, gray_dev, gray_pre, orig_w,
                                      orig_h, args.dog_clean, 0);
            }
            gray_src = gray_pre;
        }
        manga::PackedInput packed =
            colorizer.prepare(gray_src, orig_h, orig_w, args.hints, 0);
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
        manga::LabFuseParams lp;
        lp.lab_intensity = std::clamp(args.lab_intensity, 0.0f, 1.0f);
        lp.ink_strength = std::clamp(args.ink, 0.0f, 1.0f);
        lp.color_hold = std::clamp(args.hold, 0.0f, 1.0f);
        lp.vibrance = std::clamp(args.vibrance, -0.5f, 0.5f);
        lp.brightness = std::clamp(args.brightness, -0.5f, 0.5f);
        lp.contrast = std::clamp(args.contrast, 0.5f, 1.5f);
        lp.pastel_revive = std::clamp(args.pastel_revive, 0.0f, 1.0f);
        manga::lab_fuse_highres_u8(fwd.color, gray_src, orig_h, orig_w, out_dev,
                                   lp, 0);
        cudaEventRecord(e_lab, 0);
        const manga::Anime4kOutput fin = manga::anime4k_finish_u8(
            out_dev, orig_w, orig_h, args.anime4k, args.upscale, arena, 0);
        const manga::PrintFinishOutput pfin = manga::print_finish_u8(
            fin.data, fin.w, fin.h,
            {args.paper_grain, args.halftone, args.chromatic,
             {args.print_order[0], args.print_order[1], args.print_order[2]}},
            arena, 0);
        result_w = pfin.w;
        result_h = pfin.h;
        cudaEventRecord(e_anime, 0);
        CUDA_CHECK(cudaEventSynchronize(e_anime));

        float ms_pre = 0.0f, ms_fwd = 0.0f, ms_lab = 0.0f, ms_anime = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_pre, e_start, e_pre));
        CUDA_CHECK(cudaEventElapsedTime(&ms_fwd, e_pre, e_fwd));
        CUDA_CHECK(cudaEventElapsedTime(&ms_lab, e_fwd, e_lab));
        CUDA_CHECK(cudaEventElapsedTime(&ms_anime, e_lab, e_anime));
        sum_pre += ms_pre;
        sum_fwd += ms_fwd;
        sum_lab += ms_lab;
        sum_anime += ms_anime;

        const std::size_t out_bytes =
            static_cast<std::size_t>(result_w) * result_h * 3;
        CUDA_CHECK(cudaMemcpy(pinned_out.data, pfin.data, out_bytes,
                              cudaMemcpyDeviceToHost));
        arena.rewind(session);
    };
    std::size_t total_runs = 0;
    if (archive_mode) {
        // Comic archive mode: stream every page through the same pipeline.
        manga::ComicBook book(args.input);
        std::filesystem::create_directories(args.output_dir);
        for (int round = 0; round < args.repeat; ++round) {
            for (std::size_t page = 0; page < book.page_count(); ++page) {
                const std::vector<std::uint8_t> bytes = book.read_page_bytes(page);
                std::string error;
                if (!manga::decode_gray_from_memory(
                        bytes.data(), bytes.size(), "", pinned_in.data,
                        64ull * 1024 * 1024, orig_w, orig_h, error)) {
                    fail("cannot decode page " + book.page_name(page) + ": " + error);
                }
                pinned_out.ensure(static_cast<std::size_t>(orig_w) * orig_h * 3 *
                                  static_cast<std::size_t>(args.upscale * args.upscale));
                run_once();
                ++total_runs;
                const std::filesystem::path out_path =
                    std::filesystem::path(args.output_dir) /
                    (book.stem() + "_" +
                     std::filesystem::path(book.page_name(page)).stem().string() + "." +
                     args.format);
                std::string enc_error;
                if (!manga::encode_bgr_to_file(out_path, pinned_out.data, result_w,
                                               result_h, args.format, 92, enc_error)) {
                    fail("cannot encode " + out_path.string() + ": " + enc_error);
                }
            }
        }
        CUDA_CHECK(cudaEventDestroy(e_start));
        CUDA_CHECK(cudaEventDestroy(e_pre));
        CUDA_CHECK(cudaEventDestroy(e_fwd));
        CUDA_CHECK(cudaEventDestroy(e_lab));
        CUDA_CHECK(cudaEventDestroy(e_anime));
        const double per_run = total_runs > 0 ? static_cast<double>(total_runs) : 1.0;
        std::fprintf(stderr,
                     "archive %s: %zu pages x %d rounds, packed %dx%d, weights=%zu tensors (%zu BN fused, cudnn cache=%zu, disk cache=%zu)\n",
                     args.input.c_str(), book.page_count(), args.repeat, packed_w, packed_h,
                     weights.size(), weights.fused_batchnorms(),
                     cudnn.cached_convolutions(), cudnn.disk_cached_algorithms());
        std::printf("preprocess: %.3f ms\n", sum_pre / per_run);
        std::printf("forward: %.3f ms\n", sum_fwd / per_run);
        std::printf("lab_fuse: %.3f ms\n", sum_lab / per_run);
        if (args.anime4k > 0.0f || args.upscale > 1 || args.paper_grain > 0.0f ||
            args.halftone > 0.0f || args.chromatic > 0.0f) {
            std::printf("anime4k: %.3f ms\n", sum_anime / per_run);
        }
        std::printf("total: %.3f ms\n",
                    (sum_pre + sum_fwd + sum_lab + sum_anime) / per_run);
        return;
    }
    for (int round = 0; round < args.repeat; ++round) {
        run_once();
    }
    CUDA_CHECK(cudaEventDestroy(e_start));
    CUDA_CHECK(cudaEventDestroy(e_pre));
    CUDA_CHECK(cudaEventDestroy(e_fwd));
    CUDA_CHECK(cudaEventDestroy(e_lab));

    {
        std::string error;
        if (!manga::encode_bgr_to_file(args.output, pinned_out.data, result_w,
                                       result_h, format_from_extension(args.output),
                                       92, error)) {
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
    if (args.anime4k > 0.0f || args.upscale > 1 || args.paper_grain > 0.0f ||
        args.halftone > 0.0f || args.chromatic > 0.0f) {
        std::printf("anime4k: %.3f ms\n", sum_anime / n);
    }
    std::printf("total: %.3f ms\n", (sum_pre + sum_fwd + sum_lab + sum_anime) / n);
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
        const Args args = parse_args(argc, argv);
        if (args.show_version) {
            std::printf("manga_colorizer %s\n", MANGA_COLORIZER_VERSION);
            return 0;
        }
        run(args, argv[0]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}