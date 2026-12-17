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
#include <cstdlib>
#include <mutex>
#include <unistd.h>

namespace manga {
namespace {

constexpr std::size_t kWorkspaceBytes = 128ull * 1024 * 1024;
constexpr std::size_t kActivationBudget = 1536ull * 1024 * 1024;

std::filesystem::path cache_path_for_weights(const std::filesystem::path& weights) {
    std::filesystem::path parent = weights.parent_path();
    return parent.empty() ? std::filesystem::path("cudnn_algo_cache.bin")
                           : parent / "cudnn_algo_cache.bin";
}

std::uint8_t luma601(int r, int g, int b) {
    return static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
}

}  // namespace

struct MangaEngine::Impl {
    GpuArena arena;
    std::filesystem::path weights_path;
    std::unique_ptr<WeightStore> weights;
    std::unique_ptr<CudnnContext> cudnn;
    std::unique_ptr<Colorizer> colorizer;
    MangaEngine::Options options;  // last-used (max_long_side/with_guide rebuild the colorizer)
    GpuArena::Checkpoint after_weights_mark_{0};  // cudnn workspace/scratch live above this
    std::mutex mutex;
    // Cached raw network output + preprocessed gray for reapply_post.
    __half* cache_raw = nullptr;
    std::uint8_t* cache_gray = nullptr;
    std::size_t cache_raw_cap = 0, cache_gray_cap = 0;
    int cached_orig_w = 0, cached_orig_h = 0, cached_low_w = 0, cached_low_h = 0;
    bool has_cache = false;

    ~Impl() {
        if (cache_raw != nullptr) cudaFree(cache_raw);
        if (cache_gray != nullptr) cudaFree(cache_gray);
    }
    void ensure_cache(std::size_t raw_bytes, std::size_t gray_bytes) {
        if (raw_bytes > cache_raw_cap) {
            if (cache_raw != nullptr) cudaFree(cache_raw);
            CUDA_CHECK(cudaMalloc(&cache_raw, raw_bytes));
            cache_raw_cap = raw_bytes;
        }
        if (gray_bytes > cache_gray_cap) {
            if (cache_gray != nullptr) cudaFree(cache_gray);
            CUDA_CHECK(cudaMalloc(&cache_gray, gray_bytes));
            cache_gray_cap = gray_bytes;
        }
    }

    explicit Impl(const std::filesystem::path& path)
        : arena(weights_arena_bytes(path) + kWorkspaceBytes + kActivationBudget),
          weights_path(path) {}

    bool load(const std::filesystem::path& path, std::string* error) {
        std::lock_guard<std::mutex> lock(mutex);
        return load_locked(path, error);
    }

    bool load_locked(const std::filesystem::path& path, std::string* error) {
        // Drop every GPU-linked object before resetting the arena bump.
        colorizer.reset();
        cudnn.reset();
        weights.reset();
        const std::size_t needed =
            weights_arena_bytes(path) + kWorkspaceBytes + kActivationBudget;
        if (needed > arena.capacity()) {
            arena = GpuArena(needed);  // movable; old block freed here
        } else {
            arena.reset();
        }
        try {
            weights = std::make_unique<WeightStore>();
            weights->load(path, arena);
            after_weights_mark_ = arena.mark();
            cudnn = std::make_unique<CudnnContext>(
                arena, kWorkspaceBytes, cache_path_for_weights(path), false);
            ColorizeOptions color_opts;
            color_opts.max_long_side = options.max_long_side;
            color_opts.with_guide = options.with_guide;
            colorizer = std::make_unique<Colorizer>(*weights, arena, *cudnn, color_opts);
        } catch (const std::exception& e) {
            if (error != nullptr) *error = e.what();
            colorizer.reset();
            cudnn.reset();
            weights.reset();
            return false;
        }
        weights_path = path;
        return true;
    }

    void ensure_colorizer_options(const MangaEngine::Options& wanted) {
        if (colorizer == nullptr) return;
        if (wanted.max_long_side != options.max_long_side ||
            wanted.with_guide != options.with_guide) {
            options = wanted;
            // Packed-size switch (GUI dropdown): drop the colorizer (its
            // CUDA graphs) AND the cuDNN context (its internal plan cache
            // holds VRAM per shape tried), then rebuild both at the same
            // arena offsets. Winners persist in the on-disk algo cache,
            // so rebuilding the context costs no re-benchmarking for
            // known shapes.
            colorizer.reset();
            cudnn.reset();
            arena.rewind(after_weights_mark_);
            cudnn = std::make_unique<CudnnContext>(
                arena, kWorkspaceBytes, cache_path_for_weights(weights_path), false);
            ColorizeOptions color_opts;
            color_opts.max_long_side = options.max_long_side;
            color_opts.with_guide = options.with_guide;
            colorizer = std::make_unique<Colorizer>(*weights, arena, *cudnn, color_opts);
        }
    }
};

MangaEngine::MangaEngine(const std::filesystem::path& weights_path)
    : impl_(std::make_unique<Impl>(weights_path)) {
    std::string error;
    if (!impl_->load_locked(weights_path, &error)) {
        throw std::runtime_error("MangaEngine: " + error);
    }
}

MangaEngine::~MangaEngine() = default;

const std::filesystem::path& MangaEngine::weights_path() const {
    return impl_->weights_path;
}

bool MangaEngine::load_weights(const std::filesystem::path& path, std::string* error) {
    return impl_->load(path, error);
}

MangaEngine::Image MangaEngine::colorize_gray(const std::uint8_t* gray, int w, int h,
                                              std::span<const Hint> hints,
                                              const Options& options,
                                              std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Image result;
    if (gray == nullptr || w <= 0 || h <= 0 || impl_->colorizer == nullptr) {
        if (error != nullptr) *error = "engine not loaded or bad image";
        return result;
    }
    impl_->ensure_colorizer_options(options);
    const auto session = impl_->arena.mark();
    try {
        const ColorizeParams& pp = options.params;
        const float black_point = std::clamp(pp.black_point, 0.0f, 0.4f);
        const float white_point = std::clamp(pp.white_point, 0.6f, 1.0f);
        const float gamma = std::clamp(pp.gamma, 0.5f, 2.0f);
        const LabFuseParams post{std::clamp(pp.lab_intensity, 0.0f, 1.0f),
                                 std::clamp(pp.ink_strength, 0.0f, 1.0f),
                                 std::clamp(pp.color_hold, 0.0f, 1.0f),
                                 std::clamp(pp.vibrance, -0.5f, 0.5f)};
        const std::size_t in_bytes = static_cast<std::size_t>(w) * h;
        auto* gray_dev =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes));
        CUDA_CHECK(cudaMemcpy(gray_dev, gray, in_bytes, cudaMemcpyHostToDevice));
        // Levels pre-processing: the buffer is ALWAYS allocated (identity
        // levels = plain copy) so arena offsets stay identical whether
        // levels are enabled or not - the captured CUDA graph bakes in
        // absolute addresses (see Colorizer::prepare).
        std::uint8_t* gray_pre =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes));
        if (black_point > 0.0f || white_point < 1.0f || gamma != 1.0f) {
            levels_adjust_u8(gray_dev, gray_pre, static_cast<int>(in_bytes),
                             black_point, white_point, gamma, 0);
        } else {
            CUDA_CHECK(cudaMemcpy(gray_pre, gray_dev, in_bytes,
                                  cudaMemcpyDeviceToDevice));
        }

        std::vector<ColorHint> color_hints;
        color_hints.reserve(hints.size());
        for (const Hint& hint : hints) {
            ColorHint ch;
            ch.x = hint.x;
            ch.y = hint.y;
            ch.radius = hint.radius;
            ch.r = hint.r;
            ch.g = hint.g;
            ch.b = hint.b;
            color_hints.push_back(ch);
        }
        PackedInput packed =
            impl_->colorizer->prepare(gray_pre, h, w, color_hints, 0);
        ForwardOutput fwd = impl_->colorizer->forward(packed, 0);
        auto* out_dev =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes * 3));
        lab_fuse_highres_u8(fwd.color, gray_pre, h, w, out_dev, post, 0);
        // Cache raw output + preprocessed gray for reapply_post (post-only
        // slider moves then cost a LAB pass, not a forward pass).
        impl_->ensure_cache(fwd.color.bytes(), in_bytes);
        CUDA_CHECK(cudaMemcpy(impl_->cache_raw, fwd.color.data, fwd.color.bytes(),
                              cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(impl_->cache_gray, gray_pre, in_bytes,
                              cudaMemcpyDeviceToDevice));
        impl_->cached_orig_w = w;
        impl_->cached_orig_h = h;
        impl_->cached_low_w = fwd.color.w;
        impl_->cached_low_h = fwd.color.h;
        impl_->has_cache = true;
        const Anime4kOutput fin = anime4k_finish_u8(
            out_dev, w, h, std::clamp(pp.anime4k_strength, 0.0f, 1.0f),
            pp.upscale_factor >= 2 ? 2 : 1, impl_->arena, 0);
        const std::size_t out_px =
            static_cast<std::size_t>(fin.w) * static_cast<std::size_t>(fin.h);
        std::vector<std::uint8_t> bgr(out_px * 3);
        CUDA_CHECK(cudaMemcpy(bgr.data(), fin.data, bgr.size(), cudaMemcpyDeviceToHost));
        if (const char* dbg = std::getenv("MANGA_GRAPH_DEBUG"); dbg != nullptr && *dbg != '\0') {
            std::fprintf(stderr, "[arena] peak_above_session=%.1f MiB high_water=%.1f MiB capacity=%.1f MiB\n",
                         (impl_->arena.high_water_mark() - session.offset) / (1024.0 * 1024.0),
                         impl_->arena.high_water_mark() / (1024.0 * 1024.0),
                         impl_->arena.capacity() / (1024.0 * 1024.0));
        }
        impl_->arena.rewind(session);

        result.w = fin.w;
        result.h = fin.h;
        result.rgba.resize(out_px * 4);
        for (std::size_t i = 0; i < out_px; ++i) {
            result.rgba[i * 4 + 0] = bgr[i * 3 + 2];
            result.rgba[i * 4 + 1] = bgr[i * 3 + 1];
            result.rgba[i * 4 + 2] = bgr[i * 3 + 0];
            result.rgba[i * 4 + 3] = 255;
        }
    } catch (const std::exception& e) {
        impl_->arena.rewind(session);  // never leak arena bump across jobs
        if (error != nullptr) *error = e.what();
        return Image{};
    }
    return result;
}

MangaEngine::Image MangaEngine::reapply_post(const ColorizeParams& post,
                                             std::string* error) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Image result;
    if (!impl_->has_cache || impl_->cache_raw == nullptr) {
        if (error != nullptr) *error = "no cached colorize result";
        return result;
    }
    const auto session = impl_->arena.mark();
    try {
        const LabFuseParams params{std::clamp(post.lab_intensity, 0.0f, 1.0f),
                                   std::clamp(post.ink_strength, 0.0f, 1.0f),
                                   std::clamp(post.color_hold, 0.0f, 1.0f),
                                   std::clamp(post.vibrance, -0.5f, 0.5f)};
        const int w = impl_->cached_orig_w, h = impl_->cached_orig_h;
        const std::size_t in_bytes = static_cast<std::size_t>(w) * h;
        auto* out_dev =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes * 3));
        const GpuTensor raw(impl_->cache_raw, 1, 3, impl_->cached_low_h,
                            impl_->cached_low_w);
        lab_fuse_highres_u8(raw, impl_->cache_gray, h, w, out_dev, params, 0);
        const Anime4kOutput fin = anime4k_finish_u8(
            out_dev, w, h, std::clamp(post.anime4k_strength, 0.0f, 1.0f),
            post.upscale_factor >= 2 ? 2 : 1, impl_->arena, 0);
        const std::size_t out_px =
            static_cast<std::size_t>(fin.w) * static_cast<std::size_t>(fin.h);
        std::vector<std::uint8_t> bgr(out_px * 3);
        CUDA_CHECK(cudaMemcpy(bgr.data(), fin.data, bgr.size(), cudaMemcpyDeviceToHost));
        impl_->arena.rewind(session);
        result.w = fin.w;
        result.h = fin.h;
        result.rgba.resize(out_px * 4);
        for (std::size_t i = 0; i < out_px; ++i) {
            result.rgba[i * 4 + 0] = bgr[i * 3 + 2];
            result.rgba[i * 4 + 1] = bgr[i * 3 + 1];
            result.rgba[i * 4 + 2] = bgr[i * 3 + 0];
            result.rgba[i * 4 + 3] = 255;
        }
    } catch (const std::exception& e) {
        impl_->arena.rewind(session);  // never leak arena bump across jobs
        if (error != nullptr) *error = e.what();
        return Image{};
    }
    return result;
}

bool MangaEngine::has_cached_result() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->has_cache;
}

std::pair<int, int> MangaEngine::cached_image_size() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (!impl_->has_cache) return {0, 0};
    return {impl_->cached_orig_w, impl_->cached_orig_h};
}

MangaEngine::Image MangaEngine::colorize_rgb(const std::uint8_t* rgb, int w, int h,
                                             std::span<const Hint> hints,
                                             const Options& options,
                                             std::string* error) {
    if (rgb == nullptr || w <= 0 || h <= 0) {
        if (error != nullptr) *error = "bad RGB image";
        return {};
    }
    std::vector<std::uint8_t> gray(static_cast<std::size_t>(w) * h);
    for (std::size_t i = 0; i < gray.size(); ++i) {
        gray[i] = luma601(rgb[i * 3 + 0], rgb[i * 3 + 1], rgb[i * 3 + 2]);
    }
    return colorize_gray(gray.data(), w, h, hints, options, error);
}

MangaEngine::Image MangaEngine::colorize_file(const std::filesystem::path& path,
                                              std::span<const Hint> hints,
                                              const Options& options,
                                              std::string* error) {
    // Pinned staging buffer (engine-owned size grows to the image).
    struct Pinned {
        std::uint8_t* data = nullptr;
        ~Pinned() {
            if (data != nullptr) cudaFreeHost(data);
        }
    };
    Pinned pinned;
    constexpr std::size_t kCapacity = 64ull * 1024 * 1024;
    CUDA_CHECK(cudaMallocHost(&pinned.data, kCapacity));
    int w = 0, h = 0;
    std::string decode_error;
    if (!decode_gray_to_buffer(path, pinned.data, kCapacity, w, h, decode_error)) {
        if (error != nullptr) *error = decode_error;
        return {};
    }
    return colorize_gray(pinned.data, w, h, hints, options, error);
}

bool MangaEngine::save_image(const Image& image, const std::filesystem::path& path,
                             int quality, std::string* error) {
    if (image.w <= 0 || image.h <= 0 ||
        image.rgba.size() != static_cast<std::size_t>(image.w) * image.h * 4) {
        if (error != nullptr) *error = "bad image";
        return false;
    }
    std::vector<std::uint8_t> bgr(static_cast<std::size_t>(image.w) * image.h * 3);
    for (std::size_t i = 0; i < bgr.size() / 3; ++i) {
        bgr[i * 3 + 0] = image.rgba[i * 4 + 2];
        bgr[i * 3 + 1] = image.rgba[i * 4 + 1];
        bgr[i * 3 + 2] = image.rgba[i * 4 + 0];
    }
    std::string format = path.extension().string();
    if (!format.empty() && format.front() == '.') format.erase(format.begin());
    std::transform(format.begin(), format.end(), format.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (format == "jpeg") format = "jpg";
    if (format != "jpg" && format != "png" && format != "webp") format = "png";
    std::string encode_error;
    const bool ok = encode_bgr_to_file(path, bgr.data(), image.w, image.h, format,
                                       quality, encode_error);
    if (!ok && error != nullptr) *error = encode_error;
    return ok;
}

std::filesystem::path MangaEngine::resolve_weights_path(
    const std::filesystem::path& explicit_path) {
    if (!explicit_path.empty()) return explicit_path;
    std::filesystem::path exe_dir;
    {
        char buf[4096];
        const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            buf[n] = '\0';
            exe_dir = std::filesystem::path(buf).parent_path();
        }
    }
    const std::filesystem::path candidates[] = {
        exe_dir / "weights" / "weights_fp16.bin",
        exe_dir / ".." / "weights" / "weights_fp16.bin",
        std::filesystem::path("weights") / "weights_fp16.bin",
        std::filesystem::path("weights_fp16.bin"),
        exe_dir / "weights_fp16.bin",
    };
    for (const auto& candidate : candidates) {
        if (!candidate.empty() && std::filesystem::exists(candidate)) {
            return candidate;
        }
    }
    return candidates[1].empty() ? candidates[2] : candidates[1];
}

std::vector<std::filesystem::path> MangaEngine::discover_models(
    const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> models;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return models;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".bin" &&
            entry.path().filename() != "cudnn_algo_cache.bin") {
            models.push_back(entry.path());
        }
    }
    std::sort(models.begin(), models.end());
    return models;
}

}  // namespace manga