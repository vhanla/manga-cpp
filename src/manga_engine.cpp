#include "manga_engine.hpp"

#include "colorizer.hpp"
#include "cudnn_ops.hpp"
#include "image_io.hpp"
#include "kernels.cuh"
#include "tensor.hpp"
#include "weights_loader.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unistd.h>

namespace manga {
namespace {

constexpr std::size_t kWorkspaceBytes = 128ull * 1024 * 1024;
// Peak arena above the persistent weights for the largest packed size
// (1024) is ~1.1 GiB; 1.15 GiB leaves headroom while freeing ~384 MiB of
// VRAM for the GUI's display textures (4 GB GTX 1650 with a desktop session).
constexpr std::size_t kActivationBudget = 1152ull * 1024 * 1024;

bool dir_is_writable(const std::filesystem::path& dir) {
    if (dir.empty()) return false;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) return false;
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
}

std::filesystem::path user_cache_dir() {
    const char* xdg = std::getenv("XDG_CACHE_HOME");
    std::filesystem::path base;
    if (xdg != nullptr && *xdg != '\0') {
        base = xdg;
    } else {
        const char* home = std::getenv("HOME");
        base = (home != nullptr && *home != '\0')
                   ? std::filesystem::path(home) / ".cache"
                   : std::filesystem::path(".cache");
    }
    return base / "manga-colorizer";
}

std::filesystem::path cache_path_for_weights(const std::filesystem::path& weights) {
    std::filesystem::path parent = weights.parent_path();
    if (parent.empty()) parent = ".";
    if (dir_is_writable(parent)) return parent / "cudnn_algo_cache.bin";
    const std::filesystem::path user_dir = user_cache_dir();
    std::error_code ec;
    std::filesystem::create_directories(user_dir, ec);
    const std::filesystem::path user_cache = user_dir / "cudnn_algo_cache.bin";
    const std::filesystem::path shipped_cache = parent / "cudnn_algo_cache.bin";
    if (!std::filesystem::exists(user_cache, ec) &&
        std::filesystem::exists(shipped_cache, ec)) {
        std::filesystem::copy_file(shipped_cache, user_cache,
                                   std::filesystem::copy_options::overwrite_existing,
                                   ec);
    }
    return user_cache;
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
    // Cached raw network outputs + preprocessed grays for reapply_post,
    // keyed by caller token (multi-slot LRU): colorizing a prefetched
    // neighbour page no longer evicts the displayed page's entry.
    struct CacheSlot {
        __half* raw = nullptr;
        std::uint8_t* gray = nullptr;
        std::size_t raw_cap = 0, gray_cap = 0;
        int orig_w = 0, orig_h = 0, low_w = 0, low_h = 0;
    };
    static constexpr std::size_t kMaxCacheSlots = 6;
    std::map<std::uint64_t, CacheSlot> cache_slots_;
    std::vector<std::uint64_t> cache_lru_;  // front = most recently used
    std::uint64_t current_token_ = 0;
    bool has_current_ = false;
    // Persistent device RGBA buffer for interop display (DeviceImage).
    std::uint8_t* interop_rgba = nullptr;
    std::size_t interop_rgba_cap = 0;
    void ensure_interop_rgba(std::size_t bytes) {
        if (bytes > interop_rgba_cap) {
            if (interop_rgba != nullptr) cudaFree(interop_rgba);
            CUDA_CHECK(cudaMalloc(&interop_rgba, bytes));
            interop_rgba_cap = bytes;
        }
    }

    ~Impl() {
        clear_cache();
        if (interop_rgba != nullptr) cudaFree(interop_rgba);
    }
    void clear_cache() {
        for (auto& [token, slot] : cache_slots_) {
            (void)token;
            if (slot.raw != nullptr) cudaFree(slot.raw);
            if (slot.gray != nullptr) cudaFree(slot.gray);
        }
        cache_slots_.clear();
        cache_lru_.clear();
        current_token_ = 0;
        has_current_ = false;
    }
    void touch_slot(std::uint64_t token) {
        cache_lru_.erase(std::remove(cache_lru_.begin(), cache_lru_.end(), token),
                         cache_lru_.end());
        cache_lru_.insert(cache_lru_.begin(), token);
    }
    CacheSlot& slot_for(std::uint64_t token) {
        auto& slot = cache_slots_[token];
        touch_slot(token);
        return slot;
    }
    void evict_cache_slots() {
        while (cache_slots_.size() > kMaxCacheSlots && !cache_lru_.empty()) {
            const std::uint64_t victim = cache_lru_.back();
            cache_lru_.pop_back();
            auto it = cache_slots_.find(victim);
            if (it != cache_slots_.end()) {
                if (it->second.raw != nullptr) cudaFree(it->second.raw);
                if (it->second.gray != nullptr) cudaFree(it->second.gray);
                cache_slots_.erase(it);
            }
        }
    }
    static void ensure_slot_cache(CacheSlot& slot, std::size_t raw_bytes,
                                  std::size_t gray_bytes) {
        if (raw_bytes > slot.raw_cap) {
            if (slot.raw != nullptr) cudaFree(slot.raw);
            CUDA_CHECK(cudaMalloc(&slot.raw, raw_bytes));
            slot.raw_cap = raw_bytes;
        }
        if (gray_bytes > slot.gray_cap) {
            if (slot.gray != nullptr) cudaFree(slot.gray);
            CUDA_CHECK(cudaMalloc(&slot.gray, gray_bytes));
            slot.gray_cap = gray_bytes;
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
        // Everything (including reading the file and sizing the arena) is
        // inside try/catch: a bad/unreadable/incompatible .bin must return
        // an error, never throw out of the worker thread or leave the
        // engine half-reset.
        try {
            clear_cache();  // cached raw outputs belonged to the old weights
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
            weights = std::make_unique<WeightStore>();
            weights->load(path, arena);
            after_weights_mark_ = arena.mark();
            cudnn = std::make_unique<CudnnContext>(
                arena, kWorkspaceBytes, cache_path_for_weights(path), false);
            ColorizeOptions color_opts;
            color_opts.max_long_side = options.max_long_side;
            color_opts.with_guide = options.with_guide;
            colorizer = std::make_unique<Colorizer>(*weights, arena, *cudnn, color_opts);
            weights_path = path;
            return true;
        } catch (const std::exception& e) {
            if (error != nullptr) *error = e.what();
        } catch (...) {
            if (error != nullptr) *error = "unknown error while loading weights";
        }
        colorizer.reset();
        cudnn.reset();
        weights.reset();
        // Forget the old path so the next job always retries a load instead
        // of skipping it and calling colorize with a null colorizer.
        weights_path.clear();
        return false;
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
            try {
                colorizer.reset();
                cudnn.reset();
                arena.rewind(after_weights_mark_);
                cudnn = std::make_unique<CudnnContext>(
                    arena, kWorkspaceBytes, cache_path_for_weights(weights_path),
                    false);
                ColorizeOptions color_opts;
                color_opts.max_long_side = options.max_long_side;
                color_opts.with_guide = options.with_guide;
                colorizer = std::make_unique<Colorizer>(*weights, arena, *cudnn,
                                                        color_opts);
            } catch (...) {
                // Leave the engine recoverable: the next job reloads weights.
                colorizer.reset();
                cudnn.reset();
                weights_path.clear();
                throw;
            }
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
                                              std::string* error,
                                              std::uint64_t cache_token,
                                              DeviceImage* device_out) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Image result;
    if (gray == nullptr || w <= 0 || h <= 0) {
        if (error != nullptr) *error = "bad image";
        return result;
    }
    if (impl_->colorizer == nullptr) {
        if (error != nullptr) *error = "model not loaded";
        return result;
    }
    try {
        impl_->ensure_colorizer_options(options);
    } catch (const std::exception& e) {
        if (error != nullptr) *error = e.what();
        return result;
    }
    const auto session = impl_->arena.mark();
    try {
        const ColorizeParams& pp = options.params;
        const float black_point = std::clamp(pp.black_point, 0.0f, 0.4f);
        const float white_point = std::clamp(pp.white_point, 0.6f, 1.0f);
        const float gamma = std::clamp(pp.gamma, 0.5f, 2.0f);
        const LabFuseParams post{std::clamp(pp.lab_intensity, 0.0f, 1.0f),
                                 std::clamp(pp.ink_strength, 0.0f, 1.0f),
                                 std::clamp(pp.color_hold, 0.0f, 1.0f),
                                 std::clamp(pp.vibrance, -0.5f, 0.5f),
                                 std::clamp(pp.brightness, -0.5f, 0.5f),
                                 std::clamp(pp.contrast, 0.5f, 1.5f),
                                 std::clamp(pp.pastel_revive, 0.0f, 1.0f)};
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
        // DoG scratch: always reserved so the arena layout in front of the
        // captured graph never depends on whether the cleanup is enabled.
        std::uint8_t* dog_tmp =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes));
        // Sauvola grid scratch (16 px cells): always reserved with the
        // other pre buffers so arena layout never depends on the toggles.
        const std::size_t grid_cells =
            static_cast<std::size_t>((w + 15) / 16) * ((h + 15) / 16);
        float* sauvola_mean = reinterpret_cast<float*>(
            impl_->arena.alloc_bytes(grid_cells * sizeof(float)));
        float* sauvola_std = reinterpret_cast<float*>(
            impl_->arena.alloc_bytes(grid_cells * sizeof(float)));
        if (black_point > 0.0f || white_point < 1.0f || gamma != 1.0f) {
            levels_adjust_u8(gray_dev, gray_pre, static_cast<int>(in_bytes),
                             black_point, white_point, gamma, 0);
        } else {
            CUDA_CHECK(cudaMemcpy(gray_pre, gray_dev, in_bytes,
                                  cudaMemcpyDeviceToDevice));
        }
        const float paper_clean = std::clamp(pp.paper_clean, 0.0f, 1.0f);
        if (paper_clean > 0.0f) {
            sauvola_clean_u8(gray_pre, sauvola_mean, sauvola_std, gray_pre, w, h,
                             paper_clean, 0);
        }
        const float dog_clean = std::clamp(pp.dog_clean, 0.0f, 1.0f);
        if (dog_clean > 0.0f) {
            // gray_dev is free scratch now (levels already consumed it).
            dog_lineart_u8(gray_pre, dog_tmp, gray_dev, gray_pre, w, h, dog_clean, 0);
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
        {
            Impl::CacheSlot& slot = impl_->slot_for(cache_token);
            Impl::ensure_slot_cache(slot, fwd.color.bytes(), in_bytes);
            CUDA_CHECK(cudaMemcpy(slot.raw, fwd.color.data, fwd.color.bytes(),
                                  cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(slot.gray, gray_pre, in_bytes,
                                  cudaMemcpyDeviceToDevice));
            slot.orig_w = w;
            slot.orig_h = h;
            slot.low_w = fwd.color.w;
            slot.low_h = fwd.color.h;
            impl_->current_token_ = cache_token;
            impl_->has_current_ = true;
            impl_->evict_cache_slots();
        }
        const Anime4kOutput fin = anime4k_finish_u8(
            out_dev, w, h, std::clamp(pp.anime4k_strength, 0.0f, 1.0f),
            pp.upscale_factor >= 2 ? 2 : 1, impl_->arena, 0);
        const PrintFinishOutput pfin = print_finish_u8(
            fin.data, fin.w, fin.h,
            {std::clamp(pp.paper_grain, 0.0f, 1.0f),
             std::clamp(pp.halftone, 0.0f, 1.0f),
             std::clamp(pp.chromatic_aberration, 0.0f, 1.0f),
             {pp.print_order[0], pp.print_order[1], pp.print_order[2]}},
            impl_->arena, 0);
        const std::size_t out_px =
            static_cast<std::size_t>(pfin.w) * static_cast<std::size_t>(pfin.h);
        const bool use_device_rgba = device_out != nullptr;
        if (use_device_rgba) {
            impl_->ensure_interop_rgba(out_px * 4);
            bgr_to_rgba_u8(pfin.data, impl_->interop_rgba, pfin.w, pfin.h, 0);
            device_out->rgba = impl_->interop_rgba;
            device_out->w = pfin.w;
            device_out->h = pfin.h;
        }
        result.w = pfin.w;
        result.h = pfin.h;
        result.rgba.resize(out_px * 4);
        if (use_device_rgba) {
            // The GPU already produced RGBA for the interop path: copy it
            // straight to the host image (skips the 16.5 MB BGR transfer
            // and the scalar BGR->RGBA conversion loop, ~3.5 ms at 5.5 MP).
            CUDA_CHECK(cudaMemcpy(result.rgba.data(), impl_->interop_rgba,
                                  out_px * 4, cudaMemcpyDeviceToHost));
        } else {
            std::vector<std::uint8_t> bgr(out_px * 3);
            CUDA_CHECK(cudaMemcpy(bgr.data(), pfin.data, bgr.size(),
                                  cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < out_px; ++i) {
                result.rgba[i * 4 + 0] = bgr[i * 3 + 2];
                result.rgba[i * 4 + 1] = bgr[i * 3 + 1];
                result.rgba[i * 4 + 2] = bgr[i * 3 + 0];
                result.rgba[i * 4 + 3] = 255;
            }
        }
        if (const char* dbg = std::getenv("MANGA_GRAPH_DEBUG"); dbg != nullptr && *dbg != '\0') {
            std::fprintf(stderr, "[arena] peak_above_session=%.1f MiB high_water=%.1f MiB capacity=%.1f MiB\n",
                         (impl_->arena.high_water_mark() - session.offset) / (1024.0 * 1024.0),
                         impl_->arena.high_water_mark() / (1024.0 * 1024.0),
                         impl_->arena.capacity() / (1024.0 * 1024.0));
        }
        impl_->arena.rewind(session);
    } catch (const std::exception& e) {
        impl_->arena.rewind(session);  // never leak arena bump across jobs
        if (error != nullptr) *error = e.what();
        return Image{};
    }
    return result;
}

MangaEngine::Image MangaEngine::reapply_post(const ColorizeParams& post,
                                             std::string* error,
                                             std::uint64_t cache_token,
                                             DeviceImage* device_out) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    Image result;
    const std::uint64_t key = cache_token != 0 ? cache_token : impl_->current_token_;
    auto slot_it = impl_->cache_slots_.find(key);
    if (!impl_->has_current_ || slot_it == impl_->cache_slots_.end() ||
        slot_it->second.raw == nullptr) {
        if (error != nullptr) *error = "no cached colorize result";
        return result;
    }
    Impl::CacheSlot& slot = slot_it->second;
    impl_->touch_slot(key);
    const auto session = impl_->arena.mark();
    try {
        const LabFuseParams params{std::clamp(post.lab_intensity, 0.0f, 1.0f),
                                   std::clamp(post.ink_strength, 0.0f, 1.0f),
                                   std::clamp(post.color_hold, 0.0f, 1.0f),
                                   std::clamp(post.vibrance, -0.5f, 0.5f),
                                   std::clamp(post.brightness, -0.5f, 0.5f),
                                   std::clamp(post.contrast, 0.5f, 1.5f),
                                   std::clamp(post.pastel_revive, 0.0f, 1.0f)};
        const int w = slot.orig_w, h = slot.orig_h;
        const std::size_t in_bytes = static_cast<std::size_t>(w) * h;
        auto* out_dev =
            reinterpret_cast<std::uint8_t*>(impl_->arena.alloc_bytes(in_bytes * 3));
        const GpuTensor raw(slot.raw, 1, 3, slot.low_h, slot.low_w);
        lab_fuse_highres_u8(raw, slot.gray, h, w, out_dev, params, 0);
        const Anime4kOutput fin = anime4k_finish_u8(
            out_dev, w, h, std::clamp(post.anime4k_strength, 0.0f, 1.0f),
            post.upscale_factor >= 2 ? 2 : 1, impl_->arena, 0);
        const PrintFinishOutput pfin = print_finish_u8(
            fin.data, fin.w, fin.h,
            {std::clamp(post.paper_grain, 0.0f, 1.0f),
             std::clamp(post.halftone, 0.0f, 1.0f),
             std::clamp(post.chromatic_aberration, 0.0f, 1.0f),
             {post.print_order[0], post.print_order[1], post.print_order[2]}},
            impl_->arena, 0);
        const std::size_t out_px =
            static_cast<std::size_t>(pfin.w) * static_cast<std::size_t>(pfin.h);
        const bool use_device_rgba = device_out != nullptr;
        if (use_device_rgba) {
            impl_->ensure_interop_rgba(out_px * 4);
            bgr_to_rgba_u8(pfin.data, impl_->interop_rgba, pfin.w, pfin.h, 0);
            device_out->rgba = impl_->interop_rgba;
            device_out->w = pfin.w;
            device_out->h = pfin.h;
        }
        result.w = pfin.w;
        result.h = pfin.h;
        result.rgba.resize(out_px * 4);
        if (use_device_rgba) {
            CUDA_CHECK(cudaMemcpy(result.rgba.data(), impl_->interop_rgba,
                                  out_px * 4, cudaMemcpyDeviceToHost));
        } else {
            std::vector<std::uint8_t> bgr(out_px * 3);
            CUDA_CHECK(cudaMemcpy(bgr.data(), pfin.data, bgr.size(),
                                  cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < out_px; ++i) {
                result.rgba[i * 4 + 0] = bgr[i * 3 + 2];
                result.rgba[i * 4 + 1] = bgr[i * 3 + 1];
                result.rgba[i * 4 + 2] = bgr[i * 3 + 0];
                result.rgba[i * 4 + 3] = 255;
            }
        }
        impl_->arena.rewind(session);
    } catch (const std::exception& e) {
        impl_->arena.rewind(session);  // never leak arena bump across jobs
        if (error != nullptr) *error = e.what();
        return Image{};
    }
    return result;
}

bool MangaEngine::has_cached_result() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    return impl_->has_current_ &&
           impl_->cache_slots_.count(impl_->current_token_) > 0;
}

std::pair<int, int> MangaEngine::cached_image_size() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto it = impl_->cache_slots_.find(impl_->current_token_);
    if (!impl_->has_current_ || it == impl_->cache_slots_.end()) return {0, 0};
    return {it->second.orig_w, it->second.orig_h};
}

bool MangaEngine::has_cached_result_for(std::uint64_t cache_token) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto it = impl_->cache_slots_.find(cache_token);
    return it != impl_->cache_slots_.end() && it->second.raw != nullptr;
}

std::pair<int, int> MangaEngine::cached_image_size_for(std::uint64_t cache_token) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    const auto it = impl_->cache_slots_.find(cache_token);
    if (it == impl_->cache_slots_.end()) return {0, 0};
    return {it->second.orig_w, it->second.orig_h};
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

std::filesystem::path MangaEngine::algo_cache_path_for(
    const std::filesystem::path& weights_path) {
    return cache_path_for_weights(weights_path);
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