#pragma once

// Public engine API (libmanga_core). Owns the VRAM arena, weights, cuDNN
// context and colorizer; serializes calls with an internal mutex (safe to
// call from one worker thread at a time). No GUI/windowing dependencies.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace manga {

class MangaEngine {
public:
    struct Hint {
        int x = 0, y = 0;  // original-image coordinates
        std::uint8_t r = 255, g = 255, b = 255;
        int radius = 8;
    };

    // Pre/post-processing parameters, executed on GPU by dedicated kernels
    // (levels before pack_input, professional LAB finish after inference).
    // Pre ranges: black_point [0,0.4], white_point [0.6,1], gamma [0.5,2].
    // Post ranges: lab_intensity/ink_strength/color_hold [0,1], vibrance
    // [-0.5,0.5], anime4k_strength [0,1] (0 = off, the default behavior),
    // upscale_factor 1 or 2 (output buffers are sized dynamically from the
    // source dimensions, never a fixed cap). Values are clamped by the engine.
    struct ColorizeParams {
        float black_point = 0.0f;
        float white_point = 1.0f;
        float gamma = 1.0f;
        float lab_intensity = 1.0f;
        float ink_strength = 0.0f;
        float color_hold = 0.0f;
        float vibrance = 0.0f;
        float anime4k_strength = 0.0f;  // directional Sobel sharpen (0 = off)
        int upscale_factor = 1;         // 1 or 2 (final 2x bicubic + sharpen)
    };

    struct Options {
        int max_long_side = 576;  // multiple-of-32 packed size cap
        bool with_guide = false;
        ColorizeParams params;
    };

    struct Image {
        int w = 0, h = 0;
        std::vector<std::uint8_t> rgba;  // RGBA8, straight alpha
    };

    // Loads weights and preallocates the single VRAM arena
    // (weights + cuDNN/cuBLAS workspace + activation budget).
    // Throws std::exception on failure.
    explicit MangaEngine(const std::filesystem::path& weights_path);
    ~MangaEngine();
    MangaEngine(const MangaEngine&) = delete;
    MangaEngine& operator=(const MangaEngine&) = delete;

    const std::filesystem::path& weights_path() const;
    static const Options& default_options();

    // Hot-swap: synchronizes the device, resets the arena and reloads a
    // different weights file (e.g. a fine-tuned style). The on-disk cuDNN
    // algorithm cache is reused (network shapes are unchanged).
    bool load_weights(const std::filesystem::path& path, std::string* error = nullptr);

    // Synchronous colorize of an in-memory grayscale/RGB image. Hints use
    // original-image coordinates. Returns an empty Image on failure.
    Image colorize_gray(const std::uint8_t* gray, int w, int h,
                        std::span<const Hint> hints, const Options& options = default_options(),
                        std::string* error = nullptr);
    Image colorize_rgb(const std::uint8_t* rgb, int w, int h,
                       std::span<const Hint> hints, const Options& options = default_options(),
                       std::string* error = nullptr);
    // Re-applies only the post-processing (LAB intensity / ink / color hold /
    // vibrance) to the cached raw network output + preprocessed grayscale of
    // the last colorize call: no forward pass (~ms instead of ~200 ms).
    // Returns an empty Image when no colorize has run yet.
    Image reapply_post(const ColorizeParams& post, std::string* error = nullptr);

    // Cache introspection for reapply_post callers (session-scoped).
    bool has_cached_result();
    std::pair<int, int> cached_image_size();  // (0,0) when empty

    // Convenience: decode a file (image_io codecs) and colorize it.
    Image colorize_file(const std::filesystem::path& path,
                        std::span<const Hint> hints, const Options& options = default_options(),
                        std::string* error = nullptr);

    // Saves an RGBA result via the native codecs (format from extension,
    // or an explicit "png"/"jpg"/"webp").
    static bool save_image(const Image& image, const std::filesystem::path& path,
                           int quality = 92, std::string* error = nullptr);

    // Resolves a weights path: an explicit existing path wins; otherwise
    // searches executable-relative and cwd locations
    // (weights/weights_fp16.bin, ../weights/..., ./weights_fp16.bin).
    // With no explicit path, returns the first existing candidate (or the
    // most likely one, for a precise error message when none exists).
    static std::filesystem::path resolve_weights_path(
        const std::filesystem::path& explicit_path = {});

    // All *.bin weight files in a directory (sorted), for model pickers.
    static std::vector<std::filesystem::path> discover_models(
        const std::filesystem::path& dir);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

inline const MangaEngine::Options& MangaEngine::default_options() {
    static const Options options;
    return options;
}

}  // namespace manga