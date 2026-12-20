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
        float dog_clean = 0.0f;  // [0,1] DoG lineart clean in pre (0 = off, bit-exact)
        float paper_clean = 0.0f;  // [0,1] Sauvola paper flatten in pre (0 = off)
        float lab_intensity = 1.0f;
        float ink_strength = 0.0f;
        float color_hold = 0.0f;
        float vibrance = 0.0f;
        float brightness = 0.0f;  // [-0.5,0.5] additive grade after LAB fusion
        float contrast = 1.0f;    // [0.5,1.5] contrast around mid-grey
        float pastel_revive = 0.0f;  // [0,1] OkLch pastel revival post (0 = off)
        float anime4k_strength = 0.0f;  // directional Sobel sharpen (0 = off)
        int upscale_factor = 1;         // 1 or 2 (final 2x bicubic + sharpen)
        // Print finish (all 0 = off, added after the LAB/Anime4K stages):
        float paper_grain = 0.0f;       // procedural paper fiber multiply
        float halftone = 0.0f;          // Ben-Day dot screen blend
        float chromatic_aberration = 0.0f;  // radial R/B channel shift
        int print_order[3] = {0, 1, 2};     // execution order: 0=CA, 1=halftone, 2=grain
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

    // Device-side result handle for zero-copy CUDA-OpenGL interop display:
    // when an optional DeviceImage* is passed to colorize_gray/reapply_post,
    // the final RGBA8 image is also left in an engine-owned persistent
    // device buffer (no host upload needed by the GUI); the pointer stays
    // valid until the next engine call that renders a result.
    struct DeviceImage {
        const std::uint8_t* rgba = nullptr;  // device pointer, RGBA8
        int w = 0, h = 0;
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
                        std::string* error = nullptr, std::uint64_t cache_token = 0,
                        DeviceImage* device_out = nullptr);
    Image colorize_rgb(const std::uint8_t* rgb, int w, int h,
                       std::span<const Hint> hints, const Options& options = default_options(),
                       std::string* error = nullptr);
    // Re-applies only the post-processing (LAB intensity / ink / color hold /
    // vibrance) to the cached raw network output + preprocessed grayscale of
    // the last colorize call: no forward pass (~ms instead of ~200 ms).
    // With cache_token != 0 the entry for that token is used (multi-slot
    // cache: colorizing other images in between does not evict it, up to
    // the slot cap); token 0 keeps the legacy most-recent behavior.
    // Returns an empty Image when no matching colorize has run yet.
    Image reapply_post(const ColorizeParams& post, std::string* error = nullptr,
                       std::uint64_t cache_token = 0, DeviceImage* device_out = nullptr);

    // Cache introspection for reapply_post callers (session-scoped).
    bool has_cached_result();
    std::pair<int, int> cached_image_size();  // (0,0) when empty
    bool has_cached_result_for(std::uint64_t cache_token);
    std::pair<int, int> cached_image_size_for(std::uint64_t cache_token);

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

    // Writable cuDNN algorithm cache path: next to the weights when that
    // directory is writable (repository/portable), otherwise under
    // XDG_CACHE_HOME/manga-colorizer (installed read-only packages), seeding
    // a user cache from a shipped cache file on first use.
    static std::filesystem::path algo_cache_path_for(
        const std::filesystem::path& weights_path);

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