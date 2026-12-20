#pragma once

// Manga GUI screen state and draw pass (AMUIE widgets). The UiState is owned
// by the entry point; inference runs on the worker thread in main.cpp and
// publishes results through MangaEngine::Image snapshots.

#include "archive_reader.hpp"
#include "core/arena.hpp"
#include "core/types.hpp"
#include "manga_engine.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

// Transient notification shown over the workspace (auto-dismissed).
struct Toast {
    std::string text;
    int kind = 0;  // 0 = info, 1 = success, 2 = error
    double created = 0.0;
    double duration = 3.5;
};

// One cached colorized page (LRU, max 5) keyed by page + the exact
// parameter/hint snapshot that produced it.
struct PageCacheEntry {
    int page = -1;
    int size_index = 1;
    float pre_black = 0.0f, pre_white = 1.0f, pre_gamma = 1.0f;
    float dog_clean = 0.0f;
    float paper_clean = 0.0f;
    float pastel_revive = 0.0f;
    float lab_intensity = 1.0f, ink_strength = 0.0f, color_hold = 0.0f,
        vibrance = 0.0f;
    float brightness = 0.0f, contrast = 1.0f;
    float anime4k_strength = 0.0f;
    int upscale_factor = 1;
    float paper_grain = 0.0f, halftone = 0.0f, chromatic_aberration = 0.0f;
    int print_order[3] = {0, 1, 2};
    std::filesystem::path model_path;  // weights that produced this entry
    std::vector<manga::MangaEngine::Hint> hints;
    manga::MangaEngine::Image image;
    // Small preview texture for the History panel (owned by GUI main.cpp).
    uint64_t thumb_tex = 0;
    int thumb_w = 0, thumb_h = 0;
};

struct UiState {
    // Current page (grayscale source held on the CPU).
    std::vector<std::uint8_t> gray;
    // Immutable snapshot shared cheaply with worker jobs (one copy per
    // load instead of a full gray copy per posted job while dragging).
    std::shared_ptr<const std::vector<std::uint8_t>> gray_snapshot;
    uint64_t image_load_counter = 0;  // single-image token source
    int img_w = 0, img_h = 0;
    std::filesystem::path current_path;
    // base_tex = the grayscale/B&W intermediate fed to the network;
    // orig_tex/original = the true decoded source image (kept in colour when
    // the input was coloured). result_tex/result = AI colorization.
    uint64_t base_tex = 0, result_tex = 0, orig_tex = 0;
    // Downscaled result texture used for very large pages instead of the
    // full-resolution interop texture (keeps VRAM bounded; copy/save still
    // use the full Image in `result`).
    uint64_t result_aux_tex = 0;
    manga::MangaEngine::Image result;
    bool has_result = false;
    manga::MangaEngine::Image original;
    bool source_has_color = false;
    float source_color_fraction = 0.0f;
    // Lazy true-original decode: the compressed page bytes (or the single
    // file path) are kept, and the RGB image is decoded only when the
    // Original view or Keep source colors actually needs it. Decoding RGB
    // on every page flip used to double the UI-thread decode cost.
    std::shared_ptr<const std::vector<std::uint8_t>> page_bytes;
    std::filesystem::path original_path;
    bool original_decoded = false;
    // Optional: if the source already contains colours, show/save/copy it
    // unprocessed instead of the AI result (the AI result is still available
    // by turning this off or using the B&W/Original views).
    bool keep_source_colors = false;
    // Settings opt-in for the whole true-original feature (Original view,
    // Keep source colors, per-page RGB retention). Off by default so the
    // normal flip path stays exactly the lean grayscale one.
    bool keep_original_image = false;

    // Hints and brush tool.
    std::vector<manga::MangaEngine::Hint> hints;
    int selected_hint = -1;
    int drag_hint = -1;
    float brush_r = 220.0f, brush_g = 90.0f, brush_b = 60.0f;
    float brush_radius = 10.0f;
    bool show_hints = true;
    enum class Tool { Brush, Pan, Picker } tool = Tool::Pan;
    std::vector<std::vector<manga::MangaEngine::Hint>> undo_stack, redo_stack;

    // View.
    int view_mode = 0;  // 0 = Color, 1 = Split, 2 = B&W, 3 = Original
    float split = 0.5f;
    bool divider_dragging = false;
    int last_job_hint_count = -1;   // hint count of the latest posted job
    uint64_t applied_generation = 0;  // generation of the displayed result
    bool apply_requested = false;     // Apply button / Ctrl+E (force job now)
    float zoom = 1.0f, pan_x = 0.0f, pan_y = 0.0f;
    float prev_mx = 0.0f, prev_my = 0.0f;
    bool space_down = false;  // Space held: universal pan modifier
    Rect image_rect{};
    float image_scale = 1.0f;

    // Pre-processing levels (GPU, before pack_input).
    float pre_black = 0.0f, pre_white = 1.0f, pre_gamma = 1.0f;
    float dog_clean = 0.0f;  // DoG lineart clean strength [0,1] (0 = off)
    float paper_clean = 0.0f;  // Sauvola paper flatten [0,1] (0 = off)
    float pastel_revive = 0.0f;  // OkLch pastel revival [0,1] (0 = off, post-only)
    // Post-processing finish (GPU, reapplied on the cached raw output).
    float lab_intensity = 1.0f;
    float ink_strength = 0.0f, color_hold = 0.0f, vibrance = 0.0f;
    float brightness = 0.0f, contrast = 1.0f;  // real post grade (LAB kernel)
    float anime4k_strength = 0.0f;  // Anime4K directional sharpness (0 = off)
    bool upscale2x = false;         // 2x bicubic upscale finish
    float paper_grain = 0.0f, halftone = 0.0f, chromatic_aberration = 0.0f;
    bool grain_on = true, halftone_on = true, ca_on = true;
    int print_order[3] = {0, 1, 2};  // execution order: 0=CA, 1=halftone, 2=grain
    int size_index = 1;  // {384, 576, 768, 1024}
    bool inference_busy = false;
    uint64_t generation = 0;
    uint64_t image_token = 0;  // bumped on every page/image load; identifies
                               // which image the engine cache belongs to
    bool hints_changed = false;   // consumed by the entry point (debounced job)
    bool post_changed = false;    // post-only change (reapply, no forward)
    bool auto_apply = true;       // recolor on every edit vs only on Apply
    bool dirty_unapplied = false; // edits waiting for Apply (auto_apply off)
    bool needs_full = false;      // a pending edit needs a full forward pass
    bool status_is_error = false;
    bool sidecar_dirty = false;
    double inference_ms = 0.0, post_ms = 0.0;

    // Left panel sections (collapsible groups). Persisted in gui.ini so the
    // expanded layout survives restarts; sections_dirty asks the entry point
    // to write the config.
    bool open_tools = true, open_palette = true, open_colorization = true,
         open_presets = true, open_effects = true, open_history = true,
         open_levels = false;
    bool sections_dirty = false;
    float panel_scroll = 0.0f, panel_content_h = 0.0f;

    // Recent files (MRU lists grouped like the History menu). Owned by the
    // entry point for persistence; recents_dirty triggers a config write.
    std::vector<std::string> recent_images, recent_comics, recent_folders;
    bool recents_dirty = false;
    bool history_menu_requested = false;
    bool open_recent_requested = false;
    std::string open_recent_path;
    bool close_requested = false;

    // User interface scale (1.0 = 100%). Scales widgets and text together;
    // persisted in gui.ini from the Settings overlay.
    float ui_scale = 1.0f;

    // Workspace tabs: 0 = Edit, 1 = Batch Process, 2 = Preview, 3 = Export.
    int workspace_tab = 0;
    char batch_out_buf[1024] = "colored";
    bool batch_start_requested = false;
    bool batch_running = false;
    std::string batch_status = "Idle";

    // Models.
    std::vector<std::filesystem::path> models;
    std::vector<std::string> model_labels;
    int model_index = 0;

    // Recent colors (most recent first, max 16; first 8 shown).
    std::vector<std::array<std::uint8_t, 3>> history;

    // Transient event notifications (rendered topmost, auto-dismissed).
    std::vector<Toast> toasts;

    // One-shot requests consumed by the entry point after the draw pass.
    bool open_requested = false, save_requested = false, copy_requested = false;
    bool paste_requested = false;
    // Spread copy size chooser (context menu opened by the entry point).
    bool copy_menu_requested = false;
    bool copy_apply_scale = false;
    int copy_scale_percent = 100;  // 100, 75, 50 or 25

    // Settings overlay (paths/options): weights_buf is the editable text
    // field; engine_loaded/engine_error reflect the current engine state.
    bool show_settings = false;
    bool engine_loaded = false;
    std::string engine_error;
    char weights_buf[1024] = {};
    bool settings_open_requested = false, settings_apply_requested = false,
        settings_browse_requested = false;

    // Comic reader state (archive/folder source, null for single images).
    std::shared_ptr<manga::ComicBook> book;
    int page_index = -1;
    std::vector<PageCacheEntry> page_cache;  // MRU first, max 5
    uint64_t nav_generation = 0;
    int nav_target = -1;  // set by reader controls, consumed by the loop
    bool reading_rtl = false;
    int fit_mode = 0;  // 0 = Fit Page, 1 = Fit Width
    bool spread_view = false;  // two pages side by side (comics)
    bool reload_page = false;  // force navigate_to to reload the current page
    bool page2_full_needed = false;  // model/pre/size changed: page 2 needs a full pass
    int page_index2 = -1;      // second page of the spread (-1 = none)
    uint64_t base_tex2 = 0, result_tex2 = 0, orig_tex2 = 0;
    uint64_t image_token2 = 0;
    int img_w2 = 0, img_h2 = 0;
    manga::MangaEngine::Image original2;
    bool source_has_color2 = false;
    std::shared_ptr<const std::vector<std::uint8_t>> page_bytes2;
    bool original2_decoded = false;
    std::vector<std::uint8_t> gray2;
    std::shared_ptr<const std::vector<std::uint8_t>> gray_snapshot2;
    Rect image_rect2{};
    manga::MangaEngine::Image result2;
    bool has_result2 = false;
    std::vector<manga::MangaEngine::Hint> hints2;
    float page_slider_value = -1.0f;  // drag-persistent page slider (<0 = resync)

    std::string status = "Open an image (Ctrl+O, drag & drop, or Ctrl+V)";
};

// Hint history helpers (implemented in ui_manga.cpp).
void hints_push_undo(UiState& st);
bool hints_undo(UiState& st);
bool hints_redo(UiState& st);

void manga_draw(Arena* frame_arena, UIContext* ctx, UiState& st);