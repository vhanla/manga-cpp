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

// One cached colorized page (LRU, max 5) keyed by page + the exact
// parameter/hint snapshot that produced it.
struct PageCacheEntry {
    int page = -1;
    int size_index = 1;
    float pre_black = 0.0f, pre_white = 1.0f, pre_gamma = 1.0f;
    float lab_intensity = 1.0f, ink_strength = 0.0f, color_hold = 0.0f,
        vibrance = 0.0f;
    float anime4k_strength = 0.0f;
    int upscale_factor = 1;
    std::vector<manga::MangaEngine::Hint> hints;
    manga::MangaEngine::Image image;
};

struct UiState {
    // Current page (grayscale source held on the CPU).
    std::vector<std::uint8_t> gray;
    int img_w = 0, img_h = 0;
    std::filesystem::path current_path;
    uint64_t base_tex = 0, result_tex = 0;
    manga::MangaEngine::Image result;
    bool has_result = false;

    // Hints and brush tool.
    std::vector<manga::MangaEngine::Hint> hints;
    int selected_hint = -1;
    int drag_hint = -1;
    float brush_r = 220.0f, brush_g = 90.0f, brush_b = 60.0f;
    float brush_radius = 10.0f;
    bool show_hints = true;
    enum class Tool { Brush, Pan, Picker } tool = Tool::Brush;
    std::vector<std::vector<manga::MangaEngine::Hint>> undo_stack, redo_stack;

    // View.
    int view_mode = 0;  // 0 = Color, 1 = Split, 2 = Original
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
    // Post-processing finish (GPU, reapplied on the cached raw output).
    float lab_intensity = 1.0f;
    float ink_strength = 0.0f, color_hold = 0.0f, vibrance = 0.0f;
    float anime4k_strength = 0.0f;  // Anime4K directional sharpen (0 = off)
    bool upscale2x = false;         // 2x bicubic upscale finish
    int size_index = 1;  // {384, 576, 768, 1024}
    bool inference_busy = false;
    uint64_t generation = 0;
    bool hints_changed = false;   // consumed by the entry point (debounced job)
    bool post_changed = false;    // post-only change (reapply, no forward)
    bool auto_apply = true;       // recolor on every edit vs only on Apply
    bool dirty_unapplied = false; // edits waiting for Apply (auto_apply off)
    bool needs_full = false;      // a pending edit needs a full forward pass
    bool status_is_error = false;
    bool sidecar_dirty = false;
    double inference_ms = 0.0, post_ms = 0.0;

    // Left panel sections (collapsible pipeline strip).
    bool open_pre = true, open_ai = true, open_finish = true;
    float panel_scroll = 0.0f, panel_content_h = 0.0f;

    // Models.
    std::vector<std::filesystem::path> models;
    std::vector<std::string> model_labels;
    int model_index = 0;

    // Recent colors (most recent first, max 16; first 8 shown).
    std::vector<std::array<std::uint8_t, 3>> history;

    // One-shot requests consumed by the entry point after the draw pass.
    bool open_requested = false, save_requested = false, copy_requested = false;
    bool paste_requested = false;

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

    std::string status = "Open an image (Ctrl+O, drag & drop, or Ctrl+V)";
};

// Hint history helpers (implemented in ui_manga.cpp).
void hints_push_undo(UiState& st);
bool hints_undo(UiState& st);
bool hints_redo(UiState& st);

void manga_draw(Arena* frame_arena, UIContext* ctx, UiState& st);