#include "ui_manga.hpp"

#include "core/theme.hpp"
#include "widgets/ui_widgets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

constexpr std::array<std::array<std::uint8_t, 3>, 16> kPresetColors{{
    {255, 224, 196}, {240, 190, 150}, {180, 120, 80}, {30, 30, 35},
    {110, 70, 40},   {230, 200, 120}, {200, 70, 40},  {245, 160, 190},
    {70, 120, 220},  {60, 170, 110},  {120, 80, 50},  {255, 255, 255},
    {150, 150, 155}, {40, 60, 130},   {190, 40, 60},  {130, 150, 80},
}};

constexpr const char* kSizeLabels[4] = {"384", "576", "768", "1024"};

Color rgb_color(float r, float g, float b) {
    const auto clamp8 = [](float v) {
        return static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f));
    };
    return Color{clamp8(r), clamp8(g), clamp8(b), 255};
}

void push_history(UiState& st, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    const std::array<std::uint8_t, 3> color{r, g, b};
    st.history.erase(std::remove(st.history.begin(), st.history.end(), color),
                     st.history.end());
    st.history.insert(st.history.begin(), color);
    if (st.history.size() > 16) st.history.resize(16);
}

void set_brush_color(UiState& st, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    st.brush_r = r;
    st.brush_g = g;
    st.brush_b = b;
    push_history(st, r, g, b);
}

}  // namespace

void hints_push_undo(UiState& st) {
    st.undo_stack.push_back(st.hints);
    if (st.undo_stack.size() > 50) st.undo_stack.erase(st.undo_stack.begin());
    st.redo_stack.clear();
}

bool hints_undo(UiState& st) {
    if (st.undo_stack.empty()) return false;
    st.redo_stack.push_back(st.hints);
    st.hints = st.undo_stack.back();
    st.undo_stack.pop_back();
    st.selected_hint = -1;
    st.drag_hint = -1;
    st.view_mode = 0;
    st.hints_changed = true;
    st.sidecar_dirty = true;
    return true;
}

bool hints_redo(UiState& st) {
    if (st.redo_stack.empty()) return false;
    st.undo_stack.push_back(st.hints);
    st.hints = st.redo_stack.back();
    st.redo_stack.pop_back();
    st.selected_hint = -1;
    st.drag_hint = -1;
    st.view_mode = 0;
    st.hints_changed = true;
    st.sidecar_dirty = true;
    return true;
}

void manga_draw(Arena* frame_arena, UIContext* ctx, UiState& st) {
    const Theme& theme = *ctx->theme;
    const float sw = ctx->screen_w, sh = ctx->screen_h;
    const float header_h = 54.0f, status_h = 28.0f, panel_w = 248.0f;

    // ---- header: title, model combo, settings/copy/save/open ----------------
    ui_rect(frame_arena, ctx, Rect{0, 0, sw, header_h}, theme.bg_header, 0.0f);
    ui_text_bold(frame_arena, ctx, 14.0f, 18.0f, "Manga Colorizer", theme.text, 16.0f);
    if (!st.models.empty()) {
        const char* label_ptrs[64];
        const int count = static_cast<int>(std::min<std::size_t>(st.models.size(), 64));
        for (int i = 0; i < count; ++i) label_ptrs[i] = st.model_labels[i].c_str();
        const int before = st.model_index;
        ui_combo(frame_arena, ctx, Rect{190.0f, 12.0f, 300.0f, 30.0f}, label_ptrs, count,
                 &st.model_index, &theme);
        if (st.model_index != before) st.hints_changed = true;  // hot-swap on worker
    }
    const float btn_w = 86.0f;
    if (ui_button_raw(frame_arena, ctx, Rect{sw - 4 * (btn_w + 10.0f) - 10.0f, 12.0f, btn_w, 30.0f},
                      "Settings", theme.bg_control, theme.radius_sm)) {
        st.settings_open_requested = true;
    }
    if (ui_button_raw(frame_arena, ctx, Rect{sw - 3 * (btn_w + 10.0f) - 10.0f, 12.0f, btn_w, 30.0f},
                      "Copy", theme.bg_control, theme.radius_sm)) {
        st.copy_requested = true;
    }
    if (ui_button_raw(frame_arena, ctx, Rect{sw - 2 * (btn_w + 10.0f) - 10.0f, 12.0f, btn_w, 30.0f},
                      "Save", theme.bg_control, theme.radius_sm)) {
        st.save_requested = true;
    }
    if (ui_button_raw(frame_arena, ctx, Rect{sw - (btn_w + 10.0f) - 10.0f, 12.0f, btn_w, 30.0f},
                      "Open", theme.accent, theme.radius_sm)) {
        st.open_requested = true;
    }

    // ---- left panel: collapsible pipeline strip with soft scroll -----------
    const Rect panel{0, header_h, panel_w, sh - header_h - status_h};
    ui_rect(frame_arena, ctx, panel, theme.bg_panel, 0.0f);
    if (ui_hovered(ctx, panel) && ctx->scroll_delta != 0.0f) {
        const float max_scroll = std::max(0.0f, st.panel_content_h - panel.h);
        st.panel_scroll = std::clamp(st.panel_scroll - ctx->scroll_delta * 40.0f, 0.0f,
                                     max_scroll);
    }
    ui_clip(frame_arena, ctx, panel);
    float y = panel.y + 12.0f - st.panel_scroll;
    const float px = 14.0f;
    const float pw = panel_w - 28.0f;
    const auto section_header = [&](const char* title, bool& open) {
        // The label must live in the frame arena: commands are dispatched
        // after manga_draw returns, so stack buffers would dangle.
        char* label = static_cast<char*>(frame_arena->alloc(64));
        if (label != nullptr) {
            std::snprintf(label, 64, "%s %s", open ? "[-]" : "[+]", title);
        }
        if (ui_button_raw(frame_arena, ctx, Rect{px, y, pw, 26.0f},
                          label != nullptr ? label : title,
                          open ? theme.bg_raised : theme.bg_control, theme.radius_sm)) {
            open = !open;
        }
        y += 34.0f;
    };
    const auto slider_row = [&](const char* label, float& value, float lo, float hi) {
        ui_text(frame_arena, ctx, px, y, label, theme.text_muted, 12.0f);
        y += 18.0f;
        const bool changed = ui_slider(frame_arena, ctx, Rect{px, y, pw, 16.0f}, &value,
                                       lo, hi, &theme);
        y += 26.0f;
        return changed;
    };

    // Section: AI & Hints (first, the primary workflow)
    section_header("AI & Hints", st.open_ai);
    if (st.open_ai) {
        ui_rect(frame_arena, ctx, Rect{px, y, pw, 26.0f},
                rgb_color(st.brush_r, st.brush_g, st.brush_b), theme.radius_sm);
        y += 34.0f;
        struct SliderRow {
            const char* label;
            float* value;
        };
        SliderRow rgb_sliders[3] = {{"R", &st.brush_r}, {"G", &st.brush_g}, {"B", &st.brush_b}};
        for (const SliderRow& row : rgb_sliders) {
            ui_text(frame_arena, ctx, px, y + 2.0f, row.label, theme.text_muted, 12.0f);
            ui_slider(frame_arena, ctx, Rect{px + 22.0f, y, pw - 22.0f, 16.0f}, row.value,
                      0.0f, 255.0f, &theme);
            y += 22.0f;
        }
        y += 6.0f;
        ui_text(frame_arena, ctx, px, y, "Palette", theme.text_muted, 12.0f);
        y += 18.0f;
        {
            const float swatch = 24.0f, gap = 4.0f;
            int col = 0;
            float sx = px;
            for (const auto& c : kPresetColors) {
                if (ui_button_raw(frame_arena, ctx, Rect{sx, y, swatch, swatch}, "",
                                  Color{c[0], c[1], c[2], 255}, theme.radius_sm)) {
                    set_brush_color(st, c[0], c[1], c[2]);
                }
                sx += swatch + gap;
                if (++col == 8) {
                    col = 0;
                    sx = px;
                    y += swatch + gap;
                }
            }
            if (col != 0) y += swatch + gap;
        }
        if (!st.history.empty()) {
            ui_text(frame_arena, ctx, px, y, "Recent", theme.text_muted, 12.0f);
            y += 18.0f;
            const float swatch = 24.0f, gap = 4.0f;
            float sx = px;
            const int shown = static_cast<int>(std::min<std::size_t>(st.history.size(), 8));
            for (int i = 0; i < shown; ++i) {
                const auto& c = st.history[static_cast<std::size_t>(i)];
                if (ui_button_raw(frame_arena, ctx, Rect{sx, y, swatch, swatch}, "",
                                  Color{c[0], c[1], c[2], 255}, theme.radius_sm)) {
                    set_brush_color(st, c[0], c[1], c[2]);
                }
                sx += swatch + gap;
            }
            y += swatch + gap + 4.0f;
        }
        y += 8.0f;
        if (slider_row("Brush radius", st.brush_radius, 2.0f, 40.0f)) {
            // radius only affects future placements (no recolor needed)
        }
        ui_text(frame_arena, ctx, px, y, "Packed size", theme.text_muted, 12.0f);
        y += 18.0f;
        {
            const int before = st.size_index;
            ui_combo(frame_arena, ctx, Rect{px, y, pw, 26.0f}, kSizeLabels, 4, &st.size_index,
                     &theme, ui_hash_str("panel_size"));
            if (st.size_index != before) st.hints_changed = true;
        }
        y += 34.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px, y, pw, 34.0f}, "Apply colors (Ctrl+E)",
                          theme.accent, theme.radius_sm)) {
            st.apply_requested = true;
        }
        y += 42.0f;
        ui_checkbox(frame_arena, ctx, px, y, "Apply automatically when painting",
                    &st.auto_apply, &theme);
        y += 24.0f;
        {
            const float tw = (pw - 16.0f) / 3.0f;
            const struct {
                const char* label;
                UiState::Tool tool;
            } tools[3] = {{"Brush", UiState::Tool::Brush},
                          {"Pan", UiState::Tool::Pan},
                          {"Picker", UiState::Tool::Picker}};
            for (int i = 0; i < 3; ++i) {
                const Color bg = st.tool == tools[i].tool ? theme.accent : theme.bg_control;
                if (ui_button_raw(frame_arena, ctx,
                                  Rect{px + i * (tw + 8.0f), y, tw, 28.0f}, tools[i].label, bg,
                                  theme.radius_sm)) {
                    st.tool = tools[i].tool;
                }
            }
        }
        y += 38.0f;
        ui_checkbox(frame_arena, ctx, px, y, "Show hints", &st.show_hints, &theme);
        y += 22.0f;
        {
            const float tw = (pw - 16.0f) / 3.0f;
            const struct {
                const char* label;
                int mode;
            } views[3] = {{"Color", 0}, {"Split", 1}, {"Original", 2}};
            for (int i = 0; i < 3; ++i) {
                const Color bg = st.view_mode == views[i].mode ? theme.accent : theme.bg_control;
                if (ui_button_raw(frame_arena, ctx,
                                  Rect{px + i * (tw + 8.0f), y, tw, 26.0f}, views[i].label, bg,
                                  theme.radius_sm)) {
                    st.view_mode = views[i].mode;
                }
            }
        }
        y += 34.0f;
        ui_slider(frame_arena, ctx, Rect{px, y, pw, 16.0f}, &st.split, 0.05f, 0.95f, &theme);
        y += 24.0f;
        {
            char* buf = static_cast<char*>(frame_arena->alloc(64));
            if (buf != nullptr) {
                std::snprintf(buf, 64, "Hints: %zu", st.hints.size());
                ui_text(frame_arena, ctx, px, y, buf, theme.text_muted, 12.0f);
            }
        }
        y += 20.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px, y, (pw - 8.0f) / 2.0f, 28.0f}, "Clear",
                          theme.bg_control, theme.radius_sm)) {
            hints_push_undo(st);
            st.hints.clear();
            st.selected_hint = -1;
            st.view_mode = 0;
            st.hints_changed = true;
            st.sidecar_dirty = true;
        }
        if (ui_button_raw(frame_arena, ctx,
                          Rect{px + (pw + 8.0f) / 2.0f, y, (pw - 8.0f) / 2.0f, 28.0f}, "Delete",
                          theme.bg_control, theme.radius_sm)) {
            if (st.selected_hint >= 0 &&
                st.selected_hint < static_cast<int>(st.hints.size())) {
                hints_push_undo(st);
                st.hints.erase(st.hints.begin() + st.selected_hint);
                st.selected_hint = -1;
                st.view_mode = 0;
                st.hints_changed = true;
                st.sidecar_dirty = true;
            }
        }
        y += 36.0f;
    }

    // Section: Preprocess Levels
    section_header("Preprocess Levels", st.open_pre);
    if (st.open_pre) {
        if (slider_row("Black point", st.pre_black, 0.0f, 0.4f)) st.hints_changed = true;
        if (slider_row("White point", st.pre_white, 0.6f, 1.0f)) st.hints_changed = true;
        if (slider_row("Gamma", st.pre_gamma, 0.5f, 2.0f)) st.hints_changed = true;
        ui_text(frame_arena, ctx, px, y, "Cleans aged paper before inference.",
                theme.text_dim, 11.0f);
        y += 20.0f;
    }

    // Section: Ink & Finish (post only, reapplied without a forward pass)
    section_header("Ink & Finish", st.open_finish);
    if (st.open_finish) {
        if (slider_row("LAB intensity", st.lab_intensity, 0.0f, 1.0f)) st.post_changed = true;
        if (slider_row("Ink strength", st.ink_strength, 0.0f, 1.0f)) st.post_changed = true;
        if (slider_row("Color hold", st.color_hold, 0.0f, 1.0f)) st.post_changed = true;
        if (slider_row("Vibrance", st.vibrance, -0.5f, 0.5f)) st.post_changed = true;
        if (slider_row("Anime4K sharpen", st.anime4k_strength, 0.0f, 1.0f))
            st.post_changed = true;
        if (ui_checkbox(frame_arena, ctx, px, y, "2x upscale", &st.upscale2x, &theme))
            st.post_changed = true;
        y += 24.0f;
        ui_text(frame_arena, ctx, px, y, "Post only - no inference re-run.",
                theme.text_dim, 11.0f);
        y += 20.0f;
    }
    st.panel_content_h =
        (y - (panel.y + 12.0f)) + st.panel_scroll;
    ui_clip(frame_arena, ctx, Rect{0, 0, sw, sh});  // reset clip

    // ---- canvas -------------------------------------------------------------
    const Rect canvas{panel_w, header_h, sw - panel_w, sh - header_h - status_h};
    ui_rect(frame_arena, ctx, canvas, theme.bg_window, 0.0f);
    st.image_rect = Rect{};
    st.image_scale = 1.0f;
    if (st.img_w <= 0 || st.img_h <= 0) {
        ui_text_center(frame_arena, ctx, canvas,
                       "Drop an image, press Ctrl+O, or paste (Ctrl+V)",
                       theme.text_muted, 15.0f);
    } else {
        const float avail_w = std::max(10.0f, canvas.w - 32.0f);
        const float avail_h = std::max(10.0f, canvas.h - 32.0f);
        const float fit = st.fit_mode == 1
                              ? avail_w / st.img_w
                              : std::min(avail_w / st.img_w, avail_h / st.img_h);
        const float scale = fit * st.zoom;
        const float iw = st.img_w * scale, ih = st.img_h * scale;
        const float cx = canvas.x + canvas.w * 0.5f + st.pan_x;
        const float cy = canvas.y + canvas.h * 0.5f + st.pan_y;
        const Rect rect{cx - iw * 0.5f, cy - ih * 0.5f, iw, ih};
        st.image_rect = rect;
        st.image_scale = scale;

        const bool hovered = ui_hovered(ctx, rect);
        const bool canvas_hovered = hovered && ctx->mouse_x >= panel_w &&
                                    ctx->mouse_y >= header_h;
        const auto to_image = [&](float sx, float sy, int& ix, int& iy) {
            ix = static_cast<int>((sx - rect.x) / scale);
            iy = static_cast<int>((sy - rect.y) / scale);
        };
        const auto pick_color_at = [&](int ix, int iy) {
            ix = std::clamp(ix, 0, st.img_w - 1);
            iy = std::clamp(iy, 0, st.img_h - 1);
            if (st.has_result && !st.result.rgba.empty() && st.result.w > 0 &&
                st.result.h > 0) {
                const int rx = std::clamp(ix * st.result.w / st.img_w, 0,
                                          st.result.w - 1);
                const int ry = std::clamp(iy * st.result.h / st.img_h, 0,
                                          st.result.h - 1);
                const std::size_t o =
                    (static_cast<std::size_t>(ry) * st.result.w + rx) * 4;
                set_brush_color(st, st.result.rgba[o + 0], st.result.rgba[o + 1],
                                st.result.rgba[o + 2]);
            } else {
                const std::uint8_t g =
                    st.gray[static_cast<std::size_t>(iy) * st.img_w + ix];
                set_brush_color(st, g, g, g);
            }
        };

        // Zoom (wheel, cursor-anchored, over the canvas only).
        if (canvas_hovered && ctx->scroll_delta != 0.0f) {
            const float relx = (ctx->mouse_x - rect.x) / rect.w;
            const float rely = (ctx->mouse_y - rect.y) / rect.h;
            const float factor = ctx->scroll_delta > 0.0f ? 1.12f : (1.0f / 1.12f);
            st.zoom = std::clamp(st.zoom * factor, 0.15f, 10.0f);
            const float new_scale = fit * st.zoom;
            const float new_w = st.img_w * new_scale, new_h = st.img_h * new_scale;
            st.pan_x = (ctx->mouse_x - relx * new_w) - (canvas.x + canvas.w * 0.5f - new_w * 0.5f);
            st.pan_y = (ctx->mouse_y - rely * new_h) - (canvas.y + canvas.h * 0.5f - new_h * 0.5f);
        }

        // Pan: middle-drag, Space+drag (any tool), or left-drag with Pan tool.
        const float mdx = ctx->mouse_x - st.prev_mx;
        const float mdy = ctx->mouse_y - st.prev_my;
        const bool panning = ctx->mouse_middle_down ||
                             ((st.space_down || st.tool == UiState::Tool::Pan) &&
                              ctx->mouse_left_down);
        if (panning && (mdx != 0.0f || mdy != 0.0f)) {
            st.pan_x += mdx;
            st.pan_y += mdy;
        }

        // Divider knob: a centered grip with priority over brush/picker.
        const float divider_x = rect.x + rect.w * st.split;
        const float divider_cy = rect.y + rect.h * 0.5f;
        const bool on_knob = st.view_mode == 1 && st.has_result && canvas_hovered &&
                             std::abs(ctx->mouse_x - divider_x) <= 12.0f &&
                             std::abs(ctx->mouse_y - divider_cy) <= 34.0f;
        if (on_knob && ctx->mouse_left_clicked) st.divider_dragging = true;
        if (st.divider_dragging) {
            if (ctx->mouse_left_down) {
                st.split = std::clamp((ctx->mouse_x - rect.x) / rect.w, 0.05f, 0.95f);
            }
            if (ctx->mouse_left_released) st.divider_dragging = false;
        }
        const bool divider_active = st.divider_dragging;

        // Hint placement / drag / picker (suppressed while the knob drags).
        if (canvas_hovered && ctx->mouse_left_clicked && !panning && !divider_active) {
            int ix = 0, iy = 0;
            to_image(ctx->mouse_x, ctx->mouse_y, ix, iy);
            if (st.tool == UiState::Tool::Picker) {
                pick_color_at(ix, iy);
            } else if (st.tool == UiState::Tool::Brush && ix >= 0 && iy >= 0 &&
                       ix < st.img_w && iy < st.img_h) {
                int best = -1;
                float best_d = 1e30f;
                for (std::size_t i = 0; i < st.hints.size(); ++i) {
                    const float hx = rect.x + (st.hints[i].x + 0.5f) * scale;
                    const float hy = rect.y + (st.hints[i].y + 0.5f) * scale;
                    const float d = std::hypot(ctx->mouse_x - hx, ctx->mouse_y - hy);
                    if (d < best_d) {
                        best_d = d;
                        best = static_cast<int>(i);
                    }
                }
                const float thresh =
                    std::max(12.0f, st.brush_radius * scale);
                if (best >= 0 && best_d <= thresh) {
                    hints_push_undo(st);
                    st.selected_hint = best;
                    st.drag_hint = best;
                } else {
                    hints_push_undo(st);
                    manga::MangaEngine::Hint hint;
                    hint.x = ix;
                    hint.y = iy;
                    hint.r = static_cast<std::uint8_t>(std::clamp(st.brush_r, 0.0f, 255.0f));
                    hint.g = static_cast<std::uint8_t>(std::clamp(st.brush_g, 0.0f, 255.0f));
                    hint.b = static_cast<std::uint8_t>(std::clamp(st.brush_b, 0.0f, 255.0f));
                    hint.radius = static_cast<int>(std::lround(st.brush_radius));
                    st.hints.push_back(hint);
                    st.selected_hint = static_cast<int>(st.hints.size()) - 1;
                    st.drag_hint = st.selected_hint;
                    push_history(st, hint.r, hint.g, hint.b);
                    st.view_mode = 0;  // full-color view: see the effect now
                    st.hints_changed = true;
                    st.sidecar_dirty = true;
                }
            }
        }
        if (st.drag_hint >= 0 && ctx->mouse_left_down && !divider_active) {
            int ix = 0, iy = 0;
            to_image(ctx->mouse_x, ctx->mouse_y, ix, iy);
            manga::MangaEngine::Hint& hint =
                st.hints[static_cast<std::size_t>(st.drag_hint)];
            ix = std::clamp(ix, 0, st.img_w - 1);
            iy = std::clamp(iy, 0, st.img_h - 1);
            if (hint.x != ix || hint.y != iy) {
                hint.x = ix;
                hint.y = iy;
                st.view_mode = 0;
                st.hints_changed = true;
                st.sidecar_dirty = true;
            }
        }
        if (ctx->mouse_left_released) st.drag_hint = -1;
        if (canvas_hovered && ctx->mouse_right_clicked) {
            int ix = 0, iy = 0;
            to_image(ctx->mouse_x, ctx->mouse_y, ix, iy);
            pick_color_at(ix, iy);  // right-click always eyedrops
        }

        // Draw image(s) (after pan/zoom adjustments above, recompute rect).
        {
            const float iw2 = st.img_w * fit * st.zoom, ih2 = st.img_h * fit * st.zoom;
            const Rect final_rect{canvas.x + canvas.w * 0.5f + st.pan_x - iw2 * 0.5f,
                                  canvas.y + canvas.h * 0.5f + st.pan_y - ih2 * 0.5f, iw2, ih2};
            st.image_rect = final_rect;
            st.image_scale = fit * st.zoom;
            const Color white{255, 255, 255, 255};
            ui_image(frame_arena, ctx, final_rect, st.base_tex, white);
            if (st.view_mode == 1 && st.has_result && st.result_tex != 0) {
                ui_image_uv(frame_arena, ctx,
                            Rect{final_rect.x, final_rect.y, final_rect.w * st.split,
                                 final_rect.h},
                            st.result_tex, Rect{0, 0, st.split, 1}, white);
                const float divx = final_rect.x + final_rect.w * st.split;
                ui_rect(frame_arena, ctx,
                        Rect{divx - 1.0f, final_rect.y, 2.0f, final_rect.h}, theme.accent,
                        0.0f);
                // Knob grip at the divider midpoint (the hit zone above).
                const float knob_cy = final_rect.y + final_rect.h * 0.5f;
                const Rect knob{divx - 7.0f, knob_cy - 22.0f, 14.0f, 44.0f};
                const bool knob_hot = st.divider_dragging ||
                                      (std::abs(ctx->mouse_x - divx) <= 12.0f &&
                                       std::abs(ctx->mouse_y - knob_cy) <= 34.0f);
                ui_rect(frame_arena, ctx, knob,
                        knob_hot ? theme.accent : theme.bg_raised, 7.0f);
                ui_rect_border(frame_arena, ctx, knob, theme.accent, 7.0f, 1.5f);
                ui_rect(frame_arena, ctx,
                        Rect{divx - 1.0f, knob_cy - 8.0f, 2.0f, 16.0f}, theme.text, 1.0f);
            } else if (st.view_mode == 0 && st.has_result && st.result_tex != 0) {
                ui_image(frame_arena, ctx, final_rect, st.result_tex, white);
            }
            ui_rect_border(frame_arena, ctx, final_rect, theme.border_strong, 0.0f, 1.0f);
            if (st.show_hints) {
                for (std::size_t i = 0; i < st.hints.size(); ++i) {
                    const auto& hint = st.hints[i];
                    const float sc = st.image_scale;
                    const float sx = final_rect.x + (hint.x + 0.5f) * sc;
                    const float sy = final_rect.y + (hint.y + 0.5f) * sc;
                    float d = std::max(12.0f, hint.radius * 2.0f * sc);
                    const Rect dot{sx - d * 0.5f, sy - d * 0.5f, d, d};
                    ui_rect(frame_arena, ctx, dot,
                            Color{hint.r, hint.g, hint.b, 235}, d * 0.5f);
                    // Always bordered so dots read over any artwork; accent
                    // while selected or while a recolor is pending.
                    const bool selected = static_cast<int>(i) == st.selected_hint;
                    const Color border =
                        (selected || st.inference_busy) ? theme.accent : theme.text;
                    ui_rect_border(frame_arena, ctx, dot, border, d * 0.5f,
                                   selected ? 2.5f : 1.5f);
                    // Double ring (white outer + black inner) + influence halo
                    // on the selected hint.
                    const Rect halo{sx - d * 0.5f - 3.0f, sy - d * 0.5f - 3.0f, d + 6.0f,
                                    d + 6.0f};
                    ui_rect_border(frame_arena, ctx, halo, Color{255, 255, 255, 255},
                                   (d + 6.0f) * 0.5f, 1.5f);
                    if (selected) {
                        const float hd = std::max(12.0f, hint.radius * 2.0f * sc);
                        ui_rect_border(frame_arena, ctx,
                                       Rect{sx - hd * 0.5f, sy - hd * 0.5f, hd, hd},
                                       theme.text_muted, hd * 0.5f, 1.0f);
                    }
                }
            }
        }
    }
    st.prev_mx = ctx->mouse_x;
    st.prev_my = ctx->mouse_y;

    // Brush cursor preview (ring sized by the brush radius) over the canvas.
    if (st.img_w > 0 && st.tool == UiState::Tool::Brush && st.show_hints &&
        ui_hovered(ctx, st.image_rect) && ctx->mouse_x >= panel_w &&
        ctx->mouse_y >= header_h) {
        const float d = std::max(12.0f, st.brush_radius * 2.0f * st.image_scale);
        ui_rect_border(frame_arena, ctx,
                       Rect{ctx->mouse_x - d * 0.5f, ctx->mouse_y - d * 0.5f, d, d},
                       theme.accent, d * 0.5f, 1.5f);
    }
    // Pending-changes badge over the canvas (dirty = generation not applied).
    if (st.img_w > 0 && (st.generation != st.applied_generation || st.dirty_unapplied)) {
        const char* badge = st.inference_busy ? "Colorizing..."
                                              : "Unapplied changes - press Apply (Ctrl+E)";
        const float bw = 320.0f;
        const Rect badge_rect{canvas.x + (canvas.w - bw) * 0.5f, canvas.y + 10.0f, bw, 26.0f};
        ui_rect(frame_arena, ctx, badge_rect, theme.accent, theme.radius_md);
        ui_text_center(frame_arena, ctx, badge_rect, badge, theme.on_accent, 13.0f);
    }

    // ---- status bar (live metrics) -------------------------------------------
    ui_rect(frame_arena, ctx, Rect{0, sh - status_h, sw, status_h}, theme.bg_header, 0.0f);
    ui_text(frame_arena, ctx, 12.0f, sh - status_h + 7.0f, st.status.c_str(),
            st.status_is_error ? theme.danger : theme.text_muted, 13.0f);
    // Reader navigation (comic book sources only): |< < [page slider] > >|
    // plus RTL toggle and Fit Page/Width cycle.
    if (st.book && st.book->page_count() > 0) {
        const int total = static_cast<int>(st.book->page_count());
        const float bw = 34.0f, gap = 6.0f, bh = status_h - 6.0f;
        const float by = sh - status_h + 3.0f;
        float cx = sw * 0.5f - 285.0f;
        const auto nav_button = [&](const char* label, int target) {
            if (ui_button_raw(frame_arena, ctx, Rect{cx, by, bw, bh}, label,
                              theme.bg_control, theme.radius_sm)) {
                st.nav_target = target;
            }
            cx += bw + gap;
        };
        nav_button("|<", 0);
        nav_button("<", st.page_index + (st.reading_rtl ? 1 : -1));
        char* page_label = static_cast<char*>(frame_arena->alloc(64));
        if (page_label != nullptr) {
            std::snprintf(page_label, 64, "%d / %d", st.page_index + 1, total);
            ui_text(frame_arena, ctx, cx, by + 5.0f, page_label, theme.text_muted, 13.0f);
        }
        cx += 86.0f;
        {
            float pf = static_cast<float>(st.page_index + 1);
            if (ui_slider(frame_arena, ctx, Rect{cx, by + 3.0f, 150.0f, 16.0f}, &pf, 1.0f,
                          static_cast<float>(total), &theme,
                          ui_hash_str("page_slider")) &&
                !ctx->mouse_left_down) {
                st.nav_target = static_cast<int>(std::lround(pf)) - 1;
            }
            cx += 150.0f + gap;
        }
        nav_button(">", st.page_index + (st.reading_rtl ? -1 : 1));
        nav_button(">|", total - 1);
        if (ui_button_raw(frame_arena, ctx, Rect{cx, by, 52.0f, bh},
                          st.reading_rtl ? "RTL" : "LTR",
                          st.reading_rtl ? theme.accent : theme.bg_control,
                          theme.radius_sm)) {
            st.reading_rtl = !st.reading_rtl;
        }
        cx += 52.0f + gap;
        if (ui_button_raw(frame_arena, ctx, Rect{cx, by, 86.0f, bh},
                          st.fit_mode == 1 ? "Fit Width" : "Fit Page",
                          theme.bg_control, theme.radius_sm)) {
            st.fit_mode = st.fit_mode == 0 ? 1 : 0;
            st.zoom = 1.0f;
            st.pan_x = st.pan_y = 0.0f;
        }
    }
    {
        char* metrics = static_cast<char*>(frame_arena->alloc(256));
        const char* model_name = "-";
        if (!st.models.empty() && st.model_index >= 0 &&
            st.model_index < static_cast<int>(st.model_labels.size())) {
            model_name = st.model_labels[static_cast<std::size_t>(st.model_index)].c_str();
        }
        if (metrics != nullptr) {
            std::snprintf(metrics, 256, "%dx%d | zoom %.0f%% | infer %.0f ms | post %.1f ms | %s",
                          st.img_w, st.img_h, st.zoom * 100.0f, st.inference_ms, st.post_ms,
                          model_name);
            ui_text_right(frame_arena, ctx, Rect{sw - 360.0f, sh - status_h + 7.0f, 348.0f, 16.0f},
                          ui_text_ellipsized(frame_arena, metrics, 13.0f, 0, 340.0f),
                          theme.text_muted, 13.0f);
        }
    }
    // (busy state is shown by the canvas badge above, not duplicated here)

    // ---- settings overlay (paths/options) -----------------------------------
    if (st.show_settings) {
        ui_rect(frame_arena, ctx, Rect{0, 0, sw, sh}, Color{0, 0, 0, 170}, 0.0f);
        const float pw2 = std::min(560.0f, sw - 32.0f);
        const float ph2 = std::min(340.0f, sh - 32.0f);
        const Rect panel_rect{(sw - pw2) * 0.5f, (sh - ph2) * 0.5f, pw2, ph2};
        ui_panel(frame_arena, ctx, panel_rect, theme.bg_panel, theme.border_strong,
                 theme.radius_lg);
        float y = panel_rect.y + 18.0f;
        const float px = panel_rect.x + 18.0f;
        const float pw = panel_rect.w - 36.0f;
        ui_text_bold(frame_arena, ctx, px, y, "Settings", theme.text, 16.0f);
        y += 30.0f;
        ui_text(frame_arena, ctx, px, y, "Weights file (.bin)", theme.text_muted, 12.0f);
        y += 18.0f;
        const float browse_w = 92.0f;
        const UITextEditResult edit = ui_text_edit(
            frame_arena, ctx, Rect{px, y, pw - browse_w - 8.0f, 28.0f}, st.weights_buf,
            sizeof(st.weights_buf), &theme, "weights/weights_fp16.bin");
        if (edit == UITextEditResult::Submitted) st.settings_apply_requested = true;
        if (ui_button_raw(frame_arena, ctx,
                          Rect{px + pw - browse_w, y, browse_w, 28.0f}, "Browse...",
                          theme.bg_control, theme.radius_sm)) {
            st.settings_browse_requested = true;
        }
        y += 40.0f;
        ui_text(frame_arena, ctx, px, y, "Packed size", theme.text_muted, 12.0f);
        {
            const int before = st.size_index;
            ui_combo(frame_arena, ctx, Rect{px, y + 16.0f, pw, 26.0f}, kSizeLabels, 4,
                     &st.size_index, &theme, ui_hash_str("settings_size"));
            if (st.size_index != before) st.hints_changed = true;
        }
        y += 56.0f;
        ui_text(frame_arena, ctx, px, y, "LAB intensity", theme.text_muted, 12.0f);
        y += 18.0f;
        if (ui_slider(frame_arena, ctx, Rect{px, y, pw, 16.0f}, &st.lab_intensity, 0.0f,
                      1.0f, &theme, ui_hash_str("settings_lab"))) {
            st.post_changed = true;
        }
        y += 30.0f;
        if (!st.engine_error.empty()) {
            ui_text(frame_arena, ctx, px, y,
                    ui_text_ellipsized(frame_arena, st.engine_error.c_str(), 12.0f, 0, pw),
                    theme.danger, 12.0f);
            y += 18.0f;
        }
        ui_text(frame_arena, ctx, px, y,
                "Any weights/*.bin style can be selected; the cuDNN cache is reused.",
                theme.text_dim, 12.0f);
        const float btn_y = panel_rect.y + panel_rect.h - 44.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px + pw - 190.0f, btn_y, 90.0f, 30.0f},
                          "Close", theme.bg_control, theme.radius_sm)) {
            st.show_settings = false;
        }
        if (ui_button_raw(frame_arena, ctx, Rect{px + pw - 90.0f, btn_y, 90.0f, 30.0f},
                          "Apply", theme.accent, theme.radius_sm)) {
            st.settings_apply_requested = true;
        }
    }
}