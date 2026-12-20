#include "ui_manga.hpp"

#ifndef MANGA_COLORIZER_VERSION
#define MANGA_COLORIZER_VERSION "dev"
#endif

#include "core/font.hpp"
#include "core/theme.hpp"
#include "widgets/ui_widgets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

// Icon codepoints baked in the vendored font atlas.
constexpr uint32_t ICON_SPARKLES = 0xE002;
constexpr uint32_t ICON_PANELS = 0xE004;
constexpr uint32_t ICON_SAVE = 0xE006;
constexpr uint32_t ICON_COPY = 0xE007;
constexpr uint32_t ICON_PLAY = 0xE008;
constexpr uint32_t ICON_TRASH = 0xE009;
constexpr uint32_t ICON_CHEVRON = 0xE00A;
constexpr uint32_t ICON_SETTINGS = 0xE00C;
constexpr uint32_t ICON_PLUS = 0xE00E;
constexpr uint32_t ICON_X = 0xE00F;
constexpr uint32_t ICON_MINUS = 0xE010;
constexpr uint32_t ICON_UNDO = 0xE013;
constexpr uint32_t ICON_REDO = 0xE014;
constexpr uint32_t ICON_FOLDER = 0xE015;
constexpr uint32_t ICON_CHECK = 0xE017;
constexpr uint32_t ICON_INFO = 0xE00D;
constexpr uint32_t ICON_IMAGE = 0xE018;
constexpr uint32_t ICON_LOGO = 0xE01F;
constexpr uint32_t ICON_DOWNLOAD = 0xE01C;

constexpr const char* kSizeLabels[4] = {"384", "576", "768", "1024"};

constexpr std::uint8_t kClassicComic[8][3] = {
    {48, 48, 58},   {232, 196, 130}, {198, 74, 58},  {90, 62, 46},
    {228, 218, 198}, {240, 200, 64},  {62, 112, 172}, {178, 148, 118},
};
constexpr std::uint8_t kSkinTones[6][3] = {
    {250, 222, 192}, {240, 196, 160}, {226, 170, 132},
    {202, 142, 102}, {160, 106, 72},  {110, 72, 48},
};
constexpr std::uint8_t kBackgrounds[6][3] = {
    {28, 32, 42},   {48, 58, 74},   {74, 88, 98},
    {120, 132, 122}, {182, 172, 150}, {232, 226, 212},
};
constexpr std::uint8_t kHair[6][3] = {
    {26, 23, 21},  {62, 42, 27},   {112, 72, 36},
    {172, 112, 52}, {204, 164, 104}, {122, 122, 134},
};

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

void hsv_to_rgb(float h, float s, float v, std::uint8_t& r, std::uint8_t& g,
                std::uint8_t& b) {
    h = h - std::floor(h);
    const float i = std::floor(h * 6.0f);
    const float f = h * 6.0f - i;
    const float p = v * (1.0f - s);
    const float q = v * (1.0f - f * s);
    const float t = v * (1.0f - (1.0f - f) * s);
    float rr = 0.0f, gg = 0.0f, bb = 0.0f;
    switch (static_cast<int>(i) % 6) {
        case 0: rr = v; gg = t; bb = p; break;
        case 1: rr = q; gg = v; bb = p; break;
        case 2: rr = p; gg = v; bb = t; break;
        case 3: rr = p; gg = q; bb = v; break;
        case 4: rr = t; gg = p; bb = v; break;
        default: rr = v; gg = p; bb = q; break;
    }
    r = static_cast<std::uint8_t>(std::clamp(rr * 255.0f, 0.0f, 255.0f));
    g = static_cast<std::uint8_t>(std::clamp(gg * 255.0f, 0.0f, 255.0f));
    b = static_cast<std::uint8_t>(std::clamp(bb * 255.0f, 0.0f, 255.0f));
}

uint64_t rect_seed(float x, float y, uint64_t salt = 0) {
    return (static_cast<uint64_t>(std::llround(x * 10.0f)) << 32) ^
           static_cast<uint64_t>(std::llround(y * 10.0f)) ^
           (salt * 0x9E3779B97F4A7C15ULL);
}

uint64_t widget_id(UIContext* ctx, const char* tag, const Rect& r,
                   uint64_t salt = 0) {
    if (tag != nullptr && *tag != '\0') {
        return ui_get_id(ctx, tag, rect_seed(r.x, r.y, salt));
    }
    return ui_get_id(ctx, nullptr, rect_seed(r.x, r.y, salt));
}

bool point_in(const Rect& r, float x, float y) {
    return x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h;
}

// Generic text button (used by tabs, tool buttons, segmented controls).
bool text_btn(Arena* a, UIContext* ctx, const Theme& t, const Rect& r,
              const char* label, bool active, bool accent_fill = false,
              float font = 10.8f) {
    const uint64_t id = widget_id(ctx, label, r, active ? 3 : 0);
    const UIInteraction in = ui_process_interaction(ctx, id, r);
    Color bg = (active || accent_fill) ? t.accent : t.bg_control;
    if (in.hovered || in.pressed) bg = ui_hover_color(bg, in.hovered, in.pressed);
    ui_rect(a, ctx, r, bg, t.radius_sm);
    if (!active && !accent_fill) {
        ui_rect_border(a, ctx, r, t.border, t.radius_sm, 1.0f);
    }
    const Color fg = (active || accent_fill)
                         ? t.on_accent
                         : (in.hovered ? t.text : color_mix(t.text_muted, t.text, 0.5f));
    ui_text_center(a, ctx, r, label, fg, font, 0);
    return in.clicked;
}

// Compact icon button with an optional active state (toolbar / tools row).
bool icon_btn(Arena* a, UIContext* ctx, const Theme& t, const Rect& r,
              uint32_t icon, bool active = false, float icon_size = 13.0f) {
    const uint64_t id = widget_id(ctx, nullptr, r, icon);
    const UIInteraction in = ui_process_interaction(ctx, id, r);
    Color bg{0, 0, 0, 0};
    if (active) bg = t.bg_control;
    if (in.hovered || in.pressed) {
        bg = active ? t.bg_control_hover : color_alpha(t.bg_control_hover, 0xcc);
    }
    if (bg.a > 0) ui_rect(a, ctx, r, bg, t.radius_sm);
    if (active) ui_rect_border(a, ctx, r, t.accent, t.radius_sm, 1.0f);
    const Color fg = active ? t.text : (in.hovered ? t.text : t.text_muted);
    ui_icon_center(a, ctx, r, icon, active ? t.accent : fg, icon_size);
    return in.clicked;
}

// Compact checkbox without a label (caller draws the label itself).
bool check_box(Arena* a, UIContext* ctx, const Theme& t, float x, float y,
               bool* value) {
    const Rect r{x, y, 13.0f, 13.0f};
    const uint64_t id = ui_get_id_rect(ctx, r);
    const UIInteraction in = ui_process_interaction(ctx, id, r);
    if (in.clicked && value != nullptr) *value = !*value;
    const bool on = value != nullptr && *value;
    ui_rect(a, ctx, r, on ? t.accent : t.bg_app, 3.0f);
    ui_rect_border(a, ctx, r, on ? t.accent : (in.hovered ? t.border_strong : t.border),
                   3.0f, 1.0f);
    if (on) ui_icon_center(a, ctx, r, ICON_CHECK, t.on_accent, 9.5f);
    return in.clicked;
}

// Header action button with icon + label.
bool header_btn(Arena* a, UIContext* ctx, const Theme& t, const Rect& r,
                uint32_t icon, const char* label, bool accent) {
    const uint64_t id = widget_id(ctx, label, r);
    const UIInteraction in = ui_process_interaction(ctx, id, r);
    Color bg = accent ? t.accent : t.bg_control;
    if (accent) {
        bg = in.pressed ? t.accent_pressed : (in.hovered ? t.accent_hover : t.accent);
    } else {
        bg = ui_hover_color(t.bg_control, in.hovered, in.pressed);
    }
    ui_rect(a, ctx, r, bg, 6.0f);
    if (!accent) ui_rect_border(a, ctx, r, t.border, 6.0f, 1.0f);
    const Color fg =
        accent ? t.on_accent : (in.hovered ? t.text : color_mix(t.text_muted, t.text, 0.45f));
    const float ts = 10.8f;
    const float isz = 12.0f;
    const float iw = icon != 0 ? isz : 0.0f;
    const float gap = (icon != 0 && label != nullptr && *label != '\0') ? 4.0f : 0.0f;
    const float tw = (label != nullptr && *label != '\0') ? text_width(label, ts, 0) : 0.0f;
    float x = r.x + (r.w - (iw + gap + tw)) * 0.5f;
    if (icon != 0) {
        ui_icon(a, ctx, x, r.y + (r.h - isz) * 0.5f, icon, fg, isz);
        x += iw + gap;
    }
    if (label != nullptr && *label != '\0') {
        ui_text(a, ctx, x, r.y + (r.h - font_line_height(ts)) * 0.5f - 0.4f, label, fg, ts);
    }
    return in.clicked;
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
    const float header_h = 40.0f, status_h = 22.0f;

    // Dismiss an open combo/menu popup on Escape or on a click outside it. The
    // outside click is consumed here so it never leaks to widgets or canvas
    // gestures underneath the overlay (z-order safety).
    if (ctx->active_popup_id != 0) {
        if (ctx->input.key_escape > 0) {
            ctx->active_popup_id = 0;
            ctx->active_popup_rect = Rect{};
            ctx->input.key_escape = 0;
        } else if (ctx->mouse_left_clicked &&
                   !point_in(ctx->active_popup_rect, ctx->mouse_x, ctx->mouse_y)) {
            ctx->active_popup_id = 0;
            ctx->active_popup_rect = Rect{};
            ctx->mouse_left_clicked = false;
            ctx->mouse_left_released = false;
        }
    }
    Rect history_btn_rect{};
    const bool show_sidebar = st.workspace_tab != 2;  // Preview hides the sidebar
    const float panel_w = show_sidebar ? 224.0f : 0.0f;

    // ---- header -------------------------------------------------------------
    ui_rect(frame_arena, ctx, Rect{0, 0, sw, header_h}, theme.bg_header, 0.0f);
    ui_rect(frame_arena, ctx, Rect{0, header_h - 1.0f, sw, 1.0f}, theme.border, 0.0f);

    // Responsive header: when the logical width shrinks (small window or
    // high UI scale) action buttons collapse to icons and tabs tighten.
    const bool compact_header = sw < 1080.0f;
    const char* tabs[4] = {"Edit", "Batch Process", "Preview", "Export"};
    float tab_w[4];
    float tabs_total = 0.0f;
    for (int i = 0; i < 4; ++i) {
        tab_w[i] = text_width(tabs[i], 11.0f, 0) + (compact_header ? 14.0f : 20.0f);
        tabs_total += tab_w[i] + (i > 0 ? 4.0f : 0.0f);
    }
    const float tabs_start = sw * 0.5f - tabs_total * 0.5f;

    // Brand mark + title + active model name.
    ui_icon_gradient(frame_arena, ctx, 12.0f, 10.0f, ICON_LOGO,
                     Color{0x4f, 0x9c, 0xf5, 255}, Color{0xf0, 0x9a, 0x4a, 255}, 20.0f);
    ui_text_bold(frame_arena, ctx, 38.0f, 12.0f, "Manga Colorizer", theme.text, 14.0f);
    {
        const char* model_name = "";
        if (!st.models.empty() && st.model_index >= 0 &&
            st.model_index < static_cast<int>(st.model_labels.size())) {
            model_name = st.model_labels[static_cast<std::size_t>(st.model_index)].c_str();
        }
        const float title_right = 38.0f + text_width("Manga Colorizer", 14.0f, 1) + 10.0f;
        const float max_w = tabs_start - title_right - 8.0f;
        if (max_w > 24.0f) {
            const char* shown = ui_text_ellipsized(frame_arena, model_name, 10.2f, 0, max_w);
            ui_text(frame_arena, ctx, title_right, 14.0f, shown, theme.text_dim, 10.2f);
        }
    }

    // Center workspace tabs.
    {
        float tx = tabs_start;
        for (int i = 0; i < 4; ++i) {
            const Rect tr{tx, 9.0f, tab_w[i], 23.0f};
            const bool active = st.workspace_tab == i;
            const uint64_t id = widget_id(ctx, tabs[i], tr, 0x77 + i);
            const UIInteraction in = ui_process_interaction(ctx, id, tr);
            if (active) {
                ui_rect(frame_arena, ctx, tr, theme.bg_control, 5.0f);
                ui_rect_border(frame_arena, ctx, tr, theme.border_strong, 5.0f, 1.0f);
            } else if (in.hovered) {
                ui_rect(frame_arena, ctx, tr, color_alpha(theme.bg_control_hover, 0x66), 5.0f);
            }
            ui_text_center(frame_arena, ctx, tr, tabs[i],
                           active ? theme.text : (in.hovered ? theme.text : theme.text_muted),
                           11.0f, active ? 1 : 0);
            if (in.clicked) st.workspace_tab = i;
            tx += tab_w[i] + 4.0f;
        }
    }

    // Right-side action buttons (labels collapse to icons when compact).
    {
        float bx = sw - 10.0f;
        const float by = 8.0f, bh = 24.0f;
        const float gap = compact_header ? 4.0f : 6.0f;
        const auto place = [&](float w, uint32_t icon, const char* label, bool accent,
                               bool& hit, Rect* out = nullptr) {
            bx -= w;
            const Rect r{bx, by, w, bh};
            if (out != nullptr) *out = r;
            hit = header_btn(frame_arena, ctx, theme, r, icon, label, accent);
            bx -= gap;
        };
        bool hit_export = false, hit_save = false, hit_copy = false, hit_settings = false,
             hit_open = false, hit_history = false, hit_close = false;
        if (compact_header) {
            place(92.0f, ICON_DOWNLOAD, "Export", true, hit_export);
            place(30.0f, ICON_SAVE, "", false, hit_save);
            place(30.0f, ICON_COPY, "", false, hit_copy);
            place(30.0f, ICON_SETTINGS, "", false, hit_settings);
            place(30.0f, ICON_X, "", false, hit_close);
            place(30.0f, ICON_UNDO, "", false, hit_history, &history_btn_rect);
            place(30.0f, ICON_FOLDER, "", false, hit_open);
        } else {
            place(112.0f, ICON_DOWNLOAD, "Export / Render", true, hit_export);
            place(62.0f, ICON_SAVE, "Save", false, hit_save);
            place(62.0f, ICON_COPY, "Copy", false, hit_copy);
            place(78.0f, ICON_SETTINGS, "Settings", false, hit_settings);
            place(62.0f, ICON_X, "Close", false, hit_close);
            place(76.0f, ICON_UNDO, "History", false, hit_history, &history_btn_rect);
            place(62.0f, ICON_FOLDER, "Open", false, hit_open);
        }
        if (hit_export) st.workspace_tab = 3;
        if (hit_save) st.save_requested = true;
        if (hit_copy) st.copy_requested = true;
        if (hit_settings) st.settings_open_requested = true;
        if (hit_history) st.history_menu_requested = true;
        if (hit_close) st.close_requested = true;
        if (hit_open) st.open_requested = true;
    }

    // ---- left panel (collapsible groups, softly scrollable) -----------------
    if (show_sidebar) {
        const Rect panel{0, header_h, panel_w, sh - header_h - status_h};
        ui_rect(frame_arena, ctx, panel, theme.bg_panel, 0.0f);
        ui_rect(frame_arena, ctx, Rect{panel_w - 1.0f, header_h, 1.0f, panel.h},
                theme.border, 0.0f);
        if (ui_hovered(ctx, panel) && ctx->scroll_delta != 0.0f) {
            const float max_scroll = std::max(0.0f, st.panel_content_h - panel.h);
            st.panel_scroll = std::clamp(st.panel_scroll - ctx->scroll_delta * 40.0f,
                                         0.0f, max_scroll);
        }
        ui_clip(frame_arena, ctx, panel);
        float y = panel.y + 6.0f - st.panel_scroll;
        const float px = 10.0f;
        const float pw = panel_w - 20.0f;

        const auto section_header = [&](const char* title, bool& open) {
            const Rect r{px, y, pw, 24.0f};
            const uint64_t id = widget_id(ctx, title, r, 0x5ec7);
            const UIInteraction in = ui_process_interaction(ctx, id, r);
            if (in.hovered) {
                ui_rect(frame_arena, ctx, r, color_alpha(theme.bg_control_hover, 0x44), 4.0f);
            }
            if (open) {
                ui_icon(frame_arena, ctx, px + 1.0f, y + 6.0f, ICON_CHEVRON,
                        in.hovered ? theme.text : theme.text_muted, 12.0f);
            } else {
                ui_text(frame_arena, ctx, px + 3.0f, y + 4.0f, ">", theme.text_muted, 10.5f);
            }
            ui_text_bold(frame_arena, ctx, px + 17.0f, y + 4.0f, title, theme.text, 11.0f);
            if (in.clicked) {
                open = !open;
                st.sections_dirty = true;
            }
            y += 27.0f;
        };
        // Slider with state feedback: values moved away from their default are
        // tinted (accent label + ringed knob), no-op defaults are dimmed
        // ("bypass"), and disabled controls render grey and inert.
        const auto slider_block = [&](const char* label, float& value, float lo,
                                      float hi, float def, const char* value_text,
                                      bool enabled = true, bool noop_default = true) {
            const bool modified = std::fabs(value - def) > 1e-4f;
            const bool bypass = noop_default && !modified;
            const Color modified_col{0xf0, 0x9a, 0x4a, 0xff};
            const Color label_col = !enabled ? theme.text_dim
                                   : modified ? modified_col
                                   : bypass  ? theme.text_dim
                                             : theme.text_muted;
            ui_text(frame_arena, ctx, px, y, label, label_col, 10.4f);
            if (value_text != nullptr) {
                char* vcopy = static_cast<char*>(frame_arena->alloc(32));
                if (vcopy != nullptr) {
                    std::snprintf(vcopy, 32, "%s", value_text);
                    const Color vcol = !enabled ? theme.text_dim
                                      : modified ? modified_col
                                                 : theme.text_dim;
                    ui_text_right(frame_arena, ctx, Rect{px, y, pw, 12.0f}, vcopy,
                                  vcol, 9.8f);
                }
            }
            y += 13.0f;
            const Rect r{px, y, pw, 14.0f};
            bool changed = false;
            if (enabled && ctx->mouse_right_clicked && ui_hovered(ctx, r)) {
                value = def;
                changed = true;
            } else {
                changed = ui_slider_ex(frame_arena, ctx, r, &value, lo, hi, &theme,
                                       0, enabled, modified, bypass);
            }
            y += 17.0f;
            return changed;
        };
        const auto swatch = [&](float x, float y0, float size, std::uint8_t cr,
                                std::uint8_t cg, std::uint8_t cb, bool selected) {
            const Rect rc{x, y0, size, size};
            const uint64_t salt = (static_cast<uint64_t>(cr) << 16) |
                                  (static_cast<uint64_t>(cg) << 8) |
                                  static_cast<uint64_t>(cb);
            const uint64_t id = widget_id(ctx, nullptr, rc, salt);
            const UIInteraction in = ui_process_interaction(ctx, id, rc);
            const Color c{cr, cg, cb, 255};
            ui_rect(frame_arena, ctx, rc, in.hovered ? color_lighten(c, 18) : c, 4.0f);
            ui_rect_border(frame_arena, ctx, rc,
                           selected ? theme.accent : color_alpha(theme.border_strong, 0xcc),
                           4.0f, selected ? 1.6f : 1.0f);
            return in.clicked;
        };

        // --- Tools -----------------------------------------------------------
        section_header("Tools", st.open_tools);
        if (st.open_tools) {
            struct ToolBtn {
                const char* label;
                UiState::Tool tool;
            };
            const ToolBtn tools[3] = {{"Brush", UiState::Tool::Brush},
                                      {"Pan", UiState::Tool::Pan},
                                      {"Picker", UiState::Tool::Picker}};
            const float gap = 4.0f;
            const float bw = (pw - 2.0f * gap) / 3.0f;
            for (int i = 0; i < 3; ++i) {
                if (text_btn(frame_arena, ctx, theme,
                             Rect{px + i * (bw + gap), y, bw, 25.0f}, tools[i].label,
                             st.tool == tools[i].tool, false, 10.4f)) {
                    st.tool = tools[i].tool;
                }
            }
            y += 29.0f;
            const float ib = (pw - 3.0f * gap) / 4.0f;
            if (icon_btn(frame_arena, ctx, theme, Rect{px, y, ib, 24.0f}, ICON_UNDO)) {
                hints_undo(st);
            }
            if (icon_btn(frame_arena, ctx, theme, Rect{px + (ib + gap), y, ib, 24.0f},
                         ICON_REDO)) {
                hints_redo(st);
            }
            if (icon_btn(frame_arena, ctx, theme,
                         Rect{px + 2.0f * (ib + gap), y, ib, 24.0f}, ICON_TRASH)) {
                if (!st.hints.empty()) {
                    hints_push_undo(st);
                    st.hints.clear();
                    st.selected_hint = -1;
                    st.view_mode = 0;
                    st.hints_changed = true;
                    st.sidecar_dirty = true;
                }
            }
            if (icon_btn(frame_arena, ctx, theme,
                         Rect{px + 3.0f * (ib + gap), y, ib, 24.0f}, ICON_IMAGE,
                         st.show_hints)) {
                st.show_hints = !st.show_hints;
            }
            y += 29.0f;
            {
                char* buf = static_cast<char*>(frame_arena->alloc(48));
                if (buf != nullptr) {
                    std::snprintf(buf, 48, "Hints: %zu", st.hints.size());
                    ui_text(frame_arena, ctx, px, y, buf, theme.text_dim, 9.8f);
                }
            }
            y += 17.0f;
        }

        // --- Color Palette ---------------------------------------------------
        section_header("Color Palette", st.open_palette);
        if (st.open_palette) {
            const auto palette_row = [&](const char* label, const std::uint8_t (*cols)[3],
                                         int count) {
                ui_text(frame_arena, ctx, px, y, label, theme.text_dim, 9.6f);
                y += 13.0f;
                float sx = px;
                for (int i = 0; i < count; ++i) {
                    const std::uint8_t* c = cols[i];
                    const bool selected = c[0] == static_cast<int>(st.brush_r) &&
                                          c[1] == static_cast<int>(st.brush_g) &&
                                          c[2] == static_cast<int>(st.brush_b);
                    if (swatch(sx, y, 16.0f, c[0], c[1], c[2], selected)) {
                        set_brush_color(st, c[0], c[1], c[2]);
                    }
                    sx += 20.0f;
                }
                y += 22.0f;
            };

            // Custom: current color + recent picks + add button.
            ui_text(frame_arena, ctx, px, y, "Custom", theme.text_dim, 9.6f);
            y += 13.0f;
            {
                float sx = px;
                const bool cur_sel = true;
                (void)swatch(sx, y, 16.0f, static_cast<std::uint8_t>(st.brush_r),
                             static_cast<std::uint8_t>(st.brush_g),
                             static_cast<std::uint8_t>(st.brush_b), cur_sel);
                sx += 20.0f;
                int shown = 0;
                for (const auto& c : st.history) {
                    if (shown >= 6) break;
                    if (c[0] == static_cast<int>(st.brush_r) &&
                        c[1] == static_cast<int>(st.brush_g) &&
                        c[2] == static_cast<int>(st.brush_b)) {
                        continue;
                    }
                    if (swatch(sx, y, 16.0f, c[0], c[1], c[2], false)) {
                        set_brush_color(st, c[0], c[1], c[2]);
                    }
                    sx += 20.0f;
                    ++shown;
                }
                if (icon_btn(frame_arena, ctx, theme, Rect{px + pw - 18.0f, y + 1.0f, 18.0f, 15.0f},
                             ICON_PLUS, false, 10.0f)) {
                    push_history(st, static_cast<std::uint8_t>(st.brush_r),
                                 static_cast<std::uint8_t>(st.brush_g),
                                 static_cast<std::uint8_t>(st.brush_b));
                }
                y += 22.0f;
            }
            palette_row("Classic Comic", kClassicComic, 8);
            palette_row("Skin Tones", kSkinTones, 6);
            palette_row("Backgrounds", kBackgrounds, 6);
            palette_row("Hair", kHair, 6);

            // Hue ring + current color + add-to-custom.
            {
                const float cx = px + 30.0f;
                const float cy = y + 29.0f;
                const float ring = 23.0f;
                for (int i = 0; i < 12; ++i) {
                    const float ang = static_cast<float>(i) * (6.2831853f / 12.0f) - 1.5707963f;
                    const float hx = cx + std::cos(ang) * ring;
                    const float hy = cy + std::sin(ang) * ring;
                    std::uint8_t r = 0, g = 0, b = 0;
                    hsv_to_rgb(static_cast<float>(i) / 12.0f, 0.95f, 1.0f, r, g, b);
                    const Rect rct{hx - 5.5f, hy - 5.5f, 11.0f, 11.0f};
                    const uint64_t id = widget_id(ctx, nullptr, rct, 0xc010 + i);
                    const UIInteraction in = ui_process_interaction(ctx, id, rct);
                    ui_rect(frame_arena, ctx, rct,
                            in.hovered ? color_lighten(rgb_color(r, g, b), 24)
                                       : rgb_color(r, g, b),
                            5.5f);
                    if (in.clicked) set_brush_color(st, r, g, b);
                }
                const Rect center{cx - 13.0f, cy - 13.0f, 26.0f, 26.0f};
                ui_rect(frame_arena, ctx, center,
                        rgb_color(st.brush_r, st.brush_g, st.brush_b), 13.0f);
                ui_rect_border(frame_arena, ctx, center, theme.border_strong, 13.0f, 1.0f);
                // Current color square + add button to the right of the wheel.
                const float rx = px + 68.0f;
                const Rect cur{rx, y + 17.0f, 24.0f, 24.0f};
                ui_rect(frame_arena, ctx, cur,
                        rgb_color(st.brush_r, st.brush_g, st.brush_b), 4.0f);
                ui_rect_border(frame_arena, ctx, cur, theme.border_strong, 4.0f, 1.0f);
                if (icon_btn(frame_arena, ctx, theme, Rect{rx + 30.0f, y + 21.0f, 18.0f, 18.0f},
                             ICON_PLUS, false, 10.0f)) {
                    push_history(st, static_cast<std::uint8_t>(st.brush_r),
                                 static_cast<std::uint8_t>(st.brush_g),
                                 static_cast<std::uint8_t>(st.brush_b));
                }
            }
            y += 60.0f;
            {
                char buf[24];
                std::snprintf(buf, sizeof(buf), "%.0fpx", st.brush_radius);
                slider_block("Size", st.brush_radius, 2.0f, 40.0f, 10.0f, buf, true,
                             false);
            }
            {
                static constexpr float kDefaults[3] = {220.0f, 90.0f, 60.0f};
                float* rgb_vals[3] = {&st.brush_r, &st.brush_g, &st.brush_b};
                const char* labels[3] = {"R", "G", "B"};
                for (int i = 0; i < 3; ++i) {
                    slider_block(labels[i], *rgb_vals[i], 0.0f, 255.0f, kDefaults[i],
                                 nullptr, true, false);
                }
            }
            y += 2.0f;
        }

        // --- Colorization Controls ------------------------------------------
        section_header("Colorization Controls", st.open_colorization);
        if (st.open_colorization) {
            {
                const Rect tr{px + pw - 30.0f, y + 1.0f, 30.0f, 16.0f};
                ui_text(frame_arena, ctx, px, y + 1.0f, "Auto-Colorize (AI)",
                        theme.text_muted, 10.6f);
                ui_toggle(frame_arena, ctx, tr, &st.auto_apply, &theme);
                y += 24.0f;
            }
            if (st.keep_original_image) {
                const bool before = st.keep_source_colors;
                const Rect tr{px + pw - 30.0f, y + 1.0f, 30.0f, 16.0f};
                ui_text(frame_arena, ctx, px, y + 1.0f, "Keep source colors",
                        theme.text_muted, 10.6f);
                ui_toggle(frame_arena, ctx, tr, &st.keep_source_colors, &theme);
                if (st.keep_source_colors != before) {
                    if (st.keep_source_colors && st.source_has_color) {
                        st.view_mode = 0;
                        st.status = "Source colors preserved (unprocessed)";
                        st.status_is_error = false;
                    } else if (!st.keep_source_colors) {
                        st.status = "AI colorization";
                        st.status_is_error = false;
                    }
                }
                y += 23.0f;
                ui_text(frame_arena, ctx, px, y,
                        !st.original_decoded
                            ? "Source colors: checked in Original view"
                            : (st.source_has_color ? "Color source detected"
                                                   : "Grayscale source (no colors)"),
                        st.source_has_color ? theme.accent : theme.text_dim, 9.4f);
                y += 16.0f;
            }
            ui_text(frame_arena, ctx, px, y, "Model Selector", theme.text_dim, 9.6f);
            y += 13.0f;
            if (!st.models.empty()) {
                const char* label_ptrs[64];
                const int count = static_cast<int>(std::min<std::size_t>(st.models.size(), 64));
                for (int i = 0; i < count; ++i) label_ptrs[i] = st.model_labels[i].c_str();
                const int before = st.model_index;
                ui_combo(frame_arena, ctx, Rect{px, y, pw, 26.0f}, label_ptrs, count,
                         &st.model_index, &theme, ui_hash_str("model_combo"));
                if (st.model_index != before) {
                    st.hints_changed = true;  // hot-swap on worker
                    st.page2_full_needed = true;
                }
            }
            y += 31.0f;
            ui_text(frame_arena, ctx, px, y, "Detail (packed size)", theme.text_dim, 9.6f);
            y += 13.0f;
            {
                const int before = st.size_index;
                ui_combo(frame_arena, ctx, Rect{px, y, pw, 26.0f}, kSizeLabels, 4,
                         &st.size_index, &theme, ui_hash_str("panel_size"));
                if (st.size_index != before) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
            }
            y += 32.0f;
            if (ui_button_raw(frame_arena, ctx, Rect{px, y, pw, 28.0f}, "Apply", theme.accent,
                              theme.radius_sm)) {
                st.apply_requested = true;
            }
            y += 36.0f;
        }

        // --- Presets ---------------------------------------------------------
        section_header("Presets", st.open_presets);
        if (st.open_presets) {
            const auto eq = [](float a, float b) { return std::fabs(a - b) < 1e-3f; };
            const auto all_neutral = [&]() {
                return eq(st.pre_black, 0.0f) && eq(st.pre_white, 1.0f) &&
                       eq(st.pre_gamma, 1.0f) && eq(st.dog_clean, 0.0f) &&
                       eq(st.paper_clean, 0.0f) && eq(st.pastel_revive, 0.0f) &&
                       eq(st.lab_intensity, 1.0f) && eq(st.ink_strength, 0.0f) &&
                       eq(st.color_hold, 0.0f) && eq(st.vibrance, 0.0f) &&
                       eq(st.brightness, 0.0f) && eq(st.contrast, 1.0f) &&
                       eq(st.anime4k_strength, 0.0f) && !st.upscale2x &&
                       eq(st.paper_grain, 0.0f) && eq(st.halftone, 0.0f) &&
                       eq(st.chromatic_aberration, 0.0f);
            };
            const auto is_sober = [&]() {
                return eq(st.paper_clean, 0.2f) && eq(st.dog_clean, 0.0f) &&
                       eq(st.lab_intensity, 0.88f) && eq(st.vibrance, -0.12f) &&
                       eq(st.pastel_revive, 0.6f) && eq(st.ink_strength, 0.25f) &&
                       eq(st.anime4k_strength, 0.5f) && eq(st.contrast, 1.0f) &&
                       eq(st.brightness, 0.0f);
            };
            const auto apply_defaults = [&]() {
                st.pre_black = 0.0f;
                st.pre_white = 1.0f;
                st.pre_gamma = 1.0f;
                st.dog_clean = 0.0f;
                st.paper_clean = 0.0f;
                st.pastel_revive = 0.0f;
                st.lab_intensity = 1.0f;
                st.ink_strength = 0.0f;
                st.color_hold = 0.0f;
                st.vibrance = 0.0f;
                st.brightness = 0.0f;
                st.contrast = 1.0f;
                st.anime4k_strength = 0.0f;
                st.upscale2x = false;
                st.paper_grain = 0.0f;
                st.halftone = 0.0f;
                st.chromatic_aberration = 0.0f;
                st.grain_on = true;
                st.halftone_on = true;
                st.ca_on = true;
                st.print_order[0] = 0;
                st.print_order[1] = 1;
                st.print_order[2] = 2;
                st.hints_changed = true;
                st.page2_full_needed = true;
                st.post_changed = true;
            };
            // Sober remaster: the restore chain mapped to existing controls
            // (gentle paper clean in pre, ink + Anime4K on the lineart,
            // moderated saturation/vibrance and OkLch pastel revival in post).
            // Values A/B-tuned on a real Kaliman page: stronger pre stages
            // wash out light mid-tones there. Everything stays tunable.
            const auto apply_sober = [&]() {
                st.paper_clean = 0.2f;
                st.dog_clean = 0.0f;
                st.lab_intensity = 0.88f;
                st.vibrance = -0.12f;
                st.pastel_revive = 0.6f;
                st.ink_strength = 0.25f;
                st.anime4k_strength = 0.5f;
                st.contrast = 1.0f;
                st.brightness = 0.0f;
                st.view_mode = 0;
                st.hints_changed = true;
                st.page2_full_needed = true;
                st.post_changed = true;
            };
            int preset_sel = all_neutral() ? 0 : (is_sober() ? 1 : 2);
            static constexpr const char* kPresetItems[3] = {"Default", "Sober remaster",
                                                             "Custom"};
            const float reset_w = 52.0f, preset_gap = 4.0f;
            const int before_preset = preset_sel;
            ui_combo(frame_arena, ctx,
                     Rect{px, y, pw - reset_w - preset_gap, 26.0f}, kPresetItems, 3,
                     &preset_sel, &theme, ui_hash_str("preset_combo"));
            if (preset_sel != before_preset) {
                if (preset_sel == 0) apply_defaults();
                else if (preset_sel == 1) apply_sober();
            }
            if (ui_button_raw(frame_arena, ctx,
                              Rect{px + pw - reset_w, y, reset_w, 26.0f}, "Reset",
                              theme.bg_control, theme.radius_sm)) {
                apply_defaults();
            }
            y += 32.0f;
        }

        // --- Enhancements & Effects -----------------------------------------
        section_header("Enhancements & Effects", st.open_effects);
        if (st.open_effects) {
            // Active post chain hint (in execution order).
            {
                const auto print_active = [&](int id) {
                    return id == 0 ? (st.ca_on && st.chromatic_aberration > 0.0f)
                           : id == 1 ? (st.halftone_on && st.halftone > 0.0f)
                                     : (st.grain_on && st.paper_grain > 0.0f);
                };
                char* pline = static_cast<char*>(frame_arena->alloc(160));
                if (pline != nullptr) {
                    static constexpr const char* kNames[3] = {"CA", "HT", "Grain"};
                    int len = std::snprintf(pline, 160, "LAB");
                    if (st.anime4k_strength > 0.0f || st.upscale2x) {
                        len += std::snprintf(pline + len, 160 - len, " > Sharp");
                    }
                    for (int id : st.print_order) {
                        if (print_active(id)) {
                            len += std::snprintf(pline + len, 160 - len, " > %s", kNames[id]);
                        }
                    }
                    ui_text(frame_arena, ctx, px, y, pline, theme.accent, 9.6f);
                    y += 17.0f;
                }
            }
            if (slider_block("Brightness", st.brightness, -0.4f, 0.4f, 0.0f, nullptr)) {
                st.post_changed = true;
            }
            if (slider_block("Contrast", st.contrast, 0.6f, 1.4f, 1.0f, nullptr, true,
                             false)) {
                st.post_changed = true;
            }
            if (slider_block("Saturation", st.lab_intensity, 0.0f, 1.0f, 1.0f, nullptr,
                             true, false)) {
                st.post_changed = true;
            }
            if (slider_block("Vibrance", st.vibrance, -0.5f, 0.5f, 0.0f, nullptr)) {
                st.post_changed = true;
            }
            if (slider_block("Pastel revive", st.pastel_revive, 0.0f, 1.0f, 0.0f,
                             nullptr)) {
                st.post_changed = true;
            }
            if (slider_block("Line Art Sharpness", st.anime4k_strength, 0.0f, 1.0f, 0.0f,
                             nullptr)) {
                st.post_changed = true;
            }
            if (slider_block("Ink strength", st.ink_strength, 0.0f, 1.0f, 0.0f, nullptr)) {
                st.post_changed = true;
            }
            if (slider_block("Color hold", st.color_hold, 0.0f, 1.0f, 0.0f, nullptr)) {
                st.post_changed = true;
            }
            // Upscale segmented control (1x / 2x).
            {
                ui_text(frame_arena, ctx, px, y + 3.0f, "Upscale", theme.text_muted, 10.6f);
                const float bw = 32.0f, bh = 20.0f, gap = 4.0f;
                const float bx = px + pw - (2.0f * bw + gap);
                if (text_btn(frame_arena, ctx, theme, Rect{bx, y, bw, bh}, "1x",
                             !st.upscale2x, false, 10.0f) &&
                    st.upscale2x) {
                    st.upscale2x = false;
                    st.post_changed = true;
                }
                if (text_btn(frame_arena, ctx, theme, Rect{bx + bw + gap, y, bw, bh}, "2x",
                             st.upscale2x, false, 10.0f) &&
                    !st.upscale2x) {
                    st.upscale2x = true;
                    st.post_changed = true;
                }
                y += 25.0f;
            }
            // Print effects: checkbox + label + inline slider. Hovering a
            // row reveals tiny up/down arrows that swap this stage with its
            // neighbour in the print pipeline order.
            const float slider_w = 42.0f;
            const float slider_x = px + pw - slider_w;
            const float arrows_x = slider_x - 4.0f - 30.0f;
            const auto effect_row = [&](const char* label, bool& enabled, float& value,
                                        int stage_id) {
                const Rect row{px, y - 1.0f, pw, 20.0f};
                const bool row_hovered = ui_hovered(ctx, row);
                if (check_box(frame_arena, ctx, theme, px, y + 2.0f, &enabled)) {
                    st.post_changed = true;
                }
                const bool row_modified = value > 1e-4f;
                const bool row_bypass = !row_modified;
                const Color row_col = !enabled ? theme.text_dim
                                      : row_modified ? Color{0xf0, 0x9a, 0x4a, 255}
                                      : row_bypass  ? theme.text_dim
                                                    : theme.text_muted;
                const float label_max = arrows_x - (px + 18.0f) - 4.0f;
                ui_text(frame_arena, ctx, px + 18.0f, y + 2.0f,
                        ui_text_ellipsized(frame_arena, label, 9.8f, 0, label_max),
                        row_col, 9.8f);
                if (row_hovered) {
                    int idx = 0;
                    while (idx < 3 && st.print_order[idx] != stage_id) ++idx;
                    const auto arrow = [&](float ax, const char* glyph, int dir,
                                           bool can) {
                        const Rect ar{ax, y + 1.0f, 14.0f, 16.0f};
                        const uint64_t aid =
                            widget_id(ctx, glyph, ar, 0xa0u + stage_id * 4 + dir);
                        const UIInteraction ain =
                            can ? ui_process_interaction(ctx, aid, ar) : UIInteraction{};
                        ui_rect(frame_arena, ctx, ar,
                                ain.hovered ? theme.bg_control_hover : theme.bg_control,
                                3.0f);
                        ui_rect_border(frame_arena, ctx, ar, theme.border, 3.0f, 1.0f);
                        ui_text_center(frame_arena, ctx, ar, glyph,
                                       can ? (ain.hovered ? theme.text : theme.text_muted)
                                           : theme.text_dim,
                                       8.6f);
                        return can && ain.clicked;
                    };
                    if (arrow(arrows_x, "^", -1, idx > 0)) {
                        std::swap(st.print_order[idx], st.print_order[idx - 1]);
                        st.post_changed = true;
                    }
                    if (arrow(arrows_x + 16.0f, "v", 1, idx >= 0 && idx < 2)) {
                        std::swap(st.print_order[idx], st.print_order[idx + 1]);
                        st.post_changed = true;
                    }
                }
                const Rect sr{slider_x, y + 1.0f, slider_w, 14.0f};
                if (enabled && ctx->mouse_right_clicked && ui_hovered(ctx, sr)) {
                    value = 0.0f;
                    st.post_changed = true;
                } else if (ui_slider_ex(frame_arena, ctx, sr, &value, 0.0f, 1.0f,
                                        &theme, 0, enabled, row_modified,
                                        row_bypass)) {
                    st.post_changed = true;
                }
                y += 22.0f;
            };
            effect_row("Chromatic Aberration", st.ca_on, st.chromatic_aberration, 0);
            effect_row("Halftone Dots", st.halftone_on, st.halftone, 1);
            effect_row("Paper Grain", st.grain_on, st.paper_grain, 2);

            // Paper levels (pre-processing, collapsible, collapsed by default).
            section_header("Paper Levels (pre)", st.open_levels);
            if (st.open_levels) {
                if (slider_block("Black point", st.pre_black, 0.0f, 0.4f, 0.0f, nullptr)) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
                if (slider_block("White point", st.pre_white, 0.6f, 1.0f, 1.0f, nullptr,
                                 true, false)) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
                if (slider_block("Gamma", st.pre_gamma, 0.5f, 2.0f, 1.0f, nullptr, true,
                                 false)) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
                if (slider_block("DoG line clean", st.dog_clean, 0.0f, 1.0f, 0.0f,
                                 nullptr)) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
                if (slider_block("Paper clean", st.paper_clean, 0.0f, 1.0f, 0.0f,
                                 nullptr)) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
            }
            y += 2.0f;
        }

        // --- Layers / History -----------------------------------------------
        section_header("Layers / History", st.open_history);
        if (st.open_history) {
            if (st.page_cache.empty()) {
                ui_text(frame_arena, ctx, px, y, "No cached pages yet", theme.text_dim, 9.8f);
                y += 18.0f;
            } else {
                const int shown = static_cast<int>(std::min<std::size_t>(st.page_cache.size(), 5));
                for (int i = 0; i < shown; ++i) {
                    const PageCacheEntry& e = st.page_cache[static_cast<std::size_t>(i)];
                    const Rect row{px, y, pw, 44.0f};
                    const bool current = e.page == st.page_index;
                    const uint64_t id = widget_id(ctx, "hist", row, static_cast<uint64_t>(i));
                    const UIInteraction in = ui_process_interaction(ctx, id, row);
                    if (in.hovered || current) {
                        ui_rect(frame_arena, ctx, row,
                                current ? color_alpha(theme.accent, 0x22)
                                        : color_alpha(theme.bg_control_hover, 0x55),
                                5.0f);
                    }
                    if (current) {
                        ui_rect(frame_arena, ctx, Rect{row.x, row.y + 7.0f, 2.5f, 30.0f},
                                theme.accent, 1.5f);
                    }
                    const Rect tr{row.x + 8.0f, row.y + 3.0f, 28.0f, 38.0f};
                    ui_rect(frame_arena, ctx, tr, theme.bg_app, 3.0f);
                    if (e.thumb_tex != 0 && e.thumb_w > 0 && e.thumb_h > 0) {
                        const float th = std::min(38.0f, 38.0f * e.thumb_h / std::max(1, e.thumb_w) * 0.0f + 38.0f);
                        (void)th;
                        const float fit = std::min(28.0f / e.thumb_w, 38.0f / e.thumb_h);
                        const float dw = e.thumb_w * fit, dh = e.thumb_h * fit;
                        ui_image(frame_arena, ctx,
                                 Rect{tr.x + (28.0f - dw) * 0.5f, tr.y + (38.0f - dh) * 0.5f,
                                      dw, dh},
                                 e.thumb_tex, Color{255, 255, 255, 255});
                    } else {
                        ui_icon_center(frame_arena, ctx, tr, ICON_IMAGE, theme.text_dim, 14.0f);
                    }
                    char* label = static_cast<char*>(frame_arena->alloc(48));
                    if (label != nullptr) {
                        if (e.page >= 0) {
                            std::snprintf(label, 48, "Page %d", e.page + 1);
                        } else {
                            std::snprintf(label, 48, "Current image");
                        }
                        ui_text(frame_arena, ctx, row.x + 42.0f, row.y + 9.0f, label,
                                current ? theme.text : theme.text_muted, 10.4f);
                        ui_text(frame_arena, ctx, row.x + 42.0f, row.y + 22.0f,
                                current ? "displayed" : "cached", theme.text_dim, 9.2f);
                    }
                    if (in.clicked && e.page >= 0 && st.book) st.nav_target = e.page;
                    y += 46.0f;
                }
            }
            y += 4.0f;
        }

        st.panel_content_h = (y - (panel.y + 6.0f)) + st.panel_scroll;
        ui_clip(frame_arena, ctx, Rect{0, 0, sw, sh});  // reset clip
        if (st.panel_content_h > panel.h) {
            const float track_h = panel.h - 8.0f;
            const float thumb_h =
                std::max(22.0f, track_h * panel.h / st.panel_content_h);
            const float frac =
                st.panel_scroll / std::max(1.0f, st.panel_content_h - panel.h);
            ui_rect(frame_arena, ctx,
                    Rect{panel_w - 4.0f, panel.y + 4.0f, 3.0f, track_h},
                    color_alpha(theme.border, 0xa0), 1.5f);
            ui_rect(frame_arena, ctx,
                    Rect{panel_w - 4.0f, panel.y + 4.0f + frac * (track_h - thumb_h),
                         3.0f, thumb_h},
                    theme.border_strong, 1.5f);
        }
    }

    // ---- canvas -------------------------------------------------------------
    const Rect canvas{panel_w, header_h, sw - panel_w, sh - header_h - status_h};
    ui_rect(frame_arena, ctx, canvas, theme.bg_window, 0.0f);
    ui_clip(frame_arena, ctx, canvas);

    // Floating canvas toolbar geometry (computed early so canvas hit-testing
    // can ignore clicks on top of it).
    const float tb_h = 30.0f;
    const float tb_w = st.keep_original_image ? 416.0f : 356.0f;
    const Rect toolbar{canvas.x + 12.0f, canvas.y + 10.0f, tb_w, tb_h};
    const bool has_book = st.book && st.book->page_count() > 0;
    const float bar_w = std::min(460.0f, std::max(320.0f, canvas.w - 24.0f));
    const float bar_h = 30.0f;
    const Rect reader_bar{canvas.x + (canvas.w - bar_w) * 0.5f,
                          canvas.y + canvas.h - bar_h - 30.0f, bar_w, bar_h};
    const Rect reader_slider{reader_bar.x + 4.0f, reader_bar.y + bar_h + 6.0f,
                             bar_w - 8.0f, 12.0f};
    const auto over_canvas_ui = [&](float x, float y) {
        if (point_in(toolbar, x, y)) return true;
        if (has_book && (point_in(reader_bar, x, y) || point_in(reader_slider, x, y))) {
            return true;
        }
        return false;
    };
    const bool interactive = !st.show_settings && st.engine_loaded &&
                             (st.workspace_tab == 0 || st.workspace_tab == 2);
    // Canvas gestures (zoom, pan, hints, picker, splitter) never fire while a
    // popup overlay is open, so the overlay is strictly on top.
    const bool canvas_interactive = interactive && ctx->active_popup_id == 0;

    st.image_rect = Rect{};
    st.image_rect2 = Rect{};
    st.image_scale = 1.0f;
    if (st.img_w <= 0 || st.img_h <= 0) {
        ui_text_center(frame_arena, ctx, canvas,
                       "Drop an image, press Ctrl+O, or paste (Ctrl+V)",
                       theme.text_muted, 14.0f);
    } else {
        // Layout supports one page or a two-page spread (LTR/RTL order).
        struct SpreadLayout {
            Rect combined{}, rect{}, second_rect{};
            float scale = 1.0f;
            float fit = 1.0f;
            float gap = 0.0f;
            float content_cy = 0.0f;
            int sum_w = 0;
            int max_h = 0;
            bool has_page2 = false;
        };
        const auto compute_spread_layout = [&]() -> SpreadLayout {
            SpreadLayout L;
            L.has_page2 = st.spread_view && st.page_index2 >= 0 && st.img_w2 > 0 &&
                          st.img_h2 > 0;
            const float reserve_h = has_book ? 58.0f : 0.0f;
            L.content_cy = canvas.y + (canvas.h - reserve_h) * 0.5f;
            const float avail_w = std::max(10.0f, canvas.w - 32.0f);
            const float avail_h = std::max(10.0f, canvas.h - 32.0f - reserve_h);
            L.gap = L.has_page2 ? 10.0f : 0.0f;
            L.sum_w = st.img_w + (L.has_page2 ? st.img_w2 : 0);
            L.max_h = std::max(st.img_h, L.has_page2 ? st.img_h2 : 0);
            L.fit = st.fit_mode == 1
                        ? (avail_w - L.gap) / static_cast<float>(L.sum_w)
                        : std::min((avail_w - L.gap) / static_cast<float>(L.sum_w),
                                   avail_h / static_cast<float>(L.max_h));
            const float scale = L.fit * st.zoom;
            L.scale = scale;
            const float total_w = L.sum_w * scale + L.gap;
            const float total_h = L.max_h * scale;
            const float cx = canvas.x + canvas.w * 0.5f + st.pan_x;
            const float cy = L.content_cy + st.pan_y;
            L.combined =
                Rect{cx - total_w * 0.5f, cy - total_h * 0.5f, total_w, total_h};
            if (L.has_page2) {
                const bool second_right = !st.reading_rtl;  // LTR: first page left
                const float aw = (second_right ? st.img_w : st.img_w2) * scale;
                const float ah = (second_right ? st.img_h : st.img_h2) * scale;
                const float bw = (second_right ? st.img_w2 : st.img_w) * scale;
                const float bh = (second_right ? st.img_h2 : st.img_h) * scale;
                const Rect left_rect{L.combined.x, L.combined.y, aw, ah};
                const Rect right_rect{L.combined.x + aw + L.gap, L.combined.y, bw, bh};
                if (second_right) {
                    L.rect = left_rect;
                    L.second_rect = right_rect;
                } else {
                    L.second_rect = left_rect;
                    L.rect = right_rect;
                }
            } else {
                L.rect = L.combined;
            }
            return L;
        };
        SpreadLayout layout = compute_spread_layout();
        Rect combined = layout.combined;
        Rect rect = layout.rect;
        Rect second_rect = layout.second_rect;
        float scale = layout.scale;
        bool has_page2 = layout.has_page2;
        st.image_rect = rect;
        st.image_rect2 = second_rect;
        st.image_scale = scale;

        const bool hovered = ui_hovered(ctx, rect) ||
                             (has_page2 && ui_hovered(ctx, second_rect));
        const bool in_canvas_bounds =
            ctx->mouse_x >= panel_w && ctx->mouse_y >= header_h &&
            ctx->mouse_y < sh - status_h &&
            !over_canvas_ui(ctx->mouse_x, ctx->mouse_y);
        const bool canvas_hovered = canvas_interactive && hovered && in_canvas_bounds;
        const bool active_hovered =
            canvas_interactive && ui_hovered(ctx, rect) && in_canvas_bounds;
        const auto to_image = [&](float sx, float sy, int& ix, int& iy) {
            ix = static_cast<int>((sx - rect.x) / scale);
            iy = static_cast<int>((sy - rect.y) / scale);
        };
        const auto pick_color_at = [&](int ix, int iy) {
            ix = std::clamp(ix, 0, st.img_w - 1);
            iy = std::clamp(iy, 0, st.img_h - 1);
            const bool show_original =
                st.view_mode == 3 ||
                (st.view_mode == 0 && st.keep_source_colors && st.source_has_color);
            const bool show_bw = st.view_mode == 2;
            if (show_original && st.original.w > 0 && st.original.h > 0 &&
                !st.original.rgba.empty()) {
                const int rx = std::clamp(ix * st.original.w / st.img_w, 0,
                                          st.original.w - 1);
                const int ry = std::clamp(iy * st.original.h / st.img_h, 0,
                                          st.original.h - 1);
                const std::size_t o =
                    (static_cast<std::size_t>(ry) * st.original.w + rx) * 4;
                set_brush_color(st, st.original.rgba[o + 0], st.original.rgba[o + 1],
                                st.original.rgba[o + 2]);
            } else if (!show_bw && st.has_result && !st.result.rgba.empty() &&
                       st.result.w > 0 && st.result.h > 0) {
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
            const float relx = (ctx->mouse_x - combined.x) / combined.w;
            const float rely = (ctx->mouse_y - combined.y) / combined.h;
            const float factor = ctx->scroll_delta > 0.0f ? 1.12f : (1.0f / 1.12f);
            st.zoom = std::clamp(st.zoom * factor, 0.15f, 10.0f);
            const float new_scale = layout.fit * st.zoom;
            const float new_w = layout.sum_w * new_scale + layout.gap;
            const float new_h = layout.max_h * new_scale;
            st.pan_x = (ctx->mouse_x - relx * new_w) -
                       (canvas.x + canvas.w * 0.5f - new_w * 0.5f);
            st.pan_y = (ctx->mouse_y - rely * new_h) -
                       (layout.content_cy - new_h * 0.5f);
        }

        // Divider knob geometry first: when the compare split is visible its
        // knob takes priority over the Pan tool, so left-drag moves the split
        // instead of panning the image underneath it.
        const float divider_x = rect.x + rect.w * st.split;
        const float divider_cy = rect.y + rect.h * 0.5f;
        const bool color_available1 =
            (st.keep_source_colors && st.source_has_color && st.orig_tex != 0) ||
            (st.has_result && st.result_tex != 0);
        const bool on_knob = st.view_mode == 1 && color_available1 && active_hovered &&
                             std::abs(ctx->mouse_x - divider_x) <= 12.0f &&
                             std::abs(ctx->mouse_y - divider_cy) <= 34.0f;
        if (on_knob && ctx->mouse_left_clicked) {
            st.divider_dragging = true;
            st.split = std::clamp((ctx->mouse_x - rect.x) / rect.w, 0.05f, 0.95f);
        }

        // Pan: middle-drag, Space+drag (any tool), or left-drag with Pan tool.
        // Suppressed while the divider knob is hovered or being dragged.
        const float mdx = ctx->mouse_x - st.prev_mx;
        const float mdy = ctx->mouse_y - st.prev_my;
        const bool panning =
            canvas_interactive && !st.divider_dragging && !on_knob &&
            (ctx->mouse_middle_down ||
             ((st.space_down || st.tool == UiState::Tool::Pan) &&
              ctx->mouse_left_down));
        if (panning && (mdx != 0.0f || mdy != 0.0f)) {
            st.pan_x += mdx;
            st.pan_y += mdy;
        }

        if (st.divider_dragging) {
            if (ctx->mouse_left_down) {
                st.split = std::clamp((ctx->mouse_x - rect.x) / rect.w, 0.05f, 0.95f);
            }
            if (ctx->mouse_left_released) st.divider_dragging = false;
        }
        const bool divider_active = st.divider_dragging;

        // Hint placement / drag / picker (suppressed while the knob drags).
        if (active_hovered && ctx->mouse_left_clicked && !panning && !divider_active) {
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
                const float thresh = std::max(12.0f, st.brush_radius * scale);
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
                    st.view_mode = 0;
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
            ix = std::clamp(ix, 0, std::max(0, st.img_w - 1));
            iy = std::clamp(iy, 0, std::max(0, st.img_h - 1));
            if (hint.x != ix || hint.y != iy) {
                hint.x = ix;
                hint.y = iy;
                st.view_mode = 0;
                st.hints_changed = true;
                st.sidecar_dirty = true;
            }
        }
        if (ctx->mouse_left_released) st.drag_hint = -1;
        // Eyedropper over the second page of a spread.
        const auto pick_second_color = [&]() {
            if (!has_page2 || st.img_w2 <= 0 || st.img_h2 <= 0) return;
            const int ix2 = static_cast<int>((ctx->mouse_x - second_rect.x) / scale);
            const int iy2 = static_cast<int>((ctx->mouse_y - second_rect.y) / scale);
            if (ix2 < 0 || iy2 < 0 || ix2 >= st.img_w2 || iy2 >= st.img_h2) return;
            const bool show_original =
                st.view_mode == 3 ||
                (st.view_mode == 0 && st.keep_source_colors && st.source_has_color2);
            if (show_original && st.original2.w > 0 && st.original2.h > 0 &&
                !st.original2.rgba.empty()) {
                const int rx = std::clamp(ix2 * st.original2.w / st.img_w2, 0,
                                          st.original2.w - 1);
                const int ry = std::clamp(iy2 * st.original2.h / st.img_h2, 0,
                                          st.original2.h - 1);
                const std::size_t o =
                    (static_cast<std::size_t>(ry) * st.original2.w + rx) * 4;
                set_brush_color(st, st.original2.rgba[o], st.original2.rgba[o + 1],
                                st.original2.rgba[o + 2]);
            } else if (st.view_mode != 2 && st.has_result2 &&
                       !st.result2.rgba.empty() && st.result2.w > 0 &&
                       st.result2.h > 0) {
                const int rx =
                    std::clamp(ix2 * st.result2.w / st.img_w2, 0, st.result2.w - 1);
                const int ry =
                    std::clamp(iy2 * st.result2.h / st.img_h2, 0, st.result2.h - 1);
                const std::size_t o =
                    (static_cast<std::size_t>(ry) * st.result2.w + rx) * 4;
                set_brush_color(st, st.result2.rgba[o], st.result2.rgba[o + 1],
                                st.result2.rgba[o + 2]);
            } else {
                const std::uint8_t g =
                    st.gray2[static_cast<std::size_t>(iy2) * st.img_w2 + ix2];
                set_brush_color(st, g, g, g);
            }
        };
        if (canvas_interactive && has_page2 && ui_hovered(ctx, second_rect) &&
            in_canvas_bounds && !panning && !divider_active) {
            if (ctx->mouse_left_clicked && st.tool == UiState::Tool::Picker) {
                pick_second_color();
            }
            if (ctx->mouse_right_clicked && !st.show_settings) pick_second_color();
        }
        if (interactive && active_hovered && !st.show_settings &&
            ctx->mouse_right_clicked) {
            int ix = 0, iy = 0;
            to_image(ctx->mouse_x, ctx->mouse_y, ix, iy);
            pick_color_at(ix, iy);  // right-click always eyedrops
        }

        // Draw image(s) (after pan/zoom adjustments above, recompute layout).
        {
            layout = compute_spread_layout();
            combined = layout.combined;
            rect = layout.rect;
            second_rect = layout.second_rect;
            scale = layout.scale;
            has_page2 = layout.has_page2;
            st.image_rect = rect;
            st.image_rect2 = has_page2 ? second_rect : Rect{};
            st.image_scale = scale;
            const Color white{255, 255, 255, 255};
            const bool preserve1 = st.keep_source_colors && st.source_has_color &&
                                   st.orig_tex != 0;
            const bool preserve2 = st.keep_source_colors && st.source_has_color2 &&
                                   st.orig_tex2 != 0;
            const uint64_t color_tex1 =
                preserve1 ? st.orig_tex
                          : ((st.has_result && st.result_tex != 0) ? st.result_tex : 0);
            const uint64_t color_tex2 =
                preserve2 ? st.orig_tex2
                          : ((st.has_result2 && st.result_tex2 != 0) ? st.result_tex2 : 0);
            const auto draw_page_view = [&](const Rect& pr, uint64_t base,
                                            uint64_t orig, uint64_t color_tex,
                                            bool with_knob) {
                if (st.view_mode == 0) {
                    ui_image(frame_arena, ctx, pr, color_tex != 0 ? color_tex : base,
                             white);
                } else if (st.view_mode == 2) {
                    ui_image(frame_arena, ctx, pr, base, white);
                } else if (st.view_mode == 3) {
                    ui_image(frame_arena, ctx, pr, orig != 0 ? orig : base, white);
                } else {
                    ui_image(frame_arena, ctx, pr, base, white);
                    if (color_tex != 0) {
                        ui_image_uv(frame_arena, ctx,
                                    Rect{pr.x, pr.y, pr.w * st.split, pr.h},
                                    color_tex, Rect{0, 0, st.split, 1}, white);
                        const float divx = pr.x + pr.w * st.split;
                        ui_rect(frame_arena, ctx,
                                Rect{divx - 1.0f, pr.y, 2.0f, pr.h}, theme.accent, 0.0f);
                        if (with_knob) {
                            const float knob_cy = pr.y + pr.h * 0.5f;
                            const Rect knob{divx - 7.0f, knob_cy - 22.0f, 14.0f,
                                            44.0f};
                            const bool knob_hot =
                                st.divider_dragging ||
                                (std::abs(ctx->mouse_x - divx) <= 12.0f &&
                                 std::abs(ctx->mouse_y - knob_cy) <= 34.0f);
                            ui_rect(frame_arena, ctx, knob,
                                    knob_hot ? theme.accent : theme.bg_raised, 7.0f);
                            ui_rect_border(frame_arena, ctx, knob, theme.accent, 7.0f,
                                           1.5f);
                            ui_rect(frame_arena, ctx,
                                    Rect{divx - 1.0f, knob_cy - 8.0f, 2.0f, 16.0f},
                                    theme.text, 1.0f);
                        }
                    }
                }
                ui_rect_border(frame_arena, ctx, pr, theme.border_strong, 0.0f, 1.0f);
            };
            draw_page_view(rect, st.base_tex, st.orig_tex, color_tex1, true);
            if (has_page2) {
                draw_page_view(second_rect, st.base_tex2, st.orig_tex2, color_tex2,
                               false);
            }
            const bool show_hints_overlay =
                st.show_hints && st.view_mode != 3 &&
                !(st.view_mode == 0 && preserve1);
            if (show_hints_overlay) {
                for (std::size_t i = 0; i < st.hints.size(); ++i) {
                    const auto& hint = st.hints[i];
                    const float sc = st.image_scale;
                    const float sx = rect.x + (hint.x + 0.5f) * sc;
                    const float sy = rect.y + (hint.y + 0.5f) * sc;
                    float d = std::max(12.0f, hint.radius * 2.0f * sc);
                    const Rect dot{sx - d * 0.5f, sy - d * 0.5f, d, d};
                    ui_rect(frame_arena, ctx, dot, Color{hint.r, hint.g, hint.b, 235},
                            d * 0.5f);
                    const bool selected = static_cast<int>(i) == st.selected_hint;
                    const Color border =
                        (selected || st.inference_busy) ? theme.accent : theme.text;
                    ui_rect_border(frame_arena, ctx, dot, border, d * 0.5f,
                                   selected ? 2.5f : 1.5f);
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
        // Brush cursor preview (clipped to the canvas).
        const bool hints_visible_now =
            st.show_hints && st.view_mode != 3 &&
            !(st.view_mode == 0 && st.keep_source_colors && st.source_has_color &&
              st.orig_tex != 0);
        if (canvas_interactive && st.tool == UiState::Tool::Brush && hints_visible_now &&
            ui_hovered(ctx, st.image_rect) && ctx->mouse_x >= panel_w &&
            ctx->mouse_y >= header_h && ctx->mouse_y < sh - status_h &&
            !over_canvas_ui(ctx->mouse_x, ctx->mouse_y)) {
            const float d = std::max(12.0f, st.brush_radius * 2.0f * st.image_scale);
            ui_rect_border(frame_arena, ctx,
                           Rect{ctx->mouse_x - d * 0.5f, ctx->mouse_y - d * 0.5f, d, d},
                           theme.accent, d * 0.5f, 1.5f);
        }
    }
    ui_clip(frame_arena, ctx, Rect{0, 0, sw, sh});  // reset clip after canvas
    st.prev_mx = ctx->mouse_x;
    st.prev_my = ctx->mouse_y;

    // Loading splash while the engine initializes asynchronously.
    if (!st.engine_loaded && !st.show_settings) {
        const Rect card{canvas.x + (canvas.w - 300.0f) * 0.5f,
                        canvas.y + (canvas.h - 136.0f) * 0.5f, 300.0f, 136.0f};
        ui_panel(frame_arena, ctx, card, theme.bg_panel, theme.border_strong, theme.radius_lg);
        ui_icon_gradient(frame_arena, ctx, card.x + card.w * 0.5f - 18.0f, card.y + 18.0f,
                         ICON_LOGO, Color{0x4f, 0x9c, 0xf5, 255},
                         Color{0xf0, 0x9a, 0x4a, 255}, 36.0f);
        ui_text_center(frame_arena, ctx, Rect{card.x, card.y + 62.0f, card.w, 22.0f},
                       "Loading AI engine...", theme.text, 13.0f, 1);
        const int dots = 1 + (static_cast<int>(ctx->time_seconds * 2.0f) % 3);
        char* msg = static_cast<char*>(frame_arena->alloc(64));
        if (msg != nullptr) {
            std::snprintf(msg, 64, "Preparing weights and GPU%.*s", dots, "...");
            ui_text_center(frame_arena, ctx, Rect{card.x, card.y + 88.0f, card.w, 18.0f},
                           msg, theme.text_muted, 10.6f);
        }
    }

    // ---- floating canvas toolbar -------------------------------------------
    if (interactive) {
        ui_rect(frame_arena, ctx, toolbar, color_alpha(theme.bg_raised, 0xf2), 7.0f);
        ui_rect_border(frame_arena, ctx, toolbar, color_alpha(theme.border_strong, 0xcc),
                       7.0f, 1.0f);
        float bx = toolbar.x + 4.0f;
        const float by = toolbar.y + 3.0f, bh = toolbar.h - 6.0f;
        const auto sep = [&]() {
            ui_rect(frame_arena, ctx, Rect{bx + 1.0f, by + 5.0f, 1.0f, std::max(0.0f, bh - 10.0f)},
                    theme.border, 0.0f);
            bx += 7.0f;
        };
        if (icon_btn(frame_arena, ctx, theme, Rect{bx, by, 24.0f, bh}, ICON_UNDO)) {
            hints_undo(st);
        }
        bx += 26.0f;
        if (icon_btn(frame_arena, ctx, theme, Rect{bx, by, 24.0f, bh}, ICON_REDO)) {
            hints_redo(st);
        }
        bx += 26.0f;
        sep();
        if (icon_btn(frame_arena, ctx, theme, Rect{bx, by, 24.0f, bh}, ICON_MINUS)) {
            st.zoom = std::clamp(st.zoom / 1.12f, 0.15f, 10.0f);
        }
        bx += 26.0f;
        if (icon_btn(frame_arena, ctx, theme, Rect{bx, by, 24.0f, bh}, ICON_PLUS)) {
            st.zoom = std::clamp(st.zoom * 1.12f, 0.15f, 10.0f);
        }
        bx += 26.0f;
        sep();
        auto toolbar_text = [&](float w, const char* label, bool active) {
            const bool hit = text_btn(frame_arena, ctx, theme, Rect{bx, by, w, bh},
                                      label, active, false, 10.2f);
            bx += w + 4.0f;
            return hit;
        };
        if (toolbar_text(72.0f, st.fit_mode == 1 ? "Fit Width" : "Fit Page",
                         st.fit_mode == 1)) {
            st.fit_mode = st.fit_mode == 0 ? 1 : 0;
            st.zoom = 1.0f;
            st.pan_x = st.pan_y = 0.0f;
        }
        if (toolbar_text(48.0f, "Color", st.view_mode == 0)) {
            st.view_mode = 0;
        }
        if (toolbar_text(44.0f, "Split", st.view_mode == 1)) {
            st.view_mode = st.view_mode == 1 ? 0 : 1;
        }
        if (toolbar_text(42.0f, "B&W", st.view_mode == 2)) {
            st.view_mode = st.view_mode == 2 ? 0 : 2;
        }
        if (st.keep_original_image &&
            toolbar_text(56.0f, "Original", st.view_mode == 3)) {
            st.view_mode = st.view_mode == 3 ? 0 : 3;
        }
    }

    // ---- reader bar (books) -------------------------------------------------
    if (has_book && interactive) {
        const int total = static_cast<int>(st.book->page_count());
        ui_rect(frame_arena, ctx, reader_bar, color_alpha(theme.bg_raised, 0xf2), 7.0f);
        ui_rect_border(frame_arena, ctx, reader_bar, color_alpha(theme.border_strong, 0xcc),
                       7.0f, 1.0f);
        float bx = reader_bar.x + 4.0f;
        const float by = reader_bar.y + 3.0f, bh = reader_bar.h - 6.0f;
        const auto nav_btn = [&](const char* label, float w, int target) {
            if (ui_button_raw(frame_arena, ctx, Rect{bx, by, w, bh}, label,
                              theme.bg_control, 4.0f)) {
                st.nav_target = target;
            }
            bx += w + 4.0f;
        };
        const int nav_step = st.spread_view ? 2 : 1;
        nav_btn("< Prev", 54.0f,
                st.page_index + (st.reading_rtl ? nav_step : -nav_step));
        char* page_label = static_cast<char*>(frame_arena->alloc(64));
        if (page_label != nullptr) {
            if (st.spread_view && st.page_index2 >= 0) {
                std::snprintf(page_label, 64, "Pages %d-%d / %d", st.page_index + 1,
                              st.page_index2 + 1, total);
            } else {
                std::snprintf(page_label, 64, "Page %d / %d", st.page_index + 1,
                              total);
            }
            ui_text_center(frame_arena, ctx, Rect{bx, by, 118.0f, bh}, page_label,
                           theme.text_muted, 10.6f);
        }
        bx += 118.0f;
        nav_btn("Next >", 54.0f,
                st.page_index + (st.reading_rtl ? -nav_step : nav_step));
        const float right = reader_bar.x + reader_bar.w - 4.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{right - 36.0f, by, 36.0f, bh},
                          st.reading_rtl ? "RTL" : "LTR",
                          st.reading_rtl ? theme.accent : theme.bg_control, 4.0f)) {
            st.reading_rtl = !st.reading_rtl;
        }
        if (ui_button_raw(frame_arena, ctx,
                          Rect{right - 36.0f - 4.0f - 68.0f, by, 68.0f, bh},
                          st.fit_mode == 1 ? "Fit Width" : "Fit Page",
                          st.fit_mode == 1 ? theme.accent : theme.bg_control, 4.0f)) {
            st.fit_mode = st.fit_mode == 0 ? 1 : 0;
            st.zoom = 1.0f;
            st.pan_x = st.pan_y = 0.0f;
        }
        if (ui_button_raw(frame_arena, ctx,
                          Rect{right - 36.0f - 4.0f - 68.0f - 4.0f - 58.0f, by, 58.0f, bh},
                          st.spread_view ? "Spread" : "Single",
                          st.spread_view ? theme.accent : theme.bg_control, 4.0f)) {
            st.spread_view = !st.spread_view;
            st.zoom = 1.0f;
            st.pan_x = st.pan_y = 0.0f;
        }
        // Page progress slider (navigate on release).
        const uint64_t page_id = ui_hash_str("page_slider");
        if (ctx->active_id != page_id) {
            st.page_slider_value = static_cast<float>(st.page_index + 1);
        }
        float pf = st.page_slider_value;
        const bool was_active = ctx->active_id == page_id;
        ui_slider(frame_arena, ctx, reader_slider, &pf, 1.0f, static_cast<float>(total),
                  &theme, page_id);
        st.page_slider_value = pf;
        if (was_active && ctx->active_id != page_id && !ctx->mouse_left_down) {
            const int target = std::clamp(static_cast<int>(std::lround(pf)) - 1, 0,
                                          total - 1);
            if (target != st.page_index) st.nav_target = target;
            st.page_slider_value = -1.0f;
        }
    }

    // Pending-changes badge over the canvas.
    if (interactive && st.img_w > 0 &&
        (st.generation != st.applied_generation || st.dirty_unapplied)) {
        const char* badge = st.inference_busy ? "Colorizing..."
                                              : "Unapplied changes - press Apply (Ctrl+E)";
        const float bw = 300.0f;
        const Rect badge_rect{canvas.x + (canvas.w - bw) * 0.5f, canvas.y + 12.0f, bw,
                              24.0f};
        ui_rect(frame_arena, ctx, badge_rect, theme.accent, theme.radius_md);
        ui_text_center(frame_arena, ctx, badge_rect, badge, theme.on_accent, 11.5f);
    }

    // ---- status bar ---------------------------------------------------------
    ui_rect(frame_arena, ctx, Rect{0, sh - status_h, sw, status_h}, theme.bg_header, 0.0f);
    ui_rect(frame_arena, ctx, Rect{0, sh - status_h, sw, 1.0f}, theme.border, 0.0f);
    {
        const Color dot = st.status_is_error
                              ? theme.danger
                              : (st.inference_busy ? Color{0xe0, 0xa0, 0x30, 255}
                                                   : theme.success);
        ui_rect(frame_arena, ctx, Rect{10.0f, sh - status_h + 8.0f, 6.0f, 6.0f}, dot, 3.0f);
        const char* model_name = "-";
        if (!st.models.empty() && st.model_index >= 0 &&
            st.model_index < static_cast<int>(st.model_labels.size())) {
            model_name = st.model_labels[static_cast<std::size_t>(st.model_index)].c_str();
        }
        char* left = static_cast<char*>(frame_arena->alloc(512));
        if (left != nullptr) {
            std::snprintf(left, 512, "%s  |  Model: %s", st.status.c_str(), model_name);
            const char* shown = ui_text_ellipsized(frame_arena, left, 10.4f, 0,
                                                   std::max(80.0f, sw - 420.0f));
            ui_text(frame_arena, ctx, 22.0f, sh - status_h + 4.6f, shown,
                    st.status_is_error ? theme.danger : theme.text_muted, 10.4f);
        }
        char* metrics = static_cast<char*>(frame_arena->alloc(256));
        if (metrics != nullptr) {
            std::snprintf(metrics, 256, "%dx%d | zoom %.0f%% | infer %.0f ms | post %.1f ms",
                          st.img_w, st.img_h, st.zoom * 100.0f, st.inference_ms,
                          st.post_ms);
            ui_text_right(frame_arena, ctx, Rect{sw - 380.0f, sh - status_h + 4.6f, 370.0f, 13.0f},
                          metrics, theme.text_dim, 10.0f);
        }
    }

    // ---- Batch Process overlay (tab 1) -------------------------------------
    if (st.workspace_tab == 1 && !st.show_settings) {
        const float pw2 = std::min(520.0f, std::max(320.0f, canvas.w - 48.0f));
        const float ph2 = 280.0f;
        const Rect pr{canvas.x + (canvas.w - pw2) * 0.5f,
                      canvas.y + (canvas.h - ph2) * 0.5f, pw2, ph2};
        ui_panel(frame_arena, ctx, pr, theme.bg_panel, theme.border_strong, theme.radius_lg);
        float y2 = pr.y + 18.0f;
        const float px2 = pr.x + 18.0f, pwi = pw2 - 36.0f;
        ui_text_bold(frame_arena, ctx, px2, y2, "Batch Process", theme.text, 15.0f);
        y2 += 24.0f;
        ui_text(frame_arena, ctx, px2, y2,
                "Colorize every page of the current comic or image with the CLI engine,",
                theme.text_muted, 11.0f);
        y2 += 15.0f;
        ui_text(frame_arena, ctx, px2, y2,
                "using the active model and the current finish settings.", theme.text_muted,
                11.0f);
        y2 += 24.0f;
        ui_text(frame_arena, ctx, px2, y2, "Source", theme.text_dim, 10.0f);
        y2 += 15.0f;
        const std::string src = st.current_path.empty() ? "(nothing open)"
                                                        : st.current_path.string();
        char* src_buf = static_cast<char*>(frame_arena->alloc(src.size() + 1));
        if (src_buf != nullptr) {
            std::memcpy(src_buf, src.c_str(), src.size() + 1);
            ui_text(frame_arena, ctx, px2, y2,
                    ui_text_ellipsized(frame_arena, src_buf, 10.8f, 0, pwi),
                    theme.text_muted, 10.8f);
        }
        y2 += 22.0f;
        ui_text(frame_arena, ctx, px2, y2, "Output folder", theme.text_dim, 10.0f);
        y2 += 15.0f;
        ui_text_edit(frame_arena, ctx, Rect{px2, y2, pwi, 28.0f}, st.batch_out_buf,
                     sizeof(st.batch_out_buf), &theme, "colored", ui_hash_str("batch_out"));
        y2 += 40.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px2, y2, 112.0f, 30.0f},
                          st.batch_running ? "Running..." : "Run batch", theme.accent,
                          theme.radius_sm)) {
            st.batch_start_requested = true;
        }
        if (ui_button_raw(frame_arena, ctx, Rect{px2 + 122.0f, y2, 104.0f, 30.0f},
                          "Back to Edit", theme.bg_control, theme.radius_sm)) {
            st.workspace_tab = 0;
        }
        y2 += 42.0f;
        ui_text(frame_arena, ctx, px2, y2,
                st.batch_status.c_str(), theme.text_muted, 10.8f);
        y2 += 20.0f;
        ui_text(frame_arena, ctx, px2, y2,
                "Uses the sibling manga_colorizer binary (same engine).", theme.text_dim,
                9.8f);
    }

    // ---- Export overlay (tab 3) --------------------------------------------
    if (st.workspace_tab == 3 && !st.show_settings) {
        const float pw2 = std::min(420.0f, std::max(300.0f, canvas.w - 48.0f));
        const float ph2 = 232.0f;
        const Rect pr{canvas.x + (canvas.w - pw2) * 0.5f,
                      canvas.y + (canvas.h - ph2) * 0.5f, pw2, ph2};
        ui_panel(frame_arena, ctx, pr, theme.bg_panel, theme.border_strong, theme.radius_lg);
        float y2 = pr.y + 18.0f;
        const float px2 = pr.x + 18.0f, pwi = pw2 - 36.0f;
        ui_text_bold(frame_arena, ctx, px2, y2, "Export / Render", theme.text, 15.0f);
        y2 += 24.0f;
        char* info = static_cast<char*>(frame_arena->alloc(160));
        if (info != nullptr) {
            std::snprintf(info, 160, "%dx%d  |  model: %s", st.img_w, st.img_h,
                          (!st.models.empty() && st.model_index >= 0 &&
                           st.model_index < static_cast<int>(st.model_labels.size()))
                              ? st.model_labels[static_cast<std::size_t>(st.model_index)].c_str()
                              : "-");
            ui_text(frame_arena, ctx, px2, y2,
                    ui_text_ellipsized(frame_arena, info, 10.8f, 0, pwi), theme.text_muted,
                    10.8f);
        }
        y2 += 24.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px2, y2, pwi, 30.0f},
                          "Save page as... (PNG / JPG / WEBP)", theme.accent,
                          theme.radius_sm)) {
            st.save_requested = true;
        }
        y2 += 38.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px2, y2, pwi, 30.0f},
                          "Copy image to clipboard", theme.bg_control, theme.radius_sm)) {
            st.copy_requested = true;
        }
        y2 += 38.0f;
        if (ui_button_raw(frame_arena, ctx, Rect{px2, y2, (pwi - 6.0f) * 0.5f, 28.0f},
                          "Batch Process", theme.bg_control, theme.radius_sm)) {
            st.workspace_tab = 1;
        }
        if (ui_button_raw(frame_arena, ctx,
                          Rect{px2 + (pwi - 6.0f) * 0.5f + 6.0f, y2, (pwi - 6.0f) * 0.5f, 28.0f},
                          "Back to Edit", theme.bg_control, theme.radius_sm)) {
            st.workspace_tab = 0;
        }
    }

    // ---- settings overlay (paths/options) -----------------------------------
    if (st.show_settings) {
        ui_rect(frame_arena, ctx, Rect{0, 0, sw, sh}, Color{0, 0, 0, 170}, 0.0f);
        const float pw2 = std::min(560.0f, sw - 32.0f);
        const float ph2 = std::min(350.0f, sh - 32.0f);
        const Rect panel_rect{(sw - pw2) * 0.5f, (sh - ph2) * 0.5f, pw2, ph2};
        ui_panel(frame_arena, ctx, panel_rect, theme.bg_panel, theme.border_strong,
                 theme.radius_lg);
        float y = panel_rect.y + 18.0f;
        const float px = panel_rect.x + 18.0f;
        const float pw = panel_rect.w - 36.0f;
        ui_text_bold(frame_arena, ctx, px, y, "Settings", theme.text, 16.0f);
        ui_text_right(frame_arena, ctx, Rect{px, y + 2.0f, pw, 16.0f},
                      "v" MANGA_COLORIZER_VERSION, theme.text_dim, 10.6f);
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
        {
            const float half = (pw - 12.0f) * 0.5f;
            ui_text(frame_arena, ctx, px, y, "Packed size", theme.text_muted, 12.0f);
            ui_text(frame_arena, ctx, px + half + 12.0f, y, "UI scale", theme.text_muted,
                    12.0f);
            y += 16.0f;
            {
                const int before = st.size_index;
                ui_combo(frame_arena, ctx, Rect{px, y, half, 26.0f}, kSizeLabels, 4,
                         &st.size_index, &theme, ui_hash_str("settings_size"));
                if (st.size_index != before) {
                    st.hints_changed = true;
                    st.page2_full_needed = true;
                }
            }
            {
                static constexpr const char* kScaleLabels[6] = {"80%",  "90%",  "100%",
                                                                "110%", "125%", "150%"};
                static constexpr float kScaleValues[6] = {0.8f, 0.9f, 1.0f,
                                                          1.1f, 1.25f, 1.5f};
                int scale_idx = 2;
                float best = 1e9f;
                for (int i = 0; i < 6; ++i) {
                    const float d = std::abs(kScaleValues[i] - st.ui_scale);
                    if (d < best) {
                        best = d;
                        scale_idx = i;
                    }
                }
                const int before = scale_idx;
                ui_combo(frame_arena, ctx,
                         Rect{px + half + 12.0f, y, half, 26.0f}, kScaleLabels, 6,
                         &scale_idx, &theme, ui_hash_str("settings_scale"));
                if (scale_idx != before) st.ui_scale = kScaleValues[scale_idx];
            }
            y += 42.0f;
        }
        ui_text(frame_arena, ctx, px, y, "LAB intensity", theme.text_muted, 12.0f);
        y += 18.0f;
        {
            const Rect r{px, y, pw, 16.0f};
            if (ctx->mouse_right_clicked && ui_hovered(ctx, r)) {
                st.lab_intensity = 1.0f;  // right-click resets to default
                st.post_changed = true;
            } else if (ui_slider(frame_arena, ctx, r, &st.lab_intensity, 0.0f, 1.0f,
                                 &theme, ui_hash_str("settings_lab"))) {
                st.post_changed = true;
            }
        }
        y += 30.0f;
        {
            const Rect tr{px + pw - 30.0f, y + 1.0f, 30.0f, 16.0f};
            ui_text(frame_arena, ctx, px, y + 1.0f,
                    "Store true original image (Original view / Keep source colors)",
                    theme.text_muted, 11.5f);
            ui_toggle(frame_arena, ctx, tr, &st.keep_original_image, &theme);
            y += 24.0f;
        }
        if (!st.engine_error.empty()) {
            ui_text(frame_arena, ctx, px, y,
                    ui_text_ellipsized(frame_arena, st.engine_error.c_str(), 12.0f, 0, pw),
                    theme.danger, 12.0f);
            y += 18.0f;
        }
        ui_text(frame_arena, ctx, px, y,
                "UI scale applies live; press Apply to save it. Any weights/*.bin style can be selected.",
                theme.text_dim, 11.5f);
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

    // ---- spread copy-size chooser (context menu) ---------------------------
    {
        const auto copy_menu_id = [&]() { return ui_hash_str("copy_spread_menu"); };
        if (st.copy_menu_requested) {
            st.copy_menu_requested = false;
            const bool ready = st.book && st.spread_view && st.page_index2 >= 0 &&
                               st.has_result && st.has_result2 &&
                               !st.result.rgba.empty() && !st.result2.rgba.empty();
            if (ready) {
                ui_open_context_menu(ctx, copy_menu_id(), sw - 262.0f, 38.0f);
            }
        }
        if (ctx->active_popup_id == copy_menu_id() && st.has_result &&
            st.has_result2 && st.result.w > 0 && st.result2.w > 0) {
            static constexpr int kPct[4] = {100, 75, 50, 25};
            MenuItem items[4];
            for (int i = 0; i < 4; ++i) {
                const int tw1 = std::max(
                    1, static_cast<int>(std::lround(st.result.w * kPct[i] / 100.0)));
                const int th1 = std::max(
                    1, static_cast<int>(std::lround(st.result.h * kPct[i] / 100.0)));
                const int tw2 = std::max(
                    1, static_cast<int>(std::lround(st.result2.w * kPct[i] / 100.0)));
                const int th2 = std::max(
                    1, static_cast<int>(std::lround(st.result2.h * kPct[i] / 100.0)));
                const int cw = tw1 + tw2;
                const int ch = std::max(th1, th2);
                char* label = static_cast<char*>(frame_arena->alloc(64));
                if (label != nullptr) {
                    if (kPct[i] == 100) {
                        std::snprintf(label, 64, "Original (%dx%d)", cw, ch);
                    } else {
                        std::snprintf(label, 64, "%d%% (%dx%d)", kPct[i], cw, ch);
                    }
                }
                items[i].label = label != nullptr ? label : "";
            }
            const int clicked = ui_context_menu(frame_arena, ctx, copy_menu_id(), items,
                                                4, &theme);
            if (clicked >= 0 && clicked < 4) {
                st.copy_scale_percent = kPct[clicked];
                st.copy_apply_scale = true;
                st.copy_requested = true;
            }
        }
    }

    // ---- header History MRU menu (Pictures / Comics / Folders) -------------
    {
        const auto hist_menu_id = [&]() { return ui_hash_str("header_history_menu"); };
        if (st.history_menu_requested) {
            st.history_menu_requested = false;
            ui_open_context_menu(ctx, hist_menu_id(), history_btn_rect.x,
                                 history_btn_rect.y + history_btn_rect.h + 2.0f);
        }
        if (ctx->active_popup_id == hist_menu_id()) {
            std::vector<MenuItem> items;
            items.reserve(40);
            struct HistGroup {
                int clear_index = -1;
                std::vector<int> entry_indices;
                std::vector<int> entry_slots;
            };
            HistGroup g_img, g_comic, g_dir;
            const auto add_group = [&](const char* title,
                                       const std::vector<std::string>& list,
                                       HistGroup& g) {
                if (!items.empty()) {
                    MenuItem sep;
                    sep.separator = true;
                    items.push_back(sep);
                }
                MenuItem head;
                head.label = title;
                head.shortcut = "clear";
                head.header = true;
                head.disabled = list.empty();
                g.clear_index = static_cast<int>(items.size());
                items.push_back(head);
                if (list.empty()) {
                    MenuItem none;
                    none.label = "No recent items";
                    none.disabled = true;
                    items.push_back(none);
                    return;
                }
                for (std::size_t i = 0; i < list.size(); ++i) {
                    const std::filesystem::path p(list[i]);
                    const std::string name = p.filename().string();
                    char* copy =
                        static_cast<char*>(frame_arena->alloc(name.size() + 1));
                    if (copy != nullptr) {
                        std::memcpy(copy, name.c_str(), name.size() + 1);
                    }
                    MenuItem it;
                    it.label = copy != nullptr ? copy : "?";
                    g.entry_indices.push_back(static_cast<int>(items.size()));
                    g.entry_slots.push_back(static_cast<int>(i));
                    items.push_back(it);
                }
            };
            add_group("Pictures", st.recent_images, g_img);
            add_group("Comics", st.recent_comics, g_comic);
            add_group("Folders", st.recent_folders, g_dir);
            const int clicked = ui_context_menu(
                frame_arena, ctx, hist_menu_id(), items.data(),
                static_cast<int>(items.size()), &theme);
            if (clicked >= 0) {
                const auto handle = [&](HistGroup& g, std::vector<std::string>& list) {
                    if (clicked == g.clear_index) {
                        if (!list.empty()) {
                            list.clear();
                            st.recents_dirty = true;
                        }
                        return true;
                    }
                    for (std::size_t k = 0; k < g.entry_indices.size(); ++k) {
                        if (clicked == g.entry_indices[k]) {
                            st.open_recent_path =
                                list[static_cast<std::size_t>(g.entry_slots[k])];
                            st.open_recent_requested = true;
                            return true;
                        }
                    }
                    return false;
                };
                if (!handle(g_img, st.recent_images)) {
                    if (!handle(g_comic, st.recent_comics)) {
                        handle(g_dir, st.recent_folders);
                    }
                }
            }
        }
    }

    // ---- toasts (topmost notifications, fade out near expiry) ---------------
    {
        const double now = static_cast<double>(ctx->time_seconds);
        st.toasts.erase(
            std::remove_if(st.toasts.begin(), st.toasts.end(),
                           [&](const Toast& t) { return now - t.created > t.duration; }),
            st.toasts.end());
        const float toast_w = 290.0f, toast_h = 34.0f, gap = 6.0f;
        float ty = sh - status_h - toast_h - 10.0f;
        for (auto it = st.toasts.rbegin(); it != st.toasts.rend(); ++it) {
            const double age = now - it->created;
            const float fade =
                static_cast<float>(std::clamp((it->duration - age) / 0.35, 0.0, 1.0));
            const Color accent = it->kind == 2 ? theme.danger
                                 : (it->kind == 1 ? theme.success : theme.accent);
            const Rect tr{sw - toast_w - 14.0f, ty, toast_w, toast_h};
            ui_rect(frame_arena, ctx, Rect{tr.x + 2.0f, tr.y + 2.0f, tr.w, tr.h},
                    Color{0, 0, 0, static_cast<std::uint8_t>(80.0f * fade)}, 7.0f);
            ui_rect(frame_arena, ctx, tr,
                    color_alpha(theme.bg_raised, static_cast<std::uint8_t>(248.0f * fade)),
                    7.0f);
            ui_rect_border(frame_arena, ctx, tr,
                           color_alpha(theme.border_strong,
                                       static_cast<std::uint8_t>(230.0f * fade)),
                           7.0f, 1.0f);
            ui_rect(frame_arena, ctx, Rect{tr.x, tr.y + 6.0f, 3.0f, tr.h - 12.0f},
                    color_alpha(accent, static_cast<std::uint8_t>(255.0f * fade)), 1.5f);
            const uint32_t icon = it->kind == 2 ? ICON_X
                                  : (it->kind == 1 ? ICON_CHECK : ICON_INFO);
            ui_icon(frame_arena, ctx, tr.x + 12.0f, tr.y + (toast_h - 13.0f) * 0.5f,
                    icon, color_alpha(accent, static_cast<std::uint8_t>(255.0f * fade)),
                    13.0f);
            const char* shown = ui_text_ellipsized(frame_arena, it->text.c_str(), 10.8f, 0,
                                                   toast_w - 44.0f);
            ui_text(frame_arena, ctx, tr.x + 32.0f,
                    tr.y + (toast_h - font_line_height(10.8f)) * 0.5f - 0.5f, shown,
                    color_alpha(theme.text, static_cast<std::uint8_t>(255.0f * fade)),
                    10.8f);
            ty -= toast_h + gap;
        }
    }
}