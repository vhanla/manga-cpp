#include "platform/window.hpp"

#if defined(_WIN32)
// Keep the Windows headers from defining the min/max macros (they collide with
// std::min / std::max) and trim the rest of the rarely used surface.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commdlg.h>
#include <dwmapi.h>
#define GLFW_EXPOSE_NATIVE_WIN32
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
#define GLFW_EXPOSE_NATIVE_X11
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#endif

#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

// glfwGetPlatform, GLFW_PLATFORM_* and the directional resize cursors were
// added in GLFW 3.4; GLFW 3.3 (still the distro package on some CI images) has
// none of them. Detect at compile time so the engine builds against either.
#ifndef AMUIE_GLFW_HAS_PLATFORM
#if defined(GLFW_VERSION_MAJOR) && (GLFW_VERSION_MAJOR > 3 || \
    (GLFW_VERSION_MAJOR == 3 && GLFW_VERSION_MINOR >= 4))
#define AMUIE_GLFW_HAS_PLATFORM 1
#else
#define AMUIE_GLFW_HAS_PLATFORM 0
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#endif

namespace platform {

struct Window {
    GLFWwindow* handle = nullptr;
    bool dragging = false;
    double drag_last_x = 0.0;
    double drag_last_y = 0.0;
    bool resizing = false;
    double resize_last_x = 0.0;
    double resize_last_y = 0.0;
    double scroll_y = 0.0;
    GLFWcursor* cursor_arrow = nullptr;
    GLFWcursor* cursor_resize = nullptr;

    // Input queues filled by GLFW callbacks and drained by feed_ui_input.
    static constexpr int kQueueCap = 64;
    static constexpr int kMaxDrops = 8;
    static constexpr int kDropPathLen = 512;
    static constexpr int kMaxImageDrops = 4;
    KeyEvent key_queue[kQueueCap] = {};
    int key_count = 0;
    uint32_t char_queue[kQueueCap] = {};
    int char_count = 0;
    char drop_buf[kMaxDrops][kDropPathLen] = {};
    const char* drop_ptrs[kMaxDrops] = {};
    int drop_count = 0;
    // Dropped images (raw file bytes, usually PNG/JPEG) received via XDND when
    // the source offers an image target instead of a file path.
    std::vector<std::vector<uint8_t>> image_drops;
};

namespace {
// Set by create(); the frame pump needs the window for XDND drops.
Window* g_main_window = nullptr;
void xdnd_pump(Window* window);
}  // namespace

namespace {

void on_scroll(GLFWwindow* handle, double /*xoffset*/, double yoffset) {
    auto* w = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (w) w->scroll_y += yoffset;
}

void on_key(GLFWwindow* handle, int key, int /*scancode*/, int action, int mods) {
    auto* w = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (w && w->key_count < Window::kQueueCap) {
        w->key_queue[w->key_count++] = KeyEvent{key, action, mods};
    }
}

void on_char(GLFWwindow* handle, unsigned int codepoint) {
    auto* w = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (w && w->char_count < Window::kQueueCap) {
        w->char_queue[w->char_count++] = codepoint;
    }
}

void on_drop(GLFWwindow* handle, int count, const char** paths) {
    auto* w = static_cast<Window*>(glfwGetWindowUserPointer(handle));
    if (!w) return;
    for (int i = 0; i < count && w->drop_count < Window::kMaxDrops; ++i) {
        std::snprintf(w->drop_buf[w->drop_count], Window::kDropPathLen, "%s", paths[i]);
        w->drop_ptrs[w->drop_count] = w->drop_buf[w->drop_count];
        ++w->drop_count;
    }
}

int to_glfw_key(Key key) {
    switch (key) {
        case Key::Escape: return GLFW_KEY_ESCAPE;
        case Key::F2: return GLFW_KEY_F2;
        case Key::F3: return GLFW_KEY_F3;
        case Key::Space: return GLFW_KEY_SPACE;
        case Key::Enter: return GLFW_KEY_ENTER;
    }
    return GLFW_KEY_UNKNOWN;
}

// Backdrop blur, best effort. The window still has to be created with an ARGB
// framebuffer (desc.transparent) and the app has to draw translucent surfaces
// for the blur to be visible.
void activate_acrylic(GLFWwindow* handle) {
#if defined(_WIN32)
    HWND hwnd = glfwGetWin32Window(handle);
    if (!hwnd) return;
    // Windows 11 22H2+: system backdrop type 4 = acrylic.
    int backdrop = 4; // DWMSBT_ACRYLIC
    if (SUCCEEDED(DwmSetWindowAttribute(hwnd, 38 /* DWMWA_SYSTEMBACKDROP_TYPE */,
                                        &backdrop, sizeof(backdrop)))) {
        return;
    }
    // Windows 10 fallback: the undocumented accent policy (acrylic blur behind).
    struct AccentPolicy {
        int state;
        int flags;
        int gradient_color;
        int animation_id;
    };
    struct WindowCompositionAttribData {
        int attribute;
        void* data;
        size_t size;
    };
    using SetWindowCompositionAttributeFn =
        BOOL(WINAPI*)(HWND, WindowCompositionAttribData*);
    HMODULE user32 = GetModuleHandleW(L"user32.dll");
    if (!user32) return;
    auto set_attr = reinterpret_cast<SetWindowCompositionAttributeFn>(
        GetProcAddress(user32, "SetWindowCompositionAttribute"));
    if (!set_attr) return;
    AccentPolicy policy{};
    policy.state = 4; // ACCENT_ENABLE_ACRYLICBLURBEHIND
    policy.flags = 2; // draw the gradient over the blurred region
    policy.gradient_color = 0x991C1715; // AABBGGRR (theme bg_app)
    WindowCompositionAttribData data{19 /* WCA_ACCENT_POLICY */, &policy, sizeof(policy)};
    set_attr(hwnd, &data);
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
    // KWin (Plasma) blurs the desktop behind X11 windows that carry the
    // _KDE_NET_WM_BLUR_BEHIND_REGION hint. An empty region means the whole
    // window. Other compositors have no portable equivalent.
    Display* display = glfwGetX11Display();
    const ::Window xid = glfwGetX11Window(handle);
    if (!display || !xid) return;
    const Atom atom = XInternAtom(display, "_KDE_NET_WM_BLUR_BEHIND_REGION", False);
    if (atom == None) return;
    // Zero rectangles: blur the whole window. The data pointer is unused.
    const unsigned char empty = 0;
    XChangeProperty(display, xid, atom, XA_CARDINAL, 32, PropModeReplace, &empty, 0);
    XFlush(display);
#else
    (void)handle;
#endif
}

} // namespace

Window* create(const WindowDesc& desc) {
#if defined(__linux__)
    // X11 (XWayland) is used by default because it supports window positioning
    // and reliable screenshots. Unset DISPLAY to let GLFW pick Wayland.
#if AMUIE_GLFW_HAS_PLATFORM
    if (std::getenv("DISPLAY")) {
        glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
    }
#endif
#endif
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        return nullptr;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif
    glfwWindowHint(GLFW_DECORATED, desc.undecorated ? GLFW_FALSE : GLFW_TRUE);
    glfwWindowHint(GLFW_TRANSPARENT_FRAMEBUFFER, desc.transparent ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_FLOATING, desc.floating ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_RESIZABLE, desc.resizable ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_VISIBLE, desc.visible ? GLFW_TRUE : GLFW_FALSE);
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);

    GLFWwindow* handle = glfwCreateWindow(desc.width, desc.height, desc.title, nullptr, nullptr);
    if (!handle) {
        std::fprintf(stderr, "glfwCreateWindow failed\n");
        glfwTerminate();
        return nullptr;
    }

    // Keep the UI reachable when the window is resized small: the demo layout
    // has a sensible minimum around half the reference design size.
    glfwSetWindowSizeLimits(handle, desc.min_width > 0 ? desc.min_width : 480,
                            desc.min_height > 0 ? desc.min_height : 360,
                            GLFW_DONT_CARE, GLFW_DONT_CARE);

    if (desc.center) {
        if (GLFWmonitor* monitor = glfwGetPrimaryMonitor()) {
            if (const GLFWvidmode* mode = glfwGetVideoMode(monitor)) {
                const int x = (mode->width - desc.width) / 2;
                const int y = (mode->height - desc.height) / 2;
                glfwSetWindowPos(handle, x, y);
            }
        }
    }

    glfwMakeContextCurrent(handle);
    glfwSwapInterval(1);

    if (desc.acrylic) activate_acrylic(handle);

    Window* w = new Window();
    w->handle = handle;
    w->cursor_arrow = glfwCreateStandardCursor(GLFW_ARROW_CURSOR);
#if AMUIE_GLFW_HAS_PLATFORM
    w->cursor_resize = glfwCreateStandardCursor(GLFW_RESIZE_NWSE_CURSOR);
#else
    // GLFW 3.3 has no diagonal resize cursor; a horizontal one is the closest.
    w->cursor_resize = glfwCreateStandardCursor(GLFW_HRESIZE_CURSOR);
#endif
    glfwSetWindowUserPointer(handle, w);
    glfwSetScrollCallback(handle, on_scroll);
    glfwSetKeyCallback(handle, on_key);
    glfwSetCharCallback(handle, on_char);
    glfwSetDropCallback(handle, on_drop);
    g_main_window = w;
    return w;
}

void* native_handle(Window* window) {
    return window != nullptr ? static_cast<void*>(window->handle) : nullptr;
}

void destroy(Window* window) {
    if (!window) return;
    if (g_main_window == window) g_main_window = nullptr;
    if (window->cursor_arrow) glfwDestroyCursor(window->cursor_arrow);
    if (window->cursor_resize) glfwDestroyCursor(window->cursor_resize);
    if (window->handle) {
        glfwDestroyWindow(window->handle);
        window->handle = nullptr;
    }
    delete window;
    glfwTerminate();
}

bool acrylic_available() {
#if defined(_WIN32)
    // DWM acrylic (Win11) with the accent-policy fallback for Windows 10.
    return true;
#elif defined(__linux__) && defined(AMUIE_HAVE_X11)
    // KWin needs an X11 window for _KDE_NET_WM_BLUR_BEHIND_REGION; there is no
    // portable Wayland blur request.
    if (!std::getenv("DISPLAY")) return false;
    if (const char* desktop = std::getenv("XDG_CURRENT_DESKTOP")) {
        if (std::strstr(desktop, "KDE") || std::strstr(desktop, "Plasma")) return true;
    }
    return std::getenv("KDE_FULL_SESSION") != nullptr;
#else
    return false;
#endif
}

bool framebuffer_transparent(Window* window) {
    if (!window || !window->handle) return false;
    return glfwGetWindowAttrib(window->handle, GLFW_TRANSPARENT_FRAMEBUFFER) != 0;
}

void poll_events() {
    // Run our own XDND target before GLFW drains the queue: GLFW only accepts
    // text/uri-list file drops, so browser image drags (which expose image/png
    // plus a blob: uri-list) would otherwise be lost.
    if (g_main_window) xdnd_pump(g_main_window);
    glfwPollEvents();
}
bool should_close(Window* window) { return window && glfwWindowShouldClose(window->handle); }
void set_should_close(Window* window) { if (window) glfwSetWindowShouldClose(window->handle, GLFW_TRUE); }
void swap_buffers(Window* window) { if (window) glfwSwapBuffers(window->handle); }
void show(Window* window) { if (window) glfwShowWindow(window->handle); }

void get_framebuffer_size(Window* window, int* w, int* h) {
    *w = 0; *h = 0;
    if (window) glfwGetFramebufferSize(window->handle, w, h);
}

void get_window_size(Window* window, int* w, int* h) {
    *w = 0; *h = 0;
    if (window) glfwGetWindowSize(window->handle, w, h);
}

void get_cursor(Window* window, double* x, double* y) {
    *x = 0.0; *y = 0.0;
    if (window) glfwGetCursorPos(window->handle, x, y);
}

bool mouse_down(Window* window) {
    return window && glfwGetMouseButton(window->handle, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
}

bool mouse_right_down(Window* window) {
    return window && glfwGetMouseButton(window->handle, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
}

bool mouse_middle_down(Window* window) {
    return window && glfwGetMouseButton(window->handle, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
}

double scroll_poll(Window* window) {
    if (!window) return 0.0;
    const double d = window->scroll_y;
    window->scroll_y = 0.0;
    return d;
}

bool key_pressed(Window* window, Key key) {
    if (!window) return false;
    return glfwGetKey(window->handle, to_glfw_key(key)) == GLFW_PRESS;
}

bool key_raw_down(Window* window, int glfw_key) {
    if (!window) return false;
    return glfwGetKey(window->handle, glfw_key) == GLFW_PRESS;
}

int poll_key_events(Window* window, KeyEvent* out, int max) {
    if (!window || !out || max <= 0) return 0;
    const int n = std::min(window->key_count, max);
    for (int i = 0; i < n; ++i) out[i] = window->key_queue[i];
    for (int i = n; i < window->key_count; ++i) window->key_queue[i - n] = window->key_queue[i];
    window->key_count -= n;
    return n;
}

int poll_chars(Window* window, uint32_t* out, int max) {
    if (!window || !out || max <= 0) return 0;
    const int n = std::min(window->char_count, max);
    for (int i = 0; i < n; ++i) out[i] = window->char_queue[i];
    for (int i = n; i < window->char_count; ++i) window->char_queue[i - n] = window->char_queue[i];
    window->char_count -= n;
    return n;
}

int poll_drops(Window* window, const char** out, int max) {
    if (!window || !out || max <= 0) return 0;
    const int n = std::min(window->drop_count, max);
    for (int i = 0; i < n; ++i) out[i] = window->drop_ptrs[i];
    for (int i = n; i < window->drop_count; ++i) {
        window->drop_ptrs[i - n] = window->drop_ptrs[i];
    }
    window->drop_count -= n;
    return n;
}

int poll_image_drops(Window* window, std::vector<std::vector<uint8_t>>& out) {
    if (!window) return 0;
    const int n = static_cast<int>(window->image_drops.size());
    for (auto& img : window->image_drops) out.push_back(std::move(img));
    window->image_drops.clear();
    return n;
}

const char* clipboard_get_text(Window* window) {
    if (!window) return nullptr;
    return glfwGetClipboardString(window->handle);
}

void clipboard_set_text(Window* window, const char* text) {
    if (window) glfwSetClipboardString(window->handle, text ? text : "");
}

void minimize(Window* window) { if (window) glfwIconifyWindow(window->handle); }

void toggle_maximize(Window* window) {
    if (!window) return;
    if (glfwGetWindowAttrib(window->handle, GLFW_MAXIMIZED)) glfwRestoreWindow(window->handle);
    else glfwMaximizeWindow(window->handle);
}

// Whether the window manager lets the app move its own window. Wayland forbids
// it, X11 and Win32 allow it (macOS gets its own title-bar drag).
static bool window_move_supported() {
#if AMUIE_GLFW_HAS_PLATFORM
    const int p = glfwGetPlatform();
    return p == GLFW_PLATFORM_X11 || p == GLFW_PLATFORM_WIN32;
#elif defined(_WIN32) || defined(__APPLE__)
    return true;
#else
    // GLFW 3.3 has no runtime platform query; programmatic moves only work on
    // X11, so treat a Wayland session as unsupported.
    return std::getenv("WAYLAND_DISPLAY") == nullptr;
#endif
}

void drag_update(Window* window, bool active) {
    if (!window) return;
    if (!active) { window->dragging = false; return; }

    double mx = 0.0, my = 0.0;
    glfwGetCursorPos(window->handle, &mx, &my);
    if (!window->dragging) {
        window->dragging = true;
        window->drag_last_x = mx;
        window->drag_last_y = my;
        return;
    }

    const double dx = mx - window->drag_last_x;
    const double dy = my - window->drag_last_y;
    if (dx == 0.0 && dy == 0.0) return;

    if (window_move_supported()) {
        int wx = 0, wy = 0;
        glfwGetWindowPos(window->handle, &wx, &wy);
        glfwSetWindowPos(window->handle, wx + static_cast<int>(dx), wy + static_cast<int>(dy));
        // Moving the window changes the cursor's window-relative position by -d.
        window->drag_last_x = mx - dx;
        window->drag_last_y = my - dy;
    } else {
        window->drag_last_x = mx;
        window->drag_last_y = my;
    }
}

void drag_stop(Window* window) { if (window) window->dragging = false; }

void resize_update(Window* window, bool active) {
    if (!window) return;
    if (!active) {
        window->resizing = false;
        return;
    }

    double mx = 0.0, my = 0.0;
    glfwGetCursorPos(window->handle, &mx, &my);
    if (!window->resizing) {
        window->resizing = true;
        window->resize_last_x = mx;
        window->resize_last_y = my;
        return;
    }

    const double dx = mx - window->resize_last_x;
    const double dy = my - window->resize_last_y;
    if (dx == 0.0 && dy == 0.0) return;

    int win_w = 0, win_h = 0;
    glfwGetWindowSize(window->handle, &win_w, &win_h);

    const int new_w = std::max(480, win_w + static_cast<int>(dx));
    const int new_h = std::max(360, win_h + static_cast<int>(dy));

    if (new_w != win_w || new_h != win_h) {
        glfwSetWindowSize(window->handle, new_w, new_h);
        window->resize_last_x = mx;
        window->resize_last_y = my;
    }
}

void resize_stop(Window* window) { if (window) window->resizing = false; }

void set_cursor_resize(Window* window, bool resize) {
    if (!window) return;
    glfwSetCursor(window->handle, resize ? window->cursor_resize : window->cursor_arrow);
}

double time_seconds() { return glfwGetTime(); }

const char* platform_name() {
#if AMUIE_GLFW_HAS_PLATFORM
    switch (glfwGetPlatform()) {
        case GLFW_PLATFORM_WIN32: return "Windows";
        case GLFW_PLATFORM_COCOA: return "macOS";
        case GLFW_PLATFORM_WAYLAND: return "Wayland";
        case GLFW_PLATFORM_X11: return "X11";
        default: return "unknown";
    }
#elif defined(_WIN32)
    return "Windows";
#elif defined(__APPLE__)
    return "macOS";
#else
    return std::getenv("WAYLAND_DISPLAY") ? "Wayland" : "X11";
#endif
}

// ---- Native file choosers --------------------------------------------------

namespace {

#if defined(_WIN32)
std::string win_filter(const char* filter) {
    // Comdlg32 wants "Label\0pattern\0...\0\0", with the patterns of a group
    // separated by semicolons; the callers pass space-separated globs. Every
    // filter keeps an All files entry, so a wrong glob can never hide the file
    // the user is after.
    if (!filter || !*filter) {
        std::string out = "All files (*.*)";
        out.push_back('\0');
        out += "*.*";
        out.push_back('\0');
        out.push_back('\0');
        return out;
    }

    std::string globs = filter;
    std::string label = "Images (" + globs + ")";
    for (char& c : globs) {
        if (c == ' ') c = ';';
    }

    std::string out = label;
    out.push_back('\0');
    out += globs;
    out.push_back('\0');
    out += "All files (*.*)";
    out.push_back('\0');
    out += "*.*";
    out.push_back('\0');
    out.push_back('\0');
    return out;
}

// The UI speaks UTF-8, but comdlg32 is a UTF-16 API. Using GetOpenFileNameA
// would round-trip the path through the active ANSI code page and corrupt any
// name outside it (an accented folder on a 1252 system came back as '?'), so
// convert on both sides of the call instead.
std::wstring utf8_to_wide(const char* s) {
    if (!s || !*s) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out.data(), n);
    out.resize(static_cast<size_t>(n - 1));  // drop the terminator
    return out;
}

std::string wide_to_utf8(const wchar_t* s) {
    if (!s || !*s) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, s, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s, -1, out.data(), n, nullptr, nullptr);
    out.resize(static_cast<size_t>(n - 1));  // drop the terminator
    return out;
}

// Same as utf8_to_wide but keeps the embedded NUL separators of a comdlg32
// filter ("Label\0pattern\0...\0\0"), converting exactly size() bytes.
std::wstring filter_to_wide(const std::string& utf8) {
    if (utf8.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.data(),
                                      static_cast<int>(utf8.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
                        out.data(), n);
    return out;
}

std::string win_dialog(bool save, const char* title, const char* filter,
                       const char* initial_path, const char* default_name) {
    // comdlg32 takes a file name in lpstrFile and the folder in lpstrInitialDir.
    // The callers hand over a folder (with a trailing separator) for the open
    // dialogs and a full path for the save ones, so split it here: passing a
    // folder as the file name is what left the file list empty.
    std::string start = initial_path && *initial_path ? initial_path : "";
    std::string dir;
    std::string name = save && default_name ? default_name : "";
    const bool is_dir = !start.empty() && (start.back() == '/' || start.back() == '\\');
    if (is_dir) {
        while (!start.empty() && (start.back() == '/' || start.back() == '\\')) start.pop_back();
        dir = start;
    } else if (!start.empty()) {
        const size_t slash = start.find_last_of("/\\");
        if (slash == std::string::npos) {
            name = start;
        } else {
            dir = start.substr(0, slash);
            name = start.substr(slash + 1);
        }
    }

    // Extension typed in by the user when the name has none (e.g. "output.png"
    // in the save choosers).
    std::string ext;
    if (save) {
        const size_t dot = name.find_last_of('.');
        if (dot != std::string::npos && dot + 1 < name.size()) ext = name.substr(dot + 1);
    }

    const std::wstring wfilt = filter_to_wide(win_filter(filter));
    const std::wstring wtitle = utf8_to_wide(title);
    const std::wstring wdir = utf8_to_wide(dir.c_str());
    const std::wstring wext = utf8_to_wide(ext.c_str());

    std::vector<wchar_t> file(MAX_PATH, L'\0');
    if (!name.empty()) {
        const std::wstring wname = utf8_to_wide(name.c_str());
        const size_t n = std::min(wname.size(), file.size() - 1);
        std::copy(wname.begin(), wname.begin() + n, file.begin());
    }

    OPENFILENAMEW ofn;
    std::memset(&ofn, 0, sizeof(ofn));
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;
    ofn.lpstrFilter = wfilt.c_str();
    ofn.lpstrFile = file.data();
    ofn.nMaxFile = static_cast<DWORD>(file.size());
    ofn.lpstrTitle = title ? wtitle.c_str() : nullptr;
    ofn.lpstrInitialDir = dir.empty() ? nullptr : wdir.c_str();
    ofn.lpstrDefExt = ext.empty() ? nullptr : wext.c_str();
    // OFN_EXPLORER is the modern dialog and the one that understands a folder in
    // lpstrInitialDir; without it comdlg32 reads lpstrFile as a name template.
    ofn.Flags = OFN_EXPLORER | OFN_NOCHANGEDIR |
                (save ? (OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST) : OFN_FILEMUSTEXIST);

    const BOOL ok = save ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn);
    return ok ? wide_to_utf8(file.data()) : std::string();
}
#else
std::string shq(const char* s) {
    std::string out = "'";
    for (const char* p = s; p && *p; ++p) {
        if (*p == '\'') out += "'\\''";
        else out.push_back(*p);
    }
    out.push_back('\'');
    return out;
}

bool run_capture(const std::string& cmd, std::string& out) {
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return false;
    char buf[1024];
    out.clear();
    while (std::fgets(buf, sizeof(buf), p)) out += buf;
    const int rc = pclose(p);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    return rc == 0 && !out.empty();
}

bool have_cmd(const char* name) {
    std::string c = "command -v ";
    c += name;
    c += " >/dev/null 2>&1";
    return std::system(c.c_str()) == 0;
}

std::string kdialog_filter(const char* filter) {
    // kdialog: "Images (*.png *.jpg)"
    std::string globs = filter && *filter ? filter : "*";
    return "Images (" + globs + ")";
}

std::string unix_dialog(bool save, const char* title, const char* filter,
                        const char* initial_path, const char* default_name) {
    std::string start = initial_path && *initial_path ? initial_path
                        : (default_name ? default_name : "");
    std::string out;
    if (have_cmd("zenity")) {
        std::string cmd = "zenity --file-selection";
        if (save) cmd += " --save --confirm-overwrite";
        if (title && *title) cmd += " --title=" + shq(title);
        if (!start.empty()) cmd += " --filename=" + shq(start.c_str());
        if (filter && *filter) {
            cmd += " --file-filter=" + shq((std::string("Images | ") + filter).c_str());
        }
        if (run_capture(cmd, out)) return out;
        return {};
    }
    if (have_cmd("kdialog")) {
        std::string cmd = "kdialog ";
        cmd += save ? "--getsavefilename " : "--getopenfilename ";
        cmd += shq(start.empty() ? "." : start.c_str());
        cmd += " " + shq(kdialog_filter(filter).c_str());
        if (title && *title) cmd += " --title " + shq(title);
        if (run_capture(cmd, out)) return out;
    }
    return {};
}
#endif

} // namespace

std::string open_file_dialog(const char* title, const char* filter,
                             const char* initial_path) {
#if defined(_WIN32)
    return win_dialog(false, title, filter, initial_path, nullptr);
#else
    return unix_dialog(false, title, filter, initial_path, nullptr);
#endif
}

std::string save_file_dialog(const char* title, const char* filter,
                             const char* initial_path, const char* default_name) {
#if defined(_WIN32)
    return win_dialog(true, title, filter, initial_path, default_name);
#else
    return unix_dialog(true, title, filter, initial_path, default_name);
#endif
}

// ---- X11 selection helpers ------------------------------------------------
// Shared by the image clipboard and the XDND drop target. The clipboard uses a
// dedicated connection so GLFW keeps owning the main event queue; XDND runs on
// the GLFW connection because drops are addressed to the GLFW window.

#if defined(__linux__) && defined(AMUIE_HAVE_X11)
namespace {

struct X11Clipboard {
    Display* dpy = nullptr;
    ::Window win = None;
    Atom sel = None;
    Atom incr = None;
    Atom targets = None;
    Atom image_png = None;
    Atom image_jpeg = None;
    Atom image_gif = None;
    Atom image_bmp = None;
};
X11Clipboard g_clip;

bool x11_clip_init() {
    if (g_clip.dpy) return true;
    Display* d = XOpenDisplay(nullptr);
    if (!d) return false;
    const int scr = DefaultScreen(d);
    ::Window w = XCreateSimpleWindow(d, RootWindow(d, scr), 0, 0, 1, 1, 0, 0, 0);
    if (!w) { XCloseDisplay(d); return false; }
    // Needed to receive INCR PropertyNotify chunks.
    XSelectInput(d, w, PropertyChangeMask);
    auto A = [&](const char* n) { return XInternAtom(d, n, False); };
    g_clip.dpy = d;
    g_clip.win = w;
    g_clip.sel = A("CLIPBOARD");
    g_clip.incr = A("INCR");
    g_clip.targets = A("TARGETS");
    g_clip.image_png = A("image/png");
    g_clip.image_jpeg = A("image/jpeg");
    g_clip.image_gif = A("image/gif");
    g_clip.image_bmp = A("image/bmp");
    return true;
}

size_t x11_prop_bytes(int fmt, unsigned long n) {
    // Xlib returns 32-bit format data as an array of `long`, so on LP64 each
    // item is 8 bytes wide, not 4.
    if (fmt == 32) return static_cast<size_t>(n) * sizeof(long);
    if (fmt == 16) return static_cast<size_t>(n) * 2u;
    return static_cast<size_t>(n);
}

// Reads a property off `win`, following the INCR protocol for large transfers.
// `incr` is the INCR atom for the connection that owns the window.
bool x11_prop_to_bytes(Display* dpy, ::Window win, Atom prop, Atom incr,
                       std::vector<uint8_t>& out, int timeout_ms) {
    Atom type = None;
    int fmt = 0;
    unsigned long n = 0, after = 0;
    unsigned char* data = nullptr;
    if (XGetWindowProperty(dpy, win, prop, 0, 0x1fffffff, False, AnyPropertyType,
                           &type, &fmt, &n, &after, &data) != Success)
        return false;
    if (type == incr) {
        if (data) XFree(data);
        // Deleting the property acknowledges and starts the chunk stream.
        XDeleteProperty(dpy, win, prop);
        XFlush(dpy);
        for (int i = 0; i < timeout_ms / 5; ++i) {
            XEvent ev;
            if (!XCheckIfEvent(dpy, &ev,
                    +[](Display*, XEvent* e, XPointer a) -> Bool {
                        return e->type == PropertyNotify &&
                               e->xproperty.state == PropertyNewValue &&
                               e->xproperty.atom == *reinterpret_cast<Atom*>(a);
                    }, reinterpret_cast<XPointer>(&prop))) {
                XFlush(dpy);
                usleep(5000);
                continue;
            }
            Atom t2 = None;
            int f2 = 0;
            unsigned long n2 = 0, a2 = 0;
            unsigned char* d2 = nullptr;
            if (XGetWindowProperty(dpy, win, prop, 0, 0x1fffffff, True,
                                   AnyPropertyType, &t2, &f2, &n2, &a2, &d2) != Success)
                break;
            if (n2 == 0) {
                if (d2) XFree(d2);
                // The selection owner also generates a PropertyNotify when it
                // first advertises INCR; that stale event can be seen before any
                // chunk arrives. Only a zero-length property after some data
                // marks the end of the stream.
                if (!out.empty()) return true;
                continue;
            }
            if (d2) {
                out.insert(out.end(), d2, d2 + x11_prop_bytes(f2, n2));
                XFree(d2);
            }
        }
        return !out.empty();
    }
    if (data) {
        const size_t bytes = x11_prop_bytes(fmt, n);
        if (bytes) out.assign(data, data + bytes);
        XFree(data);
    }
    XDeleteProperty(dpy, win, prop);
    return !out.empty();
}

// Requests `target` on `sel` and waits for the matching SelectionNotify.
// XDND sources may reject CurrentTime, so callers pass the drop timestamp.
bool x11_read_selection(Display* dpy, ::Window requestor, Atom sel, Atom target,
                        Atom incr, std::vector<uint8_t>& out, int timeout_ms,
                        Time time) {
    out.clear();
    Atom prop = XInternAtom(dpy, "FACEFF_RECV", False);
    XDeleteProperty(dpy, requestor, prop);
    XConvertSelection(dpy, sel, target, prop, requestor, time);
    XFlush(dpy);
    struct Req { Atom sel; Atom target; ::Window req; };
    Req req{sel, target, requestor};
    Atom got_prop = None;
    XEvent ev;
    for (int i = 0; i < timeout_ms / 5; ++i) {
        if (XCheckIfEvent(dpy, &ev,
                +[](Display*, XEvent* e, XPointer a) -> Bool {
                    Req* r = reinterpret_cast<Req*>(a);
                    return e->type == SelectionNotify &&
                           e->xselection.selection == r->sel &&
                           e->xselection.target == r->target &&
                           e->xselection.requestor == r->req;
                }, reinterpret_cast<XPointer>(&req))) {
            got_prop = ev.xselection.property;
            break;
        }
        XFlush(dpy);
        usleep(5000);
    }
    if (got_prop == None || got_prop == 0) return false;
    return x11_prop_to_bytes(dpy, requestor, got_prop, incr, out, timeout_ms);
}

// Reads an image off the X11 clipboard by first enumerating TARGETS and then
// requesting the best available image type. Returns false when the clipboard
// holds no image.
bool x11_clip_read_image(std::vector<uint8_t>& out) {
    if (!x11_clip_init()) return false;
    if (XGetSelectionOwner(g_clip.dpy, g_clip.sel) == None) return false;
    std::vector<uint8_t> targets;
    if (!x11_read_selection(g_clip.dpy, g_clip.win, g_clip.sel, g_clip.targets,
                            g_clip.incr, targets, 4000, CurrentTime))
        return false;
    const Atom* atoms = reinterpret_cast<const Atom*>(targets.data());
    const size_t count = targets.size() / sizeof(Atom);
    const Atom prefer[4] = {g_clip.image_png, g_clip.image_jpeg, g_clip.image_gif,
                            g_clip.image_bmp};
    for (Atom want : prefer) {
        bool available = false;
        for (size_t i = 0; i < count; ++i) {
            if (atoms[i] == want) { available = true; break; }
        }
        if (!available) continue;
        if (x11_read_selection(g_clip.dpy, g_clip.win, g_clip.sel, want, g_clip.incr,
                               out, 20000, CurrentTime) && !out.empty())
            return true;
        out.clear();
    }
    return false;
}

// ---- Native X11 image clipboard owner --------------------------------------
// GLFW only handles text, and xclip/wl-copy may not be installed. The owner
// below runs a dedicated X11 connection/window on a background thread: it
// claims CLIPBOARD and serves TARGETS / TIMESTAMP / image/png requests
// (including large INCR transfers) for as long as the app is running.
namespace {

struct X11ClipOwner {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<uint8_t> pending;
    uint64_t pending_seq = 0;
    uint64_t done_seq = 0;
    bool done_ok = false;
    bool started = false;
    std::atomic<bool> stop{false};
    std::thread thread;

    ~X11ClipOwner() {
        stop.store(true);
        if (thread.joinable() &&
            thread.get_id() != std::this_thread::get_id()) {
            thread.join();
        }
    }
};

X11ClipOwner g_clip_owner;

void x11_clip_owner_thread(X11ClipOwner* owner) {
    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) {
        std::lock_guard<std::mutex> lock(owner->mu);
        owner->done_seq = owner->pending_seq;
        owner->done_ok = false;
        owner->cv.notify_all();
        return;
    }
    const int scr = DefaultScreen(dpy);
    const ::Window win =
        XCreateSimpleWindow(dpy, RootWindow(dpy, scr), 0, 0, 1, 1, 0, 0, 0);
    XSelectInput(dpy, win, PropertyChangeMask);
    auto A = [&](const char* n) { return XInternAtom(dpy, n, False); };
    const Atom sel = A("CLIPBOARD");
    const Atom targets_atom = A("TARGETS");
    const Atom timestamp_atom = A("TIMESTAMP");
    const Atom png_atom = A("image/png");
    const Atom incr_atom = A("INCR");
    const Atom time_prop = A("MANGA_CLIP_TIME");
    constexpr size_t kDirectMax = 128u * 1024u;
    constexpr size_t kChunk = 64u * 1024u;

    std::vector<uint8_t> owned;
    Time owned_time = CurrentTime;
    struct IncrXfer {
        bool active = false;
        ::Window requestor = None;
        Atom property = None;
        Atom type = None;
        size_t offset = 0;
    } xfer;
    std::deque<XEvent> queued_requests;

    uint64_t handled_seq = 0;

    const auto send_reply = [&](const XSelectionRequestEvent& r, Atom prop,
                                bool ok) {
        XEvent reply{};
        reply.xselection.type = SelectionNotify;
        reply.xselection.display = dpy;
        reply.xselection.requestor = r.requestor;
        reply.xselection.selection = r.selection;
        reply.xselection.target = r.target;
        reply.xselection.property = ok ? prop : None;
        reply.xselection.time = r.time;
        XSendEvent(dpy, r.requestor, False, NoEventMask, &reply);
        XFlush(dpy);
    };

    auto handle_request = [&](const XEvent& ev) {
        const XSelectionRequestEvent& r = ev.xselectionrequest;
        const Atom prop = r.property != None ? r.property : r.target;
        bool ok = false;
        if (r.selection == sel) {
            if (r.target == targets_atom) {
                Atom list[3] = {targets_atom, timestamp_atom, png_atom};
                XChangeProperty(dpy, r.requestor, prop, XA_ATOM, 32,
                                PropModeReplace,
                                reinterpret_cast<unsigned char*>(list), 3);
                ok = true;
            } else if (r.target == timestamp_atom) {
                unsigned long tv = static_cast<unsigned long>(owned_time);
                XChangeProperty(dpy, r.requestor, prop, timestamp_atom, 32,
                                PropModeReplace,
                                reinterpret_cast<unsigned char*>(&tv), 1);
                ok = true;
            } else if (r.target == png_atom && !owned.empty()) {
                if (xfer.active) {
                    queued_requests.push_back(ev);
                    return;
                }
                if (owned.size() <= kDirectMax) {
                    XChangeProperty(
                        dpy, r.requestor, prop, png_atom, 8, PropModeReplace,
                        owned.data(), static_cast<int>(owned.size()));
                    ok = true;
                } else {
                    XSelectInput(dpy, r.requestor, PropertyChangeMask);
                    unsigned long hint =
                        static_cast<unsigned long>(owned.size());
                    XChangeProperty(dpy, r.requestor, prop, incr_atom, 32,
                                    PropModeReplace,
                                    reinterpret_cast<unsigned char*>(&hint), 1);
                    xfer.active = true;
                    xfer.requestor = r.requestor;
                    xfer.property = prop;
                    xfer.type = png_atom;
                    xfer.offset = 0;
                    ok = true;
                }
            }
        }
        send_reply(r, prop, ok);
    };

    while (!owner->stop.load(std::memory_order_relaxed)) {
        bool have_payload = false;
        uint64_t seq = 0;
        std::vector<uint8_t> payload;
        {
            std::lock_guard<std::mutex> lock(owner->mu);
            if (owner->pending_seq > handled_seq) {
                seq = owner->pending_seq;
                payload = owner->pending;
                have_payload = true;
            }
        }
        if (have_payload) {
            owned.swap(payload);
            handled_seq = seq;
            xfer.active = false;
            queued_requests.clear();
            bool ok = false;
            if (!owned.empty()) {
                // Obtain a real server timestamp for the selection ownership.
                XDeleteProperty(dpy, win, time_prop);
                const unsigned char dummy = 1;
                XChangeProperty(dpy, win, time_prop, XA_STRING, 8,
                                PropModeReplace, &dummy, 1);
                XFlush(dpy);
                bool got_time = false;
                for (int i = 0; i < 400 && !got_time; ++i) {
                    XEvent pe;
                    while (XCheckTypedWindowEvent(dpy, win, PropertyNotify,
                                                  &pe)) {
                        if (pe.xproperty.atom == time_prop) {
                            owned_time = pe.xproperty.time;
                            got_time = true;
                            break;
                        }
                    }
                    if (!got_time) usleep(1000);
                }
                XDeleteProperty(dpy, win, time_prop);
                XSetSelectionOwner(dpy, sel, win,
                                   got_time ? owned_time : CurrentTime);
                XFlush(dpy);
                ok = XGetSelectionOwner(dpy, sel) == win;
            }
            {
                std::lock_guard<std::mutex> lock(owner->mu);
                owner->done_seq = seq;
                owner->done_ok = ok;
            }
            owner->cv.notify_all();
        }

        while (XPending(dpy) > 0) {
            XEvent ev;
            XNextEvent(dpy, &ev);
            if (ev.type == SelectionRequest) {
                handle_request(ev);
            } else if (ev.type == SelectionClear &&
                       ev.xselectionclear.selection == sel) {
                xfer.active = false;
                queued_requests.clear();
            } else if (ev.type == PropertyNotify && xfer.active &&
                       ev.xproperty.window == xfer.requestor &&
                       ev.xproperty.atom == xfer.property &&
                       ev.xproperty.state == PropertyDelete) {
                if (xfer.offset < owned.size()) {
                    const size_t n = std::min(kChunk, owned.size() - xfer.offset);
                    XChangeProperty(
                        dpy, xfer.requestor, xfer.property, xfer.type, 8,
                        PropModeReplace, owned.data() + xfer.offset,
                        static_cast<int>(n));
                    xfer.offset += n;
                    XFlush(dpy);
                } else {
                    // Zero-length property terminates the INCR stream.
                    XChangeProperty(dpy, xfer.requestor, xfer.property,
                                    xfer.type, 8, PropModeReplace, nullptr, 0);
                    XFlush(dpy);
                    xfer.active = false;
                    if (!queued_requests.empty()) {
                        XEvent next = queued_requests.front();
                        queued_requests.pop_front();
                        handle_request(next);
                    }
                }
            }
        }

        struct pollfd pfd;
        pfd.fd = ConnectionNumber(dpy);
        pfd.events = POLLIN;
        pfd.revents = 0;
        ::poll(&pfd, 1, 10);
    }

    if (win != None) XDestroyWindow(dpy, win);
    XCloseDisplay(dpy);
}

bool x11_clip_write_image(const uint8_t* png, size_t size) {
    if (!png || size == 0) return false;
    if (!std::getenv("DISPLAY")) return false;
    X11ClipOwner& owner = g_clip_owner;
    uint64_t seq = 0;
    {
        std::lock_guard<std::mutex> lock(owner.mu);
        if (!owner.started) {
            owner.started = true;
            owner.thread = std::thread(x11_clip_owner_thread, &owner);
        }
        owner.pending.assign(png, png + size);
        seq = ++owner.pending_seq;
    }
    std::unique_lock<std::mutex> lock(owner.mu);
    owner.cv.wait_for(lock, std::chrono::milliseconds(1500),
                      [&]() { return owner.done_seq >= seq; });
    return owner.done_seq >= seq && owner.done_ok;
}

void x11_clip_owner_shutdown() {
    X11ClipOwner& owner = g_clip_owner;
    owner.stop.store(true);
    if (owner.thread.joinable() &&
        owner.thread.get_id() != std::this_thread::get_id()) {
        owner.thread.join();
    }
}

}  // namespace

// Minimal percent-decode for file:// URIs. Returns empty on a URL that is not a
// local path.
std::string x11_uri_to_path(const std::string& uri) {
    std::string s = uri;
    while (!s.empty() && (s.back() == '\r' || s.back() == '\n')) s.pop_back();
    if (s.rfind("file://", 0) != 0) return {};
    std::string path = s.substr(7);
    const size_t slash = path.find('/');
    if (slash != std::string::npos) path = path.substr(slash);
    std::string decoded;
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] == '%' && i + 2 < path.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(path[i + 1]);
            const int lo = hex(path[i + 2]);
            if (hi >= 0 && lo >= 0) {
                decoded.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        decoded.push_back(path[i]);
    }
    return decoded;
}

}  // namespace
#endif  // __linux__ && AMUIE_HAVE_X11

// ---- XDND drop target ------------------------------------------------------
// GLFW's XDND receiver only accepts text/uri-list paths, so browser drags whose
// payload is an image (Firefox offers image/png for native images) are dropped
// on the floor. This pump runs before glfwPollEvents and answers XdndDrop
// itself: it asks the source for TARGETS, reads the first image type it offers
// (or a local file URI list) and stores the bytes for the main loop.

namespace {

void xdnd_pump(Window* window) {
#if defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (!window || !window->handle) return;
    Display* dpy = glfwGetX11Display();
    ::Window self = glfwGetX11Window(window->handle);
    if (!dpy || self == None) return;

    // Interned once: this pump runs every frame and XInternAtom is a server
    // round trip, so re-interning per frame wasted several ms/s of latency
    // in the hot loop.
    struct XdndAtoms {
        Atom drop = None, sel = None, incr = None, targets = None,
             urilist = None, images[4] = {};
        Display* dpy = nullptr;
    };
    static XdndAtoms atoms;
    if (atoms.dpy != dpy) {
        atoms.dpy = dpy;
        atoms.drop = XInternAtom(dpy, "XdndDrop", False);
        atoms.sel = XInternAtom(dpy, "XdndSelection", False);
        atoms.incr = XInternAtom(dpy, "INCR", False);
        atoms.targets = XInternAtom(dpy, "TARGETS", False);
        atoms.urilist = XInternAtom(dpy, "text/uri-list", False);
        atoms.images[0] = XInternAtom(dpy, "image/png", False);
        atoms.images[1] = XInternAtom(dpy, "image/jpeg", False);
        atoms.images[2] = XInternAtom(dpy, "image/gif", False);
        atoms.images[3] = XInternAtom(dpy, "image/bmp", False);
    }
    const Atom a_drop = atoms.drop;
    struct Want { ::Window win; Atom drop; };
    Want want{self, a_drop};
    XEvent ev;
    while (XCheckIfEvent(dpy, &ev,
            +[](Display*, XEvent* e, XPointer p) -> Bool {
                Want* w = reinterpret_cast<Want*>(p);
                return e->type == ClientMessage &&
                       e->xclient.message_type == w->drop &&
                       e->xclient.window == w->win;
            }, reinterpret_cast<XPointer>(&want))) {
        const ::Window src = static_cast<::Window>(ev.xclient.data.l[0]);
        const Time drop_time = static_cast<Time>(ev.xclient.data.l[2]);
        if (src == None) continue;

        const Atom a_sel = atoms.sel;
        const Atom a_incr = atoms.incr;
        const Atom a_targets = atoms.targets;
        const Atom a_urilist = atoms.urilist;
        const Atom a_images[4] = {atoms.images[0], atoms.images[1], atoms.images[2],
                                  atoms.images[3]};

        std::vector<uint8_t> targets;
        const bool have_targets =
            x11_read_selection(dpy, self, a_sel, a_targets, a_incr, targets, 2000,
                               drop_time) &&
            targets.size() >= sizeof(Atom);
        const Atom* offered = reinterpret_cast<const Atom*>(targets.data());
        const size_t offered_count = targets.size() / sizeof(Atom);
        auto offers = [&](Atom a) {
            for (size_t i = 0; i < offered_count; ++i) {
                if (offered[i] == a) return true;
            }
            return false;
        };

        bool handled = false;
        if (have_targets) {
            for (Atom want : a_images) {
                if (!offers(want)) continue;
                std::vector<uint8_t> data;
                if (x11_read_selection(dpy, self, a_sel, want, a_incr, data, 20000,
                                       drop_time) &&
                    !data.empty()) {
                    if (static_cast<int>(window->image_drops.size()) < Window::kMaxImageDrops)
                        window->image_drops.push_back(std::move(data));
                    handled = true;
                    break;
                }
            }
        }

        if (!handled) {
            // Fall back to a local file URI list. Sources without TARGETS are
            // asked directly; file managers expose text/uri-list.
            std::vector<uint8_t> data;
            const int timeout = have_targets || offers(a_urilist) ? 4000 : 8000;
            if (x11_read_selection(dpy, self, a_sel, a_urilist, a_incr, data, timeout,
                                   drop_time) &&
                !data.empty()) {
                const std::string list(reinterpret_cast<const char*>(data.data()),
                                       data.size());
                size_t pos = 0;
                while (pos < list.size()) {
                    size_t end = list.find_first_of("\r\n", pos);
                    if (end == std::string::npos) end = list.size();
                    const std::string line = list.substr(pos, end - pos);
                    pos = end + 1;
                    if (line.empty() || line[0] == '#') continue;
                    const std::string path = x11_uri_to_path(line);
                    if (path.empty()) continue;
                    if (window->drop_count >= Window::kMaxDrops) break;
                    const size_t n =
                        std::min(path.size(), sizeof(window->drop_buf[0]) - 1);
                    std::memcpy(window->drop_buf[window->drop_count], path.data(), n);
                    window->drop_buf[window->drop_count][n] = '\0';
                    window->drop_ptrs[window->drop_count] =
                        window->drop_buf[window->drop_count];
                    ++window->drop_count;
                    handled = true;
                }
            }
        }

        // XdndFinished: target window, handled flag, action.
        XEvent reply;
        std::memset(&reply, 0, sizeof(reply));
        reply.xclient.type = ClientMessage;
        reply.xclient.display = dpy;
        reply.xclient.window = src;
        reply.xclient.message_type = XInternAtom(dpy, "XdndFinished", False);
        reply.xclient.format = 32;
        reply.xclient.data.l[0] = static_cast<long>(self);
        reply.xclient.data.l[1] = handled ? 1 : 0;
        reply.xclient.data.l[2] =
            handled ? static_cast<long>(XInternAtom(dpy, "XdndActionCopy", False)) : 0;
        XSendEvent(dpy, src, False, NoEventMask, &reply);
        XFlush(dpy);
    }
#else
    (void)window;
#endif
}

}  // namespace

// ---- Image clipboard -------------------------------------------------------
// GLFW only handles text. On Linux, paste reads the X11 selection natively
// (TARGETS + INCR) and falls back to xclip/wl-paste through a temporary file;
// copy owns the X11 CLIPBOARD selection natively (TARGETS/TIMESTAMP/image/png
// with INCR for large payloads) and falls back to wl-copy/xclip. Other
// platforms report failure so the app can show a hint.

bool clipboard_set_image_png(Window* /*window*/, const uint8_t* png, size_t size) {
#if defined(__linux__)
    if (!png || size == 0) return false;
#if defined(AMUIE_HAVE_X11)
    if (x11_clip_write_image(png, size)) return true;
#endif
    char tmpl[] = "/tmp/faceforge-clip-XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < size) {
        const ssize_t n = write(fd, png + off, size - off);
        if (n <= 0) { close(fd); unlink(tmpl); return false; }
        off += static_cast<size_t>(n);
    }
    close(fd);
    bool ok = false;
    if (std::getenv("WAYLAND_DISPLAY") && have_cmd("wl-copy")) {
        ok = std::system((std::string("wl-copy --type image/png < ") + shq(tmpl)).c_str()) == 0;
    } else if (have_cmd("xclip")) {
        ok = std::system((std::string("xclip -selection clipboard -t image/png -i ") + shq(tmpl)).c_str()) == 0;
    }
    unlink(tmpl);
    return ok;
#else
    (void)png;
    (void)size;
    return false;
#endif
}

bool clipboard_get_image_png(Window* /*window*/, std::vector<uint8_t>& out) {
#if defined(__linux__)
    out.clear();
#if defined(AMUIE_HAVE_X11)
    // Prefer a direct X11 read: it enumerates TARGETS and follows INCR, which
    // covers browser clipboards that only expose image/png lazily or under a
    // non-PNG image type.
    if (std::getenv("DISPLAY") && x11_clip_read_image(out) && !out.empty()) return true;
    out.clear();
#endif
    char tmpl[] = "/tmp/faceforge-paste-XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    close(fd);
    const std::string redir = " > " + shq(tmpl) + " 2>/dev/null";
    const char* kTargets[] = {"image/png", "image/jpeg", "image/gif", "image/bmp"};
    bool ok = false;
    for (const char* target : kTargets) {
        if (std::getenv("WAYLAND_DISPLAY") && have_cmd("wl-paste")) {
            ok = std::system((std::string("wl-paste --type ") + target + " --no-newline" +
                              redir).c_str()) == 0;
        } else if (have_cmd("xclip")) {
            ok = std::system((std::string("xclip -selection clipboard -t ") + target + " -o" +
                              redir).c_str()) == 0;
        }
        if (ok) break;
    }
    if (ok) {
        FILE* f = std::fopen(tmpl, "rb");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            const long n = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (n > 0) {
                out.resize(static_cast<size_t>(n));
                const size_t got = std::fread(out.data(), 1, out.size(), f);
                out.resize(got);
            }
            std::fclose(f);
        }
    }
    unlink(tmpl);
    return ok && !out.empty();
#else
    (void)out;
    return false;
#endif
}

void clipboard_shutdown() {
#if defined(__linux__) && defined(AMUIE_HAVE_X11)
    x11_clip_owner_shutdown();
#endif
}

// ---- Drag-out (X11 XDND source) -------------------------------------------
// Dragging out of the canvas with GLFW's event pump is awkward, so the drag
// runs on a *separate* X11 connection and a hidden source window: it owns
// XdndSelection, offers the result as a file (text/uri-list) and blocks until
// the button is released. File managers and browsers accept that type, so the
// result can be dropped without saving it first. Windows and other backends
// return false (the app falls back to the clipboard).

bool drag_source_file(Window* window, const uint8_t* png, size_t size) {
#if defined(__linux__) && defined(AMUIE_HAVE_X11)
    if (!window || !window->handle || !png || size == 0) return false;
    // Materialise the PNG so the drag can offer it as a real file (text/uri-list).
    // The file must outlive the drag: targets read the URI asynchronously, after
    // XdndFinished (Firefox loads the page later, Dolphin copies via a KIO job),
    // so unlinking it before returning makes them fail with ENOENT. Keep only the
    // latest payload and drop the previous one on the next drag.
    static std::string last_drag_path;
    char tmpl[] = "/tmp/faceforge-drag-XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    size_t off = 0;
    while (off < size) {
        const ssize_t n = write(fd, png + off, size - off);
        if (n <= 0) { close(fd); unlink(tmpl); return false; }
        off += static_cast<size_t>(n);
    }
    close(fd);
    const std::string path = tmpl;
    if (!last_drag_path.empty()) unlink(last_drag_path.c_str());
    last_drag_path = path;

    Display* dpy = XOpenDisplay(nullptr);
    if (!dpy) { unlink(tmpl); return false; }
    // Xlib aborts the process on BadWindow, which is easy to hit here because
    // drag targets can vanish mid-drag. Ignore X errors for the drag and
    // restore the previous handler afterwards.
    XErrorHandler old_handler = XSetErrorHandler(+[](Display*, XErrorEvent*) { return 0; });
    const int screen = DefaultScreen(dpy);
    const ::Window root = RootWindow(dpy, screen);
    const ::Window src = XCreateSimpleWindow(dpy, root, 0, 0, 1, 1, 0, 0, 0);
    // GLFW marks the app window XdndAware to accept drops. Never target it:
    // GLFW would answer asynchronously after this source window is gone.
    const ::Window self = glfwGetX11Window(window->handle);

    const Atom a_aware = XInternAtom(dpy, "XdndAware", False);
    const Atom a_sel = XInternAtom(dpy, "XdndSelection", False);
    const Atom a_enter = XInternAtom(dpy, "XdndEnter", False);
    const Atom a_pos = XInternAtom(dpy, "XdndPosition", False);
    const Atom a_status = XInternAtom(dpy, "XdndStatus", False);
    const Atom a_leave = XInternAtom(dpy, "XdndLeave", False);
    const Atom a_drop = XInternAtom(dpy, "XdndDrop", False);
    const Atom a_finished = XInternAtom(dpy, "XdndFinished", False);
    const Atom a_action = XInternAtom(dpy, "XdndActionCopy", False);
    const Atom a_urilist = XInternAtom(dpy, "text/uri-list", False);
    const Atom a_utf8 = XInternAtom(dpy, "UTF8_STRING", False);
    const Atom a_targets = XInternAtom(dpy, "TARGETS", False);

    std::string uri = "file://";
    uri += path;
    uri += "\r\n";

    XSetSelectionOwner(dpy, a_sel, src, CurrentTime);
    XFlush(dpy);

    auto has_aware = [&](::Window w) -> bool {
        Atom type = None;
        int fmt = 0;
        unsigned long n = 0, after = 0;
        unsigned char* data = nullptr;
        const bool ok = XGetWindowProperty(dpy, w, a_aware, 0, 1, False, AnyPropertyType,
                                           &type, &fmt, &n, &after, &data) == Success &&
                        data != nullptr;
        if (data) XFree(data);
        return ok;
    };

    // Deepest window under the pointer, plus root coordinates and button mask.
    auto pick = [&](int* rx, int* ry, unsigned int* mask) -> ::Window {
        ::Window cur = root;
        ::Window child = None;
        int x = 0, y = 0, wx = 0, wy = 0;
        unsigned int m = 0;
        for (;;) {
            ::Window rr = None;
            if (!XQueryPointer(dpy, cur, &rr, &child, &x, &y, &wx, &wy, &m)) return None;
            *rx = x;
            *ry = y;
            *mask = m;
            if (child == None) break;
            cur = child;
        }
        return cur;
    };

    auto send = [&](::Window target, Atom type, long l0, long l1, long l2, long l3, long l4) {
        XEvent ev;
        std::memset(&ev, 0, sizeof(ev));
        ev.xclient.type = ClientMessage;
        ev.xclient.display = dpy;
        ev.xclient.window = target;
        ev.xclient.message_type = type;
        ev.xclient.format = 32;
        ev.xclient.data.l[0] = l0;
        ev.xclient.data.l[1] = l1;
        ev.xclient.data.l[2] = l2;
        ev.xclient.data.l[3] = l3;
        ev.xclient.data.l[4] = l4;
        XSendEvent(dpy, target, False, NoEventMask, &ev);
        XFlush(dpy);
    };

    bool accepted = false;
    bool finished = false;
    auto pump = [&]() {
        while (XPending(dpy) > 0) {
            XEvent e;
            XNextEvent(dpy, &e);
            if (e.type == ClientMessage && e.xclient.message_type == a_status &&
                e.xclient.window == src) {
                accepted = (e.xclient.data.l[1] & 1) != 0;
            } else if (e.type == ClientMessage && e.xclient.message_type == a_finished &&
                       e.xclient.window == src) {
                finished = true;
            } else if (e.type == SelectionRequest) {
                XSelectionRequestEvent* r = &e.xselectionrequest;
                XSelectionEvent se;
                std::memset(&se, 0, sizeof(se));
                se.type = SelectionNotify;
                se.display = dpy;
                se.requestor = r->requestor;
                se.selection = r->selection;
                se.target = r->target;
                se.time = r->time;
                se.property = None;
                if (r->target == a_targets) {
                    const Atom offered[3] = {a_urilist, a_utf8, XA_STRING};
                    const Atom prop = r->property != None ? r->property : a_targets;
                    XChangeProperty(dpy, r->requestor, prop, XA_ATOM, 32, PropModeReplace,
                                    reinterpret_cast<const unsigned char*>(offered), 3);
                    se.property = prop;
                } else if (r->target == a_urilist || r->target == a_utf8 || r->target == XA_STRING) {
                    const Atom prop = r->property != None ? r->property : a_urilist;
                    XChangeProperty(dpy, r->requestor, prop, r->target, 8, PropModeReplace,
                                    reinterpret_cast<const unsigned char*>(uri.c_str()),
                                    static_cast<int>(uri.size()));
                    se.property = prop;
                }
                XSendEvent(dpy, r->requestor, False, 0, reinterpret_cast<XEvent*>(&se));
                XFlush(dpy);
            }
        }
    };

    ::Window target = None;
    int last_x = -1, last_y = -1;
    for (int iter = 0; iter < 60000; ++iter) { // safety cap ~15 min
        int rx = 0, ry = 0;
        unsigned int mask = 0;
        ::Window cur = pick(&rx, &ry, &mask);
        ::Window cand = None;
        if (cur != None) {
            for (::Window w = cur; w != None && w != root; ) {
                if (has_aware(w)) { cand = w; break; }
                ::Window rr = None, parent = None;
                ::Window* kids = nullptr;
                unsigned int nkids = 0;
                if (!XQueryTree(dpy, w, &rr, &parent, &kids, &nkids)) break;
                if (kids) XFree(kids);
                w = parent;
            }
        }
        if (cand == self) cand = None;
        const long pos = ((rx & 0xFFFF) << 16) | (ry & 0xFFFF);
        if (cand != target) {
            if (target != None) send(target, a_leave, static_cast<long>(src), 0, 0, 0, 0);
            target = cand;
            accepted = false;
            if (target != None) {
                send(target, a_enter, static_cast<long>(src), (5L << 24), static_cast<long>(a_urilist), 0, 0);
                send(target, a_pos, static_cast<long>(src), 0, pos, CurrentTime, static_cast<long>(a_action));
            }
        } else if (target != None && (rx != last_x || ry != last_y)) {
            send(target, a_pos, static_cast<long>(src), 0, pos, CurrentTime, static_cast<long>(a_action));
        }
        last_x = rx;
        last_y = ry;
        pump();

        if ((mask & Button1Mask) == 0) break;
        usleep(12000);
    }

    bool dropped = false;
    if (target != None && accepted) {
        send(target, a_drop, static_cast<long>(src), 0, CurrentTime, 0, 0);
        for (int i = 0; i < 200 && !finished; ++i) { // up to ~2 s to serve the selection
            pump();
            usleep(10000);
        }
        dropped = true;
    } else if (target != None) {
        send(target, a_leave, static_cast<long>(src), 0, 0, 0, 0);
    }

    XDestroyWindow(dpy, src);
    // Drain any pending X errors (BadWindow from targets that vanished mid-drag)
    // while the ignore handler is still installed.
    XSync(dpy, False);
    XCloseDisplay(dpy);
    XSetErrorHandler(old_handler);
    // Leave the temp file in place: the target may still be reading it.
    return dropped;
#else
    (void)window;
    (void)png;
    (void)size;
    return false;
#endif
}

} // namespace platform