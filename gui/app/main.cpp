// manga_gui entry point: window/frame loop, texture lifetime, keyboard /
// clipboard / drag-drop plumbing, the comic reader (archive/folder sources
// with an LRU colorized-page cache and lookahead prefetch) and the
// background inference worker. All GPU inference runs on the worker thread
// through MangaEngine; the UI thread only snapshots jobs and uploads
// finished results as textures.

#include "ui_manga.hpp"

#include "archive_reader.hpp"
#include "backend/opengl3_backend.hpp"
#include "core/arena.hpp"
#include "core/theme.hpp"
#include "image_io.hpp"
#include "manga_engine.hpp"
#include "platform/input.hpp"
#include "platform/window.hpp"
#include "tensor.hpp"
#include "widgets/ui_widgets.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

namespace {

struct Options {
    const char* weights = nullptr;  // null = config/auto-resolve
    const char* input = nullptr;
    const char* screenshot = nullptr;
    int frames = 3;
    bool wait_idle = false;
    int width = 1280, height = 800;
    bool help = false;
};

void print_usage(const char* prog) {
    std::printf(
        "usage: %s [--weights weights/weights_fp16.bin] [--input page.png|comic.cbz|folder]\n"
        "            [--screenshot out.ppm] [--frames N] [--wait] [--size WxH]\n",
        prog);
}

Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        const auto value = [&]() -> const char* {
            return i + 1 < argc ? argv[++i] : "";
        };
        if (std::strcmp(a, "--weights") == 0) {
            o.weights = value();
        } else if (std::strcmp(a, "--input") == 0) {
            o.input = value();
        } else if (std::strcmp(a, "--screenshot") == 0) {
            o.screenshot = value();
        } else if (std::strcmp(a, "--frames") == 0) {
            o.frames = std::max(1, std::atoi(value()));
        } else if (std::strcmp(a, "--wait") == 0) {
            o.wait_idle = true;
        } else if (std::strcmp(a, "--size") == 0) {
            const char* v = value();
            int w = 0, h = 0;
            if (std::sscanf(v, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) {
                o.width = w;
                o.height = h;
            }
        } else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            o.help = true;
        }
    }
    return o;
}

struct ViewTransform {
    float dpi_x = 1.0f, dpi_y = 1.0f;
    float scale_x = 1.0f, scale_y = 1.0f;
    float logical_w = 0.0f, logical_h = 0.0f;
    float origin_x = 0.0f, origin_y = 0.0f;
    int vx = 0, vy = 0, vw = 0, vh = 0;
};

ViewTransform compute_view_transform(int fb_w, int fb_h, int win_w, int win_h) {
    ViewTransform v;
    v.dpi_x = win_w > 0 ? static_cast<float>(fb_w) / static_cast<float>(win_w) : 1.0f;
    v.dpi_y = win_h > 0 ? static_cast<float>(fb_h) / static_cast<float>(win_h) : 1.0f;
    v.vw = fb_w;
    v.vh = fb_h;
    v.scale_x = v.dpi_x;
    v.scale_y = v.dpi_y;
    v.logical_w = static_cast<float>(v.vw) / v.scale_x;
    v.logical_h = static_cast<float>(v.vh) / v.scale_y;
    return v;
}

int dispatch_commands(OpenGL3Backend& backend, UIContext& ui) {
    int drawn = 0;
    for (RenderCommand* cmd = ui.first_command; cmd; cmd = cmd->next) {
        ++drawn;
        switch (cmd->type) {
            case CMD_DRAW_RECT:
            case CMD_DRAW_RECT_ROUNDED:
                backend.draw_rect_rounded(cmd->bounds, cmd->color, cmd->corner_radius);
                break;
            case CMD_DRAW_RECT_BORDER:
                backend.draw_rect_border(cmd->bounds, cmd->border_color,
                                         cmd->corner_radius, cmd->border_width);
                break;
            case CMD_DRAW_RECT_INVERSE:
                backend.draw_rect_rounded_inverse(cmd->bounds, cmd->color,
                                                  cmd->corner_radius);
                break;
            case CMD_DRAW_TEXT:
                if (cmd->color2.a != 0) {
                    backend.draw_text_sized_gradient(cmd->text, cmd->bounds.x, cmd->bounds.y,
                                                     cmd->text_size, cmd->color, cmd->color2,
                                                     cmd->text_weight);
                } else {
                    backend.draw_text_sized(cmd->text, cmd->bounds.x, cmd->bounds.y,
                                            cmd->text_size, cmd->color, cmd->text_weight);
                }
                break;
            case CMD_SET_CLIP:
                backend.set_clip(cmd->bounds);
                break;
            case CMD_DRAW_TEXTURE:
                backend.draw_texture(cmd->texture_id, cmd->bounds, cmd->uv, cmd->color);
                break;
        }
    }
    return drawn;
}

// ---- hints sidecar persistence ---------------------------------------------
std::filesystem::path sidecar_path(const std::filesystem::path& image_path) {
    return image_path.parent_path() / (image_path.stem().string() + ".hints.json");
}

std::filesystem::path book_page_sidecar(const manga::ComicBook& book, int page) {
    char name[64];
    std::snprintf(name, sizeof(name), "page_%03d.json", page + 1);
    return book.source_path().parent_path() / (book.stem() + ".hints") / name;
}

void save_hints_file(const std::filesystem::path& path,
                     const std::vector<manga::MangaEngine::Hint>& hints) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path);
    if (!out) return;
    out << "{\"hints\":[";
    for (std::size_t i = 0; i < hints.size(); ++i) {
        const auto& h = hints[i];
        if (i != 0) out << ",";
        out << "{\"x\":" << h.x << ",\"y\":" << h.y << ",\"r\":" << int(h.r)
            << ",\"g\":" << int(h.g) << ",\"b\":" << int(h.b)
            << ",\"radius\":" << h.radius << "}";
    }
    out << "]}\n";
}

std::vector<manga::MangaEngine::Hint> load_hints_file(const std::filesystem::path& path) {
    std::vector<manga::MangaEngine::Hint> hints;
    std::ifstream in(path);
    if (!in) return hints;
    const std::string text((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
    std::size_t pos = 0;
    while (true) {
        const std::size_t begin = text.find("\"x\"", pos);
        if (begin == std::string::npos) break;
        manga::MangaEngine::Hint hint;
        int r = 255, g = 255, b = 255;
        int consumed = 0;
        const int got = std::sscanf(text.c_str() + begin,
                                    "\"x\" : %d , \"y\" : %d , \"r\" : %d , "
                                    "\"g\" : %d , \"b\" : %d , \"radius\" : %d%n",
                                    &hint.x, &hint.y, &r, &g, &b, &hint.radius, &consumed);
        if (got == 6 && consumed > 0) {
            hint.r = static_cast<std::uint8_t>(std::clamp(r, 0, 255));
            hint.g = static_cast<std::uint8_t>(std::clamp(g, 0, 255));
            hint.b = static_cast<std::uint8_t>(std::clamp(b, 0, 255));
            hints.push_back(hint);
            pos = begin + static_cast<std::size_t>(consumed);
        } else {
            break;
        }
    }
    return hints;
}

std::vector<manga::MangaEngine::Hint> load_page_hints(const manga::ComicBook& book,
                                                      int page) {
    return load_hints_file(book_page_sidecar(book, page));
}

// ---- background inference worker -------------------------------------------
struct Worker {
    struct Job {
        enum class Kind { Full, PostOnly, Page } kind = Kind::Full;
        uint64_t gen = 0;      // UI generation (Full/PostOnly/current Page)
        uint64_t nav_gen = 0;  // navigation generation (Page jobs)
        std::vector<std::uint8_t> gray;
        int w = 0, h = 0;
        std::vector<manga::MangaEngine::Hint> hints;
        bool hints_from_sidecar = false;
        manga::MangaEngine::Options opts;
        int size_index = 1;
        std::filesystem::path model_path;
        std::shared_ptr<manga::ComicBook> book;
        int page = -1;
        std::chrono::steady_clock::time_point last_change{};
    };

    struct Publication {
        bool ready = false;
        uint64_t gen = 0;
        int page = -1;
        bool was_post_only = false;
        int size_index = 1;
        manga::MangaEngine::ColorizeParams params;
        std::vector<manga::MangaEngine::Hint> hints;
        manga::MangaEngine::Image image;
        double elapsed_ms = 0.0;
        std::string error;
    };

    manga::MangaEngine& engine;
    std::thread thread;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> queue_;
    bool stop = false;
    bool running_ = false;
    uint64_t latest_gen_ = 0;
    int running_page_ = -1;  // page of the job currently executing, if any
    std::string last_error_;
    double last_full_ms_ = 0.0, last_post_ms_ = 0.0;
    Publication pub_;
    std::atomic<uint64_t> nav_gen_{0};
    std::uint8_t* pinned_ = nullptr;
    static constexpr std::size_t kPinnedCapacity = 64ull * 1024 * 1024;

    explicit Worker(manga::MangaEngine& eng) : engine(eng) {
        CUDA_CHECK(cudaMallocHost(&pinned_, kPinnedCapacity));
        thread = std::thread([this]() { loop(); });
    }
    ~Worker() { stop_and_join(); }
    void stop_and_join() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
        if (pinned_ != nullptr) {
            cudaFreeHost(pinned_);
            pinned_ = nullptr;
        }
    }
    void set_nav_generation(uint64_t v) {
        nav_gen_.store(v);
        cv.notify_all();
    }
    bool busy() {
        std::lock_guard<std::mutex> lock(mutex);
        return running_ || !queue_.empty();
    }

    static manga::MangaEngine::Options snapshot_opts(const UiState& st) {
        static constexpr int kSizes[4] = {384, 576, 768, 1024};
        manga::MangaEngine::Options o;
        o.max_long_side = kSizes[std::clamp(st.size_index, 0, 3)];
        o.params.black_point = st.pre_black;
        o.params.white_point = st.pre_white;
        o.params.gamma = st.pre_gamma;
        o.params.lab_intensity = st.lab_intensity;
        o.params.ink_strength = st.ink_strength;
        o.params.color_hold = st.color_hold;
        o.params.vibrance = st.vibrance;
        o.params.anime4k_strength = st.anime4k_strength;
        o.params.upscale_factor = st.upscale2x ? 2 : 1;
        return o;
    }
    std::filesystem::path model_path_for(const UiState& st) {
        if (st.models.empty() || st.model_index < 0 ||
            st.model_index >= static_cast<int>(st.models.size())) {
            return engine.weights_path();
        }
        return st.models[static_cast<std::size_t>(st.model_index)];
    }

    void post_full(UiState& st, bool force) {
        Job job;
        job.kind = Job::Kind::Full;
        job.page = st.page_index;
        job.size_index = st.size_index;
        job.gray = st.gray;
        job.w = st.img_w;
        job.h = st.img_h;
        job.hints = st.hints;
        job.opts = snapshot_opts(st);
        job.model_path = model_path_for(st);
        {
            std::lock_guard<std::mutex> lock(mutex);
            job.gen = ++st.generation;
            latest_gen_ = job.gen;
            job.last_change = force ? std::chrono::steady_clock::now() -
                                          std::chrono::seconds(1)
                                    : std::chrono::steady_clock::now();
            queue_.clear();
            queue_.push_front(std::move(job));
        }
        cv.notify_all();
    }

    void post_postonly(UiState& st) {
        Job job;
        job.kind = Job::Kind::PostOnly;
        job.page = st.page_index;
        job.size_index = st.size_index;
        job.w = st.img_w;
        job.h = st.img_h;
        job.opts = snapshot_opts(st);
        job.model_path = model_path_for(st);
        // Gray/hints are only needed for the full-forward fallback.
        if (!engine.has_cached_result() ||
            engine.cached_image_size() != std::pair<int, int>{st.img_w, st.img_h}) {
            job.gray = st.gray;
            job.hints = st.hints;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            job.gen = ++st.generation;
            latest_gen_ = job.gen;
            job.last_change = std::chrono::steady_clock::now();
            queue_.erase(std::remove_if(queue_.begin(), queue_.end(),
                                         [](const Job& j) {
                                             return j.kind == Job::Kind::PostOnly;
                                         }),
                         queue_.end());
            queue_.push_front(std::move(job));
        }
        cv.notify_all();
    }

    void post_page(UiState& st, int page, bool current) {
        Job job;
        job.kind = Job::Kind::Page;
        job.page = page;
        job.size_index = st.size_index;
        job.book = st.book;
        job.opts = snapshot_opts(st);
        job.model_path = model_path_for(st);
        job.nav_gen = nav_gen_.load();
        job.last_change = std::chrono::steady_clock::now();
        if (current) {
            job.gen = ++st.generation;
            job.hints = st.hints;
            std::lock_guard<std::mutex> lock(mutex);
            latest_gen_ = job.gen;
            queue_.erase(std::remove_if(queue_.begin(), queue_.end(),
                                         [](const Job& j) {
                                             return j.kind == Job::Kind::Page;
                                         }),
                         queue_.end());
            queue_.push_front(std::move(job));
        } else {
            job.hints_from_sidecar = true;
            std::lock_guard<std::mutex> lock(mutex);
            if (running_page_ == page) return;
            for (const Job& queued : queue_) {
                if (queued.kind == Job::Kind::Page && queued.page == page) return;
            }
            if (queue_.size() >= 6) return;
            queue_.push_back(std::move(job));
        }
        cv.notify_all();
    }

    void loop() {
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                while (!stop) {
                    if (queue_.empty()) {
                        cv.wait(lock);
                        continue;
                    }
                    Job& front = queue_.front();
                    if (front.kind == Job::Kind::Page &&
                        front.nav_gen != nav_gen_.load()) {
                        queue_.pop_front();  // cancelled by navigation
                        continue;
                    }
                    if (front.kind != Job::Kind::Page) {
                        const auto deadline =
                            front.last_change + std::chrono::milliseconds(120);
                        if (std::chrono::steady_clock::now() < deadline) {
                            cv.wait_until(lock, deadline);
                            continue;
                        }
                    }
                    break;
                }
                if (stop) return;
                if (queue_.empty()) continue;
                job = std::move(queue_.front());
                queue_.pop_front();
                running_ = true;
                running_page_ = job.page;
            }

            std::string error;
            manga::MangaEngine::Image out;
            const auto job_start = std::chrono::steady_clock::now();
            bool effective_post = false;
            const bool can_post =
                job.kind != Job::Kind::Page && engine.has_cached_result() &&
                engine.cached_image_size() == std::pair<int, int>{job.w, job.h};
            if (job.kind == Job::Kind::PostOnly && can_post) {
                out = engine.reapply_post(job.opts.params, &error);
                effective_post = !out.rgba.empty();
            } else {
                if (engine.weights_path() != job.model_path) {
                    engine.load_weights(job.model_path, &error);
                }
                if (error.empty()) {
                    if (job.kind == Job::Kind::Page) {
                        const std::vector<std::uint8_t> bytes =
                            job.book->read_page_bytes(static_cast<std::size_t>(job.page));
                        if (job.hints_from_sidecar) {
                            job.hints = load_page_hints(*job.book, job.page);
                        }
                        int pw = 0, ph = 0;
                        if (manga::decode_gray_from_memory(bytes.data(), bytes.size(), "",
                                                           pinned_, kPinnedCapacity, pw,
                                                           ph, error)) {
                            out = engine.colorize_gray(pinned_, pw, ph, job.hints,
                                                       job.opts, &error);
                        }
                    } else {
                        out = engine.colorize_gray(job.gray.data(), job.w, job.h,
                                                   job.hints, job.opts, &error);
                    }
                }
            }
            const double job_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - job_start)
                                      .count();
            {
                std::lock_guard<std::mutex> lock(mutex);
                running_ = false;
                running_page_ = -1;
                if (effective_post) {
                    last_post_ms_ = job_ms;
                } else {
                    last_full_ms_ = job_ms;
                }
                if (!error.empty()) last_error_ = error;
                if (!out.rgba.empty()) {
                    pub_.ready = true;
                    pub_.gen = job.gen;
                    pub_.page = job.page;
                    pub_.was_post_only = effective_post;
                    pub_.size_index = job.size_index;
                    pub_.params = job.opts.params;
                    pub_.hints = job.hints;
                    pub_.image = std::move(out);
                    pub_.elapsed_ms = job_ms;
                    pub_.error = error;
                }
            }
            cv.notify_all();
        }
    }
};

// ---- GUI configuration (persisted in XDG_CONFIG_HOME) -----------------------
struct GuiConfig {
    std::string weights;
    int size_index = 1;
    float lab_intensity = 1.0f;
};

std::filesystem::path gui_config_path() {
    const char* xdg = std::getenv("XDG_CONFIG_HOME");
    std::filesystem::path base =
        (xdg != nullptr && *xdg != '\0')
            ? std::filesystem::path(xdg)
            : std::filesystem::path(std::getenv("HOME") != nullptr
                                        ? std::getenv("HOME")
                                        : ".") /
                  ".config";
    return base / "manga_colorizer" / "gui.ini";
}

GuiConfig load_gui_config() {
    GuiConfig cfg;
    std::ifstream in(gui_config_path());
    if (!in) return cfg;
    std::string line;
    while (std::getline(in, line)) {
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string value = line.substr(eq + 1);
        if (key == "weights") {
            cfg.weights = value;
        } else if (key == "size_index") {
            cfg.size_index = std::clamp(std::atoi(value.c_str()), 0, 3);
        } else if (key == "lab_intensity") {
            cfg.lab_intensity =
                std::clamp(static_cast<float>(std::atof(value.c_str())), 0.0f, 1.0f);
        }
    }
    return cfg;
}

void save_gui_config(const GuiConfig& cfg) {
    const std::filesystem::path path = gui_config_path();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path);
    if (!out) return;
    out << "weights=" << cfg.weights << "\n";
    out << "size_index=" << cfg.size_index << "\n";
    out << "lab_intensity=" << cfg.lab_intensity << "\n";
}

bool hints_equal(const std::vector<manga::MangaEngine::Hint>& a,
                 const std::vector<manga::MangaEngine::Hint>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].x != b[i].x || a[i].y != b[i].y || a[i].r != b[i].r ||
            a[i].g != b[i].g || a[i].b != b[i].b || a[i].radius != b[i].radius) {
            return false;
        }
    }
    return true;
}

bool cache_key_matches(const PageCacheEntry& entry, const UiState& st, int page) {
    return entry.page == page && entry.size_index == st.size_index &&
           entry.pre_black == st.pre_black && entry.pre_white == st.pre_white &&
           entry.pre_gamma == st.pre_gamma &&
           entry.lab_intensity == st.lab_intensity &&
           entry.ink_strength == st.ink_strength &&
           entry.color_hold == st.color_hold && entry.vibrance == st.vibrance &&
           entry.anime4k_strength == st.anime4k_strength &&
           entry.upscale_factor == (st.upscale2x ? 2 : 1) &&
           hints_equal(entry.hints, st.hints);
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    if (options.help) {
        print_usage(argv[0]);
        return 0;
    }

    platform::WindowDesc desc;
    desc.width = options.width;
    desc.height = options.height;
    desc.title = "Manga Colorizer";
    desc.undecorated = false;
    desc.resizable = true;
    desc.center = true;
    platform::Window* window = platform::create(desc);
    if (window == nullptr) {
        std::fprintf(stderr, "failed to create window\n");
        return 1;
    }

    OpenGL3Backend backend;
    backend.init();

    // Frame arena + UI state first: on engine-load failure the app stays up
    // and opens the Settings overlay instead of exiting (see below).
    Arena frame_arena = Arena::create(8 * 1024 * 1024);
    UiState state;
    GuiConfig gui_config = load_gui_config();
    state.size_index = gui_config.size_index;
    state.lab_intensity = gui_config.lab_intensity;

    std::filesystem::path initial_weights;
    if (options.weights != nullptr) {
        initial_weights = options.weights;
    } else if (!gui_config.weights.empty()) {
        initial_weights = gui_config.weights;
    } else {
        initial_weights = manga::MangaEngine::resolve_weights_path("");
    }
    std::snprintf(state.weights_buf, sizeof(state.weights_buf), "%s",
                  initial_weights.string().c_str());

    std::unique_ptr<manga::MangaEngine> engine_ptr;
    std::unique_ptr<Worker> worker_ptr;
    const auto ensure_engine = [&](const std::filesystem::path& path) -> bool {
        if (engine_ptr) return true;
        try {
            engine_ptr = std::make_unique<manga::MangaEngine>(path);
        } catch (const std::exception& e) {
            state.engine_error = e.what();
            state.engine_loaded = false;
            return false;
        }
        worker_ptr = std::make_unique<Worker>(*engine_ptr);
        state.engine_loaded = true;
        state.engine_error.clear();
        return true;
    };
    if (!ensure_engine(initial_weights)) {
        std::fprintf(stderr, "engine load failed (opening Settings): %s\n",
                     state.engine_error.c_str());
        state.show_settings = true;
        state.status = "Engine not loaded - fix the weights path in Settings";
    }

    UIContext ui;
    ui.theme = &theme_faceforge();

    // Model list: every weights/*.bin next to the active weights file.
    const auto refresh_models = [&](const std::filesystem::path& active) {
        std::filesystem::path dir = active.parent_path();
        if (dir.empty()) dir = ".";
        state.models = manga::MangaEngine::discover_models(dir);
        state.model_labels.clear();
        int found = -1;
        for (std::size_t i = 0; i < state.models.size(); ++i) {
            state.model_labels.push_back(state.models[i].filename().string());
            if (state.models[i] == active) found = static_cast<int>(i);
        }
        if (found < 0) {
            state.models.push_back(active);
            state.model_labels.push_back(active.filename().string());
            found = static_cast<int>(state.models.size()) - 1;
        }
        state.model_index = found;
    };
    refresh_models(engine_ptr ? engine_ptr->weights_path() : initial_weights);

    // Pinned staging buffer for decode/upload paths.
    std::uint8_t* pinned_in = nullptr;
    constexpr std::size_t kPinnedCapacity = 64ull * 1024 * 1024;
    CUDA_CHECK(cudaMallocHost(&pinned_in, kPinnedCapacity));

    const auto upload_to_texture = [&](const std::uint8_t* rgba, int w, int h) {
        return backend.create_texture_rgba(rgba, w, h, w * 4);
    };

    // Loads a decoded grayscale page into the state + base texture.
    const auto load_gray_into_state = [&](const std::uint8_t* gray, int w, int h) {
        state.gray.assign(gray, gray + static_cast<std::size_t>(w) * h);
        state.img_w = w;
        state.img_h = h;
        state.selected_hint = -1;
        state.drag_hint = -1;
        state.zoom = 1.0f;
        state.pan_x = state.pan_y = 0.0f;
        state.has_result = false;
        state.undo_stack.clear();
        state.redo_stack.clear();
        if (state.base_tex != 0) backend.destroy_texture(state.base_tex);
        if (state.result_tex != 0) backend.destroy_texture(state.result_tex);
        state.result_tex = 0;
        std::vector<std::uint8_t> rgba(static_cast<std::size_t>(w) * h * 4);
        for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
            rgba[i * 4 + 0] = rgba[i * 4 + 1] = rgba[i * 4 + 2] = gray[i];
            rgba[i * 4 + 3] = 255;
        }
        state.base_tex = upload_to_texture(rgba.data(), w, h);
    };

    const auto schedule_prefetch = [&](int page) {
        if (!worker_ptr || !state.book || page < 0 ||
            page >= static_cast<int>(state.book->page_count())) {
            return;
        }
        for (const PageCacheEntry& entry : state.page_cache) {
            if (entry.page == page && entry.size_index == state.size_index &&
                entry.pre_black == state.pre_black &&
                entry.pre_white == state.pre_white && entry.pre_gamma == state.pre_gamma &&
                entry.lab_intensity == state.lab_intensity &&
                entry.ink_strength == state.ink_strength &&
                entry.color_hold == state.color_hold &&
                entry.vibrance == state.vibrance &&
                entry.anime4k_strength == state.anime4k_strength &&
                entry.upscale_factor == (state.upscale2x ? 2 : 1)) {
                return;  // already cached with these parameters
            }
        }
        worker_ptr->post_page(state, page, /*current=*/false);
    };
    const auto schedule_prefetches = [&]() {
        if (!state.book) return;
        schedule_prefetch(state.page_index + 1);
        schedule_prefetch(state.page_index + 2);
    };

    // Displays a cached page image (texture already may exist for it).
    const auto display_image = [&](const manga::MangaEngine::Image& image) {
        if (state.result_tex != 0) backend.destroy_texture(state.result_tex);
        state.result_tex = upload_to_texture(image.rgba.data(), image.w, image.h);
        state.result = image;
        state.has_result = state.result_tex != 0;
    };

    // Comic reader navigation (book mode). Defined as a std::function-free
    // recursive-free lambda via a pointer-like holder pattern: plain lambda
    // capturing itself through a std::function is avoided by inlining the
    // body at each call site through this helper object.
    const auto navigate_to = [&](int page) {
        if (!state.book || state.book->page_count() == 0) return;
        page = std::clamp(page, 0, static_cast<int>(state.book->page_count()) - 1);
        if (page == state.page_index && state.img_w > 0) return;
        state.page_index = page;
        const uint64_t nav = ++state.nav_generation;
        if (worker_ptr) worker_ptr->set_nav_generation(nav);
        std::string error;
        int w = 0, h = 0;
        const std::vector<std::uint8_t> bytes = state.book->read_page_bytes(
            static_cast<std::size_t>(page));
        if (!manga::decode_gray_from_memory(bytes.data(), bytes.size(), "", pinned_in,
                                             kPinnedCapacity, w, h, error)) {
            state.status = "Cannot decode page: " + error;
            state.status_is_error = true;
            return;
        }
        state.current_path = state.book->source_path();
        load_gray_into_state(pinned_in, w, h);
        state.hints = load_page_hints(*state.book, page);
        state.sidecar_dirty = false;
        state.status = "Page " + std::to_string(page + 1) + " / " +
                       std::to_string(state.book->page_count());
        state.status_is_error = false;
        // Cache hit? Display immediately and prefetch ahead.
        for (std::size_t i = 0; i < state.page_cache.size(); ++i) {
            if (cache_key_matches(state.page_cache[i], state, page)) {
                PageCacheEntry entry = std::move(state.page_cache[i]);
                state.page_cache.erase(state.page_cache.begin() +
                                       static_cast<long>(i));
                display_image(entry.image);
                entry.image = state.result;
                state.page_cache.insert(state.page_cache.begin(), std::move(entry));
                state.applied_generation = state.generation;
                state.dirty_unapplied = false;
                state.status = "Colorized (cache) - page " +
                               std::to_string(page + 1);
                schedule_prefetches();
                return;
            }
        }
        if (worker_ptr) {
            worker_ptr->post_page(state, page, /*current=*/true);
            schedule_prefetches();
        }
    };

    const auto open_book = [&](const std::filesystem::path& path) {
        std::shared_ptr<manga::ComicBook> book;
        try {
            book = std::make_shared<manga::ComicBook>(path);
        } catch (const std::exception& e) {
            state.status = std::string("Cannot open comic: ") + e.what();
            state.status_is_error = true;
            return;
        }
        state.book = book;
        state.page_cache.clear();
        state.page_index = -1;
        state.current_path = path;
        navigate_to(0);
    };

    const auto open_gray = [&](const std::uint8_t* gray, int w, int h,
                               const std::filesystem::path& path) {
        state.book.reset();
        state.page_index = -1;
        state.page_cache.clear();
        load_gray_into_state(gray, w, h);
        state.current_path = path;
        state.hints = load_hints_file(sidecar_path(path));
        state.status = "Loaded " + path.filename().string();
        state.status_is_error = false;
        state.hints_changed = true;
    };
    const auto open_file = [&](const std::filesystem::path& path) {
        if (manga::is_comic_archive_path(path) ||
            std::filesystem::is_directory(path)) {
            open_book(path);
            return;
        }
        std::string error;
        int w = 0, h = 0;
        if (!manga::decode_gray_to_buffer(path, pinned_in, kPinnedCapacity, w, h, error)) {
            state.status = "Cannot decode: " + error;
            state.status_is_error = true;
            return;
        }
        open_gray(pinned_in, w, h, path);
    };

    if (options.input != nullptr) open_file(options.input);

    bool prev_mouse_down = false, prev_mouse_right_down = false;
    bool prev_c = false, prev_v = false, prev_o = false, prev_s = false, prev_comma = false,
         prev_e = false, prev_z = false, prev_y = false;
    bool prev_1 = false, prev_2 = false, prev_3 = false, prev_i = false, prev_h = false,
         prev_f = false, prev_b = false;
    bool prev_right = false, prev_left = false, prev_pgdn = false, prev_pgup = false,
         prev_home = false, prev_end = false;
    double prev_time = platform::time_seconds();
    int frame = 0;

    while (!platform::should_close(window)) {
        platform::poll_events();
        platform::feed_ui_input(window, &ui);

        // Keyboard shortcuts (only when no text field owns the keyboard).
        const bool ctrl = ui.input.key_ctrl != 0;
        const auto edge = [&](int key, bool& prev) {
            const bool down = platform::key_raw_down(window, key);
            const bool hit = down && !prev;
            prev = down;
            return hit;
        };
        const bool c_hit = edge(GLFW_KEY_C, prev_c);
        const bool v_hit = edge(GLFW_KEY_V, prev_v);
        const bool o_hit = edge(GLFW_KEY_O, prev_o);
        const bool s_hit = edge(GLFW_KEY_S, prev_s);
        const bool comma_hit = edge(GLFW_KEY_COMMA, prev_comma);
        const bool e_hit = edge(GLFW_KEY_E, prev_e);
        if (comma_hit && ctrl) state.settings_open_requested = true;
        if (e_hit && ctrl) state.apply_requested = true;
        if (ui.input.focused_id == 0 && ctrl) {
            if (c_hit) state.copy_requested = true;
            if (v_hit) state.paste_requested = true;
            if (o_hit) state.open_requested = true;
            if (s_hit) state.save_requested = true;
        }
        const bool b_hit = edge(GLFW_KEY_B, prev_b);
        if (b_hit) state.tool = UiState::Tool::Brush;
        if (edge(GLFW_KEY_1, prev_1)) state.view_mode = 0;
        if (edge(GLFW_KEY_2, prev_2)) state.view_mode = 1;
        if (edge(GLFW_KEY_3, prev_3)) state.view_mode = 2;
        if (edge(GLFW_KEY_I, prev_i)) state.tool = UiState::Tool::Picker;
        if (edge(GLFW_KEY_H, prev_h)) state.show_hints = !state.show_hints;
        if (edge(GLFW_KEY_F, prev_f)) {
            state.fit_mode = state.fit_mode == 0 ? 1 : 0;
            state.zoom = 1.0f;
            state.pan_x = state.pan_y = 0.0f;
        }
        if (ctrl && ui.input.focused_id == 0) {
            if (edge(GLFW_KEY_Z, prev_z)) hints_undo(state);
            if (edge(GLFW_KEY_Y, prev_y)) hints_redo(state);
        }
        state.space_down = platform::key_raw_down(window, GLFW_KEY_SPACE);
        if (state.book) {
            const bool next_key = edge(GLFW_KEY_RIGHT, prev_right) ||
                                  edge(GLFW_KEY_PAGE_DOWN, prev_pgdn);
            const bool prev_key = edge(GLFW_KEY_LEFT, prev_left) ||
                                  edge(GLFW_KEY_PAGE_UP, prev_pgup);
            if (next_key) {
                navigate_to(state.page_index + (state.reading_rtl ? -1 : 1));
            }
            if (prev_key) {
                navigate_to(state.page_index + (state.reading_rtl ? 1 : -1));
            }
            if (edge(GLFW_KEY_HOME, prev_home)) navigate_to(0);
            if (edge(GLFW_KEY_END, prev_end)) {
                navigate_to(static_cast<int>(state.book->page_count()) - 1);
            }
        }
        if (state.nav_target >= 0) {
            const int target = state.nav_target;
            state.nav_target = -1;
            navigate_to(target);
        }

        if (ui.input.dropped_count > 0) {
            for (int i = 0; i < ui.input.dropped_count; ++i) {
                const char* path = ui.input.dropped_files[i];
                if (path != nullptr && *path != '\0') {
                    open_file(path);
                    break;
                }
            }
        }
        {
            std::vector<std::vector<std::uint8_t>> image_drops;
            if (platform::poll_image_drops(window, image_drops) > 0) {
                for (auto& bytes : image_drops) {
                    if (bytes.empty()) continue;
                    std::string err;
                    int w = 0, h = 0;
                    if (manga::decode_gray_from_memory(bytes.data(), bytes.size(), "",
                                                       pinned_in, kPinnedCapacity, w, h,
                                                       err)) {
                        open_gray(pinned_in, w, h, {});
                        break;
                    }
                }
            }
        }

        // Sidecar persistence for hint edits.
        if (state.sidecar_dirty) {
            if (state.book && state.page_index >= 0) {
                save_hints_file(book_page_sidecar(*state.book, state.page_index),
                                state.hints);
            } else if (!state.current_path.empty()) {
                save_hints_file(sidecar_path(state.current_path), state.hints);
            }
            state.sidecar_dirty = false;
        }

        // Explicit Apply (button / Ctrl+E): force an immediate job (full
        // when hints/pre changed, post-only when only finish sliders moved).
        if (state.apply_requested && state.img_w > 0 && worker_ptr) {
            state.apply_requested = false;
            state.post_changed = false;
            state.dirty_unapplied = false;
            const bool full_job = state.hints_changed || state.needs_full || !state.auto_apply;
            state.needs_full = false;
            state.last_job_hint_count = static_cast<int>(state.hints.size());
            state.status =
                state.hints.empty()
                    ? "Colorizing (no hints)..."
                    : "Colorizing (" + std::to_string(state.hints.size()) + " hints)...";
            if (full_job) {
                worker_ptr->post_full(state, /*force=*/true);
            } else {
                worker_ptr->post_postonly(state);
            }
            state.hints_changed = false;
        } else if (state.img_w > 0 && worker_ptr && !state.auto_apply) {
            // Manual mode: edits only accumulate until Apply is pressed.
            if (state.hints_changed) state.needs_full = true;
            if (state.hints_changed || state.post_changed) {
                state.dirty_unapplied = true;
            }
            state.hints_changed = false;
            state.post_changed = false;
        } else if (state.img_w > 0 && worker_ptr && state.auto_apply) {
            if (state.post_changed && !state.hints_changed) {
                worker_ptr->post_postonly(state);
                state.post_changed = false;
            } else if (state.hints_changed) {
                state.last_job_hint_count = static_cast<int>(state.hints.size());
                state.status =
                    state.hints.empty()
                        ? "Colorizing (no hints)..."
                        : "Colorizing (" + std::to_string(state.hints.size()) +
                              " hints)...";
                worker_ptr->post_full(state, /*force=*/false);
                state.hints_changed = false;
                state.post_changed = false;
            }
        }
        state.inference_busy = worker_ptr && worker_ptr->busy();

        // Publish a finished result into a texture (UI thread owns GL) and
        // insert it into the LRU page cache.
        if (worker_ptr) {
            bool have_result = false;
            Worker::Publication pub;
            std::string worker_error;
            {
                std::lock_guard<std::mutex> lock(worker_ptr->mutex);
                if (worker_ptr->pub_.ready) {
                    pub = std::move(worker_ptr->pub_);
                    worker_ptr->pub_ = Worker::Publication{};
                    have_result = true;
                }
                worker_error = worker_ptr->last_error_;
                state.inference_ms = worker_ptr->last_full_ms_;
                state.post_ms = worker_ptr->last_post_ms_;
            }
            if (have_result) {
                double sampled_sat = 0.0;
                {
                    double sat_sum = 0.0;
                    const std::size_t px = pub.image.rgba.size() / 4;
                    for (std::size_t si = 0; si < px; si += 997) {
                        const int r = pub.image.rgba[si * 4], g = pub.image.rgba[si * 4 + 1],
                                  b = pub.image.rgba[si * 4 + 2];
                        sat_sum += std::max({r, g, b}) - std::min({r, g, b});
                    }
                    sampled_sat = px ? sat_sum / std::ceil((double)px / 997.0) : 0.0;
                    std::fprintf(stderr,
                                 "[gui-publish] gen=%llu page=%d dims=%dx%d sampled_sat=%.2f\n",
                                 (unsigned long long)pub.gen, pub.page, pub.image.w,
                                 pub.image.h, sampled_sat);
                }
                // Insert into the LRU cache (keyed by page + full snapshot).
                PageCacheEntry entry;
                entry.page = pub.page;
                entry.size_index = pub.size_index;
                entry.pre_black = pub.params.black_point;
                entry.pre_white = pub.params.white_point;
                entry.pre_gamma = pub.params.gamma;
                entry.lab_intensity = pub.params.lab_intensity;
                entry.ink_strength = pub.params.ink_strength;
                entry.color_hold = pub.params.color_hold;
                entry.vibrance = pub.params.vibrance;
                entry.anime4k_strength = pub.params.anime4k_strength;
                entry.upscale_factor = pub.params.upscale_factor;
                entry.hints = pub.hints;
                const bool matches_current =
                    pub.page == state.page_index &&
                    entry.size_index == state.size_index &&
                    entry.pre_black == state.pre_black &&
                    entry.pre_white == state.pre_white &&
                    entry.pre_gamma == state.pre_gamma &&
                    entry.lab_intensity == state.lab_intensity &&
                    entry.ink_strength == state.ink_strength &&
                    entry.color_hold == state.color_hold &&
                    entry.vibrance == state.vibrance &&
                    entry.anime4k_strength == state.anime4k_strength &&
                    entry.upscale_factor == (state.upscale2x ? 2 : 1) &&
                    hints_equal(entry.hints, state.hints) &&
                    (pub.gen == 0 || pub.gen == state.generation);
                entry.image = pub.image;  // copy for the cache
                state.page_cache.erase(
                    std::remove_if(state.page_cache.begin(), state.page_cache.end(),
                                   [&](const PageCacheEntry& e) {
                                       return e.page == entry.page &&
                                              e.size_index == entry.size_index &&
                                              e.pre_black == entry.pre_black &&
                                              e.pre_white == entry.pre_white &&
                                              e.pre_gamma == entry.pre_gamma &&
                                              e.lab_intensity == entry.lab_intensity &&
                                              e.ink_strength == entry.ink_strength &&
                                              e.color_hold == entry.color_hold &&
                                              e.vibrance == entry.vibrance &&
                                              e.anime4k_strength ==
                                                  entry.anime4k_strength &&
                                              e.upscale_factor ==
                                                  entry.upscale_factor &&
                                              hints_equal(e.hints, entry.hints);
                                   }),
                    state.page_cache.end());
                state.page_cache.insert(state.page_cache.begin(), std::move(entry));
                if (state.page_cache.size() > 5) state.page_cache.pop_back();

                if (matches_current) {
                    display_image(pub.image);
                    if (state.has_result) {
                        state.applied_generation =
                            pub.gen != 0 ? pub.gen : state.generation;
                        state.dirty_unapplied = false;
                        if (sampled_sat < 0.5) {
                            state.status =
                                "Sin color en el resultado: revisa Intensidad LAB o los hints";
                            state.status_is_error = true;
                        } else {
                            state.status_is_error = false;
                            state.status =
                                state.last_job_hint_count <= 0
                                    ? "Colorized (no hints)"
                                    : "Colorized (" +
                                          std::to_string(state.last_job_hint_count) +
                                          " hints)";
                        }
                    } else {
                        std::fprintf(stderr, "result texture upload failed\n");
                        state.status =
                            "Error: result texture upload failed (GPU out of memory?)";
                        state.status_is_error = true;
                    }
                    schedule_prefetches();
                }
            } else if (!worker_error.empty()) {
                state.status = "Inference failed: " + worker_error;
                state.status_is_error = true;
                std::lock_guard<std::mutex> lock(worker_ptr->mutex);
                worker_ptr->last_error_.clear();
            }
        }

        // One-shot requests from the screen (buttons / shortcuts).
        if (state.open_requested) {
            state.open_requested = false;
            const std::string path = platform::open_file_dialog(
                "Open manga page / comic", "*.png *.jpg *.jpeg *.webp *.cbz *.cbr *.zip *.rar *.7z", "");
            if (!path.empty()) open_file(path);
        }
        if (state.paste_requested) {
            state.paste_requested = false;
            std::vector<std::uint8_t> png;
            if (!platform::clipboard_get_image_png(window, png) || png.empty()) {
                state.status = "Clipboard has no image";
                state.status_is_error = true;
            } else {
                std::string err;
                int w = 0, h = 0;
                if (manga::decode_gray_from_memory(png.data(), png.size(), ".png",
                                                   pinned_in, kPinnedCapacity, w, h, err)) {
                    open_gray(pinned_in, w, h, {});
                } else {
                    state.status = "Cannot decode clipboard image: " + err;
                    state.status_is_error = true;
                }
            }
        }
        if (state.copy_requested) {
            state.copy_requested = false;
            if (state.has_result) {
                const int rw = state.result.w, rh = state.result.h;
                std::vector<std::uint8_t> bgr(
                    static_cast<std::size_t>(rw) * rh * 3);
                for (std::size_t i = 0; i < bgr.size() / 3; ++i) {
                    bgr[i * 3 + 0] = state.result.rgba[i * 4 + 2];
                    bgr[i * 3 + 1] = state.result.rgba[i * 4 + 1];
                    bgr[i * 3 + 2] = state.result.rgba[i * 4 + 0];
                }
                std::vector<std::uint8_t> png;
                std::string err;
                if (manga::encode_bgr_to_memory(bgr.data(), rw, rh,
                                                "png", 92, png, err) &&
                    platform::clipboard_set_image_png(window, png.data(), png.size())) {
                    state.status = "Copied result to clipboard";
                    state.status_is_error = false;
                } else {
                    state.status = "Clipboard copy failed: " + err;
                    state.status_is_error = true;
                }
            }
        }
        if (state.save_requested) {
            state.save_requested = false;
            if (state.has_result) {
                const std::string path = platform::save_file_dialog(
                    "Save colorized page", "*.png *.jpg *.webp", "",
                    (state.current_path.stem().string() + "_color.png").c_str());
                if (!path.empty()) {
                    std::string err;
                    if (manga::MangaEngine::save_image(state.result, path, 92, &err)) {
                        state.status = "Saved " + path;
                        state.status_is_error = false;
                    } else {
                        state.status = "Save failed: " + err;
                        state.status_is_error = true;
                    }
                }
            }
        }

        // Settings overlay actions (browse / open / apply).
        if (state.settings_browse_requested) {
            state.settings_browse_requested = false;
            std::filesystem::path current = state.weights_buf;
            std::string initial = current.parent_path().string();
            if (!initial.empty() && initial.back() != '/') initial += "/";
            const std::string chosen =
                platform::open_file_dialog("Select weights file", "*.bin", initial.c_str());
            if (!chosen.empty()) {
                std::snprintf(state.weights_buf, sizeof(state.weights_buf), "%s",
                              chosen.c_str());
            }
        }
        if (state.settings_open_requested) {
            state.settings_open_requested = false;
            state.show_settings = true;
            const std::filesystem::path current =
                engine_ptr ? engine_ptr->weights_path()
                           : std::filesystem::path(state.weights_buf);
            std::snprintf(state.weights_buf, sizeof(state.weights_buf), "%s",
                          current.string().c_str());
        }
        if (state.settings_apply_requested) {
            state.settings_apply_requested = false;
            std::filesystem::path target = state.weights_buf;
            if (!std::filesystem::exists(target)) {
                target = manga::MangaEngine::resolve_weights_path(target);
            }
            if (!std::filesystem::exists(target)) {
                state.engine_error = "weights file not found: " + target.string();
            } else {
                GuiConfig new_cfg;
                new_cfg.weights = target.string();
                new_cfg.size_index = state.size_index;
                new_cfg.lab_intensity = state.lab_intensity;
                save_gui_config(new_cfg);
                gui_config = new_cfg;
                state.engine_error.clear();
                if (!engine_ptr) {
                    if (ensure_engine(target)) {
                        state.show_settings = false;
                        state.status = "Engine loaded: " + target.filename().string();
                        state.status_is_error = false;
                        refresh_models(target);
                        if (state.img_w > 0) state.hints_changed = true;
                    }
                } else {
                    refresh_models(target);
                    state.show_settings = false;
                    if (state.img_w > 0) state.hints_changed = true;
                }
            }
        }

        int fb_w = 0, fb_h = 0, win_w = 0, win_h = 0;
        platform::get_framebuffer_size(window, &fb_w, &fb_h);
        platform::get_window_size(window, &win_w, &win_h);
        if (fb_w <= 0 || fb_h <= 0) continue;

        const ViewTransform view = compute_view_transform(fb_w, fb_h, win_w, win_h);
        double mx = 0.0, my = 0.0;
        platform::get_cursor(window, &mx, &my);
        const double scroll = platform::scroll_poll(window);
        const bool mouse_down = platform::mouse_down(window);
        const bool mouse_clicked = mouse_down && !prev_mouse_down;
        const bool mouse_released = !mouse_down && prev_mouse_down;
        prev_mouse_down = mouse_down;
        const bool mouse_right_down = platform::mouse_right_down(window);
        const bool mouse_right_clicked = mouse_right_down && !prev_mouse_right_down;
        prev_mouse_right_down = mouse_right_down;
        const bool mouse_middle_down = platform::mouse_middle_down(window);
        const double now = platform::time_seconds();
        const float dt = static_cast<float>(std::clamp(now - prev_time, 0.0, 0.05));
        prev_time = now;

        if (options.screenshot != nullptr) {
            ui.mouse_x = -1.0f;
            ui.mouse_y = -1.0f;
        } else {
            const double fb_mx = mx * view.dpi_x;
            const double fb_my = my * view.dpi_y;
            ui.mouse_x = static_cast<float>((fb_mx - view.origin_x) / view.scale_x);
            ui.mouse_y = static_cast<float>((fb_my - view.origin_y) / view.scale_y);
        }
        ui.mouse_left_down = mouse_down;
        ui.mouse_left_clicked = mouse_clicked;
        ui.mouse_left_released = mouse_released;
        ui.mouse_right_down = mouse_right_down;
        ui.mouse_right_clicked = mouse_right_clicked;
        ui.mouse_right_released = !mouse_right_down;
        ui.mouse_middle_down = mouse_middle_down;
        ui.time_seconds = static_cast<float>(now);
        ui.dt = dt;
        ui.scroll_delta = static_cast<float>(scroll);
        ui.screen_w = view.logical_w;
        ui.screen_h = view.logical_h;
        ui.scale_x = view.scale_x;
        ui.scale_y = view.scale_y;
        ui.first_command = nullptr;
        ui.last_command = nullptr;
        ui.popup_first_command = nullptr;
        ui.popup_last_command = nullptr;
        ui.in_popup_layer = false;
        ui.id_stack_depth = 0;
        ui.popup_just_opened = false;

        if (ui.active_popup_id != 0 && (ui.mouse_left_clicked || ui.mouse_right_clicked)) {
            if (!ui_hovered(&ui, ui.active_popup_rect)) {
                ui.active_popup_id = 0;
                ui.active_popup_rect = Rect{};
                ui.mouse_left_clicked = false;
                ui.mouse_right_clicked = false;
                ui.active_id = UI_UNCLAIMED_ID;
            }
        }

        manga_draw(&frame_arena, &ui, state);
        ui_end_frame(&frame_arena, &ui);
        if (ui.input.clipboard_out != nullptr) {
            platform::clipboard_set_text(window, ui.input.clipboard_out);
        }

        backend.set_clear_color(ui.theme->bg_window);
        backend.begin_frame(fb_w, fb_h);
        backend.set_viewport_2d(view.vx, view.vy, view.vw, view.vh, view.scale_x,
                                view.scale_y);
        dispatch_commands(backend, ui);
        backend.end_frame();

        const bool idle_ok =
            !options.wait_idle || !worker_ptr || !worker_ptr->busy();
        if (options.screenshot != nullptr && frame + 1 >= options.frames && idle_ok) {
            if (backend.save_screenshot_ppm(options.screenshot)) {
                std::printf("screenshot: %s\n", options.screenshot);
            } else {
                std::fprintf(stderr, "failed to write screenshot\n");
            }
            platform::swap_buffers(window);
            break;
        }
        platform::swap_buffers(window);
        frame_arena.reset();
        ++frame;
    }

    if (state.base_tex != 0) backend.destroy_texture(state.base_tex);
    if (state.result_tex != 0) backend.destroy_texture(state.result_tex);
    cudaFreeHost(pinned_in);
    if (worker_ptr) worker_ptr->stop_and_join();  // engine outlives worker
    worker_ptr.reset();
    engine_ptr.reset();
    frame_arena.destroy();
    platform::destroy(window);
    return 0;
}