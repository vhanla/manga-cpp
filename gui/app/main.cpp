// manga_gui entry point: window/frame loop, texture lifetime, keyboard /
// clipboard / drag-drop plumbing, the comic reader (archive/folder sources
// with an LRU colorized-page cache and lookahead prefetch) and the
// background inference worker. All GPU inference runs on the worker thread
// through MangaEngine; the UI thread only snapshots jobs and uploads
// finished results as textures.

#include "ui_manga.hpp"

#include "archive_reader.hpp"
#include "backend/opengl3_backend.hpp"
#include "gl_cuda_interop.hpp"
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

#ifndef MANGA_COLORIZER_VERSION
#define MANGA_COLORIZER_VERSION "dev"
#endif

namespace {

struct Options {
    const char* weights = nullptr;  // null = config/auto-resolve
    const char* input = nullptr;
    const char* screenshot = nullptr;
    int frames = 3;
    bool wait_idle = false;
    int width = 1280, height = 800;
    bool help = false;
    bool show_version = false;
};

void print_usage(const char* prog) {
    std::printf(
        "usage: %s [--weights weights/weights_fp16.bin] [--input page.png|comic.cbz|folder]\n"
        "            [--screenshot out.ppm] [--frames N] [--wait] [--size WxH]\n"
        "            [--version]\n",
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
        } else if (std::strcmp(a, "--version") == 0 || std::strcmp(a, "-V") == 0) {
            o.show_version = true;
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

ViewTransform compute_view_transform(int fb_w, int fb_h, int win_w, int win_h,
                                     float ui_scale) {
    ViewTransform v;
    v.dpi_x = win_w > 0 ? static_cast<float>(fb_w) / static_cast<float>(win_w) : 1.0f;
    v.dpi_y = win_h > 0 ? static_cast<float>(fb_h) / static_cast<float>(win_h) : 1.0f;
    v.vw = fb_w;
    v.vh = fb_h;
    // User UI scale multiplies the logical->device scale, so every widget,
    // icon and font grows/shrinks together while the window stays the same.
    const float s = std::clamp(ui_scale, 0.5f, 2.5f);
    v.scale_x = v.dpi_x * s;
    v.scale_y = v.dpi_y * s;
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

// Stable engine-cache token per book page: identical across visits, so
// the multi-slot cache can serve post-only reapplies for the displayed
// page even after neighbouring pages were prefetched in between.
std::uint64_t book_page_token(const manga::ComicBook& book, int page) {
    std::uint64_t h = 1469598103934665603ULL;
    for (const unsigned char c : book.source_path().string()) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    h ^= static_cast<std::uint64_t>(page + 1) * 0x9E3779B97F4A7C15ULL;
    h *= 1099511628211ULL;
    return h != 0 ? h : 1;
}

// Effective post parameters (disabled stages contribute 0 / 1). Cache
// entries store the effective values the engine produced with, so every
// comparison against the live UI must use these helpers too; otherwise
// unchecking a stage would look "unapplied" forever.
float eff_anime4k(const UiState& st) {
    return st.anime4k_strength;
}
int eff_upscale(const UiState& st) {
    return st.upscale2x ? 2 : 1;
}
float eff_paper_grain(const UiState& st) {
    return st.grain_on ? st.paper_grain : 0.0f;
}
float eff_halftone(const UiState& st) {
    return st.halftone_on ? st.halftone : 0.0f;
}
float eff_chromatic(const UiState& st) {
    return st.ca_on ? st.chromatic_aberration : 0.0f;
}

bool params_equal(const manga::MangaEngine::ColorizeParams& a,
                  const manga::MangaEngine::ColorizeParams& b);

// ---- background inference worker -------------------------------------------
struct Worker {
    struct Job {
        enum class Kind { Full, PostOnly, Page } kind = Kind::Full;
        uint64_t gen = 0;      // UI generation (Full/PostOnly/current Page)
        uint64_t nav_gen = 0;  // navigation generation (Page jobs)
        std::shared_ptr<const std::vector<std::uint8_t>> gray_snap;
        int w = 0, h = 0;
        std::vector<manga::MangaEngine::Hint> hints;
        bool hints_from_sidecar = false;
        manga::MangaEngine::Options opts;
        int size_index = 1;
        uint64_t image_token = 0;  // 0 = prefetch (cache not usable for post)
        int slot = 0;              // 0 = primary page, 1 = spread second page
        bool allow_interop = true; // only primary current jobs may write interop
        std::filesystem::path model_path;
        std::shared_ptr<manga::ComicBook> book;
        int page = -1;
        std::chrono::steady_clock::time_point last_change{};
    };

    struct Publication {
        bool ready = false;
        uint64_t gen = 0;
        uint64_t image_token = 0;
        int page = -1;
        int slot = 0;
        bool was_post_only = false;
        int size_index = 1;
        manga::MangaEngine::ColorizeParams params;
        std::filesystem::path model_path;
        std::vector<manga::MangaEngine::Hint> hints;
        manga::MangaEngine::Image image;
        bool interop = false;  // result already copied into the GL texture
        double elapsed_ms = 0.0;
        std::string error;
    };

    manga::MangaEngine& engine;
    InteropTexture* interop_;  // may be null (headless / disabled)
    GLFWwindow* gl_ctx_;       // hidden context sharing textures with the UI
    std::thread thread;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> queue_;
    bool stop = false;
    bool running_ = false;
    uint64_t latest_gen_ = 0;
    int running_page_ = -1;  // page of the job currently executing, if any
    int running_slot_ = 0;
    // Recently completed prefetches (page+model+params). The worker can run
    // ahead of the UI thread publishing results, so without this the UI
    // would re-queue a prefetch whose result is still in flight (its cache
    // entry does not exist yet and it is neither queued nor running).
    struct PrefetchKey {
        int page = -1;
        std::filesystem::path model;
        manga::MangaEngine::Options opts;
    };
    std::deque<PrefetchKey> recent_prefetches_;
    manga::MangaEngine::Options running_opts_;  // params/model of that job
    std::filesystem::path running_model_;
    std::string last_error_;
    double last_full_ms_ = 0.0, last_post_ms_ = 0.0;
    std::deque<Publication> pubs_;
    std::atomic<uint64_t> nav_gen_{0};
    std::uint8_t* pinned_ = nullptr;
    static constexpr std::size_t kPinnedCapacity = 64ull * 1024 * 1024;

    explicit Worker(manga::MangaEngine& eng, InteropTexture* interop,
                    GLFWwindow* gl_ctx)
        : engine(eng), interop_(interop), gl_ctx_(gl_ctx) {
        CUDA_CHECK(cudaMallocHost(&pinned_, kPinnedCapacity));
        thread = std::thread([this]() {
            // CUDA-OpenGL interop mapping requires a GL context current on
            // the calling thread; this hidden context shares textures with
            // the UI window (glfwMakeContextCurrent is the GLFW-sanctioned
            // cross-thread call).
            if (gl_ctx_ != nullptr) glfwMakeContextCurrent(gl_ctx_);
            loop();
            if (gl_ctx_ != nullptr) glfwMakeContextCurrent(nullptr);
        });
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
        o.params.dog_clean = st.dog_clean;
        o.params.pastel_revive = st.pastel_revive;
        o.params.paper_clean = st.paper_clean;
        o.params.lab_intensity = st.lab_intensity;
        o.params.ink_strength = st.ink_strength;
        o.params.color_hold = st.color_hold;
        o.params.vibrance = st.vibrance;
        o.params.brightness = st.brightness;
        o.params.contrast = st.contrast;
        o.params.anime4k_strength = eff_anime4k(st);
        o.params.upscale_factor = eff_upscale(st);
        o.params.paper_grain = eff_paper_grain(st);
        o.params.halftone = eff_halftone(st);
        o.params.chromatic_aberration = eff_chromatic(st);
        o.params.print_order[0] = st.print_order[0];
        o.params.print_order[1] = st.print_order[1];
        o.params.print_order[2] = st.print_order[2];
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
        job.image_token = st.image_token;
        job.gray_snap = st.gray_snapshot;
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
        job.image_token = st.image_token;
        // Always carry the full-forward fallback: the engine cache may
        // belong to a prefetched page by execution time, in which case
        // the worker must re-colorize this page instead of reapplying
        // post params to the wrong page's raw output.
        job.gray_snap = st.gray_snapshot;
        job.hints = st.hints;
        {
            std::lock_guard<std::mutex> lock(mutex);
            job.gen = ++st.generation;
            latest_gen_ = job.gen;
            job.last_change = std::chrono::steady_clock::now();
            queue_.erase(std::remove_if(queue_.begin(), queue_.end(),
                                         [](const Job& j) {
                                             return j.kind == Job::Kind::PostOnly ||
                                                    (j.kind == Job::Kind::Page &&
                                                     j.gen == 0);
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
        job.image_token = book_page_token(*st.book, page);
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
            if (running_page_ == page && running_slot_ == 0 &&
                running_model_ == job.model_path &&
                running_opts_.max_long_side == job.opts.max_long_side &&
                params_equal(running_opts_.params, job.opts.params)) {
                return;  // same page already being colorized with same settings
            }
            for (const Job& queued : queue_) {
                if (queued.kind == Job::Kind::Page && queued.page == page &&
                    queued.slot == 0 && queued.model_path == job.model_path &&
                    queued.opts.max_long_side == job.opts.max_long_side &&
                    params_equal(queued.opts.params, job.opts.params)) {
                    return;
                }
            }
            for (const PrefetchKey& done : recent_prefetches_) {
                if (done.page == page && done.model == job.model_path &&
                    done.opts.max_long_side == job.opts.max_long_side &&
                    params_equal(done.opts.params, job.opts.params)) {
                    return;  // just colorized; publication still in flight
                }
            }
            if (queue_.size() >= 6) return;
            queue_.push_back(std::move(job));
        }
        cv.notify_all();
    }

    // Second page of a two-page spread: colorized from the snapshot already
    // decoded by the UI thread, never using the shared interop texture.
    void post_page2(UiState& st, bool post_only) {
        if (!st.book || st.page_index2 < 0 || !st.gray_snapshot2) return;
        Job job;
        job.kind = post_only ? Job::Kind::PostOnly : Job::Kind::Full;
        job.slot = 1;
        job.allow_interop = false;
        job.gen = 0;
        job.page = st.page_index2;
        job.size_index = st.size_index;
        job.gray_snap = st.gray_snapshot2;
        job.w = st.img_w2;
        job.h = st.img_h2;
        job.hints = st.hints2;
        job.opts = snapshot_opts(st);
        job.model_path = model_path_for(st);
        job.image_token = st.image_token2;
        job.nav_gen = nav_gen_.load();
        job.last_change = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lock(mutex);
            queue_.erase(std::remove_if(queue_.begin(), queue_.end(),
                                         [&](const Job& j) {
                                             if (j.kind != Job::Kind::Page &&
                                                 j.slot == 1) {
                                                 return true;  // older page2 job
                                             }
                                             return j.kind == Job::Kind::Page &&
                                                    j.gen == 0 && j.slot == 0 &&
                                                    j.page == job.page;
                                         }),
                         queue_.end());
            // Run right after the primary current job, before prefetches.
            auto it = std::find_if(queue_.begin(), queue_.end(),
                                   [](const Job& j) { return j.gen == 0; });
            queue_.insert(it, std::move(job));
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
                            front.last_change +
                            std::chrono::milliseconds(
                                front.kind == Job::Kind::PostOnly ? 30 : 120);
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
                running_slot_ = job.slot;
                running_opts_ = job.opts;
                running_model_ = job.model_path;
            }

            std::string error;
            manga::MangaEngine::Image out;
            manga::MangaEngine::DeviceImage dev;
            const auto job_start = std::chrono::steady_clock::now();
            bool effective_post = false;
            try {
                const bool can_post =
                    job.kind != Job::Kind::Page && job.image_token != 0 &&
                    engine.has_cached_result_for(job.image_token) &&
                    engine.cached_image_size_for(job.image_token) ==
                        std::pair<int, int>{job.w, job.h};
                if (job.kind == Job::Kind::PostOnly && can_post) {
                    out = engine.reapply_post(job.opts.params, &error, job.image_token,
                                              &dev);
                    effective_post = !out.rgba.empty();
                } else {
                    if (engine.weights_path() != job.model_path) {
                        engine.load_weights(job.model_path, &error);
                    }
                    if (error.empty()) {
                        if (job.kind == Job::Kind::Page) {
                            const std::vector<std::uint8_t> bytes = job.book->read_page_bytes(
                                static_cast<std::size_t>(job.page));
                            if (job.hints_from_sidecar) {
                                job.hints = load_page_hints(*job.book, job.page);
                            }
                            int pw = 0, ph = 0;
                            if (manga::decode_gray_from_memory(
                                    bytes.data(), bytes.size(), "", pinned_,
                                    kPinnedCapacity, pw, ph, error)) {
                                out = engine.colorize_gray(pinned_, pw, ph, job.hints,
                                                           job.opts, &error,
                                                           job.image_token, &dev);
                            }
                        } else {
                            out = engine.colorize_gray(
                                job.gray_snap ? job.gray_snap->data() : nullptr,
                                job.w, job.h, job.hints, job.opts, &error,
                                job.image_token, &dev);
                        }
                    }
                }
            } catch (const std::exception& e) {
                // Never let an engine exception kill the worker thread
                // (std::terminate aborts the process): report it as a job
                // error and stay alive for the next job.
                error = e.what();
                out = manga::MangaEngine::Image{};
                dev = manga::MangaEngine::DeviceImage{};
                effective_post = false;
            } catch (...) {
                error = "unknown worker error";
                out = manga::MangaEngine::Image{};
                dev = manga::MangaEngine::DeviceImage{};
                effective_post = false;
            }
            const double job_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - job_start)
                                      .count();
            // Zero-copy display path: copy the engine's persistent device
            // RGBA output straight into the registered GL texture while the
            // buffer is still valid (no host transfer on the UI thread).
            // ONLY current jobs (gen != 0) may write the displayed texture:
            // a prefetch (gen == 0) has its own page image and would
            // otherwise overwrite whatever page the user is looking at.
            bool interop_ok = false;
            double interop_ms = 0.0;
            if (interop_ != nullptr && job.allow_interop && job.gen != 0 &&
                dev.rgba != nullptr && !out.rgba.empty() && error.empty()) {
                const auto t0 = std::chrono::steady_clock::now();
                interop_ok = interop_->upload_from_device(dev.rgba, dev.w, dev.h);
                interop_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count();
            }
            if (const char* dbg = std::getenv("MANGA_INTEROP_DEBUG"); dbg != nullptr && *dbg != '\0') {
                std::fprintf(stderr,
                             "[interop-dbg] gen=%llu ptr=%d dims=%dx%d out=%dx%d err='%s' ready=%d upload=%d ms=%.2f\n",
                             (unsigned long long)job.gen, interop_ != nullptr ? 1 : 0,
                             dev.w, dev.h, out.w, out.h, error.c_str(),
                             (interop_ && interop_->interop_ready()) ? 1 : 0,
                             interop_ok ? 1 : 0, interop_ms);
            }
            {
                std::lock_guard<std::mutex> lock(mutex);
                running_ = false;
                running_page_ = -1;
                running_slot_ = 0;
                if (effective_post) {
                    last_post_ms_ = job_ms;
                } else {
                    last_full_ms_ = job_ms;
                }
                if (!error.empty()) last_error_ = error;
                if (!out.rgba.empty()) {
                    if (job.kind == Job::Kind::Page && job.gen == 0) {
                        recent_prefetches_.push_back(
                            PrefetchKey{job.page, job.model_path, job.opts});
                        while (recent_prefetches_.size() > 8) {
                            recent_prefetches_.pop_front();
                        }
                    }
                    Publication pub;
                    pub.ready = true;
                    pub.gen = job.gen;
                    pub.image_token = job.image_token;
                    pub.page = job.page;
                    pub.slot = job.slot;
                    pub.was_post_only = effective_post;
                    pub.size_index = job.size_index;
                    pub.params = job.opts.params;
                    pub.model_path = job.model_path;
                    pub.hints = job.hints;
                    pub.image = std::move(out);
                    pub.interop = interop_ok;
                    pub.elapsed_ms = job_ms;
                    pub.error = error;
                    pubs_.push_back(std::move(pub));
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
    int ui_scale = 100;  // percent (70..200)
    bool keep_source_colors = false;
    bool keep_original_image = false;
    // Left-panel collapsible sections (persist the expanded layout).
    bool sec_tools = true, sec_palette = true, sec_colorization = true,
         sec_presets = true, sec_effects = true, sec_history = true,
         sec_levels = false;
    // Recent files (MRU, newest first), grouped as in the History menu.
    std::vector<std::string> recent_images, recent_comics, recent_folders;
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
        } else if (key == "ui_scale") {
            cfg.ui_scale = std::clamp(std::atoi(value.c_str()), 70, 200);
        } else if (key == "keep_source_colors") {
            cfg.keep_source_colors = std::atoi(value.c_str()) != 0;
        } else if (key == "keep_original_image") {
            cfg.keep_original_image = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_tools") {
            cfg.sec_tools = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_palette") {
            cfg.sec_palette = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_colorization") {
            cfg.sec_colorization = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_presets") {
            cfg.sec_presets = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_effects") {
            cfg.sec_effects = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_history") {
            cfg.sec_history = std::atoi(value.c_str()) != 0;
        } else if (key == "sec_levels") {
            cfg.sec_levels = std::atoi(value.c_str()) != 0;
        } else if (key.rfind("recent_image_", 0) == 0) {
            if (cfg.recent_images.size() < 8) cfg.recent_images.push_back(value);
        } else if (key.rfind("recent_comic_", 0) == 0) {
            if (cfg.recent_comics.size() < 8) cfg.recent_comics.push_back(value);
        } else if (key.rfind("recent_folder_", 0) == 0) {
            if (cfg.recent_folders.size() < 8) cfg.recent_folders.push_back(value);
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
    out << "ui_scale=" << cfg.ui_scale << "\n";
    out << "keep_source_colors=" << (cfg.keep_source_colors ? 1 : 0) << "\n";
    out << "keep_original_image=" << (cfg.keep_original_image ? 1 : 0) << "\n";
    out << "sec_tools=" << (cfg.sec_tools ? 1 : 0) << "\n";
    out << "sec_palette=" << (cfg.sec_palette ? 1 : 0) << "\n";
    out << "sec_colorization=" << (cfg.sec_colorization ? 1 : 0) << "\n";
    out << "sec_presets=" << (cfg.sec_presets ? 1 : 0) << "\n";
    out << "sec_effects=" << (cfg.sec_effects ? 1 : 0) << "\n";
    out << "sec_history=" << (cfg.sec_history ? 1 : 0) << "\n";
    out << "sec_levels=" << (cfg.sec_levels ? 1 : 0) << "\n";
    for (std::size_t i = 0; i < cfg.recent_images.size(); ++i) {
        out << "recent_image_" << i << "=" << cfg.recent_images[i] << "\n";
    }
    for (std::size_t i = 0; i < cfg.recent_comics.size(); ++i) {
        out << "recent_comic_" << i << "=" << cfg.recent_comics[i] << "\n";
    }
    for (std::size_t i = 0; i < cfg.recent_folders.size(); ++i) {
        out << "recent_folder_" << i << "=" << cfg.recent_folders[i] << "\n";
    }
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

bool params_equal(const manga::MangaEngine::ColorizeParams& a,
                  const manga::MangaEngine::ColorizeParams& b) {
    return a.black_point == b.black_point && a.white_point == b.white_point &&
           a.gamma == b.gamma && a.dog_clean == b.dog_clean && a.paper_clean == b.paper_clean && a.pastel_revive == b.pastel_revive && a.lab_intensity == b.lab_intensity &&
           a.ink_strength == b.ink_strength && a.color_hold == b.color_hold &&
           a.vibrance == b.vibrance && a.brightness == b.brightness &&
           a.contrast == b.contrast && a.anime4k_strength == b.anime4k_strength &&
           a.upscale_factor == b.upscale_factor && a.paper_grain == b.paper_grain &&
           a.halftone == b.halftone && a.chromatic_aberration == b.chromatic_aberration &&
           a.print_order[0] == b.print_order[0] &&
           a.print_order[1] == b.print_order[1] &&
           a.print_order[2] == b.print_order[2];
}

bool cache_key_matches_hints(const PageCacheEntry& entry, const UiState& st, int page,
                             const std::filesystem::path& model_path,
                             const std::vector<manga::MangaEngine::Hint>& hints) {
    return entry.page == page && entry.size_index == st.size_index &&
           entry.pre_black == st.pre_black && entry.pre_white == st.pre_white &&
           entry.pre_gamma == st.pre_gamma &&
           entry.dog_clean == st.dog_clean && entry.paper_clean == st.paper_clean && entry.pastel_revive == st.pastel_revive &&
           entry.lab_intensity == st.lab_intensity &&
           entry.ink_strength == st.ink_strength &&
           entry.color_hold == st.color_hold && entry.vibrance == st.vibrance &&
           entry.brightness == st.brightness && entry.contrast == st.contrast &&
           entry.anime4k_strength == eff_anime4k(st) &&
           entry.upscale_factor == eff_upscale(st) &&
           entry.model_path == model_path &&
           entry.paper_grain == eff_paper_grain(st) &&
           entry.halftone == eff_halftone(st) &&
           entry.chromatic_aberration == eff_chromatic(st) &&
           entry.print_order[0] == st.print_order[0] &&
           entry.print_order[1] == st.print_order[1] &&
           entry.print_order[2] == st.print_order[2] &&
           hints_equal(entry.hints, hints);
}

bool cache_key_matches(const PageCacheEntry& entry, const UiState& st, int page,
                       const std::filesystem::path& model_path) {
    return cache_key_matches_hints(entry, st, page, model_path, st.hints);
}

}  // namespace

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    if (options.show_version) {
        std::printf("Manga Colorizer %s\n", MANGA_COLORIZER_VERSION);
        return 0;
    }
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

    // Hidden GL context shared with the main window: the worker thread uses
    // it solely so cudaGraphicsMapResources has a current context for the
    // CUDA->texture interop copy.
    GLFWwindow* worker_gl_ctx = nullptr;
    if (auto* main_gl = static_cast<GLFWwindow*>(platform::native_handle(window))) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_DECORATED, GLFW_FALSE);
        worker_gl_ctx = glfwCreateWindow(1, 1, "manga_interop", nullptr, main_gl);
        glfwWindowHint(GLFW_VISIBLE, GLFW_TRUE);
        glfwWindowHint(GLFW_DECORATED, GLFW_TRUE);
        if (worker_gl_ctx == nullptr) {
            std::fprintf(stderr, "[interop] shared GL context unavailable; using CPU uploads\n");
        }
    }

    // Frame arena + UI state first: on engine-load failure the app stays up
    // and opens the Settings overlay instead of exiting (see below).
    Arena frame_arena = Arena::create(8 * 1024 * 1024);
    UiState state;
    GuiConfig gui_config = load_gui_config();
    state.size_index = gui_config.size_index;
    state.lab_intensity = gui_config.lab_intensity;
    state.ui_scale = std::clamp(gui_config.ui_scale, 70, 200) / 100.0f;
    state.keep_original_image = gui_config.keep_original_image;
    state.keep_source_colors =
        gui_config.keep_source_colors && gui_config.keep_original_image;
    state.open_tools = gui_config.sec_tools;
    state.open_palette = gui_config.sec_palette;
    state.open_colorization = gui_config.sec_colorization;
    state.open_presets = gui_config.sec_presets;
    state.open_effects = gui_config.sec_effects;
    state.open_history = gui_config.sec_history;
    state.open_levels = gui_config.sec_levels;
    state.recent_images = gui_config.recent_images;
    state.recent_comics = gui_config.recent_comics;
    state.recent_folders = gui_config.recent_folders;
    const auto push_toast = [&](std::string text, int kind = 0) {
        state.toasts.push_back(
            Toast{std::move(text), kind, platform::time_seconds(), kind == 2 ? 5.0 : 3.2});
        if (state.toasts.size() > 4) state.toasts.erase(state.toasts.begin());
    };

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
    InteropTexture interop;  // persistent result texture (CUDA-OpenGL bridge)
    std::atomic<int> init_state{0};  // 0 = loading, 1 = ready, 2 = failed
    std::string init_error;
    std::thread init_thread;
    const auto ensure_engine = [&](const std::filesystem::path& path) -> bool {
        if (engine_ptr) return true;
        try {
            engine_ptr = std::make_unique<manga::MangaEngine>(path);
        } catch (const std::exception& e) {
            state.engine_error = e.what();
            state.engine_loaded = false;
            init_state.store(2, std::memory_order_release);
            return false;
        }
        worker_ptr = std::make_unique<Worker>(*engine_ptr, &interop, worker_gl_ctx);
        state.engine_loaded = true;
        state.engine_error.clear();
        init_state.store(1, std::memory_order_release);
        return true;
    };

    // Bind the primary CUDA context to the UI thread before the async engine
    // thread starts; otherwise GL/CUDA interop registration on the first
    // frames can race with context creation and fail.
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaFree(0));

    // Lazy startup: paint the window immediately (loading splash) while the
    // engine loads in a background thread. The main loop picks it up via
    // init_state and starts colorizing whatever was opened meanwhile.
    state.engine_loaded = false;
    state.status = "Loading model...";
    init_state.store(0, std::memory_order_release);
    init_thread = std::thread([&, initial_weights]() {
        try {
            auto eng = std::make_unique<manga::MangaEngine>(initial_weights);
            auto wrk = std::make_unique<Worker>(*eng, &interop, worker_gl_ctx);
            engine_ptr = std::move(eng);
            worker_ptr = std::move(wrk);
            init_state.store(1, std::memory_order_release);
        } catch (const std::exception& e) {
            init_error = e.what();
            init_state.store(2, std::memory_order_release);
        }
    });

    UIContext ui;
    ui.theme = &theme_manga();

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

    // A source counts as coloured when a meaningful fraction of pixels has
    // real chroma (paper tint/sepia scans fall below the threshold).
    const auto detect_source_color = [](const std::uint8_t* rgb, int w, int h,
                                        float& fraction) -> bool {
        fraction = 0.0f;
        if (rgb == nullptr || w <= 0 || h <= 0) return false;
        const std::size_t pixels = static_cast<std::size_t>(w) * h;
        const std::size_t step = std::max<std::size_t>(1, pixels / 200000);
        std::size_t sampled = 0, colored = 0;
        for (std::size_t i = 0; i < pixels; i += step) {
            const int r = rgb[i * 3 + 0], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
            const int mx = std::max({r, g, b});
            const int mn = std::min({r, g, b});
            if (mx - mn >= 36) ++colored;
            ++sampled;
        }
        fraction = sampled > 0 ? static_cast<float>(colored) / static_cast<float>(sampled)
                               : 0.0f;
        return fraction >= 0.015f;
    };

    const auto rgb_to_image = [](const std::uint8_t* rgb, int w, int h) {
        manga::MangaEngine::Image img;
        img.w = w;
        img.h = h;
        const std::size_t pixels = static_cast<std::size_t>(w) * h;
        img.rgba.resize(pixels * 4);
        for (std::size_t i = 0; i < pixels; ++i) {
            img.rgba[i * 4 + 0] = rgb[i * 3 + 0];
            img.rgba[i * 4 + 1] = rgb[i * 3 + 1];
            img.rgba[i * 4 + 2] = rgb[i * 3 + 2];
            img.rgba[i * 4 + 3] = 255;
        }
        return img;
    };

    const auto rgb_from_gray = [](const std::uint8_t* gray, int w, int h) {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(w) * h * 3);
        for (std::size_t i = 0; i < static_cast<std::size_t>(w) * h; ++i) {
            rgb[i * 3 + 0] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = gray[i];
        }
        return rgb;
    };

    // Very large pages are displayed through a downscaled RGBA texture (the
    // full Image stays on the CPU for save/copy/zoom-agnostic data). This
    // keeps a single 4000x6000 page from pinning >100 MiB of VRAM on top of
    // the CUDA arena, which is what made fullscreen/resize swap allocation
    // fail on the 4 GB GTX 1650.
    constexpr int kDisplayMaxSide = 2560;
    const auto downscale_rgba = [](const std::uint8_t* src, int w, int h,
                                   int max_side, std::vector<std::uint8_t>& out,
                                   int& out_w, int& out_h) {
        out_w = w;
        out_h = h;
        const int longest = std::max(w, h);
        if (longest <= max_side || w <= 0 || h <= 0) return false;
        const float scale = static_cast<float>(max_side) /
                            static_cast<float>(longest);
        out_w = std::max(1, static_cast<int>(std::lround(w * scale)));
        out_h = std::max(1, static_cast<int>(std::lround(h * scale)));
        out.resize(static_cast<std::size_t>(out_w) * out_h * 4);
        const float sx = static_cast<float>(w) / static_cast<float>(out_w);
        const float sy = static_cast<float>(h) / static_cast<float>(out_h);
        for (int y = 0; y < out_h; ++y) {
            const float fy = (y + 0.5f) * sy - 0.5f;
            int y0 = static_cast<int>(std::floor(fy));
            const float wy = fy - static_cast<float>(y0);
            int y1 = y0 + 1;
            y0 = std::clamp(y0, 0, h - 1);
            y1 = std::clamp(y1, 0, h - 1);
            for (int x = 0; x < out_w; ++x) {
                const float fx = (x + 0.5f) * sx - 0.5f;
                int x0 = static_cast<int>(std::floor(fx));
                const float wx = fx - static_cast<float>(x0);
                int x1 = x0 + 1;
                x0 = std::clamp(x0, 0, w - 1);
                x1 = std::clamp(x1, 0, w - 1);
                const std::uint8_t* p00 =
                    src + (static_cast<std::size_t>(y0) * w + x0) * 4;
                const std::uint8_t* p10 =
                    src + (static_cast<std::size_t>(y0) * w + x1) * 4;
                const std::uint8_t* p01 =
                    src + (static_cast<std::size_t>(y1) * w + x0) * 4;
                const std::uint8_t* p11 =
                    src + (static_cast<std::size_t>(y1) * w + x1) * 4;
                std::uint8_t* dst =
                    out.data() + (static_cast<std::size_t>(y) * out_w + x) * 4;
                for (int c = 0; c < 4; ++c) {
                    const float top = p00[c] * (1.0f - wx) + p10[c] * wx;
                    const float bot = p01[c] * (1.0f - wx) + p11[c] * wx;
                    dst[c] = static_cast<std::uint8_t>(std::clamp(
                        static_cast<long>(std::lround(top * (1.0f - wy) +
                                                       bot * wy)),
                        0L, 255L));
                }
            }
        }
        return true;
    };
    const auto create_display_texture = [&](const std::uint8_t* rgba, int w,
                                            int h) -> std::uint64_t {
        if (rgba == nullptr || w <= 0 || h <= 0) return 0;
        std::vector<std::uint8_t> scaled;
        int ow = w, oh = h;
        const std::uint8_t* pixels = rgba;
        if (downscale_rgba(rgba, w, h, kDisplayMaxSide, scaled, ow, oh)) {
            pixels = scaled.data();
        }
        return upload_to_texture(pixels, ow, oh);
    };

    // B&W preview texture straight from the grayscale buffer: no full-size
    // RGBA staging buffer and no bilinear pass for oversized pages (nearest
    // sampling is fine for the transient pre-result preview).
    const auto create_gray_texture = [&](const std::uint8_t* gray, int w,
                                         int h) -> std::uint64_t {
        if (gray == nullptr || w <= 0 || h <= 0) return 0;
        const int longest = std::max(w, h);
        int ow = w, oh = h;
        if (longest > kDisplayMaxSide) {
            const float scale =
                static_cast<float>(kDisplayMaxSide) / static_cast<float>(longest);
            ow = std::max(1, static_cast<int>(std::lround(w * scale)));
            oh = std::max(1, static_cast<int>(std::lround(h * scale)));
        }
        std::vector<std::uint8_t> rgba(static_cast<std::size_t>(ow) * oh * 4);
        const float sx = static_cast<float>(w) / static_cast<float>(ow);
        const float sy = static_cast<float>(h) / static_cast<float>(oh);
        for (int y = 0; y < oh; ++y) {
            const int src_y =
                std::clamp(static_cast<int>((y + 0.5f) * sy), 0, h - 1);
            const std::uint8_t* srow =
                gray + static_cast<std::size_t>(src_y) * w;
            std::uint8_t* drow =
                rgba.data() + static_cast<std::size_t>(y) * ow * 4;
            for (int x = 0; x < ow; ++x) {
                const int src_x =
                    std::clamp(static_cast<int>((x + 0.5f) * sx), 0, w - 1);
                const std::uint8_t g = srow[src_x];
                std::uint8_t* d = drow + static_cast<std::size_t>(x) * 4;
                d[0] = d[1] = d[2] = g;
                d[3] = 255;
            }
        }
        return upload_to_texture(rgba.data(), ow, oh);
    };

    // Decodes the true original RGB image on first use (Original view or
    // Keep source colors). Falls back to the grayscale page on failure.
    const auto ensure_original = [&]() {
        if (!state.keep_original_image || state.original_decoded ||
            state.img_w <= 0 || state.img_h <= 0) {
            return;
        }
        state.original_decoded = true;
        const std::size_t pixels =
            static_cast<std::size_t>(state.img_w) * state.img_h;
        std::vector<std::uint8_t> rgb(pixels * 3);
        int rw = state.img_w, rh = state.img_h;
        std::string rgb_error;
        bool ok = false;
        if (state.page_bytes && !state.page_bytes->empty()) {
            ok = manga::decode_rgb_from_memory(
                state.page_bytes->data(), state.page_bytes->size(), "", rgb.data(),
                pixels, rw, rh, rgb_error);
        } else if (!state.original_path.empty()) {
            ok = manga::decode_rgb_to_buffer(state.original_path, rgb.data(), pixels,
                                             rw, rh, rgb_error);
        }
        if (!ok || rw != state.img_w || rh != state.img_h ||
            state.gray.size() != pixels) {
            if (state.gray.size() != pixels) return;
            rgb = rgb_from_gray(state.gray.data(), state.img_w, state.img_h);
        }
        state.source_has_color =
            detect_source_color(rgb.data(), state.img_w, state.img_h,
                                state.source_color_fraction);
        state.original = rgb_to_image(rgb.data(), state.img_w, state.img_h);
    };
    const auto ensure_original2 = [&]() {
        if (!state.keep_original_image || state.original2_decoded ||
            state.img_w2 <= 0 || state.img_h2 <= 0) {
            return;
        }
        state.original2_decoded = true;
        const std::size_t pixels =
            static_cast<std::size_t>(state.img_w2) * state.img_h2;
        std::vector<std::uint8_t> rgb(pixels * 3);
        int rw = state.img_w2, rh = state.img_h2;
        std::string rgb_error;
        bool ok = false;
        if (state.page_bytes2 && !state.page_bytes2->empty()) {
            ok = manga::decode_rgb_from_memory(
                state.page_bytes2->data(), state.page_bytes2->size(), "", rgb.data(),
                pixels, rw, rh, rgb_error);
        }
        float fraction2 = 0.0f;
        if (!ok || rw != state.img_w2 || rh != state.img_h2 ||
            state.gray2.size() != pixels) {
            if (state.gray2.size() != pixels) return;
            rgb = rgb_from_gray(state.gray2.data(), state.img_w2, state.img_h2);
            state.source_has_color2 = false;
        } else {
            state.source_has_color2 =
                detect_source_color(rgb.data(), state.img_w2, state.img_h2, fraction2);
        }
        state.original2 = rgb_to_image(rgb.data(), state.img_w2, state.img_h2);
    };

    // Loads a decoded grayscale page into the state. Neither the base (B&W)
    // texture nor the true-original RGB image is materialised here: both are
    // created lazily (sync_display_textures / ensure_original) so a page
    // flip only pays for the single grayscale decode plus posting the job.
    const auto load_gray_into_state =
        [&](const std::uint8_t* gray,
            std::shared_ptr<const std::vector<std::uint8_t>> bytes,
            const std::filesystem::path& src_path, int w, int h) {
        if (state.book && state.page_index >= 0) {
            state.image_token = book_page_token(*state.book, state.page_index);
        } else {
            state.image_token = ++state.image_load_counter;
            if (state.image_token == 0) state.image_token = 1;
        }
        state.gray.assign(gray, gray + static_cast<std::size_t>(w) * h);
        state.gray_snapshot =
            std::make_shared<const std::vector<std::uint8_t>>(state.gray);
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
        if (state.result_aux_tex != 0) {
            backend.destroy_texture(state.result_aux_tex);
            state.result_aux_tex = 0;
        }
        state.result_tex = 0;  // persistent interop texture stays alive
        // (state.has_result is false until a new result is published).
        state.base_tex = 0;  // created lazily by sync_display_textures()
        state.page_bytes =
            state.keep_original_image ? std::move(bytes) : nullptr;
        state.original_path = src_path;
        state.original_decoded = false;
        state.source_has_color = false;
        state.source_color_fraction = 0.0f;
        state.original = manga::MangaEngine::Image{};
        if (state.orig_tex != 0) {
            backend.destroy_texture(state.orig_tex);
            state.orig_tex = 0;
        }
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
                entry.dog_clean == state.dog_clean && entry.paper_clean == state.paper_clean && entry.pastel_revive == state.pastel_revive &&
                entry.lab_intensity == state.lab_intensity &&
                entry.ink_strength == state.ink_strength &&
                entry.color_hold == state.color_hold &&
                entry.vibrance == state.vibrance &&
                entry.brightness == state.brightness &&
                entry.contrast == state.contrast &&
                entry.anime4k_strength == eff_anime4k(state) &&
                entry.upscale_factor == eff_upscale(state) &&
                entry.model_path == worker_ptr->model_path_for(state) &&
                entry.paper_grain == eff_paper_grain(state) &&
                entry.halftone == eff_halftone(state) &&
                entry.chromatic_aberration == eff_chromatic(state) &&
                entry.print_order[0] == state.print_order[0] &&
                entry.print_order[1] == state.print_order[1] &&
                entry.print_order[2] == state.print_order[2]) {
                return;  // already cached with these parameters
            }
        }
        worker_ptr->post_page(state, page, /*current=*/false);
    };
    const auto schedule_prefetches = [&]() {
        if (!state.book) return;
        if (state.spread_view) {
            schedule_prefetch(state.page_index + 2);
            schedule_prefetch(state.page_index + 3);
        } else {
            schedule_prefetch(state.page_index + 1);
            schedule_prefetch(state.page_index + 2);
        }
    };

    // Presents a result: small pages use the persistent zero-copy interop
    // texture; very large pages use a bounded-size downscaled texture.
    const auto present_result = [&](manga::MangaEngine::Image image) {
        if (image.w <= 0 || image.h <= 0 || image.rgba.empty()) {
            state.has_result = false;
            return;
        }
        const bool huge = std::max(image.w, image.h) > kDisplayMaxSide;
        if (huge) {
            const std::uint64_t tex = create_display_texture(
                image.rgba.data(), image.w, image.h);
            if (state.result_aux_tex != 0) {
                backend.destroy_texture(state.result_aux_tex);
            }
            state.result_aux_tex = tex;
            state.result_tex = tex;
            state.result = std::move(image);
            state.has_result = tex != 0;
            return;
        }
        if (state.result_aux_tex != 0) {
            backend.destroy_texture(state.result_aux_tex);
            state.result_aux_tex = 0;
        }
        if (!interop.ensure(backend, image.w, image.h)) {
            state.has_result = false;
            return;
        }
        state.result_tex = interop.texture_id();
        const bool uploaded =
            interop.upload_from_host(backend, image.rgba.data(), image.w, image.h);
        state.result = std::move(image);
        state.has_result = uploaded;
    };
    // Displays a cached page image (copy path used on cache hits).
    const auto display_image = [&](const manga::MangaEngine::Image& image) {
        present_result(image);
    };

    // Stores the second-page result; its GPU texture is created lazily by
    // sync_display_textures() only when the active view needs it.
    const auto display_image2 = [&](manga::MangaEngine::Image image) {
        if (image.w <= 0 || image.h <= 0 || image.rgba.empty()) {
            state.has_result2 = false;
            return;
        }
        if (state.result_tex2 != 0) {
            backend.destroy_texture(state.result_tex2);
            state.result_tex2 = 0;
        }
        state.result2 = std::move(image);
        state.has_result2 = true;
    };

    const auto clear_second_page = [&]() {
        if (state.base_tex2 != 0) backend.destroy_texture(state.base_tex2);
        if (state.result_tex2 != 0) backend.destroy_texture(state.result_tex2);
        if (state.orig_tex2 != 0) backend.destroy_texture(state.orig_tex2);
        state.base_tex2 = 0;
        state.result_tex2 = 0;
        state.orig_tex2 = 0;
        state.page_index2 = -1;
        state.image_token2 = 0;
        state.img_w2 = state.img_h2 = 0;
        state.gray2.clear();
        state.gray_snapshot2.reset();
        state.hints2.clear();
        state.result2 = manga::MangaEngine::Image{};
        state.has_result2 = false;
        state.original2 = manga::MangaEngine::Image{};
        state.source_has_color2 = false;
        state.page_bytes2.reset();
        state.original2_decoded = false;
    };

    // Loads the second page of a spread (base B/W immediately, result from
    // cache or via a dedicated slot-1 worker job).
    const auto load_second_page = [&](int page2) {
        if (!state.book || page2 < 0 ||
            page2 >= static_cast<int>(state.book->page_count()) ||
            page2 == state.page_index) {
            clear_second_page();
            return;
        }
        clear_second_page();
        const std::vector<std::uint8_t> bytes =
            state.book->read_page_bytes(static_cast<std::size_t>(page2));
        std::string error;
        int w = 0, h = 0;
        if (!manga::decode_gray_from_memory(bytes.data(), bytes.size(), "", pinned_in,
                                             kPinnedCapacity, w, h, error)) {
            state.status = "Cannot decode page " + std::to_string(page2 + 1) +
                           ": " + error;
            state.status_is_error = true;
            return;
        }
        state.page_index2 = page2;
        state.image_token2 = book_page_token(*state.book, page2);
        state.gray2.assign(pinned_in, pinned_in + static_cast<std::size_t>(w) * h);
        state.gray_snapshot2 =
            std::make_shared<const std::vector<std::uint8_t>>(state.gray2);
        state.img_w2 = w;
        state.img_h2 = h;
        state.hints2 = load_page_hints(*state.book, page2);
        state.base_tex2 = 0;  // created lazily by sync_display_textures()
        state.page_bytes2 =
            state.keep_original_image
                ? std::make_shared<const std::vector<std::uint8_t>>(bytes)
                : nullptr;
        state.original2_decoded = false;
        state.source_has_color2 = false;
        state.original2 = manga::MangaEngine::Image{};
        if (state.orig_tex2 != 0) {
            backend.destroy_texture(state.orig_tex2);
            state.orig_tex2 = 0;
        }
        // Cache hit for the second page?
        const std::filesystem::path model =
            worker_ptr ? worker_ptr->model_path_for(state)
                       : std::filesystem::path{};
        for (std::size_t i = 0; i < state.page_cache.size(); ++i) {
            if (cache_key_matches_hints(state.page_cache[i], state, page2, model,
                                        state.hints2)) {
                PageCacheEntry entry = std::move(state.page_cache[i]);
                state.page_cache.erase(state.page_cache.begin() +
                                       static_cast<long>(i));
                display_image2(entry.image);
                entry.image = state.result2;
                state.page_cache.insert(state.page_cache.begin(), std::move(entry));
                return;
            }
        }
        if (worker_ptr) worker_ptr->post_page2(state, /*post_only=*/false);
    };

    // Creates/frees GPU textures on demand for the active view. Keeping the
    // true original and the B&W intermediate CPU-side avoids pinning several
    // full-resolution mipmapped RGBA textures in the 4 GB VRAM budget; the
    // default Color view now only holds the AI result texture.
    const auto sync_display_textures = [&]() {
        if (state.img_w <= 0 || state.img_h <= 0) return;
        if (!state.keep_original_image) {
            state.keep_source_colors = false;
            if (state.view_mode == 3) state.view_mode = 0;
        }
        const int vm = state.view_mode;
        if (state.keep_original_image &&
            (state.keep_source_colors || vm == 3)) {
            ensure_original();
        }
        const bool has_page2_sync = state.spread_view && state.page_index2 >= 0 &&
                                    state.img_w2 > 0 && state.img_h2 > 0;
        if (has_page2_sync && state.keep_original_image &&
            (state.keep_source_colors || vm == 3)) {
            ensure_original2();
        }
        const bool preserve1 = state.keep_source_colors && state.source_has_color &&
                               state.original.w > 0 && state.original.h > 0 &&
                               !state.original.rgba.empty();
        const bool need_orig1 = (vm == 3) || ((vm == 0 || vm == 1) && preserve1);
        const bool need_base1 = (vm == 1 || vm == 2) ||
                                (vm == 0 && !preserve1 && !state.has_result);
        if (need_orig1) {
            if (state.orig_tex == 0 && state.original.w > 0 &&
                !state.original.rgba.empty()) {
                state.orig_tex = create_display_texture(
                    state.original.rgba.data(), state.original.w, state.original.h);
            }
        } else if (state.orig_tex != 0) {
            backend.destroy_texture(state.orig_tex);
            state.orig_tex = 0;
        }
        if (need_base1) {
            if (state.base_tex == 0 && !state.gray.empty()) {
                state.base_tex =
                    create_gray_texture(state.gray.data(), state.img_w, state.img_h);
            }
        } else if (state.base_tex != 0) {
            backend.destroy_texture(state.base_tex);
            state.base_tex = 0;
        }

        const bool has_page2 = state.spread_view && state.page_index2 >= 0 &&
                               state.img_w2 > 0 && state.img_h2 > 0;
        if (has_page2) {
            const bool preserve2 = state.keep_source_colors &&
                                   state.source_has_color2 &&
                                   state.original2.w > 0 && state.original2.h > 0 &&
                                   !state.original2.rgba.empty();
            const bool need_orig2 =
                (vm == 3) || ((vm == 0 || vm == 1) && preserve2);
            const bool need_base2 =
                (vm == 1 || vm == 2) ||
                (vm == 0 && !preserve2 && !state.has_result2);
            const bool need_result2 =
                (vm == 0 || vm == 1) && !preserve2 && state.has_result2;
            if (need_orig2) {
                if (state.orig_tex2 == 0 && state.original2.w > 0 &&
                    !state.original2.rgba.empty()) {
                    state.orig_tex2 = create_display_texture(
                        state.original2.rgba.data(), state.original2.w,
                        state.original2.h);
                }
            } else if (state.orig_tex2 != 0) {
                backend.destroy_texture(state.orig_tex2);
                state.orig_tex2 = 0;
            }
            if (need_base2) {
                if (state.base_tex2 == 0 && !state.gray2.empty()) {
                    state.base_tex2 = create_gray_texture(
                        state.gray2.data(), state.img_w2, state.img_h2);
                }
            } else if (state.base_tex2 != 0) {
                backend.destroy_texture(state.base_tex2);
                state.base_tex2 = 0;
            }
            if (need_result2) {
                if (state.result_tex2 == 0 && state.has_result2 &&
                    state.result2.w > 0 && !state.result2.rgba.empty()) {
                    state.result_tex2 = create_display_texture(
                        state.result2.rgba.data(), state.result2.w,
                        state.result2.h);
                }
            } else if (state.result_tex2 != 0) {
                backend.destroy_texture(state.result_tex2);
                state.result_tex2 = 0;
            }
        }
    };

    // Destroy every thumbnail texture owned by the page cache.
    const auto clear_page_cache = [&]() {
        for (auto& entry : state.page_cache) {
            if (entry.thumb_tex != 0) backend.destroy_texture(entry.thumb_tex);
        }
        state.page_cache.clear();
    };

    // Comic reader navigation (book mode). Defined as a std::function-free
    // recursive-free lambda via a pointer-like holder pattern: plain lambda
    // capturing itself through a std::function is avoided by inlining the
    // body at each call site through this helper object.
    const auto navigate_to = [&](int page) {
        if (!state.book || state.book->page_count() == 0) return;
        page = std::clamp(page, 0, static_cast<int>(state.book->page_count()) - 1);
        if (page == state.page_index && state.img_w > 0 && !state.reload_page) return;
        state.reload_page = false;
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
        load_gray_into_state(
            pinned_in,
            std::make_shared<const std::vector<std::uint8_t>>(bytes),
            std::filesystem::path{}, w, h);
        state.hints = load_page_hints(*state.book, page);
        state.sidecar_dirty = false;
        state.status = "Page " + std::to_string(page + 1) + " / " +
                       std::to_string(state.book->page_count());
        state.status_is_error = false;
        // Cache hit? Display immediately and prefetch ahead.
        for (std::size_t i = 0; i < state.page_cache.size(); ++i) {
            if (cache_key_matches(state.page_cache[i], state, page,
                                  worker_ptr ? worker_ptr->model_path_for(state)
                                             : std::filesystem::path{})) {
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

    // MRU history (images / comics / folders), newest first, max 8 each.
    const auto record_recent = [&](const std::filesystem::path& path, int kind) {
        if (path.empty()) return;
        const std::string s = path.string();
        std::vector<std::string>& list =
            kind == 0 ? state.recent_images
                      : (kind == 1 ? state.recent_comics : state.recent_folders);
        list.erase(std::remove(list.begin(), list.end(), s), list.end());
        list.insert(list.begin(), s);
        if (list.size() > 8) list.resize(8);
        state.recents_dirty = true;
    };

    const auto open_book = [&](const std::filesystem::path& path) {
        std::shared_ptr<manga::ComicBook> book;
        try {
            book = std::make_shared<manga::ComicBook>(path);
        } catch (const std::exception& e) {
            state.status = std::string("Cannot open comic: ") + e.what();
            state.status_is_error = true;
            push_toast("Cannot open comic", 2);
            return;
        }
        state.book = book;
        clear_page_cache();
        clear_second_page();
        state.page_index = -1;
        state.current_path = path;
        navigate_to(0);
        record_recent(path, std::filesystem::is_directory(path) ? 2 : 1);
    };

    const auto open_gray = [&](const std::uint8_t* gray, int w, int h,
                               const std::filesystem::path& path,
                               std::shared_ptr<const std::vector<std::uint8_t>> bytes) {
        state.book.reset();
        state.page_index = -1;
        clear_page_cache();
        clear_second_page();
        load_gray_into_state(gray, std::move(bytes), path, w, h);
        state.current_path = path;
        state.hints = load_hints_file(sidecar_path(path));
        state.status = "Loaded " + path.filename().string();
        state.status_is_error = false;
        state.hints_changed = true;
        if (!path.empty()) {
            push_toast("Loaded " + path.filename().string(), 0);
            record_recent(path, 0);
        }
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
            push_toast("Cannot decode image", 2);
            return;
        }
        open_gray(pinned_in, w, h, path, nullptr);
    };

    // Closes the current image/comic and resets the workspace so the empty
    // state is shown. Textures are destroyed here (UI thread owns GL) and the
    // image token is bumped so any in-flight worker result is dropped.
    const auto close_document = [&]() {
        if (state.img_w <= 0 && !state.book) return;
        if (state.sidecar_dirty) {
            if (state.book && state.page_index >= 0) {
                save_hints_file(book_page_sidecar(*state.book, state.page_index),
                                state.hints);
            } else if (!state.current_path.empty()) {
                save_hints_file(sidecar_path(state.current_path), state.hints);
            }
            state.sidecar_dirty = false;
        }
        clear_page_cache();
        clear_second_page();
        if (state.base_tex != 0) backend.destroy_texture(state.base_tex);
        if (state.orig_tex != 0) backend.destroy_texture(state.orig_tex);
        if (state.result_aux_tex != 0) backend.destroy_texture(state.result_aux_tex);
        state.base_tex = 0;
        state.orig_tex = 0;
        state.result_aux_tex = 0;
        state.result_tex = 0;  // persistent interop texture stays alive
        state.result = manga::MangaEngine::Image{};
        state.has_result = false;
        state.original = manga::MangaEngine::Image{};
        state.original_decoded = false;
        state.source_has_color = false;
        state.source_color_fraction = 0.0f;
        state.page_bytes.reset();
        state.gray.clear();
        state.gray_snapshot.reset();
        state.img_w = state.img_h = 0;
        state.current_path.clear();
        state.original_path.clear();
        state.book.reset();
        state.page_index = -1;
        state.hints.clear();
        state.hints2.clear();
        state.selected_hint = -1;
        state.drag_hint = -1;
        state.undo_stack.clear();
        state.redo_stack.clear();
        state.zoom = 1.0f;
        state.pan_x = state.pan_y = 0.0f;
        state.split = 0.5f;
        state.view_mode = 0;
        state.dirty_unapplied = false;
        state.hints_changed = false;
        state.post_changed = false;
        state.needs_full = false;
        state.image_token = ++state.image_load_counter;
        if (state.image_token == 0) state.image_token = 1;
        state.status = "Closed. Open an image (Ctrl+O) or drop one here";
        state.status_is_error = false;
    };

    if (options.input != nullptr) open_file(options.input);

    bool prev_mouse_down = false, prev_mouse_right_down = false;
    bool prev_c = false, prev_v = false, prev_o = false, prev_s = false, prev_comma = false,
         prev_e = false, prev_z = false, prev_y = false, prev_w = false;
    bool prev_1 = false, prev_2 = false, prev_3 = false, prev_4 = false,
         prev_i = false, prev_h = false, prev_f = false, prev_b = false;
    bool prev_keep_source_colors = state.keep_source_colors;

    double prev_time = platform::time_seconds();
    int frame = 0;
    bool init_ready_handled = false;
    bool init_fail_handled = false;
    std::string last_published_model = initial_weights.string();

    // Batch Process tab: runs the sibling CLI on the current comic/image in a
    // background thread (result code polled by the UI loop).
    std::thread batch_thread;
    auto batch_rc = std::make_shared<std::atomic<int>>(-2);  // -2 = pending/none
    const auto shell_quote = [](const std::string& s) {
        std::string out = "'";
        for (const char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        out += "'";
        return out;
    };

    while (!platform::should_close(window)) {
        platform::poll_events();
        platform::feed_ui_input(window, &ui);

        // Async engine initialization completion (loading splash -> ready).
        {
            const int ist = init_state.load(std::memory_order_acquire);
            if (!init_ready_handled && ist == 1) {
                init_ready_handled = true;
                if (!state.engine_loaded) {
                    state.engine_loaded = true;
                    state.engine_error.clear();
                    state.status = "Ready";
                    state.status_is_error = false;
                    const std::string label =
                        engine_ptr ? engine_ptr->weights_path().filename().string() : "";
                    push_toast(label.empty() ? "Model loaded" : "Model loaded: " + label, 1);
                    if (worker_ptr) {
                        last_published_model = worker_ptr->model_path_for(state).string();
                    }
                    if (state.img_w > 0 && !state.has_result) {
                        if (state.book && worker_ptr && state.page_index >= 0) {
                            worker_ptr->post_page(state, state.page_index, true);
                            schedule_prefetches();
                        } else {
                            state.hints_changed = true;
                        }
                    }
                    if (state.book && worker_ptr && state.spread_view &&
                        state.page_index2 >= 0 && !state.has_result2) {
                        worker_ptr->post_page2(state, /*post_only=*/false);
                    }
                }
            } else if (!init_fail_handled && ist == 2) {
                init_fail_handled = true;
                if (!state.engine_loaded) {
                    state.engine_error = init_error;
                    state.show_settings = true;
                    state.status = "Engine not loaded - fix the weights path in Settings";
                    state.status_is_error = true;
                    push_toast("Engine failed to load", 2);
                    std::fprintf(stderr, "engine load failed (opening Settings): %s\n",
                                 state.engine_error.c_str());
                }
            }
        }

        // Keep the persistent interop texture sized for the current page
        // and effective upscale so the worker's next device upload matches
        // without a CPU fallback.
        const bool huge_display_page =
            state.img_w > 0 && state.img_h > 0 &&
            (std::max(state.img_w, state.img_h) > kDisplayMaxSide);
        if (state.engine_loaded && state.img_w > 0 && state.img_h > 0 &&
            !huge_display_page) {
            const int f = state.upscale2x ? 2 : 1;
            const int rw = state.img_w * f, rh = state.img_h * f;
            if (interop.texture_id() == 0 || interop.width() != rw ||
                interop.height() != rh) {
                if (interop.ensure(backend, rw, rh)) {
                    state.result_tex = interop.texture_id();
                }
            }
        }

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
        const bool w_hit = edge(GLFW_KEY_W, prev_w);
        if (comma_hit && ctrl) state.settings_open_requested = true;
        if (e_hit && ctrl) state.apply_requested = true;
        if (ui.input.focused_id == 0 && ctrl) {
            if (c_hit) state.copy_requested = true;
            if (v_hit) state.paste_requested = true;
            if (o_hit) state.open_requested = true;
            if (s_hit) state.save_requested = true;
            if (w_hit) state.close_requested = true;
        }
        const bool b_hit = edge(GLFW_KEY_B, prev_b);
        if (b_hit) state.tool = UiState::Tool::Brush;
        if (edge(GLFW_KEY_1, prev_1)) state.view_mode = 0;
        if (edge(GLFW_KEY_2, prev_2)) state.view_mode = 1;
        if (edge(GLFW_KEY_3, prev_3)) state.view_mode = 2;
        if (edge(GLFW_KEY_4, prev_4) && state.keep_original_image) {
            state.view_mode = 3;
        }
        if (state.keep_source_colors != prev_keep_source_colors) {
            prev_keep_source_colors = state.keep_source_colors;
            gui_config.keep_source_colors = state.keep_source_colors;
            save_gui_config(gui_config);
        }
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
        {
            // Reader keys come from the queued press events (see
            // UIInput::*_press): taps that land while a frame is busy
            // decoding/colourising are delivered on the next frame instead
            // of being lost by per-frame state sampling. They must still
            // never fire while the user interacts with another control
            // (dragging a slider, typing, Settings open).
            const int nav_next =
                ui.input.key_right_press + ui.input.key_pgdn_press;
            const int nav_prev =
                ui.input.key_left_press + ui.input.key_pgup_press;
            const bool widget_active =
                ui.input.focused_id != 0 || state.show_settings ||
                platform::mouse_down(window) ||
                (ui.active_id != 0 && ui.active_id != UI_UNCLAIMED_ID);
            if (state.book && !widget_active) {
                const int step = state.spread_view ? 2 : 1;
                if (nav_next > 0) {
                    const int delta = (state.reading_rtl ? -step : step) * nav_next;
                    navigate_to(state.page_index + delta);
                }
                if (nav_prev > 0) {
                    const int delta = (state.reading_rtl ? step : -step) * nav_prev;
                    navigate_to(state.page_index + delta);
                }
                if (ui.input.key_home_press > 0) navigate_to(0);
                if (ui.input.key_end_press > 0) {
                    navigate_to(static_cast<int>(state.book->page_count()) - 1);
                }
            }
        }
        if (state.nav_target >= 0) {
            const int target = state.nav_target;
            state.nav_target = -1;
            navigate_to(target);
        }
        if (state.book && state.page_index >= 0) {
            const int desired2 =
                (state.spread_view &&
                 state.page_index + 1 < static_cast<int>(state.book->page_count()))
                    ? state.page_index + 1
                    : -1;
            if (desired2 != state.page_index2 || state.reload_page) {
                load_second_page(desired2);
            }
        } else if (state.page_index2 >= 0) {
            clear_second_page();
        }
        state.reload_page = false;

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
                        open_gray(pinned_in, w, h, {},
                                  std::make_shared<const std::vector<std::uint8_t>>(
                                      bytes));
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
            if (state.book && state.spread_view && state.page_index2 >= 0) {
                if (state.page2_full_needed) {
                    worker_ptr->post_page2(state, /*post_only=*/false);
                } else if (!state.has_result2) {
                    worker_ptr->post_page2(state, /*post_only=*/false);
                } else {
                    worker_ptr->post_page2(state, /*post_only=*/true);
                }
            }
            state.page2_full_needed = false;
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
                if (state.book && state.spread_view && state.page_index2 >= 0) {
                    worker_ptr->post_page2(state, /*post_only=*/!state.page2_full_needed);
                }
                state.page2_full_needed = false;
                state.post_changed = false;
            } else if (state.hints_changed) {
                state.last_job_hint_count = static_cast<int>(state.hints.size());
                state.status =
                    state.hints.empty()
                        ? "Colorizing (no hints)..."
                        : "Colorizing (" + std::to_string(state.hints.size()) +
                              " hints)...";
                worker_ptr->post_full(state, /*force=*/false);
                if (state.book && state.spread_view && state.page_index2 >= 0) {
                    worker_ptr->post_page2(
                        state,
                        /*post_only=*/!state.page2_full_needed && state.has_result2);
                }
                state.page2_full_needed = false;
                state.hints_changed = false;
                state.post_changed = false;
            }
        }
        state.inference_busy = worker_ptr && worker_ptr->busy();

        // Publish a finished result into a texture (UI thread owns GL) and
        // insert it into the LRU page cache.
        if (worker_ptr) {
            std::deque<Worker::Publication> pubs;
            std::string worker_error;
            {
                std::lock_guard<std::mutex> lock(worker_ptr->mutex);
                if (!worker_ptr->pubs_.empty()) {
                    pubs.swap(worker_ptr->pubs_);
                }
                worker_error = worker_ptr->last_error_;
                state.inference_ms = worker_ptr->last_full_ms_;
                state.post_ms = worker_ptr->last_post_ms_;
            }
            for (Worker::Publication& pub : pubs) {
                if (state.img_w <= 0 && !state.book) continue;  // closed: drop stale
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
                                 "[gui-publish] gen=%llu slot=%d page=%d dims=%dx%d sampled_sat=%.2f interop=%d\n",
                                 (unsigned long long)pub.gen, pub.slot, pub.page,
                                 pub.image.w, pub.image.h, sampled_sat,
                                 pub.interop ? 1 : 0);
                }
                if (!pub.model_path.empty()) {
                    const std::string mp = pub.model_path.string();
                    if (mp != last_published_model) {
                        last_published_model = mp;
                        push_toast("Model: " + pub.model_path.filename().string(), 1);
                    }
                }
                // Insert into the LRU cache (keyed by page + full snapshot).
                PageCacheEntry entry;
                entry.page = pub.page;
                entry.size_index = pub.size_index;
                entry.pre_black = pub.params.black_point;
                entry.pre_white = pub.params.white_point;
                entry.pre_gamma = pub.params.gamma;
                entry.dog_clean = pub.params.dog_clean;
                entry.paper_clean = pub.params.paper_clean;
                entry.pastel_revive = pub.params.pastel_revive;
                entry.lab_intensity = pub.params.lab_intensity;
                entry.ink_strength = pub.params.ink_strength;
                entry.color_hold = pub.params.color_hold;
                entry.vibrance = pub.params.vibrance;
                entry.brightness = pub.params.brightness;
                entry.contrast = pub.params.contrast;
                entry.anime4k_strength = pub.params.anime4k_strength;
                entry.upscale_factor = pub.params.upscale_factor;
                entry.model_path = pub.model_path;
                entry.paper_grain = pub.params.paper_grain;
                entry.halftone = pub.params.halftone;
                entry.chromatic_aberration = pub.params.chromatic_aberration;
                entry.print_order[0] = pub.params.print_order[0];
                entry.print_order[1] = pub.params.print_order[1];
                entry.print_order[2] = pub.params.print_order[2];
                entry.hints = pub.hints;
                const std::filesystem::path current_model =
                    worker_ptr->model_path_for(state);
                const bool matches_primary =
                    pub.slot == 0 && pub.page == state.page_index &&
                    cache_key_matches_hints(entry, state, pub.page, current_model,
                                            state.hints) &&
                    (pub.image_token == 0 || pub.image_token == state.image_token) &&
                    (pub.gen == 0 || pub.gen == state.generation);
                const bool matches_second =
                    pub.slot == 1 && state.spread_view &&
                    pub.page == state.page_index2 &&
                    (pub.image_token == 0 || pub.image_token == state.image_token2) &&
                    cache_key_matches_hints(entry, state, pub.page, current_model,
                                            state.hints2);
                if (!matches_primary && !matches_second) {
                    // Prefetch result: move into the cache with no full-image
                    // copy (important for large pages).
                    entry.image = std::move(pub.image);
                } else {
                    entry.image = pub.image;  // copy for the cache
                }
                // Small preview texture for the History panel.
                if (entry.image.w > 0 && entry.image.h > 0 &&
                    !entry.image.rgba.empty()) {
                    const int tw = 30;
                    const int th = std::clamp(
                        static_cast<int>(std::lround(30.0 * entry.image.h / entry.image.w)),
                        16, 44);
                    std::vector<std::uint8_t> thumb(static_cast<std::size_t>(tw) * th * 4);
                    for (int ty = 0; ty < th; ++ty) {
                        const int sy = std::clamp((ty * entry.image.h) / th, 0,
                                                  entry.image.h - 1);
                        for (int tx = 0; tx < tw; ++tx) {
                            const int sx = std::clamp((tx * entry.image.w) / tw, 0,
                                                      entry.image.w - 1);
                            const std::size_t so =
                                (static_cast<std::size_t>(sy) * entry.image.w + sx) * 4;
                            const std::size_t to =
                                (static_cast<std::size_t>(ty) * tw + tx) * 4;
                            thumb[to + 0] = entry.image.rgba[so + 0];
                            thumb[to + 1] = entry.image.rgba[so + 1];
                            thumb[to + 2] = entry.image.rgba[so + 2];
                            thumb[to + 3] = 255;
                        }
                    }
                    entry.thumb_tex = backend.create_texture_rgba(thumb.data(), tw, th, tw * 4);
                    entry.thumb_w = tw;
                    entry.thumb_h = th;
                }
                // Drop stale duplicates with the same cache key.
                const auto same_key = [&](const PageCacheEntry& e) {
                    return e.page == entry.page &&
                           e.size_index == entry.size_index &&
                           e.pre_black == entry.pre_black &&
                           e.pre_white == entry.pre_white &&
                           e.pre_gamma == entry.pre_gamma &&
                           e.dog_clean == entry.dog_clean && e.paper_clean == entry.paper_clean && e.pastel_revive == entry.pastel_revive &&
                           e.lab_intensity == entry.lab_intensity &&
                           e.ink_strength == entry.ink_strength &&
                           e.color_hold == entry.color_hold &&
                           e.vibrance == entry.vibrance &&
                           e.brightness == entry.brightness &&
                           e.contrast == entry.contrast &&
                           e.anime4k_strength == entry.anime4k_strength &&
                           e.upscale_factor == entry.upscale_factor &&
                           e.model_path == entry.model_path &&
                           e.paper_grain == entry.paper_grain &&
                           e.halftone == entry.halftone &&
                           e.chromatic_aberration == entry.chromatic_aberration &&
                           e.print_order[0] == entry.print_order[0] &&
                           e.print_order[1] == entry.print_order[1] &&
                           e.print_order[2] == entry.print_order[2] &&
                           hints_equal(e.hints, entry.hints);
                };
                for (auto it = state.page_cache.begin(); it != state.page_cache.end();) {
                    if (same_key(*it)) {
                        if (it->thumb_tex != 0) backend.destroy_texture(it->thumb_tex);
                        it = state.page_cache.erase(it);
                    } else {
                        ++it;
                    }
                }
                state.page_cache.insert(state.page_cache.begin(), std::move(entry));
                constexpr std::size_t kPageCacheByteBudget =
                    512ull * 1024 * 1024;
                const auto cache_bytes = [&]() {
                    std::size_t total = 0;
                    for (const PageCacheEntry& e : state.page_cache) {
                        total += e.image.rgba.size();
                    }
                    return total;
                };
                while (state.page_cache.size() > 5 ||
                       (state.page_cache.size() > 1 &&
                        cache_bytes() > kPageCacheByteBudget)) {
                    if (state.page_cache.back().thumb_tex != 0) {
                        backend.destroy_texture(state.page_cache.back().thumb_tex);
                    }
                    state.page_cache.pop_back();
                }

                if (matches_primary) {
                    // Small pages: use the zero-copy interop texture. Very
                    // large pages: downscaled bounded texture (see
                    // present_result).
                    present_result(std::move(pub.image));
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
                            if (state.keep_source_colors && state.source_has_color &&
                                state.orig_tex != 0) {
                                state.status =
                                    "Source colors preserved (AI result ready)";
                            } else {
                                state.status =
                                    state.last_job_hint_count <= 0
                                        ? "Colorized (no hints)"
                                        : "Colorized (" +
                                              std::to_string(state.last_job_hint_count) +
                                              " hints)";
                            }
                        }
                    } else {
                        std::fprintf(stderr, "result texture upload failed\n");
                        state.status =
                            "Error: result texture upload failed (GPU out of memory?)";
                        state.status_is_error = true;
                    }
                    schedule_prefetches();
                } else if (matches_second) {
                    display_image2(std::move(pub.image));
                    if (state.has_result2) {
                        state.status = "Colorized spread pages " +
                                       std::to_string(state.page_index + 1) + "-" +
                                       std::to_string(state.page_index2 + 1);
                        state.status_is_error = false;
                    }
                }
            }
            if (pubs.empty() && !worker_error.empty()) {
                state.status = "Inference failed: " + worker_error;
                state.status_is_error = true;
                push_toast("Inference failed", 2);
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
        if (state.close_requested) {
            state.close_requested = false;
            close_document();
        }
        if (state.open_recent_requested) {
            state.open_recent_requested = false;
            const std::string recent_path = state.open_recent_path;
            state.open_recent_path.clear();
            if (!recent_path.empty()) open_file(recent_path);
        }
        if (state.paste_requested) {
            state.paste_requested = false;
            std::vector<std::uint8_t> png;
            if (!platform::clipboard_get_image_png(window, png) || png.empty()) {
                state.status = "Clipboard has no image";
                state.status_is_error = true;
                push_toast("Clipboard has no image", 2);
            } else {
                std::string err;
                int w = 0, h = 0;
                if (manga::decode_gray_from_memory(png.data(), png.size(), ".png",
                                                   pinned_in, kPinnedCapacity, w, h, err)) {
                    open_gray(pinned_in, w, h, {},
                              std::make_shared<const std::vector<std::uint8_t>>(png));
                } else {
                    state.status = "Cannot decode clipboard image: " + err;
                    state.status_is_error = true;
                    push_toast("Cannot decode clipboard image", 2);
                }
            }
        }
        if (state.copy_requested) {
            state.copy_requested = false;
            if (state.keep_source_colors) {
                ensure_original();
                ensure_original2();
            }
            const bool keep1 = state.keep_source_colors && state.source_has_color &&
                               state.orig_tex != 0 && state.original.w > 0 &&
                               state.original.h > 0 && !state.original.rgba.empty();
            const bool keep2 = state.keep_source_colors && state.source_has_color2 &&
                               state.orig_tex2 != 0 && state.original2.w > 0 &&
                               state.original2.h > 0 && !state.original2.rgba.empty();
            const manga::MangaEngine::Image* eff1 =
                keep1 ? &state.original : (state.has_result ? &state.result : nullptr);
            const manga::MangaEngine::Image* eff2 =
                keep2 ? &state.original2 : (state.has_result2 ? &state.result2 : nullptr);
            const bool spread_ready =
                state.book && state.spread_view && state.page_index2 >= 0 &&
                eff1 != nullptr && eff2 != nullptr && eff1->w > 0 && eff1->h > 0 &&
                eff2->w > 0 && eff2->h > 0;
            if (spread_ready && !state.copy_apply_scale) {
                // Let the UI show the spread copy size menu (original or a
                // smaller resolution keeping the aspect ratio).
                state.copy_menu_requested = true;
            } else if (state.book && state.spread_view &&
                       state.page_index2 >= 0 && !spread_ready) {
                state.copy_apply_scale = false;
                state.status = "Waiting for the second page to finish colorizing...";
                state.status_is_error = false;
                push_toast("Second page is still loading", 0);
            } else if (eff1 != nullptr) {
                const int pct = spread_ready ? state.copy_scale_percent : 100;
                state.copy_apply_scale = false;
                std::vector<std::uint8_t> out_rgba;
                int rw = 0, rh = 0;
                bool ok_img = false;
                if (spread_ready) {
                    const auto scaled = [&](int w, int h, int& tw, int& th) {
                        tw = std::max(1, static_cast<int>(
                                             std::lround(w * pct / 100.0)));
                        th = std::max(1, static_cast<int>(
                                             std::lround(h * pct / 100.0)));
                    };
                    const auto& primary = *eff1;
                    const auto& second = *eff2;
                    // RTL: the second page sits on the left of the spread.
                    const manga::MangaEngine::Image& left =
                        state.reading_rtl ? second : primary;
                    const manga::MangaEngine::Image& right =
                        state.reading_rtl ? primary : second;
                    int lw = 0, lh = 0, rw2 = 0, rh2 = 0;
                    scaled(left.w, left.h, lw, lh);
                    scaled(right.w, right.h, rw2, rh2);
                    rw = lw + rw2;
                    rh = std::max(lh, rh2);
                    out_rgba.assign(static_cast<std::size_t>(rw) * rh * 4, 255);
                    const auto blit = [&](const manga::MangaEngine::Image& src,
                                          int tw, int th, int ox, int oy) {
                        if (tw == src.w && th == src.h) {
                            for (int y = 0; y < th; ++y) {
                                const std::uint8_t* srow =
                                    src.rgba.data() +
                                    static_cast<std::size_t>(y) * src.w * 4;
                                std::uint8_t* drow =
                                    out_rgba.data() +
                                    (static_cast<std::size_t>(oy + y) * rw + ox) * 4;
                                std::memcpy(drow, srow,
                                            static_cast<std::size_t>(tw) * 4);
                            }
                            return;
                        }
                        const float sx_scale =
                            static_cast<float>(src.w) / static_cast<float>(tw);
                        const float sy_scale =
                            static_cast<float>(src.h) / static_cast<float>(th);
                        for (int y = 0; y < th; ++y) {
                            const float fy = (y + 0.5f) * sy_scale - 0.5f;
                            int y0 = static_cast<int>(std::floor(fy));
                            const float wy = fy - static_cast<float>(y0);
                            int y1 = y0 + 1;
                            y0 = std::clamp(y0, 0, src.h - 1);
                            y1 = std::clamp(y1, 0, src.h - 1);
                            for (int x = 0; x < tw; ++x) {
                                const float fx = (x + 0.5f) * sx_scale - 0.5f;
                                int x0 = static_cast<int>(std::floor(fx));
                                const float wx = fx - static_cast<float>(x0);
                                int x1 = x0 + 1;
                                x0 = std::clamp(x0, 0, src.w - 1);
                                x1 = std::clamp(x1, 0, src.w - 1);
                                const std::uint8_t* p00 =
                                    src.rgba.data() +
                                    (static_cast<std::size_t>(y0) * src.w + x0) * 4;
                                const std::uint8_t* p10 =
                                    src.rgba.data() +
                                    (static_cast<std::size_t>(y0) * src.w + x1) * 4;
                                const std::uint8_t* p01 =
                                    src.rgba.data() +
                                    (static_cast<std::size_t>(y1) * src.w + x0) * 4;
                                const std::uint8_t* p11 =
                                    src.rgba.data() +
                                    (static_cast<std::size_t>(y1) * src.w + x1) * 4;
                                std::uint8_t* d =
                                    out_rgba.data() +
                                    (static_cast<std::size_t>(oy + y) * rw + ox + x) * 4;
                                for (int c = 0; c < 4; ++c) {
                                    const float top =
                                        p00[c] * (1.0f - wx) + p10[c] * wx;
                                    const float bot =
                                        p01[c] * (1.0f - wx) + p11[c] * wx;
                                    d[c] = static_cast<std::uint8_t>(std::clamp(
                                        static_cast<long>(std::lround(top * (1.0f - wy) +
                                                                       bot * wy)),
                                        0L, 255L));
                                }
                            }
                        }
                    };
                    blit(left, lw, lh, 0, (rh - lh) / 2);
                    blit(right, rw2, rh2, lw, (rh - rh2) / 2);
                    ok_img = true;
                } else {
                    rw = eff1->w;
                    rh = eff1->h;
                    out_rgba = eff1->rgba;
                    ok_img = true;
                }
                if (ok_img) {
                    std::vector<std::uint8_t> bgr(
                        static_cast<std::size_t>(rw) * rh * 3);
                    for (std::size_t i = 0; i < bgr.size() / 3; ++i) {
                        bgr[i * 3 + 0] = out_rgba[i * 4 + 2];
                        bgr[i * 3 + 1] = out_rgba[i * 4 + 1];
                        bgr[i * 3 + 2] = out_rgba[i * 4 + 0];
                    }
                    std::vector<std::uint8_t> png;
                    std::string err;
                    if (manga::encode_bgr_to_memory(bgr.data(), rw, rh, "png", 92,
                                                    png, err) &&
                        platform::clipboard_set_image_png(window, png.data(),
                                                          png.size())) {
                        if (spread_ready) {
                            char msg[96];
                            std::snprintf(msg, sizeof(msg),
                                          "Copied spread (%dx%d)", rw, rh);
                            state.status = msg;
                            state.status_is_error = false;
                            push_toast(msg, 1);
                        } else {
                            state.status = "Copied result to clipboard";
                            state.status_is_error = false;
                            push_toast("Copied result to clipboard", 1);
                        }
                    } else {
                        state.status =
                            "Clipboard copy failed: " +
                            (err.empty() ? std::string("encode error") : err);
                        state.status_is_error = true;
                        push_toast("Clipboard copy failed", 2);
                    }
                }
            }
        }
        if (state.save_requested) {
            state.save_requested = false;
            if (state.keep_source_colors) ensure_original();
            const bool keep1 = state.keep_source_colors && state.source_has_color &&
                               state.orig_tex != 0 && state.original.w > 0 &&
                               !state.original.rgba.empty();
            const manga::MangaEngine::Image* save_img =
                keep1 ? &state.original : (state.has_result ? &state.result : nullptr);
            if (save_img != nullptr) {
                const std::string path = platform::save_file_dialog(
                    "Save colorized page", "*.png *.jpg *.webp", "",
                    (state.current_path.stem().string() + "_color.png").c_str());
                if (!path.empty()) {
                    std::string err;
                    if (manga::MangaEngine::save_image(*save_img, path, 92, &err)) {
                        state.status = "Saved " + path;
                        state.status_is_error = false;
                        push_toast("Saved " + std::filesystem::path(path).filename().string(), 1);
                    } else {
                        state.status = "Save failed: " + err;
                        state.status_is_error = true;
                        push_toast("Save failed", 2);
                    }
                }
            }
        }

        // Batch Process (tab 1): start a background CLI run and poll it.
        if (state.batch_start_requested) {
            state.batch_start_requested = false;
            if (state.batch_running) {
                state.batch_status = "Batch already running";
            } else if (state.current_path.empty()) {
                state.batch_status = "No comic or image loaded";
                push_toast("No comic or image loaded", 2);
            } else {
                if (batch_thread.joinable()) batch_thread.join();
                std::filesystem::path cli =
                    std::filesystem::path(argv[0]).parent_path() / "manga_colorizer";
                if (!std::filesystem::exists(cli)) {
                    cli = "manga_colorizer";
                }
                std::error_code ec;
                const std::filesystem::path out_dir = state.batch_out_buf;
                if (!out_dir.empty()) std::filesystem::create_directories(out_dir, ec);
                const std::filesystem::path model =
                    worker_ptr ? worker_ptr->model_path_for(state)
                               : std::filesystem::path(state.weights_buf);
                static constexpr int kSizesCli[4] = {384, 576, 768, 1024};
                static constexpr const char* kOrderNames[3] = {"ca", "ht", "grain"};
                const bool is_folder = std::filesystem::is_directory(state.current_path, ec);
                const bool is_archive = state.book && !is_folder;
                std::string cmd = shell_quote(cli.string());
                cmd += " --weights " + shell_quote(model.string());
                cmd += " --size " +
                       std::to_string(kSizesCli[std::clamp(state.size_index, 0, 3)]);
                if (is_folder) {
                    cmd += " --input-dir " + shell_quote(state.current_path.string());
                    cmd += " --output-dir " + shell_quote(out_dir.string());
                    cmd += " --format jpg";
                } else if (is_archive) {
                    cmd += " --input " + shell_quote(state.current_path.string());
                    cmd += " --output-dir " + shell_quote(out_dir.string());
                    cmd += " --format jpg";
                } else {
                    std::filesystem::path out_file =
                        out_dir / (state.current_path.stem().string() + "_color.jpg");
                    cmd += " --input " + shell_quote(state.current_path.string());
                    cmd += " --output " + shell_quote(out_file.string());
                }
                const auto add_flag = [&](const char* flag, float value) {
                    char num[32];
                    std::snprintf(num, sizeof(num), "%.4f", value);
                    cmd += " ";
                    cmd += flag;
                    cmd += " ";
                    cmd += num;
                };
                if (!is_folder) {
                    if (state.lab_intensity != 1.0f) add_flag("--lab-intensity", state.lab_intensity);
                    if (state.ink_strength > 0.0f) add_flag("--ink", state.ink_strength);
                    if (state.color_hold > 0.0f) add_flag("--color-hold", state.color_hold);
                    if (state.vibrance != 0.0f) add_flag("--vibrance", state.vibrance);
                    if (state.brightness != 0.0f) add_flag("--brightness", state.brightness);
                    if (state.contrast != 1.0f) add_flag("--contrast", state.contrast);
                    if (state.pre_black > 0.0f || state.pre_white < 1.0f ||
                        state.pre_gamma != 1.0f) {
                        add_flag("--black-point", state.pre_black);
                        add_flag("--white-point", state.pre_white);
                        add_flag("--gamma", state.pre_gamma);
                    }
                    if (state.dog_clean > 0.0f) add_flag("--dog-clean", state.dog_clean);
                    if (state.paper_clean > 0.0f)
                        add_flag("--paper-clean", state.paper_clean);
                    if (state.pastel_revive > 0.0f)
                        add_flag("--pastel-revive", state.pastel_revive);
                }
                if (state.anime4k_strength > 0.0f)
                    add_flag("--anime4k", state.anime4k_strength);
                if (state.upscale2x) cmd += " --upscale 2";
                if (state.paper_grain > 0.0f) add_flag("--paper-grain", state.paper_grain);
                if (state.halftone > 0.0f) add_flag("--halftone", state.halftone);
                if (state.chromatic_aberration > 0.0f)
                    add_flag("--chromatic", state.chromatic_aberration);
                if (!is_folder) {
                    cmd += " --order ";
                    cmd += kOrderNames[std::clamp(state.print_order[0], 0, 2)];
                    cmd += ",";
                    cmd += kOrderNames[std::clamp(state.print_order[1], 0, 2)];
                    cmd += ",";
                    cmd += kOrderNames[std::clamp(state.print_order[2], 0, 2)];
                }
                batch_rc->store(-2);
                state.batch_running = true;
                state.batch_status = "Running batch...";
                state.workspace_tab = 1;
                push_toast("Batch started", 0);
                batch_thread = std::thread([cmd, batch_rc]() {
                    const int r = std::system(cmd.c_str());
                    batch_rc->store(r);
                });
            }
        }
        if (state.batch_running) {
            const int r = batch_rc->load();
            if (r != -2) {
                state.batch_running = false;
                if (r == 0) {
                    state.batch_status = "Batch finished (exit 0)";
                    push_toast("Batch finished", 1);
                } else {
                    int code = r;
                    if (code > 255) code >>= 8;
                    state.batch_status = "Batch failed (exit " + std::to_string(code) + ")";
                    push_toast("Batch failed (exit " + std::to_string(code) + ")", 2);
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
        if (state.settings_apply_requested &&
            init_state.load(std::memory_order_acquire) == 0) {
            state.settings_apply_requested = false;
            state.engine_error = "Engine is still loading, try again in a moment.";
        }
        if (state.settings_apply_requested) {
            state.settings_apply_requested = false;
            std::filesystem::path target = state.weights_buf;
            if (!std::filesystem::exists(target)) {
                target = manga::MangaEngine::resolve_weights_path(target);
            }
            if (!std::filesystem::exists(target)) {
                state.engine_error = "weights file not found: " + target.string();
                push_toast("Weights file not found", 2);
            } else {
                GuiConfig new_cfg;
                new_cfg.weights = target.string();
                new_cfg.size_index = state.size_index;
                new_cfg.lab_intensity = state.lab_intensity;
                new_cfg.ui_scale = std::clamp(
                    static_cast<int>(std::lround(state.ui_scale * 100.0f)), 70, 200);
                new_cfg.keep_source_colors = state.keep_source_colors;
                new_cfg.keep_original_image = state.keep_original_image;
                if (!state.keep_original_image) {
                    state.keep_source_colors = false;
                    if (state.view_mode == 3) state.view_mode = 0;
                }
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
                        if (state.img_w > 0) state.page2_full_needed = true;
                    }
                } else {
                    refresh_models(target);
                    state.show_settings = false;
                    push_toast("Settings saved", 1);
                    if (state.img_w > 0) state.hints_changed = true;
                    if (state.img_w > 0) state.page2_full_needed = true;
                }
            }
        }

        int fb_w = 0, fb_h = 0, win_w = 0, win_h = 0;
        platform::get_framebuffer_size(window, &fb_w, &fb_h);
        platform::get_window_size(window, &win_w, &win_h);
        if (fb_w <= 0 || fb_h <= 0) continue;

        const ViewTransform view =
            compute_view_transform(fb_w, fb_h, win_w, win_h, state.ui_scale);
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

        sync_display_textures();
        manga_draw(&frame_arena, &ui, state);
        ui_end_frame(&frame_arena, &ui);
        if (state.sections_dirty || state.recents_dirty) {
            gui_config.sec_tools = state.open_tools;
            gui_config.sec_palette = state.open_palette;
            gui_config.sec_colorization = state.open_colorization;
            gui_config.sec_presets = state.open_presets;
            gui_config.sec_effects = state.open_effects;
            gui_config.sec_history = state.open_history;
            gui_config.sec_levels = state.open_levels;
            gui_config.recent_images = state.recent_images;
            gui_config.recent_comics = state.recent_comics;
            gui_config.recent_folders = state.recent_folders;
            save_gui_config(gui_config);
            state.sections_dirty = false;
            state.recents_dirty = false;
        }
        if (ui.input.clipboard_out != nullptr) {
            platform::clipboard_set_text(window, ui.input.clipboard_out);
        }

        {
            // GL must not sample the interop texture while the CUDA worker
            // has it mapped for the device->texture copy.
            std::lock_guard<std::mutex> render_lock(interop.mutex);
            backend.set_clear_color(ui.theme->bg_window);
            backend.begin_frame(fb_w, fb_h);
            backend.set_viewport_2d(view.vx, view.vy, view.vw, view.vh, view.scale_x,
                                    view.scale_y);
            dispatch_commands(backend, ui);
            backend.end_frame();
        }

        const int ist_now = init_state.load(std::memory_order_acquire);
        const bool init_done = ist_now != 0;
        const bool idle_ok = !options.wait_idle ||
                             (init_done && (!worker_ptr || !worker_ptr->busy()));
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

    if (init_thread.joinable()) init_thread.join();
    if (batch_thread.joinable()) {
        if (state.batch_running) batch_thread.detach();
        else batch_thread.join();
    }
    if (worker_ptr) worker_ptr->stop_and_join();  // engine outlives worker
    worker_ptr.reset();
    if (worker_gl_ctx != nullptr) glfwDestroyWindow(worker_gl_ctx);
    interop.release(backend);  // unregister CUDA and destroy the result texture
    clear_page_cache();
    clear_second_page();
    if (state.base_tex != 0) backend.destroy_texture(state.base_tex);
    if (state.orig_tex != 0) backend.destroy_texture(state.orig_tex);
    if (state.result_aux_tex != 0) backend.destroy_texture(state.result_aux_tex);
    cudaFreeHost(pinned_in);
    engine_ptr.reset();
    frame_arena.destroy();
    platform::clipboard_shutdown();
    platform::destroy(window);
    return 0;
}