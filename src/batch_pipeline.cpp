#include "batch_pipeline.hpp"

#include "image_io.hpp"
#include "kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace manga {
namespace {

// Per-slot pinned capacity: 32 MP grayscale in, 96 MB BGR out (3x in bytes).
constexpr std::size_t kSlotInBytes = 32ull * 1024 * 1024;
constexpr std::size_t kSlotOutBytes = 3 * kSlotInBytes;

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
        .count();
}

// Natural page order: digit runs compare numerically ("p2" < "p10").
bool natural_less(const std::string& a, const std::string& b) {
    std::size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const bool da = std::isdigit(static_cast<unsigned char>(a[i])) != 0;
        const bool db = std::isdigit(static_cast<unsigned char>(b[j])) != 0;
        if (da && db) {
            std::size_t i2 = i, j2 = j;
            while (i2 < a.size() && std::isdigit(static_cast<unsigned char>(a[i2]))) ++i2;
            while (j2 < b.size() && std::isdigit(static_cast<unsigned char>(b[j2]))) ++j2;
            const std::string na = a.substr(i, i2 - i), nb = b.substr(j, j2 - j);
            const std::string ta = na.substr(na.find_first_not_of('0'));
            const std::string tb = nb.substr(nb.find_first_not_of('0'));
            if (ta.size() != tb.size()) return ta.size() < tb.size();
            if (ta != tb) return ta < tb;
            i = i2;
            j = j2;
            continue;
        }
        if (a[i] != b[j]) return a[i] < b[j];
        ++i;
        ++j;
    }
    return a.size() < b.size();
}

}  // namespace

struct BatchPipeline::Slot {
    std::uint8_t* pinned_in = nullptr;
    std::uint8_t* pinned_out = nullptr;
    int in_w = 0, in_h = 0;
    int out_w = 0, out_h = 0;
    std::size_t pinned_out_cap = 0;
    std::filesystem::path src;
    std::filesystem::path dst;
    cudaEvent_t ev_transfer_done = nullptr;
    cudaEvent_t ev_compute_done = nullptr;
    cudaEvent_t ev_done = nullptr;
    cudaEvent_t ev_gpu_begin = nullptr;
    cudaEvent_t ev_gpu_end = nullptr;
    double gpu_ms = 0.0;
};

BatchPipeline::BatchPipeline(Colorizer& colorizer, GpuArena& arena, BatchConfig config)
    : colorizer_(colorizer), arena_(arena), config_(std::move(config)) {
    ring_slots_ = std::max(1, config_.ring_slots);
    slots_ = std::make_unique<Slot[]>(static_cast<std::size_t>(ring_slots_));
    for (int i = 0; i < ring_slots_; ++i) {
        Slot& slot = slots_[i];
        CUDA_CHECK(cudaMallocHost(&slot.pinned_in, kSlotInBytes));
        CUDA_CHECK(cudaMallocHost(&slot.pinned_out, kSlotOutBytes));
        slot.pinned_out_cap = kSlotOutBytes;
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ev_transfer_done, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ev_compute_done, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ev_done, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ev_gpu_begin, 0));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot.ev_gpu_end, 0));
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_transfer_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_compute_, cudaStreamNonBlocking));
}

BatchPipeline::~BatchPipeline() {
    if (slots_) {
        for (int i = 0; i < ring_slots_; ++i) {
            Slot& slot = slots_[i];
            if (slot.ev_transfer_done) cudaEventDestroy(slot.ev_transfer_done);
            if (slot.ev_compute_done) cudaEventDestroy(slot.ev_compute_done);
            if (slot.ev_done) cudaEventDestroy(slot.ev_done);
            if (slot.ev_gpu_begin) cudaEventDestroy(slot.ev_gpu_begin);
            if (slot.ev_gpu_end) cudaEventDestroy(slot.ev_gpu_end);
            if (slot.pinned_in) cudaFreeHost(slot.pinned_in);
            if (slot.pinned_out) cudaFreeHost(slot.pinned_out);
        }
    }
    if (stream_transfer_ != nullptr) cudaStreamDestroy(stream_transfer_);
    if (stream_compute_ != nullptr) cudaStreamDestroy(stream_compute_);
}

BatchResult BatchPipeline::run() {
    std::vector<std::filesystem::path> files;
    for (const auto& entry :
         std::filesystem::directory_iterator(config_.input_dir)) {
        if (entry.is_regular_file() &&
            has_supported_image_extension(entry.path())) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const std::filesystem::path& a,
                                              const std::filesystem::path& b) {
        return natural_less(a.filename().string(), b.filename().string());
    });
    std::error_code ec;
    std::filesystem::create_directories(config_.output_dir, ec);

    BatchResult result;
    if (files.empty()) {
        result.seconds = 0.0;
        return result;
    }

    std::mutex mutex;
    std::condition_variable cv_free, cv_gpu, cv_enc;
    std::deque<int> free_slots, gpu_queue, enc_queue;
    for (int i = ring_slots_ - 1; i >= 0; --i) free_slots.push_back(i);
    int decode_workers_done = 0;
    bool gpu_done = false;
    bool aborting = false;

    std::atomic<std::size_t> next_file{0};
    std::atomic<std::size_t> processed{0}, failed{0}, decode_calls{0};
    std::atomic<double> sum_decode_ms{0.0}, sum_gpu_ms{0.0}, sum_encode_ms{0.0};

    const int decode_workers = std::max(1, config_.decode_workers);
    const int encode_workers = std::max(1, config_.encode_workers);
    const auto total_start = std::chrono::steady_clock::now();

    std::exception_ptr gpu_error;
    {
        std::vector<std::jthread> decode_threads;
        std::vector<std::jthread> encode_threads;
        decode_threads.reserve(static_cast<std::size_t>(decode_workers));
        encode_threads.reserve(static_cast<std::size_t>(encode_workers));

        for (int t = 0; t < decode_workers; ++t) {
            decode_threads.emplace_back([&]() {
                while (true) {
                    const std::size_t idx = next_file.fetch_add(1);
                    if (idx >= files.size()) break;
                    int s = -1;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        cv_free.wait(lock, [&]() {
                            return !free_slots.empty() || aborting;
                        });
                        if (free_slots.empty()) break;
                        s = free_slots.front();
                        free_slots.pop_front();
                    }
                    Slot& slot = slots_[s];
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string error;
                    int w = 0, h = 0;
                    const bool ok = decode_gray_to_buffer(files[idx], slot.pinned_in,
                                                          kSlotInBytes, w, h, error);
                    const double ms = ms_since(t0);
                    sum_decode_ms.fetch_add(ms);
                    decode_calls.fetch_add(1);
                    if (!ok) {
                        std::fprintf(stderr, "decode failed %s: %s\n",
                                     files[idx].string().c_str(), error.c_str());
                        failed.fetch_add(1);
                        std::lock_guard<std::mutex> lock(mutex);
                        free_slots.push_back(s);
                        cv_free.notify_one();
                        continue;
                    }
                    slot.in_w = w;
                    slot.in_h = h;
                    slot.src = files[idx];
                    slot.dst = config_.output_dir /
                               (files[idx].stem().string() + "." + config_.format);
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        gpu_queue.push_back(s);
                    }
                    cv_gpu.notify_one();
                }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ++decode_workers_done;
                }
                cv_gpu.notify_all();
            });
        }

        for (int t = 0; t < encode_workers; ++t) {
            encode_threads.emplace_back([&]() {
                while (true) {
                    int s = -1;
                    {
                        std::unique_lock<std::mutex> lock(mutex);
                        cv_enc.wait(lock, [&]() {
                            return !enc_queue.empty() || gpu_done || aborting;
                        });
                        if (enc_queue.empty()) break;
                        s = enc_queue.front();
                        enc_queue.pop_front();
                    }
                    Slot& slot = slots_[s];
                    CUDA_CHECK(cudaEventSynchronize(slot.ev_done));
                    float gpu_ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, slot.ev_gpu_begin,
                                                    slot.ev_gpu_end));
                    slot.gpu_ms = static_cast<double>(gpu_ms);
                    sum_gpu_ms.fetch_add(slot.gpu_ms);
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string error;
                    const bool ok = encode_bgr_to_file(slot.dst, slot.pinned_out,
                                                       slot.out_w, slot.out_h,
                                                       config_.format,
                                                       config_.jpeg_quality, error);
                    sum_encode_ms.fetch_add(ms_since(t0));
                    if (!ok) {
                        std::fprintf(stderr, "encode failed %s: %s\n",
                                     slot.dst.string().c_str(), error.c_str());
                        failed.fetch_add(1);
                    } else {
                        processed.fetch_add(1);
                    }
                    {
                        std::lock_guard<std::mutex> lock(mutex);
                        free_slots.push_back(s);
                    }
                    cv_free.notify_one();
                }
            });
        }

        // GPU dispatcher (this thread): enqueue pages asynchronously. Host
        // arena rewinds between pages are safe because stream/event
        // ordering serializes every reuse of the same device addresses.
        try {
            while (true) {
                int s = -1;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cv_gpu.wait(lock, [&]() {
                        return !gpu_queue.empty() ||
                               decode_workers_done >= decode_workers || aborting;
                    });
                    if (gpu_queue.empty()) break;
                    s = gpu_queue.front();
                    gpu_queue.pop_front();
                }
                Slot& slot = slots_[s];
                const std::size_t in_bytes =
                    static_cast<std::size_t>(slot.in_w) * slot.in_h;
                const auto session = arena_.mark();
                auto* gray_dev =
                    reinterpret_cast<std::uint8_t*>(arena_.alloc_bytes(in_bytes));
                CUDA_CHECK(cudaMemcpyAsync(gray_dev, slot.pinned_in, in_bytes,
                                           cudaMemcpyHostToDevice, stream_transfer_));
                CUDA_CHECK(cudaEventRecord(slot.ev_transfer_done, stream_transfer_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_compute_, slot.ev_transfer_done));
                CUDA_CHECK(cudaEventRecord(slot.ev_gpu_begin, stream_compute_));
                const std::uint8_t* gray_src = gray_dev;
                if (config_.dog_clean > 0.0f || config_.paper_clean > 0.0f) {
                    auto* gray_pre = reinterpret_cast<std::uint8_t*>(
                        arena_.alloc_bytes(in_bytes));
                    CUDA_CHECK(cudaMemcpyAsync(gray_pre, gray_dev, in_bytes,
                                               cudaMemcpyDeviceToDevice,
                                               stream_compute_));
                    if (config_.paper_clean > 0.0f) {
                        const std::size_t cells =
                            static_cast<std::size_t>((slot.in_w + 15) / 16) *
                            ((slot.in_h + 15) / 16);
                        auto* smean = reinterpret_cast<float*>(
                            arena_.alloc_bytes(cells * sizeof(float)));
                        auto* sstd = reinterpret_cast<float*>(
                            arena_.alloc_bytes(cells * sizeof(float)));
                        sauvola_clean_u8(gray_pre, smean, sstd, gray_pre, slot.in_w,
                                         slot.in_h, config_.paper_clean,
                                         stream_compute_);
                    }
                    if (config_.dog_clean > 0.0f) {
                        auto* dog_tmp = reinterpret_cast<std::uint8_t*>(
                            arena_.alloc_bytes(in_bytes));
                        dog_lineart_u8(gray_pre, dog_tmp, gray_dev, gray_pre,
                                       slot.in_w, slot.in_h, config_.dog_clean,
                                       stream_compute_);
                    }
                    gray_src = gray_pre;
                }
                PackedInput packed = colorizer_.prepare(gray_src, slot.in_h, slot.in_w,
                                                        {}, stream_compute_);
                ForwardOutput fwd = colorizer_.forward(packed, stream_compute_);
                auto* out_dev =
                    reinterpret_cast<std::uint8_t*>(arena_.alloc_bytes(in_bytes * 3));
                LabFuseParams lab_params;
                lab_params.pastel_revive = config_.pastel_revive;
                lab_fuse_highres_u8(fwd.color, gray_src, slot.in_h, slot.in_w, out_dev,
                                    lab_params, stream_compute_);
                const Anime4kOutput fin = anime4k_finish_u8(
                    out_dev, slot.in_w, slot.in_h, config_.anime4k_strength,
                    config_.upscale_factor, arena_, stream_compute_);
                const PrintFinishOutput pfin = print_finish_u8(
                    fin.data, fin.w, fin.h,
                    {config_.paper_grain, config_.halftone,
                     config_.chromatic_aberration,
                     {config_.print_order[0], config_.print_order[1],
                      config_.print_order[2]}},
                    arena_, stream_compute_);
                slot.out_w = pfin.w;
                slot.out_h = pfin.h;
                const std::size_t out_bytes =
                    static_cast<std::size_t>(pfin.w) * pfin.h * 3;
                if (out_bytes > slot.pinned_out_cap) {
                    // Slot is owned by the GPU dispatcher here (encode
                    // workers only touch other slots): grow its pinned
                    // output to the upscaled size exactly once per size.
                    cudaFreeHost(slot.pinned_out);
                    CUDA_CHECK(cudaMallocHost(&slot.pinned_out, out_bytes));
                    slot.pinned_out_cap = out_bytes;
                }
                CUDA_CHECK(cudaEventRecord(slot.ev_gpu_end, stream_compute_));
                CUDA_CHECK(cudaEventRecord(slot.ev_compute_done, stream_compute_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_transfer_, slot.ev_compute_done));
                CUDA_CHECK(cudaMemcpyAsync(slot.pinned_out, pfin.data, out_bytes,
                                           cudaMemcpyDeviceToHost, stream_transfer_));
                CUDA_CHECK(cudaEventRecord(slot.ev_done, stream_transfer_));
                arena_.rewind(session);
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    enc_queue.push_back(s);
                }
                cv_enc.notify_one();
            }
        } catch (...) {
            gpu_error = std::current_exception();
            std::lock_guard<std::mutex> lock(mutex);
            aborting = true;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            gpu_done = true;
        }
        cv_enc.notify_all();
        cv_gpu.notify_all();
        cv_free.notify_all();
        // jthreads join here (decode/encode workers drain and exit).
    }

    result.seconds = ms_since(total_start) / 1000.0;
    result.processed = processed.load();
    result.failed = failed.load();
    if (result.seconds > 0.0 && result.processed > 0) {
        result.pages_per_sec =
            static_cast<double>(result.processed) / result.seconds;
    }
    const double decode_calls_d = static_cast<double>(decode_calls.load());
    if (decode_calls_d > 0) {
        result.decode_ms_per_page = sum_decode_ms.load() / decode_calls_d;
    }
    if (result.processed > 0) {
        result.gpu_ms_per_page =
            sum_gpu_ms.load() / static_cast<double>(result.processed);
        result.encode_ms_per_page =
            sum_encode_ms.load() / static_cast<double>(result.processed);
    }
    if (gpu_error) std::rethrow_exception(gpu_error);
    return result;
}

}  // namespace manga