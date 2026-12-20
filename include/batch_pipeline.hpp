#pragma once

// 3-stage producer/consumer batch pipeline over a pinned-memory ring buffer:
//   decode pool (CPU) -> single GPU dispatcher -> encode pool (CPU)
// GPU work per page is enqueued asynchronously (H2D on the transfer stream,
// compute on the compute stream, D2H back on the transfer stream), so the
// H2D of page N+1 overlaps the compute of page N; arena reuse between pages
// is ordered by CUDA events, never by host synchronization.

#include "colorizer.hpp"
#include "tensor.hpp"

#include <cuda_runtime.h>
#include <filesystem>
#include <memory>
#include <string>

namespace manga {

struct BatchConfig {
    std::filesystem::path input_dir;
    std::filesystem::path output_dir;
    std::string format = "png";  // png | jpg | jpeg | webp
    int jpeg_quality = 92;
    int decode_workers = 3;
    int encode_workers = 3;
    int ring_slots = 4;
    int max_long_side = 576;
    float dog_clean = 0.0f;  // DoG lineart clean [0,1] (0 = off, unchanged)
    float pastel_revive = 0.0f;  // OkLch pastel revival [0,1] (0 = off)
    float paper_clean = 0.0f;  // Sauvola paper flatten [0,1] (0 = off)
    float anime4k_strength = 0.0f;  // 0 = off (default output unchanged)
    int upscale_factor = 1;         // 1 or 2
    float paper_grain = 0.0f;
    float halftone = 0.0f;
    float chromatic_aberration = 0.0f;
    int print_order[3] = {0, 1, 2};  // 0=CA, 1=halftone, 2=grain
};

struct BatchResult {
    std::size_t processed = 0;
    std::size_t failed = 0;
    double seconds = 0.0;
    double pages_per_sec = 0.0;
    double decode_ms_per_page = 0.0;
    double gpu_ms_per_page = 0.0;
    double encode_ms_per_page = 0.0;
};

class BatchPipeline {
public:
    BatchPipeline(Colorizer& colorizer, GpuArena& arena, BatchConfig config);
    ~BatchPipeline();
    BatchPipeline(const BatchPipeline&) = delete;
    BatchPipeline& operator=(const BatchPipeline&) = delete;

    // Scans input_dir (natural page order), processes every supported image
    // and returns aggregate metrics. Throws on infrastructure failure.
    BatchResult run();

private:
    struct Slot;
    Colorizer& colorizer_;
    GpuArena& arena_;
    BatchConfig config_;
    std::unique_ptr<Slot[]> slots_;
    int ring_slots_ = 0;
    cudaStream_t stream_transfer_ = nullptr;
    cudaStream_t stream_compute_ = nullptr;
};

}  // namespace manga