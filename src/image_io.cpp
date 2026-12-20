#include "image_io.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <vector>

#include <spng.h>
#include <turbojpeg.h>
#include <webp/decode.h>
#include <webp/encode.h>

namespace manga {
namespace {

std::string lower_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext;
}

bool read_file_bytes(const std::filesystem::path& path, std::vector<std::uint8_t>& out,
                     std::string& error) {
    // Thread-local scratch reused across calls on this worker thread.
    static thread_local std::vector<std::uint8_t> scratch;
    scratch.clear();
    std::FILE* f = std::fopen(path.string().c_str(), "rb");
    if (f == nullptr) {
        error = "cannot open file";
        return false;
    }
    std::uint8_t chunk[65536];
    std::size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
        scratch.insert(scratch.end(), chunk, chunk + n);
    }
    std::fclose(f);
    out = std::move(scratch);
    scratch = std::vector<std::uint8_t>();
    return true;
}

bool decode_png_bytes(const std::uint8_t* data, std::size_t size, std::uint8_t* dst,
                      std::size_t capacity, int& out_w, int& out_h,
                      std::string& error) {
    spng_ctx* ctx = spng_ctx_new(0);
    bool ok = false;
    if (ctx == nullptr) {
        error = "spng_ctx_new failed";
    } else if (spng_set_png_buffer(ctx, data, size) != SPNG_OK) {
        error = "spng_set_png_buffer failed";
    } else {
        spng_ihdr ihdr{};
        if (spng_get_ihdr(ctx, &ihdr) != SPNG_OK) {
            error = "spng_get_ihdr failed (not a PNG?)";
        } else if (static_cast<std::size_t>(ihdr.width) * ihdr.height > capacity) {
            error = "image exceeds pinned buffer capacity";
        } else {
            // Direct G8 works for grayscale sources; this spng build refuses
            // RGB->G8 conversion (decoded size 0 / invalid format), so fall
            // back to RGB8 into a scratch buffer plus BT.601 luma.
            std::size_t gray_need = 0;
            spng_decoded_image_size(ctx, SPNG_FMT_G8, &gray_need);
            bool done = false;
            if (gray_need > 0 && gray_need <= capacity) {
                const int rc = spng_decode_image(ctx, dst, gray_need, SPNG_FMT_G8,
                                                 SPNG_DECODE_TRNS);
                done = rc == SPNG_OK;
                if (!done) {
                    error = std::string("spng_decode_image(G8): ") + spng_strerror(rc);
                }
            }
            if (!done) {
                std::size_t rgb_need = 0;
                spng_decoded_image_size(ctx, SPNG_FMT_RGB8, &rgb_need);
                std::vector<std::uint8_t> rgb(rgb_need);
                const int rc = spng_decode_image(ctx, rgb.data(), rgb_need,
                                                 SPNG_FMT_RGB8, SPNG_DECODE_TRNS);
                if (rc != SPNG_OK || rgb_need == 0) {
                    error = std::string("spng_decode_image(RGB8): ") + spng_strerror(rc);
                } else {
                    const std::size_t pixels =
                        static_cast<std::size_t>(ihdr.width) * ihdr.height;
                    for (std::size_t i = 0; i < pixels; ++i) {
                        const int r = rgb[i * 3 + 0], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
                        dst[i] = static_cast<std::uint8_t>(
                            (77 * r + 150 * g + 29 * b + 128) >> 8);
                    }
                    done = true;
                }
            }
            if (done) {
                out_w = static_cast<int>(ihdr.width);
                out_h = static_cast<int>(ihdr.height);
                ok = true;
            }
        }
    }
    if (ctx != nullptr) spng_ctx_free(ctx);
    return ok;
}

bool decode_png(const std::filesystem::path& path, std::uint8_t* dst,
                std::size_t capacity, int& out_w, int& out_h, std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, error)) return false;
    return decode_png_bytes(bytes.data(), bytes.size(), dst, capacity, out_w, out_h,
                            error);
}

bool decode_jpeg_bytes(const std::uint8_t* data, std::size_t size, std::uint8_t* dst,
                       std::size_t capacity, int& out_w, int& out_h,
                       std::string& error) {
    tjhandle handle = tjInitDecompress();
    if (handle == nullptr) {
        error = "tjInitDecompress failed";
        return false;
    }
    int w = 0, h = 0, subsamp = 0, colorspace = 0;
    bool ok = false;
    const int rc = tjDecompressHeader3(handle, data,
                                       static_cast<unsigned long>(size), &w, &h,
                                       &subsamp, &colorspace);
    if (rc != 0) {
        error = std::string("tjDecompressHeader3: ") + tjGetErrorStr2(handle);
    } else if (w <= 0 || h <= 0 ||
               static_cast<std::size_t>(w) * static_cast<std::size_t>(h) > capacity) {
        error = "image exceeds pinned buffer capacity";
    } else if (tjDecompress2(handle, data,
                             static_cast<unsigned long>(size), dst, w, 0, h,
                             TJPF_GRAY, 0) != 0) {
        error = std::string("tjDecompress2: ") + tjGetErrorStr2(handle);
    } else {
        out_w = w;
        out_h = h;
        ok = true;
    }
    tjDestroy(handle);
    return ok;
}

bool decode_jpeg(const std::filesystem::path& path, std::uint8_t* dst,
                 std::size_t capacity, int& out_w, int& out_h, std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, error)) return false;
    return decode_jpeg_bytes(bytes.data(), bytes.size(), dst, capacity, out_w, out_h,
                             error);
}

bool decode_webp_bytes(const std::uint8_t* data, std::size_t size, std::uint8_t* dst,
                       std::size_t capacity, int& out_w, int& out_h,
                       std::string& error) {
    int w = 0, h = 0;
    if (!WebPGetInfo(data, size, &w, &h)) {
        error = "WebPGetInfo failed (not a WebP?)";
        return false;
    }
    if (w <= 0 || h <= 0 ||
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) > capacity) {
        error = "image exceeds pinned buffer capacity";
        return false;
    }
    // RGB scratch (thread-local, reused): libwebp has no gray output mode.
    static thread_local std::vector<std::uint8_t> rgb;
    rgb.resize(static_cast<std::size_t>(w) * h * 3);
    if (WebPDecodeRGBInto(data, size, rgb.data(),
                          static_cast<int>(rgb.size()), w * 3) == nullptr) {
        error = "WebPDecodeRGBInto failed";
        return false;
    }
    // BT.601 luma, auto-vectorized at -march=native.
    const std::size_t pixels = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < pixels; ++i) {
        const int r = rgb[i * 3 + 0], g = rgb[i * 3 + 1], b = rgb[i * 3 + 2];
        dst[i] = static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
    }
    out_w = w;
    out_h = h;
    return true;
}

bool decode_webp(const std::filesystem::path& path, std::uint8_t* dst,
                 std::size_t capacity, int& out_w, int& out_h, std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, error)) return false;
    return decode_webp_bytes(bytes.data(), bytes.size(), dst, capacity, out_w, out_h,
                             error);
}

bool encode_png(const std::filesystem::path& path, const std::uint8_t* bgr, int w,
                int h, std::string& error) {
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) {
        error = "cannot open output file";
        return false;
    }
    spng_ctx* ctx = spng_ctx_new(SPNG_CTX_ENCODER);
    bool ok = false;
    if (ctx == nullptr) {
        error = "spng_ctx_new(encoder) failed";
    } else if (spng_set_png_file(ctx, f) != SPNG_OK) {
        error = "spng_set_png_file failed";
    } else {
        spng_ihdr ihdr{};
        ihdr.width = static_cast<std::uint32_t>(w);
        ihdr.height = static_cast<std::uint32_t>(h);
        ihdr.bit_depth = 8;
        ihdr.color_type = SPNG_COLOR_TYPE_TRUECOLOR;
        ihdr.interlace_method = SPNG_INTERLACE_NONE;
        // spng has no BGR8 format: swap in place, encode RGB8, swap back.
        auto* mutable_bgr = const_cast<std::uint8_t*>(bgr);
        const std::size_t pixels = static_cast<std::size_t>(w) * h;
        for (std::size_t i = 0; i < pixels; ++i) {
            std::swap(mutable_bgr[i * 3 + 0], mutable_bgr[i * 3 + 2]);
        }
        // Default zlib level: noticeably smaller clipboard/saved PNGs than
        // level 1 while still fast on a single page.
        (void)spng_set_option(ctx, SPNG_IMG_COMPRESSION_LEVEL, 6);
        int rc = spng_set_ihdr(ctx, &ihdr);
        if (rc == SPNG_OK) {
            // This spng build rejects conversion formats at encode time;
            // SPNG_FMT_PNG (no conversion) streams the RGB8 bytes as-is.
            // FINALIZE writes the IEND chunk; without it libpng rejects the
            // file with "Read Error" (PIL happened to tolerate it).
            rc = spng_encode_image(ctx, bgr, pixels * 3, SPNG_FMT_PNG,
                                   SPNG_ENCODE_FINALIZE);
        }
        for (std::size_t i = 0; i < pixels; ++i) {
            std::swap(mutable_bgr[i * 3 + 0], mutable_bgr[i * 3 + 2]);
        }
        if (rc != SPNG_OK) {
            error = std::string("spng encode: ") + spng_strerror(rc);
        } else {
            ok = true;
        }
    }
    if (ctx != nullptr) spng_ctx_free(ctx);
    std::fclose(f);
    return ok;
}

bool encode_jpeg(const std::filesystem::path& path, const std::uint8_t* bgr, int w,
                 int h, int quality, std::string& error) {
    tjhandle handle = tjInitCompress();
    if (handle == nullptr) {
        error = "tjInitCompress failed";
        return false;
    }
    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;
    bool ok = false;
    if (tjCompress2(handle, bgr, w, 0, h, TJPF_BGR, &jpeg_buf, &jpeg_size,
                    TJSAMP_444, quality, 0) != 0) {
        error = std::string("tjCompress2: ") + tjGetErrorStr2(handle);
    } else {
        std::FILE* f = std::fopen(path.string().c_str(), "wb");
        if (f == nullptr) {
            error = "cannot open output file";
        } else {
            ok = std::fwrite(jpeg_buf, 1, jpeg_size, f) == jpeg_size;
            if (!ok) error = "short write on JPEG output";
            std::fclose(f);
        }
    }
    if (jpeg_buf != nullptr) tjFree(jpeg_buf);
    tjDestroy(handle);
    return ok;
}

bool encode_webp(const std::filesystem::path& path, const std::uint8_t* bgr, int w,
                 int h, int quality, std::string& error) {
    std::uint8_t* out = nullptr;  // allocated by libwebp, freed below
    const std::size_t written = WebPEncodeBGR(
        bgr, w, h, w * 3, static_cast<float>(quality), &out);
    if (written == 0 || out == nullptr) {
        error = "WebPEncodeBGR failed";
        if (out != nullptr) WebPFree(out);
        return false;
    }
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (f == nullptr) {
        error = "cannot open output file";
        WebPFree(out);
        return false;
    }
    const bool ok = std::fwrite(out, 1, written, f) == written;
    WebPFree(out);
    if (!ok) error = "short write on WebP output";
    std::fclose(f);
    return ok;
}

}  // namespace

bool decode_gray_to_buffer(const std::filesystem::path& path, std::uint8_t* dst,
                           std::size_t dst_capacity, int& out_w, int& out_h,
                           std::string& error) {
    if (dst == nullptr || dst_capacity == 0) {
        error = "null/empty decode buffer";
        return false;
    }
    const std::string ext = lower_ext(path);
    if (ext == ".png") return decode_png(path, dst, dst_capacity, out_w, out_h, error);
    if (ext == ".jpg" || ext == ".jpeg") {
        return decode_jpeg(path, dst, dst_capacity, out_w, out_h, error);
    }
    if (ext == ".webp") return decode_webp(path, dst, dst_capacity, out_w, out_h, error);
    error = "unsupported image extension '" + ext + "'";
    return false;
}

bool encode_bgr_to_file(const std::filesystem::path& path, const std::uint8_t* bgr,
                        int w, int h, const std::string& format, int quality,
                        std::string& error) {
    if (bgr == nullptr || w <= 0 || h <= 0) {
        error = "bad encode args";
        return false;
    }
    std::string fmt = format;
    std::transform(fmt.begin(), fmt.end(), fmt.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (fmt == "png") return encode_png(path, bgr, w, h, error);
    if (fmt == "jpg" || fmt == "jpeg") return encode_jpeg(path, bgr, w, h, quality, error);
    if (fmt == "webp") return encode_webp(path, bgr, w, h, quality, error);
    error = "unsupported encode format '" + format + "'";
    return false;
}

bool decode_png_rgb_bytes(const std::uint8_t* data, std::size_t size,
                          std::uint8_t* dst, std::size_t capacity, int& out_w,
                          int& out_h, std::string& error) {
    spng_ctx* ctx = spng_ctx_new(0);
    bool ok = false;
    if (ctx == nullptr) {
        error = "spng_ctx_new failed";
    } else if (spng_set_png_buffer(ctx, data, size) != SPNG_OK) {
        error = "spng_set_png_buffer failed";
    } else {
        spng_ihdr ihdr{};
        if (spng_get_ihdr(ctx, &ihdr) != SPNG_OK) {
            error = "spng_get_ihdr failed (not a PNG?)";
        } else {
            const std::size_t pixels =
                static_cast<std::size_t>(ihdr.width) * ihdr.height;
            std::size_t rgb_need = 0;
            spng_decoded_image_size(ctx, SPNG_FMT_RGB8, &rgb_need);
            if (pixels > capacity || rgb_need == 0 || rgb_need > capacity * 3) {
                error = "image exceeds pinned buffer capacity";
            } else if (spng_decode_image(ctx, dst, rgb_need, SPNG_FMT_RGB8,
                                         SPNG_DECODE_TRNS) != SPNG_OK) {
                error = "spng_decode_image(RGB8) failed";
            } else {
                out_w = static_cast<int>(ihdr.width);
                out_h = static_cast<int>(ihdr.height);
                ok = true;
            }
        }
    }
    if (ctx != nullptr) spng_ctx_free(ctx);
    return ok;
}

bool decode_jpeg_rgb_bytes(const std::uint8_t* data, std::size_t size,
                           std::uint8_t* dst, std::size_t capacity, int& out_w,
                           int& out_h, std::string& error) {
    tjhandle handle = tjInitDecompress();
    if (handle == nullptr) {
        error = "tjInitDecompress failed";
        return false;
    }
    int w = 0, h = 0, subsamp = 0, colorspace = 0;
    bool ok = false;
    const int rc = tjDecompressHeader3(handle, data,
                                       static_cast<unsigned long>(size), &w, &h,
                                       &subsamp, &colorspace);
    if (rc != 0) {
        error = std::string("tjDecompressHeader3: ") + tjGetErrorStr2(handle);
    } else if (w <= 0 || h <= 0 ||
               static_cast<std::size_t>(w) * static_cast<std::size_t>(h) > capacity) {
        error = "image exceeds pinned buffer capacity";
    } else if (tjDecompress2(handle, data,
                             static_cast<unsigned long>(size), dst, w, 0, h,
                             TJPF_RGB, 0) != 0) {
        error = std::string("tjDecompress2(RGB): ") + tjGetErrorStr2(handle);
    } else {
        out_w = w;
        out_h = h;
        ok = true;
    }
    tjDestroy(handle);
    return ok;
}

bool decode_webp_rgb_bytes(const std::uint8_t* data, std::size_t size,
                           std::uint8_t* dst, std::size_t capacity, int& out_w,
                           int& out_h, std::string& error) {
    int w = 0, h = 0;
    if (!WebPGetInfo(data, size, &w, &h)) {
        error = "WebPGetInfo failed (not a WebP?)";
        return false;
    }
    if (w <= 0 || h <= 0 ||
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) > capacity) {
        error = "image exceeds pinned buffer capacity";
        return false;
    }
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 3;
    if (WebPDecodeRGBInto(data, size, dst, static_cast<int>(bytes), w * 3) == nullptr) {
        error = "WebPDecodeRGBInto failed";
        return false;
    }
    out_w = w;
    out_h = h;
    return true;
}

bool decode_gray_from_memory(const std::uint8_t* data, std::size_t size,
                             const std::string& ext_hint, std::uint8_t* dst,
                             std::size_t dst_capacity, int& out_w, int& out_h,
                             std::string& error) {
    if (data == nullptr || size == 0 || dst == nullptr) {
        error = "null/empty image buffer";
        return false;
    }
    std::string ext = ext_hint;
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (!ext.empty() && ext.front() != '.') ext = "." + ext;
    if (ext.empty()) {  // sniff magic bytes (clipboard / drag payloads)
        if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' &&
            data[3] == 'G') {
            ext = ".png";
        } else if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 &&
                   data[2] == 0xFF) {
            ext = ".jpg";
        } else if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
                   std::memcmp(data + 8, "WEBP", 4) == 0) {
            ext = ".webp";
        }
    }
    if (ext == ".png") {
        return decode_png_bytes(data, size, dst, dst_capacity, out_w, out_h, error);
    }
    if (ext == ".jpg" || ext == ".jpeg") {
        return decode_jpeg_bytes(data, size, dst, dst_capacity, out_w, out_h, error);
    }
    if (ext == ".webp") {
        return decode_webp_bytes(data, size, dst, dst_capacity, out_w, out_h, error);
    }
    error = "unsupported or unrecognized image payload";
    return false;
}

bool decode_rgb_from_memory(const std::uint8_t* data, std::size_t size,
                            const std::string& ext_hint, std::uint8_t* dst,
                            std::size_t dst_capacity, int& out_w, int& out_h,
                            std::string& error) {
    if (data == nullptr || size == 0 || dst == nullptr) {
        error = "null/empty image buffer";
        return false;
    }
    std::string ext = ext_hint;
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (!ext.empty() && ext.front() != '.') ext = "." + ext;
    if (ext.empty()) {
        if (size >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' &&
            data[3] == 'G') {
            ext = ".png";
        } else if (size >= 3 && data[0] == 0xFF && data[1] == 0xD8 &&
                   data[2] == 0xFF) {
            ext = ".jpg";
        } else if (size >= 12 && std::memcmp(data, "RIFF", 4) == 0 &&
                   std::memcmp(data + 8, "WEBP", 4) == 0) {
            ext = ".webp";
        }
    }
    if (ext == ".png") {
        return decode_png_rgb_bytes(data, size, dst, dst_capacity, out_w, out_h,
                                    error);
    }
    if (ext == ".jpg" || ext == ".jpeg") {
        return decode_jpeg_rgb_bytes(data, size, dst, dst_capacity, out_w, out_h,
                                     error);
    }
    if (ext == ".webp") {
        return decode_webp_rgb_bytes(data, size, dst, dst_capacity, out_w, out_h,
                                     error);
    }
    error = "unsupported or unrecognized image payload";
    return false;
}

bool decode_rgb_to_buffer(const std::filesystem::path& path, std::uint8_t* dst,
                          std::size_t dst_capacity, int& out_w, int& out_h,
                          std::string& error) {
    std::vector<std::uint8_t> bytes;
    if (!read_file_bytes(path, bytes, error)) return false;
    return decode_rgb_from_memory(bytes.data(), bytes.size(), lower_ext(path), dst,
                                  dst_capacity, out_w, out_h, error);
}

bool decode_image_from_memory(const std::uint8_t* data, std::size_t size,
                              const std::string& ext_hint, std::uint8_t* dst,
                              std::size_t dst_capacity, int& out_w, int& out_h,
                              std::string& error) {
    return decode_gray_from_memory(data, size, ext_hint, dst, dst_capacity, out_w,
                                   out_h, error);
}

bool encode_bgr_to_memory(const std::uint8_t* bgr, int w, int h,
                          const std::string& format, int quality,
                          std::vector<std::uint8_t>& out, std::string& error) {
    // Route through a temp file: the spng/turbojpeg encoders stream to FILE*
    // or allocate their own output; a single temp round-trip keeps one code
    // path for file and memory encoding (clipboard copies are user-paced).
    static thread_local unsigned counter = 0;
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() /
        ("manga_enc_" + std::to_string(++counter) + ".bin");
    if (!encode_bgr_to_file(tmp, bgr, w, h, format, quality, error)) return false;
    if (!read_file_bytes(tmp, out, error)) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return true;
}

bool has_supported_image_extension(const std::filesystem::path& path) {
    const std::string ext = lower_ext(path);
    return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp";
}

}  // namespace manga