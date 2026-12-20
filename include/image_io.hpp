#pragma once

// Native SIMD image codecs (no OpenCV): libjpeg-turbo, libwebp, libspng.
// Decode writes grayscale directly into the caller's (pinned) buffer;
// encode consumes packed BGR888 in that same buffer.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace manga {

// Decodes path (.jpg/.jpeg/.png/.webp) to 8-bit grayscale in dst[0..w*h).
// Returns false with a message on failure (unsupported/corrupt/too big for
// dst_capacity). No intermediate grayscale heap buffer is used: JPEG goes
// straight to dst via TJPF_GRAY, PNG via SPNG_FMT_G8, WebP decodes to RGB
// in a thread-local scratch and converts to luma in place into dst.
bool decode_gray_to_buffer(const std::filesystem::path& path, std::uint8_t* dst,
                           std::size_t dst_capacity, int& out_w, int& out_h,
                           std::string& error);

// Decodes path (.jpg/.jpeg/.png/.webp) to packed RGB888 in dst
// (w*h*3 bytes). dst_capacity is the maximum number of pixels (same unit as
// decode_gray_to_buffer). Used by the GUI to keep the true original image.
bool decode_rgb_to_buffer(const std::filesystem::path& path, std::uint8_t* dst,
                          std::size_t dst_capacity, int& out_w, int& out_h,
                          std::string& error);

// Same as above for clipboard/drag in-memory payloads.
bool decode_rgb_from_memory(const std::uint8_t* data, std::size_t size,
                            const std::string& ext_hint, std::uint8_t* dst,
                            std::size_t dst_capacity, int& out_w, int& out_h,
                            std::string& error);

// Encodes packed BGR888 (w*h*3 bytes) to path. format is one of
// "png" (spng, level 1), "jpg"/"jpeg" (turbojpeg 4:4:4, quality),
// "webp" (quality). PNG has no BGR format in spng: the buffer is channel-
// swapped in place, encoded as RGB8, then swapped back.
bool encode_bgr_to_file(const std::filesystem::path& path, const std::uint8_t* bgr,
                        int w, int h, const std::string& format, int quality,
                        std::string& error);

bool has_supported_image_extension(const std::filesystem::path& path);

// Generic in-memory decode (same grayscale semantics as
// decode_gray_from_memory; ext_hint may be empty to sniff magic bytes).
bool decode_image_from_memory(const std::uint8_t* data, std::size_t size,
                              const std::string& ext_hint, std::uint8_t* dst,
                              std::size_t dst_capacity, int& out_w, int& out_h,
                              std::string& error);

// Decode from an in-memory image (clipboard/drag payloads). ext_hint is
// ".png"/".jpg"/".webp" (dot optional) or empty to sniff the magic bytes.
bool decode_gray_from_memory(const std::uint8_t* data, std::size_t size,
                             const std::string& ext_hint, std::uint8_t* dst,
                             std::size_t dst_capacity, int& out_w, int& out_h,
                             std::string& error);

// Encodes packed BGR888 to a memory buffer (via a temporary file; used for
// clipboard PNG payloads).
bool encode_bgr_to_memory(const std::uint8_t* bgr, int w, int h,
                          const std::string& format, int quality,
                          std::vector<std::uint8_t>& out, std::string& error);

}  // namespace manga