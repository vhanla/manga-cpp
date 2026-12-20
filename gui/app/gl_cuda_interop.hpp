#pragma once

// Zero-copy CUDA->OpenGL display bridge for the result texture: the CUDA
// worker copies the engine's persistent device RGBA output straight into a
// GL texture array (cudaGraphicsGLRegisterImage + cudaMemcpy2DToArray), so
// the UI thread only draws the existing texture id: no host conversion, no
// glTexImage2D upload and no texture recreation per publication.

#include <cstdint>
#include <mutex>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

class OpenGL3Backend;

class InteropTexture {
public:
    InteropTexture() = default;
    ~InteropTexture() = default;
    InteropTexture(const InteropTexture&) = delete;
    InteropTexture& operator=(const InteropTexture&) = delete;

    // UI thread with the GL context current. Creates the backend-registered
    // RGBA texture on first use, resizes and re-registers it when the
    // dimensions change. Returns true when a usable backend texture exists
    // (CUDA registration may still have failed; check interop_ready()).
    bool ensure(OpenGL3Backend& backend, int w, int h);

    // Worker thread: copies w*h RGBA8 pixels from device memory into the
    // registered GL texture. Returns false when the texture is missing, has
    // different dimensions, or any CUDA interop call fails (the caller then
    // falls back to the CPU upload path).
    bool upload_from_device(const std::uint8_t* rgba_device, int w, int h);

    // UI thread (GL context current): uploads a host RGBA buffer into the
    // same texture (cache hits / interop fallback).
    bool upload_from_host(OpenGL3Backend& backend, const std::uint8_t* rgba,
                          int w, int h);

    // UI thread (GL context current): regenerates the mip chain after a
    // CUDA-side update (the worker cannot issue GL calls).
    void refresh_mipmaps(OpenGL3Backend& backend);

    // UI thread (GL context current): unregisters CUDA and destroys the GL
    // texture. Safe to call when nothing was created.
    void release(OpenGL3Backend& backend);

    uint64_t texture_id() const { return backend_id_; }
    int width() const { return w_; }
    int height() const { return h_; }
    bool interop_ready() const { return resource_ != nullptr; }

    // Held by the UI thread across the GL render pass and by the worker
    // while CUDA has the texture mapped: GL must never sample a mapped one.
    std::mutex mutex;

private:
    bool register_resource(unsigned int gl_tex);
    void unregister_resource();

    uint64_t backend_id_ = 0;
    unsigned int gl_tex_ = 0;
    cudaGraphicsResource_t resource_ = nullptr;
    int w_ = 0;
    int h_ = 0;
};
