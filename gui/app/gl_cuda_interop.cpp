#include "gl_cuda_interop.hpp"

#include "backend/opengl3_backend.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
void clear_cuda_error() { (void)cudaGetLastError(); }
bool interop_disabled_by_env() {
    const char* v = std::getenv("MANGA_NO_INTEROP");
    return v != nullptr && *v != '\0';
}
}  // namespace

bool InteropTexture::register_resource(unsigned int gl_tex) {
    resource_ = nullptr;
    const cudaError_t err = cudaGraphicsGLRegisterImage(
        &resource_, gl_tex, GL_TEXTURE_2D, cudaGraphicsRegisterFlagsWriteDiscard);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "[interop] cudaGraphicsGLRegisterImage failed: %s\n",
                     cudaGetErrorString(err));
        clear_cuda_error();
        resource_ = nullptr;
        return false;
    }
    return true;
}

void InteropTexture::unregister_resource() {
    if (resource_ != nullptr) {
        (void)cudaGraphicsUnregisterResource(resource_);
        clear_cuda_error();
        resource_ = nullptr;
    }
}

bool InteropTexture::ensure(OpenGL3Backend& backend, int w, int h) {
    if (w <= 0 || h <= 0) return false;
    std::lock_guard<std::mutex> lock(mutex);
    if (backend_id_ != 0 && w_ == w && h_ == h) {
        if (resource_ == nullptr && gl_tex_ != 0 && !interop_disabled_by_env()) {
            register_resource(gl_tex_);
        }
        return true;
    }
    if (backend_id_ != 0) {
        unregister_resource();
        if (backend.resize_texture_rgba_empty(backend_id_, w, h)) {
            w_ = w;
            h_ = h;
            gl_tex_ = backend.texture_gl_name(backend_id_);
            if (!interop_disabled_by_env()) register_resource(gl_tex_);
            return true;
        }
        backend.destroy_texture(backend_id_);
        backend_id_ = 0;
        gl_tex_ = 0;
    }
    backend_id_ = backend.create_texture_rgba_empty(w, h);
    if (backend_id_ == 0) return false;
    gl_tex_ = backend.texture_gl_name(backend_id_);
    w_ = w;
    h_ = h;
    if (!interop_disabled_by_env()) {
        register_resource(gl_tex_);  // failure keeps the texture usable via CPU upload
    }
    return true;
}

bool InteropTexture::upload_from_device(const std::uint8_t* rgba_device, int w,
                                        int h) {
    if (rgba_device == nullptr || w <= 0 || h <= 0) return false;
    std::lock_guard<std::mutex> lock(mutex);
    if (resource_ == nullptr || w != w_ || h != h_) return false;
    const auto dbg = []() {
        const char* v = std::getenv("MANGA_INTEROP_DEBUG");
        return v != nullptr && *v != '\0';
    };
    cudaError_t err = cudaGraphicsMapResources(1, &resource_, nullptr);
    if (err != cudaSuccess) {
        if (dbg()) std::fprintf(stderr, "[interop] map failed: %s\n", cudaGetErrorString(err));
        clear_cuda_error();
        return false;
    }
    cudaArray_t array = nullptr;
    err = cudaGraphicsSubResourceGetMappedArray(&array, resource_, 0, 0);
    bool ok = err == cudaSuccess;
    if (!ok && dbg()) std::fprintf(stderr, "[interop] get array failed: %s\n", cudaGetErrorString(err));
    if (ok && array != nullptr) {
        err = cudaMemcpy2DToArray(array, 0, 0, rgba_device,
                                  static_cast<std::size_t>(w) * 4,
                                  static_cast<std::size_t>(w) * 4,
                                  static_cast<std::size_t>(h),
                                  cudaMemcpyDeviceToDevice);
        ok = err == cudaSuccess;
        if (!ok && dbg()) std::fprintf(stderr, "[interop] memcpy2DToArray failed: %s\n", cudaGetErrorString(err));
    } else {
        ok = false;
    }
    err = cudaGraphicsUnmapResources(1, &resource_, nullptr);
    if (err != cudaSuccess) {
        if (dbg()) std::fprintf(stderr, "[interop] unmap failed: %s\n", cudaGetErrorString(err));
        ok = false;
    }
    if (!ok) clear_cuda_error();
    return ok;
}

bool InteropTexture::upload_from_host(OpenGL3Backend& backend,
                                      const std::uint8_t* rgba, int w, int h) {
    std::lock_guard<std::mutex> lock(mutex);
    if (backend_id_ == 0 || w_ != w || h_ != h) return false;
    return backend.upload_texture_rgba(backend_id_, rgba, w, h);
}

void InteropTexture::refresh_mipmaps(OpenGL3Backend& backend) {
    std::lock_guard<std::mutex> lock(mutex);
    if (backend_id_ != 0) backend.generate_mipmaps(backend_id_);
}

void InteropTexture::release(OpenGL3Backend& backend) {
    std::lock_guard<std::mutex> lock(mutex);
    unregister_resource();
    if (backend_id_ != 0) {
        backend.destroy_texture(backend_id_);
        backend_id_ = 0;
    }
    gl_tex_ = 0;
    w_ = 0;
    h_ = 0;
}
