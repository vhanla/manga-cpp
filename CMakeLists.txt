cmake_minimum_required(VERSION 3.24)

# Single source of truth for the release version (packaging scripts read it too).
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" MANGA_VERSION LIMIT_COUNT 1)
string(STRIP "${MANGA_VERSION}" MANGA_VERSION)
if(MANGA_VERSION STREQUAL "")
    message(FATAL_ERROR "VERSION file is missing or empty")
endif()
project(manga_colorizer_cpp VERSION ${MANGA_VERSION} LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)  # <span> en tensor.hpp también dentro de .cu

# Arquitectura exacta de GTX 1650 (Turing)
set(CMAKE_CUDA_ARCHITECTURES 75)

find_package(CUDAToolkit REQUIRED)
find_package(LibArchive REQUIRED)
find_package(Threads REQUIRED)

# ---- libmanga_core: motor de inferencia (sin dependencias gráficas) -------
add_library(manga_core STATIC
    src/weights_loader.cpp
    src/cudnn_ops.cpp
    src/kernels.cu
    src/grouped_conv_hfma2.cu
    src/colorizer.cpp
    src/image_io.cpp
    src/batch_pipeline.cpp
    src/manga_engine.cpp
    src/archive_reader.cpp
)
target_include_directories(manga_core PUBLIC include)
target_link_libraries(manga_core PUBLIC
    CUDA::cudart
    CUDA::cuda_driver
    cudnn
    cublas
    turbojpeg
    webp
    spng
    z
    Threads::Threads
)
target_link_libraries(manga_core PRIVATE LibArchive::LibArchive)
# La API clásica de cuDNN 9 está marcada deprecated; sigue siendo la vía usada.
set_source_files_properties(src/cudnn_ops.cpp PROPERTIES
    COMPILE_OPTIONS "-Wno-deprecated-declarations")
target_compile_options(manga_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo --ptxas-options=-v>
)

# ---- CLI + batch -----------------------------------------------------------
add_executable(manga_colorizer src/main.cpp)
target_link_libraries(manga_colorizer PRIVATE manga_core)
target_compile_definitions(manga_colorizer PRIVATE
    MANGA_COLORIZER_VERSION="${PROJECT_VERSION}")

# ---- GUI (vendored AMUIE, sin tocar el motor) ------------------------------
find_package(glfw3 3.3 QUIET)
if(NOT glfw3_FOUND)
    include(FetchContent)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG 3.4
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(glfw)
endif()

set(AMUIE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/gui/amuie")
add_library(amuie STATIC
    "${AMUIE_DIR}/core/font.cpp"
    "${AMUIE_DIR}/widgets/ui_widgets.cpp"
    "${AMUIE_DIR}/platform/window.cpp"
    "${AMUIE_DIR}/platform/input.cpp"
    "${AMUIE_DIR}/backend/opengl3_backend.cpp"
    "${AMUIE_DIR}/backend/glad/gl.c"
    "${AMUIE_DIR}/assets/font_atlas.cpp"
)
target_include_directories(amuie PUBLIC "${AMUIE_DIR}")
target_include_directories(amuie PRIVATE "${AMUIE_DIR}/backend/glad")
target_link_libraries(amuie PUBLIC glfw)
if(WIN32)
    target_link_libraries(amuie PUBLIC Opengl32 dwmapi)
elseif(APPLE)
    target_link_libraries(amuie PUBLIC "-framework OpenGL")
else()
    target_link_libraries(amuie PUBLIC GL)
    find_package(X11 QUIET)
    if(X11_FOUND)
        target_link_libraries(amuie PUBLIC X11::X11)
        target_compile_definitions(amuie PUBLIC AMUIE_HAVE_X11=1)
    endif()
endif()
if(NOT MSVC)
    target_compile_options(amuie PRIVATE -Wall -Wextra)
endif()

add_executable(manga_gui
    gui/app/main.cpp
    gui/app/ui_manga.cpp
    gui/app/gl_cuda_interop.cpp
)
target_link_libraries(manga_gui PRIVATE amuie manga_core)
target_compile_definitions(manga_gui PRIVATE
    MANGA_COLORIZER_VERSION="${PROJECT_VERSION}")
if(NOT MSVC)
    target_compile_options(manga_gui PRIVATE -Wall -Wextra)
endif()