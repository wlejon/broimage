# AGENTS.md

## Role & Boundaries

`broimage` is the single C++20 CPU image library for the `bro` ecosystem (`bro`, `brokit`, `brolm`, `brovisionml`, `brodiffusion`, `bromux`, `brothumb`): decode/encode, scaled/EXIF-thumbnail/bounded/animated decode, codec registry, GeoTIFF, geometric/color/alpha/alignment/sharpness/compare/motion ops, ML preprocessing, typed-buffer kernels, tiling, and optional Brass JIT / `brokernel` filters.

- **No WebGL / rendering:** `broimage` has no WebGL or GPU renderer (`bro.image.gpu.*` lives in `bro`). GPU tensor compute lives in `brotensor`.
- **Strict `BROIMAGE_WITH_TENSOR=OFF` isolation:** `src/tensor_adapter.cpp` is the *only* file that includes/links `brotensor`. Keep all other headers and TUs `brotensor`-free (`tensor_adapter.h` only forward-declares `brotensor::Tensor`).
- `broimage_api` (`src/api/`) owns the Bronze JS binding (`bro.image`).

## Build & Test

Linux / macOS (Ninja):
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

Windows (MSVC):
```powershell
cmake -B build
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure
```

- Verify minimal tensor-free builds with `-DBROIMAGE_WITH_TENSOR=OFF`.
- CTest runs per-subsystem unit tests plus `broimage_test_api` and `broimage_test_api_gc_stress` (`BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1`) when `BROIMAGE_ENABLE_API=ON` and `BRASS_HOST_BACKEND` is set; `broimage_bench_jpeg` is a non-test benchmark tool.

## CMake Targets & Options

**Targets:** `broimage` (`broimage::broimage`), `broimage_api`, `stb_image`, `basisu_transcoder`, `broimage_jpeg_turbo` (INTERFACE), `broimage_bench_jpeg`, and per-feature test executables.

| Option | Default | Notes |
|---|---|---|
| `BROIMAGE_WITH_TENSOR` | `ON` | Build `src/tensor_adapter.cpp` and link `brotensor`; `OFF` drops `brotensor`. |
| `BROIMAGE_ENABLE_API` | `ON` | Build `broimage_api` (`bro.image`) and `broimage_test_api`; `OFF` drops `bronze`. |
| `BROIMAGE_WITH_JIT` | `ON` | Brass JIT fused preproc & MIR image kernels (`BROIMAGE_HAS_BRASS_JIT=1`). |
| `BROIMAGE_WITH_BROKERNEL` | `OFF` | Optional `brokernel` (`std::image`) 2D `KernelFilter` (`BROIMAGE_HAS_BROKERNEL=1`). |
| `BROIMAGE_FETCH_JPEG_TURBO` | `OFF` | Skip system/installed `libjpeg-turbo` search and build the pinned source statically. |
| `BROIMAGE_COVERAGE` | `OFF` | GCC/Clang `--coverage -O0 -g` instrumentation (top-level builds only). |
| `BROIMAGE_TESTS` | `ON` | Build tests and `broimage_bench_jpeg` (top-level builds only). |
| `BROIMAGE_INSTALL` | `OFF` | Opt-in library/header install targets (no CMake package config). |
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend choice to `brotensor` in standalone builds. |

## Directory Map

| Path | Contents |
|---|---|
| `include/broimage/` | Public headers (`buffer.h`, `version.h`, `decode.h`, `encode.h`, `codec.h`, `exif.h`, `heif.h`, `geotiff.h`, `ktx2.h`, `png_text.h`, `geometric.h`, `color.h`, `alpha.h`, `align.h`, `sharpness.h`, `compare.h`, `motion.h`, `normalize.h`, `preproc.h`, `preproc_jit.h`, `presets.h`, `kernels.h`, `kernel_filter.h`, `tiling.h`, `tensor_adapter.h`, `api.h`) |
| `include/broimage/jit/`, `src/jit/` | Brass JIT `ImagePipelineDesc` (`jit_image_compiler`) and single-source CPU SIMD / portable GPU `mir_image_kernels` |
| `src/` | Decoders (`decode_jpeg` via `libjpeg-turbo`, own `decode_webp` (`webp_vp8*` lossy, `webp_vp8l*` lossless), `decode_gif`, `decode_ico`, `decode_tiff`/`decode_geotiff`, `decode_cr3`, `heif_*`, `ktx2`), image ops, `tensor_adapter.cpp`, `kernel_filter.cpp` |
| `src/api/` | Bronze JS binding (`broimage_api`) |
| `third_party/` | Vendored `stb` (`stb_image`, `stb_image_write`) and `basis_universal` (transcode-only + `zstddeclib.c`) |
| `cmake/` | `bro_deps.cmake`, `jpeg_turbo.cmake` (pinned third-party `libjpeg-turbo`) |
| `tests/` | Unit tests, `fixtures/`, `bench_jpeg.cpp`, and `broimage_test_api` |

## Load-Bearing Invariants

- **Bit-exact determinism:** `compare.cpp` and `sharpness.cpp` use integer BT.601 luma and integer sums (and fixed SSIM summation order) for cross-machine/thread-count exactness. `src/motion.cpp` compiles with `-ffp-contract=off` on non-MSVC to match JS double-precision arithmetic bit-for-bit without FMA contraction.
- **Untrusted-input safety:** Every decoder and header parser must bounds-check sizes, offsets, and `DecodeLimits` against overflow before allocating or indexing pixel buffers.
- **HEIC / AVIF boundaries:** Never link or bundle an HEVC decoder. HEIC uses WIC (Windows), ImageIO (Apple), or `dlopen("libheif")` (Unix). AVIF delegates AV1 decoding to the host via `set_av1_decoder`.
- **Ecosystem rules:** Keep every source file strictly `< 1,000` lines. Edit sibling repos in `../<name>`, never under `build/_deps/`. Dependencies resolve via `cmake/bro_deps.cmake` (siblings track `main`; only third-party `libjpeg-turbo` is pinned).
