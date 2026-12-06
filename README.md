# broimage

[![CI](https://github.com/wlejon/broimage/actions/workflows/ci.yml/badge.svg)](https://github.com/wlejon/broimage/actions/workflows/ci.yml)
[![CodeQL](https://github.com/wlejon/broimage/actions/workflows/codeql.yml/badge.svg)](https://github.com/wlejon/broimage/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure C++20 image processing for the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md) —
decode/encode, geometric and color ops, ML normalization, and composable
typed-buffer kernels.

Built on [bromath](https://github.com/wlejon/bromath), with optional
[brass](https://github.com/wlejon/brass) JIT preproc and
[brotensor](https://github.com/wlejon/brotensor) GPU tensor ops (CUDA, Metal,
Vulkan).

Every repo in the stack routes image work through `broimage`: `bro` (HTML
`Image` and `bro.image`), `brokit`, `brolm`, `brovisionml`, `brodiffusion`,
`bromux`, and `brothumb`. Built and tested on Windows, Linux, and macOS.

## Capabilities

| Area | Highlights |
|---|---|
| **Codecs & Containers** | PNG, JPEG, BMP, TGA, GIF, PSD, PIC, PNM, HDR (`stb_image`); native ICO/CUR, TIFF, HEIF (AVIF via registered AV1, HEIC via OS), KTX2 transcoding; PNG/JPEG encode |
| **Metadata & Safety** | Header dimension probe, EXIF metadata & auto-orientation, PNG `tEXt`/`zTXt`/`iTXt`, 16-bit & HDR decode, `DecodeLimits`-bounded & animated decode |
| **Geometric & Alpha** | Resize (`Nearest`/`Bilinear`/`Bicubic`/`Lanczos3`/`Area`), strided u8 ops, crop, letterbox, pad, flip, 90° rotate, alpha-correct premultiply & resize |
| **Color & ML Preproc** | RGB/RGBA/gray/HSV/HSL/sRGB/3x4 matrix, CLIP/ImageNet/SAM normalize, `NHWC ↔ NCHW`, `brotensor` adapter, `brass` JIT-fused resize+normalize |
| **Kernels & Tiling** | `reduce`, `map`, `combine`, `lookup`, `stencil`, `resample`, `gradient` over flat typed buffers; feathered overlapping-tile accumulation |
| **JS Binding** | `broimage_api` exposes decode, codec, op, and kernel surfaces on `bro.image` in `bronze` (WebGL2 `bro.image.gpu.*` lives in `bro`) |

## Quick Start

Decode an image, resize with an area filter, and write a PNG:

```cpp
#include "broimage/decode.h"
#include "broimage/encode.h"
#include "broimage/geometric.h"

broimage::Image src;
broimage::decode_file("photo.jpg", src);

int dst_w = src.width / 2, dst_h = src.height / 2;
std::vector<uint8_t> dst(dst_w * dst_h * 4);
broimage::resize_hwc_u8(src.pixels.data(), src.width, src.height, 4,
                        dst.data(), dst_w, dst_h, broimage::Filter::Area);

broimage::encode_png_file("thumb.png", dst.data(), dst_w, dst_h, 4);
```

## GPU Boundary

`broimage` has no WebGL or rendering layer. GPU image ops live in `brotensor`
and run automatically when handed a GPU `brotensor::Tensor` (CUDA, Metal, or
Vulkan).

The JS `bro.image.gpu.*` surface (`colormap`, `fbm2D`) is a separate WebGL2
renderer in `bro` that shares the `bro.image` namespace and LUT helpers.

## Building

A plain clone resolves sibling dependencies (`bromath`, `brotensor`, `bronze`,
`brass`) from `../<name>` or fetches them at configure:

```bash
cmake -B build
cmake --build build --config Debug
ctest --test-dir build -C Debug
```

Key CMake options (full dependency rules and CI matrix in
[docs/ops.md](docs/ops.md#build-dependencies-and-ci)):

| Option | Default | Effect |
|---|---|---|
| `BROIMAGE_WITH_TENSOR` | `ON` | Enable `brotensor` adapter; `OFF` drops `brotensor` completely |
| `BROIMAGE_ENABLE_API` | `ON` | Build `broimage_api` (`bro.image`); `OFF` drops `bronze` |
| `BROIMAGE_WITH_JIT` | `ON` | Compile fused preproc with `brass`; `OFF` uses plain C++ only |
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend to `brotensor` in standalone builds |
| `BROIMAGE_TESTS` / `_INSTALL` | `ON` standalone / `OFF` | Build unit tests / opt-in install targets |

CI tests both the default config and `BROIMAGE_WITH_TENSOR=OFF` on Linux (GCC,
Clang), Windows (MSVC), and macOS (arm64).

## Documentation

- [docs/ops.md](docs/ops.md) — full codec/HEIF/TIFF/KTX2 specs, kernel catalog,
  GPU boundary (`bro.image.gpu.*`), dependency resolution, CI, and versioning.
- [bro multi-repo workflow](https://github.com/wlejon/bro/blob/main/docs/multi-repo-workflow.md) —
  sibling checkout layout for local development.

## License

[MIT](LICENSE)
