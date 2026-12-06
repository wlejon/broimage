# broimage Operations, Codecs & Build Reference

Complete catalog of decoders, encoders, container formats, image ops, typed
kernels, GPU boundaries, and build/CI details for `broimage`.

`broimage` is the single home for image work across the
[bro ecosystem](https://github.com/wlejon/bro/blob/main/docs/ecosystem.md):
`bro`'s HTML `Image` decode and `bro.image` JS kernels (`src/api/`,
`broimage_api`), `brokit`, `brolm`'s CLIP/SAM/VLM host-side resize + normalize,
`brovisionml` and `brodiffusion`'s pixel preprocessing, `bromux`'s inline
terminal images, and `brothumb`'s thumbnails.

## Codecs & Containers

### Standard Decode / Encode

- **RGBA decode** from files or in-memory buffers: PNG, JPEG, BMP, TGA, GIF,
  PSD, PIC, PNM, and HDR through `stb_image`; ICO/CUR and TIFF through
  `broimage`'s own decoders.
- **TIFF** support: page 0; uncompressed, LZW (with horizontal predictor),
  Deflate, PackBits, and JPEG compression; 1–16-bit gray, RGB(A), palette,
  CMYK, JPEG YCbCr; strips or tiles; chunky or planar; either byte order.
- **Encode**: PNG and JPEG write (`encode_png_*`, `encode_jpeg_*`).
- **Header probe**: `probe_dimensions_memory` reads width, height, and channels
  from a header without decoding pixels.
- **Orientation**: EXIF orientation honored on demand via
  `decode_file_oriented` (phone JPEGs load upright instead of sideways), with
  `read_exif_orientation` and `apply_exif_orientation` exposed for callers
  holding their own buffers.
- **High-bit-depth & HDR**: 16-bit (`decode_file_u16`, TIFF included) and float
  (`decode_file_f32`) paths for depth maps and Radiance sources.

### HEIF: AVIF and HEIC (`heif.h`)

A HEIF container reader written from ISO/IEC 23008-12, MIAF, and the AVIF spec:

- Primary item, `iloc` construction methods 0 and 1, grid-derived images, alpha
  auxiliary image (and `prem`), `clap`, `irot` / `imir` (reported as the image's
  EXIF orientation per HEIF rather than the Exif tag), `nclx` and ICC `colr`,
  `pixi`, `clli`, Exif items, thumbnail items (`decode_heif_thumbnail`), and an
  image sequence's first frame.
- **AV1 pixels** come from a decoder registered by the host (`set_av1_decoder`;
  `bro` uses `dav1d`); `broimage` converts 8/10/12-bit 4:2:0 / 4:2:2 / 4:4:4 /
  mono YUV to RGBA itself, tone-mapping PQ/HLG to SDR.
- **HEVC pixels** are decoded by the system only — WIC on Windows (with the
  Store's HEVC Video Extensions), ImageIO on macOS, and on Linux the system's
  `libheif` when installed (loaded via `dlopen` at runtime, never linked or
  shipped; without it HEIC reports that `libheif` must be installed).
- `can_decode(type)` reports what the current machine can read.

### Metadata, Safety & Specialized Formats

- **EXIF** (`exif.h`): `read_exif` reads camera, lens, exposure, aperture, ISO,
  focal length, date taken, GPS, and orientation from JPEG, TIFF, WebP, PNG, or
  HEIF without decoding pixels.
- **Bounded and animated decode**: `decode_memory_bounded` reads dimensions and
  frame count from headers and refuses input exceeding caller-set `DecodeLimits`
  before decoding anything (for untrusted bytes). Decodes every frame of an
  animated GIF, plus TIFF and ICO alongside `stb` formats.
- **KTX2**: `transcode_ktx2` turns a `.ktx2` (ETC1S/BasisLZ or UASTC, optionally
  Zstd-supercompressed) into RGBA8 or BC1/3/4/5/7 mips via a vendored
  transcode-only slice of `basis_universal`.
- **PNG text**: `read_png_info` reads IHDR and every `tEXt` / `zTXt` / `iTXt`
  chunk without decoding pixels; `encode_png_memory_with_text` writes a PNG
  carrying key/value tags (e.g. Freedesktop thumbnail cache's `Thumb::URI`,
  `Thumb::MTime`, `Software`).

## Image Ops & Kernels

- **Geometric**: resize (`Nearest`, `Bilinear`, `Bicubic`, `Lanczos3`, `Area`)
  over HWC/CHW float32 and HWC u8, crop, center-crop, letterbox, constant-pad,
  flip (horizontal/vertical), and 90-degree rotations. The u8 ops accept row
  strides so they work on a sub-rect of a larger buffer without copying.
- **Alpha**: premultiply / unpremultiply and alpha-correct resize + letterbox
  for RGBA composites (preventing edge fringing on transparent inputs).
- **Color**: RGBA ↔ RGB ↔ gray, HWC ↔ CHW, gamma, sRGB ↔ linear, RGB ↔ HSV /
  HSL, and 3x3 / 3x4 color-matrix apply.
- **Normalize**: per-channel `(x - mean) / std`, with CLIP, ImageNet, and SAM
  presets.
- **Preproc**: `u8 NHWC → f32 NCHW` scale+bias shuffle and its inverse
  `f32 NCHW → u8 NHWC` (for decode-side visualization), plus plain NHWC ↔ NCHW
  float reshuffles. Host-side mirror of `brotensor`'s `image_preproc` ops.
- **Kernel verbs**: `reduce` (minmax / sum / mean / histogram), `map`
  (affine / abs / log / sqrt / exp / pow), `combine` (add / sub / mul / min /
  max / lerp / weighted-sum), `lookup`, `stencil` (single-channel and
  multi-channel HWC convolution), `resample`, and `gradient` over flat typed
  buffers. General image-math surface exposed to JS as `bro.image`.
- **Tiling**: feather-window generation, weighted tile accumulation, and final
  accumulator normalize for splitting large images into overlapping tiles,
  running a local operator per tile, and blending outputs seamlessly.
- **Tensor adapter**: forwarders to `brotensor`'s `image_normalize` and
  `image_u8_to_f32_nhwc_to_nchw` so callers stay on `broimage` when targeting a
  `brotensor::Tensor`.
- **JIT**: with `brass` present (`BROIMAGE_WITH_JIT`, on by default), the fused
  resize + `u8 → f32` + normalize + `HWC → CHW` pipeline compiles to native
  code per shape (`preproc_jit.h`, `broimage/jit/`); without it, the same call
  runs the plain C++ path.
- **JavaScript binding**: `broimage_api` mounts the decode, codec, geometric,
  color, preproc, and kernel surface on `bro.image` in `bronze`.

## GPU Boundary

GPU image ops live in `brotensor` (one home for CUDA, Metal, and Vulkan
kernels); `broimage` forwards into them when handed a GPU `brotensor::Tensor`,
and the op runs on that tensor's device.

`broimage`'s GPU story is `brotensor` *compute* on tensors — it has no WebGL and
does not render. The JS `bro.image.gpu.*` surface (`colormap`, `fbm2D`) is a
**WebGL2 renderer living in `bro`**, not in `broimage`. It shares the
`bro.image` namespace with these CPU kernels for ergonomics (e.g. CPU `lookup`
and GPU `colormap` both consume a LUT built by `bro.image.gradient`), but is a
separate layer.

## Build, Dependencies, and CI

`broimage` ships no GPU language of its own. `BROTENSOR_WITH_CUDA`,
`BROTENSOR_WITH_METAL`, and `BROTENSOR_WITH_VULKAN` only forward backend
selection for standalone GPU builds; inside `bro`, `brotensor` is already a
target and is reused with its backend.

### CMake Options

| Option | Default | Effect |
|---|---|---|
| `BROIMAGE_WITH_TENSOR` | `ON` | Enable `brotensor` tensor adapter; `OFF` drops `brotensor` completely |
| `BROIMAGE_ENABLE_API` | `ON` | Build `broimage_api` JS binding (`bro.image`); `OFF` drops `bronze` |
| `BROIMAGE_WITH_JIT` | `ON` | Compile fused preproc pipelines with `brass`; `OFF` keeps plain C++ kernels only |
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` in standalone builds |
| `BROIMAGE_TESTS` | `ON` standalone | Build unit and integration tests |
| `BROIMAGE_INSTALL` | `OFF` | Opt-in install targets |

### Dependencies

`bromath`, `brotensor`, and (for the JavaScript binding)
[bronze](https://github.com/wlejon/bronze) with
[brass](https://github.com/wlejon/brass) resolve via `cmake/bro_deps.cmake`: an
existing target wins, then a working tree beside this repo (`../<name>`), then
the pinned commit in `CMakeLists.txt` fetched at configure. There are no
submodules; override any dependency with
`-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`. `bronze` and `brass` compile inside
this build tree so the binding matches the host `bronze` runtime. See `bro`'s
[multi-repo workflow](https://github.com/wlejon/bro/blob/main/docs/multi-repo-workflow.md).

### CI & Versioning

CI builds and tests on Linux (GCC + Clang), Windows (MSVC), and macOS/arm64 in
the default configuration consumed by `brolm` and `brosoundml`. A separate job
builds `BROIMAGE_WITH_TENSOR=OFF` (the minimal tensor-free config a bare `bro`
build uses) to catch symbols leaking outside the `BROIMAGE_WITH_TENSOR` guard.
Every job builds a plain clone with no sibling checkouts.

Coverage of `src/` + `include/broimage/` lands in each run's job summary
(`-DBROIMAGE_COVERAGE=ON` locally; GCC/Clang only).
[CodeQL](../.github/workflows/codeql.yml) runs weekly and on every push because
decoders parse untrusted image bytes and downstream ops index buffers from
header-derived dimensions. Vendored `third_party/stb` is excluded from both.

**Versioning:** Pre-1.0. Consumers build from source (a sibling working tree or
a pinned commit), so a tag is a pin point rather than a compatibility promise.
