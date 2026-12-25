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

- **RGBA decode** from files or in-memory buffers: through
  `broimage`'s own decoders GIF (still, animated, and streaming frame-by-frame),
  ICO/CUR, TIFF, Canon CR3 embedded JPEGs (`THMB`, `PRVW`, full-size), WebP
  (lossy, lossless, with alpha and animated, every pixel as `libwebp` gives it),
  JPEG, JPEG XL, OpenEXR, PSD/PSB, PNM (P1 to P6, PAM, PFM), QOI and DDS; PNG,
  BMP, TGA, PIC, and HDR through vendored `stb_image`.
- **DNG**: the raw picture itself, Bayer or LinearRaw, 8 to 16 bits, plain or in
  lossless JPEG, strips or tiles: levels, the camera's white balance, its
  matrices (two illuminants, calibration, forward), exposure and crop. Floats are
  linear light with what is above white kept; 8 and 16 bits bend it into range.
  Not read, and so given by the file's first page: lossy JPEG, JPEG XL or Deflate
  inside, other mosaics. Lens corrections and camera profiles' looks are not
  applied.
- **Gain maps**: `decode_memory_f32` gives an Ultra HDR JPEG (XMP or ISO 21496-1),
  a HEIF with a `tmap` item and Apple's HEIC and JPEG as bright as their maps
  make them, 1 the white of the plain picture.
- **JPEG XL**: VarDCT and modular frames, alpha, animation, splines, 8 to 32 bits, PQ and
  HLG (as floats linear light, at 8 and 16 bits brought into range), a bare
  codestream or a container. `encode_jxl_memory` (`formats.h`) writes 8 or
  16 bits without loss.
- **OpenEXR (`exr.h`)**: `decode_exr` gives every part and channel: scanlines or
  tiles, half, float and uint, uncompressed, RLE, ZIPS, ZIP, PIZ, PXR24, B44,
  B44A, DWAA and DWAB; not deep pictures. `decode_exr_levels` gives the smaller
  sizes of mipmapped and ripmapped tiles too. `encode_exr` writes scanlines or tiles,
  uncompressed, RLE, ZIPS or ZIP, one part or several.
- **Photoshop (`psd.h`)**: `decode_psd` gives the merged picture and each layer:
  its name, rectangle, blend mode, opacity, visibility, clipping, mask and
  group, at 1, 8, 16 or 32 bits. Effects, adjustment settings, vector masks and
  smart objects are not read; `decode_psd` gives colours as stored, the profile
  not applied (`decode_memory` applies an RGB or gray one). `encode_psd` writes RGB
  layers of 8 or 16 bits and makes the merged picture from them when none is
  given (a group is blended on its own, a mode that mixes hue, saturation or
  luminosity as normal).
- **DDS**: the first picture at full size: BC1 to BC7, pixels with masks, RGBA
  halves and floats.
- **JPEG**: baseline and progressive, 8-bit, any whole-number sampling, grey,
  YCbCr, RGB, CMYK and YCCK, restart intervals; not arithmetic-coded, lossless or
  12-bit. Every pixel is as `libjpeg-turbo` gives it by default (accurate integer
  transform, fancy upsampling, a progressive file's block smoothing), at full
  size and at 1/2, 1/4 and 1/8; at the other eighths within 3 levels. A file cut
  short gives the picture as far as it goes. It decodes on several threads:
  restart intervals apart, scans of a progressive file apart, transform and
  colours behind the reading.
- **Host codec registry & streaming animation (`codec.h`)**: hosts register
  additional formats once via `register_codec` (e.g. `bro` registers
  SVG), automatically wiring them into `decode_*`,
  `probe_dimensions_memory`, and `open_frames`. `open_frames` returns a
  `FrameDecoder` that steps composed frames one at a time in bounded memory.
- **TIFF & GeoTIFF (`geotiff.h`)**: page 0; uncompressed, LZW (with horizontal
  predictor), Deflate, PackBits, and JPEG compression; 1/2/4/8/16-bit gray,
  RGB(A), palette, CMYK, JPEG YCbCr; strips or tiles; chunky or planar; either
  byte order. `read_geotiff_info_*` and `decode_geotiff_*_f32` read GeoTIFF
  metadata (BigTIFF, pixel scale, tiepoints, model transform, NoData, EPSG) and
  windowed float32 rasters (`RasterWindow`).
- **Scaled & EXIF-thumbnail decode (`decode.h`)**: `decode_memory_scaled` /
  `decode_file_scaled` decode upright images sized for a box (`ScaleFit::Contain`
  or `Cover`) using a JPEG's transform at the size nearest, EXIF/HEIF thumbnails, or Canon
  CR3 embedded JPEGs (`THMB`/`PRVW`/full) before final area resize.
  `decode_exif_thumbnail` / `decode_file_exif_thumbnail` extract and aspect-crop
  embedded JPEG/CR3 thumbnails reading at most the file head.
- **Encode**: PNG and JPEG write (`encode_png_*`, `encode_jpeg_*`). PNG rows are
  filtered and deflated in strips on several threads, and the same pixels make
  the same bytes on any machine. `formats.h` writes JPEG XL, TIFF (8, 16 bits
  and float), Radiance HDR, PFM, QOI, BMP, TGA and PNM. `webp.h` writes WebP
  without loss or lossy, and `animation.h` animated PNG and WebP, each frame only
  where it changed.
- **Small files**: `encode_jpeg_small` (`jpeg_write.h`) chooses coefficients by
  what they cost, makes its own prefix codes and writes progressive scans where
  those are smaller. `encode_png_small` (`png_small.h`) tries gray, palette and
  fewer bits, seven ways of filtering, and matches chosen by cost.
  `optimize_image` (`optimize.h`) gives, smallest first, a JPEG, WebP, JPEG XL
  and PNG that differ from the original by no more than is allowed;
  AVIF needs an encoder given by the host. `encode_jxl_lossy_memory` (`formats.h`)
  writes JPEG XL in blocks of 8x8, 8 bits a channel, alpha without loss. The
  difference is `VisibleDifference` (`visible.h`), a measure of broimage's own,
  not fitted to viewers' judgments and not comparable with other measures.
- **From script** (`bro.image`): `encodeImage(pixels, w, h, channels, format)`
  gives a file's bytes, or null where the format does not take such pixels, and
  `encodeImageFile(path, pixels, w, h, channels, format?)` writes it, the format
  the path's extension unless told. A `Uint8Array` is 8 bits, a `Uint16Array` 16,
  a `Float32Array` linear light. `readExr(src)` gives the parts as
  `[{ name, x, y, width, height, display, compression, channels: [{ name, type, data }] }]`
  (with `{ levels: true }` every size of each, and its `part`, `levelX` and
  `levelY`) and `encodeExr(parts, { tile }?)` takes them.
  `encodeSmall(pixels, w, h, channels, format, { quality, fullColour }?)` writes a
  small `'jpeg'`, `'png'`, `'webp'` or `'jxl'`, the last two without loss unless a
  quality is told; `optimizeImage(pixels, w, h, channels, { seen, formats }?)`
  gives `[{ format, quality, fullColour, seen, bytes }]`, the smallest first; and
  `encodeAnimation({ width, height, frames: [{ pixels, delay }], loopCount }, format)`
  a `'png'` or `'webp'`. `readPsd(src, { pixels }?)` gives
  `{ width, height, depth, pixels, layers: [{ name, kind, x, y, width, height, blend, opacity, visible, clipped, pixels, mask }] }`,
  the lowest layer first, and `encodePsd(document)` takes it.
- **Colour (`decode.h`)**: every decode gives sRGB, from the file's ICC profile
  (JPEG, PNG, WebP, HEIF, JPEG XL, PSD, TIFF; matrix and curves or tables, RGB
  or gray, and a CMYK JPEG's) or from the primaries and curve that a PNG, HEIF
  or JPEG XL names. `decode_memory`, `decode_memory_u16` and `decode_memory_f32`
  take a `ColorSpace` for Display P3 or Rec. 2020 instead. A profile that cannot
  be read is as none; the CMYK profile of a PSD or TIFF and an OpenEXR's
  chromaticities are not used.
- **Header probe**: `probe_dimensions_memory` reads width, height, and channels
  from a header without decoding pixels.
- **Orientation**: EXIF orientation honored on demand via
  `decode_file_oriented` (phone JPEGs load upright instead of sideways), with
  `read_exif_orientation` and `apply_exif_orientation` exposed for callers
  holding their own buffers.
- **High-bit-depth & HDR**: 16-bit (`decode_file_u16`) and float
  (`decode_file_f32`) paths for depth maps and HDR sources: PNG, Radiance, TIFF,
  JPEG XL, OpenEXR, PSD, PNM and (floats) DDS.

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
- **HEVC pixels** are decoded by the system only: WIC on Windows (requires the
  Store's HEVC Video Extensions), ImageIO on macOS, and on Linux the system's
  `libheif` when installed (loaded via `dlopen` at runtime, never linked or
  shipped; without it, HEIC reports that `libheif` must be installed).
- `can_decode(type)` reports what the current machine can read.

### Metadata, Safety & Specialized Formats

- **EXIF** (`exif.h`): `read_exif` reads camera, lens, exposure, aperture, ISO,
  focal length, date taken, GPS, and orientation from JPEG, TIFF, WebP, PNG,
  HEIF, or Canon CR3 (`CMT1..CMT4`) without decoding pixels.
- **Bounded and animated decode**: `decode_memory_bounded` reads dimensions and
  frame count from headers and refuses input exceeding caller-set `DecodeLimits`
  before decoding anything (for untrusted bytes). Decodes every frame of an
  animated GIF, WebP, JPEG XL or PNG, and the one picture of any other format.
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
- **Alignment & warp (`align.h`)**: multi-scale pyramid similarity estimation
  (`align_similarity` with optional coarse NCC search, Gauss-Newton refinement,
  photometric gain/bias, and ROI mask) plus `similarity_matrix` and
  `warp_affine_hwc_u8`.
- **Sharpness (`sharpness.h`)**: single-pass integer-exact BT.601 Laplacian
  variance and Tenengrad (`sharpness_u8`) over an optional region.
- **Compare (`compare.h`)**: integer-exact reference comparison (`compare_u8`)
  computing per-channel mean, RMS, PSNR, max-abs, changed-pixel share, and
  8x8-window luma SSIM overall and over a `rows x cols` grid.
- **Block motion (`motion.h`)**: three-scale luma pyramid (`motion_luma_u8`),
  coarse-to-fine block matching + inverse-compositional Lucas-Kanade refinement
  (`block_motion_u8`), and multi-motion residuals (`block_residual_multi_u8`),
  compiled with `-ffp-contract=off` on non-MSVC for bit-exact parity.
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
  running a local operator per tile, and blending outputs without visible seams.
- **Tensor adapter**: forwarders to `brotensor`'s `image_normalize` and
  `image_u8_to_f32_nhwc_to_nchw` so callers stay on `broimage` when targeting a
  `brotensor::Tensor`.
- **JIT & Brass MIR pipelines (`preproc_jit.h`, `broimage/jit/`)**: with `brass`
  present (`BROIMAGE_WITH_JIT`, on by default), the fused resize + `u8 → f32` +
  normalize + `HWC → CHW` pipeline (`ImagePipelineDesc` / `jit_image_compiler`)
  compiles to native code per shape, and `mir_image_kernels.h` lowers single-source
  2D kernels (`AffineClampF32`, `RgbToGrayF32`, `ChwNormalizeF32`,
  `SeparableBlurH/VF32`, `BilinearResizeF32`) to CPU SIMD and portable GPU MIR
  (SPIR-V / PTX / Metal MSL). Without JIT, preproc runs the plain C++ path.
- **Brokernel 2D filters (`kernel_filter.h`)**: when `BROIMAGE_WITH_BROKERNEL=ON`
  (`BROIMAGE_HAS_BROKERNEL=1`), `KernelFilter` compiles 2D `@kernel @grid(2)`
  `std::image` `.bk` kernels and executes them over RGBA `f32` or RGBA8 images.
- **JavaScript binding**: `broimage_api` mounts the decode, codec, geometric,
  color, preproc, and kernel surface on `bro.image` in `bronze`.

## GPU Boundary

GPU image ops live in `brotensor` (one home for CUDA, Metal, and Vulkan
kernels); `broimage` forwards into them when handed a GPU `brotensor::Tensor`,
and the op runs on that tensor's device.

`broimage`'s GPU path is `brotensor` compute on tensors; it has no rendering
layer. The JS `bro.image.gpu.*` surface (`colormap`, `fbm2D`) is a separate
`bro.kernel` Vulkan compute implementation living in `bro` (`brokernel` kernels
dispatched via `bro.kernel` and presented via `canvas.getContext('kernel')`).
It shares the `bro.image` namespace and LUT helpers (for example, CPU `lookup`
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
| `BROIMAGE_WITH_JIT` | `ON` | Compile fused preproc & Brass MIR image pipelines; `OFF` keeps plain C++ kernels only |
| `BROIMAGE_WITH_BROKERNEL` | `OFF` | Enable `brokernel` (`std::image`) 2D `KernelFilter` (`BROIMAGE_HAS_BROKERNEL=1`) |
| `BROIMAGE_COVERAGE` | `OFF` | Instrument `broimage` for gcov coverage (`--coverage -O0 -g`, GCC/Clang top-level only) |
| `BROTENSOR_WITH_CUDA` / `_METAL` / `_VULKAN` | `OFF` | Forward GPU backend selection to `brotensor` in standalone builds |
| `BROIMAGE_TESTS` | `ON` standalone | Build unit/integration tests and `broimage_bench_jpeg` |
| `BROIMAGE_INSTALL` | `OFF` | Opt-in install targets |

### Dependencies

Ecosystem siblings (`bromath`, `brotensor`, `brokernel`, and for the JS binding
/ JIT, [bronze](https://github.com/wlejon/bronze) and
[brass](https://github.com/wlejon/brass)) resolve via `cmake/bro_deps.cmake`: an
existing target wins, then a working tree beside this repo (`../<name>`), then
the head of `main` fetched at configure (siblings are never commit-pinned).
`third_party/` vendors `stb` (`stb_image` /
`stb_image_write`) and `basis_universal` (transcode-only + `zstddeclib.c`).
There are no submodules; override any dependency with
`-DFETCHCONTENT_SOURCE_DIR_<NAME>=<path>`. `bronze` and `brass` compile inside
this build tree so the binding matches the host `bronze` runtime. See `bro`'s
[multi-repo workflow](https://github.com/wlejon/bro/blob/main/docs/multi-repo-workflow.md).

### CI & Versioning

CI ([ci.yml](../.github/workflows/ci.yml)) runs on `pull_request` and
`workflow_dispatch`. It builds and tests on Linux (GCC + Clang), Windows
(MSVC), and macOS/arm64 in the default configuration consumed by `brolm` and
`brosoundml`. A separate job builds `BROIMAGE_WITH_TENSOR=OFF` (the minimal
tensor-free config a bare `bro` build uses) to catch symbols leaking outside
the `BROIMAGE_WITH_TENSOR` guard. Every job builds a plain clone with no
sibling checkouts.

Coverage of `src/` + `include/broimage/` lands in each run's job summary
(`-DBROIMAGE_COVERAGE=ON` locally; GCC/Clang only), excluding vendored
`third_party/`. [CodeQL](../.github/workflows/codeql.yml) runs on
`pull_request`, weekly on schedule, and via `workflow_dispatch` to catch
bounds/overflow bugs when parsing untrusted image headers and pixels. CodeQL
pre-builds `stb_image` and sibling dependencies outside the traced build.

**Versioning:** Pre-1.0. Consumers build from source (a sibling working tree or
`main`), so a tag is a release marker rather than an ABI compatibility promise.
