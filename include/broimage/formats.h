#pragma once

// Writers for the formats beside PNG and JPEG (encode.h). OpenEXR and
// Photoshop files, which hold more than one picture, have headers of their
// own: exr.h, psd.h. All of these are read by decode_memory.
//
// `pixels` are rows from the top, interleaved; `stride` is in samples (0: the
// rows lie close). Each returns false, `out` empty, for a size or a channel
// count the format does not take.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage {

/// JPEG XL, lossless: 1 (gray), 3 or 4 channels.
bool encode_jxl_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
bool encode_jxl_memory(std::vector<uint8_t>& out, const uint16_t* pixels, int width, int height, int channels, int stride = 0);
/// JPEG XL, lossy, `quality` 0 to 100: the same channels, alpha kept exactly.
bool encode_jxl_lossy_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int quality, int stride = 0);

/// TIFF, Deflate with the horizontal predictor (none for floats): 1, 2, 3 or
/// 4 channels, a second or fourth one straight alpha.
bool encode_tiff_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
bool encode_tiff_memory(std::vector<uint8_t>& out, const uint16_t* pixels, int width, int height, int channels, int stride = 0);
bool encode_tiff_memory(std::vector<uint8_t>& out, const float* pixels, int width, int height, int channels, int stride = 0);

/// Radiance HDR: linear light, 3 channels, or 4 of which the last is dropped.
bool encode_hdr_memory(std::vector<uint8_t>& out, const float* pixels, int width, int height, int channels, int stride = 0);
/// PFM: linear floats, 1 or 3 channels, or 4 of which the last is dropped.
bool encode_pfm_memory(std::vector<uint8_t>& out, const float* pixels, int width, int height, int channels, int stride = 0);

/// QOI: 3 or 4 channels.
bool encode_qoi_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
/// BMP: 1, 3 or 4 channels; 32 bits a pixel, with alpha, for 4.
bool encode_bmp_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
/// TGA, run-length coded: 1, 3 or 4 channels.
bool encode_tga_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
/// PNM: a PGM of 1 channel, a PPM of 3, a PAM of 2 or 4.
bool encode_pnm_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);
bool encode_pnm_memory(std::vector<uint8_t>& out, const uint16_t* pixels, int width, int height, int channels, int stride = 0);

} // namespace broimage
