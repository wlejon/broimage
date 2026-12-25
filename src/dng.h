#pragma once
// Internal: DNG, a photograph as its sensor saw it. Bayer mosaics (2 x 2, red,
// green and blue) and LinearRaw of three samples, of 8 to 16 bits, plain or in
// lossless JPEG, strips or tiles; linearisation, black and white levels, the
// white balance the camera chose, its colour matrices (two illuminants, the
// calibration, forward matrices), baseline exposure and crop. Not read: lossy
// JPEG, JPEG XL or Deflate inside, X-Trans and four-colour sensors, the
// opcodes (lens corrections) and a profile's look: pixels are the scene's
// colours, plain. What is not read is no DNG here, and goes by its first page.

#include "broimage/buffer.h"
#include "broimage/decode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage::detail {

bool dng_sniff(const uint8_t* data, std::size_t size);  // whether its raw picture is one of those read
bool dng_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
/// Not turned: its Orientation is the TIFF's. As floats linear light in BT.709's
/// primaries, not cut off; else sRGB, what is past white bent into it.
bool dng_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool dng_decode_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* why);
bool dng_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);

/// A lossless JPEG (SOF3): its samples in the order they are coded, `expected`
/// of them. False for any other JPEG, and for one that holds fewer.
bool lossless_jpeg(const uint8_t* data, std::size_t size, std::size_t expected, std::vector<uint16_t>& out);

/// The full colours of a mosaic whose pixel (x, y) is of colour pattern[y % 2 * 2 + x % 2]
/// (0 red, 1 green, 2 blue): RGBA, alpha 1. The direction of each place is
/// chosen by how its colour differences run (Menon, Andriani and Calvagno, 2007).
void demosaic(const float* mosaic, std::size_t width, std::size_t height, const std::array<uint8_t, 4>& pattern, float* rgba);

} // namespace broimage::detail
