// HEIF decoding inside broimage (heif.h): what decode.cpp, exif.cpp and
// decode_bounded.cpp call for a HEIF file.

#pragma once

#include "broimage/buffer.h"
#include "broimage/decode.h"
#include "icc.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage::detail {

bool heif_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);

// The primary image as stored: after clap, before irot / imir.
bool heif_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);

// What irot / imir amount to (Normal for a file that is not HEIF).
ExifOrientation heif_orientation(const uint8_t* data, std::size_t size);
/// The colours of the pixels heif_decode gives; plain where they are sRGB already.
Colour heif_colour(const uint8_t* data, std::size_t size);
/// The gain map beside the primary image, laid as heif_decode lays that, and
/// what ISO 21496-1 says of it: empty for Apple's own.
bool heif_gain_map(const uint8_t* data, std::size_t size, Image& map, std::vector<uint8_t>& iso);

// The TIFF block of the file's Exif item.
bool heif_find_exif(const uint8_t* data, std::size_t size, const uint8_t*& tiff, std::size_t& tiff_size);

}  // namespace broimage::detail
