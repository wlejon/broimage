#pragma once

// OpenEXR, read and written with every channel it holds.
//
// Read: scanline and tiled parts, with their smaller sizes if asked for, one
// part or several, half, float and uint channels, compressions none, RLE, ZIPS,
// ZIP, PIZ, PXR24, B44, B44A, DWAA and DWAB. Deep parts are refused.
// Written: scanline or tiled, none, RLE, ZIPS or ZIP, one part or several.
//
// decode_memory and its u16 and f32 variants (decode.h) read the first part's
// colours: R, G, B and A, or Y with RY and BY, or, without those, those of the
// first layer that has them. As floats they are linear light as stored; at 8
// and 16 bits they are sRGB, cut off at 1. The alpha is made straight (a file
// holds colours multiplied by it).

#include "broimage/decode.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage {

enum class ExrType : uint32_t { Uint = 0, Half = 1, Float = 2 };
enum class ExrCompression : uint8_t { None = 0, Rle = 1, Zips = 2, Zip = 3, Piz = 4, Pxr24 = 5, B44 = 6, B44a = 7, Dwaa = 8, Dwab = 9 };

struct ExrChannel {
    std::string name;  // "R", "diffuse.G", "Z", ...
    ExrType type = ExrType::Half;
    /// width x height, rows from the top. A subsampled channel is spread out
    /// to full size; a uint past 2^24 is rounded.
    std::vector<float> data;
};

struct ExrPart {
    std::string name;             // empty unless the file names it
    int x = 0, y = 0;             // the data window's corner
    int width = 0, height = 0;    // and size
    int display[4] = {0, 0, 0, 0};  // the display window: left, top, right, bottom, inclusive
    ExrCompression compression = ExrCompression::Zip;
    std::vector<ExrChannel> channels;  // by name, as the file orders them
};

/// Every part of the file. Rows the file lacks are 0.
bool decode_exr(const uint8_t* data, std::size_t size, std::vector<ExrPart>& out, std::string* error = nullptr);

/// One size of a part: how often it is halved across and down, and the picture.
struct ExrLevel {
    int part = 0;  // of the file's
    int x = 0, y = 0;
    ExrPart picture;
};
/// Every part in every size it is there in, the full one first: a mipmapped
/// part's are halved both ways at once, a ripmapped one's each way by itself.
bool decode_exr_levels(const uint8_t* data, std::size_t size, std::vector<ExrLevel>& out, std::string* error = nullptr);

/// `tile`: a side in pixels, for tiled parts; 0: scanlines. An all-zero
/// display window is written as the data window.
bool encode_exr(std::vector<uint8_t>& out, const std::vector<ExrPart>& parts, int tile = 0, std::string* error = nullptr);

/// One picture of 1 (Y), 3 or 4 channels of linear light, its alpha straight.
bool encode_exr_memory(std::vector<uint8_t>& out, const float* pixels, int width, int height, int channels,
                       ExrType type = ExrType::Half, ExrCompression compression = ExrCompression::Zip);

} // namespace broimage
