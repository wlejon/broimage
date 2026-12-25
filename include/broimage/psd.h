#pragma once

// Photoshop files (PSD, and PSB for large ones) with their layers.
//
// Read: bitmap, gray, indexed, RGB, CMYK, Lab, duotone (as gray) and
// multichannel (its first channel) documents of 1, 8, 16 and 32 bits, every
// colour brought to RGB without its profile. A layer's effects, adjustment
// settings, vector masks and smart objects are not read: a layer is the
// pixels it holds. Written: RGB of 8 or 16 bits with layers, masks and groups.
//
// decode_memory and its u16 and f32 variants (decode.h) read the merged picture.

#include "broimage/decode.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage {

/// Samples of the document's own depth: one of the three is filled.
struct PsdPixels {
    int width = 0, height = 0;
    std::vector<uint8_t> u8;    // 1 and 8 bits
    std::vector<uint16_t> u16;  // 16 bits
    std::vector<float> f32;     // 32 bits: linear light
    bool empty() const { return u8.empty() && u16.empty() && f32.empty(); }
};

struct PsdLayer {
    /// A group is a GroupEnd below its members and a Group, which has its
    /// name and settings, above them.
    enum class Kind : uint8_t { Pixels, Group, ClosedGroup, GroupEnd };
    std::string name;  // UTF-8
    Kind kind = Kind::Pixels;
    int x = 0, y = 0;  // its corner on the canvas; may be off it
    std::string blend = "normal";  // CSS's names, and "pass-through", "dissolve", "linear-burn", ...
    float opacity = 1;
    bool visible = true;
    bool clipped = false;  // to the layer below
    PsdPixels pixels;      // straight RGBA; empty for a layer without any

    struct Mask {
        int x = 0, y = 0;
        float outside = 0;  // what it is past its rectangle, 0 to 1
        bool enabled = true;
        PsdPixels pixels;   // one sample a pixel
    } mask;                 // none where its pixels are empty
};

struct PsdDocument {
    int width = 0, height = 0;
    int depth = 8;                 // 1, 8, 16 or 32 bits
    PsdPixels merged;              // straight RGBA
    std::vector<PsdLayer> layers;  // the lowest first
};

/// `pixels` false: the layers' names and places alone, none of the pictures
/// (every PsdPixels has its size and no samples).
bool decode_psd(const uint8_t* data, std::size_t size, PsdDocument& out, bool pixels = true, std::string* error = nullptr);

/// A document of 8 or 16 bits. An empty `merged` is made from the layers, by
/// the separable blend modes (any other as normal). A side over 30000 makes it a PSB.
bool encode_psd(std::vector<uint8_t>& out, const PsdDocument& document, std::string* error = nullptr);

} // namespace broimage
