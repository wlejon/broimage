#pragma once
// Internal: a picture that carries, beside itself, how much brighter each place
// is on a screen that can show it: Ultra HDR's JPEG (by its XMP or ISO 21496-1),
// a HEIF or AVIF with a `tmap` item, and Apple's own in HEIC and JPEG.

#include "broimage/decode.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace broimage::detail {

struct GainMap {
    Image map;  // RGBA; a gray one is the same in all three
    using Three = std::array<float, 3>;
    Three least{0, 0, 0}, most{1, 1, 1}, gamma{1, 1, 1};  // least and most as powers of two
    Three base_offset{1 / 64.f, 1 / 64.f, 1 / 64.f}, bright_offset{1 / 64.f, 1 / 64.f, 1 / 64.f};
    float headroom = 0;  // Apple's: the light is 1 + (headroom - 1) * the map's; 0 for the others
};

bool find_gain_map(const uint8_t* data, std::size_t size, GainMap& out);
/// Linear light in the base picture's own primaries, 1 its white, made as bright as the map says.
void apply_gain_map(const GainMap& g, ImageF32& light);

} // namespace broimage::detail
