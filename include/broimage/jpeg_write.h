#pragma once

// JPEG, written small: coefficients chosen for what they cost in bits against
// what they bring back (trellis quantisation), prefix codes made for the
// picture, and scans by frequency (progressive) where those are smaller.

#include <cstdint>
#include <vector>

namespace broimage {

struct JpegOptions {
    int quality = 85;          // 1 to 100, of the usual tables
    bool full_colour = false;  // chroma at full size, not at half each way
    bool trellis = true;
    bool progressive = true;   // allowed; the smaller of the two kinds is given
};

/// 1 (gray) or 3 channels, or 4 of which the last is dropped; rows lie close.
/// False, `out` empty, for anything else or a side over 65535.
bool encode_jpeg_small(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, const JpegOptions& options = {});

} // namespace broimage
