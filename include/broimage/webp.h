#pragma once

// WebP, written: without loss, and lossy.

#include <cstdint>
#include <vector>

namespace broimage {

/// `pixels`: rows from the top, 1 (gray), 3 or 4 channels; `stride` in bytes
/// (0: the rows lie close). Every pixel comes back as it was, the colour of a
/// clear one too. False, `out` empty, for another channel count or a side over 16383.
bool encode_webp_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride = 0);

/// Lossy, `quality` 0 to 100; the same pictures and sides. Alpha is kept exactly.
bool encode_webp_lossy_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int quality, int stride = 0);

} // namespace broimage
