#pragma once

// PNG, written small and without loss: the fewest channels, bits and colours
// that hold the picture, the rows filtered in several ways and the best kept,
// and matches chosen by what they cost. Slow: for files that are kept, where
// encode_png_memory (encode.h) is for those that are wanted now.

#include <cstdint>
#include <vector>

namespace broimage {

/// 1 to 4 channels, rows close. Every pixel comes back, the colour of a clear one too.
bool encode_png_small(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels);

} // namespace broimage
