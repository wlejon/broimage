#pragma once
// Internal: the body of a VP8L chunk, for a WebP file or a frame of one.

#include <cstdint>
#include <vector>

namespace broimage::detail {

/// `argb`: width x height pixels, each alpha << 24 | red << 16 | green << 8 | blue; sides 1 to 16383.
std::vector<uint8_t> vp8l_encoded(std::vector<uint32_t> argb, int width, int height);

} // namespace broimage::detail
