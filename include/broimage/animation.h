#pragma once

// Animations, written: whole frames in, and of each only the part that changed
// put in the file, without loss. open_frames() and decode_memory_bounded() read
// them back as they were.

#include "broimage/decode.h"

#include <cstdint>
#include <vector>

namespace broimage {

/// `loops`: how many times it plays, 0 for ever. False, `out` empty, for no
/// frames, or one that is not width x height x 4 bytes.
bool encode_apng_memory(std::vector<uint8_t>& out, const Animation& animation, int loops = 0);
/// The same as WebP, whose sides are 16383 at the most.
bool encode_webp_animation_memory(std::vector<uint8_t>& out, const Animation& animation, int loops = 0);

} // namespace broimage
