#pragma once
// Internal: pixels as a decoder gives them, in the file's own colours, into
// the space a caller asks for.

#include "broimage/codec.h"
#include "broimage/decode.h"
#include "icc.h"

#include <memory>

namespace broimage::detail {

void to_space(const uint8_t* data, std::size_t size, ColorSpace space, Image& img);
void to_space(const uint8_t* data, std::size_t size, ColorSpace space, ImageU16& img);
/// The frames of an animation in sRGB: the decoder itself where they are.
std::unique_ptr<FrameDecoder> in_srgb(std::unique_ptr<FrameDecoder> frames, const uint8_t* data, std::size_t size);

/// A JPEG at `scale`/8, in the space. One of four inks with a profile goes by that.
bool jpeg_in_space(const uint8_t* data, std::size_t size, int scale, ColorSpace space, Image& out, std::string* why);

} // namespace broimage::detail
