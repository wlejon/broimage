#pragma once
// Internal: JPEG XL (ISO/IEC 18181), bare or in its container: lossy and
// lossless, animated, with alpha, of any depth. Its orientation is applied,
// as the format asks. Splines, and the JPEG that a recompressed one could be
// turned back into, are not read.
//
// Pixels are straight RGBA in the primaries jxl_colour tells. At 8 and 16 bits
// they are under sRGB's curve, or the profile's; a picture brighter than its
// white (PQ, HLG) is toned down to fit. As floats they are linear light, 1 the white of an ordinary picture (255 nits) and more above it.

#include "broimage/buffer.h"
#include "broimage/codec.h"
#include "broimage/decode.h"
#include "icc.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace broimage::detail {

bool jxl_sniff(const uint8_t* data, std::size_t size);
bool jxl_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
/// The picture, or an animation's first frame.
bool jxl_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool jxl_decode_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* why);
bool jxl_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);
bool jxl_is_animated(const uint8_t* data, std::size_t size);
/// The colours of the pixels the above give: a profile, or primaries under
/// sRGB's curve. `wide`: it holds colours of any space, and floats show them all.
bool jxl_colour(const uint8_t* data, std::size_t size, Colour& out, bool& wide);
/// The frames of an animation. `data` must outlive the decoder unless `keep` owns it.
std::unique_ptr<FrameDecoder> jxl_open(const uint8_t* data, std::size_t size, SharedBytes keep, std::string* why);

} // namespace broimage::detail
