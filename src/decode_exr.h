#pragma once
// Internal: OpenEXR as decode_memory reads it (exr.h).

#include "broimage/buffer.h"
#include "broimage/decode.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace broimage::detail {

bool exr_sniff(const uint8_t* data, std::size_t size);
bool exr_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
bool exr_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool exr_decode_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* why);
bool exr_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);

} // namespace broimage::detail
