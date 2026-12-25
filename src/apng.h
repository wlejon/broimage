#pragma once
// Internal: an animated PNG read a frame at a time, its canvas composed as the
// specification says (disposal and blending). Colours are as stored.

#include "broimage/codec.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace broimage::detail {

/// A PNG with an acTL before its picture.
bool apng_is_animated(const uint8_t* data, std::size_t size);
/// `keep` holds the bytes where the decoder is to outlive the call; else the caller does.
std::unique_ptr<FrameDecoder> apng_open(const uint8_t* data, std::size_t size, SharedBytes keep, std::string* why);

} // namespace broimage::detail
