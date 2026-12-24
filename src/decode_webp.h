#pragma once
// Internal: WebP. decode_webp.cpp reads the container (still, with alpha,
// animated), webp_vp8.cpp the lossy pictures in it and webp_vp8l.cpp the
// lossless ones. Every pixel is the one libwebp's decoder gives, and what it
// refuses is refused: a file cut short is an error, not half a picture.

#include "broimage/buffer.h"
#include "broimage/codec.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace broimage::detail {

bool is_webp(const uint8_t* data, std::size_t size);
bool webp_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
/// The picture, or an animation's first frame on its canvas. Straight RGBA8.
bool webp_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool webp_is_animated(const uint8_t* data, std::size_t size);
/// The frames of an animation. `data` must outlive the decoder unless `keep` owns it.
std::unique_ptr<FrameDecoder> webp_open(const uint8_t* data, std::size_t size, SharedBytes keep, std::string* why);

// The two bitstreams, each without its chunk header.
bool vp8_info(const uint8_t* data, std::size_t size, std::size_t chunk, int& width, int& height);
bool vp8l_info(const uint8_t* data, std::size_t size, int& width, int& height, bool& alpha);
/// Into rows `stride` apart; the size is what *_info gave. vp8_decode writes 255 for alpha.
bool vp8_decode(const uint8_t* data, std::size_t size, uint8_t* rgba, std::size_t stride);
bool vp8l_decode(const uint8_t* data, std::size_t size, uint8_t* rgba, std::size_t stride);
/// A picture without a header, of a size told: an ALPH chunk's. Its green is the plane, width * height bytes.
bool vp8l_decode_green(const uint8_t* data, std::size_t size, int width, int height, uint8_t* plane);

} // namespace broimage::detail
