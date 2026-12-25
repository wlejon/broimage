#pragma once
// Internal: QOI, the PNM family (PBM, PGM and PPM as text or bytes, PAM and
// PFM) and DDS (uncompressed, BC1 to BC7; the first picture's full size).
// Out comes straight RGBA; as floats, linear light.

#include "broimage/buffer.h"
#include "broimage/decode.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace broimage::detail {

bool qoi_sniff(const uint8_t* data, std::size_t size);
bool qoi_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
bool qoi_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);

bool pnm_sniff(const uint8_t* data, std::size_t size);
bool pnm_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
bool pnm_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool pnm_decode_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* why);
bool pnm_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);

bool dds_sniff(const uint8_t* data, std::size_t size);
bool dds_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
bool dds_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool dds_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);

} // namespace broimage::detail
