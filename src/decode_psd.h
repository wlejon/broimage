#pragma once
// Internal: Photoshop's blend modes by name, and the merged picture as
// decode_memory reads it (psd.h).

#include "broimage/buffer.h"
#include "broimage/decode.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace broimage::detail {

struct PsdBlend { char key[5]; const char* name; };
inline constexpr PsdBlend kPsdBlends[] = {
    {"norm", "normal"},       {"pass", "pass-through"}, {"diss", "dissolve"},      {"dark", "darken"},
    {"mul ", "multiply"},     {"idiv", "color-burn"},   {"lbrn", "linear-burn"},   {"dkCl", "darker-color"},
    {"lite", "lighten"},      {"scrn", "screen"},       {"div ", "color-dodge"},   {"lddg", "linear-dodge"},
    {"lgCl", "lighter-color"}, {"over", "overlay"},     {"sLit", "soft-light"},    {"hLit", "hard-light"},
    {"vLit", "vivid-light"},  {"lLit", "linear-light"}, {"pLit", "pin-light"},     {"hMix", "hard-mix"},
    {"diff", "difference"},   {"smud", "exclusion"},    {"fsub", "subtract"},      {"fdiv", "divide"},
    {"hue ", "hue"},          {"sat ", "saturation"},   {"colr", "color"},         {"lum ", "luminosity"}};

bool psd_sniff(const uint8_t* data, std::size_t size);
bool psd_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels);
bool psd_decode(const uint8_t* data, std::size_t size, Image& out, std::string* why);
bool psd_decode_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* why);
/// Linear light.
bool psd_decode_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* why);

} // namespace broimage::detail
