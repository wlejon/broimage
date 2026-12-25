#pragma once
// Internal: IEEE half floats, to and from float.

#include <cstdint>
#include <cstring>

namespace broimage::detail {

inline float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 31;
    uint32_t man = h & 1023, bits;
    if (exp == 31) {
        bits = sign | 0x7F800000u | man << 13;
    } else if (exp) {
        bits = sign | (exp + 112) << 23 | man << 13;
    } else if (man) {
        uint32_t e = 113;
        while (!(man & 1024)) { man <<= 1; --e; }
        bits = sign | e << 23 | (man & 1023) << 13;
    } else {
        bits = sign;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// Rounded to the nearest, ties to even; what is too large becomes infinity.
inline uint16_t float_to_half(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = uint16_t(bits >> 16 & 0x8000);
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return uint16_t(sign | 0x7E00 | (mag >> 13 & 1023));
    if (mag >= 0x47800000u) return uint16_t(sign | 0x7C00);
    if (mag < 0x33000000u) return sign;  // under half of the smallest there is
    const int exp = int(mag >> 23);
    uint32_t man = (mag & 0x7FFFFFu) | 0x800000u, out;
    int shift;
    if (exp >= 113) {
        out = uint32_t(exp - 113) << 10;  // the mantissa's own top bit adds one more
        shift = 13;
    } else {
        out = 0;
        shift = 126 - exp;
    }
    const uint32_t rest = man & ((1u << shift) - 1), mid = 1u << (shift - 1);
    man >>= shift;
    if (rest > mid || (rest == mid && (man & 1))) ++man;
    return uint16_t(sign | (out + man));
}

} // namespace broimage::detail
