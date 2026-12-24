// Pixels of a JPEG's coefficients (jpeg_pixels.h).

#include "jpeg_pixels.h"

#include "simd.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace broimage::detail::jpeg {
namespace {

using simd::S16;
using simd::S32;
using simd::U8;

inline uint8_t sample(int v) { return static_cast<uint8_t>(std::clamp(v, -128, 127) + 128); }

// ---- The transform ---------------------------------------------------------

/// One pass of eight at once, down the columns. Constants are 13 bits' worth.
template <int Shift>
inline void pass(S16* r) {
    const S32 half = simd::all32(1 << (Shift - 1));
    struct Wide { S32 lo, hi; };
    const auto mix = [](S16 a, int16_t x, S16 b, int16_t y) { return Wide{simd::mulAddLo(a, x, b, y), simd::mulAddHi(a, x, b, y)}; };
    const auto add = [](Wide a, Wide b) { return Wide{a.lo + b.lo, a.hi + b.hi}; };
    const auto sub = [](Wide a, Wide b) { return Wide{a.lo - b.lo, a.hi - b.hi}; };
    const Wide t2 = mix(r[2], 4433, r[6], -10704), t3 = mix(r[2], 10703, r[6], 4433);
    const Wide t0 = mix(r[0], 8192, r[4], 8192), t1 = mix(r[0], 8192, r[4], -8192);
    const Wide e0 = add(t0, t3), e3 = sub(t0, t3), e1 = add(t1, t2), e2 = sub(t1, t2);
    const S16 z3 = r[7] + r[3], z4 = r[5] + r[1];
    const Wide a = mix(z3, -6436, z4, 9633), b = mix(z3, 9633, z4, 6437);
    const Wide o0 = add(mix(r[7], -4927, r[1], -7373), a), o3 = add(mix(r[7], -7373, r[1], 4926), b);
    const Wide o1 = add(mix(r[5], -4176, r[3], -20995), b), o2 = add(mix(r[5], -20995, r[3], 4177), a);
    const auto out = [&](Wide e, Wide o, S16& first, S16& last) {
        const Wide up = {e.lo + half, e.hi + half};
        first = simd::narrow(simd::shr<Shift>(up.lo + o.lo), simd::shr<Shift>(up.hi + o.hi));
        last = simd::narrow(simd::shr<Shift>(up.lo - o.lo), simd::shr<Shift>(up.hi - o.hi));
    };
    out(e0, o3, r[0], r[7]);
    out(e1, o2, r[1], r[6]);
    out(e2, o1, r[2], r[5]);
    out(e3, o0, r[3], r[4]);
}

inline void turn(S16* r) {
    S16 a[8], b[8];
    for (int i = 0; i < 4; ++i) {
        a[2 * i] = simd::zipLo(r[2 * i], r[2 * i + 1]);
        a[2 * i + 1] = simd::zipHi(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 8; i += 4)
        for (int k = 0; k < 2; ++k) {
            b[i + 2 * k] = simd::zipLo32(a[i + k], a[i + k + 2]);
            b[i + 2 * k + 1] = simd::zipHi32(a[i + k], a[i + k + 2]);
        }
    for (int i = 0; i < 4; ++i) {
        r[2 * i] = simd::zipLo64(b[i], b[i + 4]);
        r[2 * i + 1] = simd::zipHi64(b[i], b[i + 4]);
    }
}

void transform8(const int16_t* c, const uint16_t* quant, uint8_t* to, std::size_t stride) {
    S16 r[8];
    for (int i = 0; i < 8; ++i) r[i] = simd::load(c + 8 * i);
    const S16 below = r[1] | r[2] | r[3] | r[4] | r[5] | r[6] | r[7];
    const auto times = [&](int i) { return r[i] * simd::load(reinterpret_cast<const int16_t*>(quant + 8 * i)); };
    if (!simd::any(below)) {
        // Every column flat, and mostly the whole block.
        if (!(c[1] | c[2] | c[3] | c[4] | c[5] | c[6] | c[7])) {
            const int v = sample((static_cast<int16_t>(c[0] * quant[0]) + 4) >> 3);
            for (int y = 0; y < 8; ++y) std::memset(to + static_cast<std::size_t>(y) * stride, v, 8);
            return;
        }
        r[0] = simd::shl<2>(times(0));
        for (int i = 1; i < 8; ++i) r[i] = r[0];
    } else {
        for (int i = 0; i < 8; ++i) r[i] = times(i);
        pass<11>(r);
    }
    turn(r);
    pass<18>(r);
    turn(r);
    const U8 middle = simd::all8(128);
    for (int y = 0; y < 8; y += 2) {
        const U8 two = simd::narrowS8(r[y], r[y + 1]) ^ middle;
        simd::storeHalf(to + static_cast<std::size_t>(y) * stride, two);
        simd::storeHalf(to + static_cast<std::size_t>(y + 1) * stride, simd::zipHi64(two, two));
    }
}

// Unsigned: coefficients no encoder makes may wrap around.
inline int rounded(uint32_t v, int shift) { return static_cast<int>(v + (1u << (shift - 1))) >> shift; }
inline uint32_t value(const int16_t* c, const uint16_t* q, int i) { return static_cast<uint32_t>(c[i] * static_cast<int16_t>(q[i])); }

/// Halved: each output the mean of two of the eight.
void transform4(const int16_t* c, const uint16_t* q, uint8_t* to, std::size_t stride) {
    const auto four = [](uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t d5, uint32_t d6, uint32_t d7, int shift, auto* out) {
        const uint32_t t = d0 * 16384, e = d2 * 15137 - d6 * 6270;
        const uint32_t a = d5 * 11893 - d7 * 1730 - d3 * 17799 + d1 * 8697, b = d3 * 7373 - d7 * 4176 - d5 * 4926 + d1 * 20995;
        out[0] = rounded(t + e + b, shift);
        out[3] = rounded(t + e - b, shift);
        out[1] = rounded(t - e + a, shift);
        out[2] = rounded(t - e - a, shift);
    };
    uint32_t half[8][4];
    for (int x = 0; x < 8; ++x)
        if (x != 4) four(value(c, q, x), value(c, q, x + 8), value(c, q, x + 16), value(c, q, x + 24), value(c, q, x + 40), value(c, q, x + 48), value(c, q, x + 56), 12, half[x]);
    for (int y = 0; y < 4; ++y) {
        int v[4];
        four(half[0][y], half[1][y], half[2][y], half[3][y], half[5][y], half[6][y], half[7][y], 19, v);
        for (int x = 0; x < 4; ++x) to[static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x)] = sample(v[x]);
    }
}

void transform2(const int16_t* c, const uint16_t* q, uint8_t* to, std::size_t stride) {
    const auto two = [](uint32_t d0, uint32_t d1, uint32_t d3, uint32_t d5, uint32_t d7, int shift, auto* out) {
        const uint32_t t = d0 * 32768, o = d5 * 6967 - d7 * 5906 - d3 * 10426 + d1 * 29692;
        out[0] = rounded(t + o, shift);
        out[1] = rounded(t - o, shift);
    };
    uint32_t half[8][2];
    for (int x : {0, 1, 3, 5, 7}) two(value(c, q, x), value(c, q, x + 8), value(c, q, x + 24), value(c, q, x + 40), value(c, q, x + 56), 13, half[x]);
    for (int y = 0; y < 2; ++y) {
        int v[2];
        two(half[0][y], half[1][y], half[3][y], half[5][y], half[7][y], 20, v);
        for (int x = 0; x < 2; ++x) to[static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x)] = sample(v[x]);
    }
}

/// The lowest `side` (or all eight) frequencies each way, at `side` places.
void transformAny(const int16_t* c, const uint16_t* q, int side, uint8_t* to, std::size_t stride) {
    using Waves = std::array<std::array<int, 8>, 14>;
    static const auto all = [] {
        std::array<Waves, 15> w{};
        for (int n = 3; n <= 14; ++n)
            for (int x = 0; x < n; ++x)
                for (int k = 0; k < 8; ++k)
                    w[static_cast<std::size_t>(n)][static_cast<std::size_t>(x)][static_cast<std::size_t>(k)] =
                        k ? static_cast<int>(std::lround(8192 * std::sqrt(2.0) * std::cos((2 * x + 1) * k * 3.14159265358979323846 / (2 * n)))) : 8192;
        return w;
    }();
    const Waves& w = all[static_cast<std::size_t>(side)];
    const int used = std::min(side, 8);
    int64_t half[8][14];
    for (int u = 0; u < used; ++u)
        for (int y = 0; y < side; ++y) {
            int64_t sum = 1 << 10;
            for (int k = 0; k < used; ++k) sum += int64_t{static_cast<int>(value(c, q, 8 * k + u))} * w[static_cast<std::size_t>(y)][static_cast<std::size_t>(k)];
            half[u][y] = sum >> 11;
        }
    for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
            int64_t sum = 1 << 17;
            for (int k = 0; k < used; ++k) sum += half[k][y] * w[static_cast<std::size_t>(x)][static_cast<std::size_t>(k)];
            to[static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x)] = sample(static_cast<int>(std::clamp<int64_t>(sum >> 18, -1000, 1000)));
        }
}

} // namespace

void transform(const int16_t* c, const uint16_t* quant, int side, uint8_t* to, std::size_t stride) {
    switch (side) {
    case 8: transform8(c, quant, to, stride); break;
    case 4: transform4(c, quant, to, stride); break;
    case 2: transform2(c, quant, to, stride); break;
    case 1: *to = sample(rounded(value(c, quant, 0), 3)); break;
    default: transformAny(c, quant, side, to, stride);
    }
}

// ---- Upsampling ------------------------------------------------------------

void widen(const uint8_t* near, const uint8_t* other, int n, uint8_t* to, int16_t* room) {
    // One sample more at each end, the same as the last. With `other` the
    // sums are in sixteenths, without it in fourths.
    int16_t* const sum = room + 1;
    int i = 0;
    if (other) {
        const S16 three = simd::all16(3);
        for (; i + 16 <= n; i += 16) {
            const U8 a = simd::load(near + i), b = simd::load(other + i);
            simd::store(sum + i, simd::widenLo(a) * three + simd::widenLo(b));
            simd::store(sum + i + 8, simd::widenHi(a) * three + simd::widenHi(b));
        }
        for (; i < n; ++i) sum[i] = static_cast<int16_t>(3 * near[i] + other[i]);
    } else {
        for (; i + 16 <= n; i += 16) {
            const U8 a = simd::load(near + i);
            simd::store(sum + i, simd::widenLo(a));
            simd::store(sum + i + 8, simd::widenHi(a));
        }
        for (; i < n; ++i) sum[i] = near[i];
    }
    sum[-1] = sum[0];
    sum[n] = sum[n - 1];
    std::memset(sum + n + 1, 0, 8 * sizeof(int16_t));  // looked at, not used
    const S16 three = simd::all16(3), first = simd::all16(other ? 8 : 1), second = simd::all16(other ? 7 : 2);
    const auto doubled = [&](auto shift) {
        for (int k = 0; k < n; k += 8) {
            const S16 s = simd::load(sum + k) * three;
            const S16 a = simd::shr<decltype(shift)::value>(s + simd::load(sum + k - 1) + first), b = simd::shr<decltype(shift)::value>(s + simd::load(sum + k + 1) + second);
            simd::store(to + 2 * k, simd::narrow(simd::zipLo(a, b), simd::zipHi(a, b)));
        }
    };
    if (other) doubled(std::integral_constant<int, 4>{});
    else doubled(std::integral_constant<int, 2>{});
}

void between(const uint8_t* near, const uint8_t* other, bool below, int n, uint8_t* to) {
    const S16 three = simd::all16(3), half = simd::all16(below ? 2 : 1);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const U8 a = simd::load(near + i), b = simd::load(other + i);
        simd::store(to + i, simd::narrow(simd::shr<2>(simd::widenLo(a) * three + simd::widenLo(b) + half), simd::shr<2>(simd::widenHi(a) * three + simd::widenHi(b) + half)));
    }
    for (; i < n; ++i) to[i] = static_cast<uint8_t>((3 * near[i] + other[i] + (below ? 2 : 1)) >> 2);
}

// ---- Colours ---------------------------------------------------------------

namespace {

struct Colour { U8 r, g, b; };

inline Colour ofYcc(const uint8_t* y, const uint8_t* cb, const uint8_t* cr) {
    const U8 yy = simd::load(y), bb = simd::load(cb), rr = simd::load(cr);
    const S16 middle = simd::all16(128), two = simd::all16(2);
    S16 out[3][2];
    for (int h = 0; h < 2; ++h) {
        const S16 l = h ? simd::widenHi(yy) : simd::widenLo(yy), b = (h ? simd::widenHi(bb) : simd::widenLo(bb)) - middle, r = (h ? simd::widenHi(rr) : simd::widenLo(rr)) - middle;
        // The whole multiples apart: 1.402 = 1 + 26345/65536, and so on. 2 * 16384 is the half.
        const auto part = [&](S16 a, int16_t x) { return simd::narrow(simd::shr<16>(simd::mulAddLo(a, x, two, 16384)), simd::shr<16>(simd::mulAddHi(a, x, two, 16384))); };
        out[0][h] = l + r + part(r, 26345);
        const S32 half = simd::all32(32768);
        out[1][h] = l - r + simd::narrow(simd::shr<16>(simd::mulAddLo(b, -22554, r, 18734) + half), simd::shr<16>(simd::mulAddHi(b, -22554, r, 18734) + half));
        out[2][h] = l + b + b + part(b, -14942);
    }
    return {simd::narrow(out[0][0], out[0][1]), simd::narrow(out[1][0], out[1][1]), simd::narrow(out[2][0], out[2][1])};
}

inline void put(const Colour& c, uint8_t* to) {
    const U8 a = simd::all8(255);
    const U8 rg = simd::zipLo(c.r, c.g), ba = simd::zipLo(c.b, a), rg2 = simd::zipHi(c.r, c.g), ba2 = simd::zipHi(c.b, a);
    simd::store(to, simd::zipLo16(rg, ba));
    simd::store(to + 16, simd::zipHi16(rg, ba));
    simd::store(to + 32, simd::zipLo16(rg2, ba2));
    simd::store(to + 48, simd::zipHi16(rg2, ba2));
}

/// By sixteens, the last of them elsewhere so as not to write past the row.
template <class Of>
inline void across(int n, uint8_t* rgba, Of of) {
    int i = 0;
    for (; i + 16 <= n; i += 16) put(of(i), rgba + 4 * i);
    if (i < n) {
        uint8_t rest[64];
        put(of(i), rest);
        std::memcpy(rgba + 4 * i, rest, static_cast<std::size_t>(n - i) * 4);
    }
}

} // namespace

void colourYcc(const uint8_t* y, const uint8_t* cb, const uint8_t* cr, int n, uint8_t* rgba) {
    across(n, rgba, [&](int i) { return ofYcc(y + i, cb + i, cr + i); });
}

void colourRgb(const uint8_t* r, const uint8_t* g, const uint8_t* b, int n, uint8_t* rgba) {
    across(n, rgba, [&](int i) { return Colour{simd::load(r + i), simd::load(g + i), simd::load(b + i)}; });
}

void colourInks(const uint8_t* c, const uint8_t* m, const uint8_t* y, const uint8_t* k, bool ycc, int n, uint8_t* rgba) {
    const S16 half = simd::all16(128);
    across(n, rgba, [&](int i) {
        Colour o{simd::load(c + i), simd::load(m + i), simd::load(y + i)};
        if (ycc) {
            o = ofYcc(c + i, m + i, y + i);
            o = {simd::invert(o.r), simd::invert(o.g), simd::invert(o.b)};
        }
        // a * k / 255, rounded.
        const U8 black = simd::load(k + i);
        const auto times = [&](U8 a) {
            const auto part = [&](S16 p, S16 q) {
                const S16 t = p * q + half;
                return simd::shrU<8>(t + simd::shrU<8>(t));
            };
            return simd::narrow(part(simd::widenLo(a), simd::widenLo(black)), part(simd::widenHi(a), simd::widenHi(black)));
        };
        return Colour{times(o.r), times(o.g), times(o.b)};
    });
}

} // namespace broimage::detail::jpeg
