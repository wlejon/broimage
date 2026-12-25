// DDS textures (decode_simple.h): the first picture at its full size.

#include "decode_simple.h"
#include "half.h"
#include "parallel.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <type_traits>

namespace broimage::detail {

namespace {

enum class Kind { None, Bc1, Bc2, Bc3, Bc4, Bc4s, Bc5, Bc5s, Bc6, Bc6s, Bc7, Masks, Half4, Float4 };

struct Dds {
    uint32_t w = 0, h = 0, bytes = 0;  // of a pixel, or of a block
    Kind kind = Kind::None;
    bool premultiplied = false, luma = false;
    std::array<uint32_t, 4> mask{};
    std::size_t at = 128;
    bool blocks() const { return kind < Kind::Masks; }
};

uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
uint64_t le64(const uint8_t* p) { return le32(p) | uint64_t(le32(p + 4)) << 32; }

bool read_dds(const uint8_t* d, std::size_t n, Dds& t) {
    if (!dds_sniff(d, n)) return false;
    t.h = le32(d + 12);
    t.w = le32(d + 16);
    const uint32_t flags = le32(d + 80), bits = le32(d + 88);
    const auto masks = [&](uint32_t bytes, uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
        t.kind = Kind::Masks;
        t.bytes = bytes;
        t.mask = {r, g, b, a};
    };
    if (flags & 4) {
        const std::string code(reinterpret_cast<const char*>(d + 84), 4);
        if (code == "DXT1") t.kind = Kind::Bc1;
        else if (code == "DXT2" || code == "DXT3") t.kind = Kind::Bc2;
        else if (code == "DXT4" || code == "DXT5") t.kind = Kind::Bc3;
        else if (code == "ATI1" || code == "BC4U") t.kind = Kind::Bc4;
        else if (code == "BC4S") t.kind = Kind::Bc4s;
        else if (code == "ATI2" || code == "BC5U") t.kind = Kind::Bc5;
        else if (code == "BC5S") t.kind = Kind::Bc5s;
        else if (le32(d + 84) == 113) t.kind = Kind::Half4;
        else if (le32(d + 84) == 116) t.kind = Kind::Float4;
        t.premultiplied = code == "DXT2" || code == "DXT4";
        if (code == "DX10") {
            if (n < 148) return false;
            t.at = 148;
            switch (le32(d + 128)) {
            case 70: case 71: case 72: t.kind = Kind::Bc1; break;
            case 73: case 74: case 75: t.kind = Kind::Bc2; break;
            case 76: case 77: case 78: t.kind = Kind::Bc3; break;
            case 79: case 80: t.kind = Kind::Bc4; break;
            case 81: t.kind = Kind::Bc4s; break;
            case 82: case 83: t.kind = Kind::Bc5; break;
            case 84: t.kind = Kind::Bc5s; break;
            case 94: case 95: t.kind = Kind::Bc6; break;
            case 96: t.kind = Kind::Bc6s; break;
            case 97: case 98: case 99: t.kind = Kind::Bc7; break;
            case 2: t.kind = Kind::Float4; break;
            case 10: t.kind = Kind::Half4; break;
            case 24: masks(4, 0x3FF, 0xFFC00, 0x3FF00000, 0xC0000000); break;
            case 27: case 28: case 29: masks(4, 0xFF, 0xFF00, 0xFF0000, 0xFF000000); break;
            case 49: masks(2, 0xFF, 0xFF00, 0, 0); break;
            case 61: masks(1, 0xFF, 0, 0, 0); t.luma = true; break;
            case 85: masks(2, 0xF800, 0x7E0, 0x1F, 0); break;
            case 86: masks(2, 0x7C00, 0x3E0, 0x1F, 0x8000); break;
            case 87: case 91: masks(4, 0xFF0000, 0xFF00, 0xFF, 0xFF000000); break;
            case 88: case 93: masks(4, 0xFF0000, 0xFF00, 0xFF, 0); break;
            default: return false;
            }
            t.premultiplied = (le32(d + 144) & 7) == 2;
        }
    } else if ((flags & (0x40 | 0x20000 | 2)) && bits >= 8 && bits <= 32 && bits % 8 == 0) {
        masks(bits / 8, le32(d + 92), le32(d + 96), le32(d + 100), flags & 3 ? le32(d + 104) : 0);
        t.luma = !(flags & 0x40);
    }
    if (t.kind == Kind::None || !t.w || !t.h || t.w > 65536 || t.h > 65536) return false;
    if (t.kind == Kind::Half4) t.bytes = 8;
    if (t.kind == Kind::Float4) t.bytes = 16;
    if (t.blocks()) t.bytes = t.kind == Kind::Bc1 || t.kind == Kind::Bc4 || t.kind == Kind::Bc4s ? 8 : 16;
    const uint64_t units = t.blocks() ? uint64_t((t.w + 3) / 4) * ((t.h + 3) / 4) : uint64_t(t.w) * t.h;
    return units * t.bytes <= n - t.at;
}

using Block = std::array<std::array<float, 4>, 16>;

void bc1(const uint8_t* s, Block& o, bool own_alpha) {
    const uint32_t a = s[0] | uint32_t(s[1]) << 8, b = s[2] | uint32_t(s[3]) << 8, which = le32(s + 4);
    float c[4][4];
    const auto open = [](uint32_t v, float* to) {
        to[0] = float(v >> 11) / 31;
        to[1] = float(v >> 5 & 63) / 63;
        to[2] = float(v & 31) / 31;
        to[3] = 1;
    };
    open(a, c[0]);
    open(b, c[1]);
    const bool four = own_alpha || a > b;
    for (std::size_t k = 0; k < 4; ++k) {
        c[2][k] = four ? (2 * c[0][k] + c[1][k]) / 3 : (c[0][k] + c[1][k]) / 2;
        c[3][k] = four ? (c[0][k] + 2 * c[1][k]) / 3 : 0;
    }
    for (std::size_t i = 0; i < 16; ++i) std::copy_n(c[which >> (2 * i) & 3], 4, o[i].begin());
}

void bc4(const uint8_t* s, Block& o, std::size_t channel, bool is_signed) {
    float v[8];
    for (std::size_t i = 0; i < 2; ++i) v[i] = is_signed ? std::max(-1.f, float(int8_t(s[i])) / 127) : float(s[i]) / 255;
    if (v[0] > v[1]) {
        for (int i = 1; i < 7; ++i) v[i + 1] = (v[0] * float(7 - i) + v[1] * float(i)) / 7;
    } else {
        for (int i = 1; i < 5; ++i) v[i + 1] = (v[0] * float(5 - i) + v[1] * float(i)) / 5;
        v[6] = is_signed ? -1.f : 0.f;
        v[7] = 1;
    }
    const uint64_t which = le64(s) >> 16;
    for (std::size_t i = 0; i < 16; ++i) {
        const float got = v[which >> (3 * i) & 7];
        o[i][channel] = is_signed ? got * 0.5f + 0.5f : got;
    }
}

// Which of a block's pixels are the second of two parts, a bit each; and of three, two bits each.
constexpr uint16_t kTwo[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80, 0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE, 0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A, 0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C, 0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22};
constexpr uint32_t kThree[64] = {
    0xAA685050, 0x6A5A5040, 0x5A5A4200, 0x5450A0A8, 0xA5A50000, 0xA0A05050, 0x5555A0A0, 0x5A5A5050, 0xAA550000, 0xAA555500, 0xAAAA5500,
    0x90909090, 0x94949494, 0xA4A4A4A4, 0xA9A59450, 0x2A0A4250, 0xA5945040, 0x0A425054, 0xA5A5A500, 0x55A0A0A0, 0xA8A85454, 0x6A6A4040,
    0xA4A45000, 0x1A1A0500, 0x0050A4A4, 0xAAA59090, 0x14696914, 0x69691400, 0xA08585A0, 0xAA821414, 0x50A4A450, 0x6A5A0200, 0xA9A58000,
    0x5090A0A8, 0xA8A09050, 0x24242424, 0x00AA5500, 0x24924924, 0x24499224, 0x50A50A50, 0x500AA550, 0xAAAA4444, 0x66660000, 0xA5A0A5A0,
    0x50A050A0, 0x69286928, 0x44AAAA44, 0x66666600, 0xAA444444, 0x54A854A8, 0x95809580, 0x96969600, 0xA85454A8, 0x80959580, 0xAA141414,
    0x96960000, 0xAAAA1414, 0xA05050A0, 0xA0A5A5A0, 0x96000000, 0x40804080, 0xA9A8A9A8, 0xAAAAAA44, 0x2A4A5254};
// The pixels whose index is a bit short: the second part's of two, and the second's and third's of three.
constexpr uint8_t kShortTwo[64] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2,  8, 2, 2, 8,  8,  15, 2, 8,  2,  2, 8, 8, 2,  2,
                                   15, 15, 6,  8,  2,  8,  15, 15, 2,  8,  2,  2,  2,  15, 15, 6,  6,  2,  6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15};
constexpr uint8_t kShortSecond[64] = {3,  3,  15, 15, 8, 3,  15, 15, 8, 8,  6,  6,  6, 5,  3, 3, 3,  3, 8,  15, 3, 3, 6,  10, 5, 8, 8,  6,  8,  5, 15, 15,
                                      8,  15, 3,  5,  6, 10, 8,  15, 15, 3, 15, 5,  15, 15, 15, 15, 3, 15, 5,  5,  5, 8, 5,  10, 5, 10, 8, 13, 15, 12, 3, 3};
constexpr uint8_t kShortThird[64] = {15, 8, 8,  3,  15, 15, 3,  8,  15, 15, 15, 15, 15, 15, 15, 8,  15, 8, 15, 3,  15, 8, 15, 8, 3,  15, 6,  10, 15, 15, 10, 8,
                                     15, 3, 15, 10, 10, 8,  9,  10, 6,  15, 8,  15, 3,  6,  6,  8,  15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8};
constexpr uint8_t kPart2[4] = {0, 21, 43, 64}, kPart3[8] = {0, 9, 18, 27, 37, 46, 55, 64},
                  kPart4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
int part_of(int bits, uint32_t i) { return bits == 2 ? kPart2[i] : bits == 3 ? kPart3[i] : kPart4[i]; }

struct Bits {
    uint64_t low, high;
    int at = 0;
    explicit Bits(const uint8_t* s) : low(le64(s)), high(le64(s + 8)) {}
    uint32_t read(int n) {
        if (!n) return 0;
        const uint64_t v = at >= 64 ? high >> (at - 64) : at ? low >> at | high << (64 - at) : low;
        at += n;
        return uint32_t(v & ((uint64_t(1) << n) - 1));
    }
};

int part_at(int parts, uint32_t shape, std::size_t i) { return parts == 1 ? 0 : parts == 2 ? kTwo[shape] >> i & 1 : int(kThree[shape] >> (2 * i) & 3); }
bool is_short(int parts, uint32_t shape, std::size_t i) {
    return i == 0 || (parts == 2 && i == kShortTwo[shape]) || (parts == 3 && (i == kShortSecond[shape] || i == kShortThird[shape]));
}

void bc7(const uint8_t* s, Block& o) {
    struct Mode { uint8_t parts, shape, turn, pick, colour, alpha, own, shared, index, second; };
    static constexpr Mode kModes[8] = {{3, 4, 0, 0, 4, 0, 1, 0, 3, 0}, {2, 6, 0, 0, 6, 0, 0, 1, 3, 0}, {3, 6, 0, 0, 5, 0, 0, 0, 2, 0}, {2, 6, 0, 0, 7, 0, 1, 0, 2, 0},
                                       {1, 0, 2, 1, 5, 6, 0, 0, 2, 3}, {1, 0, 2, 0, 7, 8, 0, 0, 2, 2}, {1, 0, 0, 0, 7, 7, 1, 0, 4, 0}, {2, 6, 0, 0, 5, 5, 1, 0, 2, 0}};
    for (auto& p : o) p = {0, 0, 0, 0};
    if (!s[0]) return;
    const int number = std::countr_zero(uint32_t(s[0]));
    const Mode& m = kModes[number];
    Bits b(s);
    b.read(number + 1);
    const uint32_t shape = b.read(m.shape), turn = b.read(m.turn), pick = b.read(m.pick);
    const std::size_t ends = m.parts * 2u;
    uint32_t e[6][4];
    for (std::size_t c = 0; c < 3; ++c) for (std::size_t i = 0; i < ends; ++i) e[i][c] = b.read(m.colour);
    for (std::size_t i = 0; i < ends; ++i) e[i][3] = m.alpha ? b.read(m.alpha) : 255;
    uint32_t last[6] = {};
    if (m.own) for (std::size_t i = 0; i < ends; ++i) last[i] = b.read(1);
    if (m.shared) for (std::size_t i = 0; i < ends; i += 2) last[i] = last[i + 1] = b.read(1);
    const int more = m.own || m.shared;
    for (std::size_t i = 0; i < ends; ++i)
        for (std::size_t c = 0; c < (m.alpha ? 4u : 3u); ++c) {
            const int bits = (c < 3 ? m.colour : m.alpha) + more;
            uint32_t v = more ? e[i][c] << 1 | last[i] : e[i][c];
            v <<= 8 - bits;
            e[i][c] = v | v >> bits;
        }
    uint32_t first[16], second[16] = {};
    for (std::size_t i = 0; i < 16; ++i) first[i] = b.read(m.index - is_short(m.parts, shape, i));
    if (m.second) for (std::size_t i = 0; i < 16; ++i) second[i] = b.read(m.second - (i == 0));
    for (std::size_t i = 0; i < 16; ++i) {
        const std::size_t p = std::size_t(part_at(m.parts, shape, i)) * 2;
        int colour = part_of(m.index, first[i]), alpha = m.second ? part_of(m.second, second[i]) : colour;
        if (pick) std::swap(colour, alpha);
        for (std::size_t c = 0; c < 4; ++c) {
            const uint32_t k = uint32_t(c < 3 ? colour : alpha);
            o[i][c] = float((e[p][c] * (64 - k) + e[p + 1][c] * k + 32) >> 6) / 255;
        }
        if (turn) std::swap(o[i][3], o[i][turn - 1]);
    }
}

// BC6H: where each mode's bits go, in the order they are stored. A letter is an
// endpoint's colour (r, g, b of the first; s, t, u of the second; v, w, x of the
// third; y, z, a of the fourth), and the numbers its highest and lowest bit.
struct Six { uint8_t code, bits, base, delta[3]; bool two, turned; const char* layout; };
constexpr Six kSix[14] = {
    {0x00, 2, 10, {5, 5, 5}, true, true, "w4 x4 a4 r9:0 g9:0 b9:0 s4:0 z4 w3:0 t4:0 a0 z3:0 u4:0 a1 x3:0 v4:0 a2 y4:0 a3"},
    {0x01, 2, 7, {6, 6, 6}, true, true, "w5 z4 z5 r6:0 a0 a1 x4 g6:0 x5 a2 w4 b6:0 a3 a5 a4 s5:0 w3:0 t5:0 z3:0 u5:0 x3:0 v5:0 y5:0"},
    {0x02, 5, 11, {5, 4, 4}, true, true, "r9:0 g9:0 b9:0 s4:0 r10 w3:0 t3:0 g10 a0 z3:0 u3:0 b10 a1 x3:0 v4:0 a2 y4:0 a3"},
    {0x06, 5, 11, {4, 5, 4}, true, true, "r9:0 g9:0 b9:0 s3:0 r10 z4 w3:0 t4:0 g10 z3:0 u3:0 b10 a1 x3:0 v3:0 a0 a2 y3:0 w4 a3"},
    {0x0A, 5, 11, {4, 4, 5}, true, true, "r9:0 g9:0 b9:0 s3:0 r10 x4 w3:0 t3:0 g10 a0 z3:0 u4:0 b10 x3:0 v3:0 a1 a2 y3:0 a4 a3"},
    {0x0E, 5, 9, {5, 5, 5}, true, true, "r8:0 x4 g8:0 w4 b8:0 a4 s4:0 z4 w3:0 t4:0 a0 z3:0 u4:0 a1 x3:0 v4:0 a2 y4:0 a3"},
    {0x12, 5, 8, {6, 5, 5}, true, true, "r7:0 z4 x4 g7:0 a2 w4 b7:0 a3 a4 s5:0 w3:0 t4:0 a0 z3:0 u4:0 a1 x3:0 v5:0 y5:0"},
    {0x16, 5, 8, {5, 6, 5}, true, true, "r7:0 a0 x4 g7:0 w5 w4 b7:0 z5 a4 s4:0 z4 w3:0 t5:0 z3:0 u4:0 a1 x3:0 v4:0 a2 y4:0 a3"},
    {0x1A, 5, 8, {5, 5, 6}, true, true, "r7:0 a1 x4 g7:0 x5 w4 b7:0 a5 a4 s4:0 z4 w3:0 t4:0 a0 z3:0 u5:0 x3:0 v4:0 a2 y4:0 a3"},
    {0x1E, 5, 6, {6, 6, 6}, true, false, "r5:0 z4 a0 a1 x4 g5:0 w5 x5 a2 w4 b5:0 z5 a3 a5 a4 s5:0 w3:0 t5:0 z3:0 u5:0 x3:0 v5:0 y5:0"},
    {0x03, 5, 10, {10, 10, 10}, false, false, "r9:0 g9:0 b9:0 s9:0 t9:0 u9:0"},
    {0x07, 5, 11, {9, 9, 9}, false, true, "r9:0 g9:0 b9:0 s8:0 r10 t8:0 g10 u8:0 b10"},
    {0x0B, 5, 12, {8, 8, 8}, false, true, "r9:0 g9:0 b9:0 s7:0 r10:11 t7:0 g10:11 u7:0 b10:11"},
    {0x0F, 5, 16, {4, 4, 4}, false, true, "r9:0 g9:0 b9:0 s3:0 r10:15 t3:0 g10:15 u3:0 b10:15"}};

void bc6(const uint8_t* s, Block& o, bool is_signed) {
    for (auto& p : o) p = {0, 0, 0, 1};
    const uint32_t code = (s[0] & 3) < 2 ? s[0] & 3 : s[0] & 31;
    const Six* m = std::find_if(std::begin(kSix), std::end(kSix), [&](const Six& k) { return k.code == code; });
    if (m == std::end(kSix)) return;
    Bits b(s);
    b.read(m->bits);
    int32_t e[4][3] = {};
    static constexpr char kLetters[] = "rgbstuvwxyza";
    for (const char* p = m->layout; *p;) {
        if (*p == ' ') {
            ++p;
            continue;
        }
        const std::size_t which = std::size_t(std::strchr(kLetters, *p++) - kLetters);
        const auto number = [&] {
            int v = 0;
            while (*p >= '0' && *p <= '9') v = v * 10 + (*p++ - '0');
            return v;
        };
        const int from = number();
        int to = from;
        if (*p == ':') {
            ++p;
            to = number();
        }
        // "9:0" is stored lowest bit first; "10:15" the highest first.
        const int count = std::abs(from - to) + 1;
        for (int k = 0; k < count; ++k) e[which / 3][which % 3] |= int32_t(b.read(1)) << (from >= to ? to + k : to - k);
    }
    const uint32_t shape = m->two ? b.read(5) : 0;
    const int parts = m->two ? 2 : 1, ends = parts * 2, base = m->base;
    const auto extend = [](int32_t v, int bits) { return int32_t(uint32_t(v) << (32 - bits)) >> (32 - bits); };
    for (int c = 0; c < 3; ++c) {
        if (is_signed) e[0][c] = extend(e[0][c], base);
        for (int i = 1; i < ends; ++i) {
            if (is_signed || m->turned) e[i][c] = extend(e[i][c], m->delta[c]);
            if (m->turned) {
                e[i][c] = (e[0][c] + e[i][c]) & ((1 << base) - 1);
                if (is_signed) e[i][c] = extend(e[i][c], base);
            }
        }
        for (int i = 0; i < ends; ++i) {
            int32_t& v = e[i][c];
            if (!is_signed) {
                if (base < 15 && v) v = v == (1 << base) - 1 ? 0xFFFF : ((v << 16) + 0x8000) >> base;
            } else if (base < 16) {
                const int32_t size = std::abs(v), got = !size ? 0 : size >= (1 << (base - 1)) - 1 ? 0x7FFF : ((size << 15) + 0x4000) >> (base - 1);
                v = v < 0 ? -got : got;
            }
        }
    }
    const int bits = m->two ? 3 : 4;
    for (std::size_t i = 0; i < 16; ++i) {
        const int k = part_of(bits, b.read(bits - is_short(parts, shape, i))), p = part_at(parts, shape, i) * 2;
        for (std::size_t c = 0; c < 3; ++c) {
            const int32_t v = (e[p][c] * (64 - k) + e[p + 1][c] * k + 32) >> 6;
            const uint16_t h = !is_signed ? uint16_t(v * 31 >> 6) : v < 0 ? uint16_t(0x8000 | (-v * 31 >> 5)) : uint16_t(v * 31 >> 5);
            o[i][c] = half_to_float(h);
        }
    }
}

float light(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }
float srgb(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }

template <class T, class Img>
bool dds_as(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    Dds t;
    if (!read_dds(d, n, t)) {
        if (why) *why = "DDS: a pixel format that is not read, or data that ends too soon";
        return false;
    }
    out.width = int(t.w);
    out.height = int(t.h);
    out.channels = 4;
    out.pixels.resize(std::size_t(t.w) * t.h * 4);
    const bool lit = t.kind == Kind::Bc6 || t.kind == Kind::Bc6s || t.kind == Kind::Half4 || t.kind == Kind::Float4;
    const auto put = [&](uint32_t x, uint32_t y, std::array<float, 4> c) {
        if (t.premultiplied && c[3] > 0) for (std::size_t k = 0; k < 3; ++k) c[k] /= c[3];
        T* o = &out.pixels[(std::size_t(y) * t.w + x) * 4];
        for (std::size_t k = 0; k < 4; ++k) {
            if constexpr (std::is_same_v<T, float>) {
                o[k] = k < 3 && !lit ? light(c[k]) : c[k];
            } else {
                const float v = c[k] > 0 ? std::min(c[k], 1.f) : 0.f;
                o[k] = T((k < 3 && lit ? srgb(v) : v) * 255 + 0.5f);
            }
        }
    };
    const uint8_t* s = d + t.at;
    if (t.blocks()) {
        const std::size_t across = (t.w + 3) / 4;
        on_threads((std::size_t(t.h) + 3) / 4, [&](std::size_t by) {
            for (std::size_t bx = 0; bx < across; ++bx) {
                const uint8_t* q = s + (by * across + bx) * t.bytes;
                Block b;
                for (auto& p : b) p = {0, 0, 0, 1};
                switch (t.kind) {
                case Kind::Bc1: bc1(q, b, false); break;
                case Kind::Bc2:
                    bc1(q + 8, b, true);
                    for (std::size_t i = 0; i < 16; ++i) b[i][3] = float(q[i / 2] >> (i % 2 * 4) & 15) / 15;
                    break;
                case Kind::Bc3:
                    bc1(q + 8, b, true);
                    bc4(q, b, 3, false);
                    break;
                case Kind::Bc4: case Kind::Bc4s:
                    bc4(q, b, 0, t.kind == Kind::Bc4s);
                    for (auto& p : b) p[1] = p[2] = p[0];
                    break;
                case Kind::Bc5: case Kind::Bc5s:
                    bc4(q, b, 0, t.kind == Kind::Bc5s);
                    bc4(q + 8, b, 1, t.kind == Kind::Bc5s);
                    break;
                case Kind::Bc6: case Kind::Bc6s: bc6(q, b, t.kind == Kind::Bc6s); break;
                default: bc7(q, b); break;
                }
                for (uint32_t i = 0; i < 16; ++i) {
                    const uint32_t x = uint32_t(bx) * 4 + i % 4, y = uint32_t(by) * 4 + i / 4;
                    if (x < t.w && y < t.h) put(x, y, b[i]);
                }
            }
        });
        return true;
    }
    for (uint32_t y = 0; y < t.h; ++y)
        for (uint32_t x = 0; x < t.w; ++x, s += t.bytes) {
            std::array<float, 4> c{0, 0, 0, 1};
            for (std::size_t k = 0; k < 4; ++k) {
                if (t.kind == Kind::Half4) {
                    c[k] = half_to_float(uint16_t(s[k * 2] | s[k * 2 + 1] << 8));
                } else if (t.kind == Kind::Float4) {
                    c[k] = std::bit_cast<float>(le32(s + k * 4));
                } else if (const uint32_t mask = t.mask[k]) {
                    uint32_t v = 0;
                    for (uint32_t i = 0; i < t.bytes; ++i) v |= uint32_t(s[i]) << (8 * i);
                    const int low = std::countr_zero(mask);
                    c[k] = float((v & mask) >> low) / float(mask >> low);
                }
            }
            if (t.luma) c[1] = c[2] = c[0];
            put(x, y, c);
        }
    return true;
}

} // namespace

bool dds_sniff(const uint8_t* d, std::size_t n) { return d && n >= 128 && !std::memcmp(d, "DDS ", 4) && le32(d + 4) == 124; }

bool dds_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    Dds t;
    if (!read_dds(d, n, t)) return false;
    width = int(t.w);
    height = int(t.h);
    channels = 4;
    return true;
}

bool dds_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return dds_as<uint8_t>(d, n, out, why); }
bool dds_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return dds_as<float>(d, n, out, why); }

} // namespace broimage::detail
