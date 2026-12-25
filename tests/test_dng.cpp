// DNG (decode.h, src/dng.h): files built here, whose colours are known.

#include "broimage/decode.h"
#include "dng.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_failed = 0;
#define CHECK(cond)                                                    \
    do {                                                               \
        if (!(cond)) {                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                \
        }                                                              \
    } while (0)

namespace {

using namespace broimage;
using Bytes = std::vector<uint8_t>;

void le(Bytes& b, uint32_t v, int bytes) { for (int i = 0; i < bytes; ++i) b.push_back(uint8_t(v >> (8 * i))); }
void be16(Bytes& b, uint32_t v) { b.push_back(uint8_t(v >> 8)); b.push_back(uint8_t(v)); }

struct Tag { uint32_t tag, type, count; Bytes value; };
Tag shorts(uint32_t tag, std::vector<uint32_t> v) {
    Tag t{tag, 3, uint32_t(v.size()), {}};
    for (const uint32_t x : v) le(t.value, x, 2);
    return t;
}
Tag whole(uint32_t tag, uint32_t v) { Tag t{tag, 4, 1, {}}; le(t.value, v, 4); return t; }
Tag bytes(uint32_t tag, Bytes v) { const uint32_t n = uint32_t(v.size()); return {tag, 1, n, std::move(v)}; }
Tag fractions(uint32_t tag, std::vector<double> v, bool sign) {
    Tag t{tag, sign ? 10u : 5u, uint32_t(v.size()), {}};
    for (const double x : v) {
        le(t.value, uint32_t(int32_t(std::lround(x * 100000))), 4);
        le(t.value, 100000, 4);
    }
    return t;
}

/// One directory, and `picture` behind it, where tag `at` says.
Bytes tiff(std::vector<Tag> tags, uint32_t at, const Bytes& picture) {
    tags.push_back(whole(at, 0));
    std::sort(tags.begin(), tags.end(), [](const Tag& a, const Tag& b) { return a.tag < b.tag; });
    uint32_t behind = uint32_t(8 + 2 + tags.size() * 12 + 4), all = behind;
    for (const Tag& t : tags) if (t.value.size() > 4) all += uint32_t(t.value.size());
    Bytes out{'I', 'I', 42, 0}, rest;
    le(out, 8, 4);
    le(out, uint32_t(tags.size()), 2);
    for (Tag& t : tags) {
        if (t.tag == at) {
            t.value.clear();
            le(t.value, all, 4);
        }
        le(out, t.tag, 2);
        le(out, t.type, 2);
        le(out, t.count, 4);
        if (t.value.size() > 4) {
            le(out, behind + uint32_t(rest.size()), 4);
            rest.insert(rest.end(), t.value.begin(), t.value.end());
        } else {
            t.value.resize(4);
            out.insert(out.end(), t.value.begin(), t.value.end());
        }
    }
    le(out, 0, 4);
    out.insert(out.end(), rest.begin(), rest.end());
    out.insert(out.end(), picture.begin(), picture.end());
    return out;
}

/// Lossless JPEG of two components, by the left neighbour, every length of difference in 5 bits.
Bytes lossless(const std::vector<uint16_t>& px, uint32_t width, uint32_t height) {
    Bytes out{0xFF, 0xD8, 0xFF, 0xC4};
    be16(out, 2 + 17 + 17);
    out.push_back(0);
    for (int i = 1; i <= 16; ++i) out.push_back(uint8_t(i == 5 ? 17 : 0));
    for (int i = 0; i <= 16; ++i) out.push_back(uint8_t(i));
    out.insert(out.end(), {0xFF, 0xC3});
    be16(out, 14);
    out.push_back(16);
    be16(out, height);
    be16(out, width / 2);
    out.insert(out.end(), {2, 0, 0x11, 0, 1, 0x11, 0, 0xFF, 0xDA});
    be16(out, 10);
    out.insert(out.end(), {2, 0, 0, 1, 0, 1, 0, 0});
    uint64_t held = 0;
    int count = 0;
    const auto put = [&](uint32_t v, int bits) {
        held = held << bits | v;
        count += bits;
        while (count >= 8) {
            out.push_back(uint8_t(held >> (count - 8)));
            if (out.back() == 0xFF) out.push_back(0);
            count -= 8;
        }
    };
    for (uint32_t y = 0; y < height; ++y)
        for (uint32_t x = 0; x < width; ++x) {
            const uint16_t* p = &px[y * width + x];
            const int guess = x >= 2 ? p[-2] : y ? p[-std::ptrdiff_t(width)] : 32768;
            const int d = int16_t(uint16_t(*p - guess));
            int bits = 0;
            while (std::abs(d) >> bits) ++bits;
            put(uint32_t(bits), 5);
            if (bits && bits < 16) put(uint32_t(d < 0 ? d + (1 << bits) - 1 : d), bits);
        }
    if (count) put((1u << (8 - count)) - 1, 8 - count);
    out.insert(out.end(), {0xFF, 0xD9});
    return out;
}

constexpr uint32_t kSide = 32;
/// XYZ to linear sRGB, which a camera of our own sees by.
const std::vector<double> kSeen{3.24097, -1.53738, -0.49861, -0.96924, 1.87597, 0.04156, 0.05563, -0.20398, 1.05697};

std::vector<Tag> plain_tags(std::array<double, 3> neutral) {
    std::vector<double> m = kSeen;
    for (std::size_t i = 0; i < 9; ++i) m[i] *= neutral[i / 3];
    return {whole(254, 0), whole(256, kSide), whole(257, kSide), shorts(258, {16}), shorts(262, {32803}), shorts(274, {6}), shorts(277, {1}),
            shorts(33421, {2, 2}), bytes(33422, {0, 1, 1, 2}), bytes(50706, {1, 4, 0, 0}), shorts(50714, {64}), shorts(50717, {10064}),
            fractions(50721, m, true), fractions(50728, {neutral[0], neutral[1], neutral[2]}, false), shorts(50778, {21})};
}

/// A flat colour as a sensor of this balance has it, RGGB.
std::vector<uint16_t> flat(std::array<double, 3> light, std::array<double, 3> neutral) {
    std::vector<uint16_t> px(kSide * kSide);
    for (uint32_t y = 0; y < kSide; ++y)
        for (uint32_t x = 0; x < kSide; ++x) {
            const std::size_t c = (y & 1) + (x & 1);
            px[y * kSide + x] = uint16_t(std::lround(64 + 10000 * light[c] * neutral[c]));
        }
    return px;
}

bool near_to(const ImageF32& img, std::array<double, 3> want) {
    for (std::size_t i = 0; i < img.pixels.size(); ++i)
        if (std::fabs(img.pixels[i] - (i % 4 == 3 ? 1 : want[i % 4])) > 0.004) {
            std::fprintf(stderr, "number %zu is %f\n", i, double(img.pixels[i]));
            return false;
        }
    return true;
}

} // namespace

int main() {
    const std::array<double, 3> light{0.5, 0.25, 0.125}, neutral{0.5, 1, 0.75};
    const std::vector<uint16_t> px = flat(light, neutral);

    // Plain, in strips, the balance undone.
    Bytes raw;
    for (const uint16_t v : px) le(raw, v, 2);
    std::vector<Tag> tags = plain_tags(neutral);
    tags.insert(tags.end(), {shorts(259, {1}), whole(278, kSide), whole(279, uint32_t(raw.size()))});
    Bytes file = tiff(tags, 273, raw);
    ImageF32 out;
    CHECK(detail::dng_sniff(file.data(), file.size()));
    CHECK(decode_memory_f32(file.data(), file.size(), out) && out.width == 32 && out.height == 32 && near_to(out, light));
    Image eight;
    CHECK(decode_memory(file.data(), file.size(), eight) && !eight.empty());
    if (!eight.empty()) CHECK(std::abs(eight.pixels[0] - 188) <= 1 && std::abs(eight.pixels[1] - 137) <= 1 && std::abs(eight.pixels[2] - 99) <= 1);

    // In lossless JPEG, a tile of it, cropped and a stop up.
    const Bytes coded = lossless(px, kSide, kSide);
    std::vector<uint16_t> back;
    CHECK(detail::lossless_jpeg(coded.data(), coded.size(), px.size(), back) && back == px);
    tags = plain_tags(neutral);
    tags.insert(tags.end(), {shorts(259, {7}), whole(322, kSide), whole(323, kSide), whole(325, uint32_t(coded.size())),
                             shorts(50719, {4, 5}), shorts(50720, {20, 10}), fractions(50730, {1}, true)});
    file = tiff(tags, 324, coded);
    CHECK(decode_memory_f32(file.data(), file.size(), out) && out.width == 20 && out.height == 10 && near_to(out, {1, 0.5, 0.25}));
    Animation bounded;
    CHECK(decode_memory_bounded(file.data(), file.size(), {}, bounded) && bounded.width == 20 && bounded.frames.size() == 1);
    CHECK(decode_memory_oriented(file.data(), file.size(), eight) && eight.width == 10 && eight.height == 20);

    // Cut short anywhere, or a byte of it another, it fails or gives a picture, no more.
    for (std::size_t n = 0; n < file.size(); n += 13) decode_memory_f32(file.data(), n, out);
    for (std::size_t i = 0; i < file.size(); i += 3) {
        Bytes bad = file;
        bad[i] ^= 0x55;
        decode_memory_bounded(bad.data(), bad.size(), {4096, 4096, std::size_t(1) << 26}, bounded);
    }

    // Slopes come back from their mosaic as they were, across the squares it is done in.
    constexpr std::size_t w = 300, h = 270;
    const auto slope = [](std::size_t x, std::size_t y, std::size_t c) {
        return c == 0 ? 0.2f + 0.001f * float(x) + 0.002f * float(y) : c == 1 ? 0.3f + 0.0015f * float(x) : 0.7f - 0.001f * float(y);
    };
    const std::array<uint8_t, 4> pattern{1, 0, 2, 1};
    std::vector<float> mosaic(w * h), full(w * h * 4);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x) mosaic[y * w + x] = slope(x, y, pattern[y % 2 * 2 + x % 2]);
    detail::demosaic(mosaic.data(), w, h, pattern, full.data());
    float worst = 0;
    for (std::size_t y = 8; y < h - 8; ++y)
        for (std::size_t x = 8; x < w - 8; ++x)
            for (std::size_t c = 0; c < 3; ++c) worst = std::max(worst, std::fabs(full[(y * w + x) * 4 + c] - slope(x, y, c)));
    CHECK(worst < 1e-4f);

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
