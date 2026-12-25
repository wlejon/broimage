// OpenEXR's DWA from chunks built by hand, and the smaller sizes of a
// mipmapped file.

#include "broimage/exr.h"

#include "deflate.h"
#include "exr_codecs.h"
#include "half.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numbers>
#include <string>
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

Bytes words(const std::vector<uint16_t>& v) {
    Bytes out;
    for (const uint16_t w : v) {
        out.push_back(uint8_t(w));
        out.push_back(uint8_t(w >> 8));
    }
    return out;
}
Bytes halves(const std::vector<float>& v) {
    std::vector<uint16_t> w;
    for (const float f : v) w.push_back(detail::float_to_half(f));
    return words(w);
}
Bytes deflated(const Bytes& b) { return b.empty() ? Bytes{} : detail::deflated(b.data(), b.size()); }
/// As ZIP has it: the even bytes first, then differences.
Bytes zipped(const Bytes& b) {
    Bytes t;
    for (const std::size_t from : {0, 1}) for (std::size_t i = from; i < b.size(); i += 2) t.push_back(b[i]);
    for (std::size_t i = t.size(); i-- > 1;) t[i] = uint8_t(t[i] - t[i - 1] + 128);
    return deflated(t);
}

/// `rules`: of a file of the second version; empty for an older one.
Bytes chunk_of(const Bytes& rules, const Bytes& unknown, const std::vector<uint16_t>& ac, const std::vector<float>& dc, const Bytes& runs, std::size_t runs_raw) {
    const Bytes u = deflated(unknown), a = deflated(words(ac)), d = zipped(halves(dc)), r = deflated(runs);
    Bytes out;
    for (const std::size_t v : {std::size_t(rules.empty() ? 0 : 2), unknown.size(), u.size(), a.size(), d.size(), r.size(), runs.size(), runs_raw, ac.size(), dc.size(), std::size_t(1)})
        for (int i = 0; i < 8; ++i) out.push_back(uint8_t(uint64_t(v) >> (8 * i)));
    for (const Bytes* b : {&rules, &u, &a, &d, &r}) out.insert(out.end(), b->begin(), b->end());
    return out;
}

detail::ExrSpan span(const char* name, uint32_t type, uint32_t w, uint32_t h) {
    detail::ExrSpan s;
    s.name = name;
    s.type = type;
    s.w = w;
    s.h = h;
    return s;
}

float half_at(const Bytes& b, std::size_t at) { return detail::half_to_float(uint16_t(b[at] | b[at + 1] << 8)); }
float light(float v) { return std::copysign(std::fabs(v) <= 1 ? std::pow(std::fabs(v), 2.2f) : std::pow(9.02501329f, std::fabs(v) - 1), v); }
bool near_to(float a, float b) { return std::fabs(a - b) <= 0.002f * std::max(1.f, std::fabs(b)); }

void test_one_channel() {
    // Two blocks: one flat, one with a slow wave across; the picture ends inside the second.
    for (const bool rules : {false, true})
        for (const bool plain : {false, true}) {
            detail::ExrChunk c;
            c.lines = 7;
            c.channels = {span("Y", 1, 13, 7)};
            c.channels[0].perceptual = plain;
            const Bytes chunk = chunk_of(rules ? Bytes{6, 0, 'Y', 0, 4, 1} : Bytes{}, {}, {0xFF00, detail::float_to_half(2), 0xFF00}, {8, 4}, {}, 0);
            Bytes out(13 * 7 * 2);
            CHECK(detail::exr_dwa(chunk.data(), chunk.size(), c, out.data(), out.size()));
            bool ok = true;
            for (std::size_t y = 0; y < 7; ++y)
                for (std::size_t x = 0; x < 13; ++x) {
                    const float wave = 0.5f + 2 * 0.5f * 0.35355339f * std::cos((2 * float(x) - 16 + 1) * std::numbers::pi_v<float> / 16);
                    const float v = x < 8 ? 1.f : wave;
                    ok = ok && near_to(half_at(out, (y * 13 + x) * 2), plain ? v : light(v));
                }
            CHECK(ok);
            for (std::size_t n = 0; n < chunk.size(); ++n) CHECK(!detail::exr_dwa(chunk.data(), n, c, out.data(), out.size()));
        }
}

void test_colours() {
    // A layer's colours together, alpha in runs, a depth deflated: a chunk's order is line by line.
    detail::ExrChunk c;
    c.lines = 2;
    c.channels = {span("A", 1, 3, 2), span("Z", 2, 3, 2), span("a.B", 1, 3, 2), span("a.G", 1, 3, 2), span("a.R", 2, 3, 2)};
    Bytes depth;
    for (int i = 0; i < 6; ++i) {
        const float f = float(i) + 0.25f;
        depth.resize(depth.size() + 4);
        std::memcpy(depth.data() + depth.size() - 4, &f, 4);  // as the machine has them: little-endian ones are what a file holds
    }
    // Six low bytes of 0, six high ones of 0x3C: ones.
    const Bytes chunk = chunk_of({}, depth, {0xFF00, 0xFF00, 0xFF00}, {4, 0.8f, 0.4f}, {5, 0, 5, 0x3C}, 12);
    Bytes out(6 * (2 + 4 + 2 + 2 + 4));
    CHECK(detail::exr_dwa(chunk.data(), chunk.size(), c, out.data(), out.size()));
    const float red = light(0.5f + 1.5747f * 0.05f), green = light(0.5f - 0.1873f * 0.1f - 0.4682f * 0.05f), blue = light(0.5f + 1.8556f * 0.1f);
    for (std::size_t y = 0; y < 2; ++y)
        for (std::size_t x = 0; x < 3; ++x) {
            const std::size_t line = y * 3 * 14;
            float z, r;
            std::memcpy(&z, &out[line + 6 + x * 4], 4);
            std::memcpy(&r, &out[line + 6 + 12 + 6 + 6 + x * 4], 4);
            CHECK(half_at(out, line + x * 2) == 1 && z == float(y * 3 + x) + 0.25f);
            CHECK(near_to(half_at(out, line + 18 + x * 2), blue) && near_to(half_at(out, line + 24 + x * 2), green) && near_to(r, red));
        }
}

void test_hostile() {
    detail::ExrChunk c;
    c.lines = 8;
    c.channels = {span("Y", 1, 16, 8)};
    const Bytes chunk = chunk_of({6, 0, 'Y', 0, 4, 1}, {}, {0xFF00, 0x4000, 0xFF00}, {8, 4}, {}, 0);
    Bytes out(16 * 8 * 2);
    for (std::size_t i = 0; i < chunk.size(); ++i)
        for (const uint8_t by : {0x01, 0x80, 0xFF}) {
            Bytes bad = chunk;
            bad[i] ^= by;
            detail::exr_dwa(bad.data(), bad.size(), c, out.data(), out.size());
        }
}

void test_levels() {
    // One tile of 4x4 made into a mipmapped picture: 2x2 and 1x1 put after it.
    ExrPart p;
    p.width = p.height = 4;
    p.compression = ExrCompression::None;
    p.channels.resize(1);
    p.channels[0].name = "Y";
    for (int i = 0; i < 16; ++i) p.channels[0].data.push_back(float(i));
    Bytes file;
    CHECK(encode_exr(file, {p}, 4));
    const std::string kind("tiledesc\0\11\0\0\0", 13);
    const auto at = std::search(file.begin(), file.end(), kind.begin(), kind.end());
    CHECK(at != file.end());
    if (at == file.end()) return;
    *(at + 13 + 8) = 1;
    constexpr std::size_t kChunk = 20 + 32;
    const Bytes first(file.end() - std::ptrdiff_t(kChunk), file.end());
    file.resize(file.size() - kChunk - 8);
    const std::size_t from = file.size() + 24;
    const auto put = [](Bytes& to, uint64_t v, int bytes) { for (int i = 0; i < bytes; ++i) to.push_back(uint8_t(v >> (8 * i))); };
    for (const std::size_t place : {from, from + kChunk, from + kChunk + 28}) put(file, place, 8);
    file.insert(file.end(), first.begin(), first.end());
    for (const uint32_t level : {1u, 2u}) {
        const std::vector<float> px = level == 1 ? std::vector<float>{20, 21, 22, 23} : std::vector<float>{30};
        for (const uint32_t v : {0u, 0u, level, level, uint32_t(px.size() * 2)}) put(file, v, 4);
        const Bytes b = halves(px);
        file.insert(file.end(), b.begin(), b.end());
    }
    std::vector<ExrLevel> got;
    std::string why;
    const bool ok = decode_exr_levels(file.data(), file.size(), got, &why);
    if (!ok) std::fprintf(stderr, "  %s\n", why.c_str());
    CHECK(ok && got.size() == 3);
    if (got.size() == 3) {
        CHECK(got[0].x == 0 && got[0].picture.channels[0].data == p.channels[0].data);
        CHECK(got[1].x == 1 && got[1].y == 1 && got[1].picture.width == 2 && got[1].picture.channels[0].data == (std::vector<float>{20, 21, 22, 23}));
        CHECK(got[2].x == 2 && got[2].picture.height == 1 && got[2].picture.channels[0].data == std::vector<float>{30});
    }
    std::vector<ExrPart> parts;
    CHECK(decode_exr(file.data(), file.size(), parts) && parts.size() == 1 && parts[0].channels[0].data == p.channels[0].data);
}

} // namespace

int main() {
    test_one_channel();
    test_colours();
    test_hostile();
    test_levels();
    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
