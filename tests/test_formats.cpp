// The smaller formats (formats.h): each writer's files read back, and PNM and
// DDS files built by hand.

#include "broimage/decode.h"
#include "broimage/formats.h"
#include "broimage/heif.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <type_traits>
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

template <class T>
std::vector<T> picture(int w, int h, int channels) {
    std::vector<T> px;
    uint32_t seed = 99;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < channels; ++c) {
                seed = seed * 1664525u + 1013904223u;
                const uint32_t v = x < w / 3 ? 40u : x < w / 2 ? seed >> 16 : uint32_t(x * 3 + y + c * 20);  // flat, noise, a slope
                px.push_back(std::is_same_v<T, float> ? T(float(v) / 64) : T(v));
            }
    return px;
}

template <class T>
bool same(const std::vector<T>& rgba, const std::vector<T>& px, int channels, T full) {
    const std::size_t nc = std::size_t(channels), n = px.size() / nc;
    if (rgba.size() != n * 4) return false;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < 4; ++c) {
            const bool alpha = nc == 2 || nc == 4;
            const T want = c == 3 ? (alpha ? px[i * nc + nc - 1] : full) : px[i * nc + (nc < 3 ? 0 : c)];
            if (rgba[i * 4 + c] != want) return false;
        }
    return true;
}

template <class Encode>
void round_trip_u8(const char* name, std::initializer_list<int> counts, Encode encode) {
    for (const int channels : counts)
        for (const int w : {1, 7, 200}) {
            const auto px = picture<uint8_t>(w, 11, channels);
            Bytes file;
            CHECK(encode(file, px.data(), w, 11, channels, 0));
            Image im;
            std::string why;
            const bool ok = decode_memory(file.data(), file.size(), im, &why) && im.width == w && im.height == 11 && same<uint8_t>(im.pixels, px, channels, 255);
            if (!ok) std::fprintf(stderr, "  %s, %d wide, %d channels: %s\n", name, w, channels, why.c_str());
            CHECK(ok);
            for (std::size_t n = 0; n < file.size(); n += n < 200 ? 1 : 71) decode_memory(file.data(), n, im);
        }
}

void test_written() {
    using Encode8 = bool (*)(Bytes&, const uint8_t*, int, int, int, int);
    round_trip_u8("TIFF", {1, 2, 3, 4}, Encode8(encode_tiff_memory));
    round_trip_u8("PNM", {1, 2, 3, 4}, Encode8(encode_pnm_memory));
    round_trip_u8("QOI", {3, 4}, Encode8(encode_qoi_memory));
    round_trip_u8("BMP", {1, 3, 4}, Encode8(encode_bmp_memory));
    round_trip_u8("TGA", {1, 3, 4}, Encode8(encode_tga_memory));

    for (const int channels : {1, 2, 3, 4}) {
        const auto px = picture<uint16_t>(50, 9, channels);
        Bytes file;
        ImageU16 im;
        CHECK(encode_tiff_memory(file, px.data(), 50, 9, channels));
        CHECK(decode_memory_u16(file.data(), file.size(), im) && same<uint16_t>(im.pixels, px, channels, 65535));
        CHECK(encode_pnm_memory(file, px.data(), 50, 9, channels));
        CHECK(decode_memory_u16(file.data(), file.size(), im) && same<uint16_t>(im.pixels, px, channels, 65535));
        const auto real = picture<float>(50, 9, channels);
        ImageF32 f;
        CHECK(encode_tiff_memory(file, real.data(), 50, 9, channels));
        CHECK(decode_memory_f32(file.data(), file.size(), f) && same<float>(f.pixels, real, channels, 1.f));
        if (channels != 1 && channels != 3) continue;
        CHECK(encode_pfm_memory(file, real.data(), 50, 9, channels));
        CHECK(decode_memory_f32(file.data(), file.size(), f) && same<float>(f.pixels, real, channels, 1.f));
    }

    for (const int w : {5, 60}) {  // too narrow for runs, and not
        const auto px = picture<float>(w, 9, 3);
        Bytes file;
        ImageF32 f;
        CHECK(encode_hdr_memory(file, px.data(), w, 9, 3));
        CHECK(decode_memory_f32(file.data(), file.size(), f) && f.pixels.size() == std::size_t(w) * 9 * 4);
        bool near_by = f.pixels.size() == std::size_t(w) * 9 * 4;
        for (std::size_t i = 0; near_by && i < std::size_t(w) * 9; ++i) {
            const float most = std::max({px[i * 3], px[i * 3 + 1], px[i * 3 + 2]});
            for (std::size_t c = 0; c < 3; ++c) near_by = near_by && std::fabs(f.pixels[i * 4 + c] - px[i * 3 + c]) <= most / 100 + 1e-6f;
        }
        CHECK(near_by);
    }

    const Bytes px(64, 1);
    Bytes file;
    CHECK(!encode_qoi_memory(file, px.data(), 2, 2, 1) && file.empty());
    CHECK(!encode_bmp_memory(file, px.data(), 2, 2, 3, 5));  // rows shorter than they are
    CHECK(!encode_tiff_memory(file, px.data(), 2, 0, 3));
}

Bytes bytes(const std::string& s) { return Bytes(s.begin(), s.end()); }

void test_pnm_by_hand() {
    Image im;
    Bytes f = bytes("P2\n# a word\n3 1\n10\n0 5 10\n");
    CHECK(decode_memory(f.data(), f.size(), im) && im.width == 3 && im.pixels[0] == 0 && im.pixels[4] == 128 && im.pixels[8] == 255);
    f = bytes("P1\n3 1\n101\n");
    CHECK(decode_memory(f.data(), f.size(), im) && im.pixels[0] == 0 && im.pixels[4] == 255 && im.pixels[8] == 0);
    f = bytes("P4\n9 1\n\x7F\x80");
    CHECK(decode_memory(f.data(), f.size(), im) && im.width == 9 && im.pixels[0] == 255 && im.pixels[4] == 0 && im.pixels[32] == 0);
    f = bytes("P3 1 1 255 1 2 3\n");
    CHECK(decode_memory(f.data(), f.size(), im) && (im.pixels == Bytes{1, 2, 3, 255}));
    f = bytes("P5 60000 60000 255 x");
    CHECK(!decode_memory(f.data(), f.size(), im));
}

void put32(Bytes& f, std::size_t at, uint32_t v) { for (std::size_t i = 0; i < 4; ++i) f[at + i] = uint8_t(v >> (8 * i)); }

Bytes dds(uint32_t w, uint32_t h, const char* code, uint32_t dxgi, const Bytes& data) {
    Bytes f(dxgi ? 148 : 128, 0);
    std::copy_n("DDS ", 4, f.begin());
    put32(f, 4, 124);
    put32(f, 12, h);
    put32(f, 16, w);
    put32(f, 76, 32);
    if (code) {
        put32(f, 80, 4);
        std::copy_n(code, 4, f.begin() + 84);
        if (dxgi) put32(f, 128, dxgi);
    } else {  // 32 bits with masks: B, G, R, A
        put32(f, 80, 0x41);
        put32(f, 88, 32);
        put32(f, 92, 0xFF0000);
        put32(f, 96, 0xFF00);
        put32(f, 100, 0xFF);
        put32(f, 104, 0xFF000000);
    }
    f.insert(f.end(), data.begin(), data.end());
    return f;
}

void test_dds() {
    Image im;
    Bytes f = dds(1, 1, nullptr, 0, {1, 2, 3, 4});
    CHECK(decode_memory(f.data(), f.size(), im) && (im.pixels == Bytes{3, 2, 1, 4}));

    // Red, blue and the two between, in each row; only two rows are the picture's.
    const Bytes block = {0x00, 0xF8, 0x1F, 0x00, 0xE4, 0xE4, 0xE4, 0xE4};
    f = dds(4, 2, "DXT1", 0, block);
    CHECK(decode_memory(f.data(), f.size(), im) && im.pixels.size() == 32);
    const Bytes row = {255, 0, 0, 255, 0, 0, 255, 255, 170, 0, 85, 255, 85, 0, 170, 255};
    CHECK(im.pixels.size() == 32 && std::equal(row.begin(), row.end(), im.pixels.begin()) && std::equal(row.begin(), row.end(), im.pixels.begin() + 16));

    Bytes two = {255, 0, 0x08, 0, 0, 0, 0, 0};  // alphas 255 (0) and 0 (1): the second pixel's is 1
    two.insert(two.end(), block.begin(), block.end());
    f = dds(4, 4, "DXT5", 0, two);
    CHECK(decode_memory(f.data(), f.size(), im) && im.pixels.size() == 64 && im.pixels[3] == 255 && im.pixels[7] == 0 && im.pixels[6] == 255);

    // BC7's mode 6: both ends the same red.
    f = dds(4, 4, "DX10", 98, {0xC0, 0xFF, 0x1F, 0, 0, 0, 0xFE, 0xFF, 0x01, 0, 0, 0, 0, 0, 0, 0});
    CHECK(decode_memory(f.data(), f.size(), im) && im.pixels.size() == 64 && im.pixels[0] == 255 && im.pixels[1] == 1 && im.pixels[2] == 1 && im.pixels[63] == 255);

    // BC6H, one part of ten bits: the brightest red a half holds.
    f = dds(4, 4, "DX10", 95, {0xE3, 0x7F, 0, 0, 0xF8, 0x1F, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0});
    ImageF32 real;
    CHECK(decode_memory_f32(f.data(), f.size(), real) && real.pixels.size() == 64 && real.pixels[0] == 65504 && real.pixels[1] == 0 && real.pixels[3] == 1);

    f.resize(150);
    CHECK(!decode_memory(f.data(), f.size(), im));
}

void test_bounded_and_told() {
    const auto px = picture<uint8_t>(5, 4, 3);
    Bytes file;
    CHECK(encode_qoi_memory(file, px.data(), 5, 4, 3));
    DecodeLimits limits;
    Animation out;
    limits.max_bytes = 79;
    CHECK(!decode_memory_bounded(file.data(), file.size(), limits, out));
    limits.max_bytes = 80;
    CHECK(decode_memory_bounded(file.data(), file.size(), limits, out) && out.width == 5 && out.frames.size() == 1 && out.frames[0].rgba.size() == 80);
    for (const char* type : {"jxl", "image/jxl", ".exr", "psb", "qoi", "image/qoi", "dds", "pfm"}) CHECK(can_decode(type));
}

} // namespace

int main() {
    test_written();
    test_pnm_by_hand();
    test_dds();
    test_bounded_and_told();
    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
