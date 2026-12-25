// OpenEXR: every compression that is written read back, by lines and by tiles,
// one part and two; PIZ, PXR24 and B44 from chunks built by hand; and files
// cut short.

#include "broimage/decode.h"
#include "broimage/exr.h"

#include "deflate.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

ExrChannel channel(const char* name, ExrType type, int w, int h, int salt) {
    ExrChannel c;
    c.name = name;
    c.type = type;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) c.data.push_back(type == ExrType::Uint ? float(x * 1000 + y + salt) : float(x - y * 2 + salt) / 8);
    return c;
}

bool equal(const ExrPart& a, const ExrPart& b) {
    if (a.x != b.x || a.y != b.y || a.width != b.width || a.height != b.height || a.compression != b.compression || a.channels.size() != b.channels.size()) return false;
    for (std::size_t i = 0; i < a.channels.size(); ++i)
        if (a.channels[i].name != b.channels[i].name || a.channels[i].type != b.channels[i].type || a.channels[i].data != b.channels[i].data) return false;
    return true;
}

void test_round_trips() {
    for (const ExrCompression k : {ExrCompression::None, ExrCompression::Rle, ExrCompression::Zips, ExrCompression::Zip})
        for (const int tile : {0, 16}) {
            ExrPart p;
            p.x = -5;
            p.y = 7;
            p.width = 37;
            p.height = 35;
            p.compression = k;
            // As a file orders them: by name.
            p.channels = {channel("G", ExrType::Half, 37, 35, 1), channel("Z", ExrType::Float, 37, 35, 2), channel("id", ExrType::Uint, 37, 35, 3)};
            Bytes file;
            std::string why;
            std::vector<ExrPart> got;
            CHECK(encode_exr(file, {p}, tile, &why));
            const bool ok = decode_exr(file.data(), file.size(), got, &why);
            if (!ok) std::fprintf(stderr, "  compression %d, tile %d: %s\n", int(k), tile, why.c_str());
            CHECK(ok && got.size() == 1 && equal(got[0], p));
            if (ok) CHECK(got[0].display[0] == -5 && got[0].display[1] == 7 && got[0].display[2] == 31 && got[0].display[3] == 41);

            ExrPart q = p;
            q.name = "second";
            q.width = 3;
            q.height = 2;
            q.channels = {channel("depth.Z", ExrType::Float, 3, 2, 9)};
            CHECK(encode_exr(file, {p, q}, tile, &why));
            CHECK(decode_exr(file.data(), file.size(), got, &why) && got.size() == 2 && equal(got[0], p) && equal(got[1], q));
            if (got.size() == 2) CHECK(got[0].name == "part1" && got[1].name == "second");
        }
}

void test_picture() {
    // Straight alpha in, multiplied in the file, straight out.
    const std::vector<float> px = {0.5f, 2.f, 0.f, 1.f, 0.25f, 0.5f, 1.f, 0.5f};
    Bytes file;
    CHECK(encode_exr_memory(file, px.data(), 2, 1, 4));
    ImageF32 f;
    CHECK(decode_memory_f32(file.data(), file.size(), f) && f.width == 2 && f.height == 1 && f.pixels == px);
    Image im;
    CHECK(decode_memory(file.data(), file.size(), im));
    CHECK(im.pixels.size() == 8 && im.pixels[0] == 188 && im.pixels[1] == 255 && im.pixels[2] == 0 && im.pixels[7] == 128);
    int w = 0, h = 0, c = 0;
    CHECK(probe_dimensions_memory(file.data(), file.size(), &w, &h, &c) && w == 2 && h == 1 && c == 4);

    CHECK(encode_exr_memory(file, px.data(), 8, 1, 1, ExrType::Float));
    CHECK(decode_memory_f32(file.data(), file.size(), f) && f.pixels.size() == 32 && f.pixels[4] == 2 && f.pixels[5] == 2 && f.pixels[6] == 2 && f.pixels[7] == 1);
}

// A few lines of halves, `chunk` in place of what an uncompressed file holds
// (whose table of places is longer, and its first place the chunk's).
Bytes with_chunk(int width, uint8_t compression, const Bytes& chunk, int height = 1) {
    const std::vector<float> px(std::size_t(width * height), 0.f);
    Bytes file;
    CHECK(encode_exr_memory(file, px.data(), width, height, 1, ExrType::Half, ExrCompression::None));
    const std::string name("compression\0compression\0\1\0\0\0", 28);
    const auto at = std::search(file.begin(), file.end(), name.begin(), name.end());
    CHECK(at != file.end());
    if (at == file.end()) return {};
    *(at + 28) = compression;
    file.resize(file.size() - (std::size_t(width) * 2 + 8) * std::size_t(height) + 4);
    for (int i = 0; i < 4; ++i) file.push_back(uint8_t(chunk.size() >> (8 * i)));
    file.insert(file.end(), chunk.begin(), chunk.end());
    return file;
}

std::vector<float> line_of(const Bytes& file) {
    std::vector<ExrPart> got;
    std::string why;
    if (!decode_exr(file.data(), file.size(), got, &why)) {
        std::fprintf(stderr, "  %s\n", why.c_str());
        return {};
    }
    return got[0].channels[0].data;
}

void test_b44() {
    CHECK((line_of(with_chunk(4, 6, {0xBC, 0x00, 0xFC})) == std::vector<float>{1, 1, 1, 1}));  // one value for all
    // -1 is stored turned over: ~0xBC00.
    CHECK((line_of(with_chunk(4, 7, {0x43, 0xFF, 0xFC})) == std::vector<float>{-1, -1, -1, -1}));
    // Sixteen: the first 1.0, the one to its right a step more, no other steps.
    // (Down the first column, and from each of it to the right.)
    Bytes block = {0xBC, 0x00};
    uint32_t have = 0, bits = 6;  // a shift of 0
    for (int i = 0; i < 15; ++i) {
        have = have << 6 | (i == 3 ? 33u : 32u);
        for (bits += 6; bits >= 8; bits -= 8) block.push_back(uint8_t(have >> (bits - 8)));
    }
    CHECK(block.size() == 14);
    const float more = 1 + 1 / 1024.f;
    CHECK((line_of(with_chunk(4, 6, block, 4)) == std::vector<float>{1, more, more, more, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}));
}

void test_pxr24() {
    Bytes planes(128, 0);  // the high bytes of 64 differences, then the low
    planes[0] = 0x3C;
    planes[1] = 0x04;
    CHECK(line_of(with_chunk(64, 5, detail::deflated(planes.data(), planes.size()))) == [] {
        std::vector<float> v(64, 2.f);
        v[0] = 1;
        return v;
    }());
}

void test_piz() {
    // Of the values only 0x3C00 is in use, so each pixel is 1: one 1 and 63 more of it.
    const Bytes chunk = {0x80, 0x07, 0x80, 0x07, 0x01,                                            // which are used
                         24, 0, 0, 0,                                                             // the length
                         1, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0,             // symbols 1 to 2, ten bits
                         0x04, 0x10,                                                              // each of one bit
                         0x4F, 0xC0};                                                             // 0, 1 and 63
    CHECK(line_of(with_chunk(64, 4, chunk)) == std::vector<float>(64, 1.f));
}

void test_refused() {
    std::vector<ExrPart> got;
    std::string why;
    const Bytes dwa = with_chunk(64, 8, {1, 2, 3});
    CHECK(!decode_exr(dwa.data(), dwa.size(), got, &why) && !why.empty());

    ExrPart p;
    p.width = 20;
    p.height = 20;
    p.channels = {channel("A", ExrType::Half, 20, 20, 0), channel("B", ExrType::Float, 20, 20, 0)};
    Bytes file;
    CHECK(encode_exr(file, {p}, 8));
    for (std::size_t n = 0; n < file.size(); n += n < 500 ? 1 : 37) CHECK(!decode_exr(file.data(), n, got) || got.size() == 1);
    for (std::size_t i = 8; i < std::min<std::size_t>(file.size(), 700); ++i) {
        Bytes bad = file;
        bad[i] ^= 0xFF;
        Image im;
        decode_exr(bad.data(), bad.size(), got);
        decode_memory(bad.data(), bad.size(), im);
    }

    p.compression = ExrCompression::Piz;
    CHECK(!encode_exr(file, {p}, 0, &why) && file.empty());
    p.compression = ExrCompression::Zip;
    p.channels[1].name = "A";
    CHECK(!encode_exr(file, {p}));
}

} // namespace

int main() {
    test_round_trips();
    test_picture();
    test_b44();
    test_pxr24();
    test_piz();
    test_refused();
    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
