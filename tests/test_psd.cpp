// Photoshop files: layers, masks and groups written and read back at 8 and 16
// bits, the merged picture made from them, small files built by hand, and
// files cut short.

#include "broimage/decode.h"
#include "broimage/psd.h"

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

PsdPixels filled(int depth, int w, int h, std::vector<int> value, bool vary) {
    PsdPixels p;
    p.width = w;
    p.height = h;
    for (int i = 0; i < w * h; ++i)
        for (std::size_t c = 0; c < value.size(); ++c) {
            const int v = value[c] + (vary && c < 3 ? i % 50 : 0);
            if (depth == 8) p.u8.push_back(uint8_t(v));
            else p.u16.push_back(uint16_t(v * 257));
        }
    return p;
}

bool equal(const PsdPixels& a, const PsdPixels& b) { return a.width == b.width && a.height == b.height && a.u8 == b.u8 && a.u16 == b.u16 && a.f32 == b.f32; }

PsdDocument layered(int depth) {
    PsdDocument doc;
    doc.width = 40;
    doc.height = 30;
    doc.depth = depth;
    PsdLayer ground;
    ground.name = "ground";
    ground.pixels = filled(depth, 40, 30, {200, 0, 0, 255}, false);
    PsdLayer end;
    end.name = "</group>";
    end.kind = PsdLayer::Kind::GroupEnd;
    PsdLayer star;
    star.name = "\xC3\x89toile \xE2\x98\x85";  // not ASCII
    star.x = -3;
    star.y = 5;
    star.blend = "multiply";
    star.opacity = 128 / 255.f;
    star.clipped = true;
    star.pixels = filled(depth, 20, 11, {10, 60, 110, 77}, true);
    star.mask.x = 1;
    star.mask.y = 6;
    star.mask.outside = 1;
    star.mask.enabled = false;
    star.mask.pixels = filled(depth, 7, 9, {90}, false);
    PsdLayer group;
    group.name = "group";
    group.kind = PsdLayer::Kind::ClosedGroup;
    group.blend = "pass-through";
    group.visible = false;
    doc.layers = {ground, end, star, group};
    return doc;
}

void test_round_trip(int depth) {
    const PsdDocument doc = layered(depth);
    Bytes file;
    std::string why;
    CHECK(encode_psd(file, doc, &why));
    PsdDocument got;
    const bool ok = decode_psd(file.data(), file.size(), got, true, &why);
    if (!ok) std::fprintf(stderr, "  %d bits: %s\n", depth, why.c_str());
    CHECK(ok && got.width == 40 && got.height == 30 && got.depth == depth && got.layers.size() == 4);
    if (got.layers.size() != 4) return;
    for (std::size_t i = 0; i < 4; ++i) {
        const PsdLayer &a = got.layers[i], &b = doc.layers[i];
        CHECK(a.name == b.name && a.kind == b.kind && a.blend == b.blend && a.visible == b.visible && a.clipped == b.clipped);
        CHECK(a.x == b.x && a.y == b.y && std::fabs(a.opacity - b.opacity) < 1e-3f && equal(a.pixels, b.pixels));
        CHECK(equal(a.mask.pixels, b.mask.pixels));
    }
    const PsdLayer::Mask& m = got.layers[2].mask;
    CHECK(m.x == 1 && m.y == 6 && m.outside == 1 && !m.enabled);

    // What is not to be seen is not in the merged picture.
    CHECK(equal(got.merged, doc.layers[0].pixels));
    Image im;
    CHECK(decode_memory(file.data(), file.size(), im) && im.width == 40 && im.height == 30 && im.pixels[0] == 200 && im.pixels[1] == 0 && im.pixels[3] == 255);
    ImageU16 deep;
    CHECK(decode_memory_u16(file.data(), file.size(), deep) && deep.pixels[0] == 200 * 257);

    CHECK(decode_psd(file.data(), file.size(), got, false));
    CHECK(got.layers.size() == 4 && got.layers[2].pixels.width == 20 && got.layers[2].pixels.empty() && got.merged.empty() && got.merged.width == 40);

    for (std::size_t n = 0; n < file.size(); n += n < 900 ? 1 : 53) decode_psd(file.data(), n, got);
    for (std::size_t i = 4; i < std::min<std::size_t>(file.size(), 900); ++i) {
        Bytes bad = file;
        bad[i] ^= 0x81;
        decode_psd(bad.data(), bad.size(), got);
    }
}

void test_merged() {
    PsdDocument doc;
    doc.width = 2;
    doc.height = 1;
    PsdLayer red, blue;
    red.pixels = filled(8, 1, 1, {255, 0, 0, 255}, false);
    blue.pixels = filled(8, 2, 1, {0, 0, 255, 255}, false);
    blue.opacity = 0.5f;
    doc.layers = {red, blue};
    Bytes file;
    CHECK(encode_psd(file, doc));
    Image im;
    CHECK(decode_memory(file.data(), file.size(), im) && im.pixels.size() == 8);
    if (im.pixels.size() != 8) return;
    const Bytes want = {128, 0, 128, 255, 0, 0, 255, 128};
    for (std::size_t i = 0; i < 8; ++i) CHECK(std::abs(int(im.pixels[i]) - int(want[i])) <= 1);
}

Bytes by_hand(uint8_t channels, uint8_t w, uint8_t h, uint8_t depth, uint8_t mode, Bytes data) {
    Bytes f = {'8', 'B', 'P', 'S', 0, 1, 0, 0, 0, 0, 0, 0, 0, channels, 0, 0, 0, h, 0, 0, 0, w, 0, depth, 0, mode};
    f.insert(f.end(), 12, 0);
    f.insert(f.end(), data.begin(), data.end());
    return f;
}

void test_by_hand() {
    Image im;
    Bytes f = by_hand(1, 2, 1, 8, 1, {0, 0, 10, 200});  // gray, as it is
    CHECK(decode_memory(f.data(), f.size(), im) && (im.pixels == Bytes{10, 10, 10, 255, 200, 200, 200, 255}));
    f = by_hand(3, 2, 1, 8, 3, {0, 1, 0, 2, 0, 3, 0, 2, 0xFF, 7, 1, 8, 9, 0xFF, 5});  // runs: 7 7, 8 9, 5 5
    CHECK(decode_memory(f.data(), f.size(), im) && (im.pixels == Bytes{7, 8, 5, 255, 7, 9, 5, 255}));
    f = by_hand(1, 3, 1, 1, 0, {0, 0, 0xA0});  // a bit is black
    CHECK(decode_memory(f.data(), f.size(), im) && im.pixels[0] == 0 && im.pixels[4] == 255 && im.pixels[8] == 0);
    f = by_hand(4, 1, 1, 8, 4, {0, 0, 255, 128, 0, 255});  // inks: none, half, all, no black
    CHECK(decode_memory(f.data(), f.size(), im) && (im.pixels == Bytes{255, 128, 0, 255}));
}

void test_refused() {
    PsdDocument doc = layered(8);
    Bytes file;
    std::string why;
    doc.layers.pop_back();
    CHECK(!encode_psd(file, doc, &why) && file.empty() && !why.empty());  // a group left open
    doc = layered(8);
    doc.layers[0].pixels.u8.pop_back();
    CHECK(!encode_psd(file, doc));
    doc = layered(8);
    doc.depth = 32;
    CHECK(!encode_psd(file, doc));
}

} // namespace

int main() {
    test_round_trip(8);
    test_round_trip(16);
    test_merged();
    test_by_hand();
    test_refused();
    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
