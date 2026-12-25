// Gain maps (decode.h): JPEGs with a second one behind them, built here, by
// Ultra HDR's XMP and by ISO 21496-1.

#include "broimage/decode.h"
#include "broimage/encode.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

Bytes flat(int side, int channels, uint8_t v) {
    const std::vector<uint8_t> px(std::size_t(side) * std::size_t(side) * std::size_t(channels), v);
    Bytes out;
    CHECK(encode_jpeg_memory(out, px.data(), side, side, channels, 100));
    return out;
}

void segment(Bytes& jpeg, uint8_t marker, const std::string& name, const std::string& body) {
    const std::size_t n = name.size() + 1 + body.size() + 2;
    Bytes s{0xFF, marker, uint8_t(n >> 8), uint8_t(n)};
    s.insert(s.end(), name.begin(), name.end());
    s.push_back(0);
    s.insert(s.end(), body.begin(), body.end());
    jpeg.insert(jpeg.begin() + 2, s.begin(), s.end());
}

Bytes joined(Bytes a, const Bytes& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

const std::string kXmp = "http://ns.adobe.com/xap/1.0/", kIso = "urn:iso:std:iso:ts:21496:-1";

void word(std::string& s, int32_t v) { for (int k = 24; k >= 0; k -= 8) s.push_back(char(uint32_t(v) >> k)); }

double light(double v) { return std::pow((v / 255 + 0.055) / 1.055, 2.4); }

} // namespace

int main() {
    // 128 everywhere, and a map of 255: the most it can be brightened, 2^2, with 1/64 on either side.
    Bytes base = flat(32, 3, 128), map = flat(8, 1, 255);
    const float want = float((light(128) + 1 / 64.0) * 4 - 1 / 64.0);
    segment(base, 0xE1, kXmp, "<rdf:Description hdrgm:Version=\"1.0\"/>");
    Bytes by_xmp = map;
    segment(by_xmp, 0xE1, kXmp, "<rdf:Description hdrgm:Version=\"1.0\" hdrgm:GainMapMin=\"-1\" hdrgm:GainMapMax=\"2\" hdrgm:Gamma=\"1.5\"/>");
    ImageF32 out;
    Bytes file = joined(base, by_xmp);
    CHECK(decode_memory_f32(file.data(), file.size(), out) && out.width == 32 && out.height == 32);
    if (!out.empty()) CHECK(std::fabs(out.pixels[0] - want) < 0.02f && std::fabs(out.pixels[2] - want) < 0.02f && out.pixels[3] == 1);

    // Half way up a map of three channels, listed one by one.
    Bytes three = flat(8, 3, 128);
    segment(three, 0xE1, kXmp,
            "<rdf:Description><hdrgm:GainMapMax><rdf:Seq><rdf:li>1</rdf:li><rdf:li>2</rdf:li><rdf:li>3</rdf:li></rdf:Seq></hdrgm:GainMapMax>"
            "<hdrgm:OffsetSDR>0</hdrgm:OffsetSDR><hdrgm:OffsetHDR>0</hdrgm:OffsetHDR></rdf:Description>");
    file = joined(base, three);
    CHECK(decode_memory_f32(file.data(), file.size(), out) && !out.empty());
    for (std::size_t c = 0; c < 3 && !out.empty(); ++c)
        CHECK(std::fabs(out.pixels[c] - float(light(128) * std::exp2(double(c + 1) * 128 / 255))) < 0.02f);

    // ISO 21496-1: 2^0 to 2^2 and no offsets, over a denominator of 100.
    std::string iso(4, '\0');
    iso.push_back(char(8));
    for (const int32_t v : {100, 0, 200, 0, 200, 100, 0, 0}) word(iso, v);
    Bytes told = flat(32, 3, 128), by_iso = map;
    segment(told, 0xE2, kIso, std::string(4, '\0'));
    segment(by_iso, 0xE2, kIso, iso);
    file = joined(told, by_iso);
    CHECK(decode_memory_f32(file.data(), file.size(), out) && !out.empty());
    if (!out.empty()) CHECK(std::fabs(out.pixels[1] - float(light(128) * 4)) < 0.02f);

    // Not so at 8 bits, nor with what is behind the picture no map, or cut short.
    Image plain;
    CHECK(decode_memory(file.data(), file.size(), plain) && std::abs(plain.pixels[0] - 128) <= 1);
    file = joined(base, map);
    CHECK(decode_memory_f32(file.data(), file.size(), out) && std::fabs(out.pixels[0] - float(light(128))) < 0.01f);
    file = joined(base, by_xmp);
    for (std::size_t n = base.size(); n < file.size(); n += 7) CHECK(decode_memory_f32(file.data(), n, out) && out.width == 32);

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
