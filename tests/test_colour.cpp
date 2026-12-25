// Colours by what a file says of them (decode.h): profiles built here, put into
// PNG and JPEG files, against numbers worked out from the primaries.

#include "broimage/decode.h"
#include "broimage/encode.h"

#include <algorithm>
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

void put(Bytes& out, uint32_t v, int bytes) {
    for (int s = (bytes - 1) * 8; s >= 0; s -= 8) out.push_back(uint8_t(v >> s));
}
void put(Bytes& out, const char* four) { out.insert(out.end(), four, four + 4); }
void put_fixed(Bytes& out, double v) { put(out, uint32_t(int32_t(std::lround(v * 65536))), 4); }

struct Tag {
    const char* name;
    Bytes body;
};

Bytes profile(const std::vector<Tag>& tags) {
    Bytes head(128, 0), body;
    std::memcpy(&head[12], "mntrRGB XYZ ", 12);
    std::memcpy(&head[36], "acsp", 4);
    put(head, uint32_t(tags.size()), 4);
    const std::size_t start = head.size() + tags.size() * 12;
    for (const Tag& t : tags) {
        put(head, t.name);
        put(head, uint32_t(start + body.size()), 4);
        put(head, uint32_t(t.body.size()), 4);
        body.insert(body.end(), t.body.begin(), t.body.end());
        while (body.size() % 4) body.push_back(0);
    }
    head.insert(head.end(), body.begin(), body.end());
    return head;
}

double decoded(double v) { return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4); }

// Red, green and blue as XYZ by D50.
constexpr double kP3[3][3] = {{0.51512, 0.24120, -0.00105}, {0.29198, 0.69225, 0.04189}, {0.15710, 0.06657, 0.78407}};
constexpr double kSrgb[3][3] = {{0.43607, 0.22249, 0.01392}, {0.38515, 0.71687, 0.09708}, {0.14307, 0.06061, 0.71410}};

Bytes by_matrix(const double (&xyz)[3][3]) {
    Bytes curve;
    put(curve, "para");
    put(curve, 0, 4);
    put(curve, 3, 2);
    put(curve, 0, 2);
    for (const double v : {2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045}) put_fixed(curve, v);
    std::vector<Tag> tags{{"rTRC", curve}, {"gTRC", curve}, {"bTRC", curve}};
    static constexpr const char* kNames[3] = {"rXYZ", "gXYZ", "bXYZ"};
    for (int c = 0; c < 3; ++c) {
        Bytes b;
        put(b, "XYZ ");
        put(b, 0, 4);
        for (const double v : xyz[c]) put_fixed(b, v);
        tags.push_back({kNames[c], b});
    }
    return profile(tags);
}

// The same by tables: curves, a grid of the eight corners, straight lines.
Bytes by_table(const double (&xyz)[3][3]) {
    Bytes t;
    put(t, "mft2");
    put(t, 0, 4);
    for (const int v : {3, 3, 2, 0}) t.push_back(uint8_t(v));
    for (int i = 0; i < 9; ++i) put_fixed(t, i % 4 ? 0 : 1);
    put(t, 1024, 2);
    put(t, 2, 2);
    for (int c = 0; c < 3; ++c) for (int i = 0; i < 1024; ++i) put(t, uint32_t(std::lround(decoded(i / 1023.0) * 65535)), 2);
    for (int corner = 0; corner < 8; ++corner)
        for (int k = 0; k < 3; ++k) {
            double v = 0;
            for (int c = 0; c < 3; ++c) if (corner >> (2 - c) & 1) v += xyz[c][k];
            put(t, uint32_t(std::lround(std::max(0.0, v) * 32768)), 2);
        }
    for (int c = 0; c < 3; ++c) for (const uint32_t v : {0u, 65535u}) put(t, v, 2);
    return profile({{"A2B0", t}});
}

// A chunk behind the header; its sum is not looked at.
Bytes with_chunk(Bytes png, const char* kind, const Bytes& body) {
    Bytes c;
    put(c, uint32_t(body.size()), 4);
    put(c, kind);
    c.insert(c.end(), body.begin(), body.end());
    put(c, 0, 4);
    png.insert(png.begin() + 33, c.begin(), c.end());
    return png;
}

Bytes with_profile(const Bytes& png, const Bytes& icc) {
    Bytes body{'p', 0, 0, 0x78, 0x01, 0x01};  // stored, in one block
    const uint32_t n = uint32_t(icc.size());
    for (const uint32_t v : {n, ~n}) {
        body.push_back(uint8_t(v));
        body.push_back(uint8_t(v >> 8));
    }
    body.insert(body.end(), icc.begin(), icc.end());
    put(body, 0, 4);
    return with_chunk(png, "iCCP", body);
}

bool near(const Image& img, int r, int g, int b, int off) {
    if (img.pixels.size() < 4) return false;
    const uint8_t* p = img.pixels.data();
    const bool ok = std::abs(p[0] - r) <= off && std::abs(p[1] - g) <= off && std::abs(p[2] - b) <= off;
    if (!ok) std::fprintf(stderr, "  %d %d %d, not %d %d %d\n", p[0], p[1], p[2], r, g, b);
    return ok;
}

Image decoded_as(const Bytes& file, ColorSpace space = ColorSpace::Srgb) {
    Image out;
    std::string why;
    if (!decode_memory(file.data(), file.size(), space, out, &why)) std::fprintf(stderr, "  %s\n", why.c_str());
    return out;
}

} // namespace

int main() {
    // Display P3's 200, 100, 100 is sRGB's 215, 93, 97.
    const std::vector<uint8_t> px{200, 100, 100, 77};
    Bytes png;
    CHECK(encode_png_memory(png, px.data(), 1, 1, 4));
    CHECK(decoded_as(png).pixels == px);

    const Bytes by_number = with_chunk(png, "cICP", {12, 13, 0, 1});
    const Bytes matrix = with_profile(png, by_matrix(kP3)), table = with_profile(png, by_table(kP3));
    for (const Bytes* f : {&by_number, &matrix, &table}) {
        const Image img = decoded_as(*f);
        CHECK(near(img, 215, 93, 97, f == &table ? 2 : 1));
        CHECK(img.pixels.size() == 4 && img.pixels[3] == 77);
        CHECK(near(decoded_as(*f, ColorSpace::DisplayP3), 200, 100, 100, f == &table ? 2 : 0));
    }

    // What says sRGB changes no byte; nor does what is no profile.
    CHECK(decoded_as(with_profile(png, by_matrix(kSrgb))).pixels == px);
    CHECK(decoded_as(with_profile(png, Bytes(300, 7))).pixels == px);
    Bytes cut = by_table(kP3);
    cut.resize(cut.size() / 2);
    CHECK(decoded_as(with_profile(png, cut)).pixels == px);

    // sRGB's red in the wider spaces, and as light.
    const std::vector<uint8_t> red{255, 0, 0, 255};
    Bytes plain;
    CHECK(encode_png_memory(plain, red.data(), 1, 1, 4));
    CHECK(near(decoded_as(plain, ColorSpace::DisplayP3), 234, 51, 35, 1));
    ImageF32 light;
    CHECK(decode_memory_f32(plain.data(), plain.size(), ColorSpace::DisplayP3, light) && light.pixels.size() == 4);
    if (light.pixels.size() == 4) {
        CHECK(std::fabs(light.pixels[0] - 0.8225f) < 0.001f && std::fabs(light.pixels[1] - 0.0332f) < 0.001f);
        CHECK(std::fabs(light.pixels[2] - 0.0171f) < 0.001f && light.pixels[3] == 1);
    }
    // P3's red as light in sRGB is not cut off.
    const Bytes wide = with_chunk(plain, "cICP", {12, 13, 0, 1});
    CHECK(decode_memory_f32(wide.data(), wide.size(), light) && light.pixels.size() == 4);
    if (light.pixels.size() == 4) CHECK(std::fabs(light.pixels[0] - 1.2249f) < 0.002f && std::fabs(light.pixels[1] + 0.0421f) < 0.001f);

    // 16 bits stay 16.
    ImageU16 deep;
    CHECK(decode_memory_u16(by_number.data(), by_number.size(), deep) && deep.pixels.size() == 4);
    if (deep.pixels.size() == 4) CHECK(std::abs(deep.pixels[0] / 257 - 215) <= 1 && deep.pixels[3] == 77 * 257);

    // A JPEG's, in two pieces, at full size, small, and bounded.
    std::vector<uint8_t> flat;
    for (int i = 0; i < 64 * 64; ++i) flat.insert(flat.end(), {200, 100, 100});
    Bytes jpeg;
    CHECK(encode_jpeg_memory(jpeg, flat.data(), 64, 64, 3, 95));
    const Bytes icc = by_matrix(kP3);
    Bytes segments;
    for (std::size_t i = 0; i < 2; ++i) {
        const std::size_t from = i ? icc.size() / 2 : 0, to = i ? icc.size() : icc.size() / 2;
        put(segments, 0xFFE2, 2);
        put(segments, uint32_t(16 + to - from), 2);
        const char name[] = "ICC_PROFILE";
        segments.insert(segments.end(), name, name + sizeof name);
        segments.push_back(uint8_t(i + 1));
        segments.push_back(2);
        segments.insert(segments.end(), icc.begin() + std::ptrdiff_t(from), icc.begin() + std::ptrdiff_t(to));
    }
    jpeg.insert(jpeg.begin() + 2, segments.begin(), segments.end());
    CHECK(near(decoded_as(jpeg), 215, 93, 97, 3));
    Image small;
    ScaledDecodeOptions box;
    box.width = box.height = 16;
    CHECK(decode_memory_scaled(jpeg.data(), jpeg.size(), box, small) && small.width == 16 && near(small, 215, 93, 97, 3));
    Animation one;
    CHECK(decode_memory_bounded(jpeg.data(), jpeg.size(), {}, one) && one.frames.size() == 1);
    if (one.frames.size() == 1) CHECK(one.frames[0].rgba == decoded_as(jpeg).pixels);

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
