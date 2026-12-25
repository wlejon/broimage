// Small PNGs (png_small.h): every pixel back, in the plainest form that holds them.

#include "broimage/decode.h"
#include "broimage/encode.h"
#include "broimage/png_small.h"

#include <cmath>
#include <cstdio>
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

/// Back as it went, of PNG's `depth` and `kind`; its size.
std::size_t check(const char* what, const Bytes& px, int w, int h, int channels, int depth, int kind) {
    Bytes file;
    Image back;
    bool ok = encode_png_small(file, px.data(), w, h, channels) && file.size() > 26 && decode_memory(file.data(), file.size(), back) &&
              back.width == w && back.height == h;
    for (std::size_t i = 0; ok && i < std::size_t(w) * std::size_t(h); ++i) {
        const uint8_t *p = &px[i * std::size_t(channels)], *q = &back.pixels[i * 4];
        const bool colour = channels >= 3;
        ok = q[0] == p[0] && q[1] == p[colour ? 1 : 0] && q[2] == p[colour ? 2 : 0] && q[3] == (channels % 2 ? 255 : p[channels - 1]);
    }
    if (ok && (file[24] != depth || file[25] != kind)) {
        std::fprintf(stderr, "%s: depth %d, kind %d\n", what, file[24], file[25]);
        ok = false;
    }
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_failed;
    }
    return file.size();
}

template <class Pixel>
Bytes made(int w, int h, Pixel pixel) {
    Bytes px;
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (const int v : pixel(x, y)) px.push_back(uint8_t(v));
    return px;
}

} // namespace

int main() {
    using Four = std::vector<int>;
    // More colours than a palette holds, so that the form is sure.
    const Bytes smooth = made(300, 200, [](int x, int y) { return Four{int(128 + 100 * std::sin(x * 0.03)), (x + y) / 2, (3 * y) & 255, 255}; });
    const std::size_t small = check("smooth", smooth, 300, 200, 4, 8, 2);
    Bytes plain;
    CHECK(encode_png_memory(plain, smooth.data(), 300, 200, 4) && small < plain.size());
    std::printf("smooth: %zu bytes, %zu written quickly\n", small, plain.size());
    check("alpha", made(64, 64, [](int x, int y) { return Four{x * 4, y * 4, 9, (x + y) * 2}; }), 64, 64, 4, 8, 6);
    check("gray and alpha", made(64, 64, [](int x, int y) { return Four{x * 4, x * 4, x * 4, y * 4}; }), 64, 64, 4, 8, 4);
    check("gray and alpha, two channels", made(64, 64, [](int x, int y) { return Four{x * 4, y * 4}; }), 64, 64, 2, 8, 4);
    const auto coarse = [](int levels) {
        return made(37, 21, [levels](int x, int y) {
            const int v = (x * 7 + y * 3) % levels * (255 / (levels - 1));
            return Four{v, v, v};
        });
    };
    // Gray of few levels or a palette of as many colours: both are tried, and the gray one tells less beside.
    check("two grays", coarse(2), 37, 21, 3, 1, 0);
    check("four grays", coarse(4), 37, 21, 3, 2, 0);
    check("sixteen grays", coarse(16), 37, 21, 3, 4, 0);
    // Ten colours in no order, two of them clear.
    uint32_t seed = 5;
    const Bytes few = made(120, 90, [&](int, int) {
        seed = seed * 1664525u + 1013904223u;
        const int k = int(seed >> 16) % 10;
        return Four{k * 25, 255 - k * 13, k * k * 2, k < 2 ? k * 90 : 255};
    });
    CHECK(check("ten colours", few, 120, 90, 4, 4, 3) < 120 * 90 / 2 + 400);
    for (const int w : {1, 2, 3, 9}) check("one row", made(w, 1, [](int x, int) { return Four{x * 3 + 1}; }), w, 1, 1, 8, 0);
    // Longer than one piece of the matcher, and repeating from far back.
    Bytes noise(300 * 100 * 3);
    for (uint8_t& v : noise) {
        seed = seed * 1664525u + 1013904223u;
        v = uint8_t(seed >> 16);
    }
    check("noise", noise, 300, 100, 3, 8, 2);
    Bytes flat(1000 * 700 * 3, 40);
    CHECK(check("flat", flat, 1000, 700, 3, 1, 3) < 400);

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
