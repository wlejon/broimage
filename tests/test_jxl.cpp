// JPEG XL: what encode_jxl_memory writes read back to the bit, at 8 and 16
// bits, in one group and in several; the upsampling tables' weights; and
// files cut short or with a bit turned over, which may fail but not crash.

#include "broimage/decode.h"
#include "broimage/formats.h"

#include "jxl_tables.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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

template <class T>
std::vector<T> picture(int w, int h, int channels) {
    std::vector<T> px(std::size_t(w) * std::size_t(h) * std::size_t(channels));
    uint32_t seed = 12345;
    std::size_t i = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            for (int c = 0; c < channels; ++c) {
                seed = seed * 1664525u + 1013904223u;
                const uint32_t slope = uint32_t(x * (c + 3) + y * 7), noise = seed >> 24;
                px[i++] = T((x / 16 + y / 16) % 3 == 0 ? noise * 257 : sizeof(T) == 1 ? slope : slope * 97);
            }
    return px;
}

template <class T>
bool same(const std::vector<T>& rgba, const std::vector<T>& px, int channels) {
    const T full = T(~T(0));
    const std::size_t nc = std::size_t(channels), n = px.size() / nc;
    if (rgba.size() != n * 4) return false;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < 4; ++c) {
            const T want = c == 3 ? (nc == 4 ? px[i * nc + 3] : full) : px[i * nc + (nc == 1 ? 0 : c)];
            if (rgba[i * 4 + c] != want) {
                std::fprintf(stderr, "  pixel %zu channel %zu: %u, not %u\n", i, c, unsigned(rgba[i * 4 + c]), unsigned(want));
                return false;
            }
        }
    return true;
}

void round_trip(int w, int h, int channels) {
    std::string why;
    std::vector<uint8_t> file;

    const auto px8 = picture<uint8_t>(w, h, channels);
    CHECK(encode_jxl_memory(file, px8.data(), w, h, channels));
    int pw = 0, ph = 0, pc = 0;
    CHECK(probe_dimensions_memory(file.data(), file.size(), &pw, &ph, &pc));
    CHECK(pw == w && ph == h && pc == channels);
    Image im;
    const bool ok8 = decode_memory(file.data(), file.size(), im, &why);
    if (!ok8) std::fprintf(stderr, "  %dx%dx%d: %s\n", w, h, channels, why.c_str());
    CHECK(ok8 && im.width == w && im.height == h && same(im.pixels, px8, channels));

    const auto px16 = picture<uint16_t>(w, h, channels);
    CHECK(encode_jxl_memory(file, px16.data(), w, h, channels));
    ImageU16 im16;
    const bool ok16 = decode_memory_u16(file.data(), file.size(), im16, &why);
    if (!ok16) std::fprintf(stderr, "  %dx%dx%d, 16 bits: %s\n", w, h, channels, why.c_str());
    CHECK(ok16 && im16.width == w && im16.height == h && same(im16.pixels, px16, channels));
}

void test_stride_and_refusals() {
    const std::vector<uint8_t> px = {1, 2, 3, 99, 4, 5, 6, 99};
    std::vector<uint8_t> file;
    CHECK(encode_jxl_memory(file, px.data(), 1, 2, 3, 4));
    Image im;
    CHECK(decode_memory(file.data(), file.size(), im));
    CHECK((im.pixels == std::vector<uint8_t>{1, 2, 3, 255, 4, 5, 6, 255}));
    CHECK(!encode_jxl_memory(file, px.data(), 1, 1, 2) && file.empty());
    CHECK(!encode_jxl_memory(file, px.data(), 0, 1, 3));
}

// The weights of the 25 pixels around each new one come to 1.
template <std::size_t N>
void test_weights(const float (&table)[N], uint32_t factor) {
    const uint32_t half = factor / 2, side = half * 5;
    for (uint32_t oy = 0; oy < half; ++oy)
        for (uint32_t ox = 0; ox < half; ++ox) {
            double sum = 0;
            for (uint32_t i = 0; i < 25; ++i) {
                const uint32_t a = oy * 5 + i / 5, b = ox * 5 + i % 5, lo = std::min(a, b), hi = std::max(a, b);
                sum += table[side * lo - lo * (lo + 1) / 2 + hi];
            }
            if (std::fabs(sum - 1) > 1e-3) std::fprintf(stderr, "  x%u, place %u,%u: %f\n", factor, oy, ox, sum);
            CHECK(std::fabs(sum - 1) <= 1e-3);
        }
}

void test_hostile() {
    const int w = 40, h = 30;
    const auto px = picture<uint8_t>(w, h, 4);
    std::vector<uint8_t> file;
    CHECK(encode_jxl_memory(file, px.data(), w, h, 4));
    Image im;
    for (std::size_t n = 0; n < file.size(); n += n < 64 ? 1 : 97) decode_memory(file.data(), n, im);
    CHECK(!decode_memory(file.data(), 8, im) && im.pixels.empty());
    for (std::size_t bit = 16; bit < std::min<std::size_t>(file.size() * 8, 1200); ++bit) {
        std::vector<uint8_t> bad = file;
        bad[bit / 8] ^= uint8_t(1 << (bit % 8));
        decode_memory(bad.data(), bad.size(), im);
    }

    DecodeLimits limits;
    limits.max_width = 39;
    Animation out;
    CHECK(!decode_memory_bounded(file.data(), file.size(), limits, out));
    limits.max_width = 40;
    CHECK(decode_memory_bounded(file.data(), file.size(), limits, out) && out.frames.size() == 1);
}

} // namespace

int main() {
    for (const int channels : {1, 3, 4}) {
        round_trip(1, 1, channels);
        round_trip(37, 21, channels);
        round_trip(300, 260, channels);
    }
    round_trip(1100, 40, 3);   // two groups
    round_trip(1030, 1027, 4); // four
    test_stride_and_refusals();
    test_weights(detail::jxl::kUp2, 2);
    test_weights(detail::jxl::kUp4, 4);
    test_weights(detail::jxl::kUp8, 8);
    test_hostile();
    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
