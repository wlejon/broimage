// Small JPEGs (jpeg_write.h) and the measure of what shows (visible.h).

#include "broimage/decode.h"
#include "broimage/encode.h"
#include "broimage/jpeg_write.h"
#include "broimage/visible.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>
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

uint32_t g_seed = 1;
int noise(int most) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return int(g_seed >> 16) % (2 * most + 1) - most;
}

/// Slopes, waves, a few edges and a noisy patch.
Bytes scene(int w, int h, int channels) {
    Bytes px;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double v[3] = {90 + 60 * std::sin(x * 0.05) + 0.3 * y, 110 + 50 * std::cos(y * 0.07), 140 - 0.2 * x};
            if ((x / 40 + y / 32) % 5 == 0) v[0] = 210;
            for (int c = 0; c < channels; ++c) px.push_back(uint8_t(std::clamp(v[c % 3] + (x > w / 2 ? noise(14) : 0), 0.0, 255.0)));
        }
    return px;
}

double psnr(const Bytes& px, int channels, const Image& back) {
    double sum = 0;
    const std::size_t n = back.pixels.size() / 4;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < std::size_t(channels); ++c) {
            const double d = double(px[i * std::size_t(channels) + c]) - back.pixels[i * 4 + c];
            sum += d * d;
        }
    return 10 * std::log10(255 * 255 / (sum / double(n * std::size_t(channels)) + 1e-9));
}

} // namespace

int main() {
    // The measure: nothing for the same, more for more, and noise shows less where there is detail.
    constexpr int kSide = 128;
    const Bytes flat(kSide * kSide * 3, 128);
    const VisibleDifference from_flat(flat.data(), kSide, kSide, 3);
    CHECK(from_flat.of(flat.data(), 3) == 0);
    double last = 0;
    for (const int by : {1, 2, 4, 8, 16, 32}) {
        const double d = from_flat.of(Bytes(flat.size(), uint8_t(128 + by)).data(), 3);
        CHECK(d > last);
        last = d;
    }
    Bytes rough = flat, flat_noise = flat, rough_noise;
    for (uint8_t& v : rough) v = uint8_t(v + noise(60));
    rough_noise = rough;
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int n = noise(6);
        flat_noise[i] = uint8_t(flat_noise[i] + n);
        rough_noise[i] = uint8_t(rough_noise[i] + n);
    }
    CHECK(VisibleDifference(rough.data(), kSide, kSide, 3).of(rough_noise.data(), 3) < 0.6 * from_flat.of(flat_noise.data(), 3));
    // Fine grain is seen to go, and to come; half of it less.
    Bytes grain = flat, half = flat;
    for (std::size_t i = 0; i < flat.size(); ++i) {
        const int n = (int(rough[i - i % 3]) - 128) / 8;
        grain[i] = uint8_t(128 + n);
        half[i] = uint8_t(128 + n / 2);
    }
    const VisibleDifference from_grain(grain.data(), kSide, kSide, 3);
    const double gone = from_grain.of(flat.data(), 3), come = from_flat.of(grain.data(), 3), halved = from_grain.of(half.data(), 3);
    std::printf("grain gone %.2f, come %.2f, halved %.2f\n", gone, come, halved);
    CHECK(gone > 1.3 && come > 1.3 && halved < 0.8 * gone);
    // What is clear all through cannot be seen, whatever its colour.
    Bytes clear(kSide * kSide * 4, 0), other = clear;
    for (std::size_t i = 0; i < other.size(); i += 4) other[i] = 200;
    CHECK(VisibleDifference(clear.data(), kSide, kSide, 4).of(other.data(), 4) == 0);

    Bytes file;
    Image one, two;
    for (const int channels : {1, 3})
        for (const auto& [w, h] : {std::pair{1, 1}, std::pair{17, 9}, std::pair{203, 151}})
            for (const bool full : {false, true}) {
                const Bytes px = scene(w, h, channels);
                JpegOptions o;
                o.quality = 90;
                o.full_colour = full;
                o.progressive = false;
                CHECK(encode_jpeg_small(file, px.data(), w, h, channels, o) && decode_memory(file.data(), file.size(), one));
                CHECK(one.width == w && one.height == h);
                const std::size_t plain = file.size();
                // The same coefficients, however they are sent.
                o.progressive = true;
                CHECK(encode_jpeg_small(file, px.data(), w, h, channels, o) && decode_memory(file.data(), file.size(), two));
                CHECK(file.size() <= plain && one.pixels == two.pixels);
                if (w > 100) CHECK(psnr(px, channels, one) > (full || channels == 1 ? 32 : 27));
            }

    const Bytes px = scene(400, 300, 3);
    const VisibleDifference seen(px.data(), 400, 300, 3);
    std::size_t size = 0;
    last = 1e9;
    for (const int quality : {10, 30, 50, 70, 90, 98}) {
        JpegOptions o;
        o.quality = quality;
        CHECK(encode_jpeg_small(file, px.data(), 400, 300, 3, o) && file.size() > size && decode_memory(file.data(), file.size(), one));
        const double d = seen.of(one.pixels.data(), 4);
        CHECK(d < last);
        last = d;
        size = file.size();
        // Against stb's at the same tables (whose chroma is at half size up to 90): a good tenth smaller.
        Bytes stb;
        CHECK(encode_jpeg_memory(stb, px.data(), 400, 300, 3, quality));
        std::printf("quality %d: %zu bytes, %zu by stb, %.2f seen\n", quality, file.size(), stb.size(), d);
        if (quality <= 90) CHECK(double(file.size()) < 0.9 * double(stb.size()));
    }
    CHECK(!encode_jpeg_small(file, px.data(), 10, 10, 2) && file.empty());

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
