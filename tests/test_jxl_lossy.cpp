// Lossy JPEG XL (formats.h), read back by the decoder.

#include "broimage/decode.h"
#include "broimage/formats.h"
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

/// Slopes, waves, a few edges and a noisy half; a fourth channel is a slope of alpha.
Bytes scene(int w, int h, int channels) {
    uint32_t seed = 1;
    Bytes px;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            double v[3] = {90 + 60 * std::sin(x * 0.05) + 0.1 * y, 110 + 50 * std::cos(y * 0.07), 140 - 0.1 * x};
            if ((x / 40 + y / 32) % 5 == 0) v[0] = 210;
            for (int c = 0; c < channels; ++c) {
                seed = seed * 1664525u + 1013904223u;
                const int noise = x > w / 2 ? int(seed >> 16) % 13 - 6 : 0;
                px.push_back(c == 3 ? uint8_t(x + 2 * y) : uint8_t(std::clamp(v[c] + noise, 0.0, 255.0)));
            }
        }
    return px;
}

double psnr(const Bytes& px, std::size_t channels, const Image& back) {
    double sum = 0;
    const std::size_t n = back.pixels.size() / 4;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < 3; ++c) {
            const double d = double(px[i * channels + (channels > 1 ? c : 0)]) - back.pixels[i * 4 + c];
            sum += d * d;
        }
    return 10 * std::log10(255 * 255 / (sum / double(n * 3) + 1e-9));
}

} // namespace

int main() {
    Bytes file;
    Image back;
    // One part, several groups, and more than one group of low frequencies (2048 a side).
    for (const int channels : {1, 3, 4})
        for (const auto& [w, h] : {std::pair{1, 1}, std::pair{8, 8}, std::pair{65, 17}, std::pair{256, 256}, std::pair{300, 270}, std::pair{2100, 40}}) {
            const Bytes px = scene(w, h, channels);
            const bool ok = encode_jxl_lossy_memory(file, px.data(), w, h, channels, 95) && decode_memory(file.data(), file.size(), back) &&
                            back.width == w && back.height == h;
            CHECK(ok);
            if (!ok) continue;
            const double fidelity = psnr(px, std::size_t(channels), back);
            std::printf("%d x %d, %d channels: %zu bytes, %.1f dB\n", w, h, channels, file.size(), fidelity);
            CHECK(fidelity > 30);
            bool same = true;
            for (std::size_t i = 0; i < back.pixels.size() / 4; ++i) same = same && back.pixels[i * 4 + 3] == (channels == 4 ? px[i * 4 + 3] : 255);
            CHECK(same);
        }

    const Bytes px = scene(400, 300, 3);
    const VisibleDifference seen(px.data(), 400, 300, 3);
    std::size_t size = 0;
    double last = 1e9;
    for (const int quality : {10, 40, 70, 90, 99}) {
        const bool ok = encode_jxl_lossy_memory(file, px.data(), 400, 300, 3, quality) && decode_memory(file.data(), file.size(), back);
        CHECK(ok);
        if (!ok) continue;
        const double d = seen.of(back.pixels.data(), 4);
        std::printf("quality %d: %zu bytes, %.2f seen\n", quality, file.size(), d);
        CHECK(file.size() > size && d < last);
        size = file.size();
        last = d;
    }
    CHECK(!encode_jxl_lossy_memory(file, px.data(), 10, 10, 2, 80) && file.empty());

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
