// Lossy WebPs (webp.h), read back by the decoder.

#include "broimage/decode.h"
#include "broimage/visible.h"
#include "broimage/webp.h"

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
            double v[3] = {90 + 60 * std::sin(x * 0.05) + 0.3 * y, 110 + 50 * std::cos(y * 0.07), 140 - 0.2 * x};
            if ((x / 40 + y / 32) % 5 == 0) v[0] = 210;
            for (int c = 0; c < channels; ++c) {
                seed = seed * 1664525u + 1013904223u;
                const int noise = x > w / 2 ? int(seed >> 16) % 21 - 10 : 0;
                px.push_back(c == 3 ? uint8_t(x + 2 * y) : uint8_t(std::clamp(v[c] + noise, 0.0, 255.0)));
            }
        }
    return px;
}

/// Of the light, which is not halved.
double psnr(const Bytes& px, std::size_t channels, const Image& back) {
    const auto light = [](const uint8_t* p, bool colour) { return 0.299 * p[0] + 0.587 * p[colour ? 1 : 0] + 0.114 * p[colour ? 2 : 0]; };
    double sum = 0;
    const std::size_t n = back.pixels.size() / 4;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = light(&px[i * channels], channels > 1) - light(&back.pixels[i * 4], true);
        sum += d * d;
    }
    return 10 * std::log10(255 * 255 / (sum / double(n) + 1e-9));
}

} // namespace

int main() {
    Bytes file;
    Image back;
    for (const int channels : {1, 3, 4})
        for (const auto& [w, h] : {std::pair{1, 1}, std::pair{16, 16}, std::pair{17, 9}, std::pair{203, 151}}) {
            const Bytes px = scene(w, h, channels);
            const bool ok = encode_webp_lossy_memory(file, px.data(), w, h, channels, 90) && decode_memory(file.data(), file.size(), back) &&
                            back.width == w && back.height == h;
            CHECK(ok);
            if (!ok) continue;
            const double fidelity = psnr(px, std::size_t(channels), back);
            std::printf("%d x %d, %d channels: %zu bytes, %.1f dB\n", w, h, channels, file.size(), fidelity);
            // A wrong guess or context anywhere would spoil all that follows it.
            CHECK(fidelity > 30);
            bool same = true;
            for (std::size_t i = 0; i < back.pixels.size() / 4; ++i) same = same && back.pixels[i * 4 + 3] == (channels == 4 ? px[i * 4 + 3] : 255);
            CHECK(same);
        }

    const Bytes px = scene(400, 300, 3);
    const VisibleDifference seen(px.data(), 400, 300, 3);
    std::size_t size = 0;
    double last = 1e9;
    for (const int quality : {5, 30, 60, 85, 98}) {
        const bool ok = encode_webp_lossy_memory(file, px.data(), 400, 300, 3, quality) && decode_memory(file.data(), file.size(), back);
        CHECK(ok);
        if (!ok) continue;
        const double d = seen.of(back.pixels.data(), 4);
        std::printf("quality %d: %zu bytes, %.2f seen\n", quality, file.size(), d);
        CHECK(file.size() > size && d < last);
        size = file.size();
        last = d;
    }
    // The rows are written on several threads: the same bytes however those fall out.
    Bytes again;
    CHECK(encode_webp_lossy_memory(file, px.data(), 400, 300, 3, 80));
    for (int i = 0; i < 20; ++i) CHECK(encode_webp_lossy_memory(again, px.data(), 400, 300, 3, 80) && again == file);
    CHECK(!encode_webp_lossy_memory(file, px.data(), 10, 10, 2, 80) && file.empty());

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
