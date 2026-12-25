// The smallest file that looks as wanted (optimize.h).

#include "broimage/decode.h"
#include "broimage/optimize.h"
#include "broimage/visible.h"

#include <algorithm>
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

using namespace broimage;
using Bytes = std::vector<uint8_t>;

int main() {
    constexpr int w = 160, h = 120;
    uint32_t seed = 1;
    Bytes photo, clear, chart;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            seed = seed * 1664525u + 1013904223u;
            const double noise = double(seed >> 16 & 15) - 7.5;
            const double v[3] = {120 + 60 * std::sin(x * 0.05) + noise, 110 + 50 * std::cos(y * 0.07) + noise, 140 - 0.2 * x + noise};
            for (const double c : v) {
                photo.push_back(uint8_t(std::clamp(c, 0.0, 255.0)));
                clear.push_back(photo.back());
            }
            clear.push_back(uint8_t(x));
            for (int c = 0; c < 3; ++c) chart.push_back((x / 20 + y / 20) % 2 ? 255 : uint8_t(c * 60));
        }

    const auto files = [&](const Bytes& px, int channels, double seen) {
        OptimizeOptions o;
        o.seen = seen;
        const auto all = optimize_image(px.data(), w, h, channels, o);
        const VisibleDifference original(px.data(), w, h, channels);
        std::size_t last = 0;
        for (const OptimizedFile& f : all) {
            Image back;
            const bool ok = decode_memory(f.bytes.data(), f.bytes.size(), back) && back.width == w && back.height == h;
            CHECK(ok);
            if (ok) CHECK(original.of(back.pixels.data(), 4) <= (f.quality < 0 ? 0 : seen));
            CHECK(f.bytes.size() >= last);
            last = f.bytes.size();
            std::printf("%.1f allowed: %s, quality %d, %zu bytes, %.2f seen\n", seen, f.format.c_str(), f.quality, f.bytes.size(), f.seen);
        }
        return all;
    };
    // A noisy picture: each format its own, and a lossy one the smallest; more allowed, a smaller file.
    const auto near = files(photo, 3, 1), far = files(photo, 3, 4), exact = files(photo, 3, 0);
    CHECK(near.size() == 4 && far.size() == 4 && exact.size() == 3);
    if (!near.empty() && !far.empty() && !exact.empty())
        CHECK(near[0].quality > 0 && far[0].bytes.size() < near[0].bytes.size() && near[0].bytes.size() < exact[0].bytes.size());
    // The formats are looked into at once: the same files in the same order each time.
    const auto again = files(photo, 3, 1);
    CHECK(again.size() == near.size());
    for (std::size_t i = 0; i < std::min(again.size(), near.size()); ++i)
        CHECK(again[i].format == near[i].format && again[i].quality == near[i].quality && again[i].bytes == near[i].bytes);
    // Alpha: no JPEG.
    const auto through = files(clear, 4, 2);
    CHECK(through.size() == 3 && std::none_of(through.begin(), through.end(), [](const OptimizedFile& f) { return f.format == "jpeg"; }));
    // Two flat colours: nothing lossy is smaller than what keeps them.
    const auto flat = files(chart, 3, 1);
    CHECK(!flat.empty() && flat[0].quality < 0);

    // A host's encoder is asked, and one that fails gives no file.
    OptimizeOptions o;
    int asked = 0;
    o.jpeg = o.webp = o.jxl = o.png = false;
    o.avif = [&](Bytes&, int) { ++asked; return false; };
    CHECK(optimize_image(photo.data(), w, h, 3, o).empty() && asked == 1);
    CHECK(optimize_image(nullptr, w, h, 3).empty());

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
