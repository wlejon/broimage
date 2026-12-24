// JPEG: each kind of picture, whole, cut short and scaled, against what
// libjpeg-turbo gives for it (a hash of its RGBA); and spoiled files, which
// give a picture or a reason and are never read past.
#include "broimage/decode.h"
#include "decode_jpeg.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

static int g_failed = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failed++; \
    } \
} while (0)

static std::vector<uint8_t> file(const std::string& name) {
    std::ifstream in(std::string(BROIMAGE_TEST_FIXTURES) + "/" + name, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

int main() {
    using broimage::detail::jpeg_decode;
    struct Case { const char* name; int percent, scale; uint64_t hash; };
    // Hashes of libjpeg-turbo 3.2.1's output: the first `percent` of the file, at scale/8.
    const Case cases[] = {
        {"photo_420.jpg", 100, 8, 0x13467a9db6c8751cull},  // with restarts
        {"photo_420.jpg", 100, 4, 0xb1b414eb6455a21ull},
        {"photo_420.jpg", 100, 2, 0xb32a23650ad4483cull},
        {"photo_420.jpg", 100, 1, 0x30f8cc237d70bb64ull},
        {"photo_420.jpg", 60, 8, 0x4900db7891e9badbull},
        {"photo_422.jpg", 100, 8, 0x57cc1fd8f5de133cull},
        {"photo_422.jpg", 55, 8, 0x359f6f8cabb15edfull},
        {"photo_440_progressive.jpg", 100, 8, 0xc7a2c4f692b580f9ull},
        {"photo_progressive.jpg", 100, 8, 0x13467a9db6c8751cull},
        {"photo_progressive.jpg", 35, 8, 0x3f1a281b3177a223ull},  // smoothed
        {"photo_progressive.jpg", 15, 8, 0xfcfcab0c18fed297ull},  // only its means, and not all
        {"photo_grey.jpg", 100, 8, 0x1b402c8ab7dda1e7ull},
        {"photo_rgb.jpg", 100, 8, 0xdcc7e85f0e779e7bull},
        {"photo_ycck.jpg", 100, 8, 0xe853aafc14054197ull},
    };
    broimage::Image img;
    std::string why;
    for (const Case& c : cases) {
        std::vector<uint8_t> d = file(c.name);
        CHECK(!d.empty());
        d.resize(d.size() * static_cast<std::size_t>(c.percent) / 100);
        CHECK(jpeg_decode(d.data(), d.size(), c.scale, img, &why));
        CHECK(img.width == (99 * c.scale + 7) / 8 && img.height == (67 * c.scale + 7) / 8 && img.channels == 4);
        uint64_t h = 1469598103934665603ull;
        for (uint8_t b : img.pixels) h = (h ^ b) * 1099511628211ull;
        if (h != c.hash) std::fprintf(stderr, "%s %d%% %d/8: %llx\n", c.name, c.percent, c.scale, static_cast<unsigned long long>(h));
        CHECK(h == c.hash);
        if (c.percent < 100 || c.scale < 8) continue;

        const std::vector<uint8_t> whole = img.pixels;
        CHECK(broimage::decode_memory(d.data(), d.size(), img, &why) && img.pixels == whole);
        // The scales between are the same picture, smaller: so is its mean, but for
        // the samples at the edges, which count for more of it.
        const auto mean = [](const broimage::Image& i) {
            double sum = 0;
            for (uint8_t b : i.pixels) sum += b;
            return sum / static_cast<double>(i.pixels.size());
        };
        const double is = mean(img);
        for (int scale = 1; scale < 8; ++scale) {
            CHECK(jpeg_decode(d.data(), d.size(), scale, img, &why));
            CHECK(img.width == (99 * scale + 7) / 8 && std::abs(mean(img) - is) < 4);
        }

        for (std::size_t n = 0; n < d.size(); n += 1 + n / 16) {
            const std::vector<uint8_t> cut(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(n));
            why.clear();
            if (jpeg_decode(cut.data(), cut.size(), 8, img, &why)) CHECK(img.width == 99 && img.height == 67);
            else CHECK(!why.empty());
        }
        std::mt19937 r(7);
        for (int k = 0; k < 400; ++k) {
            std::vector<uint8_t> bad = d;
            for (unsigned i = 0, n = 1 + r() % 5; i < n; ++i) bad[r() % 4 ? r() % bad.size() : r() % 200] = static_cast<uint8_t>(r() % 3 ? r() : 0xff);
            int w = 0, h2 = 0, channels = 0;
            if (!broimage::detail::jpeg_probe(bad.data(), bad.size(), w, h2, channels) || static_cast<int64_t>(w) * h2 > 1000000) continue;
            if (jpeg_decode(bad.data(), bad.size(), 1 + k % 8, img, &why)) CHECK(img.pixels.size() == static_cast<std::size_t>(img.width) * static_cast<std::size_t>(img.height) * 4);
        }
    }
    CHECK(!jpeg_decode(nullptr, 0, 8, img, &why) && why == "not a JPEG");

    if (!g_failed) std::printf("decode_jpeg: all passed\n");
    return g_failed ? 1 : 0;
}
