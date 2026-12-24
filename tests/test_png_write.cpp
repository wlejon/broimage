// The PNG writer: every picture comes back as it went, whatever its shape, and
// no larger than stb's.
//
//   broimage_test_png_write [file...]    times each against stb and prints sizes
#include "broimage/decode.h"
#include "broimage/encode.h"

#include <stb_image_write.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int g_failed = 0;

static std::vector<uint8_t> withStb(const uint8_t* p, int w, int h, int n) {
    std::vector<uint8_t> out;
    stbi_write_png_to_func([](void* to, void* data, int size) {
        auto* b = static_cast<const uint8_t*>(data);
        static_cast<std::vector<uint8_t>*>(to)->insert(static_cast<std::vector<uint8_t>*>(to)->end(), b, b + size);
    }, &out, w, h, n, p, w * n);
    return out;
}

static std::size_t roundTrip(const char* what, const std::vector<uint8_t>& px, int w, int h, int n, int stride = 0) {
    std::vector<uint8_t> png, again;
    broimage::Image img;
    std::string err;
    const int row = stride ? stride : w * n;
    bool ok = broimage::encode_png_memory(png, px.data(), w, h, n, stride) && broimage::encode_png_memory(again, px.data(), w, h, n, stride) && png == again;
    ok = ok && broimage::decode_memory(png.data(), png.size(), img, &err) && img.width == w && img.height == h;
    // The decoder gives 4 channels; so must what went in.
    for (int y = 0; ok && y < h; ++y)
        for (int x = 0; ok && x < w; ++x) {
            const uint8_t* p = px.data() + std::size_t(y) * row + x * n;
            const uint8_t want[4] = {p[0], n < 3 ? p[0] : p[1], n < 3 ? p[0] : p[2], n == 2 ? p[1] : n == 4 ? p[3] : uint8_t(255)};
            const uint8_t* got = img.pixels.data() + (std::size_t(y) * w + x) * img.channels;
            ok = std::memcmp(want, got, 4) == 0;
        }
    if (!ok) { std::fprintf(stderr, "FAIL %s %dx%dx%d: %s\n", what, w, h, n, err.c_str()); ++g_failed; }
    return png.size();
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        broimage::Image img;
        if (!broimage::decode_file(argv[i], img)) { std::fprintf(stderr, "cannot read %s\n", argv[i]); return 1; }
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> ours;
        broimage::encode_png_memory(ours, img.pixels.data(), img.width, img.height, img.channels);
        const auto t1 = std::chrono::steady_clock::now();
        const auto theirs = withStb(img.pixels.data(), img.width, img.height, img.channels);
        const auto t2 = std::chrono::steady_clock::now();
        const auto ms = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
        std::printf("%s %dx%d: %.1f ms %zu KB, stb %.1f ms %zu KB\n", argv[i], img.width, img.height, ms(t1 - t0), ours.size() / 1024, ms(t2 - t1), theirs.size() / 1024);
        roundTrip(argv[i], img.pixels, img.width, img.height, img.channels);
    }

    std::mt19937 rng(7);
    const auto noise = [&](std::size_t n) { std::vector<uint8_t> v(n); for (auto& b : v) b = uint8_t(rng()); return v; };
    for (int n = 1; n <= 4; ++n) {
        for (int w : {1, 2, 3, 5, 17, 64, 257}) for (int h : {1, 2, 3, 31}) {
            roundTrip("noise", noise(std::size_t(w) * h * n), w, h, n);
            roundTrip("flat", std::vector<uint8_t>(std::size_t(w) * h * n, 200), w, h, n);
        }
        // Over many strips: smooth, flat, noise that cannot be made smaller, and all of them.
        const int w = 900, h = 1300;
        std::vector<uint8_t> smooth(std::size_t(w) * h * n), mixed(smooth.size());
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < n; ++c) {
            const std::size_t i = (std::size_t(y) * w + x) * n + c;
            smooth[i] = uint8_t(128 + 100 * std::sin(x * 0.011 + c) * std::cos(y * 0.007));
            mixed[i] = y % 400 < 130 ? uint8_t(rng()) : y % 400 < 260 ? 9 : (x / 7 + y / 5) % 3 ? smooth[i] : uint8_t(x);
        }
        const std::size_t small = roundTrip("smooth", smooth, w, h, n), stb = withStb(smooth.data(), w, h, n).size();
        if (small > stb) { std::fprintf(stderr, "FAIL smooth x%d: %zu bytes, stb's %zu\n", n, small, stb); ++g_failed; }
        roundTrip("mixed", mixed, w, h, n);
        const std::size_t raw = roundTrip("noise", noise(smooth.size()), w, h, n);
        if (raw > smooth.size() + smooth.size() / 500 + 2000) { std::fprintf(stderr, "FAIL noise x%d grew to %zu from %zu\n", n, raw, smooth.size()); ++g_failed; }
        const std::size_t flat = roundTrip("flat", std::vector<uint8_t>(smooth.size(), 77), w, h, n);
        if (flat > 12000) { std::fprintf(stderr, "FAIL flat x%d took %zu bytes\n", n, flat); ++g_failed; }
    }
    roundTrip("stride", noise(100 * 50), 20, 50, 4, 100);
    roundTrip("one long row", noise(700000 * 4), 700000, 1, 4);
    roundTrip("one tall column", noise(300000), 1, 300000, 1);
    // Symbols so uneven that their codes would run past 15 bits.
    std::vector<uint8_t> uneven;
    for (std::size_t a = 1, b = 1, v = 0; uneven.size() < 400000 && v < 26; ++v) { uneven.insert(uneven.end(), a, uint8_t(v * 9)); b += a; std::swap(a, b); }
    uneven.resize(400000);
    for (std::size_t i = uneven.size() - 1; i; --i) std::swap(uneven[i], uneven[rng() % (i + 1)]);
    roundTrip("uneven", uneven, 400, 1000, 1);

    std::vector<uint8_t> out{1};
    const uint8_t px[4]{};
    if (broimage::encode_png_memory(out, nullptr, 1, 1, 4) || broimage::encode_png_memory(out, px, 0, 1, 4) || broimage::encode_png_memory(out, px, 1, 1, 5) || !out.empty()) { std::fprintf(stderr, "FAIL a picture that is none was written\n"); ++g_failed; }
    if (broimage::encode_png_file("/no/such/folder/x.png", px, 1, 1, 4)) { std::fprintf(stderr, "FAIL wrote into a folder that is not there\n"); ++g_failed; }
    if (g_failed) { std::fprintf(stderr, "%d failed\n", g_failed); return 1; }
    std::printf("ok\n");
    return 0;
}
