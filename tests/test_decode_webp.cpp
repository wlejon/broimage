// WebP: each kind of picture against what libwebp's decoder gives for it (a
// hash of its RGBA, frame after frame), by every way in; and files cut short
// or spoiled, which are refused or decoded but never read past.
#include "broimage/codec.h"
#include "broimage/decode.h"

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

struct Hash {
    uint64_t h = 1469598103934665603ull;
    void add(const std::vector<uint8_t>& px) { for (uint8_t b : px) h = (h ^ b) * 1099511628211ull; }
};

int main() {
    struct Case { const char* name; int channels, frames; uint64_t hash; };
    // Hashes of WebPAnimDecoder's output (libwebp 1.6.0).
    const Case cases[] = {
        {"lossy_alpha.webp", 4, 1, 0x89a5bbe9abf1c328ull},   // segments, normal smoothing, alpha
        {"lossy_simple.webp", 3, 1, 0x4977fa5454dab59dull},  // the simple smoothing
        {"lossless.webp", 4, 1, 0xdb4aff9cbf22bd79ull},
        {"palette.webp", 3, 1, 0x4dbd11e98cd74af2ull},
        {"animated.webp", 4, 5, 0xedd2c0fb8bb5df96ull},      // blended, not, cleared, small frames
    };
    for (const Case& c : cases) {
        const std::vector<uint8_t> d = file(c.name);
        CHECK(!d.empty());
        std::string why;
        int w = 0, h = 0, channels = 0;
        CHECK(broimage::probe_dimensions_memory(d.data(), d.size(), &w, &h, &channels));
        CHECK(w == 99 && h == 67 && channels == c.channels);

        const auto frames = broimage::open_frames(d.data(), d.size(), &why);
        CHECK(frames != nullptr);
        if (!frames) continue;
        CHECK(frames->frame_count() == c.frames);
        broimage::AnimationFrame f;
        std::vector<uint8_t> first;
        for (int round = 0; round < 2; ++round) {
            Hash all;
            for (int i = 0; frames->next(f, &why); ++i) {
                if (!i) first = f.rgba;
                all.add(f.rgba);
            }
            CHECK(why.empty());
            CHECK(all.h == c.hash);
            CHECK(frames->rewind());
        }

        broimage::Image img;
        CHECK(broimage::decode_memory(d.data(), d.size(), img, &why));
        CHECK(img.width == 99 && img.height == 67 && img.pixels == first);
        broimage::DecodedFrames some;
        CHECK(broimage::decode_frames(d.data(), d.size(), some, 0, 0, &why));
        CHECK(static_cast<int>(some.frames.size()) == c.frames);

        // Cut anywhere there is no picture; the size is told as soon as it is there.
        for (std::size_t n = 0; n < d.size(); n += 1 + n / 16) {
            const std::vector<uint8_t> cut(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(n));
            CHECK(!broimage::decode_memory(cut.data(), cut.size(), img, &why));
            CHECK(!why.empty());
            if (n >= 64) CHECK(broimage::probe_dimensions_memory(cut.data(), cut.size(), &w, &h, &channels) && w == 99);
        }
        // Spoiled: any answer, if it is one of the picture's size.
        std::mt19937 r(7);
        for (int k = 0; k < 400; ++k) {
            std::vector<uint8_t> bad = d;
            for (unsigned i = 0, n = 1 + r() % 5; i < n; ++i) bad[r() % 2 ? r() % 80 : r() % bad.size()] = static_cast<uint8_t>(r());
            int bw = 0, bh = 0, bc = 0;
            if (!broimage::probe_dimensions_memory(bad.data(), bad.size(), &bw, &bh, &bc) || static_cast<int64_t>(bw) * bh > 1000000) continue;
            if (broimage::decode_memory(bad.data(), bad.size(), img, &why)) CHECK(img.width == bw && img.height == bh && img.pixels.size() == static_cast<std::size_t>(bw) * bh * 4);
        }
    }

    const std::vector<uint8_t> film = file("animated.webp");
    const auto frames = broimage::open_frames(film.data(), film.size());
    CHECK(frames && frames->loop_count() == 7);
    CHECK(frames && frames->delays_ms() == std::vector<int>({100, 50, 60, 0, 70}));

    if (!g_failed) std::printf("decode_webp: all passed\n");
    return g_failed ? 1 : 0;
}
