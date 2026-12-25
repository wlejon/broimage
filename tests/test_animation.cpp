// Lossless WebP (webp.h) and animations, written and read back (animation.h, codec.h).

#include "broimage/animation.h"
#include "broimage/codec.h"
#include "broimage/decode.h"
#include "broimage/webp.h"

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

uint32_t g_seed = 1;
uint32_t roll() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed >> 8;
}

/// `colours` flat ones in patches; or 0: slopes with a little noise.
Bytes picture(int w, int h, uint32_t colours, bool alpha) {
    Bytes px;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (colours) {
                const uint32_t k = roll() % 8 ? uint32_t(x / 5 + y / 3) % colours : roll() % colours;
                for (const uint32_t v : {k * 37, k * 91, k * 17}) px.push_back(uint8_t(v));
                px.push_back(uint8_t(alpha ? 255 - k : 255));
            } else {
                for (const int v : {x * 2 + y, x + y * 2, 200 - x}) px.push_back(uint8_t(v + int(roll() % 4)));
                px.push_back(uint8_t(alpha ? x * 3 : 255));
            }
        }
    return px;
}

void round_trip(int w, int h, uint32_t colours, bool alpha) {
    const Bytes px = picture(w, h, colours, alpha);
    Bytes file;
    Image back;
    CHECK(encode_webp_memory(file, px.data(), w, h, 4));
    const bool same = decode_memory(file.data(), file.size(), back) && back.width == w && back.height == h && back.pixels == px;
    if (!same) std::fprintf(stderr, "WebP %d x %d of %u colours\n", w, h, colours);
    CHECK(same);
}

Animation film() {
    Animation a;
    a.width = 41;
    a.height = 23;
    const Bytes first = picture(a.width, a.height, 0, true);
    for (int i = 0; i < 4; ++i) {
        AnimationFrame f;
        f.rgba = i ? a.frames.back().rgba : first;
        f.delay_ms = 40 + i;
        if (i == 1 || i == 3)  // a patch at odd places, clear in one
            for (std::size_t y = 5; y < 12; ++y)
                for (std::size_t x = 7; x < 20; ++x) {
                    uint8_t* p = &f.rgba[(y * 41 + x) * 4];
                    p[0] = uint8_t(x * 9);
                    p[3] = uint8_t(i == 1 ? 0 : 130);
                }
        a.frames.push_back(std::move(f));  // the third is as the second
    }
    return a;
}

void plays_back(const Bytes& file, const Animation& a, int loops) {
    CHECK(is_animated(file.data(), file.size()));
    const auto frames = open_frames(file.data(), file.size());
    CHECK(frames && frames->frame_count() == 4 && frames->loop_count() == loops && frames->width() == 41 && frames->height() == 23);
    if (!frames) return;
    for (int round = 0; round < 2; ++round, frames->rewind()) {
        AnimationFrame f;
        for (const AnimationFrame& want : a.frames) CHECK(frames->next(f) && f.delay_ms == want.delay_ms && f.rgba == want.rgba);
        CHECK(!frames->next(f));
    }
    Animation all;
    CHECK(decode_memory_bounded(file.data(), file.size(), {}, all) && all.frames.size() == 4 && all.frames[3].rgba == a.frames[3].rgba);
    CHECK(!decode_memory_bounded(file.data(), file.size(), {40, 40, 0}, all));
    Image still;
    CHECK(decode_memory(file.data(), file.size(), still) && still.pixels == a.frames[0].rgba);
    for (std::size_t n = 0; n < file.size(); n += 11) decode_memory_bounded(file.data(), n, {1024, 1024, 1 << 24}, all);
    for (std::size_t i = 0; i < file.size(); i += 5) {
        Bytes bad = file;
        bad[i] ^= 0x41;
        decode_memory_bounded(bad.data(), bad.size(), {1024, 1024, 1 << 24}, all);
    }
}

} // namespace

int main() {
    for (const uint32_t colours : {1u, 2u, 3u, 4u, 16u, 17u, 200u, 0u})
        for (const bool alpha : {false, true}) {
            round_trip(1, 1, colours, alpha);
            round_trip(67, 45, colours, alpha);
            round_trip(300, 7, colours, alpha);
        }
    Bytes file;
    // One colour all over is next to nothing.
    const Bytes flat(256 * 256 * 3, 77);
    CHECK(encode_webp_memory(file, flat.data(), 256, 256, 3) && file.size() < 200);
    CHECK(!encode_webp_memory(file, flat.data(), 128, 128, 2) && file.empty());

    const Animation a = film();
    CHECK(encode_webp_animation_memory(file, a, 3));
    plays_back(file, a, 3);
    CHECK(encode_apng_memory(file, a));
    plays_back(file, a, 0);
    CHECK(!encode_apng_memory(file, Animation{}) && file.empty());

    if (g_failed) return 1;
    std::printf("ok\n");
    return 0;
}
