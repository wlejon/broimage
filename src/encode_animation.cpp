// Animations, written (animation.h).

#include "broimage/animation.h"

#include "broimage/encode.h"
#include "encode_webp.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>

namespace broimage {

namespace {

struct Box { std::size_t x = 0, y = 0, w = 0, h = 0; };

bool fits(const Animation& a) {
    if (a.width < 1 || a.height < 1 || a.frames.empty() || uint64_t(a.width) * uint64_t(a.height) > uint64_t(1) << 28) return false;
    const std::size_t bytes = std::size_t(a.width) * std::size_t(a.height) * 4;
    return std::all_of(a.frames.begin(), a.frames.end(), [&](const AnimationFrame& f) { return f.rgba.size() == bytes; });
}

bool opaque(const Animation& a) {
    for (const AnimationFrame& f : a.frames)
        for (std::size_t i = 3; i < f.rgba.size(); i += 4) if (f.rgba[i] != 255) return false;
    return true;
}

/// What of a frame is not as in the one before; its corner where nothing is.
Box changed(const Animation& a, std::size_t frame) {
    const std::size_t w = std::size_t(a.width), h = std::size_t(a.height);
    if (!frame) return {0, 0, w, h};
    const uint8_t *now = a.frames[frame].rgba.data(), *then = a.frames[frame - 1].rgba.data();
    std::size_t left = w, right = 0, top = h, bottom = 0;
    for (std::size_t y = 0; y < h; ++y) {
        const uint8_t *p = now + y * w * 4, *q = then + y * w * 4;
        if (!std::memcmp(p, q, w * 4)) continue;
        top = std::min(top, y);
        bottom = y + 1;
        std::size_t x = 0, end = w;
        while (!std::memcmp(p + x * 4, q + x * 4, 4)) ++x;
        while (!std::memcmp(p + end * 4 - 4, q + end * 4 - 4, 4)) --end;
        left = std::min(left, x);
        right = std::max(right, end);
    }
    return bottom ? Box{left, top, right - left, bottom - top} : Box{0, 0, 1, 1};
}

// ---- PNG --------------------------------------------------------------------

void be(std::vector<uint8_t>& out, uint32_t v, int bytes) { for (int i = bytes - 1; i >= 0; --i) out.push_back(uint8_t(v >> (8 * i))); }

/// The length and the sum of a chunk begun at `at` with four bytes for its length, and its kind.
void close(std::vector<uint8_t>& out, std::size_t at) {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    const uint32_t size = uint32_t(out.size() - at - 8);
    for (std::size_t i = 0; i < 4; ++i) out[at + i] = uint8_t(size >> (24 - 8 * i));
    uint32_t sum = ~0u;
    for (std::size_t i = at + 4; i < out.size(); ++i) sum = table[(sum ^ out[i]) & 255] ^ (sum >> 8);
    be(out, ~sum, 4);
}
std::size_t begin(std::vector<uint8_t>& out, const char* kind) {
    const std::size_t at = out.size();
    be(out, 0, 4);
    out.insert(out.end(), kind, kind + 4);
    return at;
}

} // namespace

bool encode_apng_memory(std::vector<uint8_t>& out, const Animation& a, int loops) {
    out.clear();
    if (!fits(a)) return false;
    const std::size_t channels = opaque(a) ? 3 : 4, line = std::size_t(a.width) * 4;
    uint32_t number = 0;  // of the chunks that are an animation's
    for (std::size_t i = 0; i < a.frames.size(); ++i) {
        const Box b = changed(a, i);
        std::vector<uint8_t> px, png;
        px.reserve(b.w * b.h * channels);
        for (std::size_t y = 0; y < b.h; ++y) {
            const uint8_t* p = &a.frames[i].rgba[(b.y + y) * line + b.x * 4];
            for (std::size_t x = 0; x < b.w; ++x, p += 4) px.insert(px.end(), p, p + channels);
        }
        if (!encode_png_memory(png, px.data(), int(b.w), int(b.h), int(channels))) {
            out.clear();
            return false;
        }
        if (!i) {
            out.assign(png.begin(), png.begin() + 33);  // the signature and the head
            const std::size_t at = begin(out, "acTL");
            be(out, uint32_t(a.frames.size()), 4);
            be(out, uint32_t(std::max(0, loops)), 4);
            close(out, at);
        }
        std::size_t at = begin(out, "fcTL");
        be(out, number++, 4);
        for (const std::size_t v : {b.w, b.h, b.x, b.y}) be(out, uint32_t(v), 4);
        const uint32_t delay = uint32_t(std::max(0, a.frames[i].delay_ms));
        const bool longer = delay > 65535;  // in whole seconds then
        be(out, longer ? std::min((delay + 500) / 1000, 65535u) : delay, 2);
        be(out, longer ? 1 : 1000, 2);
        be(out, 0, 2);  // left as it is after, and put in the place of what was there
        close(out, at);
        for (std::size_t from = 33; from + 12 <= png.size();) {
            const std::size_t size = std::size_t(png[from]) << 24 | std::size_t(png[from + 1]) << 16 | std::size_t(png[from + 2]) << 8 | png[from + 3];
            if (!std::memcmp(&png[from + 4], "IDAT", 4)) {
                at = begin(out, i ? "fdAT" : "IDAT");
                if (i) be(out, number++, 4);
                out.insert(out.end(), png.begin() + std::ptrdiff_t(from + 8), png.begin() + std::ptrdiff_t(from + 8 + size));
                close(out, at);
            }
            from += size + 12;
        }
    }
    close(out, begin(out, "IEND"));
    return true;
}

// ---- WebP -------------------------------------------------------------------

bool encode_webp_animation_memory(std::vector<uint8_t>& out, const Animation& a, int loops) {
    out.clear();
    if (!fits(a) || a.width > 16383 || a.height > 16383) return false;
    const auto le = [&](uint32_t v, int bytes) { for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    const auto kind = [&](const char* k) { out.insert(out.end(), k, k + 4); };
    kind("RIFF");
    le(0, 4);
    kind("WEBP");
    kind("VP8X");
    le(10, 4);
    le(opaque(a) ? 2 : 0x12, 4);  // animated, and whether it has alpha
    le(uint32_t(a.width - 1), 3);
    le(uint32_t(a.height - 1), 3);
    kind("ANIM");
    le(6, 4);
    le(0, 4);
    le(uint32_t(std::clamp(loops, 0, 65535)), 2);
    const std::size_t line = std::size_t(a.width) * 4;
    for (std::size_t i = 0; i < a.frames.size(); ++i) {
        Box b = changed(a, i);
        b.w += b.x & 1;  // it can begin at even places only
        b.h += b.y & 1;
        b.x &= ~std::size_t(1);
        b.y &= ~std::size_t(1);
        std::vector<uint32_t> px;
        px.reserve(b.w * b.h);
        for (std::size_t y = 0; y < b.h; ++y) {
            const uint8_t* p = &a.frames[i].rgba[(b.y + y) * line + b.x * 4];
            for (std::size_t x = 0; x < b.w; ++x, p += 4) px.push_back(uint32_t(p[3]) << 24 | uint32_t(p[0]) << 16 | uint32_t(p[1]) << 8 | p[2]);
        }
        const std::vector<uint8_t> body = detail::vp8l_encoded(std::move(px), int(b.w), int(b.h));
        const uint32_t padded = uint32_t(body.size() + (body.size() & 1));
        kind("ANMF");
        le(16 + 8 + padded, 4);
        le(uint32_t(b.x / 2), 3);
        le(uint32_t(b.y / 2), 3);
        le(uint32_t(b.w - 1), 3);
        le(uint32_t(b.h - 1), 3);
        le(uint32_t(std::clamp(a.frames[i].delay_ms, 0, 0xffffff)), 3);
        out.push_back(2);  // in the place of what was there, and left after
        kind("VP8L");
        le(uint32_t(body.size()), 4);
        out.insert(out.end(), body.begin(), body.end());
        if (body.size() & 1) out.push_back(0);
        if (out.size() > 0xfffffff0u) {
            out.clear();
            return false;
        }
    }
    const uint32_t size = uint32_t(out.size() - 8);
    for (std::size_t i = 0; i < 4; ++i) out[4 + i] = uint8_t(size >> (8 * i));
    return true;
}

} // namespace broimage
