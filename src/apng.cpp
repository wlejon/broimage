// Animated PNG, read (apng.h). Each frame's data is put back into a PNG of its
// own, and that decoded as any other.

#include "apng.h"

#include <stb_image.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace broimage::detail {

namespace {

constexpr std::size_t kMostFrames = 100000;
constexpr uint64_t kMostPixels = uint64_t(1) << 28;

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint32_t be16(const uint8_t* p) { return uint32_t(p[0]) << 8 | p[1]; }

struct Frame {
    uint32_t x = 0, y = 0, width = 0, height = 0;
    int delay = 0;
    uint8_t after = 0;   // 0 left as it is, 1 emptied, 2 put back as before it
    bool over = false;   // laid over what is there, not in its stead
    std::vector<std::pair<std::size_t, std::size_t>> parts;  // of its deflated data: where, and how much
};

struct Film {
    uint32_t width = 0, height = 0;
    int loops = 0;
    std::vector<uint8_t> head;  // signature, IHDR, and the palette and transparency
    std::vector<Frame> frames;
};

bool is_png(const uint8_t* d, std::size_t n) { return d && n >= 8 && !std::memcmp(d, "\x89PNG\r\n\x1a\n", 8); }

/// Calls each(kind, body, size) until it says false, or the data ends.
template <class Each>
void chunks(const uint8_t* d, std::size_t n, Each each) {
    for (std::size_t at = 8; n - at >= 12;) {
        const std::size_t size = be32(d + at);
        if (size > n - at - 12 || !each(d + at + 4, d + at + 8, size)) return;
        at += size + 12;
    }
}

bool read_film(const uint8_t* d, std::size_t n, Film& film) {
    bool animated = false, pictured = false;
    chunks(d, n, [&](const uint8_t* kind, const uint8_t* body, std::size_t size) {
        const auto is = [&](const char* k) { return !std::memcmp(kind, k, 4); };
        if (film.head.empty()) {
            if (!is("IHDR") || size != 13) {
                return false;
            }
            film.width = be32(body);
            film.height = be32(body + 4);
            film.head.assign(d, body + size + 4);
        } else if (is("acTL")) {
            if (size != 8 || pictured) return true;
            animated = true;
            film.loops = int(std::min<uint32_t>(be32(body + 4), uint32_t(std::numeric_limits<int>::max())));
        } else if ((is("PLTE") || is("tRNS")) && !pictured) {
            film.head.insert(film.head.end(), kind - 4, body + size + 4);
        } else if (is("fcTL")) {
            Frame f;
            if (size != 26 || film.frames.size() >= kMostFrames) {
                return false;
            }
            f.width = be32(body + 4);
            f.height = be32(body + 8);
            f.x = be32(body + 12);
            f.y = be32(body + 16);
            const uint32_t parts = be16(body + 22) ? be16(body + 22) : 100;
            f.delay = int((be16(body + 20) * 1000 + parts / 2) / parts);
            f.after = body[24];
            f.over = body[25] == 1;
            if (!f.width || !f.height || f.width > film.width || f.height > film.height || f.x > film.width - f.width ||
                f.y > film.height - f.height || f.after > 2 || body[25] > 1) {
                return false;
            }
            film.frames.push_back(std::move(f));
        } else if (is("IDAT")) {
            pictured = true;  // of no frame where none has begun
            if (film.frames.size() == 1) film.frames[0].parts.emplace_back(std::size_t(body - d), size);
        } else if (is("fdAT")) {
            if (size < 4 || film.frames.empty() || !pictured) {
                return false;
            }
            film.frames.back().parts.emplace_back(std::size_t(body - d) + 4, size - 4);
        }
        return !is("IEND");
    });
    // One that is cut short plays as far as it goes; so does one broken after its first frame.
    while (!film.frames.empty() && film.frames.back().parts.empty()) film.frames.pop_back();
    return animated && !film.frames.empty() && film.width && film.height && uint64_t(film.width) * film.height <= kMostPixels;
}

/// `top` over `under`, both straight alpha.
void lay(const uint8_t* top, uint8_t* under) {
    const uint32_t a = top[3];
    if (a == 255 || !under[3]) {
        if (a) std::memcpy(under, top, 4);
        return;
    }
    if (!a) return;
    const uint32_t u = a * 255, v = (255 - a) * under[3], all = u + v;
    for (int c = 0; c < 3; ++c) under[c] = uint8_t((top[c] * u + under[c] * v + all / 2) / all);
    under[3] = uint8_t((all + 127) / 255);
}

class Frames final : public FrameDecoder {
public:
    Frames(const uint8_t* data, SharedBytes keep, Film film) : data_(data), keep_(std::move(keep)), film_(std::move(film)) {
        for (const Frame& f : film_.frames) delays_.push_back(f.delay);
    }
    int width() const override { return int(film_.width); }
    int height() const override { return int(film_.height); }
    int frame_count() const override { return int(film_.frames.size()); }
    int loop_count() const override { return film_.loops; }
    const std::vector<int>& delays_ms() const override { return delays_; }
    int index() const override { return index_; }
    bool rewind() override {
        index_ = 0;
        failed_ = false;
        return true;
    }

    bool next(AnimationFrame& out, std::string* error) override {
        if (error) error->clear();
        if (index_ >= frame_count()) return false;
        const Frame& f = film_.frames[std::size_t(index_)];
        try {
            if (!failed_ && compose(f, out)) {
                ++index_;
                return true;
            }
        } catch (const std::bad_alloc&) {}
        failed_ = true;
        out.rgba.clear();
        if (error) *error = "a frame of the animated PNG could not be decoded";
        return false;
    }

private:
    bool compose(const Frame& f, AnimationFrame& out) {
        std::vector<uint8_t> png = film_.head;
        put32(png.data() + 16, f.width);
        put32(png.data() + 20, f.height);
        std::size_t size = 0;
        for (const auto& p : f.parts) size += p.second;
        if (size > std::size_t(std::numeric_limits<int>::max()) - png.size() - 24) return false;
        chunk(png, uint32_t(size), "IDAT");
        for (const auto& p : f.parts) png.insert(png.end(), data_ + p.first, data_ + p.first + p.second);
        png.resize(png.size() + 4);  // the sum, which is not looked at
        chunk(png, 0, "IEND");
        png.resize(png.size() + 4);
        int w = 0, h = 0, channels = 0;
        const std::unique_ptr<stbi_uc, void (*)(void*)> px(stbi_load_from_memory(png.data(), int(png.size()), &w, &h, &channels, 4), stbi_image_free);
        if (!px || uint32_t(w) != f.width || uint32_t(h) != f.height) return false;

        const std::size_t stride = std::size_t(film_.width) * 4, row = std::size_t(f.width) * 4;
        if (!index_) canvas_.assign(stride * film_.height, 0);
        out.rgba = canvas_;
        for (std::size_t y = 0; y < f.height; ++y) {
            const uint8_t* from = px.get() + y * row;
            uint8_t* to = out.rgba.data() + (f.y + y) * stride + std::size_t(f.x) * 4;
            if (!f.over) std::memcpy(to, from, row);
            else for (std::size_t x = 0; x < row; x += 4) lay(from + x, to + x);
        }
        out.delay_ms = f.delay;
        const uint8_t after = f.after == 2 && !index_ ? uint8_t(1) : f.after;
        if (after == 0) canvas_ = out.rgba;
        if (after == 1) {
            canvas_ = out.rgba;
            for (std::size_t y = 0; y < f.height; ++y) std::memset(canvas_.data() + (f.y + y) * stride + std::size_t(f.x) * 4, 0, row);
        }
        return true;
    }

    static void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (24 - 8 * i)); }
    static void chunk(std::vector<uint8_t>& out, uint32_t size, const char* kind) {
        out.resize(out.size() + 4);
        put32(out.data() + out.size() - 4, size);
        out.insert(out.end(), kind, kind + 4);
    }

    const uint8_t* data_;
    SharedBytes keep_;
    Film film_;
    std::vector<int> delays_;
    std::vector<uint8_t> canvas_;  // as the next frame finds it
    int index_ = 0;
    bool failed_ = false;
};

} // namespace

bool apng_is_animated(const uint8_t* d, std::size_t n) {
    bool found = false;
    if (!is_png(d, n)) return false;
    chunks(d, n, [&](const uint8_t* kind, const uint8_t*, std::size_t size) {
        found = !std::memcmp(kind, "acTL", 4) && size == 8;
        return !found && std::memcmp(kind, "IDAT", 4) != 0;
    });
    return found;
}

std::unique_ptr<FrameDecoder> apng_open(const uint8_t* d, std::size_t n, SharedBytes keep, std::string* why) {
    Film film;
    if (!is_png(d, n) || !read_film(d, n, film)) {
        if (why) *why = "the animated PNG could not be read";
        return nullptr;
    }
    return std::make_unique<Frames>(d, std::move(keep), std::move(film));
}

} // namespace broimage::detail
