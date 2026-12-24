// WebP's container: RIFF, the picture's chunks, its alpha and its frames.

#include "decode_webp.h"

#include "parallel.h"

#include <algorithm>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

namespace broimage::detail {
namespace {

constexpr uint32_t kMostInChunk = 0xffffffffu - 8 - 1;
constexpr int kMostFrames = 100000, kMostSide = 16384;

inline uint32_t le24(const uint8_t* p) { return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 | static_cast<uint32_t>(p[2]) << 16; }
inline uint32_t le32(const uint8_t* p) { return le24(p) | static_cast<uint32_t>(p[3]) << 24; }
inline bool tag(const uint8_t* p, const char* t) { return std::memcmp(p, t, 4) == 0; }

// ---- The head --------------------------------------------------------------

struct Head {
    int width = 0, height = 0;
    bool alpha = false, animated = false, lossless = false;
    const uint8_t *alphaData = nullptr, *data = nullptr;  // the picture's to the file's end
    std::size_t alphaSize = 0, size = 0;
};

enum class Read { Ok, Short, Bad };

/// A file, or a picture's chunks alone. `whole`: all of it is here, and what
/// says it is longer is refused.
Read readHead(const uint8_t* d, std::size_t n, bool whole, Head& head) {
    if (!d || n < 12) return Read::Short;
    std::size_t riff = 0;
    if (tag(d, "RIFF")) {
        if (!tag(d + 8, "WEBP")) return Read::Bad;
        const uint32_t size = le32(d + 4);
        if (size < 12 || size > kMostInChunk) return Read::Bad;
        if (whole && size > n - 8) return Read::Short;
        riff = size;
        d += 12;
        n -= 12;
    }
    bool extended = false;
    int canvasWidth = 0, canvasHeight = 0;
    if (n < 8) return Read::Short;
    if (tag(d, "VP8X")) {
        if (le32(d + 4) != 10) return Read::Bad;
        if (n < 18) return Read::Short;
        const uint32_t flags = le32(d + 8);
        canvasWidth = static_cast<int>(le24(d + 12)) + 1;
        canvasHeight = static_cast<int>(le24(d + 15)) + 1;
        if (static_cast<uint64_t>(canvasWidth) * static_cast<uint64_t>(canvasHeight) >= uint64_t{1} << 32 || !riff) return Read::Bad;
        extended = true;
        head.alpha = flags & 0x10;
        head.animated = flags & 2;
        head.width = canvasWidth;
        head.height = canvasHeight;
        d += 18;
        n -= 18;
        if (head.animated) return Read::Ok;
    }
    // With only the start of the file, the canvas is told all the same.
    const Read cut = extended && !whole ? Read::Ok : Read::Short;
    if (n < 4) return cut;
    if (extended || (!riff && tag(d, "ALPH"))) {
        for (std::size_t total = 22;;) {
            if (n < 8) return cut;
            const uint32_t size = le32(d + 4);
            if (size > kMostInChunk) return Read::Bad;
            const uint32_t padded = (8 + size + 1) & ~1u;
            total += padded;
            if (riff && total > riff) return Read::Bad;
            if (tag(d, "VP8 ") || tag(d, "VP8L")) break;
            if (n < padded) return cut;
            if (tag(d, "ALPH")) { head.alphaData = d + 8; head.alphaSize = size; head.alpha = true; }
            d += padded;
            n -= padded;
        }
    }
    if (n < 8) return cut;
    std::size_t chunk = n;
    if (tag(d, "VP8 ") || tag(d, "VP8L")) {
        const uint32_t size = le32(d + 4);
        if ((riff >= 12 && size > riff - 12) || size > kMostInChunk) return Read::Bad;
        if (whole && size > n - 8) return Read::Short;
        head.lossless = d[3] == 'L';
        chunk = size;
        d += 8;
        n -= 8;
    } else {
        head.lossless = n >= 5 && d[0] == 0x2f && !(d[4] >> 5);
    }
    if (n < (head.lossless ? 5u : 10u)) return cut;
    int width = 0, height = 0;
    bool alpha = head.alpha;
    if (head.lossless ? !vp8l_info(d, n, width, height, alpha) : !vp8_info(d, n, chunk, width, height)) return Read::Bad;
    if (extended && (width != canvasWidth || height != canvasHeight)) return Read::Bad;
    head.alpha = alpha || head.alphaData;
    head.width = width;
    head.height = height;
    head.data = d;
    head.size = n;
    return Read::Ok;
}

// ---- One picture -----------------------------------------------------------

/// The plane an ALPH chunk holds.
bool readAlpha(const uint8_t* d, std::size_t n, int width, int height, uint8_t* plane) {
    const std::size_t size = static_cast<std::size_t>(width) * height;
    if (n <= 1) return false;
    const int packing = d[0] & 3, filter = d[0] >> 2 & 3, levels = d[0] >> 4 & 3;
    if (packing > 1 || levels > 1 || d[0] >> 6) return false;
    if (packing) {
        if (!vp8l_decode_green(d + 1, n - 1, width, height, plane)) return false;
    } else {
        if (n - 1 < size) return false;
        std::memcpy(plane, d + 1, size);
    }
    if (!filter) return true;
    for (int y = 0; y < height; ++y, plane += width) {
        const uint8_t* const up = y ? plane - width : nullptr;
        if (!up || filter == 1) {
            uint8_t left = up ? up[0] : 0;
            for (int x = 0; x < width; ++x) plane[x] = left = static_cast<uint8_t>(left + plane[x]);
        } else if (filter == 2) {
            for (int x = 0; x < width; ++x) plane[x] = static_cast<uint8_t>(plane[x] + up[x]);
        } else {
            int left = up[0], corner = up[0];
            for (int x = 0; x < width; ++x) {
                left = static_cast<uint8_t>(plane[x] + std::clamp(left + up[x] - corner, 0, 255));
                corner = up[x];
                plane[x] = static_cast<uint8_t>(left);
            }
        }
    }
    return true;
}

bool readPicture(const Head& head, uint8_t* rgba, std::size_t stride) {
    if (head.lossless) return vp8l_decode(head.data, head.size, rgba, stride);
    if (!head.alphaData) return vp8_decode(head.data, head.size, rgba, stride);
    const std::size_t size = static_cast<std::size_t>(head.width) * head.height;
    const auto plane = std::make_unique_for_overwrite<uint8_t[]>(size);
    bool alpha = false;
    const auto readIt = [&] { alpha = readAlpha(head.alphaData, head.alphaSize, head.width, head.height, plane.get()); };
    std::thread beside;
    if (size >= 65536 && threads_for(2) == 2) {
        try { beside = std::thread(readIt); } catch (const std::system_error&) {}
    }
    const bool colour = vp8_decode(head.data, head.size, rgba, stride);
    if (beside.joinable()) beside.join();
    else if (colour) readIt();
    if (!colour || !alpha) return false;
    const uint8_t* a = plane.get();
    for (int y = 0; y < head.height; ++y, rgba += stride)
        for (int x = 0; x < head.width; ++x) rgba[4 * x + 3] = *a++;
    return true;
}

// ---- Frames ----------------------------------------------------------------

struct Frame {
    int x = 0, y = 0, width = 0, height = 0, delay = 0;
    bool clears = false;   // its place is emptied after it
    bool covers = false;   // it is put down as it is, not over what was there
    bool alpha = false;
    std::size_t at = 0, size = 0;  // its chunks
    bool whole(int w, int h) const { return width == w && height == h; }
};

struct Film {
    int width = 0, height = 0, loops = 1;
    std::vector<Frame> frames;
};

/// The frames of an animated file, none decoded.
bool readFilm(const uint8_t* d, std::size_t size, Film& film) {
    Head head;
    if (size < 30 || readHead(d, size, false, head) != Read::Ok || !head.animated) return false;
    const uint64_t end = uint64_t{le32(d + 4)} + 8;
    if (end < 30 || end > size || (d[20] & ~0x3e)) return false;
    film.width = head.width;
    film.height = head.height;
    bool begun = false;
    for (std::size_t at = 30; at != end;) {
        if (end - at < 8) return false;
        const uint8_t* const c = d + at;
        const uint32_t n = le32(c + 4);
        const std::size_t padded = std::size_t{n} + (n & 1);
        if (n > kMostInChunk || padded > end - at - 8) return false;
        at += 8;
        if (tag(c, "VP8X") || tag(c, "ALPH") || tag(c, "VP8 ") || tag(c, "VP8L")) return false;
        if (tag(c, "ANIM")) {
            if (padded < 6) return false;
            if (!begun) film.loops = c[12] | c[13] << 8;
            begun = true;
            at += padded;
            continue;
        }
        if (!tag(c, "ANMF")) { at += padded; continue; }
        if (!begun || padded < 16) return false;
        Frame f;
        const uint8_t* const p = c + 8;
        f.x = 2 * static_cast<int>(le24(p));
        f.y = 2 * static_cast<int>(le24(p + 3));
        if ((uint64_t{le24(p + 6)} + 1) * (uint64_t{le24(p + 9)} + 1) >= uint64_t{1} << 32) return false;
        f.delay = static_cast<int>(le24(p + 12));
        f.clears = p[15] & 1;
        f.covers = p[15] & 2;
        at += 16;
        const std::size_t inside = at, room = padded - 16;
        // One alpha, one picture; what else is in there is read as the file's own.
        std::size_t alphaAt = 0, pictureAt = 0, pictureEnd = 0;
        while (at != end) {
            if (end - at < 8) return false;
            const uint8_t* const q = d + at;
            const uint32_t m = le32(q + 4);
            const std::size_t mp = std::size_t{m} + (m & 1);
            if (m > kMostInChunk || mp > end - at - 8) return false;
            const bool lossless = tag(q, "VP8L");
            if (tag(q, "ALPH")) {
                if (alphaAt) break;
                alphaAt = at;
            } else if (lossless || tag(q, "VP8 ")) {
                if (lossless && alphaAt) return false;
                if (pictureAt) break;
                Head h;
                if (readHead(q, 8 + mp, false, h) != Read::Ok) return false;
                f.width = h.width;
                f.height = h.height;
                f.alpha = h.alpha;
                pictureAt = at;
                pictureEnd = at + 8 + mp;
            } else {
                break;
            }
            at += 8 + mp;
        }
        if (at - inside > room || end - inside < room) return false;
        if (!alphaAt && !pictureAt) continue;
        if (!pictureAt || alphaAt > pictureAt) return false;
        f.alpha = f.alpha || alphaAt;
        f.at = alphaAt ? alphaAt : pictureAt;
        f.size = pictureEnd - f.at;
        if (f.width > film.width - f.x || f.height > film.height - f.y || film.frames.size() >= static_cast<std::size_t>(kMostFrames)) return false;
        film.frames.push_back(f);
    }
    return !film.frames.empty() && film.width <= kMostSide && film.height <= kMostSide;
}

/// `top` laid over `under`, both straight alpha; as libwebp rounds it.
inline void lay(uint8_t* top, const uint8_t* under) {
    const uint32_t a = top[3];
    if (a == 255) return;
    if (!a) { std::memcpy(top, under, 4); return; }
    const uint32_t b = under[3] * (256 - a) >> 8, all = a + b, scale = (1u << 24) / all;
    for (int c = 0; c < 3; ++c) top[c] = static_cast<uint8_t>((top[c] * a + under[c] * b) * scale >> 24);
    top[3] = static_cast<uint8_t>(all);
}

class Frames final : public FrameDecoder {
public:
    Frames(const uint8_t* data, SharedBytes keep, Film film)
        : data_(data), keep_(std::move(keep)), film_(std::move(film)), canvas_(static_cast<std::size_t>(film_.width) * film_.height * 4) {
        for (const Frame& f : film_.frames) delays_.push_back(f.delay);
    }

    int width() const override { return film_.width; }
    int height() const override { return film_.height; }
    int frame_count() const override { return static_cast<int>(film_.frames.size()); }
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
        const Frame& f = film_.frames[static_cast<std::size_t>(index_)];
        const Frame* const last = index_ ? &film_.frames[static_cast<std::size_t>(index_ - 1)] : nullptr;
        // Nothing under it shows: the canvas starts empty.
        const bool fresh = !last || ((!f.alpha || f.covers) && f.whole(width(), height())) ||
                           (last->clears && (last->whole(width(), height()) || lastFresh_));
        if (fresh) std::fill(canvas_.begin(), canvas_.end(), uint8_t{0});
        const std::size_t stride = static_cast<std::size_t>(width()) * 4;
        out.rgba = canvas_;
        uint8_t* const place = out.rgba.data() + static_cast<std::size_t>(f.y) * stride + static_cast<std::size_t>(f.x) * 4;
        Head head;
        if (failed_ || readHead(data_ + f.at, f.size, true, head) != Read::Ok || !readPicture(head, place, stride)) {
            failed_ = true;
            out.rgba.clear();
            if (error) *error = "a WebP frame could not be decoded";
            return false;
        }
        if (!f.covers && !fresh) {
            for (int y = 0; y < f.height; ++y) {
                // Where the last frame was cleared away there is nothing to lay it over.
                const int row = f.y + y;
                const bool gap = last->clears && row >= last->y && row < last->y + last->height;
                for (int x = 0; x < f.width; ++x) {
                    if (gap && f.x + x >= last->x && f.x + x < last->x + last->width) continue;
                    const std::size_t i = static_cast<std::size_t>(row) * stride + static_cast<std::size_t>(f.x + x) * 4;
                    lay(out.rgba.data() + i, canvas_.data() + i);
                }
            }
        }
        canvas_ = out.rgba;
        if (f.clears)
            for (int y = 0; y < f.height; ++y) std::memset(canvas_.data() + static_cast<std::size_t>(f.y + y) * stride + static_cast<std::size_t>(f.x) * 4, 0, static_cast<std::size_t>(f.width) * 4);
        lastFresh_ = fresh;
        out.delay_ms = f.delay;
        ++index_;
        return true;
    }

private:
    const uint8_t* data_;
    SharedBytes keep_;
    Film film_;
    std::vector<int> delays_;
    std::vector<uint8_t> canvas_;  // as the next frame finds it
    int index_ = 0;
    bool lastFresh_ = false, failed_ = false;
};

} // namespace

bool is_webp(const uint8_t* d, std::size_t n) { return d && n >= 12 && tag(d, "RIFF") && tag(d + 8, "WEBP"); }

bool webp_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    Head head;
    if (!is_webp(d, n) || readHead(d, n, false, head) != Read::Ok) return false;
    width = head.width;
    height = head.height;
    channels = head.alpha ? 4 : 3;
    return true;
}

bool webp_is_animated(const uint8_t* d, std::size_t n) {
    Head head;
    return is_webp(d, n) && readHead(d, n, false, head) == Read::Ok && head.animated;
}

bool webp_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    out = Image{};
    Head head;
    const Read read = is_webp(d, n) ? readHead(d, n, true, head) : Read::Bad;
    if (read == Read::Ok && head.animated) {
        const auto frames = webp_open(d, n, nullptr, why);
        AnimationFrame f;
        if (!frames || !frames->next(f, why)) { out.channels = 0; return false; }
        out.pixels = std::move(f.rgba);
    } else {
        if (read == Read::Ok) out.pixels.resize(static_cast<std::size_t>(head.width) * head.height * 4);
        if (read != Read::Ok || !readPicture(head, out.pixels.data(), static_cast<std::size_t>(head.width) * 4)) {
            out = Image{};
            out.channels = 0;
            if (why) *why = read == Read::Short ? "the WebP is cut short" : "the WebP could not be decoded";
            return false;
        }
    }
    out.width = head.width;
    out.height = head.height;
    out.channels = 4;
    return true;
}

std::unique_ptr<FrameDecoder> webp_open(const uint8_t* d, std::size_t n, SharedBytes keep, std::string* why) {
    Film film;
    if (!is_webp(d, n) || !readFilm(d, n, film)) {
        if (why) *why = "the WebP animation could not be read";
        return nullptr;
    }
    return std::make_unique<Frames>(d, std::move(keep), std::move(film));
}

} // namespace broimage::detail
