// What a file says of its colours, by its format, and that applied.

#include "colour_find.h"

#include "decode_heif.h"
#include "decode_jpeg.h"
#include "decode_jxl.h"
#include "decode_psd.h"
#include "decode_tiff.h"
#include "decode_webp.h"
#include "dng.h"
#include "heif_parse.h"
#include "jpeg_format.h"
#include "tiff_ifd.h"

#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace broimage::detail {

namespace {

constexpr std::size_t kMostProfile = std::size_t(1) << 24;

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
uint32_t le32(const uint8_t* p) { return uint32_t(p[3]) << 24 | uint32_t(p[2]) << 16 | uint32_t(p[1]) << 8 | p[0]; }

/// APP2 pieces, each with its number and how many there are.
void of_jpeg(const uint8_t* d, std::size_t n, Colour& out) {
    std::vector<std::pair<const uint8_t*, std::size_t>> parts;
    std::size_t at = 2, total = 0;
    while (at < n) {
        const int marker = jpeg::nextMarker(d, n, at);
        if (marker == 0xD9 || marker == 0xDA || n - at < 2) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
        const std::size_t size = std::size_t(d[at]) << 8 | d[at + 1];
        if (size < 2 || size > n - at) break;
        if (marker == 0xE2 && size >= 16 && !std::memcmp(d + at + 2, "ICC_PROFILE", 12)) {
            const std::size_t number = d[at + 14], count = d[at + 15];
            if (!number || number > count || (!parts.empty() && parts.size() != count)) return;
            parts.resize(count);
            if (!parts[number - 1].first) total += size - 16;
            parts[number - 1] = {d + at + 16, size - 16};
        }
        at += size;
    }
    if (parts.empty() || total > kMostProfile) return;
    for (const auto& p : parts) if (!p.first) return;
    for (const auto& p : parts) out.icc.insert(out.icc.end(), p.first, p.first + p.second);
}

/// Inflated, of a size not told.
std::vector<uint8_t> inflated(const uint8_t* d, std::size_t n) {
    if (n > kMostProfile) return {};
    for (const std::size_t room : {std::size_t(1) << 16, std::size_t(1) << 19, std::size_t(1) << 22}) {
        std::vector<uint8_t> out(room);
        const int got = stbi_zlib_decode_buffer(reinterpret_cast<char*>(out.data()), int(room), reinterpret_cast<const char*>(d), int(n));
        if (got > 0) {
            out.resize(std::size_t(got));
            return out;
        }
    }
    return {};
}

void of_png(const uint8_t* d, std::size_t n, Colour& out) {
    const uint8_t *profile = nullptr, *gamma = nullptr, *points = nullptr, *numbers = nullptr;
    std::size_t profile_size = 0;
    bool srgb = false, gray = false;
    for (std::size_t at = 8; at <= n && n - at >= 12;) {
        const std::size_t size = be32(d + at);
        if (size > n - at - 12) break;
        const uint8_t *kind = d + at + 4, *body = d + at + 8;
        const auto is = [&](const char* k, std::size_t least) { return !std::memcmp(kind, k, 4) && size >= least; };
        if (is("IDAT", 0) || is("IEND", 0)) break;
        if (is("IHDR", 13)) gray = !(body[9] & 2);
        else if (is("cICP", 4)) numbers = body;
        else if (is("sRGB", 1)) srgb = true;
        else if (is("gAMA", 4)) gamma = body;
        else if (is("cHRM", 32)) points = body;
        else if (is("iCCP", 3)) {
            profile = body;
            profile_size = size;
        }
        at += size + 12;
    }
    if (numbers && !gray && out.primaries(numbers[0]) && !numbers[2]) {
        out.transfer = numbers[1];
        out.coded = numbers[0] != 1 || (numbers[1] != 1 && numbers[1] != 13);
        return;
    }
    out = Colour{};
    if (profile) {
        const auto* end = static_cast<const uint8_t*>(std::memchr(profile, 0, std::min<std::size_t>(profile_size, 80)));
        if (end && end + 2 < profile + profile_size && !end[1]) out.icc = inflated(end + 2, std::size_t(profile + profile_size - end - 2));
        if (!out.icc.empty()) return;
    }
    // A power alone is in many files that do not mean it (a depth map's, say): with the primaries only.
    if (srgb || gray || !gamma || !points) return;
    static constexpr std::size_t kOrder[8] = {6, 7, 0, 1, 2, 3, 4, 5};  // the white first
    for (std::size_t i = 0; i < 8; ++i) out.xy[kOrder[i]] = be32(points + i * 4) * 1e-5;
    for (std::size_t i = 1; i < 8; i += 2)
        if (out.xy[i] < 0.001 || out.xy[i] > 1) {
            out = Colour{};
            return;
        }
    out.gamma = be32(gamma) * 1e-5;
    const bool usual = std::fabs(out.gamma - 0.45455) < 0.001;
    if (usual) out.transfer = 13;
    else out.transfer = 0;
    bool same = usual;
    const Colour plain;
    for (std::size_t i = 0; i < 8; ++i) same = same && std::fabs(out.xy[i] - plain.xy[i]) < 0.001;
    out.coded = !same && out.gamma > 0.05 && out.gamma < 20;
}

void of_webp(const uint8_t* d, std::size_t n, Colour& out) {
    if (n < 30 || std::memcmp(d + 12, "VP8X", 4) || !(d[20] & 0x20)) return;
    for (std::size_t at = 30; n - at >= 8;) {
        const std::size_t size = le32(d + at + 4);
        if (size > n - at - 8) return;
        if (!std::memcmp(d + at, "ICCP", 4)) {
            if (size <= kMostProfile) out.icc.assign(d + at + 8, d + at + 8 + size);
            return;
        }
        at += 8 + std::min(size + (size & 1), n - at - 8);
    }
}

void of_tiff(const uint8_t* d, std::size_t n, Colour& out) {
    TiffReader r;
    std::vector<TiffEntry> entries;
    if (!r.open(d, n) || !r.read_ifd(r.first_ifd(), entries, static_cast<uint64_t*>(nullptr))) return;
    if (tiff_find(entries, 50706) && dng_sniff(d, n)) return;  // the profile is its preview's
    const TiffEntry* e = tiff_find(entries, 34675);
    if (!e || e->count > kMostProfile || e->at > n || e->count > n - e->at || (e->type != kTiffUndefined && e->type != kTiffByte)) return;
    out.icc.assign(d + e->at, d + e->at + e->count);
}

/// Its image resources, after the head and what a mode of its own tells.
void of_psd(const uint8_t* d, std::size_t n, Colour& out) {
    if (n < 34) return;
    std::size_t at = 26;
    const std::size_t mode = be32(d + at);
    if (mode > n - at - 8) return;
    at += 4 + mode;
    const std::size_t all = be32(d + at);
    at += 4;
    if (all > n - at) return;
    for (const std::size_t end = at + all; end - at >= 12;) {
        if (std::memcmp(d + at, "8BIM", 4)) return;
        const uint32_t id = uint32_t(d[at + 4]) << 8 | d[at + 5];
        const std::size_t name = (std::size_t(d[at + 6]) + 2) & ~std::size_t(1);
        if (name + 10 > end - at) return;
        at += 6 + name;
        const std::size_t size = be32(d + at);
        at += 4;
        if (size > end - at) return;
        if (id == 1039) {
            if (size <= kMostProfile) out.icc.assign(d + at, d + at + size);
            return;
        }
        at += std::min(size + (size & 1), end - at);
    }
}

bool of_inks(const Colour& c) { return c.icc.size() >= 20 && !std::memcmp(&c.icc[16], "CMYK", 4); }

/// Where the pixels are not in `space` already.
bool way(const uint8_t* data, std::size_t size, ColorSpace space, ColourTransform& t) {
    const Colour from = find_colour(data, size);
    if (from.plain() && space == ColorSpace::Srgb) return false;
    if (of_inks(from) || !t.make(from, space)) {  // its pixels are taken for sRGB
        if (space == ColorSpace::Srgb || !t.make(Colour{}, space)) return false;
    }
    return !t.same();
}

template <class Img>
void convert(const uint8_t* data, std::size_t size, ColorSpace space, Img& img) {
    if (img.empty() || img.channels != 4) return;
    if (space != ColorSpace::Srgb) {
        // What sRGB cuts off, a JPEG XL's floats still have.
        Colour c;
        bool wide = false;
        ImageF32 light;
        if (jxl_colour(data, size, c, wide) && wide && jxl_decode_f32(data, size, light, nullptr) && light.pixels.size() == img.pixels.size()) {
            ColourTransform t;
            if (t.make(Colour{}, space)) {
                t.linear(light.pixels.data(), std::size_t(light.width), std::size_t(light.height));
                encode_colour(light.pixels.data(), img.pixels.data(), std::size_t(img.width), std::size_t(img.height), space);
                return;
            }
        }
    }
    ColourTransform t;
    if (way(data, size, space, t)) t.run(img.pixels.data(), std::size_t(img.width), std::size_t(img.height));
}

class ColouredFrames final : public FrameDecoder {
public:
    ColouredFrames(std::unique_ptr<FrameDecoder> from, ColourTransform t) : from_(std::move(from)), t_(std::move(t)) {}
    int width() const override { return from_->width(); }
    int height() const override { return from_->height(); }
    int frame_count() const override { return from_->frame_count(); }
    int loop_count() const override { return from_->loop_count(); }
    const std::vector<int>& delays_ms() const override { return from_->delays_ms(); }
    int index() const override { return from_->index(); }
    bool rewind() override { return from_->rewind(); }
    bool next(AnimationFrame& out, std::string* error) override {
        if (!from_->next(out, error)) return false;
        t_.run(out.rgba.data(), std::size_t(width()), std::size_t(height()));
        return true;
    }

private:
    std::unique_ptr<FrameDecoder> from_;
    ColourTransform t_;
};

} // namespace

Colour find_colour(const uint8_t* d, std::size_t n) {
    Colour out;
    bool wide = false;
    if (!d || n < 12) return out;
    if (is_jpeg(d, n)) of_jpeg(d, n, out);
    else if (!std::memcmp(d, "\x89PNG\r\n\x1a\n", 8)) of_png(d, n, out);
    else if (is_webp(d, n)) of_webp(d, n, out);
    else if (jxl_sniff(d, n)) jxl_colour(d, n, out, wide);
    else if (heif_sniff(d, n)) out = heif_colour(d, n);
    else if (psd_sniff(d, n)) of_psd(d, n, out);
    else if (is_tiff(d, n)) of_tiff(d, n, out);
    return out;
}

void to_space(const uint8_t* data, std::size_t size, ColorSpace space, Image& img) { convert(data, size, space, img); }
void to_space(const uint8_t* data, std::size_t size, ColorSpace space, ImageU16& img) { convert(data, size, space, img); }

std::unique_ptr<FrameDecoder> in_srgb(std::unique_ptr<FrameDecoder> frames, const uint8_t* data, std::size_t size) {
    ColourTransform t;
    if (!frames || !way(data, size, ColorSpace::Srgb, t)) return frames;
    return std::make_unique<ColouredFrames>(std::move(frames), std::move(t));
}

bool jpeg_in_space(const uint8_t* data, std::size_t size, int scale, ColorSpace space, Image& out, std::string* why) {
    const Colour from = find_colour(data, size);
    int w = 0, h = 0, channels = 0;
    if (of_inks(from) && jpeg_probe(data, size, w, h, channels) && channels == 4) {
        ColourTransform t;
        Image inks;
        if (t.make(from, space) && jpeg_decode_as(data, size, scale, true, inks, nullptr)) {
            t.inks(inks.pixels.data(), inks.pixels.data(), std::size_t(inks.width), std::size_t(inks.height));
            out = std::move(inks);
            return true;
        }
    }
    if (!jpeg_decode(data, size, scale, out, why)) return false;
    to_space(data, size, space, out);
    return true;
}

} // namespace broimage::detail
