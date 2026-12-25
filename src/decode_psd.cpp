// Photoshop files, read (psd.h).

#include "broimage/psd.h"

#include "decode_psd.h"
#include "tiff_codecs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace broimage {

namespace {

struct Broken { const char* why; };
void need(bool ok, const char* why) { if (!ok) throw Broken{why}; }
constexpr char kShort[] = "PSD: the data ends too soon";

class In {  // high byte first
public:
    In(const uint8_t* d, std::size_t n) : d_(d), n_(n) {}
    const uint8_t* take(uint64_t n) {
        need(n <= left(), kShort);
        const uint8_t* p = d_ + at_;
        at_ += std::size_t(n);
        return p;
    }
    In part(uint64_t n) { return In(take(n), std::size_t(n)); }
    uint64_t number(int bytes) {
        const uint8_t* p = take(uint64_t(bytes));
        uint64_t v = 0;
        for (int i = 0; i < bytes; ++i) v = v << 8 | p[i];
        return v;
    }
    uint32_t u8() { return uint32_t(number(1)); }
    uint32_t u16() { return uint32_t(number(2)); }
    uint32_t u32() { return uint32_t(number(4)); }
    int32_t i32() { return int32_t(u32()); }
    std::size_t left() const { return n_ - at_; }
    const uint8_t* here() const { return d_ + at_; }

private:
    const uint8_t* d_;
    std::size_t n_, at_ = 0;
};

enum Mode : uint32_t { Bitmap = 0, Gray = 1, Indexed = 2, Rgb = 3, Cmyk = 4, Multichannel = 7, Duotone = 8, Lab = 9 };

struct Header {
    bool large = false;  // a PSB
    uint32_t channels = 0, w = 0, h = 0, depth = 8, mode = Rgb;
    std::size_t colours() const { return mode == Rgb || mode == Lab ? 3 : mode == Cmyk ? 4 : 1; }
    std::size_t row(uint32_t width) const { return depth == 1 ? (std::size_t(width) + 7) / 8 : std::size_t(width) * (depth / 8); }
};

Header read_header(In& in) {
    Header h;
    need(in.u32() == 0x38425053, "not a PSD");
    const uint32_t version = in.u16();
    need(version == 1 || version == 2, "PSD: an unknown version");
    h.large = version == 2;
    in.take(6);
    h.channels = in.u16();
    h.h = in.u32();
    h.w = in.u32();
    h.depth = in.u16();
    h.mode = in.u16();
    need(h.channels >= 1 && h.channels <= 56, "PSD: a broken header");
    need(h.w && h.h && h.w <= 300000 && h.h <= 300000 && uint64_t(h.w) * h.h <= uint64_t(1) << 28, "PSD: larger than is read");
    need(h.depth == 1 || h.depth == 8 || h.depth == 16 || h.depth == 32, "PSD: an unknown depth");
    need(h.mode <= 4 || h.mode == Multichannel || h.mode == Duotone || h.mode == Lab, "PSD: an unknown colour mode");
    need((h.depth == 1) == (h.mode == Bitmap) && (h.mode != Indexed || h.depth == 8), "PSD: a depth its colours do not have");
    return h;
}

/// Rows of samples as an uncompressed file has them. `all` rows are stored, the first `rows` of them wanted.
std::vector<uint8_t> read_rows(In in, uint32_t compression, const Header& h, uint32_t width, uint64_t all, uint64_t rows, uint64_t& budget) {
    const std::size_t row = h.row(width);
    const uint64_t size = (compression >= 2 ? all : rows) * row;
    // None of the compressions makes more than this of a byte.
    need(size <= uint64_t(in.left()) * 1100 + 64 && size <= budget, "PSD: a picture that holds less than it says");
    budget -= size;
    std::vector<uint8_t> out(static_cast<std::size_t>(size));
    if (!size) return out;
    if (compression == 0) {
        std::memcpy(out.data(), in.take(size), out.size());
    } else if (compression == 1) {
        In counts = in.part(all * (h.large ? 4 : 2));
        for (uint64_t y = 0; y < rows; ++y) {
            const uint64_t n = counts.number(h.large ? 4 : 2);
            need(detail::tiff_packbits(in.take(n), std::size_t(n), out.data() + y * row, row), "PSD: a row that does not decompress");
        }
    } else {
        need(compression <= 3, "PSD: an unknown compression");
        need(detail::tiff_inflate(in.here(), in.left(), out.data(), out.size()), "PSD: a channel that does not decompress");
        std::vector<uint8_t> turned(row);
        for (uint64_t y = 0; compression == 3 && y < all; ++y) {  // each sample less the one before
            uint8_t* p = out.data() + y * row;
            if (h.depth == 16) {
                for (std::size_t i = 2; i + 1 < row; i += 2) {
                    const uint32_t v = (uint32_t(p[i]) << 8 | p[i + 1]) + (uint32_t(p[i - 2]) << 8 | p[i - 1]);
                    p[i] = uint8_t(v >> 8);
                    p[i + 1] = uint8_t(v);
                }
                continue;
            }
            for (std::size_t i = 1; i < row; ++i) p[i] = uint8_t(p[i] + p[i - 1]);
            if (h.depth == 32) {  // and the bytes of all, by their rank
                for (std::size_t i = 0; i < row; ++i) turned[i % width * 4 + i / width] = p[i];
                std::memcpy(p, turned.data(), row);
            }
        }
    }
    return out;
}

struct Reader8 {
    static constexpr float kMost = 255;
    using T = uint8_t;
    static T raw(const uint8_t* p, std::size_t i) { return p[i]; }
};
struct Reader16 {
    static constexpr float kMost = 65535;
    using T = uint16_t;
    static T raw(const uint8_t* p, std::size_t i) { return T(p[i * 2] << 8 | p[i * 2 + 1]); }
};
struct Reader32 {
    static constexpr float kMost = 1;
    using T = float;
    static T raw(const uint8_t* p, std::size_t i) {
        const uint32_t v = uint32_t(p[i * 4]) << 24 | uint32_t(p[i * 4 + 1]) << 16 | uint32_t(p[i * 4 + 2]) << 8 | p[i * 4 + 3];
        float f;
        std::memcpy(&f, &v, 4);
        return f;
    }
};

float srgb(float v) { return v <= 0.0031308f ? 12.92f * std::max(v, 0.f) : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }
float light(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }

/// Samples of 0 to 1 as the document's colours, to RGB.
void to_rgb(const Header& h, const uint8_t* palette, const float* c, float* rgb) {
    switch (h.mode) {
    case Rgb: std::copy_n(c, 3, rgb); return;
    case Cmyk:  // stored as what the inks leave
        for (int i = 0; i < 3; ++i) rgb[i] = c[i] * c[3];
        return;
    case Lab: {
        const float middle = h.depth == 16 ? 128 * 256 / 65535.f : 128 / 255.f, span = h.depth == 16 ? 65535 / 256.f : 255;
        const float fy = (c[0] * 100 + 16) / 116, fx = fy + (c[1] - middle) * span / 500, fz = fy - (c[2] - middle) * span / 200;
        const auto cube = [](float f) { return f > 6 / 29.f ? f * f * f : (f - 16 / 116.f) * (108 / 841.f); };
        const float X = 0.9642f * cube(fx), Y = cube(fy), Z = 0.8249f * cube(fz);
        const float l[3] = {3.1338561f * X - 1.6168667f * Y - 0.4906146f * Z, -0.9787684f * X + 1.9161415f * Y + 0.0334540f * Z,
                            0.0719453f * X - 0.2289914f * Y + 1.4052427f * Z};
        for (int i = 0; i < 3; ++i) rgb[i] = h.depth == 32 ? l[i] : srgb(l[i]);
        return;
    }
    case Indexed: {
        const std::size_t i = std::size_t(c[0] * 255 + 0.5f);
        for (std::size_t k = 0; k < 3; ++k) rgb[k] = float(palette[k * 256 + i]) / 255;
        return;
    }
    default: rgb[0] = rgb[1] = rgb[2] = c[0]; return;
    }
}

/// Planes (`alpha` may be null) to straight RGBA. `matted`: on white, which is taken out again.
template <class R>
void assemble(const Header& h, const uint8_t* palette, const std::array<const uint8_t*, 4>& planes, const uint8_t* alpha, bool matted,
              std::size_t n, std::vector<typename R::T>& out) {
    using T = typename R::T;
    out.resize(n * 4);
    const auto made = [](float v) {
        if constexpr (std::is_same_v<T, float>) return v;
        else return T(std::clamp(v, 0.f, 1.f) * R::kMost + 0.5f);
    };
    const std::size_t colours = h.colours();
    for (std::size_t i = 0; i < n; ++i) {
        T* o = &out[i * 4];
        const T a = alpha ? R::raw(alpha, i) : T(R::kMost);
        o[3] = a;
        if (h.mode == Rgb && !(matted && a > 0 && a < T(R::kMost))) {
            for (std::size_t c = 0; c < 3; ++c) o[c] = planes[c] ? R::raw(planes[c], i) : T(0);
            continue;
        }
        float c[4] = {}, rgb[3];
        for (std::size_t k = 0; k < colours; ++k) c[k] = planes[k] ? float(R::raw(planes[k], i)) / R::kMost : 0;
        to_rgb(h, palette, c, rgb);
        const float part = float(a) / R::kMost;
        for (std::size_t k = 0; k < 3; ++k) o[k] = made(matted && part > 0 && part < 1 ? (rgb[k] + part - 1) / part : rgb[k]);
    }
}

void assemble(const Header& h, const uint8_t* palette, const std::array<const uint8_t*, 4>& planes, const uint8_t* alpha, bool matted, PsdPixels& out) {
    const std::size_t n = std::size_t(out.width) * std::size_t(out.height);
    if (h.depth == 16) return assemble<Reader16>(h, palette, planes, alpha, matted, n, out.u16);
    if (h.depth == 32) return assemble<Reader32>(h, palette, planes, alpha, matted, n, out.f32);
    if (h.depth == 8) return assemble<Reader8>(h, palette, planes, alpha, matted, n, out.u8);
    out.u8.assign(n * 4, 255);  // a bit for each pixel, set where it is black
    const std::size_t row = h.row(uint32_t(out.width));
    for (std::size_t i = 0; planes[0] && i < n; ++i) {
        const std::size_t x = i % std::size_t(out.width), y = i / std::size_t(out.width);
        if (planes[0][y * row + x / 8] >> (7 - x % 8) & 1) std::fill_n(&out.u8[i * 4], 3, uint8_t(0));
    }
}

std::string utf8(In in) {
    std::string s;
    uint32_t n = in.u32(), high = 0;
    for (n = std::min<uint32_t>(n, uint32_t(in.left() / 2)); n; --n) {
        uint32_t c = in.u16();
        if (c >= 0xD800 && c < 0xDC00) {
            high = c;
            continue;
        }
        if (c >= 0xDC00 && c < 0xE000) c = high ? 0x10000 + ((high - 0xD800) << 10) + (c - 0xDC00) : 0xFFFD;
        high = 0;
        if (!c) continue;
        if (c < 0x80) {
            s += char(c);
        } else {
            const int more = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
            s += char((more == 1 ? 0xC0 : more == 2 ? 0xE0 : 0xF0) | c >> (6 * more));
            for (int i = more; i-- > 0;) s += char(0x80 | (c >> (6 * i) & 63));
        }
    }
    return s;
}

const char* blend_named(const uint8_t* key) {
    for (const auto& b : detail::kPsdBlends) if (!std::memcmp(b.key, key, 4)) return b.name;
    return "normal";
}

/// Each tagged block: its key and what is in it.
template <class Each>
void blocks(In in, bool large, Each each) {
    static constexpr const char* kWide[] = {"LMsk", "Lr16", "Lr32", "Layr", "Mt16", "Mt32", "Mtrn", "Alph", "FMsk", "lnk2", "FEid", "FXid", "PxSD"};
    while (in.left() >= 12) {
        if (std::memcmp(in.here(), "8BIM", 4) && std::memcmp(in.here(), "8B64", 4)) {  // filled up to two, or four
            in.take(1);
            continue;
        }
        in.take(4);
        const std::string key(reinterpret_cast<const char*>(in.take(4)), 4);
        const bool wide = large && std::any_of(std::begin(kWide), std::end(kWide), [&](const char* k) { return key == k; });
        const uint64_t size = in.number(wide ? 8 : 4);
        if (size > in.left()) return;
        each(key, in.part(size));
    }
}

struct Stored { int id; uint64_t size; };

void read_layers(In in, const Header& h, const uint8_t* palette, bool pixels, uint64_t& budget, PsdDocument& doc, bool& alpha) {
    int count = int16_t(in.u16());
    alpha = count < 0;
    count = std::abs(count);
    std::vector<std::vector<Stored>> channels;
    for (int i = 0; i < count; ++i) {
        PsdLayer l;
        const int64_t top = in.i32(), left = in.i32(), bottom = in.i32(), right = in.i32();
        need(right >= left && bottom >= top && right - left <= 300000 && bottom - top <= 300000, "PSD: a broken layer");
        l.x = int(left);
        l.y = int(top);
        l.pixels.width = int(right - left);
        l.pixels.height = int(bottom - top);
        auto& ch = channels.emplace_back();
        const uint32_t n = in.u16();
        need(n <= 60, "PSD: a broken layer");
        for (uint32_t c = 0; c < n; ++c) {
            const int id = int16_t(in.u16());
            ch.push_back({id, in.number(h.large ? 8 : 4)});
        }
        in.take(4);
        l.blend = blend_named(in.take(4));
        l.opacity = float(in.u8()) / 255;
        l.clipped = in.u8() != 0;
        l.visible = !(in.u8() & 2);
        in.take(1);
        In extra = in.part(in.u32());
        In mask = extra.part(extra.u32());
        if (mask.left() >= 18) {
            const int64_t t = mask.i32(), a = mask.i32(), e = mask.i32(), r = mask.i32();
            if (r > a && e > t && r - a <= 300000 && e - t <= 300000) {
                l.mask.x = int(a);
                l.mask.y = int(t);
                l.mask.pixels.width = int(r - a);
                l.mask.pixels.height = int(e - t);
            }
            l.mask.outside = float(mask.u8()) / 255;
            l.mask.enabled = !(mask.u8() & 2);
        }
        extra.take(extra.u32());
        const uint32_t letters = extra.u8();
        for (const uint8_t *p = extra.take(letters), *end = p + letters; p < end; ++p) l.name += *p < 0x80 ? char(*p) : '?';
        extra.take(std::min<std::size_t>(extra.left(), (4 - (letters + 1) % 4) % 4));
        blocks(extra, h.large, [&](const std::string& key, In v) {
            if (key == "luni" && v.left() >= 4) {
                l.name = utf8(v);
            } else if ((key == "lsct" || key == "lsdk") && v.left() >= 4) {
                const uint32_t kind = v.u32();
                if (kind >= 1 && kind <= 3) l.kind = PsdLayer::Kind(kind);
                if (v.left() >= 8) l.blend = blend_named(v.take(8) + 4);
            }
        });
        doc.layers.push_back(std::move(l));
    }
    for (std::size_t i = 0; pixels && i < doc.layers.size(); ++i) {
        PsdLayer& l = doc.layers[i];
        std::array<std::vector<uint8_t>, 4> planes;
        std::vector<uint8_t> clear;
        for (const Stored& s : channels[i]) {
            In v = in.part(s.size);
            const bool mask = s.id == -2;
            const PsdPixels& to = mask ? l.mask.pixels : l.pixels;
            if (!to.width || !to.height || v.left() < 2 || s.id < -2 || s.id >= int(h.colours())) continue;
            const uint32_t compression = v.u16();
            std::vector<uint8_t> rows = read_rows(v, compression, h, uint32_t(to.width), uint64_t(to.height), uint64_t(to.height), budget);
            if (mask) {
                const std::size_t n = std::size_t(to.width) * std::size_t(to.height);
                PsdPixels& m = l.mask.pixels;
                if (h.depth == 8) m.u8 = std::move(rows);
                else if (h.depth == 16) for (std::size_t k = 0; k < n; ++k) m.u16.push_back(Reader16::raw(rows.data(), k));
                else if (h.depth == 32) for (std::size_t k = 0; k < n; ++k) m.f32.push_back(Reader32::raw(rows.data(), k));
            } else {
                (s.id < 0 ? clear : planes[std::size_t(s.id)]) = std::move(rows);
            }
        }
        if (l.pixels.width && l.pixels.height && !planes[0].empty())
            assemble(h, palette, {planes[0].data(), planes[1].empty() ? nullptr : planes[1].data(), planes[2].empty() ? nullptr : planes[2].data(),
                                  planes[3].empty() ? nullptr : planes[3].data()},
                     clear.empty() ? nullptr : clear.data(), false, l.pixels);
    }
}

void read_document(const uint8_t* d, std::size_t n, bool layers, bool pixels, PsdDocument& doc) {
    In in(d, n);
    const Header h = read_header(in);
    doc.width = doc.merged.width = int(h.w);
    doc.height = doc.merged.height = int(h.h);
    doc.depth = int(h.depth);
    In colours = in.part(in.u32());
    need(h.mode != Indexed || colours.left() >= 768, "PSD: indexed colours without their table");
    const uint8_t* palette = colours.here();
    in.take(in.u32());
    const int wide = h.large ? 8 : 4;
    In section = in.part(in.number(wide));
    uint64_t budget = std::max(uint64_t(1) << 28, std::min(uint64_t(1) << 34, uint64_t(n) * 200));
    bool told = false, alpha = false;
    if (section.left() >= std::size_t(wide)) {
        In info = section.part(section.number(wide));
        if (info.left() >= 2) {
            told = true;
            if (layers) read_layers(info, h, palette, pixels, budget, doc, alpha);
            else alpha = int16_t(info.u16()) < 0;
        }
        if (section.left() >= 4) {
            const uint32_t masks = section.u32();
            section.take(std::min<uint64_t>(masks, section.left()));
            blocks(section, h.large, [&](const std::string& key, In v) {
                if ((key != "Lr16" && key != "Lr32" && key != "Layr") || told || v.left() < 2) {
                    if (key == "Mt16" || key == "Mt32" || key == "Mtrn") alpha = true;
                    return;
                }
                told = true;
                bool clear = false;
                if (layers) read_layers(v, h, palette, pixels, budget, doc, clear);
                else clear = int16_t(v.u16()) < 0;
                alpha = alpha || clear;
            });
        }
    }
    if (!pixels) return;
    const std::size_t used = h.colours();
    need(h.channels >= used, "PSD: too few channels for its colours");
    const bool clear = h.channels > used && h.mode != Multichannel && h.mode != Bitmap && (alpha || !told);
    const uint32_t compression = in.u16();
    const uint64_t planes = used + clear;
    const std::vector<uint8_t> rows = read_rows(In(in.here(), in.left()), compression, h, h.w, uint64_t(h.h) * h.channels, h.h * planes, budget);
    const std::size_t plane = h.row(h.w) * h.h;
    std::array<const uint8_t*, 4> p{};
    for (std::size_t c = 0; c < used; ++c) p[c] = rows.data() + c * plane;
    assemble(h, palette, p, clear ? rows.data() + used * plane : nullptr, alpha, doc.merged);
}

template <class Work>
bool guarded(std::string* why, Work work) {
    try {
        work();
        return true;
    } catch (const Broken& e) {
        if (why) *why = e.why;
    } catch (const std::bad_alloc&) {
        if (why) *why = "PSD: not enough memory";
    }
    return false;
}

template <class T, class Img>
bool decode_as(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    out = Img{};
    PsdDocument doc;
    const bool ok = guarded(why, [&] {
        read_document(d, n, false, true, doc);
        PsdPixels& m = doc.merged;
        const std::size_t samples = std::size_t(m.width) * std::size_t(m.height) * 4;
        out.width = m.width;
        out.height = m.height;
        out.channels = 4;
        constexpr float kMost = std::is_same_v<T, uint8_t> ? 255.f : 65535.f;
        if constexpr (std::is_same_v<T, uint8_t>) if (!m.u8.empty()) { out.pixels = std::move(m.u8); return; }
        if constexpr (std::is_same_v<T, uint16_t>) if (!m.u16.empty()) { out.pixels = std::move(m.u16); return; }
        if constexpr (std::is_same_v<T, float>) if (!m.f32.empty()) { out.pixels = std::move(m.f32); return; }
        out.pixels.resize(samples);
        for (std::size_t i = 0; i < samples; ++i) {
            const bool colour = i % 4 != 3, lit = !m.f32.empty();
            float v = lit ? m.f32[i] : !m.u16.empty() ? float(m.u16[i]) / 65535 : float(m.u8[i]) / 255;
            if constexpr (std::is_same_v<T, float>) {
                out.pixels[i] = colour ? light(v) : v;
            } else {
                if (lit && colour) v = srgb(v);
                out.pixels[i] = v > 0 ? T(std::min(v, 1.f) * kMost + 0.5f) : T(0);
            }
        }
    });
    if (!ok) out = Img{};
    return ok;
}

} // namespace

bool decode_psd(const uint8_t* data, std::size_t size, PsdDocument& out, bool pixels, std::string* error) {
    out = {};
    if (!data) return false;
    const bool ok = guarded(error, [&] { read_document(data, size, true, pixels, out); });
    if (!ok) out = {};
    return ok;
}

namespace detail {

bool psd_sniff(const uint8_t* d, std::size_t n) { return d && n >= 26 && !std::memcmp(d, "8BPS", 4) && !d[4] && (d[5] == 1 || d[5] == 2); }

bool psd_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    return psd_sniff(d, n) && guarded(nullptr, [&] {
        In in(d, n);
        const Header h = read_header(in);
        width = int(h.w);
        height = int(h.h);
        channels = h.channels > h.colours() ? 4 : h.colours() == 1 && h.mode != Indexed ? 1 : 3;
    });
}

bool psd_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return decode_as<uint8_t>(d, n, out, why); }
bool psd_decode_u16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) { return decode_as<uint16_t>(d, n, out, why); }
bool psd_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return decode_as<float>(d, n, out, why); }

} // namespace detail

} // namespace broimage
