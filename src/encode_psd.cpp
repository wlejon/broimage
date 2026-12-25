// Photoshop files, written (psd.h): RGB, every channel run-length coded.

#include "broimage/psd.h"

#include "decode_psd.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace broimage {

namespace {

using Bytes = std::vector<uint8_t>;

void put(Bytes& o, uint64_t v, int bytes) { while (bytes-- > 0) o.push_back(uint8_t(v >> (8 * bytes))); }
void put(Bytes& o, const char* s) { o.insert(o.end(), s, s + std::strlen(s)); }
void put(Bytes& o, const Bytes& v) { o.insert(o.end(), v.begin(), v.end()); }

void pack_row(const Bytes& row, Bytes& out) {
    for (std::size_t i = 0; i < row.size();) {
        std::size_t run = 1;
        while (i + run < row.size() && run < 128 && row[i + run] == row[i]) ++run;
        if (run > 2) {
            out.push_back(uint8_t(257 - run));
            out.push_back(row[i]);
            i += run;
            continue;
        }
        std::size_t end = i + 1;
        while (end < row.size() && end - i < 128 && !(end + 2 < row.size() && row[end] == row[end + 1] && row[end] == row[end + 2])) ++end;
        out.push_back(uint8_t(end - i - 1));
        out.insert(out.end(), row.begin() + std::ptrdiff_t(i), row.begin() + std::ptrdiff_t(end));
        i = end;
    }
}

/// Planes of w x h, `at(plane, i)` giving 0 to 65535 or 255: how long each row is, then the rows.
template <class At>
Bytes pack(std::size_t planes, std::size_t w, std::size_t h, int depth, bool large, At at) {
    Bytes counts, rows, row;
    for (std::size_t c = 0; c < planes; ++c)
        for (std::size_t y = 0; y < h; ++y) {
            row.clear();
            for (std::size_t x = 0; x < w; ++x) put(row, at(c, y * w + x), depth / 8);
            const std::size_t before = rows.size();
            pack_row(row, rows);
            put(counts, rows.size() - before, large ? 4 : 2);
        }
    Bytes out;
    put(out, 1, 2);
    put(out, counts);
    put(out, rows);
    return out;
}

uint32_t sample(const PsdPixels& p, std::size_t i) { return p.u16.empty() ? p.u8[i] : p.u16[i]; }

bool holds(const PsdPixels& p, int depth, std::size_t channels) {
    const std::size_t n = std::size_t(std::max(0, p.width)) * std::size_t(std::max(0, p.height)) * channels;
    return p.f32.empty() && (depth == 8 ? p.u16.empty() && p.u8.size() == n : p.u8.empty() && p.u16.size() == n);
}

// ---- The merged picture ------------------------------------------------------

float blended(const std::string& mode, float b, float s) {  // below, and what is put on it
    const auto hard = [](float under, float over) { return over <= 0.5f ? 2 * under * over : 1 - 2 * (1 - under) * (1 - over); };
    if (mode == "multiply") return b * s;
    if (mode == "screen") return b + s - b * s;
    if (mode == "overlay") return hard(s, b);
    if (mode == "hard-light") return hard(b, s);
    if (mode == "darken") return std::min(b, s);
    if (mode == "lighten") return std::max(b, s);
    if (mode == "color-dodge") return b <= 0 ? 0 : s >= 1 ? 1 : std::min(1.f, b / (1 - s));
    if (mode == "color-burn") return b >= 1 ? 1 : s <= 0 ? 0 : 1 - std::min(1.f, (1 - b) / s);
    if (mode == "linear-dodge") return std::min(1.f, b + s);
    if (mode == "linear-burn") return std::max(0.f, b + s - 1);
    if (mode == "difference") return std::fabs(b - s);
    if (mode == "exclusion") return b + s - 2 * b * s;
    if (mode == "subtract") return std::max(0.f, b - s);
    if (mode == "divide") return s <= 0 ? 1 : std::min(1.f, b / s);
    if (mode == "soft-light") {
        const float d = b <= 0.25f ? ((16 * b - 12) * b + 4) * b : std::sqrt(b);
        return s <= 0.5f ? b - (1 - 2 * s) * b * (1 - b) : b + (2 * s - 1) * (d - b);
    }
    return s;
}

struct Canvas {
    std::vector<float> px;      // straight RGBA
    std::vector<float> covers;  // what the last layer that is not clipped covered
};

/// A layer's pixels (or a group's, which are the whole canvas) on what is below. A layer clipped to the one below shows where that one does.
template <class At>
void lay(Canvas& c, const PsdDocument& doc, const PsdLayer& l, int x0, int y0, int w, int h, At at) {
    const std::size_t width = std::size_t(doc.width);
    const std::vector<float> under = l.clipped ? c.covers : std::vector<float>{};
    if (!l.clipped) c.covers.assign(width * std::size_t(doc.height), 0.f);
    if (!l.visible) return;
    const bool masked = l.mask.enabled && !l.mask.pixels.empty();
    const float most = doc.depth == 8 ? 255.f : 65535.f;
    for (int y = std::max(0, -y0); y < h && y0 + y < doc.height; ++y)
        for (int x = std::max(0, -x0); x < w && x0 + x < doc.width; ++x) {
            const std::size_t i = std::size_t(y0 + y) * width + std::size_t(x0 + x), from = (std::size_t(y) * std::size_t(w) + std::size_t(x)) * 4;
            float a = at(from + 3) * l.opacity;
            if (masked) {
                const int mx = x0 + x - l.mask.x, my = y0 + y - l.mask.y;
                const bool in = mx >= 0 && my >= 0 && mx < l.mask.pixels.width && my < l.mask.pixels.height;
                a *= in ? float(sample(l.mask.pixels, std::size_t(my) * std::size_t(l.mask.pixels.width) + std::size_t(mx))) / most : l.mask.outside;
            }
            if (!l.clipped) c.covers[i] = a;
            else a *= under.empty() ? 0.f : under[i];
            float* o = &c.px[i * 4];
            const float all = a + o[3] * (1 - a);
            if (!(all > 0)) continue;
            for (std::size_t k = 0; k < 3; ++k) {
                const float s = at(from + k);
                o[k] = (a * ((1 - o[3]) * s + o[3] * blended(l.blend, o[k], s)) + (1 - a) * o[3] * o[k]) / all;
            }
            o[3] = all;
        }
}

PsdPixels merge(const PsdDocument& doc) {
    const std::size_t n = std::size_t(doc.width) * std::size_t(doc.height);
    const float most = doc.depth == 8 ? 255.f : 65535.f;
    std::vector<Canvas> stack(1);
    stack[0].px.assign(n * 4, 0.f);
    for (const PsdLayer& l : doc.layers) {
        if (l.kind == PsdLayer::Kind::GroupEnd) {
            stack.emplace_back().px.assign(n * 4, 0.f);
        } else if (l.kind != PsdLayer::Kind::Pixels) {
            if (stack.size() < 2) continue;
            const Canvas group = std::move(stack.back());
            stack.pop_back();
            lay(stack.back(), doc, l, 0, 0, doc.width, doc.height, [&](std::size_t i) { return group.px[i]; });
        } else if (!l.pixels.empty()) {
            lay(stack.back(), doc, l, l.x, l.y, l.pixels.width, l.pixels.height, [&](std::size_t i) { return float(sample(l.pixels, i)) / most; });
        }
    }
    PsdPixels out;
    out.width = doc.width;
    out.height = doc.height;
    for (const float v : stack[0].px) {
        const uint32_t s = uint32_t(std::clamp(v, 0.f, 1.f) * most + 0.5f);
        if (doc.depth == 8) out.u8.push_back(uint8_t(s));
        else out.u16.push_back(uint16_t(s));
    }
    return out;
}

/// UTF-16, a surrogate pair where one is needed; what is not UTF-8 becomes U+FFFD.
Bytes utf16(const std::string& s) {
    Bytes text;
    uint32_t units = 0;
    for (std::size_t i = 0; i < s.size();) {
        const uint8_t first = uint8_t(s[i++]);
        const int more = first < 0x80 ? 0 : first >= 0xC2 && first < 0xE0 ? 1 : first >= 0xE0 && first < 0xF0 ? 2 : first >= 0xF0 && first < 0xF5 ? 3 : -1;
        uint32_t c = more < 0 ? 0xFFFD : more ? first & (0x3Fu >> more) : first;
        for (int k = 0; k < more; ++k) {
            if (i >= s.size() || (uint8_t(s[i]) & 0xC0) != 0x80) {
                c = 0xFFFD;
                break;
            }
            c = c << 6 | (uint8_t(s[i++]) & 63);
        }
        if (c >= 0x10000) {
            c = std::min(c, 0x10FFFFu) - 0x10000;
            put(text, 0xD800 | c >> 10, 2);
            put(text, 0xDC00 | (c & 1023), 2);
            units += 2;
        } else {
            put(text, c, 2);
            ++units;
        }
    }
    Bytes out;
    put(out, units, 4);
    put(out, text);
    while (out.size() % 4) out.push_back(0);
    return out;
}

void put_rect(Bytes& o, int x, int y, int w, int h) {
    for (const int64_t v : {int64_t(y), int64_t(x), int64_t(y) + h, int64_t(x) + w}) put(o, uint32_t(int32_t(v)), 4);
}

Bytes layer_info(const PsdDocument& doc, bool large) {
    Bytes out, pixels;
    put(out, uint16_t(-int(doc.layers.size())), 2);  // negative: the merged picture has an alpha
    for (const PsdLayer& l : doc.layers) {
        const bool any = !l.pixels.empty(), masked = !l.mask.pixels.empty();
        const std::size_t w = any ? std::size_t(l.pixels.width) : 0, h = any ? std::size_t(l.pixels.height) : 0;
        put_rect(out, l.x, l.y, int(w), int(h));
        put(out, masked ? 5 : 4, 2);
        const auto channel = [&](int id, const Bytes& v) {
            put(out, uint16_t(id), 2);
            put(out, v.size(), large ? 8 : 4);
            put(pixels, v);
        };
        for (int c = -1; c < 3; ++c)
            channel(c, any ? pack(1, w, h, doc.depth, large, [&](std::size_t, std::size_t i) { return sample(l.pixels, i * 4 + std::size_t(c < 0 ? 3 : c)); })
                           : Bytes{0, 0});
        if (masked)
            channel(-2, pack(1, std::size_t(l.mask.pixels.width), std::size_t(l.mask.pixels.height), doc.depth, large,
                             [&](std::size_t, std::size_t i) { return sample(l.mask.pixels, i); }));
        const char* key = "norm";
        for (const auto& b : detail::kPsdBlends) if (l.blend == b.name) key = b.key;
        const bool group = l.kind == PsdLayer::Kind::Group || l.kind == PsdLayer::Kind::ClosedGroup;
        put(out, "8BIM");
        put(out, group && !std::strcmp(key, "pass") ? "norm" : key);
        out.push_back(uint8_t(std::clamp(l.opacity, 0.f, 1.f) * 255 + 0.5f));
        out.push_back(l.clipped);
        out.push_back(uint8_t((l.visible ? 0 : 2) | 8 | (any ? 0 : 16)));
        out.push_back(0);

        Bytes extra;
        put(extra, masked ? 20 : 0, 4);
        if (masked) {
            put_rect(extra, l.mask.x, l.mask.y, l.mask.pixels.width, l.mask.pixels.height);
            extra.push_back(l.mask.outside >= 0.5f ? 255 : 0);
            extra.push_back(l.mask.enabled ? 0 : 2);
            put(extra, 0, 2);
        }
        put(extra, 0, 4);
        Bytes name(1, 0);
        for (const char c : l.name) if (name.size() < 256 && uint8_t(c) < 0x80) name.push_back(uint8_t(c));
        name[0] = uint8_t(name.size() - 1);
        while (name.size() % 4) name.push_back(0);
        put(extra, name);
        const Bytes unicode = utf16(l.name);
        put(extra, "8BIMluni");
        put(extra, unicode.size(), 4);
        put(extra, unicode);
        if (l.kind != PsdLayer::Kind::Pixels) {
            put(extra, "8BIMlsct");
            put(extra, group ? 12 : 4, 4);
            put(extra, uint32_t(l.kind), 4);
            if (group) {
                put(extra, "8BIM");
                put(extra, key);
            }
        }
        put(out, extra.size(), 4);
        put(out, extra);
    }
    put(out, pixels);
    while (out.size() % 4) out.push_back(0);
    return out;
}

} // namespace

bool encode_psd(std::vector<uint8_t>& out, const PsdDocument& doc, std::string* error) {
    out.clear();
    const auto refuse = [&](const char* why) {
        if (error) *error = why;
        return false;
    };
    if (doc.width <= 0 || doc.height <= 0 || doc.width > 300000 || doc.height > 300000 || uint64_t(doc.width) * uint64_t(doc.height) > uint64_t(1) << 28)
        return refuse("PSD: a size that cannot be written");
    if (doc.depth != 8 && doc.depth != 16) return refuse("PSD: only 8 and 16 bits are written");
    if (doc.layers.size() > 8000) return refuse("PSD: too many layers");
    if (!doc.merged.empty() && (doc.merged.width != doc.width || doc.merged.height != doc.height || !holds(doc.merged, doc.depth, 4)))
        return refuse("PSD: a merged picture of another size or depth");
    if (doc.merged.empty() && doc.layers.empty()) return refuse("PSD: nothing to write");
    int open = 0;
    bool large = doc.width > 30000 || doc.height > 30000;
    for (const PsdLayer& l : doc.layers) {
        if ((!l.pixels.empty() && !holds(l.pixels, doc.depth, 4)) || (!l.mask.pixels.empty() && !holds(l.mask.pixels, doc.depth, 1)))
            return refuse("PSD: a layer whose pixels are not of its size and the document's depth");
        for (const PsdPixels* p : {&l.pixels, &l.mask.pixels}) {
            if (p->width > 300000 || p->height > 300000) return refuse("PSD: a size that cannot be written");
            large = large || (!p->empty() && (p->width > 30000 || p->height > 30000));
        }
        if (l.kind == PsdLayer::Kind::GroupEnd) ++open;
        else if (l.kind != PsdLayer::Kind::Pixels && --open < 0) return refuse("PSD: a group without its end");
    }
    if (open) return refuse("PSD: a group's end without its group");
    const PsdPixels made = doc.merged.empty() ? merge(doc) : PsdPixels{};
    const PsdPixels& merged = doc.merged.empty() ? made : doc.merged;

    put(out, "8BPS");
    put(out, large ? 2 : 1, 2);
    put(out, 0, 6);
    put(out, 4, 2);
    put(out, uint64_t(doc.height), 4);
    put(out, uint64_t(doc.width), 4);
    put(out, uint64_t(doc.depth), 2);
    put(out, 3, 2);
    put(out, 0, 4);
    put(out, 0, 4);

    const int wide = large ? 8 : 4;
    Bytes section;
    if (!doc.layers.empty()) {
        const Bytes info = layer_info(doc, large);
        if (doc.depth == 8) {
            put(section, info.size(), wide);
            put(section, info);
            put(section, 0, 4);
        } else {  // deeper layers lie in a block of their own
            put(section, 0, wide);
            put(section, 0, 4);
            put(section, large ? "8B64Lr16" : "8BIMLr16");
            put(section, info.size(), wide);
            put(section, info);
        }
    }
    put(out, section.size(), wide);
    put(out, section);

    // The merged picture lies on white, as Photoshop writes one that has layers.
    const uint32_t most = doc.depth == 8 ? 255 : 65535;
    const bool matted = !doc.layers.empty();
    put(out, pack(4, std::size_t(doc.width), std::size_t(doc.height), doc.depth, large, [&](std::size_t c, std::size_t i) {
        const uint32_t v = sample(merged, i * 4 + c);
        if (c == 3 || !matted) return v;
        const uint64_t a = sample(merged, i * 4 + 3);
        return uint32_t((v * a + uint64_t(most) * (most - a) + most / 2) / most);
    }));
    return true;
}

} // namespace broimage
