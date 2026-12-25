// JPEG XL written without loss (formats.h): one modular frame, its colours as
// luma and two differences, each channel predicted by the clamped gradient
// and under a prefix code of its own.

#include "broimage/formats.h"

#include "jxl_write.h"
#include "parallel.h"

#include <algorithm>
#include <array>
#include <utility>

namespace broimage {

namespace {

using namespace detail::jxl_out;

constexpr uint32_t kGroup = 1024;  // the largest there is

struct Pixels {
    uint32_t w = 0, h = 0;
    std::vector<std::vector<int32_t>> ch;

    template <class Each>
    void residuals(uint32_t group, Each each) const {
        const uint32_t across = (w + kGroup - 1) / kGroup, x0 = group % across * kGroup, y0 = group / across * kGroup;
        const uint32_t gw = std::min(kGroup, w - x0), gh = std::min(kGroup, h - y0);
        for (std::size_t c = 0; c < ch.size(); ++c)
            for (uint32_t y = 0; y < gh; ++y) {
                const int32_t *row = ch[c].data() + std::size_t(y0 + y) * w + x0, *up = y ? row - w : nullptr;
                for (uint32_t x = 0; x < gw; ++x) {
                    const int32_t a = x ? row[x - 1] : up ? up[0] : 0, b = up ? up[x] : a, d = x && up ? up[x - 1] : a;
                    each(c, token_of(packed_sign(row[x] - std::clamp(a + b - d, std::min(a, b), std::max(a, b)))));
                }
            }
    }
};

/// The tree: a leaf for each channel, the last one's first.
void write_tree(Writer& w, uint32_t channels) {
    std::vector<uint32_t> symbols;
    const auto leaf = [&] { symbols.insert(symbols.end(), {0, 5, 0, 0, 0}); };  // the clamped gradient
    for (uint32_t c = channels - 1; c > 0; --c) {
        symbols.insert(symbols.end(), {1, 2 * (c - 1)});
        leaf();
    }
    leaf();
    Counts counts{};
    for (const uint32_t s : symbols) ++counts[s];
    w.flag(false);       // no copies
    w.flag(true);        // all contexts under one code
    w.put(0, 2);
    w.flag(true);        // a prefix code
    w.put(15, 4);        // numbers as they are
    write_alphabet(w, alphabet(counts));
    const Prefix p = write_prefix(w, counts);
    for (const uint32_t s : symbols) p.put(w, s);
}

void write_header(Writer& w, const Pixels& im, int bits, uint32_t channels) {
    write_size(w, im.w, im.h);
    const auto depth = [&] {
        w.flag(false);
        if (bits == 8) w.u32(0);
        else w.u32(3, uint32_t(bits - 1), 6);
    };
    w.flag(false);  // not all as usual
    w.flag(false);  // upright, still
    depth();
    w.flag(bits == 8);
    w.u32(channels == 4 ? 1 : 0);
    if (channels == 4) {
        w.flag(bits == 8);
        if (bits != 8) {
            w.u32(0);
            depth();
            w.u32(0);
            w.u32(0);
            w.flag(false);
        }
    }
    w.flag(false);  // not XYB
    w.flag(channels != 1);  // sRGB
    if (channels == 1) {
        w.flag(false);
        w.u32(1);          // gray
        w.u32(1);          // D65
        w.flag(false);
        w.u32(2, 11, 4);   // sRGB's curve
        w.u32(1);
    }
    w.put(0, 2);
    w.flag(true);
    w.aligned();

    // The frame.
    w.flag(false);
    w.put(0, 2);
    w.flag(true);  // modular
    w.put(0, 2);
    w.flag(false);
    w.put(0, 2);
    if (channels == 4) w.put(0, 2);
    w.put(3, 2);   // groups of 1024
    w.u32(0);
    w.flag(false);
    w.u32(0);
    if (channels == 4) w.u32(0);
    w.flag(true);  // the last
    w.u32(0);
    w.flag(false);  // no filters
    w.flag(false);
    w.put(0, 2);
    w.put(0, 2);
    w.put(0, 2);
}

template <class T>
bool encode(std::vector<uint8_t>& out, const T* pixels, int width, int height, int channels, int stride) {
    out.clear();
    if (!pixels || width <= 0 || height <= 0 || width > 1 << 24 || height > 1 << 24 || (channels != 1 && channels != 3 && channels != 4)) return false;
    const std::size_t step = stride ? std::size_t(stride) : std::size_t(width) * std::size_t(channels);
    if (stride < 0 || step < std::size_t(width) * std::size_t(channels)) return false;
    const uint32_t nc = uint32_t(channels);
    Pixels im;
    im.w = uint32_t(width);
    im.h = uint32_t(height);
    im.ch.assign(nc, std::vector<int32_t>(std::size_t(im.w) * im.h));
    for (uint32_t y = 0; y < im.h; ++y) {
        const T* p = pixels + y * step;
        const std::size_t at = std::size_t(y) * im.w;
        for (uint32_t x = 0; x < im.w; ++x, p += channels) {
            if (nc == 1) {
                im.ch[0][at + x] = p[0];
                continue;
            }
            const int32_t orange = int32_t(p[0]) - p[2], mid = p[2] + (orange >> 1), green = int32_t(p[1]) - mid;
            im.ch[0][at + x] = mid + (green >> 1);
            im.ch[1][at + x] = orange;
            im.ch[2][at + x] = green;
            if (nc == 4) im.ch[3][at + x] = p[3];
        }
    }

    const uint32_t groups = ((im.w + kGroup - 1) / kGroup) * ((im.h + kGroup - 1) / kGroup);
    std::vector<std::vector<Counts>> each(groups, std::vector<Counts>(nc, Counts{}));
    detail::on_threads(groups, [&](std::size_t g) {
        im.residuals(uint32_t(g), [&](std::size_t c, const Token& t) { ++each[g][c][t.symbol]; });
    });
    std::vector<Counts> counts(nc, Counts{});
    for (const auto& g : each) for (std::size_t c = 0; c < nc; ++c) for (std::size_t i = 0; i < kTokens; ++i) counts[c][i] += g[c][i];

    Writer global;
    global.flag(true);  // the usual low-frequency steps
    global.flag(true);  // a tree
    write_tree(global, nc);
    global.flag(false);
    if (nc > 1) {
        const int bits = log_up(nc);
        global.flag(true);
        global.put(uint32_t(bits), 2);
        for (uint32_t c = 0; c < nc; ++c) global.put(c, bits);
    }
    global.flag(true);
    for (uint32_t c = 0; c < nc; ++c) write_split(global);
    for (uint32_t c = nc; c-- > 0;) write_alphabet(global, alphabet(counts[c]));
    std::vector<Prefix> codes(nc);
    for (uint32_t c = nc; c-- > 0;) codes[c] = write_prefix(global, counts[c]);
    global.flag(true);
    global.flag(true);
    global.u32(nc > 1 ? 1 : 0);
    if (nc > 1) {
        global.put(0, 2);
        global.u32(0, 0, 3);
        global.u32(0);
    }
    const auto write_group = [&](Writer& w, uint32_t g) {
        im.residuals(g, [&](std::size_t c, const Token& t) {
            codes[c].put(w, t.symbol);
            w.put(t.rest, t.bits);
        });
    };

    Writer head;
    write_header(head, im, int(sizeof(T) * 8), nc);
    std::vector<std::vector<uint8_t>> parts;
    if (groups == 1) {
        write_group(global, 0);
        parts.push_back(std::move(global.aligned()));
    } else {
        const std::size_t first = 2 + std::size_t((im.w + 8 * kGroup - 1) / (8 * kGroup)) * ((im.h + 8 * kGroup - 1) / (8 * kGroup));
        parts.resize(first + groups);
        parts[0] = std::move(global.aligned());
        detail::on_threads(groups, [&](std::size_t g) {
            Writer w;
            w.flag(true);
            w.flag(true);
            w.u32(0);
            write_group(w, uint32_t(g));
            parts[first + g] = std::move(w.aligned());
        });
    }
    return write_parts(head, parts, out);
}

} // namespace

bool encode_jxl_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    return encode(out, pixels, width, height, channels, stride);
}

bool encode_jxl_memory(std::vector<uint8_t>& out, const uint16_t* pixels, int width, int height, int channels, int stride) {
    return encode(out, pixels, width, height, channels, stride);
}

} // namespace broimage
