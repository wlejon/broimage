// JPEG XL written without loss (formats.h): one modular frame, its colours as
// luma and two differences, each channel predicted by the clamped gradient
// and under a prefix code of its own.

#include "broimage/formats.h"

#include "parallel.h"

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <queue>
#include <utility>

namespace broimage {

namespace {

constexpr uint32_t kGroup = 1024;  // the largest there is
constexpr std::size_t kTokens = 96;
using Counts = std::array<uint64_t, kTokens>;

class Writer {
public:
    void put(uint64_t v, int n) {
        for (; n > 16; n -= 16, v >>= 16) some(v & 0xFFFF, 16);
        some(v & ((1u << n) - 1), n);
    }
    void flag(bool v) { put(v, 1); }
    /// One of a U32's four ways: which, then its bits.
    void u32(int which, uint32_t v = 0, int bits = 0) {
        put(uint32_t(which), 2);
        put(v, bits);
    }
    std::vector<uint8_t>& aligned() {
        if (have_) some(0, 8 - have_);
        return bytes_;
    }

private:
    void some(uint64_t v, int n) {
        buf_ |= uint32_t(v) << have_;
        for (have_ += n; have_ >= 8; have_ -= 8, buf_ >>= 8) bytes_.push_back(uint8_t(buf_));
    }
    std::vector<uint8_t> bytes_;
    uint32_t buf_ = 0;
    int have_ = 0;
};

int log_up(uint32_t v) { return v <= 1 ? 0 : std::bit_width(v - 1); }

// ---- Prefix codes -----------------------------------------------------------

struct Prefix {
    std::array<uint8_t, kTokens> length{};
    std::array<uint16_t, kTokens> code{};
    void put(Writer& w, std::size_t symbol) const { w.put(code[symbol], length[symbol]); }
};

/// Huffman's lengths, none over `most`: where one would be, the rare symbols are taken for less rare.
Prefix prefix_for(const Counts& counts, int most) {
    Prefix p;
    for (uint64_t least = 1;; least *= 2) {
        using Item = std::pair<uint64_t, uint32_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> heap;
        std::vector<uint32_t> up(kTokens * 2, 0);
        for (uint32_t i = 0; i < kTokens; ++i) if (counts[i]) heap.push({std::max(counts[i], least), i});
        if (heap.size() < 2) return p;
        uint32_t next = kTokens;
        while (heap.size() > 1) {
            const Item a = heap.top();
            heap.pop();
            const Item b = heap.top();
            heap.pop();
            up[a.second] = up[b.second] = next;
            heap.push({a.first + b.first, next++});
        }
        int longest = 0;
        for (uint32_t i = 0; i < kTokens; ++i) {
            if (!counts[i]) continue;
            int n = 0;
            for (uint32_t at = i; at != next - 1; at = up[at]) ++n;
            p.length[i] = uint8_t(std::min(n, 255));
            longest = std::max(longest, n);
        }
        if (longest <= most) break;
    }
    uint32_t code = 0;
    for (int l = 1; l <= most; ++l, code <<= 1)
        for (std::size_t i = 0; i < kTokens; ++i)
            if (p.length[i] == l) {
                uint32_t turned = 0;
                for (int k = 0; k < l; ++k) turned |= (code >> k & 1) << (l - 1 - k);
                p.code[i] = uint16_t(turned);
                ++code;
            }
    return p;
}

uint32_t alphabet(const Counts& counts) {
    uint32_t n = kTokens;
    while (n > 1 && !counts[n - 1]) --n;
    return n;
}

void write_alphabet(Writer& w, uint32_t size) {
    const uint32_t v = size - 1;
    w.flag(v != 0);
    if (!v) return;
    const int n = std::bit_width(v) - 1;
    w.put(uint32_t(n), 4);
    w.put(v - (1u << n), n);
}

/// The code itself, as Brotli stores one.
Prefix write_prefix(Writer& w, const Counts& counts) {
    const uint32_t size = alphabet(counts);
    const Prefix p = prefix_for(counts, 15);
    if (size == 1) return p;
    if (std::none_of(p.length.begin(), p.length.end(), [](uint8_t l) { return l != 0; })) {  // one symbol, of no bits
        w.put(1, 2);
        w.put(0, 2);
        w.put(size - 1, log_up(size));
        return p;
    }
    Counts used{};
    int space = 32768;
    for (uint32_t i = 0; i < size && space; ++i) {
        ++used[p.length[i]];
        if (p.length[i]) space -= 32768 >> p.length[i];
    }
    Prefix outer = prefix_for(used, 5);
    const bool one = std::count_if(used.begin(), used.end(), [](uint64_t c) { return c != 0; }) == 1;
    static constexpr uint8_t kOrder[18] = {1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static constexpr uint8_t kBits[6] = {0, 7, 3, 2, 1, 15}, kLength[6] = {2, 4, 3, 2, 2, 4};
    w.put(0, 2);
    int left = 32;
    for (std::size_t i = 0; i < 18 && left > 0; ++i) {
        const uint8_t l = one && used[kOrder[i]] ? uint8_t(1) : outer.length[kOrder[i]];
        w.put(kBits[l], kLength[l]);
        if (l) left -= 32 >> l;
    }
    space = 32768;
    for (uint32_t i = 0; i < size && space; ++i) {
        outer.put(w, p.length[i]);
        if (p.length[i]) space -= 32768 >> p.length[i];
    }
    return p;
}

// ---- The picture ------------------------------------------------------------

struct Token { uint32_t symbol, rest; int bits; };
Token token_of(int32_t v) {
    const uint32_t u = v < 0 ? ~(uint32_t(v) << 1) : uint32_t(v) << 1;
    if (u < 16) return {u, 0, 0};
    const int n = std::bit_width(u) - 1;
    return {16 + (uint32_t(n - 4) << 2) + (u >> (n - 2) & 3), u & ((1u << (n - 2)) - 1), n - 2};
}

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
                    each(c, token_of(row[x] - std::clamp(a + b - d, std::min(a, b), std::max(a, b))));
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
    w.put(0x0AFF, 16);
    const auto side = [&](uint32_t v) {
        static constexpr int kBits[4] = {9, 13, 18, 30};
        int way = 0;
        while ((v - 1) >> kBits[way]) ++way;
        w.u32(way, v - 1, kBits[way]);
    };
    const auto depth = [&] {
        w.flag(false);
        if (bits == 8) w.u32(0);
        else w.u32(3, uint32_t(bits - 1), 6);
    };
    w.flag(false);
    side(im.h);
    w.put(0, 3);
    side(im.w);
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
    for (uint32_t c = 0; c < nc; ++c) {  // small numbers whole; larger as their size, two bits and the rest
        global.put(4, 4);
        global.put(2, 3);
        global.put(0, 2);
    }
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
    head.flag(false);  // in order
    head.aligned();
    for (const auto& p : parts) {
        const std::size_t n = p.size();
        if (n >= std::size_t(4211712) + (1u << 30)) return false;
        if (n < 1024) head.u32(0, uint32_t(n), 10);
        else if (n < 17408) head.u32(1, uint32_t(n - 1024), 14);
        else if (n < 4211712) head.u32(2, uint32_t(n - 17408), 22);
        else head.u32(3, uint32_t(n - 4211712), 30);
    }
    out = std::move(head.aligned());
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return true;
}

} // namespace

bool encode_jxl_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    return encode(out, pixels, width, height, channels, stride);
}

bool encode_jxl_memory(std::vector<uint8_t>& out, const uint16_t* pixels, int width, int height, int channels, int stride) {
    return encode(out, pixels, width, height, channels, stride);
}

} // namespace broimage
