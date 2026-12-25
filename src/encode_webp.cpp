// WebP's lossless form (VP8L), written: few colours as a palette, several to a
// pixel where they fit; else green taken from red and blue and each square
// guessed from its neighbours in the best of fourteen ways. Then matches, a
// cache of colours where it pays, and one set of prefix codes.

#include "encode_webp.h"

#include "broimage/webp.h"
#include "parallel.h"
#include "prefix_code.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>

namespace broimage {
namespace detail {
namespace {

constexpr int kSquare = 4;  // squares of 16 share a way of guessing
constexpr std::size_t kLengths = 24, kDistances = 40, kMostLength = 4096, kWindow = (std::size_t(1) << 20) - 120;

// ---- Guesses ----------------------------------------------------------------

uint32_t average(uint32_t a, uint32_t b) { return (((a ^ b) & 0xfefefefeu) >> 1) + (a & b); }
uint32_t minus(uint32_t a, uint32_t b) {
    const uint32_t ag = 0x00ff00ffu + (a & 0xff00ff00u) - (b & 0xff00ff00u), rb = 0xff00ff00u + (a & 0x00ff00ffu) - (b & 0x00ff00ffu);
    return (ag & 0xff00ff00u) | (rb & 0x00ff00ffu);
}
int part(uint32_t v, int c) { return int(v >> (8 * c) & 255); }

uint32_t guess(int way, uint32_t left, uint32_t up, uint32_t corner, uint32_t right) {
    switch (way) {
    case 0: return 0xff000000u;
    case 1: return left;
    case 2: return up;
    case 3: return right;
    case 4: return corner;
    case 5: return average(average(left, right), up);
    case 6: return average(left, corner);
    case 7: return average(left, up);
    case 8: return average(corner, up);
    case 9: return average(up, right);
    case 10: return average(average(left, corner), average(up, right));
    case 11: {
        int d = 0;
        for (int c = 0; c < 4; ++c) d += std::abs(part(left, c) - part(corner, c)) - std::abs(part(up, c) - part(corner, c));
        return d <= 0 ? up : left;
    }
    case 12: {
        uint32_t v = 0;
        for (int c = 0; c < 4; ++c) v |= uint32_t(std::clamp(part(left, c) + part(up, c) - part(corner, c), 0, 255)) << (8 * c);
        return v;
    }
    default: {
        const uint32_t a = average(left, up);
        uint32_t v = 0;
        for (int c = 0; c < 4; ++c) v |= uint32_t(std::clamp(part(a, c) + (part(a, c) - part(corner, c)) / 2, 0, 255)) << (8 * c);
        return v;
    }
    }
}

/// What is left of px[i] after its guess; the first row and column have one of their own.
uint32_t rest(const uint32_t* px, std::size_t x, std::size_t y, std::size_t w, int way) {
    const uint32_t* p = px + y * w + x;
    if (!y) return minus(*p, x ? p[-1] : 0xff000000u);
    const uint32_t* up = p - w;
    if (!x) return minus(*p, *up);
    return minus(*p, guess(way, p[-1], *up, up[-1], up[1]));  // past the end of a row lies this one's start
}

std::vector<uint32_t> guessed(const std::vector<uint32_t>& px, std::size_t w, std::size_t h, std::vector<uint32_t>& ways) {
    const std::size_t side = std::size_t(1) << kSquare, across = (w + side - 1) >> kSquare, down = (h + side - 1) >> kSquare;
    std::vector<uint32_t> out(px.size());
    ways.assign(across * down, 0);
    on_threads(down, [&](std::size_t by) {
        for (std::size_t bx = 0; bx < across; ++bx) {
            const std::size_t x0 = bx << kSquare, y0 = by << kSquare, x1 = std::min(w, x0 + side), y1 = std::min(h, y0 + side);
            uint64_t least = std::numeric_limits<uint64_t>::max();
            int best = 0;
            for (int way = 0; way < 14; ++way) {
                uint64_t cost = 0;
                for (std::size_t y = y0; y < y1 && cost < least; ++y)
                    for (std::size_t x = x0; x < x1; ++x) {
                        const uint32_t r = rest(px.data(), x, y, w, way);
                        for (int c = 0; c < 4; ++c) cost += uint64_t(std::abs(int(int8_t(part(r, c)))));
                    }
                if (cost < least) {
                    least = cost;
                    best = way;
                }
            }
            ways[by * across + bx] = 0xff000000u | uint32_t(best) << 8;
            for (std::size_t y = y0; y < y1; ++y)
                for (std::size_t x = x0; x < x1; ++x) out[y * w + x] = rest(px.data(), x, y, w, best);
        }
    });
    return out;
}

// ---- Matches ----------------------------------------------------------------

struct Token { uint32_t length = 0, value = 0; };  // a match, `value` back; or the pixel `value`, of length 0

std::vector<Token> matched(const std::vector<uint32_t>& px) {
    constexpr int kHash = 16, kTries = 24;
    constexpr std::size_t kLeast = 3, kGood = 128;
    constexpr uint32_t kNone = 0xffffffffu;
    const std::size_t n = px.size();
    std::vector<uint32_t> head(std::size_t(1) << kHash, kNone), before(n, kNone);
    const auto enter = [&](std::size_t i) {
        if (i + 1 >= n) return;
        uint32_t& h = head[(px[i] * 0x9E3779B1u ^ px[i + 1] * 0x85EBCA77u) >> (32 - kHash)];
        before[i] = h;
        h = uint32_t(i);
    };
    // The places entered so far that are nearest are looked at first.
    const auto find = [&](std::size_t i, std::size_t& distance) {
        std::size_t best = 0;
        if (i + kLeast > n) return best;
        const std::size_t most = std::min(kMostLength, n - i);
        uint32_t at = head[(px[i] * 0x9E3779B1u ^ px[i + 1] * 0x85EBCA77u) >> (32 - kHash)];
        for (int tries = kTries; tries && at != kNone && i - at <= kWindow; --tries, at = before[at]) {
            if (best && px[at + best] != px[i + best]) continue;
            std::size_t length = 0;
            while (length < most && px[at + length] == px[i + length]) ++length;
            if (length > best) {
                best = length;
                distance = i - at;
                if (length >= kGood || length == most) break;
            }
        }
        return best < kLeast ? std::size_t(0) : best;
    };
    std::vector<Token> out;
    for (std::size_t i = 0; i < n;) {
        std::size_t distance = 0, length = find(i, distance);
        enter(i);
        if (length && length < kGood && i + 1 < n) {  // one that starts a pixel on may be longer
            std::size_t later = 0;
            if (find(i + 1, later) > length + 1) length = 0;
        }
        if (!length) {
            out.push_back({0, px[i++]});
            continue;
        }
        out.push_back({uint32_t(length), uint32_t(distance)});
        for (std::size_t k = 1; k < length; ++k) enter(i + k);
        i += length;
    }
    return out;
}

/// Lengths and distances: a symbol, and bits that follow it.
struct Slot { uint32_t symbol, value; int bits; };
Slot slot_of(uint32_t v) {
    if (v <= 4) return {v - 1, 0, 0};
    const int high = std::bit_width(v - 1) - 1;
    return {uint32_t(2 * high) + ((v - 1) >> (high - 1) & 1), (v - 1) & ((1u << (high - 1)) - 1), high - 1};
}
/// Places near by, above and beside, have numbers of their own.
uint32_t near_number(uint32_t distance, std::size_t width) {
    static constexpr std::array<std::array<int, 2>, 12> kNear{{{0, 1}, {1, 0}, {1, 1}, {-1, 1}, {0, 2}, {2, 0}, {1, 2}, {-1, 2}, {2, 1}, {-2, 1}, {2, 2}, {-2, 2}}};
    for (std::size_t i = 0; i < kNear.size(); ++i)
        if (int64_t(kNear[i][0]) + int64_t(kNear[i][1]) * int64_t(width) == int64_t(distance)) return uint32_t(i + 1);
    return distance + 120;
}

/// The tokens as they are coded with a cache of 2^bits colours: pixel(argb), cached(place) or copy(token).
template <class Pixel, class Cached, class Copy>
void walk(const std::vector<uint32_t>& px, const std::vector<Token>& tokens, int bits, Pixel pixel, Cached cached, Copy copy) {
    std::vector<uint32_t> cache(bits ? std::size_t(1) << bits : 0, 0);
    const auto place = [&](uint32_t v) { return std::size_t(v * 0x1e35a7bdu >> (32 - bits)); };
    std::size_t i = 0;
    for (const Token& t : tokens) {
        if (t.length) {
            copy(t);
        } else if (bits && cache[place(t.value)] == t.value) {
            cached(place(t.value));
        } else {
            pixel(t.value);
        }
        const std::size_t count = std::max<uint32_t>(t.length, 1);
        if (bits) for (std::size_t k = 0; k < count; ++k) cache[place(px[i + k])] = px[i + k];
        i += count;
    }
}

using Counts = std::array<std::vector<uint32_t>, 5>;  // green with lengths and the cache, red, blue, alpha, distances

Counts counted(const std::vector<uint32_t>& px, const std::vector<Token>& tokens, std::size_t width, int bits) {
    Counts n;
    n[0].assign(256 + kLengths + (bits ? std::size_t(1) << bits : 0), 0);
    for (std::size_t k = 1; k < 4; ++k) n[k].assign(256, 0);
    n[4].assign(kDistances, 0);
    walk(px, tokens, bits,
         [&](uint32_t v) {
             ++n[0][v >> 8 & 255];
             ++n[1][v >> 16 & 255];
             ++n[2][v & 255];
             ++n[3][v >> 24];
         },
         [&](std::size_t place) { ++n[0][256 + kLengths + place]; },
         [&](const Token& t) {
             ++n[0][256 + slot_of(t.length).symbol];
             ++n[4][slot_of(near_number(t.value, width)).symbol];
         });
    return n;
}

double cost_of(const Counts& counts) {
    double all = 0;
    for (const auto& c : counts) {
        double total = 0;
        for (const uint32_t v : c) total += v;
        for (const uint32_t v : c) if (v) all += v * std::log2(total / v) + 3;  // and a few bits for its length
    }
    return all;
}

// ---- Codes ------------------------------------------------------------------

struct Code {
    std::vector<uint8_t> length;
    std::vector<uint16_t> bits;
    void put(LowBits& out, std::size_t symbol) const { out.put(bits[symbol], length[symbol]); }
};

Code write_code(LowBits& out, const std::vector<uint32_t>& freq) {
    std::vector<std::size_t> used;
    for (std::size_t i = 0; i < freq.size() && used.size() < 3; ++i) if (freq[i]) used.push_back(i);
    if (used.empty()) used.push_back(0);
    Code code;
    if (used.size() < 3 && used.back() < 256) {
        out.put(1, 1);
        out.put(uint32_t(used.size() - 1), 1);
        const bool wide = used[0] > 1;
        out.put(wide, 1);
        out.put(uint32_t(used[0]), wide ? 8 : 1);
        if (used.size() == 2) out.put(uint32_t(used[1]), 8);
        code.length.assign(freq.size(), 0);
        if (used.size() == 2) code.length[used[0]] = code.length[used[1]] = 1;  // one alone takes no bits
        code.bits = codes_of(code.length);
        return code;
    }
    code.length = code_lengths(freq, 15);
    code.bits = codes_of(code.length);
    struct Run { uint8_t symbol, bits, value; };
    std::vector<Run> runs;
    std::vector<uint32_t> run_freq(19, 0);
    uint8_t last = 8;
    for (std::size_t i = 0; i < code.length.size();) {
        const uint8_t v = code.length[i];
        std::size_t same = 1;
        while (i + same < code.length.size() && code.length[i + same] == v) ++same;
        Run r{v, 0, 0};
        if (!v && same >= 11) {
            same = std::min<std::size_t>(same, 138);
            r = {18, 7, uint8_t(same - 11)};
        } else if (!v && same >= 3) {
            r = {17, 3, uint8_t(same - 3)};
        } else if (v && v == last && same >= 3) {
            same = std::min<std::size_t>(same, 6);
            r = {16, 2, uint8_t(same - 3)};
        } else {
            same = 1;
            if (v) last = v;
        }
        runs.push_back(r);
        ++run_freq[r.symbol];
        i += same;
    }
    static constexpr std::array<uint8_t, 19> kOrder{17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    Code of_runs;
    of_runs.length = code_lengths(run_freq, 7);
    of_runs.bits = codes_of(of_runs.length);
    std::size_t shown = 19;
    while (shown > 4 && !of_runs.length[kOrder[shown - 1]]) --shown;
    out.put(0, 1);
    out.put(uint32_t(shown - 4), 4);
    for (std::size_t i = 0; i < shown; ++i) out.put(of_runs.length[kOrder[i]], 3);
    out.put(0, 1);  // as many lengths as there are symbols
    for (const Run& r : runs) {
        of_runs.put(out, r.symbol);
        out.put(r.value, r.bits);
    }
    return code;
}

/// Pixels as they are coded, transforms done. `main`: the picture, not one of a transform's.
void write_pixels(LowBits& out, const std::vector<uint32_t>& px, std::size_t width, bool main) {
    const std::vector<Token> tokens = matched(px);
    int cache = 0;
    Counts counts = counted(px, tokens, width, 0);
    if (main) {
        double least = cost_of(counts);
        for (const int bits : {4, 7, 10}) {
            Counts with = counted(px, tokens, width, bits);
            const double cost = cost_of(with);
            if (cost >= least) continue;
            least = cost;
            cache = bits;
            counts = std::move(with);
        }
    }
    out.put(cache != 0, 1);
    if (cache) out.put(uint32_t(cache), 4);
    if (main) out.put(0, 1);  // one set of codes for all of it
    std::array<Code, 5> codes;
    for (std::size_t i = 0; i < 5; ++i) codes[i] = write_code(out, counts[i]);
    walk(px, tokens, cache,
         [&](uint32_t v) {
             codes[0].put(out, v >> 8 & 255);
             codes[1].put(out, v >> 16 & 255);
             codes[2].put(out, v & 255);
             codes[3].put(out, v >> 24);
         },
         [&](std::size_t place) { codes[0].put(out, 256 + kLengths + place); },
         [&](const Token& t) {
             const Slot l = slot_of(t.length), d = slot_of(near_number(t.value, width));
             codes[0].put(out, 256 + l.symbol);
             out.put(l.value, l.bits);
             codes[4].put(out, d.symbol);
             out.put(d.value, d.bits);
         });
}

/// Its colours in order, or none where there are more than 256.
std::vector<uint32_t> colours_of(const std::vector<uint32_t>& px) {
    std::vector<uint32_t> out;
    for (const uint32_t v : px) {
        if (!out.empty() && out.back() == v) continue;
        const auto at = std::lower_bound(out.begin(), out.end(), v);
        if (at != out.end() && *at == v) continue;
        if (out.size() == 256) return {};
        out.insert(at, v);
    }
    return out;
}

} // namespace

std::vector<uint8_t> vp8l_encoded(std::vector<uint32_t> px, int width, int height) {
    std::vector<uint8_t> out{0x2f};
    LowBits bits{out};
    std::size_t w = std::size_t(width);
    const std::size_t h = std::size_t(height);
    bits.put(uint32_t(width - 1), 14);
    bits.put(uint32_t(height - 1), 14);
    bits.put(std::any_of(px.begin(), px.end(), [](uint32_t v) { return v >> 24 != 255; }), 1);
    bits.put(0, 3);
    if (const std::vector<uint32_t> colours = colours_of(px); !colours.empty()) {
        bits.put(1, 1);
        bits.put(3, 2);
        bits.put(uint32_t(colours.size() - 1), 8);
        std::vector<uint32_t> steps = colours;
        for (std::size_t i = steps.size(); --i > 0;) steps[i] = minus(steps[i], steps[i - 1]);
        write_pixels(bits, steps, steps.size(), false);
        const int packed = colours.size() <= 2 ? 3 : colours.size() <= 4 ? 2 : colours.size() <= 16 ? 1 : 0;
        const std::size_t narrow = (w + (std::size_t(1) << packed) - 1) >> packed;
        std::vector<uint32_t> places(narrow * h, 0xff000000u);
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                const uint32_t at = uint32_t(std::lower_bound(colours.begin(), colours.end(), px[y * w + x]) - colours.begin());
                const std::size_t within = x & ((std::size_t(1) << packed) - 1);
                places[y * narrow + (x >> packed)] |= at << (8 + within * std::size_t(8 >> packed));
            }
        px = std::move(places);
        w = narrow;
    } else {
        bits.put(1, 1);
        bits.put(2, 2);
        for (uint32_t& v : px) {
            const uint32_t green = v >> 8 & 255;
            v = (v & 0xff00ff00u) | (((v >> 16) - green) & 255) << 16 | ((v - green) & 255);
        }
        std::vector<uint32_t> ways;
        px = guessed(px, w, h, ways);
        bits.put(1, 1);
        bits.put(0, 2);
        bits.put(uint32_t(kSquare - 2), 3);
        write_pixels(bits, ways, (w + (std::size_t(1) << kSquare) - 1) >> kSquare, false);
    }
    bits.put(0, 1);
    write_pixels(bits, px, w, true);
    bits.align();
    return out;
}

} // namespace detail

bool encode_webp_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    out.clear();
    if (!pixels || width < 1 || height < 1 || width > 16383 || height > 16383 || (channels != 1 && channels != 3 && channels != 4)) return false;
    const std::size_t line = stride > 0 ? std::size_t(stride) : std::size_t(width) * std::size_t(channels);
    if (line < std::size_t(width) * std::size_t(channels)) return false;
    std::vector<uint32_t> px(std::size_t(width) * std::size_t(height));
    for (std::size_t y = 0, i = 0; y < std::size_t(height); ++y) {
        const uint8_t* p = pixels + y * line;
        for (int x = 0; x < width; ++x, p += channels)
            px[i++] = channels == 1 ? 0xff000000u | uint32_t(p[0]) * 0x010101u
                                    : (channels == 4 ? uint32_t(p[3]) << 24 : 0xff000000u) | uint32_t(p[0]) << 16 | uint32_t(p[1]) << 8 | p[2];
    }
    const std::vector<uint8_t> body = detail::vp8l_encoded(std::move(px), width, height);
    const uint32_t padded = uint32_t(body.size() + (body.size() & 1));
    const auto put4 = [&](const char* kind, uint32_t v) {
        out.insert(out.end(), kind, kind + 4);
        for (int i = 0; i < 4; ++i) out.push_back(uint8_t(v >> (8 * i)));
    };
    put4("RIFF", padded + 12);
    out.insert(out.end(), {'W', 'E', 'B', 'P'});
    put4("VP8L", uint32_t(body.size()));
    out.insert(out.end(), body.begin(), body.end());
    if (body.size() & 1) out.push_back(0);
    return true;
}

} // namespace broimage
