// JPEG, written small (jpeg_write.h).

#include "broimage/jpeg_write.h"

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

namespace {

using Block = std::array<int16_t, 64>;       // in the order of the zigzag
using Counts = std::vector<uint32_t>;        // of the 256 symbols

constexpr std::array<uint8_t, 64> kPlace{
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
constexpr std::array<uint8_t, 64> kLight{
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
constexpr std::array<uint8_t, 64> kChroma{
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};
/// What a bit is worth, in squares of a quantiser's step: a coefficient of 0.6 steps that costs six bits goes.
constexpr float kBit = 0.045f;

int size_of(int v) { return std::bit_width(unsigned(std::abs(v))); }
uint32_t bits_of(int v, int size) { return uint32_t(v < 0 ? v + (1 << size) - 1 : v); }

struct Component {
    int id = 1, across = 1, down = 1;                 // blocks of it in a unit
    std::size_t width = 0, height = 0;                // in blocks that hold pixels
    std::size_t stride = 0, rows = 0;                 // and with those that fill up the last units
    std::array<uint8_t, 64> table{};                  // in the order of the zigzag
    std::vector<std::array<float, 64>> wanted;        // over the quantiser's step, the zigzag's order
    std::vector<Block> blocks;
};

// ---- Pixels to coefficients -------------------------------------------------

void transform(const float* in, std::size_t stride, float* out) {
    static const auto wave = [] {
        std::array<float, 64> t{};
        for (int u = 0; u < 8; ++u)
            for (int x = 0; x < 8; ++x) t[std::size_t(u * 8 + x)] = float((u ? 0.5 : std::sqrt(0.125)) * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16));
        return t;
    }();
    float half[64];
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t u = 0; u < 8; ++u) {
            float s = 0;
            for (std::size_t x = 0; x < 8; ++x) s += in[y * stride + x] * wave[u * 8 + x];
            half[y * 8 + u] = s;
        }
    for (std::size_t v = 0; v < 8; ++v)
        for (std::size_t u = 0; u < 8; ++u) {
            float s = 0;
            for (std::size_t y = 0; y < 8; ++y) s += half[y * 8 + u] * wave[v * 8 + y];
            out[v * 8 + u] = s;
        }
}

/// A plane of the component's own size, its edges carried on to whole units.
void take(Component& c, const std::vector<float>& plane, std::size_t w, std::size_t h) {
    c.wanted.resize(c.stride * c.rows);
    c.blocks.resize(c.stride * c.rows);
    detail::on_threads(c.rows, [&](std::size_t by) {
        float px[64], f[64];
        for (std::size_t bx = 0; bx < c.stride; ++bx) {
            for (std::size_t y = 0; y < 8; ++y)
                for (std::size_t x = 0; x < 8; ++x) px[y * 8 + x] = plane[std::min(by * 8 + y, h - 1) * w + std::min(bx * 8 + x, w - 1)];
            transform(px, 8, f);
            auto& to = c.wanted[by * c.stride + bx];
            Block& b = c.blocks[by * c.stride + bx];
            for (std::size_t k = 0; k < 64; ++k) {
                to[k] = f[kPlace[k]] / c.table[k];
                b[k] = int16_t(std::clamp(int(std::lround(to[k])), k ? -1023 : -2047, k ? 1023 : 2047));
            }
        }
    });
}

// ---- Codes ------------------------------------------------------------------

struct Code {
    std::array<uint8_t, 256> length{};
    std::array<uint16_t, 256> bits{};
    std::array<uint8_t, 17> count{};
    std::vector<uint8_t> symbols;
};

Code code_for(Counts freq) {
    freq.resize(257);
    freq[256] = 1;  // stands for the code of ones alone, which is not to be used
    std::vector<uint8_t> length = detail::code_lengths(freq, 16);
    const auto longest = std::max_element(length.begin(), length.end());
    std::swap(length[256], *longest);
    Code c;
    uint32_t next = 0;
    for (int n = 1; n <= 16; ++n) {
        for (std::size_t s = 0; s < 256; ++s)
            if (length[s] == n) {
                c.length[s] = uint8_t(n);
                c.bits[s] = uint16_t(next++);
                c.symbols.push_back(uint8_t(s));
                ++c.count[std::size_t(n)];
            }
        next <<= 1;
    }
    return c;
}

class HighBits {
public:
    explicit HighBits(std::vector<uint8_t>& out) : out_(out) {}
    void put(uint32_t v, int n) {
        held_ = held_ << n | v;
        count_ += n;
        while (count_ >= 8) {
            out_.push_back(uint8_t(held_ >> (count_ - 8)));
            if (out_.back() == 0xFF) out_.push_back(0);
            count_ -= 8;
        }
    }
    void close() { if (count_) put((1u << (8 - count_)) - 1, 8 - count_); }

private:
    std::vector<uint8_t>& out_;
    uint64_t held_ = 0;
    int count_ = 0;
};

// ---- What a scan holds ------------------------------------------------------

/// Places [from, to] of blocks, each run and value a symbol and the bits after
/// it: emit(symbol, bits, how many). `runs`: blocks that end together are told
/// together, as a progressive scan may.
template <class Emit>
class Steps {
public:
    Steps(int from, int to, bool runs, Emit emit) : from_(from), to_(to), runs_(runs), emit_(emit) {}
    void block(const Block& b) {
        int run = 0;
        for (int k = from_; k <= to_; ++k) {
            const int v = b[std::size_t(k)];
            if (!v) {
                ++run;
                continue;
            }
            flush();
            for (; run > 15; run -= 16) emit_(0xF0, 0, 0);
            const int size = size_of(v);
            emit_(run << 4 | size, bits_of(v, size), size);
            run = 0;
        }
        if (!run) return;
        if (!runs_) emit_(0, 0, 0);
        else if (++ended_ == 0x7FFF) flush();
    }
    void flush() {
        if (!ended_) return;
        const int size = std::bit_width(ended_) - 1;
        emit_(size << 4, ended_ - (1u << size), size);
        ended_ = 0;
    }

private:
    int from_, to_;
    bool runs_;
    Emit emit_;
    uint32_t ended_ = 0;
};

/// The blocks of a scan of one component.
template <class Each>
void each_block(const Component& c, Each each) {
    for (std::size_t y = 0; y < c.height; ++y) for (std::size_t x = 0; x < c.width; ++x) each(c.blocks[y * c.stride + x]);
}
/// Those of a scan of all of them, a unit at a time.
template <class Each>
void each_unit(const std::vector<Component>& cs, Each each) {
    if (cs.size() == 1) return each_block(cs[0], [&](const Block& b) { each(std::size_t(0), b); });
    const std::size_t across = cs[0].stride / std::size_t(cs[0].across), down = cs[0].rows / std::size_t(cs[0].down);
    for (std::size_t uy = 0; uy < down; ++uy)
        for (std::size_t ux = 0; ux < across; ++ux)
            for (std::size_t i = 0; i < cs.size(); ++i) {
                const Component& c = cs[i];
                const std::size_t a = std::size_t(c.across), d = std::size_t(c.down);
                for (std::size_t y = 0; y < d; ++y) for (std::size_t x = 0; x < a; ++x) each(i, c.blocks[(uy * d + y) * c.stride + ux * a + x]);
            }
}

/// Firsts, and with `rest` what follows each, told as emit(kind, symbol, bits, how many): kind 0 and 1 the
/// firsts of light and chroma, 2 and 3 the rest of theirs.
template <class Emit>
void whole_scan(const std::vector<Component>& cs, bool rest, Emit emit) {
    std::array<int, 4> before{};
    each_unit(cs, [&](std::size_t i, const Block& b) {
        const std::size_t kind = i ? 1 : 0;
        const int v = b[0] - before[i], size = size_of(v);
        before[i] = b[0];
        emit(kind, size, bits_of(v, size), size);
        if (!rest) return;
        const auto on = [&](int symbol, uint32_t bits, int count) { emit(kind + 2, symbol, bits, count); };
        Steps<decltype(on)>(1, 63, false, on).block(b);
    });
}

// ---- Trellis ----------------------------------------------------------------

/// The rest of one block chosen anew: of each place's nearest value and the
/// one below it, the path whose bits and faults together are least.
void choose(const std::array<float, 64>& wanted, const std::array<uint8_t, 256>& length, Block& b) {
    struct Way { float cost; int16_t value; uint8_t place, from; };  // `from`: the way before it
    std::array<Way, 127> ways;
    std::size_t count = 1;
    ways[0] = {0, 0, 0, 0};
    const auto bits = [&](int symbol) { return float(length[std::size_t(symbol)] ? length[std::size_t(symbol)] : 16); };
    std::array<float, 64> lost{};  // up to and with a place, were all of it nothing
    for (std::size_t k = 1; k < 64; ++k) lost[k] = lost[k - 1] + wanted[k] * wanted[k];
    for (std::size_t k = 1; k < 64; ++k) {
        const int nearest = std::abs(int(b[k]));
        for (int v = nearest; v > 0 && v >= nearest - 1; --v) {
            const int size = size_of(v);
            const float off = std::fabs(wanted[k]) - float(v), own = off * off + kBit * float(size);
            Way best{std::numeric_limits<float>::max(), int16_t(wanted[k] < 0 ? -v : v), uint8_t(k), 0};
            for (std::size_t w = 0; w < count; ++w) {
                const Way& p = ways[w];
                if (p.place >= k) break;
                const int run = int(k) - p.place - 1;
                const float cost = p.cost + lost[k - 1] - lost[p.place] + own + kBit * (float(run >> 4) * bits(0xF0) + bits((run & 15) << 4 | size));
                if (cost < best.cost) {
                    best.cost = cost;
                    best.from = uint8_t(w);
                }
            }
            ways[count++] = best;
        }
    }
    std::size_t end = 0;
    float least = std::numeric_limits<float>::max();
    for (std::size_t w = 0; w < count; ++w) {
        const float cost = ways[w].cost + lost[63] - lost[ways[w].place] + (ways[w].place < 63 ? kBit * bits(0) : 0);
        if (cost < least) {
            least = cost;
            end = w;
        }
    }
    std::fill(b.begin() + 1, b.end(), int16_t(0));
    for (; end; end = ways[end].from) b[ways[end].place] = ways[end].value;
}

void trellis(std::vector<Component>& cs) {
    for (int round = 0; round < 2; ++round) {
        std::array<Counts, 4> n;
        for (Counts& c : n) c.assign(256, 0);
        whole_scan(cs, true, [&](std::size_t kind, int symbol, uint32_t, int) { ++n[kind][std::size_t(symbol)]; });
        for (std::size_t i = 0; i < cs.size(); ++i) {
            Component& c = cs[i];
            const Code code = code_for(n[i ? 3 : 2]);
            detail::on_threads(c.rows, [&](std::size_t y) {
                for (std::size_t x = 0; x < c.stride; ++x) {
                    const std::size_t at = y * c.stride + x;
                    Block& b = c.blocks[at];
                    for (std::size_t k = 1; k < 64; ++k) b[k] = int16_t(std::clamp(int(std::lround(c.wanted[at][k])), -1023, 1023));
                    choose(c.wanted[at], code.length, b);
                }
            });
        }
    }
}

// ---- The file ---------------------------------------------------------------

void be16(std::vector<uint8_t>& out, std::size_t v) {
    out.push_back(uint8_t(v >> 8));
    out.push_back(uint8_t(v));
}

void put_code(std::vector<uint8_t>& out, int name, const Code& c) {
    out.insert(out.end(), {0xFF, 0xC4});
    be16(out, 2 + 17 + c.symbols.size());
    out.push_back(uint8_t(name));
    out.insert(out.end(), c.count.begin() + 1, c.count.end());
    out.insert(out.end(), c.symbols.begin(), c.symbols.end());
}

void put_scan(std::vector<uint8_t>& out, const std::vector<Component>& cs, std::size_t first, std::size_t count, int from, int to) {
    out.insert(out.end(), {0xFF, 0xDA});
    be16(out, 6 + 2 * count);
    out.push_back(uint8_t(count));
    for (std::size_t i = first; i < first + count; ++i) {
        out.push_back(uint8_t(cs[i].id));
        out.push_back(uint8_t(i ? 0x11 : 0x00));
    }
    out.push_back(uint8_t(from));
    out.push_back(uint8_t(to));
    out.push_back(0);
}

std::vector<uint8_t> head(const std::vector<Component>& cs, int width, int height, bool progressive) {
    std::vector<uint8_t> out{0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    for (std::size_t i = 0; i < std::min<std::size_t>(cs.size(), 2); ++i) {
        out.insert(out.end(), {0xFF, 0xDB, 0, 67, uint8_t(i)});
        out.insert(out.end(), cs[i].table.begin(), cs[i].table.end());
    }
    out.insert(out.end(), {0xFF, uint8_t(progressive ? 0xC2 : 0xC0)});
    be16(out, 8 + 3 * cs.size());
    out.push_back(8);
    be16(out, std::size_t(height));
    be16(out, std::size_t(width));
    out.push_back(uint8_t(cs.size()));
    for (std::size_t i = 0; i < cs.size(); ++i)
        out.insert(out.end(), {uint8_t(cs[i].id), uint8_t(cs[i].across << 4 | cs[i].down), uint8_t(i ? 1 : 0)});
    return out;
}

/// All in one scan, or only the firsts.
void put_whole(std::vector<uint8_t>& out, const std::vector<Component>& cs, bool rest) {
    std::array<Counts, 4> n;
    for (Counts& c : n) c.assign(256, 0);
    whole_scan(cs, rest, [&](std::size_t kind, int symbol, uint32_t, int) { ++n[kind][std::size_t(symbol)]; });
    std::array<Code, 4> code;
    for (std::size_t kind = 0; kind < 4; ++kind) {
        if ((kind & 1 && cs.size() == 1) || (kind > 1 && !rest)) continue;
        code[kind] = code_for(n[kind]);
        put_code(out, int((kind >> 1) << 4 | (kind & 1)), code[kind]);
    }
    put_scan(out, cs, 0, cs.size(), 0, rest ? 63 : 0);
    HighBits bits(out);
    whole_scan(cs, rest, [&](std::size_t kind, int symbol, uint32_t v, int count) {
        bits.put(code[kind].bits[std::size_t(symbol)], code[kind].length[std::size_t(symbol)]);
        if (count) bits.put(v, count);
    });
    bits.close();
}

/// Places [from, to] of one component, as a scan with a code of its own.
std::vector<uint8_t> band(const std::vector<Component>& cs, std::size_t i, int from, int to) {
    std::vector<uint8_t> out;
    Counts n(256, 0);
    const auto count = [&](int symbol, uint32_t, int) { ++n[std::size_t(symbol)]; };
    Steps<decltype(count)> counting(from, to, true, count);
    each_block(cs[i], [&](const Block& b) { counting.block(b); });
    counting.flush();
    const Code code = code_for(n);
    put_code(out, i ? 0x11 : 0x10, code);
    put_scan(out, cs, i, 1, from, to);
    HighBits bits(out);
    const auto write = [&](int symbol, uint32_t v, int more) {
        bits.put(code.bits[std::size_t(symbol)], code.length[std::size_t(symbol)]);
        if (more) bits.put(v, more);
    };
    Steps<decltype(write)> writing(from, to, true, write);
    each_block(cs[i], [&](const Block& b) { writing.block(b); });
    writing.flush();
    bits.close();
    return out;
}

std::vector<uint8_t> by_bands(const std::vector<Component>& cs, int width, int height) {
    std::vector<uint8_t> out = head(cs, width, height, true);
    put_whole(out, cs, false);
    // Where cutting the rest in two pays, the low places come first.
    std::vector<std::vector<uint8_t>> late;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        std::vector<uint8_t> best = band(cs, i, 1, 63), after;
        for (const int cut : {2, 5, 9, 20}) {
            std::vector<uint8_t> low = band(cs, i, 1, cut), high = band(cs, i, cut + 1, 63);
            if (low.size() + high.size() >= best.size() + after.size()) continue;
            best = std::move(low);
            after = std::move(high);
        }
        out.insert(out.end(), best.begin(), best.end());
        if (!after.empty()) late.push_back(std::move(after));
    }
    for (const auto& s : late) out.insert(out.end(), s.begin(), s.end());
    return out;
}

} // namespace

bool encode_jpeg_small(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, const JpegOptions& options) {
    out.clear();
    if (!pixels || width < 1 || height < 1 || width > 65535 || height > 65535 || (channels != 1 && channels != 3 && channels != 4)) return false;
    const std::size_t w = std::size_t(width), h = std::size_t(height);
    const int q = std::clamp(options.quality, 1, 100), scale = q < 50 ? 5000 / q : 200 - 2 * q;
    std::vector<Component> cs(channels == 1 ? 1 : 3);
    const int fine = channels == 1 || options.full_colour ? 1 : 2;
    const std::size_t unit = std::size_t(fine) * 8, units_across = (w + unit - 1) / unit, units_down = (h + unit - 1) / unit;
    for (std::size_t i = 0; i < cs.size(); ++i) {
        Component& c = cs[i];
        c.id = int(i) + 1;
        c.across = c.down = i ? 1 : fine;
        const std::size_t by = i ? std::size_t(fine) : 1;
        c.width = ((w + by - 1) / by + 7) / 8;
        c.height = ((h + by - 1) / by + 7) / 8;
        c.stride = units_across * std::size_t(c.across);
        c.rows = units_down * std::size_t(c.down);
        for (std::size_t k = 0; k < 64; ++k) c.table[k] = uint8_t(std::clamp(((i ? kChroma : kLight)[kPlace[k]] * scale + 50) / 100, 1, 255));
    }
    for (std::size_t i = 0; i < cs.size(); ++i) {
        std::vector<float> plane(w * h);
        detail::on_threads(h, [&](std::size_t y) {
            const uint8_t* p = pixels + y * w * std::size_t(channels);
            float* o = &plane[y * w];
            for (std::size_t x = 0; x < w; ++x, p += channels)
                o[x] = channels == 1 ? float(p[0]) - 128
                     : i == 0        ? 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2] - 128
                     : i == 1        ? -0.168735892f * p[0] - 0.331264108f * p[1] + 0.5f * p[2]
                                     : 0.5f * p[0] - 0.418687589f * p[1] - 0.081312411f * p[2];
        });
        std::size_t pw = w, ph = h;
        if (i && fine == 2) {
            pw = (w + 1) / 2;
            ph = (h + 1) / 2;
            std::vector<float> small(pw * ph);
            for (std::size_t y = 0; y < ph; ++y)
                for (std::size_t x = 0; x < pw; ++x) {
                    const std::size_t x1 = std::min(x * 2 + 1, w - 1), y1 = std::min(y * 2 + 1, h - 1);
                    small[y * pw + x] = (plane[y * 2 * w + x * 2] + plane[y * 2 * w + x1] + plane[y1 * w + x * 2] + plane[y1 * w + x1]) / 4;
                }
            plane = std::move(small);
        }
        take(cs[i], plane, pw, ph);
    }
    if (options.trellis) trellis(cs);

    out = head(cs, width, height, false);
    put_whole(out, cs, true);
    if (options.progressive) {
        std::vector<uint8_t> other = by_bands(cs, width, height);
        if (other.size() < out.size()) out = std::move(other);
    }
    out.insert(out.end(), {0xFF, 0xD9});
    return true;
}

} // namespace broimage
