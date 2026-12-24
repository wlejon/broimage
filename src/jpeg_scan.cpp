// A JPEG's coded coefficients (jpeg_format.h). Data that ends, or a marker
// where none should be, reads as zeros to the end of the MCU it is met in, and
// the rest of the interval stays empty: what there is, is had, as libjpeg has it.

#include "jpeg_format.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <new>

namespace broimage::detail::jpeg {

std::shared_ptr<const Huffman> build(const HuffmanSpec& spec, bool dc) {
    int n = 0;
    for (std::size_t l = 1; l <= 16; ++l) n += spec.count[l];
    if (n > 256) return nullptr;
    if (dc) for (int i = 0; i < n; ++i) if (spec.symbols[static_cast<std::size_t>(i)] > 15) return nullptr;
    auto t = std::make_shared<Huffman>();
    t->look.fill(0);
    t->whole.fill({0, 0, 0});
    t->symbols = spec.symbols;
    int code = 0, at = 0;
    for (int l = 1; l <= 16; ++l, code <<= 1) {
        const std::size_t i = static_cast<std::size_t>(l);
        const int count = spec.count[i];
        t->offset[i] = at - code;
        if (l <= Huffman::kLook)
            for (int k = 0; k < count && code + k < 1 << l; ++k)
                std::fill_n(t->look.begin() + ((code + k) << (Huffman::kLook - l)), std::size_t{1} << (Huffman::kLook - l), static_cast<uint16_t>(l << 8 | spec.symbols[static_cast<std::size_t>(at + k)]));
        code += count;
        at += count;
        t->last[i] = count ? code - 1 : -1;
        // No code is all ones, and none overlaps another.
        if (count && code >= 1 << l) return nullptr;
    }
    for (std::size_t i = 0; i < t->look.size(); ++i) {
        const int l = t->look[i] >> 8, bits = t->look[i] & 15, run = t->look[i] >> 4 & 15;
        if (!l || !bits || l + bits > Huffman::kLook) continue;
        const int v = static_cast<int>(i >> (Huffman::kLook - l - bits)) & ((1 << bits) - 1);
        t->whole[i] = {static_cast<int16_t>(v < 1 << (bits - 1) ? v - (1 << bits) + 1 : v), static_cast<uint8_t>(run), static_cast<uint8_t>(l + bits)};
    }
    return t;
}

Coefficients makeBlocks(const Picture& picture, int rows) {
    Coefficients all;
    for (std::size_t i = 0; i < picture.components.size(); ++i) {
        const Component& c = picture.components[i];
        Blocks& b = all[i];
        b.stride = c.stride;
        b.v = c.v;
        b.rows = rows;
        // calloc: a scan that never comes costs no memory.
        b.data = {static_cast<int16_t*>(std::calloc(static_cast<std::size_t>(b.stride) * static_cast<std::size_t>(b.v * rows), 64 * sizeof(int16_t))), std::free};
        if (!b.data) throw std::bad_alloc();
    }
    return all;
}

Extent extent(const Picture& p, const Scan& s) {
    if (s.count > 1) return {int64_t{p.across} * p.down, p.across, 1};
    const Component& c = p.components[static_cast<std::size_t>(s.component[0])];
    return {int64_t{c.across} * c.down, c.across, c.v};
}

namespace {

class Bits {
public:
    /// `stopped`: there is nothing more before a marker.
    Bits(const uint8_t* p, const uint8_t* end, bool stopped) : p_(p), end_(end), stopped_(stopped) {}

    /// 32 bits or more to look at: a code and its number.
    void fill() {
        if (count_ > 32) return;
        if (end_ - p_ >= 8) [[likely]] {
            uint64_t v;
            std::memcpy(&v, p_, 8);
            if constexpr (std::endian::native == std::endian::little) {
                v = (v & 0x00ff00ff00ff00ffull) << 8 | (v >> 8 & 0x00ff00ff00ff00ffull);
                v = (v & 0x0000ffff0000ffffull) << 16 | (v >> 16 & 0x0000ffff0000ffffull);
                v = v << 32 | v >> 32;
            }
            if (!((~v - 0x0101010101010101ull) & v & 0x8080808080808080ull) && !stopped_) [[likely]] {  // no 255 among them
                held_ |= v >> count_;
                p_ += (63 - count_) >> 3;
                count_ |= 56;
                return;
            }
        }
        slowly();
    }
    uint32_t peek(int n) const { return static_cast<uint32_t>(held_ >> (64 - n)); }
    void skip(int n) { held_ <<= n; count_ -= n; }
    int take(int n) { const uint32_t v = peek(n); skip(n); return static_cast<int>(v); }
    int bit() { const int v = static_cast<int>(held_ >> 63); skip(1); return v; }
    /// A number of `n` bits, n at least 1, its lower half the negative ones.
    int number(int n) {
        const int v = take(n);
        return v < 1 << (n - 1) ? v - (1 << n) + 1 : v;
    }
    int symbol(const Huffman& h) {
        const uint16_t e = h.look[peek(Huffman::kLook)];
        if (e) [[likely]] { skip(e >> 8); return e & 255; }
        for (int l = Huffman::kLook + 1; l <= 16; ++l) {
            const int code = static_cast<int>(peek(l));
            if (code <= h.last[static_cast<std::size_t>(l)]) { skip(l); return h.symbols[static_cast<std::size_t>(code + h.offset[static_cast<std::size_t>(l)]) & 255]; }
        }
        skip(17);  // no code at all
        return 0;
    }
    /// More was asked for than there was.
    bool overdrawn() const { return over_ || count_ < padding_; }
    bool stopped() const { return stopped_; }
    const uint8_t* at() const { return p_; }

private:
    const uint8_t *p_, *end_;
    uint64_t held_ = 0;
    int count_ = 0, padding_ = 0;
    bool stopped_, over_ = false;

    void slowly() {
        for (; count_ <= 56; count_ += 8) {
            if (!stopped_) {
                if (p_ < end_ && *p_ != 255) { held_ |= uint64_t{*p_++} << (56 - count_); continue; }
                const uint8_t* q = p_;
                while (q < end_ && *q == 255) ++q;
                if (q < end_ && !*q) { held_ |= uint64_t{255} << (56 - count_); p_ = q + 1; continue; }
                stopped_ = true;  // at the marker, or the end
            }
            over_ = overdrawn();
            padding_ += 8;
        }
    }
};

struct State {
    std::array<int, 4> before{};  // each component's last first coefficient
    int empty = 0;                // blocks to come with nothing new in the band
};

inline int wrap(int a, int b) { return static_cast<int>(static_cast<uint32_t>(a) + static_cast<uint32_t>(b)); }

inline void readBlock(Bits& bits, const Huffman& dc, const Huffman& ac, int& before, int16_t* c) {
    bits.fill();
    if (const int n = bits.symbol(dc)) before = wrap(before, bits.number(n));
    c[0] = static_cast<int16_t>(before);
    for (std::size_t k = 1; k < 64; ++k) {
        bits.fill();
        const Huffman::Whole w = ac.whole[bits.peek(Huffman::kLook)];
        if (w.bits) [[likely]] {
            bits.skip(w.bits);
            k += w.run;
            c[kPlace[k]] = w.value;
            continue;
        }
        const int s = bits.symbol(ac);
        if (s & 15) {
            k += static_cast<std::size_t>(s >> 4);
            c[kPlace[k]] = static_cast<int16_t>(bits.number(s & 15));
        } else {
            if (s != 0xf0) break;
            k += 15;
        }
    }
}

/// What a damaged run leads to past its band: put there, or with `strayed`
/// dropped and told of, as another thread may be at it.
inline void put(const Scan& s, int k, int v, bool* strayed, int16_t* c) {
    if (k > s.last && strayed) *strayed = true;
    else c[kPlace[static_cast<std::size_t>(k)]] = static_cast<int16_t>(v);
}

inline void readBand(Bits& bits, const Scan& s, int& empty, bool* strayed, int16_t* c) {
    const Huffman& ac = *s.ac[0];
    for (int k = s.first; k <= s.last; ++k) {
        bits.fill();
        const int v = bits.symbol(ac), run = v >> 4;
        if (v & 15) {
            k += run;
            put(s, k, bits.number(v & 15) * (1 << s.low), strayed, c);
        } else if (run == 15) {
            k += 15;
        } else {
            empty = (1 << run) - 1;
            if (run) empty += bits.take(run);
            break;
        }
    }
}

/// One more bit of what is known, and what comes to be with it.
inline void refineBand(Bits& bits, const Scan& s, int& empty, bool* strayed, int16_t* c) {
    const int one = 1 << s.low;
    int k = s.first;
    const auto refine = [&](int16_t& v) {
        bits.fill();
        if (bits.bit() && !(v & one)) v = static_cast<int16_t>(v >= 0 ? v + one : v - one);
    };
    if (!empty) {
        const Huffman& ac = *s.ac[0];
        for (; k <= s.last; ++k) {
            bits.fill();
            const int v = bits.symbol(ac);
            int run = v >> 4, fresh = 0;
            if (v & 15) {
                fresh = bits.bit() ? one : -one;
            } else if (run != 15) {
                empty = 1 << run;
                if (run) empty += bits.take(run);
                break;
            }
            do {
                int16_t& at = c[kPlace[static_cast<std::size_t>(k)]];
                if (at) refine(at);
                else if (--run < 0) break;
            } while (++k <= s.last);
            if (fresh) put(s, k, fresh, strayed, c);
        }
    }
    if (empty) {
        for (; k <= s.last; ++k)
            if (int16_t& at = c[kPlace[static_cast<std::size_t>(k)]]) refine(at);
        --empty;
    }
}

/// MCUs `from` to `to`; false when the data did not reach to the end. `reached`: the last MCU it did.
bool run(Bits& shared, const Picture& p, const Scan& s, const Extent& e, State& state, int64_t from, int64_t to, bool fresh, bool dry, const Coefficients& out, int64_t& reached, bool* strayed) {
    Bits bits = shared;
    struct Part { const Blocks* blocks; int h, v; const Huffman *dc, *ac; };
    std::array<Part, 4> parts{};
    const std::size_t n = static_cast<std::size_t>(s.count);
    for (std::size_t i = 0; i < n; ++i) {
        const Component& c = p.components[static_cast<std::size_t>(s.component[i])];
        parts[i] = {&out[static_cast<std::size_t>(s.component[i])], n > 1 ? c.h : 1, n > 1 ? c.v : 1, s.dc[i].get(), s.ac[i].get()};
    }
    int64_t m = from;
    while (m < to) {
        const int row = static_cast<int>(m / e.across);
        int x = static_cast<int>(m % e.across);
        const int stop = static_cast<int>(std::min<int64_t>(e.across, x + (to - m)));
        std::array<std::array<int16_t*, 4>, 4> lines{};
        for (std::size_t i = 0; i < n; ++i)
            for (int v = 0; v < parts[i].v; ++v) lines[i][static_cast<std::size_t>(v)] = parts[i].blocks->row(row * parts[i].v + v);
        for (; x < stop; ++x, ++m) {
            if (dry && !fresh) { shared = bits; return false; }
            if (!dry) reached = m;
            if (state.empty && !s.high) {  // on past those with nothing in them
                const int past = std::min(state.empty, stop - x) - 1;
                state.empty -= past + 1;
                x += past;
                m += past;
                reached = m;
                continue;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const Part& part = parts[i];
                for (int v = 0; v < part.v; ++v) {
                    int16_t* c = lines[i][static_cast<std::size_t>(v)] + static_cast<std::ptrdiff_t>(x) * part.h * 64;
                    for (int h = 0; h < part.h; ++h, c += 64) {
                        if (fresh) std::memset(c, 0, 128);
                        if (dry) continue;
                        if (!p.progressive) {
                            readBlock(bits, *part.dc, *part.ac, state.before[i], c);
                        } else if (s.first) {
                            if (s.high) refineBand(bits, s, state.empty, strayed, c);
                            else readBand(bits, s, state.empty, strayed, c);
                        } else {
                            bits.fill();
                            if (s.high) {
                                if (bits.bit()) c[0] = static_cast<int16_t>(c[0] | 1 << s.low);
                            } else {
                                if (const int b = bits.symbol(*part.dc)) state.before[i] = wrap(state.before[i], bits.number(b));
                                c[0] = static_cast<int16_t>(static_cast<uint32_t>(state.before[i]) << s.low);
                            }
                        }
                    }
                }
            }
            dry = dry || bits.overdrawn();
        }
    }
    shared = bits;
    return !dry;
}

} // namespace

std::vector<std::size_t> intervals(const uint8_t* data, std::size_t size, const Picture& picture, const Scan& scan) {
    std::vector<std::size_t> starts;
    if (!scan.interval) return starts;
    const int64_t n = (extent(picture, scan).count + scan.interval - 1) / scan.interval;
    if (n < 2 || static_cast<uint64_t>(n) > size / 2) return starts;
    starts.reserve(static_cast<std::size_t>(n));
    starts.push_back(scan.start);
    for (std::size_t at = scan.start; static_cast<int64_t>(starts.size()) < n;) {
        if (nextMarker(data, size, at) != 0xd0 + static_cast<int>((starts.size() - 1) & 7)) return {};
        starts.push_back(at);
    }
    return starts;
}

void readInterval(const uint8_t* data, std::size_t size, std::size_t at, const Picture& picture, const Scan& scan, int64_t from, int64_t count, bool fresh, const Coefficients& out) {
    Bits bits(data + std::min(at, size), data + size, false);
    State state;
    int64_t reached = 0;
    run(bits, picture, scan, extent(picture, scan), state, from, from + count, fresh, false, out, reached, nullptr);
}

int readScan(const uint8_t* data, std::size_t size, const Picture& picture, const Scan& scan, bool fresh, const Coefficients& out, RowWatch* watch, bool* strayed) {
    const Extent e = extent(picture, scan);
    const int64_t each = scan.interval ? scan.interval : e.count, inRow = int64_t{e.across} * e.rows;
    std::size_t at = scan.start;
    if (at > size) {
        // Past the end there are ends of image, which a cut header may end in the midst of.
        static constexpr uint8_t kEnd[]{0xd9, 0xff, 0xd9};
        data = kEnd + (~(at - size) & 1);
        size = 2;
        at = 0;
    }
    int marker = 0, expected = 0;  // one that was met and is not dealt with yet
    bool dry = false;
    int64_t reached = 0;
    for (int64_t from = 0; from < e.count; from += each) {
        if (from) {
            if (!marker) marker = nextMarker(data, size, at);
            // Not the restart that is due: a later one is waited for, an earlier
            // one or nonsense passed over, one far off taken for it.
            while (marker) {
                const int off = (marker - 0xd0 - expected) & 7;
                if (marker >= 0xc0 && (marker < 0xd0 || marker > 0xd7 || off == 1 || off == 2)) break;
                marker = marker >= 0xc0 && off != 7 && off != 6 ? 0 : nextMarker(data, size, at);
            }
            expected = (expected + 1) & 7;
            if (!marker) dry = false;
        }
        Bits bits(data + at, data + size, marker != 0);
        State state;
        const int64_t to = std::min(e.count, from + each);
        for (int64_t m = from; m < to;) {  // by the picture's rows, for those who follow
            const int row = static_cast<int>(m / inRow);
            const int64_t end = std::min(to, (row + 1) * inRow);
            if (watch && m % inRow == 0) watch->before(row);
            dry = !run(bits, picture, scan, e, state, m, end, fresh, dry, out, reached, strayed);
            if (watch && (end % inRow == 0 || end == e.count)) watch->after(row);
            m = end;
        }
        // With no restart to come there is no more: neither behind the end, nor any other scan's marker.
        if (dry && !fresh && (!scan.interval || (marker >= 0xc0 && (marker < 0xd0 || marker > 0xd7)))) break;
        if (!marker) {
            at = static_cast<std::size_t>(bits.at() - data);
            if (bits.stopped()) marker = nextMarker(data, size, at);
        }
    }
    return static_cast<int>(reached / inRow);
}

} // namespace broimage::detail::jpeg
