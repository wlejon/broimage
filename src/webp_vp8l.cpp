// WebP's lossless pictures (VP8L): Huffman codes chosen by place, copies from
// pixels already read, a cache of late colours, and up to four transforms
// undone in turn. One thread reads, another follows undoing the transforms.

#include "decode_webp.h"

#include "parallel.h"
#include "webp_vp8l_transforms.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <thread>
#include <vector>

namespace broimage::detail {
namespace {

constexpr int kLiterals = 256, kLengths = 24, kDistances = 40;
constexpr int kMaxCodeLength = 15, kRootBits = 8, kPackedBits = 10;
constexpr int kRowsAtOnce = 16;

inline int parts(int size, int bits) { return (size + (1 << bits) - 1) >> bits; }

// ---- Bits ------------------------------------------------------------------

/// Least bit first. Past the end come zeros, and past_end() says so.
class Bits {
public:
    Bits(const uint8_t* data, std::size_t size) : begin_(data), p_(data), end_(data + size), limit_(std::max<std::size_t>(size, 8) * 8) {}

    /// At least 56 bits to look at.
    void fill() {
        if (end_ - p_ >= 8) [[likely]] {
            uint64_t v;
            std::memcpy(&v, p_, 8);
            if constexpr (std::endian::native == std::endian::big) {
                uint64_t r = 0;
                for (int i = 0; i < 8; ++i) r = r << 8 | ((v >> (8 * i)) & 255);
                v = r;
            }
            held_ |= v << count_;
            p_ += (63 - count_) >> 3;
            count_ |= 56;
        } else {
            for (; count_ <= 56; count_ += 8) {
                if (p_ < end_) held_ |= uint64_t{*p_++} << count_;
                else { held_ &= (uint64_t{1} << count_) - 1; ++beyond_; }
            }
        }
    }
    uint64_t peek() const { return held_; }
    void skip(int n) { held_ >>= n; count_ -= n; }
    int read(int n) {
        fill();
        const int v = static_cast<int>(held_ & ((1u << n) - 1));
        skip(n);
        return v;
    }
    bool past_end() const { return beyond_ && (static_cast<std::size_t>(p_ - begin_) + beyond_) * 8 - static_cast<std::size_t>(count_) > limit_; }

private:
    const uint8_t *begin_, *p_, *end_;
    std::size_t limit_, beyond_ = 0;
    uint64_t held_ = 0;
    int count_ = 0;
};

// ---- Huffman codes ---------------------------------------------------------

struct Entry {
    uint16_t value;
    uint8_t bits;
    uint8_t more;  // bits of a second look, at entry `value` on
};
struct Code {
    const Entry* at = nullptr;
    uint32_t mask = 0;
};

inline int symbol(const Code& code, Bits& bits) {
    Entry e = code.at[bits.peek() & code.mask];
    bits.skip(e.bits);
    if (e.more) {
        e = code.at[e.value + (bits.peek() & ((1u << e.more) - 1))];
        bits.skip(e.bits);
    }
    return e.value;
}

/// Pieces of memory handed out and all let go together.
template <class T>
class Pool {
public:
    T* take(std::size_t n) {
        if (left_ < n) {
            left_ = std::max<std::size_t>(n, next_);
            next_ = std::min<std::size_t>(next_ * 2, 65536);
            blocks_.push_back(std::make_unique_for_overwrite<T[]>(left_));
            at_ = blocks_.back().get();
        }
        T* const p = at_;
        at_ += n;
        left_ -= n;
        return p;
    }

private:
    std::vector<std::unique_ptr<T[]>> blocks_;
    T* at_ = nullptr;
    std::size_t left_ = 0, next_ = 1024;
};

/// The table of a code given its lengths. False when they make no whole code.
/// One symbol alone takes no bits, whatever its length says.
bool buildCode(const uint8_t* lengths, int n, int rootBits, Pool<Entry>& pool, Code& out, int* longest = nullptr) {
    std::array<int, kMaxCodeLength + 2> count{}, start{};
    for (int i = 0; i < n; ++i) ++count[lengths[i]];
    const int used = n - count[0];
    if (!used) return false;
    count[0] = 0;
    if (used == 1) {
        Entry* const e = pool.take(1);
        *e = {static_cast<uint16_t>(std::find_if(lengths, lengths + n, [](uint8_t l) { return l != 0; }) - lengths), 0, 0};
        out = {e, 0};
        if (longest) *longest = 0;
        return true;
    }
    int open = 1, most = 0;
    for (int l = 1; l <= kMaxCodeLength; ++l) {
        open = open * 2 - count[l];
        if (open < 0) return false;
        if (count[l]) most = l;
        start[l + 1] = (start[l] + count[l]) << 1;
    }
    if (open) return false;
    if (longest) *longest = most;

    const int root = std::min(rootBits, most);
    // Reversed codes, and for those too long for the first look how long the rest goes.
    std::array<uint8_t, 1 << kRootBits> rest{};
    thread_local std::vector<uint16_t> codes;
    codes.resize(static_cast<std::size_t>(n));
    std::size_t size = std::size_t{1} << root;
    for (int i = 0; i < n; ++i) {
        const int l = lengths[i];
        if (!l) continue;
        uint32_t v = static_cast<uint32_t>(start[l]++), r = 0;
        for (int b = 0; b < l; ++b) { r = r << 1 | (v & 1); v >>= 1; }
        codes[i] = static_cast<uint16_t>(r);
        if (l > root) {
            uint8_t& m = rest[r & ((1u << root) - 1)];
            const uint8_t need = static_cast<uint8_t>(l - root);
            if (need > m) { size += (std::size_t{1} << need) - (m ? std::size_t{1} << m : 0); m = need; }
        }
    }
    Entry* const table = pool.take(size);
    std::size_t next = std::size_t{1} << root;
    for (int i = 0; i < 1 << root; ++i)
        if (rest[i]) { table[i] = {static_cast<uint16_t>(next), static_cast<uint8_t>(root), rest[i]}; next += std::size_t{1} << rest[i]; }
    for (int i = 0; i < n; ++i) {
        const int l = lengths[i];
        if (!l) continue;
        const uint32_t r = codes[i];
        if (l <= root) {
            for (uint32_t k = r; k < 1u << root; k += 1u << l) table[k] = {static_cast<uint16_t>(i), static_cast<uint8_t>(l), 0};
        } else {
            const Entry link = table[r & ((1u << root) - 1)];
            for (uint32_t k = r >> root; k < 1u << link.more; k += 1u << (l - root)) table[link.value + k] = {static_cast<uint16_t>(i), static_cast<uint8_t>(l - root), 0};
        }
    }
    out = {table, (1u << root) - 1};
    return true;
}

/// The five codes in use at one place, and the short ways past them.
struct Packed {
    uint32_t value;  // a pixel, or a symbol that is none
    uint16_t bits;
    uint16_t pixel;
};
struct Group {
    enum Kind : uint8_t { Plain, OneColour, OneButGreen, AllAtOnce } kind = Plain;
    uint32_t colour = 0;   // all of it, or all but its green
    uint32_t packedMask = 0;
    const Packed* packed = nullptr;
    Code green, red, blue, alpha, distance;
};

// ---- The picture -----------------------------------------------------------

constexpr std::array<uint8_t, 120> kNear{
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a,
    0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03,
    0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
    0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41,
    0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70};

/// A copy's length or distance: the symbol says how large, bits that follow which.
inline int amount(int symbol, Bits& bits) {
    if (symbol < 4) return symbol + 1;
    const int extra = (symbol - 2) >> 1;
    return ((2 + (symbol & 1)) << extra) + bits.read(extra) + 1;
}

/// How many pixels back: the first 120 are places near by, above and to the left.
inline int stepsBack(int amount, int width) {
    if (amount > static_cast<int>(kNear.size())) return amount - static_cast<int>(kNear.size());
    const int near = kNear[static_cast<std::size_t>(amount - 1)];
    return std::max(1, (near >> 4) * width + 8 - (near & 15));
}

inline void copyPixels(uint32_t* to, int back, int n) {
    const uint32_t* const from = to - back;
    if (back >= n) std::memcpy(to, from, static_cast<std::size_t>(n) * 4);
    else if (back == 1) std::fill_n(to, n, *from);
    else for (int i = 0; i < n; ++i) to[i] = from[i];
}

class Reader {
public:
    Reader(const uint8_t* data, std::size_t size) : bits(data, size) {}

    Bits bits;
    std::vector<LosslessTransform> transforms;
    int width = 0, height = 0;  // of the pixels as stored, maybe several to one

    /// The transforms and codes ahead of a picture of this size.
    bool header(int w, int h) {
        unsigned seen = 0;
        while (bits.read(1)) {
            LosslessTransform t;
            t.kind = static_cast<LosslessTransform::Kind>(bits.read(2));
            if (seen & (1u << t.kind)) return false;
            seen |= 1u << t.kind;
            t.width = w;
            if (t.kind == LosslessTransform::Predictor || t.kind == LosslessTransform::Colour) {
                t.bits = bits.read(3) + 2;
                if (!inner(parts(w, t.bits), parts(h, t.bits), t.data)) return false;
            } else if (t.kind == LosslessTransform::Palette) {
                const int colours = bits.read(8) + 1;
                t.bits = colours > 16 ? 0 : colours > 4 ? 1 : colours > 2 ? 2 : 3;
                if (!inner(colours, 1, t.data)) return false;
                for (int i = 1; i < colours; ++i) t.data[i] = addPixels(t.data[i], t.data[i - 1]);
                t.data.resize(std::size_t{1} << (8 >> t.bits), 0);
                w = parts(w, t.bits);
            }
            transforms.push_back(std::move(t));
        }
        width = w;
        height = h;
        return codes(true);
    }

    /// The pixels, `rows` told each time a few more rows are there.
    template <class Rows>
    bool pixels(uint32_t* const data, Rows rows) {
        uint32_t *p = data, *cached = data;
        uint32_t* const end = data + static_cast<std::size_t>(width) * height;
        int x = 0, y = 0, told = 0;
        const Group* group = groups_.data();
        const int mask = placeBits_ ? (1 << placeBits_) - 1 : ~0;
        const auto at = [&] { return &groups_[place_.empty() ? 0 : place_[static_cast<std::size_t>(placeWidth_) * (y >> placeBits_) + (x >> placeBits_)]]; };
        const auto newRow = [&] {
            if (y - told >= kRowsAtOnce) { rows(y); told = y; }
            return !bits.past_end();
        };
        while (p < end) {
            if (!(x & mask)) group = at();
            int code;
            if (group->kind == Group::OneColour) {
                *p++ = group->colour;
                if (++x == width) { x = 0; ++y; if (!newRow()) return false; }
                continue;
            }
            bits.fill();
            if (group->kind == Group::AllAtOnce) {
                const Packed e = group->packed[bits.peek() & group->packedMask];
                bits.skip(e.bits);
                if (e.pixel) {
                    *p++ = e.value;
                    if (++x == width) { x = 0; ++y; if (!newRow()) return false; }
                    continue;
                }
                code = static_cast<int>(e.value);
            } else {
                code = symbol(group->green, bits);
            }
            if (code < kLiterals) {
                if (group->kind == Group::OneButGreen) {
                    *p++ = group->colour | static_cast<uint32_t>(code) << 8;
                } else {
                    const uint32_t red = static_cast<uint32_t>(symbol(group->red, bits)), blue = static_cast<uint32_t>(symbol(group->blue, bits));
                    bits.fill();
                    const uint32_t alpha = static_cast<uint32_t>(symbol(group->alpha, bits));
                    *p++ = alpha << 24 | red << 16 | static_cast<uint32_t>(code) << 8 | blue;
                }
                if (++x == width) { x = 0; ++y; if (!newRow()) return false; }
            } else if (code < kLiterals + kLengths) {
                const int n = amount(code - kLiterals, bits);
                bits.fill();
                const int back = stepsBack(amount(symbol(group->distance, bits), bits), width);
                if (p - data < back || end - p < n) return false;
                copyPixels(p, back, n);
                p += n;
                x += n;
                if (x >= width) {
                    y += x / width;
                    x %= width;
                    if (!newRow()) return false;
                }
                if (x & mask && p < end) group = at();
            } else {
                // Only a green code of a picture with a cache has such symbols.
                while (cached < p) keep(*cached++);
                *p++ = cache_[static_cast<std::size_t>(code - kLiterals - kLengths)];
                if (++x == width) { x = 0; ++y; if (!newRow()) return false; }
            }
        }
        if (bits.past_end()) return false;
        rows(height);
        return true;
    }

private:
    std::vector<Group> groups_;
    std::vector<uint16_t> place_;  // which group, by blocks
    int placeBits_ = 0, placeWidth_ = 0, cacheBits_ = 0;
    std::vector<uint32_t> cache_;
    Pool<Entry> entries_;
    Pool<Packed> packed_;

    void keep(uint32_t colour) { cache_[(colour * 0x1e35a7bdu) >> (32 - cacheBits_)] = colour; }

    /// A small picture the big one is told with.
    bool inner(int w, int h, std::vector<uint32_t>& out) {
        Reader r(nullptr, 0);
        r.bits = bits;
        r.width = w;
        r.height = h;
        if (!r.codes(false)) return false;
        out.resize(static_cast<std::size_t>(w) * h);
        const bool ok = r.pixels(out.data(), [](int) {});
        bits = r.bits;
        return ok;
    }

    bool codes(bool places) {
        cacheBits_ = 0;
        if (bits.read(1)) {
            cacheBits_ = bits.read(4);
            if (cacheBits_ < 1 || cacheBits_ > 11) return false;
        }
        std::size_t count = 1;
        std::vector<int> used;  // a group's number in groups_, or -1
        if (places && bits.read(1)) {
            placeBits_ = bits.read(3) + 2;
            placeWidth_ = parts(width, placeBits_);
            std::vector<uint32_t> which;
            if (!inner(placeWidth_, parts(height, placeBits_), which)) return false;
            uint32_t most = 0;
            for (uint32_t& v : which) most = std::max(most, v = (v >> 8) & 0xffff);
            count = most + 1;
            used.assign(count, -1);
            place_.resize(which.size());
            int n = 0;
            for (std::size_t i = 0; i < which.size(); ++i) {
                int& u = used[which[i]];
                if (u < 0) u = n++;
                place_[i] = static_cast<uint16_t>(u);
            }
            groups_.resize(static_cast<std::size_t>(n));
        } else {
            used.assign(1, 0);
            groups_.resize(1);
        }
        if (bits.past_end()) return false;
        if (cacheBits_) cache_.assign(std::size_t{1} << cacheBits_, 0);
        const int greens = kLiterals + kLengths + (cacheBits_ ? 1 << cacheBits_ : 0);
        std::vector<uint8_t> lengths(static_cast<std::size_t>(greens));
        Pool<Entry> thrown;  // of groups no place uses; read all the same
        for (std::size_t i = 0; i < count; ++i) {
            Group idle;
            Group& g = used[i] < 0 ? idle : groups_[static_cast<std::size_t>(used[i])];
            Pool<Entry>& pool = used[i] < 0 ? thrown : entries_;
            int longest[5];
            if (!code(greens, lengths, pool, g.green, longest[0]) || !code(256, lengths, pool, g.red, longest[1]) || !code(256, lengths, pool, g.blue, longest[2]) ||
                !code(256, lengths, pool, g.alpha, longest[3]) || !code(kDistances, lengths, pool, g.distance, longest[4])) return false;
            if (used[i] < 0) { thrown = {}; continue; }
            const int all = longest[0] + longest[1] + longest[2] + longest[3];
            if (all == longest[0]) {
                g.kind = Group::OneButGreen;
                g.colour = static_cast<uint32_t>(g.alpha.at->value) << 24 | static_cast<uint32_t>(g.red.at->value) << 16 | g.blue.at->value;
                if (!all && g.green.at->value < kLiterals) { g.kind = Group::OneColour; g.colour |= static_cast<uint32_t>(g.green.at->value) << 8; }
            } else if (all <= kPackedBits) {
                g.kind = Group::AllAtOnce;
                pack(g, all);
            }
        }
        return true;
    }

    void pack(Group& g, int all) {
        Packed* const table = packed_.take(std::size_t{1} << all);
        g.packed = table;
        g.packedMask = (1u << all) - 1;
        for (uint32_t i = 0; i <= g.packedMask; ++i) {
            uint32_t v = i;
            int taken = 0;
            const auto next = [&](const Code& c) {
                Entry e = c.at[v & c.mask];
                int n = e.bits;
                if (e.more) { e = c.at[e.value + ((v >> n) & ((1u << e.more) - 1))]; n += e.bits; }
                v >>= n;
                taken += n;
                return static_cast<uint32_t>(e.value);
            };
            const uint32_t green = next(g.green);
            if (green >= static_cast<uint32_t>(kLiterals)) { table[i] = {green, static_cast<uint16_t>(taken), 0}; continue; }
            const uint32_t red = next(g.red), blue = next(g.blue), alpha = next(g.alpha);
            table[i] = {alpha << 24 | red << 16 | green << 8 | blue, static_cast<uint16_t>(taken), 1};
        }
    }

    bool code(int n, std::vector<uint8_t>& lengths, Pool<Entry>& pool, Code& out, int& longest) {
        std::fill(lengths.begin(), lengths.end(), uint8_t{0});
        if (bits.read(1)) {  // one symbol or two, named
            const bool two = bits.read(1);
            const int first = bits.read(bits.read(1) ? 8 : 1);
            // A distance has 40 symbols. One named that it has not is passed over.
            std::array<uint8_t, 256> named{};
            named[static_cast<std::size_t>(first)] = 1;
            if (two) named[static_cast<std::size_t>(bits.read(8))] = 1;
            return !bits.past_end() && buildCode(named.data(), std::min(n, 256), kRootBits, pool, out, &longest);
        }
        static constexpr std::array<uint8_t, 19> kOrder{17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        std::array<uint8_t, 19> first{};
        const int given = bits.read(4) + 4;
        for (int i = 0; i < given; ++i) first[kOrder[static_cast<std::size_t>(i)]] = static_cast<uint8_t>(bits.read(3));
        Pool<Entry> own;
        Code of;
        if (!buildCode(first.data(), 19, 7, own, of)) return false;
        int left = n;
        if (bits.read(1)) {
            left = 2 + bits.read(2 + 2 * bits.read(3));
            if (left > n) return false;
        }
        int last = 8;
        for (int i = 0; i < n && left > 0; --left) {
            bits.fill();
            const int l = symbol(of, bits);
            if (l < 16) {
                lengths[static_cast<std::size_t>(i++)] = static_cast<uint8_t>(l);
                if (l) last = l;
            } else {
                const int times = l == 16 ? 3 + bits.read(2) : l == 17 ? 3 + bits.read(3) : 11 + bits.read(7);
                if (i + times > n) return false;
                std::fill_n(lengths.begin() + i, times, static_cast<uint8_t>(l == 16 ? last : 0));
                i += times;
            }
        }
        return !bits.past_end() && buildCode(lengths.data(), n, kRootBits, pool, out, &longest);
    }
};

/// Reads the picture and hands its rows on, the transforms undone, a few at a
/// time and in order: out(first, count, pixels).
template <class Out>
bool picture(Reader& r, int width, int height, Out out) {
    const std::size_t size = static_cast<std::size_t>(r.width) * r.height;
    const auto stored = std::make_unique_for_overwrite<uint32_t[]>(size);
    LosslessUndo undo(r.transforms, width);
    const auto finish = [&](int from, int to) {
        for (int y = from; y < to; y += kRowsAtOnce) {
            const int n = std::min(kRowsAtOnce, to - y);
            out(y, n, undo.rows(stored.get() + static_cast<std::size_t>(r.width) * y, y, n));
        }
    };
    if (static_cast<std::size_t>(width) * height < 65536 || threads_for(2) < 2) {
        int done = 0;
        return r.pixels(stored.get(), [&](int y) { finish(done, y); done = y; });
    }
    Progress read;
    std::thread behind;
    try {
        behind = std::thread([&] {
            for (int y = 0; y < height;) {
                const int to = std::min(height, y + kRowsAtOnce);
                if (!read.wait(to)) return;
                finish(y, to);
                y = to;
            }
        });
    } catch (const std::system_error&) {
        int done = 0;
        return r.pixels(stored.get(), [&](int y) { finish(done, y); done = y; });
    }
    const bool ok = r.pixels(stored.get(), [&](int y) { read.reach(y); });
    if (!ok) read.give_up();
    behind.join();
    return ok;
}

} // namespace

bool vp8l_info(const uint8_t* data, std::size_t size, int& width, int& height, bool& alpha) {
    if (size < 5 || data[0] != 0x2f || data[4] >> 5) return false;
    const uint32_t v = static_cast<uint32_t>(data[1]) | static_cast<uint32_t>(data[2]) << 8 | static_cast<uint32_t>(data[3]) << 16 | static_cast<uint32_t>(data[4]) << 24;
    width = static_cast<int>(v & 0x3fff) + 1;
    height = static_cast<int>((v >> 14) & 0x3fff) + 1;
    alpha = (v >> 28) & 1;
    return true;
}

bool vp8l_decode(const uint8_t* data, std::size_t size, uint8_t* rgba, std::size_t stride) {
    int width = 0, height = 0;
    bool alpha = false;
    if (!vp8l_info(data, size, width, height, alpha)) return false;
    Reader r(data, size);
    r.bits.read(20);
    r.bits.read(20);
    return r.header(width, height) && picture(r, width, height, [&](int y, int n, const uint32_t* rows) {
        for (int k = 0; k < n; ++k) pixelsToRgba(rows + static_cast<std::size_t>(k) * width, width, rgba + (static_cast<std::size_t>(y) + k) * stride);
    });
}

bool vp8l_decode_green(const uint8_t* data, std::size_t size, int width, int height, uint8_t* plane) {
    Reader r(data, size);
    return r.header(width, height) && picture(r, width, height, [&](int y, int n, const uint32_t* rows) {
        uint8_t* const to = plane + static_cast<std::size_t>(y) * width;
        for (std::size_t i = 0, all = static_cast<std::size_t>(n) * width; i < all; ++i) to[i] = static_cast<uint8_t>(rows[i] >> 8);
    });
}

} // namespace broimage::detail
