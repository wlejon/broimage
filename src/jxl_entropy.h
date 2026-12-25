#pragma once
// Internal: JPEG XL's bits and its entropy coder (ISO/IEC 18181-1, annex C):
// numbers in clustered contexts, each cluster an ANS or a prefix code, with
// copies of what went before.
//
// The decoder's parts throw jxl::Error for a stream that breaks the rules;
// decode_jxl.cpp catches it. Nothing past the end is read: it reads as zeros,
// which over() tells of.

#include "half.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace broimage::detail::jxl {

struct Error { const char* why; };
[[noreturn]] inline void bad(const char* why) { throw Error{why}; }
inline void need(bool ok, const char* why) { if (!ok) bad(why); }

inline int ceil_log2(uint64_t v) { return v <= 1 ? 0 : std::bit_width(v - 1); }
inline int32_t unpack_signed(uint32_t v) { return int32_t((v >> 1) ^ (~(v & 1) + 1)); }

/// One of the four ways a U32 is stored: so many bits, and what is added.
struct Way { int bits; uint32_t add; };
constexpr Way is(uint32_t v) { return {0, v}; }

class Bits {
public:
    Bits() = default;
    Bits(const uint8_t* data, std::size_t size) : begin_(data), p_(data), end_(data + size) {}

    /// The next n bits (at most 32), low bit first.
    uint32_t peek(int n) {
        while (have_ <= 56) {
            if (p_ < end_) buf_ |= uint64_t(*p_++) << have_;
            else ++past_;
            have_ += 8;
        }
        return uint32_t(buf_ & ((uint64_t(1) << n) - 1));
    }
    void skip(int n) { buf_ >>= n; have_ -= n; }
    uint32_t read(int n) {
        const uint32_t v = peek(n);
        skip(n);
        return v;
    }
    bool flag() { return read(1) != 0; }
    uint32_t u32(Way a, Way b, Way c, Way d) {
        const Way ways[4] = {a, b, c, d};
        const Way w = ways[read(2)];
        return read(w.bits) + w.add;
    }
    uint64_t u64() {
        switch (read(2)) {
        case 0: return 0;
        case 1: return 1 + read(4);
        case 2: return 17 + read(8);
        default: break;
        }
        uint64_t v = read(12);
        for (int shift = 12; flag(); shift += 8) {
            if (shift == 60) return v | uint64_t(read(4)) << 60;
            v |= uint64_t(read(8)) << shift;
        }
        return v;
    }
    uint32_t enumeration() { return u32(is(0), is(1), {4, 2}, {6, 18}); }
    float f16() {
        const uint32_t h = read(16);
        need((h >> 10 & 31) != 31, "JPEG XL: a number that is none");
        return half_to_float(uint16_t(h));
    }

    std::size_t at() const { return (std::size_t(p_ - begin_) + past_) * 8 - std::size_t(have_); }  // bits read
    void align() { read(int((8 - (at() & 7)) & 7)); }
    bool over() const { return std::size_t(have_) < past_ * 8; }
    void check() const { need(!over(), "JPEG XL: the data ends too soon"); }

private:
    const uint8_t* begin_ = nullptr;
    const uint8_t* p_ = nullptr;
    const uint8_t* end_ = nullptr;
    uint64_t buf_ = 0;
    int have_ = 0;
    std::size_t past_ = 0;
};

/// How a token stands for a number: small ones themselves, larger ones as
/// their size and a few of their bits, the rest following.
struct Split { uint32_t exponent = 0, msb = 0, lsb = 0; };

struct Prefix {
    std::array<uint32_t, 512> fast{};  // length << 16 | symbol; 0 where the code is longer
    std::array<uint16_t, 16> count{};
    std::vector<uint16_t> sorted;
    int only = 0;  // the symbol that takes no bits, or -1
    void build(const std::vector<uint8_t>& lengths);
    uint32_t read(Bits& b) const;
};

struct Alias { uint16_t cutoff, right, freq0, freq1; uint32_t offset; };

struct Cluster {
    Split split;
    Prefix prefix;
    std::vector<Alias> alias;
};

struct Code {
    bool copies = false, prefix = false;
    uint32_t min_symbol = 0, min_length = 0;
    Split length;
    int log_alpha = 0;
    std::vector<uint8_t> map;  // context -> cluster; with copies, one more for distances
    std::vector<Cluster> clusters;
};

Code read_code(Bits& b, std::size_t contexts, bool copies_allowed = true);
/// Which of a few codes each context uses; how many there are is returned.
std::size_t read_context_map(Bits& b, std::vector<uint8_t>& map);

/// The numbers of one stream. `code` and `b` must outlive it.
class Numbers {
public:
    /// `width` is the picture's, for distances told as places near by; 0 for none.
    Numbers(const Code& code, Bits& b, uint32_t width = 0)
        : c_(code), b_(b), width_(width), state_(code.prefix ? 0 : b.read(32)) {}
    uint32_t read(std::size_t context) { return in_cluster(c_.map[context]); }
    uint32_t in_cluster(uint32_t cluster) {
        if (copy_) {
            --copy_;
            return keep(from_ < count_ ? window_[from_++ & (kWindow - 1)] : (++from_, 0u));
        }
        const uint32_t t = symbol(c_.clusters[cluster]);
        if (c_.copies && t >= c_.min_symbol) {
            begin_copy(t);
            return in_cluster(cluster);
        }
        const uint32_t v = whole(c_.clusters[cluster].split, t);
        return c_.copies ? keep(v) : v;
    }
    /// At the end: the coder must be back where it started.
    void finish() const {
        b_.check();
        need(c_.prefix || state_ == 0x130000, "JPEG XL: entropy-coded data does not check out");
    }

private:
    static constexpr std::size_t kWindow = std::size_t(1) << 20;
    uint32_t symbol(const Cluster& k) {
        if (c_.prefix) return k.prefix.read(b_);
        const uint32_t low = state_ & 4095;
        const int entry = 12 - c_.log_alpha;
        const uint32_t i = low >> entry, pos = low & ((1u << entry) - 1);
        const Alias& a = k.alias[i];
        const bool right = pos >= a.cutoff;
        state_ = (right ? a.freq1 : a.freq0) * (state_ >> 12) + pos + (right ? a.offset : 0);
        if (state_ < 1u << 16) state_ = state_ << 16 | b_.read(16);
        return right ? a.right : i;
    }
    uint32_t whole(const Split& s, uint32_t token) {
        if (token < 1u << s.exponent) return token;
        const uint32_t kept = s.msb + s.lsb;
        const int n = int((s.exponent - kept + ((token - (1u << s.exponent)) >> kept)) & 31);
        const uint32_t low = token & ((1u << s.lsb) - 1);
        token >>= s.lsb;
        const uint32_t high = 1u << s.msb | (token & ((1u << s.msb) - 1));
        const uint32_t rest = b_.read(n);
        return (high << n | rest) << s.lsb | low;
    }
    uint32_t keep(uint32_t v) {
        if (window_.size() < kWindow) window_.push_back(v);
        else window_[count_ & (kWindow - 1)] = v;
        ++count_;
        return v;
    }
    void begin_copy(uint32_t token);

    const Code& c_;
    Bits& b_;
    uint32_t width_, state_, copy_ = 0;
    std::size_t count_ = 0, from_ = 0;
    std::vector<uint32_t> window_;
};

/// An order of `size` things, the first `skip` of them in place.
std::vector<uint32_t> read_permutation(Numbers& numbers, uint32_t size, uint32_t skip);

} // namespace broimage::detail::jxl
