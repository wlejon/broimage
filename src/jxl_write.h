#pragma once
// Internal: what the JPEG XL writers share: bits, prefix codes stored as Brotli
// stores them, and numbers in clustered contexts.

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace broimage::detail::jxl_out {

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

int log_up(uint32_t v);

inline constexpr std::size_t kTokens = 96;
using Counts = std::array<uint64_t, kTokens>;

struct Prefix {
    std::array<uint8_t, kTokens> length{};
    std::array<uint16_t, kTokens> code{};
    void put(Writer& w, std::size_t symbol) const { w.put(code[symbol], length[symbol]); }
};

uint32_t alphabet(const Counts& counts);
void write_alphabet(Writer& w, uint32_t size);
/// A code for symbols that come so often; it is written too.
Prefix write_prefix(Writer& w, const Counts& counts);

/// A number: small ones whole, larger ones as their size and two bits, the rest beside.
struct Token { uint32_t symbol, rest; int bits; };
Token token_of(uint32_t v);
inline uint32_t packed_sign(int32_t v) { return v < 0 ? ~(uint32_t(v) << 1) : uint32_t(v) << 1; }
/// How token_of() cuts numbers, as a code tells it.
void write_split(Writer& w);

/// Codes for numbers in contexts, those alike under one.
struct Codes {
    std::vector<uint8_t> map;  // context -> code
    std::vector<Prefix> codes;
    void put(Writer& w, std::size_t context, uint32_t v) const {
        const Token t = token_of(v);
        codes[map[context]].put(w, t.symbol);
        w.put(t.rest, t.bits);
    }
};
Codes write_codes(Writer& w, const std::vector<Counts>& contexts);

/// The start of the codestream: the mark and the size.
void write_size(Writer& w, uint32_t width, uint32_t height);
/// The table of the frame's parts and the parts, after `head`. False when one is too long.
bool write_parts(Writer& head, const std::vector<std::vector<uint8_t>>& parts, std::vector<uint8_t>& out);

} // namespace broimage::detail::jxl_out
