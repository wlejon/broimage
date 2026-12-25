#pragma once
// Internal: prefix codes for the writers whose bits go least first (WebP's
// lossless form, and Deflate's).

#include <cstddef>
#include <cstdint>
#include <vector>

namespace broimage::detail {

struct LowBits {
    std::vector<uint8_t>& out;
    uint64_t held = 0;
    int count = 0;
    void put(uint32_t v, int n) {
        held |= uint64_t(v) << count;
        count += n;
        while (count >= 8) {
            out.push_back(uint8_t(held));
            held >>= 8;
            count -= 8;
        }
    }
    void align() { if (count) put(0, 8 - count); }
};

/// Code lengths for `freq`, none over `limit`; at least two symbols get one.
std::vector<uint8_t> code_lengths(const std::vector<uint32_t>& freq, int limit);
/// The codes of those lengths, their bits reversed.
std::vector<uint16_t> codes_of(const std::vector<uint8_t>& lengths);

} // namespace broimage::detail
