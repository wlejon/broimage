// Prefix codes, made (prefix_code.h).

#include "prefix_code.h"

#include <algorithm>
#include <array>

namespace broimage::detail {

std::vector<uint8_t> code_lengths(const std::vector<uint32_t>& freq, int limit) {
    std::vector<uint64_t> f(freq.begin(), freq.end());
    std::size_t used = std::size_t(std::count_if(f.begin(), f.end(), [](uint64_t v) { return v != 0; }));
    for (std::size_t i = 0; used < 2 && i < f.size(); ++i)
        if (!f[i]) {
            f[i] = 1;
            ++used;
        }
    std::vector<uint8_t> out(f.size(), 0);
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < f.size(); ++i) if (f[i]) order.push_back(i);
    if (order.size() < 2) return out;
    const std::size_t leaves = order.size(), nodes = 2 * leaves - 1;
    for (;;) {
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return f[a] < f[b]; });
        // Two queues: the leaves in order, and the joined nodes, which come in order.
        std::vector<uint64_t> weight(nodes, 0);
        std::vector<std::size_t> parent(nodes, 0);
        for (std::size_t i = 0; i < leaves; ++i) weight[i] = f[order[i]];
        std::size_t leaf = 0, joined = leaves;
        for (std::size_t at = leaves; at < nodes; ++at)
            for (int k = 0; k < 2; ++k) {
                const std::size_t pick = leaf < leaves && (joined >= at || weight[leaf] <= weight[joined]) ? leaf++ : joined++;
                weight[at] += weight[pick];
                parent[pick] = at;
            }
        std::vector<int> depth(nodes, 0);
        for (std::size_t i = nodes - 1; i-- > 0;) depth[i] = depth[parent[i]] + 1;
        if (*std::max_element(depth.begin(), depth.begin() + std::ptrdiff_t(leaves)) <= limit) {
            for (std::size_t i = 0; i < leaves; ++i) out[order[i]] = uint8_t(depth[i]);
            return out;
        }
        for (uint64_t& v : f) if (v) v = v / 2 + 1;  // flatter, so shallower
    }
}

std::vector<uint16_t> codes_of(const std::vector<uint8_t>& lengths) {
    std::array<uint32_t, 17> count{}, next{};
    for (const uint8_t n : lengths) ++count[n];
    count[0] = 0;
    for (std::size_t b = 1; b <= 15; ++b) next[b + 1] = (next[b] + count[b]) << 1;
    std::vector<uint16_t> out(lengths.size(), 0);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        uint32_t v = lengths[i] ? next[lengths[i]]++ : 0, r = 0;
        for (int b = 0; b < lengths[i]; ++b) {
            r = r << 1 | (v & 1);
            v >>= 1;
        }
        out[i] = uint16_t(r);
    }
    return out;
}

} // namespace broimage::detail
