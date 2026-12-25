// What the JPEG XL writers share (jxl_write.h).

#include "jxl_write.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <numeric>
#include <queue>
#include <utility>

namespace broimage::detail::jxl_out {

int log_up(uint32_t v) { return v <= 1 ? 0 : std::bit_width(v - 1); }

namespace {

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

/// Bits that symbols coming so often take, and roughly those of telling the code.
double bits_of(const Counts& counts) {
    double all = 0, sum = 0;
    int used = 0;
    for (const uint64_t c : counts)
        if (c) {
            const double n = double(c);
            all += n;
            sum -= n * std::log2(n);
            ++used;
        }
    return used < 2 ? 0 : sum + all * std::log2(all) + 4 * used;
}
Counts joined(const Counts& a, const Counts& b) {
    Counts c;
    for (std::size_t i = 0; i < kTokens; ++i) c[i] = a[i] + b[i];
    return c;
}

} // namespace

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

Token token_of(uint32_t u) {
    if (u < 16) return {u, 0, 0};
    const int n = std::bit_width(u) - 1;
    return {16 + (uint32_t(n - 4) << 2) + (u >> (n - 2) & 3), u & ((1u << (n - 2)) - 1), n - 2};
}

void write_split(Writer& w) {
    w.put(4, 4);
    w.put(2, 3);
    w.put(0, 2);
}

Codes write_codes(Writer& w, const std::vector<Counts>& contexts) {
    constexpr std::size_t kMost = 64;
    const std::size_t n = contexts.size();
    Codes out;
    out.map.assign(n, 0);
    // Groups begun each by the context that fits those there are worst, till all fit well enough.
    std::vector<double> own(n), off(n, 0);
    std::vector<std::size_t> used;
    for (std::size_t i = 0; i < n; ++i) {
        own[i] = bits_of(contexts[i]);
        off[i] = double(std::accumulate(contexts[i].begin(), contexts[i].end(), uint64_t(0)));
        if (off[i] > 0) used.push_back(i);
    }
    std::vector<Counts> groups;
    std::vector<double> group_bits;
    while (!used.empty() && groups.size() < kMost) {
        const std::size_t worst = *std::max_element(used.begin(), used.end(), [&](std::size_t a, std::size_t b) { return off[a] < off[b]; });
        if (!groups.empty() && off[worst] < 48) break;
        const bool first = groups.empty();
        groups.push_back(contexts[worst]);
        group_bits.push_back(own[worst]);
        for (const std::size_t i : used) {
            const double d = i == worst ? 0 : bits_of(joined(contexts[i], groups.back())) - own[i] - group_bits.back();
            off[i] = first ? d : std::min(off[i], d);
        }
        off[worst] = 0;
    }
    if (groups.empty()) groups.push_back(Counts{});
    // Each context to the group it lengthens least.
    std::vector<Counts> sums(groups.size(), Counts{});
    for (const std::size_t i : used) {
        std::size_t best = 0;
        double least = 0;
        for (std::size_t g = 0; g < groups.size(); ++g) {
            const double d = bits_of(joined(contexts[i], groups[g])) - group_bits[g];
            if (!g || d < least) {
                least = d;
                best = g;
            }
        }
        out.map[i] = uint8_t(best);
        sums[best] = joined(sums[best], contexts[i]);
    }
    // Those nothing chose go; the rest are numbered as they come.
    std::vector<int> number(groups.size(), -1);
    std::vector<Counts> kept;
    for (std::size_t i = 0; i < n; ++i) {
        int& at = number[out.map[i]];
        if (at < 0) {
            at = int(kept.size());
            kept.push_back(sums[out.map[i]]);
        }
        out.map[i] = uint8_t(at);
    }

    w.flag(false);  // no copies
    if (n > 1) {
        w.flag(false);
        w.flag(true);  // each as its place among those used last
        std::vector<uint8_t> front(kept.size()), places;
        std::iota(front.begin(), front.end(), uint8_t(0));
        Counts counts{};
        for (const uint8_t m : out.map) {
            const auto at = std::find(front.begin(), front.end(), m);
            places.push_back(uint8_t(at - front.begin()));
            std::rotate(front.begin(), at, at + 1);
            ++counts[token_of(places.back()).symbol];
        }
        const Codes inner = write_codes(w, {counts});
        for (const uint8_t p : places) inner.put(w, 0, p);
    }
    w.flag(true);  // prefix codes
    for (std::size_t i = 0; i < kept.size(); ++i) write_split(w);
    for (const Counts& c : kept) write_alphabet(w, alphabet(c));
    for (const Counts& c : kept) out.codes.push_back(write_prefix(w, c));
    return out;
}

void write_size(Writer& w, uint32_t width, uint32_t height) {
    w.put(0x0AFF, 16);
    const auto side = [&](uint32_t v) {
        static constexpr int kBits[4] = {9, 13, 18, 30};
        int way = 0;
        while ((v - 1) >> kBits[way]) ++way;
        w.u32(way, v - 1, kBits[way]);
    };
    w.flag(false);
    side(height);
    w.put(0, 3);
    side(width);
}

bool write_parts(Writer& head, const std::vector<std::vector<uint8_t>>& parts, std::vector<uint8_t>& out) {
    head.flag(false);  // in order
    head.aligned();
    std::size_t all = 0;
    for (const auto& p : parts) {
        const std::size_t n = p.size();
        all += n;
        if (n >= std::size_t(4211712) + (1u << 30)) return false;
        if (n < 1024) head.u32(0, uint32_t(n), 10);
        else if (n < 17408) head.u32(1, uint32_t(n - 1024), 14);
        else if (n < 4211712) head.u32(2, uint32_t(n - 17408), 22);
        else head.u32(3, uint32_t(n - 4211712), 30);
    }
    out = std::move(head.aligned());
    out.reserve(out.size() + all);
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return true;
}

} // namespace broimage::detail::jxl_out
