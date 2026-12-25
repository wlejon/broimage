// JPEG XL's entropy codes, read (jxl_entropy.h).

#include "jxl_entropy.h"

#include <algorithm>
#include <numeric>

namespace broimage::detail::jxl {

namespace {

constexpr uint32_t kRange = 4096;  // an ANS code's counts add up to this
constexpr char kBadCode[] = "JPEG XL: a broken entropy code";

// The 120 places near by that a copy may name, as WebP's: rows up << 4 | 8 - columns back.
constexpr std::array<uint8_t, 120> kNear{
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a,
    0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03,
    0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
    0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41,
    0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70};

uint32_t var_u8(Bits& b) {
    if (!b.flag()) return 0;
    const int n = int(b.read(3));
    return (1u << n) + b.read(n);
}

uint32_t var_u16(Bits& b) {
    if (!b.flag()) return 0;
    const int n = int(b.read(4));
    return (1u << n) + b.read(n);
}

Split read_split(Bits& b, int log_alpha) {
    Split s;
    s.exponent = b.read(ceil_log2(uint64_t(log_alpha) + 1));
    need(s.exponent <= uint32_t(log_alpha), kBadCode);
    if (s.exponent == uint32_t(log_alpha)) return s;
    s.msb = b.read(ceil_log2(uint64_t(s.exponent) + 1));
    need(s.msb <= s.exponent, kBadCode);
    s.lsb = b.read(ceil_log2(uint64_t(s.exponent) - s.msb + 1));
    need(s.msb + s.lsb <= s.exponent, kBadCode);
    return s;
}

// ---- Prefix codes, stored as Brotli stores them -----------------------------

void read_prefix(Bits& b, uint32_t alphabet, Prefix& out) {
    std::vector<uint8_t> len(alphabet, 0);
    const uint32_t kind = b.read(2);
    if (kind == 1) {
        const int bits = ceil_log2(alphabet);
        const uint32_t n = b.read(2) + 1;
        std::array<uint32_t, 4> s{};
        for (uint32_t i = 0; i < n; ++i) {
            s[i] = b.read(bits);
            need(s[i] < alphabet, kBadCode);
            for (uint32_t k = 0; k < i; ++k) need(s[k] != s[i], kBadCode);
        }
        static constexpr uint8_t kLengths[5][4] = {{0}, {1, 1}, {1, 2, 2}, {2, 2, 2, 2}, {1, 2, 3, 3}};
        const uint8_t* l = kLengths[n == 4 && b.flag() ? 4 : n - 1];
        if (n == 1) {
            out.only = int(s[0]);
            return;
        }
        for (uint32_t i = 0; i < n; ++i) len[s[i]] = l[i];
        out.build(len);
        return;
    }

    // The lengths under a code of their own, whose lengths come first.
    static constexpr uint8_t kOrder[18] = {1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static constexpr uint8_t kLen[16] = {2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4};
    static constexpr uint8_t kSym[16] = {0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5};
    std::vector<uint8_t> outer(18, 0);
    int space = 32, codes = 0;
    for (uint32_t i = kind; i < 18 && space > 0; ++i) {
        const uint32_t p = b.peek(4);
        b.skip(kLen[p]);
        if (const uint8_t v = kSym[p]) {
            outer[kOrder[i]] = v;
            space -= 32 >> v;
            ++codes;
        }
    }
    need(codes == 1 || space == 0, kBadCode);
    Prefix lengths;
    lengths.build(outer);
    uint32_t at = 0, repeat = 0;
    uint8_t before = 8, repeated = 0;
    space = 32768;
    while (at < alphabet && space > 0) {
        b.check();
        const uint32_t l = lengths.read(b);
        if (l < 16) {
            repeat = 0;
            len[at++] = uint8_t(l);
            if (l) {
                before = uint8_t(l);
                space -= 32768 >> l;
            }
            continue;
        }
        const int extra = int(l) - 14;
        const uint8_t what = l == 16 ? before : uint8_t(0);
        if (repeated != what) {
            repeat = 0;
            repeated = what;
        }
        const uint32_t old = repeat;
        if (repeat) repeat = (repeat - 2) << extra;
        repeat += b.read(extra) + 3;
        const uint32_t more = repeat - old;
        need(more <= alphabet - at, kBadCode);
        std::fill_n(len.begin() + at, more, what);
        at += more;
        if (what) space -= int(more << (15 - what));
    }
    need(space == 0, kBadCode);
    out.build(len);
}

// ---- ANS --------------------------------------------------------------------

// The code of the counts' logarithms: length << 4 | value, by the next 7 bits.
uint32_t log_count(Bits& b) {
    static constexpr uint8_t kShort[16] = {0x3A, 0, 0x37, 0x43, 0x36, 0x38, 0x39, 0x45, 0x3A, 0x44, 0x37, 0x41, 0x36, 0x38, 0x39, 0x42};
    const uint32_t p = b.peek(7);
    uint32_t e = kShort[p & 15];
    if (!e) e = (p & 16) ? 0x50 : (p & 32) ? 0x6B : (p & 64) ? 0x7D : 0x7C;
    b.skip(int(e >> 4));
    return e & 15;
}

std::vector<uint32_t> read_counts(Bits& b) {
    std::vector<uint32_t> counts;
    if (b.flag()) {
        const bool two = b.flag();
        const uint32_t first = var_u8(b), second = two ? var_u8(b) : first;
        counts.assign(std::max(first, second) + 1, 0);
        if (!two) {
            counts[first] = kRange;
            return counts;
        }
        need(first != second, kBadCode);
        counts[first] = b.read(12);
        counts[second] = kRange - counts[first];
        return counts;
    }
    if (b.flag()) {
        const uint32_t n = var_u8(b) + 1;
        counts.assign(n, kRange / n);
        for (uint32_t i = 0; i < kRange % n; ++i) ++counts[i];
        return counts;
    }
    int log = 0;
    while (log < 3 && b.flag()) ++log;
    const int shift = int((1u << log) + b.read(log)) - 1;
    need(shift <= 13, kBadCode);
    const std::size_t n = var_u8(b) + 3;
    std::vector<uint32_t> logs(n, 0), same(n, 0);
    int largest = -1;
    std::size_t rest = n;  // the symbol whose count is what is left over
    for (std::size_t i = 0; i < n; ++i) {
        logs[i] = log_count(b);
        if (logs[i] == 13) {
            const uint32_t run = var_u8(b);
            same[i] = run + 5;
            i += run + 3;
            continue;
        }
        if (int(logs[i]) > largest) {
            largest = int(logs[i]);
            rest = i;
        }
    }
    need(rest < n && !(rest + 1 < n && logs[rest + 1] == 13), kBadCode);
    counts.assign(n, 0);
    uint32_t total = 0, before = 0, run = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (same[i]) {
            run = same[i] - 1;
            before = i ? counts[i - 1] : 0;
        }
        if (run) {
            counts[i] = before;
            --run;
        } else if (i != rest && logs[i]) {
            const int l = int(logs[i]) - 1;
            const int bits = l ? std::clamp(shift - ((12 - l) >> 1), 0, l) : 0;
            counts[i] = (1u << l) + (b.read(bits) << (l - bits));
        }
        total += counts[i];
        need(total < kRange, kBadCode);
    }
    counts[rest] = kRange - total;
    return counts;
}

std::vector<Alias> alias_table(std::vector<uint32_t> counts, int log_alpha) {
    const uint32_t size = 1u << log_alpha, entry = kRange >> log_alpha;
    while (counts.size() > 1 && !counts.back()) counts.pop_back();
    need(counts.size() <= size, kBadCode);
    std::vector<Alias> a(size);
    for (std::size_t s = 0; s < counts.size(); ++s)
        if (counts[s] == kRange) {
            for (uint32_t i = 0; i < size; ++i) a[i] = {0, uint16_t(s), 0, uint16_t(kRange), entry * i};
            return a;
        }
    counts.resize(size, 0);
    std::vector<uint32_t> cut = counts, under, over;
    for (uint32_t i = 0; i < size; ++i)
        if (cut[i] > entry) over.push_back(i);
        else if (cut[i] < entry) under.push_back(i);
    while (!over.empty()) {
        need(!under.empty(), kBadCode);
        const uint32_t o = over.back(), u = under.back();
        over.pop_back();
        under.pop_back();
        cut[o] -= entry - cut[u];
        a[u].right = uint16_t(o);
        a[u].offset = cut[o];
        if (cut[o] < entry) under.push_back(o);
        else if (cut[o] > entry) over.push_back(o);
    }
    for (uint32_t i = 0; i < size; ++i) {
        if (cut[i] == entry) {
            a[i].right = uint16_t(i);
            a[i].offset = 0;
            a[i].cutoff = 0;
        } else {
            a[i].offset -= cut[i];  // may wrap: the place within the entry is added to it
            a[i].cutoff = uint16_t(cut[i]);
        }
        a[i].freq0 = uint16_t(counts[i]);
        a[i].freq1 = uint16_t(counts[a[i].right]);
    }
    return a;
}

} // namespace

void Prefix::build(const std::vector<uint8_t>& lengths) {
    count.fill(0);
    fast.fill(0);
    int used = 0, last = 0;
    for (std::size_t i = 0; i < lengths.size(); ++i)
        if (lengths[i]) {
            ++count[lengths[i]];
            ++used;
            last = int(i);
        }
    if (used <= 1) {
        only = last;
        return;
    }
    only = -1;
    std::array<uint32_t, 17> at{}, code{};
    for (int l = 1; l < 16; ++l) {
        at[l + 1] = at[l] + count[l];
        code[l + 1] = (code[l] + count[l]) << 1;
    }
    sorted.assign(std::size_t(used), 0);
    for (std::size_t i = 0; i < lengths.size(); ++i) {
        const int l = lengths[i];
        if (!l) continue;
        sorted[at[l]++] = uint16_t(i);
        uint32_t c = code[l]++, turned = 0;
        if (l > 9) continue;
        for (int k = 0; k < l; ++k, c >>= 1) turned = turned << 1 | (c & 1);
        for (uint32_t k = turned; k < 512; k += 1u << l) fast[k] = uint32_t(l) << 16 | uint32_t(i);
    }
}

uint32_t Prefix::read(Bits& b) const {
    if (only >= 0) return uint32_t(only);
    const uint32_t p = b.peek(15);
    if (const uint32_t f = fast[p & 511]) {
        b.skip(int(f >> 16));
        return f & 0xFFFF;
    }
    int code = 0, first = 0, index = 0;
    for (int l = 1; l < 16; ++l) {
        code |= int(p >> (l - 1) & 1);
        const int n = count[std::size_t(l)];
        if (code - n < first) {
            b.skip(l);
            return sorted[std::size_t(index + code - first)];
        }
        index += n;
        first = (first + n) << 1;
        code <<= 1;
    }
    bad(kBadCode);
}

std::size_t read_context_map(Bits& b, std::vector<uint8_t>& map) {
    if (b.flag()) {
        const int bits = int(b.read(2));
        for (auto& m : map) m = uint8_t(b.read(bits));
    } else {
        const bool moved = b.flag();
        const Code code = read_code(b, 1, map.size() > 2);
        Numbers numbers(code, b);
        for (std::size_t i = 0; i < map.size(); ++i) {
            if (!(i & 4095)) b.check();
            const uint32_t v = numbers.read(0);
            need(v < 256, kBadCode);
            map[i] = uint8_t(v);
        }
        numbers.finish();
        if (moved) {
            std::array<uint8_t, 256> front;
            std::iota(front.begin(), front.end(), uint8_t(0));
            for (auto& m : map) {
                const uint8_t i = m;
                m = front[i];
                std::rotate(front.begin(), front.begin() + i, front.begin() + i + 1);
            }
        }
    }
    b.check();
    std::array<bool, 256> used{};
    std::size_t n = 0;
    for (const uint8_t m : map) {
        used[m] = true;
        n = std::max<std::size_t>(n, std::size_t(m) + 1);
    }
    for (std::size_t i = 0; i < n; ++i) need(used[i], kBadCode);
    return n;
}

Code read_code(Bits& b, std::size_t contexts, bool copies_allowed) {
    Code c;
    c.copies = b.flag();
    if (c.copies) {
        need(copies_allowed, kBadCode);
        c.min_symbol = b.u32(is(224), is(512), is(4096), {15, 8});
        c.min_length = b.u32(is(3), is(4), {2, 5}, {8, 9});
        c.length = read_split(b, 8);
        ++contexts;
    }
    c.map.assign(contexts, 0);
    c.clusters.resize(contexts > 1 ? read_context_map(b, c.map) : 1);
    c.prefix = b.flag();
    c.log_alpha = c.prefix ? 15 : 5 + int(b.read(2));
    for (auto& k : c.clusters) k.split = read_split(b, c.log_alpha);
    if (c.prefix) {
        std::vector<uint32_t> sizes;
        for (std::size_t i = 0; i < c.clusters.size(); ++i) sizes.push_back(var_u16(b) + 1);
        for (std::size_t i = 0; i < c.clusters.size(); ++i) {
            need(sizes[i] <= 32768, kBadCode);
            if (sizes[i] > 1) read_prefix(b, sizes[i], c.clusters[i].prefix);
        }
    } else {
        for (auto& k : c.clusters) {
            k.alias = alias_table(read_counts(b), c.log_alpha);
            b.check();
        }
    }
    b.check();
    return c;
}

void Numbers::begin_copy(uint32_t token) {
    copy_ = whole(c_.length, token - c_.min_symbol) + c_.min_length;
    need(copy_ >= c_.min_length, "JPEG XL: a copy that is too long");
    const Cluster& k = c_.clusters[c_.map.back()];
    const uint32_t d = whole(k.split, symbol(k));
    uint64_t back;
    if (!width_) {
        back = uint64_t(d) + 1;
    } else if (d >= kNear.size()) {
        back = uint64_t(d) + 1 - kNear.size();
    } else {
        const int64_t near = kNear[d];
        back = uint64_t(std::max<int64_t>(1, (near >> 4) * int64_t(width_) + 8 - (near & 15)));
    }
    back = std::min<uint64_t>({back, count_, kWindow});
    from_ = count_ - std::size_t(back);
    b_.check();
}

std::vector<uint32_t> read_permutation(Numbers& numbers, uint32_t size, uint32_t skip) {
    const auto context = [](uint32_t v) { return std::size_t(std::min(7, int(std::bit_width(v)))); };
    const uint32_t end = numbers.read(context(size));
    need(end <= size - skip, "JPEG XL: a broken order");
    std::vector<uint32_t> steps(size, 0), left(size), out(size);
    uint32_t before = 0;
    for (uint32_t i = skip; i < skip + end; ++i) {
        before = steps[i] = numbers.read(context(before));
        need(before < size - i, "JPEG XL: a broken order");
    }
    std::iota(left.begin(), left.end(), 0u);
    std::size_t head = 0;  // the ones before the one taken move up a place
    for (uint32_t i = 0; i < size; ++i) {
        const std::size_t at = head + steps[i];
        out[i] = left[at];
        std::move_backward(left.begin() + std::ptrdiff_t(head), left.begin() + std::ptrdiff_t(at), left.begin() + std::ptrdiff_t(at) + 1);
        ++head;
    }
    return out;
}

} // namespace broimage::detail::jxl
