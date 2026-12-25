// Deflate, filters, sums and chunks for PNG (png_pack.h).

#include "png_pack.h"

#include "prefix_code.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace broimage::detail {
namespace {

constexpr int kWindow = 32768, kMinMatch = 4, kMaxMatch = 258;
constexpr int kChain = 12;        // places tried for a match
constexpr int kGoodMatch = 48;    // long enough to stop looking
constexpr std::size_t kBlock = 40000;  // symbols under one pair of codes

struct Slot { uint16_t symbol; uint8_t extra; uint16_t value; };

/// The symbol for a length of 3 to 258.
Slot lengthSlot(int length) {
    if (length == 258) return {285, 0, 0};
    const int v = length - 3;
    if (v < 8) return {static_cast<uint16_t>(257 + v), 0, 0};
    const int extra = std::bit_width(static_cast<unsigned>(v)) - 3;
    return {static_cast<uint16_t>(257 + 4 * extra + (v >> extra)), static_cast<uint8_t>(extra), static_cast<uint16_t>(v & ((1 << extra) - 1))};
}
const std::array<Slot, 259>& lengthSlots() {
    static const auto slots = [] { std::array<Slot, 259> t{}; for (int i = 3; i < 259; ++i) t[static_cast<std::size_t>(i)] = lengthSlot(i); return t; }();
    return slots;
}

/// The symbol for a distance of 1 to 32768.
Slot distanceSlot(int distance) {
    const int v = distance - 1;
    if (v < 4) return {static_cast<uint16_t>(v), 0, 0};
    const int extra = std::bit_width(static_cast<unsigned>(v)) - 2;
    return {static_cast<uint16_t>(2 * extra + (v >> extra)), static_cast<uint8_t>(extra), static_cast<uint16_t>(v & ((1 << extra) - 1))};
}

struct Token { uint16_t distance, value; };  // a match of `value` bytes, or at distance 0 the byte `value`

void storedBlocks(LowBits& bits, const uint8_t* p, std::size_t n, bool last) {
    do {
        const std::size_t some = std::min<std::size_t>(n, 65535);
        bits.put(last && some == n, 1);
        bits.put(0, 2);
        bits.align();
        bits.put(static_cast<uint32_t>(some), 16);
        bits.put(static_cast<uint32_t>(some) ^ 0xffff, 16);
        bits.out.insert(bits.out.end(), p, p + some);
        p += some;
        n -= some;
    } while (n);
}

struct Counts {
    std::vector<uint32_t> literals = std::vector<uint32_t>(286, 0), distances = std::vector<uint32_t>(30, 0);
};

Counts counted(const std::vector<Token>& tokens) {
    Counts n;
    n.literals[256] = 1;
    for (const Token t : tokens) {
        if (!t.distance) { ++n.literals[t.value]; continue; }
        ++n.literals[lengthSlots()[t.value].symbol];
        ++n.distances[distanceSlot(t.distance).symbol];
    }
    return n;
}

void block(LowBits& bits, const std::vector<Token>& tokens, const uint8_t* raw, std::size_t rawSize, bool last) {
    const auto& slots = lengthSlots();
    const Counts n = counted(tokens);
    const std::vector<uint8_t> litLen = code_lengths(n.literals, 15), distLen = code_lengths(n.distances, 15);
    const std::vector<uint16_t> litCode = codes_of(litLen), distCode = codes_of(distLen);
    std::size_t lits = 286, dists = 30;
    while (lits > 257 && !litLen[lits - 1]) --lits;
    while (dists > 1 && !distLen[dists - 1]) --dists;
    uint64_t cost = 0;
    for (const Token t : tokens) if (t.distance) cost += slots[t.value].extra + distanceSlot(t.distance).extra;
    for (std::size_t i = 0; i < 286; ++i) cost += uint64_t{n.literals[i]} * litLen[i];
    for (std::size_t i = 0; i < 30; ++i) cost += uint64_t{n.distances[i]} * distLen[i];

    // The lengths themselves, runs folded, under a code of their own.
    std::vector<uint8_t> len(litLen.begin(), litLen.begin() + static_cast<std::ptrdiff_t>(lits));
    len.insert(len.end(), distLen.begin(), distLen.begin() + static_cast<std::ptrdiff_t>(dists));
    struct Run { uint8_t symbol, extra, value; };
    std::vector<Run> runs;
    std::vector<uint32_t> runFreq(19, 0);
    for (std::size_t i = 0; i < len.size();) {
        std::size_t same = 1;
        while (i + same < len.size() && len[i + same] == len[i]) ++same;
        Run r{len[i], 0, 0};
        std::size_t took = 1;
        if (!len[i] && same >= 11) { took = std::min<std::size_t>(same, 138); r = {18, 7, static_cast<uint8_t>(took - 11)}; }
        else if (!len[i] && same >= 3) { took = same; r = {17, 3, static_cast<uint8_t>(took - 3)}; }
        else if (i && len[i] == len[i - 1] && same >= 3) { took = std::min<std::size_t>(same, 6); r = {16, 2, static_cast<uint8_t>(took - 3)}; }
        runs.push_back(r);
        ++runFreq[r.symbol];
        i += took;
    }
    const std::vector<uint8_t> runLen = code_lengths(runFreq, 7);
    const std::vector<uint16_t> runCode = codes_of(runLen);
    static constexpr std::array<uint8_t, 19> kOrder{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    std::size_t shown = 19;
    while (shown > 4 && !runLen[kOrder[shown - 1]]) --shown;
    cost += 17 + 3 * shown;
    for (const Run r : runs) cost += uint64_t{runLen[r.symbol]} + r.extra;

    if (cost >= (rawSize + 5 * (rawSize / 65535 + 1)) * 8) { storedBlocks(bits, raw, rawSize, last); return; }
    bits.put(last, 1);
    bits.put(2, 2);
    bits.put(static_cast<uint32_t>(lits - 257), 5);
    bits.put(static_cast<uint32_t>(dists - 1), 5);
    bits.put(static_cast<uint32_t>(shown - 4), 4);
    for (std::size_t i = 0; i < shown; ++i) bits.put(runLen[kOrder[i]], 3);
    for (const Run r : runs) { bits.put(runCode[r.symbol], runLen[r.symbol]); if (r.extra) bits.put(r.value, r.extra); }
    for (const Token t : tokens) {
        if (!t.distance) { bits.put(litCode[t.value], litLen[t.value]); continue; }
        const Slot l = slots[t.value], d = distanceSlot(t.distance);
        bits.put(litCode[l.symbol], litLen[l.symbol]);
        if (l.extra) bits.put(l.value, l.extra);
        bits.put(distCode[d.symbol], distLen[d.symbol]);
        if (d.extra) bits.put(d.value, d.extra);
    }
    bits.put(litCode[256], litLen[256]);
}

int matching(const uint8_t* a, const uint8_t* b, int most) {
    int n = 0;
    for (; n + 8 <= most; n += 8) {
        uint64_t x, y;
        std::memcpy(&x, a + n, 8);
        std::memcpy(&y, b + n, 8);
        if (x != y) {
            if constexpr (std::endian::native == std::endian::little) return n + std::countr_zero(x ^ y) / 8;
            else return n + std::countl_zero(x ^ y) / 8;
        }
    }
    while (n < most && a[n] == b[n]) ++n;
    return n;
}

int paeth(int a, int b, int c) {
    const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

uint32_t crcOf(const uint8_t* p, std::size_t n) {
    static const auto table = [] {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; t[0][i] = c; }
        for (std::size_t k = 1; k < 8; ++k) for (std::size_t i = 0; i < 256; ++i) t[k][i] = t[0][t[k - 1][i] & 255] ^ (t[k - 1][i] >> 8);
        return t;
    }();
    uint32_t c = ~0u;
    for (; n >= 8; p += 8, n -= 8)
        c = table[7][(c ^ p[0]) & 255] ^ table[6][((c >> 8) ^ p[1]) & 255] ^ table[5][((c >> 16) ^ p[2]) & 255] ^ table[4][(c >> 24) ^ p[3]] ^ table[3][p[4]] ^ table[2][p[5]] ^ table[1][p[6]] ^ table[0][p[7]];
    for (; n; ++p, --n) c = table[0][(c ^ *p) & 255] ^ (c >> 8);
    return ~c;
}

constexpr uint32_t kAdler = 65521;

} // namespace

void deflate_run(const uint8_t* data, std::size_t from, std::size_t to, bool last, std::vector<uint8_t>& out) {
    constexpr int kHashBits = 15;
    const std::size_t base = from > static_cast<std::size_t>(kWindow) ? from - static_cast<std::size_t>(kWindow) : 0;
    const uint8_t* const p = data + base;
    const int start = static_cast<int>(from - base), end = static_cast<int>(to - base);
    std::vector<int> head(std::size_t{1} << kHashBits, -1), before(static_cast<std::size_t>(kWindow), -1);
    const auto hash = [&](int i) { uint32_t v; std::memcpy(&v, p + i, 4); return (v * 0x9E3779B1u) >> (32 - kHashBits); };
    const auto older = [&](int i) -> int& { return before[static_cast<std::size_t>(i & (kWindow - 1))]; };
    const auto enter = [&](int i) { if (i + 4 <= end) { int& h = head[hash(i)]; older(i) = h; h = i; } };
    const auto find = [&](int i, int atLeast, int& distance) {
        int best = atLeast;
        const int most = std::min(kMaxMatch, end - i);
        if (most < kMinMatch || best >= most) return best;
        int c = head[hash(i)];
        for (int tries = kChain; tries && c >= 0 && i - c <= kWindow; --tries) {
            if (p[c + best] == p[i + best]) {
                const int n = matching(p + c, p + i, most);
                if (n > best) { best = n; distance = i - c; if (n >= kGoodMatch || n == most) break; }
            }
            const int next = older(c);
            if (next >= c) break;  // written over since
            c = next;
        }
        return best;
    };
    for (int i = 0; i < start; ++i) enter(i);

    LowBits bits{out};
    std::vector<Token> tokens;
    tokens.reserve(kBlock + 2);
    int done = start;
    const auto send = [&](int upTo, bool final) { block(bits, tokens, p + done, static_cast<std::size_t>(upTo - done), final); tokens.clear(); done = upTo; };
    for (int i = start; i < end;) {
        int distance = 0, length = find(i, kMinMatch - 1, distance);
        enter(i);
        if (length < kMinMatch) {
            tokens.push_back({0, p[i++]});
        } else {
            // A longer one a byte on is worth a byte.
            int entered = i + 1;
            while (length < kGoodMatch && i + 1 < end) {
                int nextDistance = 0;
                const int next = find(i + 1, length, nextDistance);
                enter(i + 1);
                entered = i + 2;
                if (next <= length) break;
                tokens.push_back({0, p[i++]});
                length = next;
                distance = nextDistance;
            }
            tokens.push_back({static_cast<uint16_t>(distance), static_cast<uint16_t>(length)});
            for (i += length; entered < i; ++entered) enter(entered);
        }
        if (tokens.size() >= kBlock && i < end) send(i, false);
    }
    send(end, last);
    if (!last) storedBlocks(bits, nullptr, 0, false);  // an empty one, to end on a whole byte
    bits.align();
}

void deflate_small(const uint8_t* data, std::size_t size, std::vector<uint8_t>& out) {
    constexpr std::size_t kPiece = 65536, kHashBits = 16;
    constexpr int kTries = 256, kRounds = 5;
    constexpr uint32_t kNone = 0xffffffffu;
    LowBits bits{out};
    if (!size) {
        storedBlocks(bits, data, 0, true);
        return;
    }
    std::vector<uint32_t> head(std::size_t{1} << kHashBits, kNone), before(static_cast<std::size_t>(kWindow), kNone);
    std::vector<Token> longer, tokens;        // at each place matches ever longer, each at its nearest
    std::vector<uint32_t> first(kPiece + 1);  // where a place's begin in them
    std::vector<float> cost(kPiece + 1);
    std::vector<Token> by(kPiece + 1);        // the last step to a place
    for (std::size_t from = 0; from < size; from += kPiece) {
        const std::size_t to = std::min(size, from + kPiece), n = to - from;
        longer.clear();
        for (std::size_t i = from; i < to; ++i) {
            first[i - from] = static_cast<uint32_t>(longer.size());
            if (size - i < 3) continue;
            uint32_t& top = head[(uint32_t(data[i]) << 16 | uint32_t(data[i + 1]) << 8 | data[i + 2]) * 0x9E3779B1u >> (32 - kHashBits)];
            const int most = static_cast<int>(std::min<std::size_t>(kMaxMatch, to - i));
            int best = 2;
            uint32_t c = top;
            for (int tries = kTries; tries && best < most && c != kNone && i - c <= static_cast<std::size_t>(kWindow); --tries) {
                if (data[c + static_cast<std::size_t>(best)] == data[i + static_cast<std::size_t>(best)]) {
                    const int length = matching(data + c, data + i, most);
                    if (length > best) {
                        best = length;
                        longer.push_back({static_cast<uint16_t>(i - c), static_cast<uint16_t>(length)});
                    }
                }
                const uint32_t next = before[c & (kWindow - 1)];
                if (next == kNone || next >= c) break;
                c = next;
            }
            before[i & static_cast<std::size_t>(kWindow - 1)] = top;
            top = static_cast<uint32_t>(i);
        }
        first[n] = static_cast<uint32_t>(longer.size());

        std::array<float, 256> literal;
        std::array<float, 259> length{};
        std::array<float, 30> distance;
        literal.fill(8);
        for (std::size_t l = 3; l < 259; ++l) length[l] = 7.f + lengthSlots()[l].extra;
        for (std::size_t s = 0; s < 30; ++s) distance[s] = 5.f + static_cast<float>(s < 4 ? 0 : s / 2 - 1);
        for (int round = 0; round < kRounds; ++round) {
            std::fill(cost.begin(), cost.end(), std::numeric_limits<float>::max());
            cost[0] = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const float here = cost[i];
                if (const float c = here + literal[data[from + i]]; c < cost[i + 1]) {
                    cost[i + 1] = c;
                    by[i + 1] = {0, data[from + i]};
                }
                std::size_t l = 3;
                for (uint32_t k = first[i]; k < first[i + 1]; ++k) {
                    const Token m = longer[k];
                    const float base = here + distance[distanceSlot(m.distance).symbol];
                    for (; l <= m.value; ++l)
                        if (const float c = base + length[l]; c < cost[i + l]) {
                            cost[i + l] = c;
                            by[i + l] = {m.distance, static_cast<uint16_t>(l)};
                        }
                }
            }
            tokens.clear();
            for (std::size_t i = n; i;) {
                tokens.push_back(by[i]);
                i -= by[i].distance ? by[i].value : 1u;
            }
            std::reverse(tokens.begin(), tokens.end());
            // What the symbols cost, by how often they came.
            const Counts seen = counted(tokens);
            const auto worth = [](const std::vector<uint32_t>& v, std::size_t s) {
                double all = 0;
                for (const uint32_t k : v) all += k;
                return static_cast<float>(std::log2((all + 1) / (v[s] ? double(v[s]) : 0.5)));
            };
            for (std::size_t s = 0; s < 256; ++s) literal[s] = worth(seen.literals, s);
            for (std::size_t l = 3; l < 259; ++l) length[l] = worth(seen.literals, lengthSlots()[l].symbol) + lengthSlots()[l].extra;
            for (std::size_t s = 0; s < 30; ++s) distance[s] = worth(seen.distances, s) + static_cast<float>(s < 4 ? 0 : s / 2 - 1);
        }
        block(bits, tokens, data + from, n, to == size);
    }
    bits.align();
}

// ---- Rows, sums and chunks --------------------------------------------------

void png_filter(int filter, const uint8_t* row, const uint8_t* up, int bytes, int bpp, uint8_t* t) {
    const int first = std::min(bpp, bytes);
    const std::size_t some = static_cast<std::size_t>(first);
    switch (filter) {
    case 0: std::memcpy(t, row, static_cast<std::size_t>(bytes)); break;
    case 1:
        std::memcpy(t, row, some);
        for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - row[i - bpp]);
        break;
    case 2:
        if (!up) std::memcpy(t, row, static_cast<std::size_t>(bytes));
        else for (int i = 0; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - up[i]);
        break;
    case 3:
        for (int i = 0; i < first; ++i) t[i] = static_cast<uint8_t>(row[i] - (up ? up[i] : 0) / 2);
        if (up) for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - (row[i - bpp] + up[i]) / 2);
        else for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - row[i - bpp] / 2);
        break;
    default:
        if (!up) { png_filter(1, row, up, bytes, bpp, t); break; }  // the same there
        for (int i = 0; i < first; ++i) t[i] = static_cast<uint8_t>(row[i] - up[i]);
        for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - paeth(row[i - bpp], up[i], up[i - bpp]));
    }
}

void png_filter_row(const uint8_t* row, const uint8_t* up, int bytes, int bpp, std::vector<uint8_t>& tried, uint8_t* out) {
    uint64_t least = std::numeric_limits<uint64_t>::max();
    for (int filter = 0; filter < 5; ++filter) {
        if (!up && (filter == 2 || filter == 4)) continue;  // as 0 and 1 there
        png_filter(filter, row, up, bytes, bpp, tried.data());
        uint64_t sum = 0;
        for (int i = 0; i < bytes; ++i) sum += static_cast<uint32_t>(std::abs(static_cast<int8_t>(tried[static_cast<std::size_t>(i)])));
        if (sum < least) { least = sum; out[0] = static_cast<uint8_t>(filter); std::memcpy(out + 1, tried.data(), static_cast<std::size_t>(bytes)); }
    }
}

uint32_t adler_of(const uint8_t* p, std::size_t n) {
    uint32_t a = 1, b = 0;
    while (n) {
        const std::size_t some = std::min<std::size_t>(n, 5552);
        for (std::size_t i = 0; i < some; ++i) { a += p[i]; b += a; }
        a %= kAdler;
        b %= kAdler;
        p += some;
        n -= some;
    }
    return b << 16 | a;
}

uint32_t adler_joined(uint32_t one, uint32_t two, std::size_t n) {
    const uint64_t a1 = one & 0xffff, b1 = one >> 16, a2 = two & 0xffff, b2 = two >> 16;
    const uint64_t a = (a1 + a2 + kAdler - 1) % kAdler;
    const uint64_t b = (b1 + b2 + (n % kAdler) * (a1 + kAdler - 1)) % kAdler;
    return static_cast<uint32_t>(b << 16 | a);
}

void png_put32(uint8_t* p, uint32_t v) { p[0] = static_cast<uint8_t>(v >> 24); p[1] = static_cast<uint8_t>(v >> 16); p[2] = static_cast<uint8_t>(v >> 8); p[3] = static_cast<uint8_t>(v); }

std::vector<uint8_t> png_begin(int width, int height, int depth, int kind) {
    std::vector<uint8_t> out{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    out.resize(8 + 8 + 13);
    png_put32(out.data() + 16, static_cast<uint32_t>(width));
    png_put32(out.data() + 20, static_cast<uint32_t>(height));
    out[24] = static_cast<uint8_t>(depth);
    out[25] = static_cast<uint8_t>(kind);
    png_close(out, 8, "IHDR");
    return out;
}

void png_close(std::vector<uint8_t>& out, std::size_t at, const char* kind) {
    png_put32(out.data() + at, static_cast<uint32_t>(out.size() - at - 8));
    std::memcpy(out.data() + at + 4, kind, 4);
    const uint32_t crc = crcOf(out.data() + at + 4, out.size() - at - 4);
    out.resize(out.size() + 4);
    png_put32(out.data() + out.size() - 4, crc);
}

} // namespace broimage::detail
