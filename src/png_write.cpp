// PNG, written. The picture is cut into strips of rows, each filtered and
// deflated on its own thread and put in an IDAT of its own. A strip looks back
// into the one before it for matches, as one long stream would, so cutting costs
// almost nothing. Where the cuts fall depends on the picture alone: the same
// pixels are the same bytes on any machine.
#include "broimage/encode.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <system_error>
#include <thread>
#include <vector>

namespace broimage {
namespace {

constexpr std::size_t kStrip = std::size_t{1} << 19;  // bytes of filtered rows, about
constexpr int kWindow = 32768, kMinMatch = 4, kMaxMatch = 258;
constexpr int kChain = 12;        // places tried for a match
constexpr int kGoodMatch = 48;    // long enough to stop looking
constexpr std::size_t kBlock = 40000;  // symbols under one pair of codes

// ---- Deflate ---------------------------------------------------------------

struct Bits {
    std::vector<uint8_t>& out;
    uint64_t held = 0;
    int count = 0;
    void put(uint32_t v, int n) {
        held |= uint64_t{v} << count;
        count += n;
        while (count >= 8) { out.push_back(static_cast<uint8_t>(held)); held >>= 8; count -= 8; }
    }
    void align() { if (count) put(0, 8 - count); }
};

/// Code lengths for `freq`, none over `limit`. At least two symbols get one, as
/// some readers refuse a code with fewer.
void codeLengths(const uint32_t* freq, int n, int limit, uint8_t* len) {
    std::vector<uint32_t> f(freq, freq + n);
    for (int used = static_cast<int>(std::count_if(f.begin(), f.end(), [](uint32_t v) { return v != 0; })), i = 0; used < 2; ++i)
        if (!f[i]) { f[i] = 1; ++used; }
    std::vector<int> order, parent;
    std::vector<uint64_t> weight;
    for (;;) {
        order.clear();
        for (int i = 0; i < n; ++i) if (f[i]) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return f[a] < f[b]; });
        // Two queues: the leaves in order, and the joined nodes, which come in order.
        const int leaves = static_cast<int>(order.size()), nodes = 2 * leaves - 1;
        weight.assign(nodes, 0);
        parent.assign(nodes, -1);
        for (int i = 0; i < leaves; ++i) weight[i] = f[order[i]];
        int leaf = 0, joined = leaves;
        for (int at = leaves; at < nodes; ++at)
            for (int k = 0; k < 2; ++k) {
                const int pick = leaf < leaves && (joined >= at || weight[leaf] <= weight[joined]) ? leaf++ : joined++;
                weight[at] += weight[pick];
                parent[pick] = at;
            }
        std::vector<int> depth(nodes, 0);
        for (int i = nodes - 2; i >= 0; --i) depth[i] = depth[parent[i]] + 1;
        if (*std::max_element(depth.begin(), depth.begin() + leaves) <= limit) {
            std::fill(len, len + n, uint8_t{0});
            for (int i = 0; i < leaves; ++i) len[order[i]] = static_cast<uint8_t>(depth[i]);
            return;
        }
        for (auto& v : f) if (v) v = v / 2 + 1;  // flatter, so shallower
    }
}

/// The codes of those lengths, bits reversed as deflate sends them.
void codesOf(const uint8_t* len, int n, uint16_t* code) {
    std::array<uint32_t, 17> count{}, next{};
    for (int i = 0; i < n; ++i) ++count[len[i]];
    count[0] = 0;
    for (int b = 1; b <= 15; ++b) next[b + 1] = (next[b] + count[b]) << 1;
    for (int i = 0; i < n; ++i) {
        uint32_t v = len[i] ? next[len[i]]++ : 0, r = 0;
        for (int b = 0; b < len[i]; ++b) { r = r << 1 | (v & 1); v >>= 1; }
        code[i] = static_cast<uint16_t>(r);
    }
}

struct Slot { uint16_t symbol; uint8_t extra; uint16_t value; };

/// The symbol for a length of 3 to 258.
Slot lengthSlot(int length) {
    if (length == 258) return {285, 0, 0};
    const int v = length - 3;
    if (v < 8) return {static_cast<uint16_t>(257 + v), 0, 0};
    const int extra = std::bit_width(static_cast<unsigned>(v)) - 3;
    return {static_cast<uint16_t>(257 + 4 * extra + (v >> extra)), static_cast<uint8_t>(extra), static_cast<uint16_t>(v & ((1 << extra) - 1))};
}

/// The symbol for a distance of 1 to 32768.
Slot distanceSlot(int distance) {
    const int v = distance - 1;
    if (v < 4) return {static_cast<uint16_t>(v), 0, 0};
    const int extra = std::bit_width(static_cast<unsigned>(v)) - 2;
    return {static_cast<uint16_t>(2 * extra + (v >> extra)), static_cast<uint8_t>(extra), static_cast<uint16_t>(v & ((1 << extra) - 1))};
}

struct Token { uint16_t distance, value; };  // a match of `value` bytes, or at distance 0 the byte `value`

void storedBlocks(Bits& bits, const uint8_t* p, std::size_t n, bool last) {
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

void block(Bits& bits, const std::vector<Token>& tokens, const uint8_t* raw, std::size_t rawSize, bool last) {
    static const auto lengths = [] { std::array<Slot, 259> t{}; for (int i = 3; i < 259; ++i) t[i] = lengthSlot(i); return t; }();
    std::array<uint32_t, 286> litFreq{};
    std::array<uint32_t, 30> distFreq{};
    litFreq[256] = 1;
    uint64_t cost = 0;
    for (const Token t : tokens) {
        if (!t.distance) { ++litFreq[t.value]; continue; }
        const Slot l = lengths[t.value], d = distanceSlot(t.distance);
        ++litFreq[l.symbol];
        ++distFreq[d.symbol];
        cost += l.extra + d.extra;
    }
    std::array<uint8_t, 316> len{};
    uint8_t* const litLen = len.data();
    codeLengths(litFreq.data(), 286, 15, litLen);
    int lits = 286, dists = 30;
    while (lits > 257 && !litLen[lits - 1]) --lits;
    std::array<uint8_t, 30> distLen{};
    codeLengths(distFreq.data(), 30, 15, distLen.data());
    while (dists > 1 && !distLen[dists - 1]) --dists;
    std::array<uint16_t, 286> litCode{};
    std::array<uint16_t, 30> distCode{};
    codesOf(litLen, 286, litCode.data());
    codesOf(distLen.data(), 30, distCode.data());
    for (int i = 0; i < 286; ++i) cost += uint64_t{litFreq[i]} * litLen[i];
    for (int i = 0; i < 30; ++i) cost += uint64_t{distFreq[i]} * distLen[i];

    // The lengths themselves, runs folded, under a code of their own.
    std::copy(distLen.begin(), distLen.begin() + dists, len.begin() + lits);
    struct Run { uint8_t symbol, extra, value; };
    std::vector<Run> runs;
    std::array<uint32_t, 19> runFreq{};
    for (int i = 0, all = lits + dists; i < all;) {
        int same = 1;
        while (i + same < all && len[i + same] == len[i]) ++same;
        Run r{len[i], 0, 0};
        int took = 1;
        if (!len[i] && same >= 11) { took = std::min(same, 138); r = {18, 7, static_cast<uint8_t>(took - 11)}; }
        else if (!len[i] && same >= 3) { took = same; r = {17, 3, static_cast<uint8_t>(took - 3)}; }
        else if (i && len[i] == len[i - 1] && same >= 3) { took = std::min(same, 6); r = {16, 2, static_cast<uint8_t>(took - 3)}; }
        runs.push_back(r);
        ++runFreq[r.symbol];
        i += took;
    }
    std::array<uint8_t, 19> runLen{};
    std::array<uint16_t, 19> runCode{};
    codeLengths(runFreq.data(), 19, 7, runLen.data());
    codesOf(runLen.data(), 19, runCode.data());
    static constexpr std::array<uint8_t, 19> kOrder{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    int shown = 19;
    while (shown > 4 && !runLen[kOrder[shown - 1]]) --shown;
    cost += 17 + 3 * shown;
    for (const Run r : runs) cost += runLen[r.symbol] + r.extra;

    if (cost >= (rawSize + 5 * (rawSize / 65535 + 1)) * 8) { storedBlocks(bits, raw, rawSize, last); return; }
    bits.put(last, 1);
    bits.put(2, 2);
    bits.put(lits - 257, 5);
    bits.put(dists - 1, 5);
    bits.put(shown - 4, 4);
    for (int i = 0; i < shown; ++i) bits.put(runLen[kOrder[i]], 3);
    for (const Run r : runs) { bits.put(runCode[r.symbol], runLen[r.symbol]); if (r.extra) bits.put(r.value, r.extra); }
    for (const Token t : tokens) {
        if (!t.distance) { bits.put(litCode[t.value], litLen[t.value]); continue; }
        const Slot l = lengths[t.value], d = distanceSlot(t.distance);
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

/// data[from, to) deflated on to `out`, whole bytes at the end; matches may reach back before `from`.
void deflate(const uint8_t* data, std::size_t from, std::size_t to, bool last, std::vector<uint8_t>& out) {
    constexpr int kHashBits = 15;
    const std::size_t base = from > kWindow ? from - kWindow : 0;
    const uint8_t* const p = data + base;
    const int start = static_cast<int>(from - base), end = static_cast<int>(to - base);
    std::vector<int> head(std::size_t{1} << kHashBits, -1), before(kWindow, -1);
    const auto hash = [&](int i) { uint32_t v; std::memcpy(&v, p + i, 4); return (v * 0x9E3779B1u) >> (32 - kHashBits); };
    const auto enter = [&](int i) { if (i + 4 <= end) { int& h = head[hash(i)]; before[i & (kWindow - 1)] = h; h = i; } };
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
            const int older = before[c & (kWindow - 1)];
            if (older >= c) break;  // written over since
            c = older;
        }
        return best;
    };
    for (int i = 0; i < start; ++i) enter(i);

    Bits bits{out};
    std::vector<Token> tokens;
    tokens.reserve(kBlock + 2);
    int done = start;
    const auto send = [&](int upTo, bool final) { block(bits, tokens, p + done, upTo - done, final); tokens.clear(); done = upTo; };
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

// ---- Rows ------------------------------------------------------------------

int paeth(int a, int b, int c) {
    const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/// One row filtered into `out` (its filter first), each of the five tried and
/// the one that leaves the least kept. `up` is null at the top.
void filterRow(const uint8_t* row, const uint8_t* up, int bytes, int bpp, std::vector<uint8_t>& tried, uint8_t* out) {
    uint64_t least = std::numeric_limits<uint64_t>::max();
    uint8_t* const t = tried.data();
    const auto u = [&](int i) { return up ? up[i] : 0; };
    for (int filter = 0; filter < 5; ++filter) {
        const int first = std::min(bpp, bytes);
        switch (filter) {
        case 0: std::memcpy(t, row, bytes); break;
        case 1:
            std::memcpy(t, row, first);
            for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - row[i - bpp]);
            break;
        case 2:
            if (!up) continue;
            for (int i = 0; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - up[i]);
            break;
        case 3:
            for (int i = 0; i < first; ++i) t[i] = static_cast<uint8_t>(row[i] - u(i) / 2);
            if (up) for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - (row[i - bpp] + up[i]) / 2);
            else for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - row[i - bpp] / 2);
            break;
        default:
            if (!up) continue;  // as filter 1 there
            for (int i = 0; i < first; ++i) t[i] = static_cast<uint8_t>(row[i] - up[i]);
            for (int i = bpp; i < bytes; ++i) t[i] = static_cast<uint8_t>(row[i] - paeth(row[i - bpp], up[i], up[i - bpp]));
        }
        uint64_t sum = 0;
        for (int i = 0; i < bytes; ++i) sum += static_cast<uint32_t>(std::abs(static_cast<int8_t>(t[i])));
        if (sum < least) { least = sum; out[0] = static_cast<uint8_t>(filter); std::memcpy(out + 1, t, bytes); }
    }
}

// ---- Sums and chunks -------------------------------------------------------

uint32_t crcOf(const uint8_t* p, std::size_t n) {
    static const auto table = [] {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; t[0][i] = c; }
        for (int k = 1; k < 8; ++k) for (uint32_t i = 0; i < 256; ++i) t[k][i] = t[0][t[k - 1][i] & 255] ^ (t[k - 1][i] >> 8);
        return t;
    }();
    uint32_t c = ~0u;
    for (; n >= 8; p += 8, n -= 8)
        c = table[7][(c ^ p[0]) & 255] ^ table[6][((c >> 8) ^ p[1]) & 255] ^ table[5][((c >> 16) ^ p[2]) & 255] ^ table[4][(c >> 24) ^ p[3]] ^ table[3][p[4]] ^ table[2][p[5]] ^ table[1][p[6]] ^ table[0][p[7]];
    for (; n; ++p, --n) c = table[0][(c ^ *p) & 255] ^ (c >> 8);
    return ~c;
}

constexpr uint32_t kAdler = 65521;
uint32_t adlerOf(const uint8_t* p, std::size_t n) {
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
/// Of two runs one after the other, the second `n` long.
uint32_t adlerJoined(uint32_t one, uint32_t two, std::size_t n) {
    const uint64_t a1 = one & 0xffff, b1 = one >> 16, a2 = two & 0xffff, b2 = two >> 16;
    const uint64_t a = (a1 + a2 + kAdler - 1) % kAdler;
    const uint64_t b = (b1 + b2 + (n % kAdler) * (a1 + kAdler - 1)) % kAdler;
    return static_cast<uint32_t>(b << 16 | a);
}

void put32(uint8_t* p, uint32_t v) { p[0] = static_cast<uint8_t>(v >> 24); p[1] = static_cast<uint8_t>(v >> 16); p[2] = static_cast<uint8_t>(v >> 8); p[3] = static_cast<uint8_t>(v); }

/// A chunk of what follows the eight bytes at `at`, left for its length and kind.
void closeChunk(std::vector<uint8_t>& out, std::size_t at, const char* kind) {
    put32(out.data() + at, static_cast<uint32_t>(out.size() - at - 8));
    std::memcpy(out.data() + at + 4, kind, 4);
    const uint32_t crc = crcOf(out.data() + at + 4, out.size() - at - 4);
    out.resize(out.size() + 4);
    put32(out.data() + out.size() - 4, crc);
}

template <class Work>
void onThreads(std::size_t count, Work work) {
    const std::size_t threads = std::min<std::size_t>({count, std::max(1u, std::thread::hardware_concurrency()), 16});
    std::atomic<std::size_t> next{0};
    const auto run = [&] { for (std::size_t i; (i = next.fetch_add(1)) < count;) work(i); };
    std::vector<std::thread> others;
    others.reserve(threads);
    try {
        for (std::size_t i = 1; i < threads; ++i) others.emplace_back(run);
    } catch (const std::system_error&) {}  // no more to be had: those there are do it all
    run();
    for (auto& t : others) t.join();
}

}  // namespace

bool encode_png_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride_bytes) {
    out.clear();
    if (!pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || width > (std::numeric_limits<int>::max() - 1) / channels) return false;
    const int bytes = width * channels;
    const std::size_t stride = stride_bytes > 0 ? static_cast<std::size_t>(stride_bytes) : static_cast<std::size_t>(bytes), line = static_cast<std::size_t>(bytes) + 1;
    const std::size_t rows = std::max<std::size_t>(1, kStrip / line), strips = (static_cast<std::size_t>(height) + rows - 1) / rows;

    std::vector<uint8_t> filtered(line * height);
    onThreads(strips, [&](std::size_t s) {
        std::vector<uint8_t> tried(bytes);
        for (std::size_t y = s * rows, to = std::min<std::size_t>(y + rows, height); y < to; ++y)
            filterRow(pixels + y * stride, y ? pixels + (y - 1) * stride : nullptr, bytes, channels, tried, filtered.data() + y * line);
    });

    std::vector<std::vector<uint8_t>> packed(strips);
    std::vector<uint32_t> sums(strips);
    onThreads(strips, [&](std::size_t s) {
        const std::size_t from = s * rows * line, to = std::min(from + rows * line, filtered.size());
        auto& chunk = packed[s];
        chunk.reserve((to - from) / 2);
        chunk.resize(8);
        if (!s) { chunk.push_back(0x78); chunk.push_back(0x5E); }  // zlib, 32K back
        deflate(filtered.data(), from, to, s + 1 == strips, chunk);
        closeChunk(chunk, 0, "IDAT");
        sums[s] = adlerOf(filtered.data() + from, to - from);
    });

    uint32_t sum = 1;
    std::size_t size = 128;
    for (std::size_t s = 0; s < strips; ++s) {
        sum = adlerJoined(sum, sums[s], std::min(rows * line, filtered.size() - s * rows * line));
        size += packed[s].size();
    }
    out.reserve(size);
    static constexpr std::array<uint8_t, 8> kSignature{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    static constexpr std::array<uint8_t, 4> kKind{0, 4, 2, 6};  // grey, grey and alpha, RGB, RGBA
    out.assign(kSignature.begin(), kSignature.end());
    std::size_t at = out.size();
    out.resize(at + 8 + 13);
    put32(out.data() + at + 8, static_cast<uint32_t>(width));
    put32(out.data() + at + 12, static_cast<uint32_t>(height));
    out[at + 16] = 8;
    out[at + 17] = kKind[channels - 1];
    closeChunk(out, at, "IHDR");
    for (const auto& chunk : packed) out.insert(out.end(), chunk.begin(), chunk.end());
    at = out.size();
    out.resize(at + 12);
    put32(out.data() + at + 8, sum);
    closeChunk(out, at, "IDAT");
    at = out.size();
    out.resize(at + 8);
    closeChunk(out, at, "IEND");
    return true;
}

}  // namespace broimage
