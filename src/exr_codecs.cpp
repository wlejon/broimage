// OpenEXR's compressions (exr_codecs.h).

#include "exr_codecs.h"

#include "deflate.h"
#include "half.h"
#include "tiff_codecs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace broimage::detail {

namespace {

uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }

/// Bytes stored as differences, the even ones before the odd.
void restore(std::vector<uint8_t>& t, uint8_t* dst) {
    for (std::size_t i = 1; i < t.size(); ++i) t[i] = uint8_t(t[i - 1] + t[i] - 128);
    const std::size_t half = (t.size() + 1) / 2;
    for (std::size_t i = 0; i < t.size(); ++i) dst[i] = t[i / 2 + (i & 1 ? half : 0)];
}

/// Whether line y of a channel is there; each(channel, row) for all that are, in a chunk's order.
template <class Each>
void rows_of(const ExrChunk& c, Each each) {
    std::vector<uint32_t> row(c.channels.size(), 0);
    for (uint32_t l = 0; l < c.lines; ++l)
        for (std::size_t i = 0; i < c.channels.size(); ++i) {
            const ExrSpan& s = c.channels[i];
            if ((int64_t(c.y) + l) % s.every == 0 && row[i] < s.h) each(i, row[i]++);
        }
}

std::size_t sample_size(const ExrSpan& s) { return s.type == 1 ? 2 : 4; }

/// Channels whole, one after another, put in a chunk's order.
void interleave(const ExrChunk& c, const uint8_t* whole, uint8_t* dst) {
    std::vector<std::size_t> start;
    std::size_t at = 0;
    for (const ExrSpan& s : c.channels) {
        start.push_back(at);
        at += std::size_t(s.w) * s.h * sample_size(s);
    }
    rows_of(c, [&](std::size_t i, uint32_t row) {
        const std::size_t n = c.channels[i].w * sample_size(c.channels[i]);
        std::memcpy(dst, whole + start[i] + row * n, n);
        dst += n;
    });
}

// ---- PIZ: Huffman, then a wavelet, then a table of the values in use ---------

class HighBits {  // high bit first
public:
    HighBits(const uint8_t* d, std::size_t n) : d_(d), n_(n) {}
    uint64_t peek(int bits) const {
        const std::size_t byte = at_ >> 3;
        const int in = int(at_ & 7);
        uint64_t v = 0;
        for (std::size_t i = 0; i < 8; ++i) v = v << 8 | (byte + i < n_ ? d_[byte + i] : 0);
        if (in) v = v << in | (byte + 8 < n_ ? d_[byte + 8] : 0) >> (8 - in);
        return v >> (64 - bits);
    }
    void skip(int bits) { at_ += std::size_t(bits); }
    uint32_t read(int bits) {
        const uint32_t v = uint32_t(peek(bits));
        skip(bits);
        return v;
    }
    std::size_t at() const { return at_; }

private:
    const uint8_t* d_;
    std::size_t n_, at_ = 0;
};

bool unhuffman(const uint8_t* src, std::size_t n, std::vector<uint16_t>& out) {
    if (out.empty()) return true;
    if (n < 20) return false;
    const uint32_t first = le32(src), last = le32(src + 4), bits = le32(src + 12);
    if (first > 65536 || last > 65536 || first > last) return false;
    src += 20;
    n -= 20;
    std::vector<uint8_t> length(65537, 0);
    HighBits t(src, n);
    for (uint32_t i = first; i <= last;) {
        if (t.at() > n * 8) return false;
        const uint32_t l = t.read(6);
        if (l < 59) {
            length[i++] = uint8_t(l);
            continue;
        }
        const uint32_t run = l == 63 ? t.read(8) + 6 : l - 57;
        if (run > last - i + 1) return false;
        i += run;
    }
    const std::size_t start = (t.at() + 7) / 8;
    if (start > n || (uint64_t(bits) + 7) / 8 > n - start) return false;

    // The longest codes are the smallest.
    std::array<uint64_t, 60> count{}, code{}, index{};
    for (const uint8_t l : length) if (l) ++count[l];
    for (int l = 58; l > 1; --l) code[std::size_t(l) - 1] = (code[std::size_t(l)] + count[std::size_t(l)]) >> 1;
    for (std::size_t l = 1; l < 59; ++l) index[l + 1] = index[l] + count[l];
    std::vector<uint32_t> symbols(static_cast<std::size_t>(index[59]));
    auto next = index;
    for (uint32_t i = 0; i < 65537; ++i) if (length[i]) symbols[std::size_t(next[length[i]]++)] = i;
    std::vector<uint32_t> fast(1u << 12, 0);  // symbol << 8 | length
    for (std::size_t l = 1; l <= 12; ++l)
        for (uint64_t k = 0; k < count[l]; ++k) {
            const uint64_t from = (code[l] + k) << (12 - l);
            if (from >= fast.size()) return false;
            std::fill_n(fast.begin() + std::ptrdiff_t(from), std::size_t(1) << (12 - l), symbols[std::size_t(index[l] + k)] << 8 | uint32_t(l));
        }

    HighBits b(src + start, n - start);
    for (std::size_t i = 0; i < out.size();) {
        uint32_t symbol = 0;
        if (const uint32_t f = fast[std::size_t(b.peek(12))]) {
            symbol = f >> 8;
            b.skip(int(f & 255));
        } else {
            const uint64_t ahead = b.peek(58);
            std::size_t l = 13;
            for (; l < 59; ++l) {
                const uint64_t v = ahead >> (58 - l);
                if (v >= code[l] && v - code[l] < count[l]) {
                    symbol = symbols[std::size_t(index[l] + v - code[l])];
                    break;
                }
            }
            if (l == 59) return false;
            b.skip(int(l));
        }
        if (symbol == last) {  // the one before, again and again
            const uint32_t run = b.read(8);
            if (!i || run > out.size() - i) return false;
            std::fill_n(out.begin() + std::ptrdiff_t(i), run, out[i - 1]);
            i += run;
        } else {
            out[i++] = uint16_t(symbol);
        }
        if (b.at() > bits) return false;
    }
    return true;
}

void unpair(bool small, uint16_t l, uint16_t h, uint16_t& a, uint16_t& b) {
    if (small) {
        const int hi = int16_t(h), first = int16_t(l) + (hi & 1) + (hi >> 1);
        a = uint16_t(first);
        b = uint16_t(first - hi);
    } else {
        const int second = (l - (h >> 1)) & 0xFFFF;
        a = uint16_t(h + second - 0x8000);
        b = uint16_t(second);
    }
}

void unwavelet(uint16_t* p, std::size_t nx, std::size_t ox, std::size_t ny, std::size_t oy, bool small) {
    const std::size_t n = std::min(nx, ny);
    std::size_t far = 1;
    while (far <= n) far <<= 1;
    far >>= 1;
    for (std::size_t near_by = far >> 1; near_by; far = near_by, near_by >>= 1) {
        const std::size_t right = ox * near_by, down = oy * near_by;
        std::size_t y = 0;
        for (; y + far <= ny; y += far) {
            std::size_t x = 0;
            for (; x + far <= nx; x += far) {
                uint16_t* q = p + y * oy + x * ox;
                uint16_t a, b, c, d;
                unpair(small, q[0], q[down], a, b);
                unpair(small, q[right], q[down + right], c, d);
                unpair(small, a, c, q[0], q[right]);
                unpair(small, b, d, q[down], q[down + right]);
            }
            if (nx & near_by) {
                uint16_t* q = p + y * oy + x * ox;
                unpair(small, uint16_t(q[0]), uint16_t(q[down]), q[0], q[down]);
            }
        }
        if (ny & near_by)
            for (std::size_t x = 0; x + far <= nx; x += far) {
                uint16_t* q = p + y * oy + x * ox;
                unpair(small, uint16_t(q[0]), uint16_t(q[right]), q[0], q[right]);
            }
    }
}

// ---- B44: blocks of 4x4 halves in 14 bytes, or 3 ----------------------------

void unblock(const uint8_t* b, uint16_t* s) {
    const int shift = b[2] >> 2;
    const uint32_t bias = 0x20u << shift;
    // Sixteen numbers of 6 bits after the first; which each is added to.
    uint32_t v[16];
    v[0] = uint32_t(b[0]) << 8 | b[1];
    static constexpr uint8_t kPlace[15] = {4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
    static constexpr uint8_t kFrom[15] = {0, 4, 8, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14};
    for (std::size_t i = 0; i < 15; ++i) {
        const std::size_t at = 22 + i * 6;
        const uint32_t two = uint32_t(b[at / 8]) << 8 | (at / 8 + 1 < 14 ? b[at / 8 + 1] : 0);
        v[kPlace[i]] = v[kFrom[i]] + ((two >> (10 - at % 8) & 0x3F) << shift) - bias;
    }
    for (std::size_t i = 0; i < 16; ++i) s[i] = uint16_t(v[i]);
}

uint16_t from_log(uint16_t h) {
    const float f = half_to_float(h);
    if (!std::isfinite(f)) return 0;
    return float_to_half(std::min(65504.f, std::exp(f / 8)));
}

} // namespace

bool exr_unhuffman(const uint8_t* src, std::size_t n, std::vector<uint16_t>& out) { return unhuffman(src, n, out); }
void exr_interleave(const ExrChunk& chunk, const uint8_t* whole, uint8_t* dst) { interleave(chunk, whole, dst); }

bool exr_unrun(const uint8_t* src, std::size_t n, std::vector<uint8_t>& t, std::size_t size) {
    t.clear();
    t.reserve(size);
    for (std::size_t i = 0; i < n;) {
        const int run = int8_t(src[i++]);
        const std::size_t count = std::size_t(run < 0 ? -run : run + 1);
        if (count > size - t.size()) return false;
        if (run < 0) {
            if (count > n - i) return false;
            t.insert(t.end(), src + i, src + i + count);
            i += count;
        } else {
            if (i >= n) return false;
            t.insert(t.end(), count, src[i++]);
        }
    }
    return t.size() == size;
}

bool exr_rle(const uint8_t* src, std::size_t n, uint8_t* dst, std::size_t size) {
    std::vector<uint8_t> t;
    if (!exr_unrun(src, n, t, size)) return false;
    restore(t, dst);
    return true;
}

bool exr_zip(const uint8_t* src, std::size_t n, uint8_t* dst, std::size_t size) {
    std::vector<uint8_t> t(size);
    if (!tiff_inflate(src, n, t.data(), size)) return false;
    restore(t, dst);
    return true;
}

bool exr_piz(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size) {
    if (n < 4) return false;
    const std::size_t least = src[0] | std::size_t(src[1]) << 8, most = src[2] | std::size_t(src[3]) << 8;
    src += 4;
    n -= 4;
    std::array<uint8_t, 8192> used{};
    if (least <= most) {
        if (most >= used.size() || most - least + 1 > n) return false;
        std::memcpy(&used[least], src, most - least + 1);
        src += most - least + 1;
        n -= most - least + 1;
    }
    std::vector<uint16_t> table(65536, 0);
    std::size_t values = 0;
    for (std::size_t i = 0; i < 65536; ++i) if (!i || used[i >> 3] >> (i & 7) & 1) table[values++] = uint16_t(i);
    if (n < 4) return false;
    const uint32_t length = le32(src);
    if (length > n - 4) return false;
    std::vector<uint16_t> px(size / 2);
    if (!unhuffman(src + 4, length, px)) return false;
    std::size_t at = 0;
    for (const ExrSpan& s : chunk.channels) {
        const std::size_t words = sample_size(s) / 2;
        for (std::size_t k = 0; k < words; ++k) unwavelet(px.data() + at + k, s.w, words, s.h, s.w * words, values <= 1u << 14);
        at += std::size_t(s.w) * s.h * words;
    }
    std::vector<uint8_t> whole(size);
    for (std::size_t i = 0; i < px.size(); ++i) {
        const uint16_t v = table[px[i]];
        whole[i * 2] = uint8_t(v);
        whole[i * 2 + 1] = uint8_t(v >> 8);
    }
    interleave(chunk, whole.data(), dst);
    return true;
}

bool exr_pxr24(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size) {
    const auto planes = [](const ExrSpan& s) { return s.type == 0 ? 4u : s.type == 1 ? 2u : 3u; };
    std::size_t stored = 0;
    for (const ExrSpan& s : chunk.channels) stored += std::size_t(s.w) * s.h * planes(s);
    std::vector<uint8_t> t(stored);
    if (stored > size || !tiff_inflate(src, n, t.data(), stored)) return false;
    const uint8_t* p = t.data();
    rows_of(chunk, [&](std::size_t c, uint32_t) {
        const ExrSpan& s = chunk.channels[c];
        const uint32_t many = planes(s);
        uint32_t v = 0;
        for (uint32_t x = 0; x < s.w; ++x) {
            uint32_t d = 0;
            for (uint32_t k = 0; k < many; ++k) d = d << 8 | p[std::size_t(k) * s.w + x];
            v += s.type == 2 ? d << 8 : d;
            for (std::size_t k = 0; k < sample_size(s); ++k) *dst++ = uint8_t(v >> (8 * k));
        }
        p += std::size_t(many) * s.w;
    });
    return true;
}

bool exr_b44(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size) {
    std::vector<uint8_t> whole(size);
    std::size_t at = 0;
    for (const ExrSpan& s : chunk.channels) {
        uint8_t* out = whole.data() + at;
        const std::size_t bytes = std::size_t(s.w) * s.h * sample_size(s);
        at += bytes;
        if (s.type != 1) {
            if (bytes > n) return false;
            std::memcpy(out, src, bytes);
            src += bytes;
            n -= bytes;
            continue;
        }
        for (uint32_t y = 0; y < s.h; y += 4)
            for (uint32_t x = 0; x < s.w; x += 4) {
                uint16_t v[16];
                if (n < 3) return false;
                const bool flat = src[2] >= 13 << 2;
                const std::size_t took = flat ? 3 : 14;
                if (n < took) return false;
                if (flat) std::fill_n(v, 16, uint16_t(src[0] << 8 | src[1]));
                else unblock(src, v);
                src += took;
                n -= took;
                for (uint32_t i = 0; i < 16; ++i) {
                    if (x + i % 4 >= s.w || y + i / 4 >= s.h) continue;
                    uint16_t h = v[i] & 0x8000 ? uint16_t(v[i] & 0x7FFF) : uint16_t(~v[i]);
                    if (s.perceptual) h = from_log(h);
                    uint8_t* to = out + (std::size_t(y + i / 4) * s.w + x + i % 4) * 2;
                    to[0] = uint8_t(h);
                    to[1] = uint8_t(h >> 8);
                }
            }
    }
    interleave(chunk, whole.data(), dst);
    return true;
}

std::vector<uint8_t> exr_pack(const uint8_t* src, std::size_t n, bool rle) {
    std::vector<uint8_t> t(n);
    const std::size_t half = (n + 1) / 2;
    for (std::size_t i = 0; i < n; ++i) t[i / 2 + (i & 1 ? half : 0)] = src[i];
    for (std::size_t i = n; i-- > 1;) t[i] = uint8_t(t[i] - t[i - 1] + 128);
    std::vector<uint8_t> out;
    if (!rle) {
        out = deflated(t.data(), n);
    } else {
        for (std::size_t i = 0; i < n;) {
            std::size_t run = 1;
            while (i + run < n && run < 128 && t[i + run] == t[i]) ++run;
            if (run >= 3) {
                out.push_back(uint8_t(run - 1));
                out.push_back(t[i]);
                i += run;
                continue;
            }
            std::size_t end = i + 1;
            while (end < n && end - i < 127 && !(end + 2 < n && t[end] == t[end + 1] && t[end] == t[end + 2])) ++end;
            out.push_back(uint8_t(-int(end - i)));
            out.insert(out.end(), t.begin() + std::ptrdiff_t(i), t.begin() + std::ptrdiff_t(end));
            i = end;
        }
    }
    if (out.size() >= n) out.clear();
    return out;
}

} // namespace broimage::detail
