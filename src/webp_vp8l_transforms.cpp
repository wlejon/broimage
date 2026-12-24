// What a lossless WebP did to its pixels, undone (webp_vp8l_transforms.h).

#include "webp_vp8l_transforms.h"

#include "simd.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>

namespace broimage::detail {
namespace {

inline uint32_t mean(uint32_t a, uint32_t b) { return (((a ^ b) & 0xfefefefeu) >> 1) + (a & b); }

using simd::S16;
using simd::U8;
inline U8 one(uint32_t v) { return simd::loadQuarter(reinterpret_cast<const uint8_t*>(&v)); }
inline U8 four(const uint32_t* p) { return simd::load(reinterpret_cast<const uint8_t*>(p)); }
inline void put(uint32_t* p, U8 v) { simd::store(reinterpret_cast<uint8_t*>(p), v); }
inline void putOne(uint32_t* p, U8 v) { simd::storeQuarter(reinterpret_cast<uint8_t*>(p), v); }
inline U8 mean(U8 a, U8 b) { return simd::add8(a & b, simd::shrU8<1>(a ^ b)); }

/// Those that look only at the row above, four at once.
template <class Guess>
void addAbove(const uint32_t* in, const uint32_t* up, int n, uint32_t* out, Guess guess) {
    int i = 0;
    // Four are written before the next four are looked at: `up` is a row behind `out`.
    for (; i + 4 <= n; i += 4) put(out + i, simd::add8(four(in + i), guess(up + i)));
    for (; i < n; ++i) {
        uint32_t near[6];  // up[-1] to up[4], as guess() may look
        std::memcpy(near, up + i - 1, 12);
        std::memset(near + 3, 0, 12);
        putOne(out + i, simd::add8(one(in[i]), guess(near + 1)));
    }
}
/// Those that look at the pixel before.
template <class Guess>
void addAfter(const uint32_t* in, const uint32_t* up, int n, uint32_t* out, Guess guess) {
    uint32_t left = out[-1];
    for (int i = 0; i < n; ++i) out[i] = left = addPixels(in[i], guess(left, up + i));
}

inline int apart(uint32_t a, uint32_t b, int shift) { return std::abs(static_cast<int>((a >> shift) & 255) - static_cast<int>((b >> shift) & 255)); }

void predict(int mode, const uint32_t* in, const uint32_t* up, int n, uint32_t* out) {
    switch (mode) {
    case 1: addAfter(in, up, n, out, [](uint32_t l, const uint32_t*) { return l; }); break;
    case 2: addAbove(in, up, n, out, [](const uint32_t* t) { return four(t); }); break;
    case 3: addAbove(in, up, n, out, [](const uint32_t* t) { return four(t + 1); }); break;
    case 4: addAbove(in, up, n, out, [](const uint32_t* t) { return four(t - 1); }); break;
    case 5: addAfter(in, up, n, out, [](uint32_t l, const uint32_t* t) { return mean(mean(l, t[1]), t[0]); }); break;
    case 6: addAfter(in, up, n, out, [](uint32_t l, const uint32_t* t) { return mean(l, t[-1]); }); break;
    case 7: addAfter(in, up, n, out, [](uint32_t l, const uint32_t* t) { return mean(l, t[0]); }); break;
    case 8: addAbove(in, up, n, out, [](const uint32_t* t) { return mean(four(t - 1), four(t)); }); break;
    case 9: addAbove(in, up, n, out, [](const uint32_t* t) { return mean(four(t), four(t + 1)); }); break;
    case 10: addAfter(in, up, n, out, [](uint32_t l, const uint32_t* t) { return mean(mean(l, t[-1]), mean(t[0], t[1])); }); break;
    case 11:  // the left one or the one above, whichever the gradient is nearer to
        addAfter(in, up, n, out, [](uint32_t l, const uint32_t* t) {
            int by = 0;
            for (int s = 0; s < 32; s += 8) by += apart(l, t[-1], s) - apart(t[0], t[-1], s);
            return by <= 0 ? t[0] : l;
        });
        break;
    case 12: {  // left + above - what is above and left
        U8 left = one(out[-1]);
        for (int i = 0; i < n; ++i) {
            const S16 grown = simd::widenLo(one(up[i])) - simd::widenLo(one(up[i - 1]));
            const S16 sum = simd::widenLo(left) + grown;
            left = simd::add8(one(in[i]), simd::narrow(sum, sum));
            putOne(out + i, left);
        }
        break;
    }
    case 13: {  // their mean, and half its way from what is above and left
        U8 left = one(out[-1]);
        for (int i = 0; i < n; ++i) {
            const S16 m = simd::widenLo(mean(left, one(up[i]))), d = m - simd::widenLo(one(up[i - 1]));
            const S16 sum = m + simd::shr<1>(d + simd::shrU<15>(d));  // halves go toward nothing
            left = simd::add8(one(in[i]), simd::narrow(sum, sum));
            putOne(out + i, left);
        }
        break;
    }
    default:
        for (int i = 0; i < n; ++i) out[i] = addPixels(in[i], 0xff000000u);
    }
}

void undoPredictor(const LosslessTransform& t, int y, int n, const uint32_t* in, uint32_t* out) {
    const int w = t.width, mask = (1 << t.bits) - 1, across = (w + mask) >> t.bits;
    for (int row = y; row < y + n; ++row, in += w, out += w) {
        if (!row) {
            out[0] = addPixels(in[0], 0xff000000u);
            predict(1, in + 1, in, w - 1, out + 1);
            continue;
        }
        const uint32_t* mode = t.data.data() + static_cast<std::size_t>(row >> t.bits) * across;
        out[0] = addPixels(in[0], out[-w]);
        for (int x = 1; x < w;) {
            const int to = std::min(w, (x & ~mask) + mask + 1);
            predict(static_cast<int>(*mode++ >> 8) & 15, in + x, out + x - w, to - x, out + x);
            x = to;
        }
    }
}

void undoColour(const LosslessTransform& t, int y, int n, const uint32_t* in, uint32_t* out) {
    const int w = t.width, mask = (1 << t.bits) - 1, across = (w + mask) >> t.bits;
    for (int row = y; row < y + n; ++row, in += w, out += w) {
        const uint32_t* by = t.data.data() + static_cast<std::size_t>(row >> t.bits) * across;
        for (int x = 0; x < w; x += mask + 1, ++by) {
            const int greenToRed = static_cast<int8_t>(*by), greenToBlue = static_cast<int8_t>(*by >> 8), redToBlue = static_cast<int8_t>(*by >> 16);
            for (int i = x, to = std::min(w, x + mask + 1); i < to; ++i) {
                const uint32_t v = in[i];
                const int green = static_cast<int8_t>(v >> 8);
                const int red = static_cast<int>(v >> 16) + ((greenToRed * green) >> 5);
                const int blue = static_cast<int>(v) + ((greenToBlue * green) >> 5) + ((redToBlue * static_cast<int8_t>(red)) >> 5);
                out[i] = (v & 0xff00ff00u) | (static_cast<uint32_t>(red) & 255) << 16 | (static_cast<uint32_t>(blue) & 255);
            }
        }
    }
}

void undoPalette(const LosslessTransform& t, int n, const uint32_t* in, uint32_t* out) {
    const uint32_t* const colours = t.data.data();
    const int each = 8 >> t.bits, last = (1 << t.bits) - 1;
    const uint32_t mask = (1u << each) - 1;
    for (int row = 0; row < n; ++row)
        for (int x = 0; x < t.width; in += 1) {
            uint32_t v = *in >> 8 & 255;
            for (int k = 0; k <= last && x < t.width; ++k, ++x, v >>= each) *out++ = colours[v & mask];
        }
}

} // namespace

void pixelsToRgba(const uint32_t* from, int n, uint8_t* to) {
    if constexpr (std::endian::native == std::endian::little) {
        for (int i = 0; i < n; ++i) {
            const uint32_t v = from[i], o = (v & 0xff00ff00u) | (v >> 16 & 255) | (v & 255) << 16;
            std::memcpy(to + 4 * i, &o, 4);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            const uint32_t o = from[i] << 8 | from[i] >> 24;
            std::memcpy(to + 4 * i, &o, 4);
        }
    }
}

LosslessUndo::LosslessUndo(const std::vector<LosslessTransform>& transforms, int width)
    : transforms_(transforms), memory_(std::make_unique_for_overwrite<uint32_t[]>(static_cast<std::size_t>(width) * 17 + 1)), work_(memory_.get() + width + 1) {}

const uint32_t* LosslessUndo::rows(const uint32_t* stored, int y, int n) {
    const uint32_t* from = stored;
    for (std::size_t k = transforms_.size(); k--;) {
        const LosslessTransform& t = transforms_[k];
        const std::size_t size = static_cast<std::size_t>(t.width) * n;
        switch (t.kind) {
        case LosslessTransform::Predictor:
            if (y) std::copy(above_.begin(), above_.end(), work_ - t.width);
            undoPredictor(t, y, n, from, work_);
            above_.assign(work_ + size - t.width, work_ + size);
            break;
        case LosslessTransform::Colour: undoColour(t, y, n, from, work_); break;
        case LosslessTransform::SubtractGreen:
            for (std::size_t i = 0; i < size; ++i) {
                const uint32_t v = from[i], green = v >> 8 & 255;
                work_[i] = (v & 0xff00ff00u) | (((v & 0x00ff00ffu) + (green << 16 | green)) & 0x00ff00ffu);
            }
            break;
        case LosslessTransform::Palette:
            if (from == work_) {  // it grows: out of its own way
                const std::size_t packed = static_cast<std::size_t>((t.width + (1 << t.bits) - 1) >> t.bits) * n;
                uint32_t* const end = work_ + size;
                std::memmove(end - packed, work_, packed * 4);
                from = end - packed;
            }
            undoPalette(t, n, from, work_);
            break;
        }
        from = work_;
    }
    return from;
}

} // namespace broimage::detail
