// WebP's lossy pictures: a VP8 key frame (RFC 6386). Bits are read a row of
// blocks at a time on one thread, a second builds the rows' pixels, a third
// smooths their edges and makes their colours, a few rows between them.

#include "decode_webp.h"

#include "parallel.h"
#include "webp_vp8_pixels.h"
#include "webp_vp8_tables.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <thread>
#include <vector>

namespace broimage::detail {
namespace {

using namespace vp8;

constexpr int kRing = 8;  // rows of blocks held at once

// ---- Bits ------------------------------------------------------------------

/// The arithmetic decoder. Past the end it reads zeros and says so.
class Bits {
public:
    Bits() = default;
    Bits(const uint8_t* data, std::size_t size) : p_(data), end_(data + size) { load(); }

    int bit(int odds) {
        if (count_ < 0) load();
        const uint32_t split = (range_ * static_cast<uint32_t>(odds)) >> 8;
        const bool one = static_cast<uint32_t>(value_ >> count_) > split;
        uint32_t range;
        if (one) {
            range = range_ - split;
            value_ -= uint64_t{split + 1} << count_;
        } else {
            range = split + 1;
        }
        const int shift = std::countl_zero(range) - 24;
        range_ = (range << shift) - 1;
        count_ -= shift;
        return one;
    }
    int signedOf(int v) {
        if (count_ < 0) load();
        const uint32_t split = range_ >> 1;
        const int32_t mask = static_cast<int32_t>(split - static_cast<uint32_t>(value_ >> count_)) >> 31;
        value_ -= uint64_t{(split + 1) & static_cast<uint32_t>(mask)} << count_;
        range_ = (range_ + static_cast<uint32_t>(mask)) | 1;
        --count_;
        return (v ^ mask) - mask;
    }
    bool flag() { return bit(128); }
    int number(int bits) {
        int v = 0;
        while (bits--) v = v << 1 | bit(128);
        return v;
    }
    int withSign(int bits) {
        const int v = number(bits);
        return flag() ? -v : v;
    }
    int maybe(int bits) { return flag() ? withSign(bits) : 0; }
    bool past_end() const { return past_; }

private:
    const uint8_t *p_ = nullptr, *end_ = nullptr;
    uint64_t value_ = 0;
    uint32_t range_ = 254;  // less one
    int count_ = -8;
    bool past_ = false;

    void load() {
        if (end_ - p_ >= 8) [[likely]] {
            uint64_t v = 0;
            std::memcpy(&v, p_, 8);
            if constexpr (std::endian::native == std::endian::little) {
                v = (v & 0x00ff00ff00ff00ffull) << 8 | (v >> 8 & 0x00ff00ff00ff00ffull);
                v = (v & 0x0000ffff0000ffffull) << 16 | (v >> 16 & 0x0000ffff0000ffffull);
                v = v << 32 | v >> 32;
            }
            value_ = value_ << 56 | v >> 8;
            count_ += 56;
            p_ += 7;
            return;
        }
        value_ <<= 8;
        count_ += 8;
        if (p_ < end_) value_ |= *p_++;
        else past_ = true;
    }
};

// ---- What a block is -------------------------------------------------------

struct Block {
    int16_t coefficients[384];
    uint32_t light = 0;   // two bits to a 4x4, the first highest: 2 all of it, 1 only its first, 0 nothing
    uint32_t chroma = 0;
    std::array<uint8_t, 16> guess{};
    uint8_t chromaGuess = 0, segment = 0;
    bool small = false;   // 4x4s guessed one by one
    bool skip = false, inner = false;
};

struct Steps { int first[2], light[2], chroma[2]; };  // of the first coefficient, of the rest

struct Above { uint8_t y[16], u[8], v[8]; };

class Picture {
public:
    Picture(uint8_t* rgba, std::size_t stride) : rgba_(rgba), stride_(stride) {}

    bool header(const uint8_t* d, std::size_t n);
    bool decode();

private:
    uint8_t* rgba_;
    std::size_t stride_;
    int width_ = 0, height_ = 0, across_ = 0, down_ = 0;  // the last two in blocks
    Bits bits_;
    std::array<Bits, 8> parts_;
    int partMask_ = 0;
    bool mapped_ = false, skips_ = false;
    std::array<int, 3> segmentOdds_{255, 255, 255};
    int skipOdds_ = 0;
    std::array<Steps, 4> steps_{};
    uint8_t odds_[4][17][3][11];
    enum { None, Simple, Normal } smoothing_ = None;
    Smooth smooth_[4][2];

    // Reading.
    std::vector<Block> blocks_;
    std::vector<uint8_t> modesAbove_, setAbove_, firstAbove_;
    // Building.
    std::unique_ptr<uint8_t[]> y_, u_, v_;
    std::size_t strideY_ = 0, strideC_ = 0;
    std::vector<Above> above_;

    Block* row(int y) { return blocks_.data() + static_cast<std::size_t>(y % kRing) * across_; }
    uint8_t* lightRow(int y) { return y_.get() + static_cast<std::size_t>(y % (kRing * 16)) * strideY_; }
    uint8_t* chromaRow(uint8_t* plane, int y) { return plane + static_cast<std::size_t>(y % (kRing * 8)) * strideC_; }

    void modes(Block& b, uint8_t* above, uint8_t* left);
    int coefficients(Bits& bits, int kind, int context, const int* steps, int from, int16_t* out);
    void residual(Bits& bits, Block& b, uint8_t& above, uint8_t& left, uint8_t& firstAbove, uint8_t& firstLeft);
    bool read(int y);
    void build(int y);
    void smoothRow(int y);
    void colours(int y);
};

bool Picture::header(const uint8_t* d, std::size_t n) {
    if (!vp8_info(d, n, n + 1, width_, height_)) return false;
    across_ = (width_ + 15) >> 4;
    down_ = (height_ + 15) >> 4;
    const std::size_t first = (static_cast<std::size_t>(d[0]) | static_cast<std::size_t>(d[1]) << 8 | static_cast<std::size_t>(d[2]) << 16) >> 5;
    d += 10;
    n -= 10;
    if (first > n) return false;
    bits_ = Bits(d, first);
    d += first;
    n -= first;

    bits_.number(2);  // colour space, and whether clamping is needed: it is done
    const bool segments = bits_.flag();
    bool absolute = true;
    std::array<int, 4> quantizer{}, strength{};
    if (segments) {
        mapped_ = bits_.flag();
        if (bits_.flag()) {
            absolute = bits_.flag();
            for (int& q : quantizer) q = bits_.maybe(7);
            for (int& s : strength) s = bits_.maybe(6);
        }
        if (mapped_) for (int& o : segmentOdds_) o = bits_.flag() ? bits_.number(8) : 255;
    }

    const bool simple = bits_.flag();
    const int level = bits_.number(6), sharpness = bits_.number(3);
    int deltaAll = 0, deltaSmall = 0;
    if (bits_.flag() && bits_.flag()) {
        for (int i = 0; i < 4; ++i) { const int v = bits_.maybe(6); if (!i) deltaAll = v; }
        for (int i = 0; i < 4; ++i) { const int v = bits_.maybe(6); if (!i) deltaSmall = v; }
    }
    smoothing_ = !level ? None : simple ? Simple : Normal;
    for (int s = 0; s < 4; ++s)
        for (int small = 0; small < 2; ++small) {
            const int own = segments ? strength[static_cast<std::size_t>(s)] + (absolute ? 0 : level) : level;
            const int l = std::clamp(own + deltaAll + (small ? deltaSmall : 0), 0, 63);
            if (!l) continue;
            int inner = l;
            if (sharpness) inner = std::min(inner >> (sharpness > 4 ? 2 : 1), 9 - sharpness);
            inner = std::max(inner, 1);
            smooth_[s][small] = {2 * l + inner, inner, l >= 40 ? 2 : l >= 15 ? 1 : 0};
        }

    const int parts = 1 << bits_.number(2);
    partMask_ = parts - 1;
    const std::size_t sizes = 3 * static_cast<std::size_t>(parts - 1);
    if (bits_.past_end() || n < sizes) return false;
    const uint8_t* size = d;
    d += sizes;
    n -= sizes;
    for (int p = 0; p < parts; ++p, size += 3) {
        const std::size_t told = p == parts - 1 ? n : std::min<std::size_t>(n, static_cast<std::size_t>(size[0]) | static_cast<std::size_t>(size[1]) << 8 | static_cast<std::size_t>(size[2]) << 16);
        if (p == parts - 1 && !n) return false;
        parts_[static_cast<std::size_t>(p)] = Bits(d, told);
        d += told;
        n -= told;
    }

    const int base = bits_.number(7), d1 = bits_.maybe(4), d2 = bits_.maybe(4), a2 = bits_.maybe(4), dc = bits_.maybe(4), ac = bits_.maybe(4);
    for (int s = 0; s < 4; ++s) {
        const int q = segments ? quantizer[static_cast<std::size_t>(s)] + (absolute ? 0 : base) : base;
        const auto at = [&](int by, int most = 127) { return std::clamp(q + by, 0, most); };
        steps_[static_cast<std::size_t>(s)] = {{kDcSteps[at(d2)] * 2, std::max(kAcSteps[at(a2)] * 155 / 100, 8)}, {kDcSteps[at(d1)], kAcSteps[at(0)]}, {kDcSteps[at(dc, 117)], kAcSteps[at(ac)]}};
    }
    bits_.flag();  // whether the odds are kept for a next frame: there is none
    static constexpr std::array<int, 17> kBand{0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0};
    uint8_t told[4][8][3][11];
    for (int t = 0; t < 4; ++t) {
        for (int b = 0; b < 8; ++b)
            for (int c = 0; c < 3; ++c)
                for (int p = 0; p < 11; ++p) told[t][b][c][p] = bits_.bit(kOddsChange[t][b][c][p]) ? static_cast<uint8_t>(bits_.number(8)) : kOdds[t][b][c][p];
        for (std::size_t i = 0; i < 17; ++i) std::memcpy(odds_[t][i], told[t][kBand[i]], sizeof odds_[t][i]);
    }
    skips_ = bits_.flag();
    if (skips_) skipOdds_ = bits_.number(8);
    return !bits_.past_end();
}

void Picture::modes(Block& b, uint8_t* above, uint8_t* left) {
    Bits& r = bits_;
    b.segment = 0;
    if (mapped_) b.segment = static_cast<uint8_t>(r.bit(segmentOdds_[0]) ? 2 + r.bit(segmentOdds_[2]) : r.bit(segmentOdds_[1]));
    b.skip = skips_ && r.bit(skipOdds_);
    b.small = !r.bit(145);
    if (!b.small) {
        const uint8_t m = r.bit(156) ? (r.bit(128) ? Gradient : Horizontal) : r.bit(163) ? Vertical : Mean;
        b.guess[0] = m;
        std::memset(above, m, 4);
        std::memset(left, m, 4);
    } else {
        for (int y = 0; y < 4; ++y) {
            uint8_t m = left[y];
            for (int x = 0; x < 4; ++x) {
                const uint8_t* const o = kModeOdds[above[x]][m];
                m = !r.bit(o[0]) ? Mean
                  : !r.bit(o[1]) ? Gradient
                  : !r.bit(o[2]) ? Vertical
                  : !r.bit(o[3]) ? (!r.bit(o[4]) ? Horizontal : !r.bit(o[5]) ? DownRight : VerticalRight)
                  : !r.bit(o[6]) ? DownLeft
                  : !r.bit(o[7]) ? VerticalLeft
                  : !r.bit(o[8]) ? HorizontalDown : HorizontalUp;
                above[x] = m;
                b.guess[static_cast<std::size_t>(4 * y + x)] = m;
            }
            left[y] = m;
        }
    }
    b.chromaGuess = !r.bit(142) ? Mean : !r.bit(114) ? Vertical : r.bit(183) ? Gradient : Horizontal;
}

/// A 4x4's coefficients; the place after the last one there is.
int Picture::coefficients(Bits& shared, int kind, int context, const int* steps, int n, int16_t* out) {
    static constexpr std::array<uint8_t, 16> kPlace{0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15};
    static constexpr uint8_t kLong[4][12]{{173, 148, 140, 0}, {176, 155, 140, 135, 0}, {180, 157, 141, 134, 130, 0}, {254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0}};
    const auto& odds = odds_[kind];
    const uint8_t* o = odds[n][context];
    if (!shared.bit(o[0])) return n;
    Bits r = shared;  // where the compiler can keep it in registers
    for (;;) {
        while (!r.bit(o[1])) {
            o = odds[++n][0];
            if (n == 16) { shared = r; return 16; }
        }
        int v;
        if (!r.bit(o[2])) {
            v = 1;
            o = odds[n + 1][1];
        } else {
            if (!r.bit(o[3])) {
                v = !r.bit(o[4]) ? 2 : 3 + r.bit(o[5]);
            } else if (!r.bit(o[6])) {
                if (!r.bit(o[7])) v = 5 + r.bit(159);
                else { v = 7 + 2 * r.bit(165); v += r.bit(145); }
            } else {
                const int high = r.bit(o[8]), which = 2 * high + r.bit(o[9 + high]);
                v = 0;
                for (const uint8_t* p = kLong[which]; *p; ++p) v = 2 * v + r.bit(*p);
                v += 3 + (8 << which);
            }
            o = odds[n + 1][2];
        }
        out[kPlace[static_cast<std::size_t>(n)]] = static_cast<int16_t>(r.signedOf(v) * steps[n > 0]);
        if (++n == 16 || !r.bit(o[0])) { shared = r; return n; }
    }
}

void Picture::residual(Bits& bits, Block& b, uint8_t& above, uint8_t& left, uint8_t& firstAbove, uint8_t& firstLeft) {
    const Steps& steps = steps_[b.segment];
    int16_t* c = b.coefficients;
    std::memset(c, 0, sizeof b.coefficients);
    int from = 0, kind = 3;
    if (!b.small) {
        int16_t first[16]{};
        const int n = coefficients(bits, 1, firstAbove + firstLeft, steps.first, 0, first);
        firstAbove = firstLeft = n > 0;
        if (n > 1) spreadFirst(first, c);
        else for (int i = 0; i < 16; ++i) c[16 * i] = static_cast<int16_t>((first[0] + 3) >> 3);
        from = 1;
        kind = 0;
    }
    const auto code = [&](int n) { return n > 1 ? 2u : c[0] ? 1u : 0u; };
    unsigned up = above, side = left, upOut = 0, sideOut = 0;
    b.light = b.chroma = 0;
    for (int y = 0; y < 4; ++y) {
        unsigned l = side >> y & 1;
        for (int x = 0; x < 4; ++x, c += 16) {
            const int n = coefficients(bits, kind, static_cast<int>(l + (up >> x & 1)), steps.light, from, c);
            l = n > from;
            up = (up & ~(1u << x)) | l << x;
            b.light = b.light << 2 | code(n);
        }
        sideOut |= l << y;
    }
    upOut = up & 15;
    for (int plane = 4; plane < 8; plane += 2)
        for (int y = 0; y < 2; ++y) {
            unsigned l = side >> (plane + y) & 1;
            for (int x = 0; x < 2; ++x, c += 16) {
                const int n = coefficients(bits, 2, static_cast<int>(l + (up >> (plane + x) & 1)), steps.chroma, 0, c);
                l = n > 0;
                up = (up & ~(1u << (plane + x))) | l << (plane + x);
                b.chroma = b.chroma << 2 | code(n);
            }
            sideOut |= l << (plane + y);
        }
    above = static_cast<uint8_t>(upOut | (up & 0xf0));
    left = static_cast<uint8_t>(sideOut);
}

bool Picture::read(int y) {
    Block* const blocks = row(y);
    uint8_t modesLeft[4]{Mean, Mean, Mean, Mean};
    for (int x = 0; x < across_; ++x) modes(blocks[x], &modesAbove_[4 * static_cast<std::size_t>(x)], modesLeft);
    if (bits_.past_end()) return false;
    Bits& bits = parts_[static_cast<std::size_t>(y & partMask_)];
    uint8_t left = 0, firstLeft = 0;
    for (int x = 0; x < across_; ++x) {
        Block& b = blocks[x];
        const std::size_t i = static_cast<std::size_t>(x);
        if (b.skip) {
            left = setAbove_[i] = 0;
            if (!b.small) firstLeft = firstAbove_[i] = 0;
            b.light = b.chroma = 0;
        } else {
            residual(bits, b, setAbove_[i], left, firstAbove_[i], firstLeft);
        }
        b.inner = b.small || b.light || b.chroma;
        if (bits.past_end()) return false;
    }
    return true;
}

void Picture::build(int y) {
    // One block's pixels with those around it.
    uint8_t room[kRow * 17 + 32 + 2 * (kRow * 9)];
    uint8_t* const light = room + kRow + 8;
    uint8_t* const cu = light + 16 * kRow + kRow;
    uint8_t* const cv = cu + 8 * kRow + kRow;
    const auto border = [&](uint8_t* p, int side, int beyond) {
        for (int k = 0; k < side; ++k) p[k * kRow - 1] = 129;
        if (y) p[-kRow - 1] = 129;
        else std::memset(p - kRow - 1, 127, static_cast<std::size_t>(side + beyond + 1));
    };
    border(light, 16, 4);
    border(cu, 8, 0);
    border(cv, 8, 0);
    const auto add = [](uint32_t how, const int16_t* c, uint8_t* to) {
        if (how & 2) addResidual(c, to);
        else if (how) addFlat(c[0], to);
    };
    const Block* const blocks = row(y);
    uint8_t* outY = lightRow(16 * y);
    uint8_t* outU = chromaRow(u_.get(), 8 * y);
    uint8_t* outV = chromaRow(v_.get(), 8 * y);
    for (int x = 0; x < across_; ++x, outY += 16, outU += 8, outV += 8) {
        const Block& b = blocks[x];
        Above* const above = &above_[static_cast<std::size_t>(x)];
        if (x) {
            for (int k = -1; k < 16; ++k) light[k * kRow - 1] = light[k * kRow + 15];
            for (int k = -1; k < 8; ++k) { cu[k * kRow - 1] = cu[k * kRow + 7]; cv[k * kRow - 1] = cv[k * kRow + 7]; }
        }
        if (y) {
            std::memcpy(light - kRow, above->y, 16);
            std::memcpy(cu - kRow, above->u, 8);
            std::memcpy(cv - kRow, above->v, 8);
        }
        if (b.small) {
            uint8_t* const beyond = light - kRow + 16;
            if (y) {
                if (x == across_ - 1) std::memset(beyond, above->y[15], 4);
                else std::memcpy(beyond, above[1].y, 4);
            }
            for (int k = 4; k < 16; k += 4) std::memcpy(beyond + k * kRow, beyond, 4);
            for (int k = 0; k < 16; ++k) {
                uint8_t* const to = light + (k >> 2) * 4 * kRow + (k & 3) * 4;
                guess4(static_cast<Guess>(b.guess[static_cast<std::size_t>(k)]), to);
                add(b.light >> (30 - 2 * k) & 3, b.coefficients + 16 * k, to);
            }
        } else {
            guessBlock(static_cast<Guess>(b.guess[0]), 16, x, y, light);
            if (b.light)
                for (int k = 0; k < 16; ++k) add(b.light >> (30 - 2 * k) & 3, b.coefficients + 16 * k, light + (k >> 2) * 4 * kRow + (k & 3) * 4);
        }
        guessBlock(static_cast<Guess>(b.chromaGuess), 8, x, y, cu);
        guessBlock(static_cast<Guess>(b.chromaGuess), 8, x, y, cv);
        if (b.chroma)
            for (int k = 0; k < 8; ++k) add(b.chroma >> (14 - 2 * k) & 3, b.coefficients + 256 + 16 * k, (k < 4 ? cu : cv) + (k >> 1 & 1) * 4 * kRow + (k & 1) * 4);
        std::memcpy(above->y, light + 15 * kRow, 16);
        std::memcpy(above->u, cu + 7 * kRow, 8);
        std::memcpy(above->v, cv + 7 * kRow, 8);
        for (int k = 0; k < 16; ++k) std::memcpy(outY + static_cast<std::size_t>(k) * strideY_, light + k * kRow, 16);
        for (int k = 0; k < 8; ++k) {
            std::memcpy(outU + static_cast<std::size_t>(k) * strideC_, cu + k * kRow, 8);
            std::memcpy(outV + static_cast<std::size_t>(k) * strideC_, cv + k * kRow, 8);
        }
    }
}

void Picture::smoothRow(int y) {
    if (smoothing_ == None) return;
    const Block* const blocks = row(y);
    const std::ptrdiff_t sy = static_cast<std::ptrdiff_t>(strideY_), sc = static_cast<std::ptrdiff_t>(strideC_);
    uint8_t *l = lightRow(16 * y), *u = chromaRow(u_.get(), 8 * y), *v = chromaRow(v_.get(), 8 * y);
    // The rows above are elsewhere when the ring has come round.
    uint8_t *upL = y ? lightRow(16 * y - 4) : l, *upU = y ? chromaRow(u_.get(), 8 * y - 4) : u, *upV = y ? chromaRow(v_.get(), 8 * y - 4) : v;
    for (int x = 0; x < across_; ++x, l += 16, u += 8, v += 8, upL += 16, upU += 8, upV += 8) {
        const Block& b = blocks[x];
        const Smooth s = smooth_[b.segment][b.small];
        if (!s.edge) continue;
        Smooth block = s;
        block.edge += 4;
        if (smoothing_ == Simple) {
            if (x) smoothSimplyAcross(l, sy, block.edge);
            if (b.inner) for (int k = 4; k < 16; k += 4) smoothSimplyAcross(l + k, sy, s.edge);
            if (y) smoothSimplyDown(upL, l, sy, block.edge);
            if (b.inner) for (int k = 4; k < 16; k += 4) smoothSimplyDown(l + (k - 4) * sy, l + k * sy, sy, s.edge);
            continue;
        }
        if (x) {
            smoothAcross(l, nullptr, sy, block, true);
            smoothAcross(u, v, sc, block, true);
        }
        if (b.inner) {
            for (int k = 4; k < 16; k += 4) smoothAcross(l + k, nullptr, sy, s, false);
            smoothAcross(u + 4, v + 4, sc, s, false);
        }
        if (y) {
            smoothDown(upL, l, nullptr, nullptr, sy, block, true);
            smoothDown(upU, u, upV, v, sc, block, true);
        }
        if (b.inner) {
            for (int k = 4; k < 16; k += 4) smoothDown(l + (k - 4) * sy, l + k * sy, nullptr, nullptr, sy, s, false);
            smoothDown(u, u + 4 * sc, v, v + 4 * sc, sc, s, false);
        }
    }
}

/// Of the rows no edge below will change any more.
void Picture::colours(int y) {
    const int from = y ? 16 * y - 8 : 0, to = y == down_ - 1 ? height_ : 16 * y + 8, chroma = (height_ + 1) / 2;
    const auto at = [&](int k) { return ChromaRow{chromaRow(u_.get(), k), chromaRow(v_.get(), k)}; };
    for (int k = from; k < to; ++k) {
        const int near = k >> 1, next = std::clamp(k & 1 ? near + 1 : near - 1, 0, chroma - 1);
        colourRow(lightRow(k), at(near), at(next), width_, rgba_ + static_cast<std::size_t>(k) * stride_);
    }
}

bool Picture::decode() {
    const std::size_t n = static_cast<std::size_t>(across_);
    strideY_ = 16 * n;
    strideC_ = 8 * n;
    blocks_.resize(n * kRing);
    modesAbove_.assign(4 * n, Mean);
    setAbove_.assign(n, 0);
    firstAbove_.assign(n, 0);
    above_.resize(n);
    y_ = std::make_unique_for_overwrite<uint8_t[]>(strideY_ * kRing * 16);
    u_ = std::make_unique_for_overwrite<uint8_t[]>(strideC_ * kRing * 8);
    v_ = std::make_unique_for_overwrite<uint8_t[]>(strideC_ * kRing * 8);

    // Reading, building, finishing: each behind the one before it.
    constexpr int kStages = 3;
    std::array<Progress, kStages> to;
    const auto work = [&](int stage, int y) {
        if (stage == 1) return build(y);
        smoothRow(y);
        colours(y);
    };
    std::vector<std::thread> others;
    if (down_ > 2 && across_ * down_ >= 256 && threads_for(kStages) == kStages) {
        others.reserve(kStages - 1);
        try {
            for (int stage = 1; stage < kStages; ++stage)
                others.emplace_back([&, stage] {
                    const std::size_t s = static_cast<std::size_t>(stage);
                    for (int y = 0; y < down_ && to[s - 1].wait(y + 1); ++y) { work(stage, y); to[s].reach(y + 1); }
                });
        } catch (const std::system_error&) {
            for (Progress& p : to) p.give_up();
            for (std::thread& t : others) t.join();
            others.clear();
        }
    }
    bool ok = true;
    for (int y = 0; y < down_ && ok; ++y) {
        // The last row coloured is looked at again under the next one.
        if (!others.empty() && y > kRing - 2) to[kStages - 1].wait(y - kRing + 2);
        ok = read(y);
        if (others.empty()) for (int stage = 1; ok && stage < kStages; ++stage) work(stage, y);
        else if (ok) to[0].reach(y + 1);
    }
    if (!ok) for (Progress& p : to) p.give_up();
    for (std::thread& t : others) t.join();
    return ok;
}

} // namespace

bool vp8_info(const uint8_t* d, std::size_t size, std::size_t chunk, int& width, int& height) {
    if (size < 10 || d[3] != 0x9d || d[4] != 0x01 || d[5] != 0x2a) return false;
    const uint32_t v = static_cast<uint32_t>(d[0]) | static_cast<uint32_t>(d[1]) << 8 | static_cast<uint32_t>(d[2]) << 16;
    // A key frame of a known profile, to be shown, its first part inside the chunk.
    if (v & 1 || (v >> 1 & 7) > 3 || !(v >> 4 & 1) || v >> 5 >= chunk) return false;
    width = (d[7] << 8 | d[6]) & 0x3fff;
    height = (d[9] << 8 | d[8]) & 0x3fff;
    return width && height;
}

bool vp8_decode(const uint8_t* data, std::size_t size, uint8_t* rgba, std::size_t stride) {
    Picture p(rgba, stride);
    return p.header(data, size) && p.decode();
}

} // namespace broimage::detail
