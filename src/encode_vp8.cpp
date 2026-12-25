// WebP's lossy form, written: a VP8 key frame (RFC 6386). Each block's way of
// being guessed is the one whose faults and bits together are least, and is
// built as the decoder will build it, by the same functions. The odds the
// coefficients are coded with are made for the picture.

#include "broimage/webp.h"

#include "encode_webp.h"
#include "parallel.h"
#include "webp_vp8_pixels.h"
#include "webp_vp8_tables.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace broimage {
namespace detail {
namespace {

using namespace vp8;

using Odds = std::array<std::array<std::array<std::array<uint8_t, 11>, 3>, 8>, 4>;

constexpr std::array<uint8_t, 16> kPlace{0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15};
constexpr std::array<uint8_t, 16> kBand{0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7};

/// Bits that saying `value` takes where 0 comes `odds` times in 256.
float price(int odds, bool value) {
    static const auto table = [] {
        std::array<float, 257> t{};
        for (std::size_t i = 1; i < 257; ++i) t[i] = float(-std::log2(double(i) / 256));
        t[0] = 16;
        return t;
    }();
    return table[std::size_t(value ? 256 - odds : odds)];
}

// ---- Bits -------------------------------------------------------------------

class Writer {
public:
    void bit(int odds, bool value) {
        const uint32_t split = 1 + (((range_ - 1) * uint32_t(odds)) >> 8);
        if (value) {
            low_ += split;
            range_ -= split;
        } else {
            range_ = split;
        }
        while (range_ < 128) {
            range_ <<= 1;
            shift();
        }
    }
    void number(uint32_t v, int bits) { while (bits--) bit(128, v >> bits & 1); }
    std::vector<uint8_t> finish() {
        for (int i = 0; i < 32; ++i) shift();
        return std::move(out_);
    }

private:
    std::vector<uint8_t> out_;
    uint32_t low_ = 0, range_ = 255;
    int left_ = 24;  // shifts till a byte is whole

    void shift() {
        if (low_ >> 31) {  // carried into what is out already
            std::size_t i = out_.size();
            while (i && out_[i - 1] == 255) out_[--i] = 0;
            if (i) ++out_[i - 1];
        }
        low_ <<= 1;
        if (--left_) return;
        out_.push_back(uint8_t(low_ >> 24));
        low_ &= 0xFFFFFF;
        left_ = 8;
    }
};

// What the same steps are walked for: their price, how often each comes, or the file.
struct Price {
    const Odds& odds;
    float bits = 0;
    void bit(std::size_t kind, std::size_t band, std::size_t context, std::size_t p, bool v) { bits += price(odds[kind][band][context][p], v); }
    void fixed(int o, bool v) { bits += price(o, v); }
};
struct Tally {
    std::vector<std::array<uint32_t, 2>> n = std::vector<std::array<uint32_t, 2>>(4 * 8 * 3 * 11);
    void bit(std::size_t kind, std::size_t band, std::size_t context, std::size_t p, bool v) { ++n[((kind * 8 + band) * 3 + context) * 11 + p][v]; }
    void fixed(int, bool) {}
};
struct Send {
    Writer& out;
    const Odds& odds;
    void bit(std::size_t kind, std::size_t band, std::size_t context, std::size_t p, bool v) { out.bit(odds[kind][band][context][p], v); }
    void fixed(int o, bool v) { out.bit(o, v); }
};

/// Sixteen numbers in the zigzag's order, from `from` on. Whether there was one that is not 0.
template <class Sink>
bool walk(Sink& to, std::size_t kind, std::size_t context, std::size_t from, const int16_t* v) {
    static constexpr uint8_t kLong[4][12]{{173, 148, 140, 0}, {176, 155, 140, 135, 0}, {180, 157, 141, 134, 130, 0}, {254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129, 0}};
    std::size_t end = 16;
    while (end > from && !v[end - 1]) --end;
    std::size_t n = from;
    const auto bit = [&](std::size_t p, bool value) { to.bit(kind, kBand[n], context, p, value); };
    bit(0, end > from);
    if (end == from) return false;
    for (;;) {
        for (; !v[n]; context = 0) {
            bit(1, false);
            ++n;
        }
        bit(1, true);
        const int size = std::abs(int(v[n]));
        bit(2, size > 1);
        if (size > 1) {
            bit(3, size > 4);
            if (size <= 4) {
                bit(4, size > 2);
                if (size > 2) bit(5, size == 4);
            } else {
                bit(6, size > 10);
                if (size <= 10) {
                    bit(7, size > 6);
                    if (size <= 6) {
                        to.fixed(159, size == 6);
                    } else {
                        to.fixed(165, size > 8);
                        to.fixed(145, (size - 7) & 1);
                    }
                } else {
                    const std::size_t which = size < 19 ? 0 : size < 35 ? 1 : size < 67 ? 2 : 3;
                    bit(8, which > 1);
                    bit(9 + (which >> 1), which & 1);
                    const int more = size - 3 - (8 << which);
                    int bits = int(std::strlen(reinterpret_cast<const char*>(kLong[which])));
                    for (const uint8_t* p = kLong[which]; *p; ++p) to.fixed(*p, more >> --bits & 1);
                }
            }
        }
        to.fixed(128, v[n] < 0);
        context = size > 1 ? 2 : 1;
        if (++n == 16) return true;
        bit(0, n < end);
        if (n == end) return true;
    }
}

template <class Sink>
void walk_mode(Sink& to, const uint8_t* o, int mode) {
    const auto say = [&](int which, bool v) { to.fixed(o[which], v); return v; };
    if (!say(0, mode != Mean) || !say(1, mode != Gradient) || !say(2, mode != Vertical)) return;
    if (!say(3, mode != Horizontal && mode != DownRight && mode != VerticalRight)) {
        if (say(4, mode != Horizontal)) say(5, mode == VerticalRight);
    } else if (say(6, mode != DownLeft) && say(7, mode != VerticalLeft)) {
        say(8, mode == HorizontalUp);
    }
}
template <class Sink>
void walk_block_mode(Sink& to, int mode) {
    const bool other = mode == Gradient || mode == Horizontal;
    to.fixed(145, true);
    to.fixed(156, other);
    if (other) to.fixed(128, mode == Gradient);
    else to.fixed(163, mode == Vertical);
}
template <class Sink>
void walk_chroma_mode(Sink& to, int mode) {
    to.fixed(142, mode != Mean);
    if (mode == Mean) return;
    to.fixed(114, mode != Vertical);
    if (mode != Vertical) to.fixed(183, mode == Gradient);
}

// ---- Transforms -------------------------------------------------------------

/// Of what is left of `from` after `guess`, rows kRow apart.
void forward(const uint8_t* from, const uint8_t* guess, int16_t* out) {
    int t[16];
    for (int y = 0; y < 4; ++y, from += kRow, guess += kRow) {
        const int d0 = from[0] - guess[0], d1 = from[1] - guess[1], d2 = from[2] - guess[2], d3 = from[3] - guess[3];
        const int a0 = d0 + d3, a1 = d1 + d2, a2 = d1 - d2, a3 = d0 - d3;
        t[4 * y] = (a0 + a1) * 8;
        t[4 * y + 1] = (a2 * 2217 + a3 * 5352 + 1812) >> 9;
        t[4 * y + 2] = (a0 - a1) * 8;
        t[4 * y + 3] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }
    for (int x = 0; x < 4; ++x) {
        const int a0 = t[x] + t[12 + x], a1 = t[4 + x] + t[8 + x], a2 = t[4 + x] - t[8 + x], a3 = t[x] - t[12 + x];
        out[x] = int16_t((a0 + a1 + 7) >> 4);
        out[4 + x] = int16_t(((a2 * 2217 + a3 * 5352 + 12000) >> 16) + (a3 != 0));
        out[8 + x] = int16_t((a0 - a1 + 7) >> 4);
        out[12 + x] = int16_t((a3 * 2217 - a2 * 5352 + 51000) >> 16);
    }
}
/// Of the sixteen firsts.
void forward_firsts(const int16_t* in, int16_t* out) {
    int t[16];
    for (int y = 0; y < 4; ++y, in += 4) {
        const int a0 = in[0] + in[2], a1 = in[1] + in[3], a2 = in[1] - in[3], a3 = in[0] - in[2];
        t[4 * y] = a0 + a1;
        t[4 * y + 1] = a3 + a2;
        t[4 * y + 2] = a3 - a2;
        t[4 * y + 3] = a0 - a1;
    }
    for (int x = 0; x < 4; ++x) {
        const int a0 = t[x] + t[8 + x], a1 = t[4 + x] + t[12 + x], a2 = t[4 + x] - t[12 + x], a3 = t[x] - t[8 + x];
        out[x] = int16_t((a0 + a1) >> 1);
        out[4 + x] = int16_t((a3 + a2) >> 1);
        out[8 + x] = int16_t((a3 - a2) >> 1);
        out[12 + x] = int16_t((a0 - a1) >> 1);
    }
}

struct Step { int first, rest; };

/// `c` becomes what the decoder will have; `levels` what is sent for it.
void quantise(int16_t* c, std::size_t from, Step step, int16_t* levels) {
    if (from) levels[0] = 0;
    for (std::size_t n = from; n < 16; ++n) {
        int16_t& v = c[kPlace[n]];
        const int by = n ? step.rest : step.first, size = std::min((std::abs(int(v)) + by * (n ? 110 : 118) / 256) / by, 2047);
        levels[n] = int16_t(v < 0 ? -size : size);
        v = int16_t(std::clamp(levels[n] * by, -32768, 32767));
    }
}

uint32_t apart(const uint8_t* a, const uint8_t* b, int side) {
    uint32_t sum = 0;
    for (int y = 0; y < side; ++y, a += kRow, b += kRow)
        for (int x = 0; x < side; ++x) sum += uint32_t((a[x] - b[x]) * (a[x] - b[x]));
    return sum;
}
void copy(const uint8_t* from, uint8_t* to, int side) {
    for (int y = 0; y < side; ++y, from += kRow, to += kRow) std::memcpy(to, from, std::size_t(side));
}

// ---- The picture ------------------------------------------------------------

using Levels = std::array<std::array<int16_t, 16>, 16>;

struct Block {
    bool small = false, skip = false;
    std::array<uint8_t, 16> guess{};
    uint8_t chroma = 0;
    std::array<int16_t, 16> firsts{};
    Levels light{};
    std::array<std::array<int16_t, 16>, 8> colour{};
};

/// Whether the 4x4s above and beside had anything: light 0 to 3, u 4 and 5, v 6 and 7, firsts 8.
using Edge = std::array<uint8_t, 9>;

/// A block's coefficients, the edges brought up to date.
template <class Sink>
void walk_block(Sink& to, const Block& b, Edge& above, Edge& left) {
    if (!b.small) above[8] = left[8] = walk(to, 1, std::size_t(above[8] + left[8]), 0, b.firsts.data());
    const std::size_t kind = b.small ? 3 : 0, from = b.small ? 0 : 1;
    for (std::size_t k = 0; k < 16; ++k) {
        uint8_t &a = above[k & 3], &l = left[k >> 2];
        a = l = walk(to, kind, std::size_t(a + l), from, b.light[k].data());
    }
    for (std::size_t k = 0; k < 8; ++k) {
        const std::size_t plane = k < 4 ? 4 : 6;
        uint8_t &a = above[plane + (k & 1)], &l = left[plane + (k >> 1 & 1)];
        a = l = walk(to, 2, std::size_t(a + l), 0, b.colour[k].data());
    }
}
void pass_by(const Block& b, Edge& above, Edge& left) {
    for (std::size_t i = 0; i < (b.small ? 8u : 9u); ++i) above[i] = left[i] = 0;
}

struct Planes {
    std::size_t w = 0, h = 0;  // of the light, in whole blocks
    std::vector<uint8_t> y, u, v;
};

Planes planes_of(const uint8_t* px, std::size_t w, std::size_t h, std::size_t channels, std::size_t line) {
    Planes p;
    p.w = (w + 15) & ~std::size_t(15);
    p.h = (h + 15) & ~std::size_t(15);
    p.y.resize(p.w * p.h);
    p.u.resize(p.w * p.h / 4);
    p.v.resize(p.w * p.h / 4);
    const auto at = [&](std::size_t x, std::size_t y) { return px + std::min(y, h - 1) * line + std::min(x, w - 1) * channels; };
    const std::size_t g = channels > 1 ? 1 : 0, b = channels > 1 ? 2 : 0;
    for (std::size_t y = 0; y < p.h; ++y)
        for (std::size_t x = 0; x < p.w; ++x) {
            const uint8_t* q = at(x, y);
            p.y[y * p.w + x] = uint8_t((16839 * q[0] + 33059 * q[g] + 6420 * q[b] + (16 << 16) + 32768) >> 16);
        }
    for (std::size_t y = 0; y < p.h / 2; ++y)
        for (std::size_t x = 0; x < p.w / 2; ++x) {
            int red = 0, green = 0, blue = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                const uint8_t* q = at(2 * x + (k & 1), 2 * y + (k >> 1));
                red += q[0];
                green += q[g];
                blue += q[b];
            }
            p.u[y * p.w / 2 + x] = uint8_t(std::clamp((-9719 * red - 19081 * green + 28800 * blue + (128 << 18) + (1 << 17)) >> 18, 0, 255));
            p.v[y * p.w / 2 + x] = uint8_t(std::clamp((28800 * red - 24116 * green - 4684 * blue + (128 << 18) + (1 << 17)) >> 18, 0, 255));
        }
    return p;
}

class Picture {
public:
    Picture(Planes planes, int index) : planes_(std::move(planes)), across_(planes_.w / 16), down_(planes_.h / 16), index_(index) {
        const std::size_t q = std::size_t(index);
        firsts_ = {kDcSteps[q] * 2, std::max(kAcSteps[q] * 155 / 100, 8)};
        light_ = {kDcSteps[q], kAcSteps[q]};
        colour_ = {kDcSteps[std::min<std::size_t>(q, 117)], kAcSteps[q]};
        bit_ = 0.03f * float(light_.rest * light_.rest);
        for (std::size_t t = 0; t < 4; ++t) for (std::size_t b = 0; b < 8; ++b) for (std::size_t c = 0; c < 3; ++c) for (std::size_t p = 0; p < 11; ++p) usual_[t][b][c][p] = kOdds[t][b][c][p];
        blocks_.resize(across_ * down_);
    }

    std::vector<uint8_t> encode(int width, int height) {
        choose();
        return write(width, height);
    }

private:
    struct Above { uint8_t y[16], u[8], v[8]; };

    Planes planes_;
    std::size_t across_, down_;
    int index_;
    Step firsts_{}, light_{}, colour_{};
    float bit_ = 0;  // what a bit is worth in squares of a pixel's fault
    Odds usual_{};
    std::vector<Block> blocks_;

    /// The light guessed whole. Built in place; its faults and bits.
    float whole(Guess how, const uint8_t* want, uint8_t* light, bool x, bool y, const Edge& above, const Edge& left, Block& b) const {
        guessBlock(how, 16, x, y, light);
        int16_t c[256], firsts[16], sent[16];
        for (int k = 0; k < 16; ++k) {
            const int at = (k >> 2) * 4 * kRow + (k & 3) * 4;
            forward(want + at, light + at, c + 16 * k);
            firsts[k] = c[16 * k];
            quantise(c + 16 * k, 1, light_, b.light[std::size_t(k)].data());
        }
        forward_firsts(firsts, sent);
        quantise(sent, 0, firsts_, b.firsts.data());
        spreadFirst(sent, c);
        for (int k = 0; k < 16; ++k) addResidual(c + 16 * k, light + (k >> 2) * 4 * kRow + (k & 3) * 4);
        Price bits{usual_};
        walk_block_mode(bits, how);
        walk(bits, 1, std::size_t(above[8] + left[8]), 0, b.firsts.data());
        Edge a = above, l = left;
        for (std::size_t k = 0; k < 16; ++k) a[k & 3] = l[k >> 2] = walk(bits, 0, std::size_t(a[k & 3] + l[k >> 2]), 1, b.light[k].data());
        return float(apart(want, light, 16)) + bit_ * bits.bits;
    }

    /// Guessed by 4x4s, each the best of its ten; or left off once it is worse than `most`.
    float small(float most, const uint8_t* want, uint8_t* light, const uint8_t* modes_above, const uint8_t* modes_left, const Edge& above, const Edge& left, Block& b) const {
        std::array<uint8_t, 4> up, side;
        std::copy_n(modes_above, 4, up.begin());
        std::copy_n(modes_left, 4, side.begin());
        Edge a = above, l = left;
        float all = bit_ * price(145, false);
        for (std::size_t k = 0; k < 16 && all < most; ++k) {
            const std::size_t at = (k >> 2) * 4 * std::size_t(kRow) + (k & 3) * 4;
            uint8_t* const to = light + at;
            const uint8_t* const odds = kModeOdds[up[k & 3]][side[k >> 2]];
            float least = std::numeric_limits<float>::max();
            uint8_t built[4 * kRow]{};
            for (int how = 0; how < 10; ++how) {
                int16_t c[16];
                std::array<int16_t, 16> levels{};
                guess4(Guess(how), to);
                forward(want + at, to, c);
                quantise(c, 0, light_, levels.data());
                addResidual(c, to);
                Price bits{usual_};
                walk_mode(bits, odds, how);
                walk(bits, 3, std::size_t(a[k & 3] + l[k >> 2]), 0, levels.data());
                const float cost = float(apart(want + at, to, 4)) + bit_ * bits.bits;
                if (cost >= least) continue;
                least = cost;
                b.guess[k] = uint8_t(how);
                b.light[k] = levels;
                copy(to, built, 4);
            }
            copy(built, to, 4);
            up[k & 3] = side[k >> 2] = b.guess[k];
            a[k & 3] = l[k >> 2] = std::any_of(b.light[k].begin(), b.light[k].end(), [](int16_t v) { return v != 0; });
            all += least;
        }
        return all;
    }

    float chroma(Guess how, const uint8_t* const want[2], uint8_t* const to[2], bool x, bool y, const Edge& above, const Edge& left, Block& b) const {
        Price bits{usual_};
        walk_chroma_mode(bits, how);
        float faults = 0;
        for (std::size_t plane = 0; plane < 2; ++plane) {
            guessBlock(how, 8, x, y, to[plane]);
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t at = (k >> 1) * 4 * std::size_t(kRow) + (k & 1) * 4;
                int16_t c[16];
                forward(want[plane] + at, to[plane] + at, c);
                quantise(c, 0, colour_, b.colour[plane * 4 + k].data());
                addResidual(c, to[plane] + at);
            }
            Edge a = above, l = left;
            for (std::size_t k = 0; k < 4; ++k) {
                uint8_t &up = a[4 + plane * 2 + (k & 1)], &side = l[4 + plane * 2 + (k >> 1)];
                up = side = walk(bits, 2, std::size_t(up + side), 0, b.colour[plane * 4 + k].data());
            }
            faults += float(apart(want[plane], to[plane], 8));
        }
        return faults + bit_ * bits.bits;
    }

    /// What the rows hand down. One may follow another as long as it stays two blocks behind.
    struct Front {
        std::vector<Above> over;
        std::vector<Edge> above;
        std::vector<uint8_t> modes;
        std::vector<Progress> done;  // the blocks of each row
        std::atomic<std::size_t> next{0};
        Front(std::size_t across, std::size_t down) : over(across), above(across), modes(across * 4, Mean), done(down) {}
    };

    void choose() {
        Front front(across_, down_);
        on_threads(threads_for(down_), [&](std::size_t) { rows(front); });
    }

    /// Row after row, as long as there are any not begun.
    void rows(Front& front) {
        std::vector<Above>& over = front.over;
        std::vector<Edge>& above = front.above;
        std::vector<uint8_t>& modes = front.modes;
        // One block's pixels with those around it, as the decoder has them, and what they should be.
        uint8_t room[kRow * 17 + 32 + 2 * (kRow * 9)], best[16 * kRow], wanted[32 * kRow];
        uint8_t* const light = room + kRow + 8;
        uint8_t* const cu = light + 16 * kRow + kRow;
        uint8_t* const cv = cu + 8 * kRow + kRow;
        for (std::size_t y; (y = front.next.fetch_add(1)) < down_;) {
            const auto border = [&](uint8_t* p, int side, int beyond) {
                for (int k = 0; k < side; ++k) p[k * kRow - 1] = 129;
                if (y) p[-kRow - 1] = 129;
                else std::memset(p - kRow - 1, 127, std::size_t(side + beyond + 1));
            };
            border(light, 16, 4);
            border(cu, 8, 0);
            border(cv, 8, 0);
            Edge left{};
            std::array<uint8_t, 4> modes_left{Mean, Mean, Mean, Mean};
            for (std::size_t x = 0; x < across_; ++x) {
                if (y) front.done[y - 1].wait(int(std::min(x + 2, across_)));
                Above& up = over[x];
                if (x) {
                    for (int k = -1; k < 16; ++k) light[k * kRow - 1] = light[k * kRow + 15];
                    for (int k = -1; k < 8; ++k) {
                        cu[k * kRow - 1] = cu[k * kRow + 7];
                        cv[k * kRow - 1] = cv[k * kRow + 7];
                    }
                }
                uint8_t* const beyond = light - kRow + 16;
                if (y) {
                    std::memcpy(light - kRow, up.y, 16);
                    std::memcpy(cu - kRow, up.u, 8);
                    std::memcpy(cv - kRow, up.v, 8);
                    if (x == across_ - 1) std::memset(beyond, up.y[15], 4);
                    else std::memcpy(beyond, over[x + 1].y, 4);
                }
                for (int k = 4; k < 16; k += 4) std::memcpy(beyond + k * kRow, beyond, 4);

                uint8_t *const want = wanted, *const want_u = wanted + 16 * kRow, *const want_v = want_u + 16;
                for (std::size_t k = 0; k < 16; ++k) std::memcpy(want + k * std::size_t(kRow), &planes_.y[(y * 16 + k) * planes_.w + x * 16], 16);
                for (std::size_t k = 0; k < 8; ++k) {
                    std::memcpy(want_u + k * std::size_t(kRow), &planes_.u[(y * 8 + k) * planes_.w / 2 + x * 8], 8);
                    std::memcpy(want_v + k * std::size_t(kRow), &planes_.v[(y * 8 + k) * planes_.w / 2 + x * 8], 8);
                }

                Block& out = blocks_[y * across_ + x];
                Block b;
                float least = std::numeric_limits<float>::max();
                for (int how = 0; how < 4; ++how) {
                    const float cost = whole(Guess(how), want, light, x > 0, y > 0, above[x], left, b);
                    if (cost >= least) continue;
                    least = cost;
                    b.guess[0] = uint8_t(how);
                    out = b;
                    copy(light, best, 16);
                }
                b.small = true;
                b.firsts = {};
                if (small(least, want, light, &modes[x * 4], modes_left.data(), above[x], left, b) < least) {
                    out = b;
                    for (std::size_t k = 0; k < 4; ++k) {
                        modes[x * 4 + k] = b.guess[12 + k];
                        modes_left[k] = b.guess[k * 4 + 3];
                    }
                } else {
                    copy(best, light, 16);
                    std::fill_n(modes.begin() + std::ptrdiff_t(x * 4), 4, out.guess[0]);
                    modes_left.fill(out.guess[0]);
                }

                const uint8_t* const wants[2]{want_u, want_v};
                uint8_t* const to[2]{cu, cv};
                least = std::numeric_limits<float>::max();
                for (int how = 0; how < 4; ++how) {
                    const float cost = chroma(Guess(how), wants, to, x > 0, y > 0, above[x], left, b);
                    if (cost >= least) continue;
                    least = cost;
                    out.chroma = uint8_t(how);
                    out.colour = b.colour;
                }
                chroma(Guess(out.chroma), wants, to, x > 0, y > 0, above[x], left, b);  // built once more, as it stays

                const auto none = [](const auto& all) {
                    for (const auto& one : all) for (const int16_t v : one) if (v) return false;
                    return true;
                };
                out.skip = none(out.light) && none(out.colour) && std::all_of(out.firsts.begin(), out.firsts.end(), [](int16_t v) { return !v; });
                if (out.skip) {
                    pass_by(out, above[x], left);
                } else {
                    Price unheard{usual_};
                    walk_block(unheard, out, above[x], left);
                }
                std::memcpy(up.y, light + 15 * kRow, 16);
                std::memcpy(up.u, cu + 7 * kRow, 8);
                std::memcpy(up.v, cv + 7 * kRow, 8);
                front.done[y].reach(int(x) + 1);
            }
        }
    }

    template <class Sink>
    void walk_all(Sink& to) const {
        std::vector<Edge> above(across_);
        for (std::size_t y = 0; y < down_; ++y) {
            Edge left{};
            for (std::size_t x = 0; x < across_; ++x) {
                const Block& b = blocks_[y * across_ + x];
                if (b.skip) pass_by(b, above[x], left);
                else walk_block(to, b, above[x], left);
            }
        }
    }

    std::vector<uint8_t> write(int width, int height) const {
        Tally seen;
        walk_all(seen);
        Writer head;
        head.number(0, 2);  // the usual colours, brought into range by the decoder
        head.number(0, 1);  // no segments
        head.number(0, 1);  // edges smoothed the long way
        head.number(uint32_t(std::min(63, index_ * 3 / 8)), 6);
        head.number(0, 3);
        head.number(0, 1);
        head.number(0, 2);  // coefficients in one part
        head.number(uint32_t(index_), 7);
        head.number(0, 5);
        head.number(0, 1);
        Odds odds = usual_;
        for (std::size_t t = 0, i = 0; t < 4; ++t)
            for (std::size_t b = 0; b < 8; ++b)
                for (std::size_t c = 0; c < 3; ++c)
                    for (std::size_t p = 0; p < 11; ++p, ++i) {
                        const uint32_t zeros = seen.n[i][0], ones = seen.n[i][1];
                        uint8_t& o = odds[t][b][c][p];
                        const int change = kOddsChange[t][b][c][p];
                        const int own = zeros + ones ? std::clamp(int((uint64_t(zeros) * 256 + (zeros + ones) / 2) / (zeros + ones)), 1, 255) : o;
                        const auto cost = [&](int with) { return float(zeros) * price(with, false) + float(ones) * price(with, true); };
                        const bool pays = own != o && cost(own) + 8 + price(change, true) < cost(o) + price(change, false);
                        head.bit(change, pays);
                        if (!pays) continue;
                        head.number(uint32_t(own), 8);
                        o = uint8_t(own);
                    }
        const std::size_t skipped = std::size_t(std::count_if(blocks_.begin(), blocks_.end(), [](const Block& b) { return b.skip; }));
        const int skip_odds = std::clamp(int((blocks_.size() - skipped) * 256 / blocks_.size()), 1, 255);
        head.number(1, 1);
        head.number(uint32_t(skip_odds), 8);

        std::vector<uint8_t> modes(across_ * 4, Mean);
        Send to{head, usual_};
        for (std::size_t y = 0; y < down_; ++y) {
            std::array<uint8_t, 4> left{Mean, Mean, Mean, Mean};
            for (std::size_t x = 0; x < across_; ++x) {
                const Block& b = blocks_[y * across_ + x];
                head.bit(skip_odds, b.skip);
                if (b.small) {
                    to.fixed(145, false);
                    for (std::size_t k = 0; k < 16; ++k) {
                        uint8_t &a = modes[x * 4 + (k & 3)], &l = left[k >> 2];
                        walk_mode(to, kModeOdds[a][l], b.guess[k]);
                        a = l = b.guess[k];
                    }
                } else {
                    walk_block_mode(to, b.guess[0]);
                    std::fill_n(modes.begin() + std::ptrdiff_t(x * 4), 4, b.guess[0]);
                    left.fill(b.guess[0]);
                }
                walk_chroma_mode(to, b.chroma);
            }
        }
        Writer body;
        Send numbers{body, odds};
        walk_all(numbers);

        const std::vector<uint8_t> first = head.finish(), second = body.finish();
        if (first.size() >= 1u << 19) return {};  // more than its size can be told in
        const uint32_t tag = 1u << 4 | uint32_t(first.size()) << 5;  // a key frame, shown
        std::vector<uint8_t> out{uint8_t(tag), uint8_t(tag >> 8), uint8_t(tag >> 16), 0x9d, 0x01, 0x2a,
                                 uint8_t(width), uint8_t(width >> 8), uint8_t(height), uint8_t(height >> 8)};
        out.insert(out.end(), first.begin(), first.end());
        out.insert(out.end(), second.begin(), second.end());
        return out;
    }
};

} // namespace
} // namespace detail

bool encode_webp_lossy_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int quality, int stride) {
    out.clear();
    if (!pixels || width < 1 || height < 1 || width > 16383 || height > 16383 || (channels != 1 && channels != 3 && channels != 4)) return false;
    const std::size_t w = std::size_t(width), h = std::size_t(height), n = std::size_t(channels), line = stride > 0 ? std::size_t(stride) : w * n;
    if (line < w * n) return false;
    const double q = std::clamp(quality, 0, 100) / 100.0, c = q < 0.75 ? q * 2 / 3 : 2 * q - 1;
    detail::Picture picture(detail::planes_of(pixels, w, h, n, line), std::clamp(int(127 * (1 - std::cbrt(c)) + 0.5), 0, 127));
    const std::vector<uint8_t> body = picture.encode(width, height);
    if (body.empty()) return false;

    std::vector<uint8_t> alpha;
    if (channels == 4) {
        std::vector<uint32_t> plane(w * h);
        bool clear = false;
        for (std::size_t y = 0; y < h; ++y)
            for (std::size_t x = 0; x < w; ++x) {
                const uint8_t a = pixels[y * line + x * 4 + 3];
                clear = clear || a != 255;
                plane[y * w + x] = 0xff000000u | uint32_t(a) << 8;
            }
        if (clear) {
            alpha = detail::vp8l_encoded(std::move(plane), width, height);
            alpha.erase(alpha.begin(), alpha.begin() + 4);  // of its five bytes of head, one stays:
            alpha[0] = 1;                                   // as VP8L, unfiltered
        }
    }
    const auto le = [&](uint32_t v, int bytes) { for (int i = 0; i < bytes; ++i) out.push_back(uint8_t(v >> (8 * i))); };
    const auto chunk = [&](const char* kind, const std::vector<uint8_t>& v) {
        out.insert(out.end(), kind, kind + 4);
        le(uint32_t(v.size()), 4);
        out.insert(out.end(), v.begin(), v.end());
        if (v.size() & 1) out.push_back(0);
    };
    out.insert(out.end(), {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P'});
    if (!alpha.empty()) {
        chunk("VP8X", {0x10, 0, 0, 0, uint8_t(width - 1), uint8_t((width - 1) >> 8), 0, uint8_t(height - 1), uint8_t((height - 1) >> 8), 0});
        chunk("ALPH", alpha);
    }
    chunk("VP8 ", body);
    const uint32_t size = uint32_t(out.size() - 8);
    for (std::size_t i = 0; i < 4; ++i) out[4 + i] = uint8_t(size >> (8 * i));
    return true;
}

} // namespace broimage
