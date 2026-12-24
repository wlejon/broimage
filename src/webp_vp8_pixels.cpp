// VP8's work on pixels (webp_vp8_pixels.h). Bit for bit what RFC 6386 says,
// and for colours what libwebp does.

#include "webp_vp8_pixels.h"

#include "simd.h"

#include <algorithm>
#include <cstring>

namespace broimage::detail::vp8 {
namespace {

using simd::S16;
using simd::U8;

inline uint8_t mean2(int a, int b) { return static_cast<uint8_t>((a + b + 1) >> 1); }
inline uint8_t mean3(int a, int b, int c) { return static_cast<uint8_t>((a + 2 * b + c + 2) >> 2); }

void gradient(int side, uint8_t* to) {
    const uint8_t* const top = to - kRow;
    const S16 corner = simd::all16(top[-1]);
    if (side == 16) {
        const U8 t = simd::load(top);
        const S16 lo = simd::widenLo(t) - corner, hi = simd::widenHi(t) - corner;
        for (int y = 0; y < 16; ++y, to += kRow) {
            const S16 left = simd::all16(to[-1]);
            simd::store(to, simd::narrow(lo + left, hi + left));
        }
        return;
    }
    const S16 lo = simd::widenLo(side == 8 ? simd::loadHalf(top) : simd::loadQuarter(top)) - corner;
    for (int y = 0; y < side; ++y, to += kRow) {
        const S16 row = lo + simd::all16(to[-1]);
        if (side == 8) simd::storeHalf(to, simd::narrow(row, row));
        else simd::storeQuarter(to, simd::narrow(row, row));
    }
}

} // namespace

void guess4(Guess how, uint8_t* to) {
    const auto at = [&](int x, int y) -> uint8_t& { return to[x + y * kRow]; };
    const uint8_t* const top = to - kRow;
    const int X = top[-1], A = top[0], B = top[1], C = top[2], D = top[3], E = top[4], F = top[5], G = top[6], H = top[7];
    const int I = to[-1], J = to[kRow - 1], K = to[2 * kRow - 1], L = to[3 * kRow - 1];
    switch (how) {
    case Mean: {
        const int m = (A + B + C + D + I + J + K + L + 4) >> 3;
        for (int y = 0; y < 4; ++y) std::memset(to + y * kRow, m, 4);
        break;
    }
    case Gradient: gradient(4, to); break;
    case Vertical: {
        const uint8_t row[4]{mean3(X, A, B), mean3(A, B, C), mean3(B, C, D), mean3(C, D, E)};
        for (int y = 0; y < 4; ++y) std::memcpy(to + y * kRow, row, 4);
        break;
    }
    case Horizontal:
        std::memset(to, mean3(X, I, J), 4);
        std::memset(to + kRow, mean3(I, J, K), 4);
        std::memset(to + 2 * kRow, mean3(J, K, L), 4);
        std::memset(to + 3 * kRow, mean3(K, L, L), 4);
        break;
    case DownRight: {
        const uint8_t d[7]{mean3(J, K, L), mean3(I, J, K), mean3(X, I, J), mean3(A, X, I), mean3(B, A, X), mean3(C, B, A), mean3(D, C, B)};
        for (int y = 0; y < 4; ++y) std::memcpy(to + y * kRow, d + 3 - y, 4);
        break;
    }
    case DownLeft: {
        const uint8_t d[7]{mean3(A, B, C), mean3(B, C, D), mean3(C, D, E), mean3(D, E, F), mean3(E, F, G), mean3(F, G, H), mean3(G, H, H)};
        for (int y = 0; y < 4; ++y) std::memcpy(to + y * kRow, d + y, 4);
        break;
    }
    case VerticalRight:
        at(0, 0) = at(1, 2) = mean2(X, A);
        at(1, 0) = at(2, 2) = mean2(A, B);
        at(2, 0) = at(3, 2) = mean2(B, C);
        at(3, 0) = mean2(C, D);
        at(0, 3) = mean3(K, J, I);
        at(0, 2) = mean3(J, I, X);
        at(0, 1) = at(1, 3) = mean3(I, X, A);
        at(1, 1) = at(2, 3) = mean3(X, A, B);
        at(2, 1) = at(3, 3) = mean3(A, B, C);
        at(3, 1) = mean3(B, C, D);
        break;
    case VerticalLeft:
        at(0, 0) = mean2(A, B);
        at(1, 0) = at(0, 2) = mean2(B, C);
        at(2, 0) = at(1, 2) = mean2(C, D);
        at(3, 0) = at(2, 2) = mean2(D, E);
        at(0, 1) = mean3(A, B, C);
        at(1, 1) = at(0, 3) = mean3(B, C, D);
        at(2, 1) = at(1, 3) = mean3(C, D, E);
        at(3, 1) = at(2, 3) = mean3(D, E, F);
        at(3, 2) = mean3(E, F, G);
        at(3, 3) = mean3(F, G, H);
        break;
    case HorizontalDown:
        at(0, 0) = at(2, 1) = mean2(I, X);
        at(0, 1) = at(2, 2) = mean2(J, I);
        at(0, 2) = at(2, 3) = mean2(K, J);
        at(0, 3) = mean2(L, K);
        at(3, 0) = mean3(A, B, C);
        at(2, 0) = mean3(X, A, B);
        at(1, 0) = at(3, 1) = mean3(I, X, A);
        at(1, 1) = at(3, 2) = mean3(J, I, X);
        at(1, 2) = at(3, 3) = mean3(K, J, I);
        at(1, 3) = mean3(L, K, J);
        break;
    case HorizontalUp:
        at(0, 0) = mean2(I, J);
        at(2, 0) = at(0, 1) = mean2(J, K);
        at(2, 1) = at(0, 2) = mean2(K, L);
        at(1, 0) = mean3(I, J, K);
        at(3, 0) = at(1, 1) = mean3(J, K, L);
        at(3, 1) = at(1, 2) = mean3(K, L, L);
        at(3, 2) = at(2, 2) = at(0, 3) = at(1, 3) = at(2, 3) = at(3, 3) = static_cast<uint8_t>(L);
        break;
    }
}

void guessBlock(Guess how, int side, bool left, bool above, uint8_t* to) {
    const std::size_t n = static_cast<std::size_t>(side);
    if (how == Gradient) { gradient(side, to); return; }
    if (how == Vertical) {
        for (int y = 0; y < side; ++y) std::memcpy(to + y * kRow, to - kRow, n);
        return;
    }
    if (how == Horizontal) {
        for (int y = 0; y < side; ++y) std::memset(to + y * kRow, to[y * kRow - 1], n);
        return;
    }
    int m = 128;
    if (left || above) {
        int sum = 0;
        if (above) for (int i = 0; i < side; ++i) sum += to[i - kRow];
        if (left) for (int i = 0; i < side; ++i) sum += to[i * kRow - 1];
        const int of = left && above ? 2 * side : side;
        m = (sum + of / 2) / of;
    }
    for (int y = 0; y < side; ++y) std::memset(to + y * kRow, m, n);
}

void addResidual(const int16_t* c, uint8_t* to) {
    // Down, then across: the same sums twice, turned over between.
    const S16 less = simd::all16(35468 - 65536), more = simd::all16(20091);
    S16 r[4]{simd::loadHalf(c), simd::loadHalf(c + 4), simd::loadHalf(c + 8), simd::loadHalf(c + 12)};
    const auto pass = [&] {
        const S16 a = r[0] + r[2], b = r[0] - r[2];
        const S16 e = r[1] + simd::mulHi(r[1], less) - (r[3] + simd::mulHi(r[3], more));
        const S16 d = r[1] + simd::mulHi(r[1], more) + r[3] + simd::mulHi(r[3], less);
        const S16 s0 = a + d, s1 = b + e, s2 = b - e, s3 = a - d;
        const S16 lo = simd::zipLo(s0, s1), hi = simd::zipLo(s2, s3);
        const S16 x = simd::zipLo32(lo, hi), y = simd::zipHi32(lo, hi);
        r[0] = x;
        r[1] = simd::zipHi64(x, x);
        r[2] = y;
        r[3] = simd::zipHi64(y, y);
    };
    pass();
    r[0] = r[0] + simd::all16(4);
    pass();
    for (int y = 0; y < 4; ++y, to += kRow) {
        const S16 row = simd::widenLo(simd::loadQuarter(to)) + simd::shr<3>(r[y]);
        simd::storeQuarter(to, simd::narrow(row, row));
    }
}

void addFlat(int dc, uint8_t* to) {
    const S16 d = simd::all16(static_cast<int16_t>((dc + 4) >> 3));
    for (int y = 0; y < 4; ++y, to += kRow) {
        const S16 row = simd::widenLo(simd::loadQuarter(to)) + d;
        simd::storeQuarter(to, simd::narrow(row, row));
    }
}

void spreadFirst(const int16_t* in, int16_t* c) {
    int t[16];
    for (int i = 0; i < 4; ++i) {
        const int a0 = in[i] + in[12 + i], a1 = in[4 + i] + in[8 + i], a2 = in[4 + i] - in[8 + i], a3 = in[i] - in[12 + i];
        t[i] = a0 + a1;
        t[8 + i] = a0 - a1;
        t[4 + i] = a3 + a2;
        t[12 + i] = a3 - a2;
    }
    for (int i = 0; i < 4; ++i, c += 64) {
        const int dc = t[4 * i] + 3, a0 = dc + t[4 * i + 3], a1 = t[4 * i + 1] + t[4 * i + 2], a2 = t[4 * i + 1] - t[4 * i + 2], a3 = dc - t[4 * i + 3];
        c[0] = static_cast<int16_t>((a0 + a1) >> 3);
        c[16] = static_cast<int16_t>((a3 + a2) >> 3);
        c[32] = static_cast<int16_t>((a0 - a1) >> 3);
        c[48] = static_cast<int16_t>((a3 - a2) >> 3);
    }
}

// ---- Edges -----------------------------------------------------------------

namespace {

/// Pixels on both sides of an edge, sixteen along it: v[4] is just after it.
struct Edge { U8 v[8]; };

inline U8 stepAtMost(U8 p1, U8 p0, U8 q0, U8 q1, int most) {
    const U8 d = simd::diff(p0, q0);
    return simd::atMost(simd::addSat(simd::addSat(d, d), simd::shrU8<1>(simd::diff(p1, q1))), simd::all8(static_cast<uint8_t>(most)));
}

/// p0 and q0 moved toward each other by an eighth of `by`; how far q0 went.
inline U8 meet(U8& p0, U8& q0, U8 by) {
    const U8 a = simd::shrS8<3>(simd::addSatS8(by, simd::all8(4))), b = simd::shrS8<3>(simd::addSatS8(by, simd::all8(3)));
    q0 = simd::subSatS8(q0, a);
    p0 = simd::addSatS8(p0, b);
    return a;
}

inline void smoothSimply(U8 p1, U8& p0, U8& q0, U8 q1, int edge) {
    const U8 sign = simd::all8(0x80), use = stepAtMost(p1, p0, q0, q1, edge);
    p0 = p0 ^ sign;
    q0 = q0 ^ sign;
    const U8 d = simd::subSatS8(q0, p0);
    U8 by = simd::subSatS8(p1 ^ sign, q1 ^ sign);
    by = simd::addSatS8(simd::addSatS8(simd::addSatS8(by, d), d), d) & use;
    meet(p0, q0, by);
    p0 = p0 ^ sign;
    q0 = q0 ^ sign;
}

inline void smooth(Edge& e, Smooth s, bool blockEdge) {
    const U8 sign = simd::all8(0x80);
    U8 &p2 = e.v[1], &p1 = e.v[2], &p0 = e.v[3], &q0 = e.v[4], &q1 = e.v[5], &q2 = e.v[6];
    const U8 near = simd::max8(simd::diff(p1, p0), simd::diff(q1, q0));
    const U8 all = simd::max8(near, simd::max8(simd::max8(simd::diff(e.v[0], p2), simd::diff(p2, p1)), simd::max8(simd::diff(e.v[7], q2), simd::diff(q2, q1))));
    const U8 use = stepAtMost(p1, p0, q0, q1, s.edge) & simd::atMost(all, simd::all8(static_cast<uint8_t>(s.inner)));
    if (!simd::any(use)) return;
    const U8 gentle = simd::atMost(near, simd::all8(static_cast<uint8_t>(s.sharp)));
    p2 = p2 ^ sign; p1 = p1 ^ sign; p0 = p0 ^ sign;
    q0 = q0 ^ sign; q1 = q1 ^ sign; q2 = q2 ^ sign;
    const U8 d = simd::subSatS8(q0, p0), outer = simd::subSatS8(p1, q1);
    const auto thrice = [&](U8 from) { return simd::addSatS8(simd::addSatS8(simd::addSatS8(from, d), d), d) & use; };
    if (blockEdge) {
        const U8 by = thrice(outer);
        meet(p0, q0, simd::andNot(by, gentle));
        const U8 soft = by & gentle;
        const S16 nine = simd::all16(9), half = simd::all16(63);
        const S16 lo = simd::widenLoS8(soft) * nine, hi = simd::widenHiS8(soft) * nine;
        S16 l = lo + half, h = hi + half;
        const auto part = [&] {
            const U8 r = simd::narrowS8(simd::shr<7>(l), simd::shr<7>(h));
            l = l + lo;
            h = h + hi;
            return r;
        };
        const U8 a = part(), b = part(), c = part();
        p2 = simd::addSatS8(p2, a); q2 = simd::subSatS8(q2, a);
        p1 = simd::addSatS8(p1, b); q1 = simd::subSatS8(q1, b);
        p0 = simd::addSatS8(p0, c); q0 = simd::subSatS8(q0, c);
    } else {
        const U8 a = meet(p0, q0, thrice(simd::andNot(outer, gentle)));
        const U8 half = simd::shrS8<1>(simd::add8(a, simd::all8(1))) & gentle;
        p1 = simd::addSatS8(p1, half);
        q1 = simd::subSatS8(q1, half);
    }
    p2 = p2 ^ sign; p1 = p1 ^ sign; p0 = p0 ^ sign;
    q0 = q0 ^ sign; q1 = q1 ^ sign; q2 = q2 ^ sign;
}

/// Sixteen rows of eight, stood on their side.
inline Edge turnIn(const uint8_t* a, const uint8_t* b, std::ptrdiff_t stride) {
    U8 half[2][4];
    for (int h = 0; h < 2; ++h) {
        const uint8_t* const p = h ? b : a;
        U8 x[4];
        for (int i = 0; i < 4; ++i) x[i] = simd::zipLo(simd::loadHalf(p + 2 * i * stride), simd::loadHalf(p + (2 * i + 1) * stride));
        const U8 l0 = simd::zipLo16(x[0], x[1]), h0 = simd::zipHi16(x[0], x[1]), l1 = simd::zipLo16(x[2], x[3]), h1 = simd::zipHi16(x[2], x[3]);
        half[h][0] = simd::zipLo32(l0, l1);
        half[h][1] = simd::zipHi32(l0, l1);
        half[h][2] = simd::zipLo32(h0, h1);
        half[h][3] = simd::zipHi32(h0, h1);
    }
    Edge e;
    for (int i = 0; i < 4; ++i) {
        e.v[2 * i] = simd::zipLo64(half[0][i], half[1][i]);
        e.v[2 * i + 1] = simd::zipHi64(half[0][i], half[1][i]);
    }
    return e;
}

inline void turnOut(const Edge& e, uint8_t* a, uint8_t* b, std::ptrdiff_t stride) {
    for (int h = 0; h < 2; ++h) {
        uint8_t* const p = h ? b : a;
        U8 x[4];
        for (int i = 0; i < 4; ++i) x[i] = h ? simd::zipHi(e.v[2 * i], e.v[2 * i + 1]) : simd::zipLo(e.v[2 * i], e.v[2 * i + 1]);
        const U8 l0 = simd::zipLo16(x[0], x[1]), h0 = simd::zipHi16(x[0], x[1]), l1 = simd::zipLo16(x[2], x[3]), h1 = simd::zipHi16(x[2], x[3]);
        const U8 rows[4]{simd::zipLo32(l0, l1), simd::zipHi32(l0, l1), simd::zipLo32(h0, h1), simd::zipHi32(h0, h1)};
        for (int i = 0; i < 4; ++i) {
            simd::storeHalf(p + 2 * i * stride, rows[i]);
            simd::storeHalf(p + (2 * i + 1) * stride, simd::zipHi64(rows[i], rows[i]));
        }
    }
}

} // namespace

void smoothAcross(uint8_t* a, uint8_t* b, std::ptrdiff_t stride, Smooth s, bool blockEdge) {
    if (!b) b = a + 8 * stride;
    Edge e = turnIn(a - 4, b - 4, stride);
    smooth(e, s, blockEdge);
    turnOut(e, a - 4, b - 4, stride);
}

void smoothDown(uint8_t* upA, uint8_t* a, uint8_t* upB, uint8_t* b, std::ptrdiff_t stride, Smooth s, bool blockEdge) {
    Edge e;
    const auto row = [&](uint8_t* up, uint8_t* down, int i) { return i < 4 ? up + i * stride : down + (i - 4) * stride; };
    for (int i = 0; i < 8; ++i) e.v[i] = b ? simd::zipLo64(simd::loadHalf(row(upA, a, i)), simd::loadHalf(row(upB, b, i))) : simd::load(row(upA, a, i));
    smooth(e, s, blockEdge);
    for (int i = 1; i < 7; ++i) {
        if (b) {
            simd::storeHalf(row(upA, a, i), e.v[i]);
            simd::storeHalf(row(upB, b, i), simd::zipHi64(e.v[i], e.v[i]));
        } else {
            simd::store(row(upA, a, i), e.v[i]);
        }
    }
}

void smoothSimplyAcross(uint8_t* a, std::ptrdiff_t stride, int edge) {
    Edge e = turnIn(a - 4, a + 8 * stride - 4, stride);
    smoothSimply(e.v[2], e.v[3], e.v[4], e.v[5], edge);
    turnOut(e, a - 4, a + 8 * stride - 4, stride);
}

void smoothSimplyDown(uint8_t* up, uint8_t* a, std::ptrdiff_t stride, int edge) {
    U8 p0 = simd::load(up + 3 * stride), q0 = simd::load(a);
    smoothSimply(simd::load(up + 2 * stride), p0, q0, simd::load(a + stride), edge);
    simd::store(up + 3 * stride, p0);
    simd::store(a, q0);
}

// ---- Colours ---------------------------------------------------------------

namespace {

/// Eight or sixteen pixels' colours of light and chroma a value to a pixel.
inline void toRgba(U8 y, U8 u, U8 v, uint8_t* to) {
    U8 r, g, b;
    S16 half[3][2];
    for (int h = 0; h < 2; ++h) {
        const auto wide = [&](U8 a) { return simd::shl<8>(h ? simd::widenHi(a) : simd::widenLo(a)); };
        const S16 yy = simd::mulHiU(wide(y), 19077), uu = wide(u), vv = wide(v);
        half[0][h] = simd::shr<6>(yy + simd::mulHiU(vv, 26149) - simd::all16(14234));
        half[1][h] = simd::shr<6>(yy + simd::all16(8708) - simd::mulHiU(uu, 6419) - simd::mulHiU(vv, 13320));
        half[2][h] = simd::shrU<6>(simd::subSatU16(yy + simd::mulHiU(uu, 33050), simd::all16(17685)));
    }
    r = simd::narrow(half[0][0], half[0][1]);
    g = simd::narrow(half[1][0], half[1][1]);
    b = simd::narrow(half[2][0], half[2][1]);
    const U8 a = simd::all8(255);
    const U8 rg = simd::zipLo(r, g), ba = simd::zipLo(b, a), rg2 = simd::zipHi(r, g), ba2 = simd::zipHi(b, a);
    simd::store(to, simd::zipLo16(rg, ba));
    simd::store(to + 16, simd::zipHi16(rg, ba));
    simd::store(to + 32, simd::zipLo16(rg2, ba2));
    simd::store(to + 48, simd::zipHi16(rg2, ba2));
}

/// Chroma for pixels 1 to 16: between samples 0 to 8 of the two rows.
inline U8 between(const uint8_t* near, const uint8_t* next) {
    const S16 n0 = simd::widenLo(simd::loadHalf(near)), n1 = simd::widenLo(simd::loadHalf(near + 1));
    const S16 f0 = simd::widenLo(simd::loadHalf(next)), f1 = simd::widenLo(simd::loadHalf(next + 1));
    const S16 all = n0 + n1 + f0 + f1 + simd::all16(8);
    const S16 a = n1 + f0, b = n0 + f1;
    const S16 first = simd::shr<1>(simd::shr<3>(all + a + a) + n0), second = simd::shr<1>(simd::shr<3>(all + b + b) + n1);
    return simd::narrow(simd::zipLo(first, second), simd::zipHi(first, second));
}

} // namespace

void colourRow(const uint8_t* light, ChromaRow near, ChromaRow next, int width, uint8_t* rgba) {
    const auto alone = [](const uint8_t* n, const uint8_t* f, int i) { return static_cast<uint8_t>((3 * n[i] + f[i] + 2) >> 2); };
    uint8_t y[16]{}, u[16]{}, v[16]{}, out[64];
    // The first pixel, and the last of an even row, have one sample beside them.
    const auto single = [&](int x, int i) {
        y[0] = light[x];
        u[0] = alone(near.u, next.u, i);
        v[0] = alone(near.v, next.v, i);
        toRgba(simd::load(y), simd::load(u), simd::load(v), out);
        std::memcpy(rgba + 4 * x, out, 4);
    };
    single(0, 0);
    int x = 1;
    const int samples = (width + 1) / 2;
    for (; x + 16 <= width && (x >> 1) + 9 <= samples; x += 16) {
        const int i = x >> 1;
        toRgba(simd::load(light + x), between(near.u + i, next.u + i), between(near.v + i, next.v + i), rgba + 4 * x);
    }
    const int last = 2 * (samples - 1);  // the last pixel with a sample after it, or the row's
    while (x <= last) {
        const int i = x >> 1, n = std::min(16, last - x + 1);
        uint8_t c[4][9];
        const uint8_t* const from[4]{near.u, next.u, near.v, next.v};
        for (int k = 0; k < 4; ++k) {
            const int have = std::min(9, samples - i);
            std::memcpy(c[k], from[k] + i, static_cast<std::size_t>(have));
            std::memset(c[k] + have, 0, static_cast<std::size_t>(9 - have));
        }
        std::memcpy(y, light + x, static_cast<std::size_t>(n));
        toRgba(simd::load(y), between(c[0], c[1]), between(c[2], c[3]), out);
        std::memcpy(rgba + 4 * x, out, static_cast<std::size_t>(n) * 4);
        x += n;
    }
    if (x < width) single(x, samples - 1);
}

} // namespace broimage::detail::vp8
