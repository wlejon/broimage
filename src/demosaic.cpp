// A Bayer mosaic made a picture (dng.h), a square at a time.

#include "dng.h"

#include "parallel.h"

#include <algorithm>
#include <cmath>

namespace broimage::detail {

namespace {

constexpr std::size_t kMargin = 8, kSide = 256, kInside = kSide - 2 * kMargin;

/// Mirrored at the edges, which keeps odd odd and even even.
std::size_t mirrored(std::ptrdiff_t i, std::size_t n) {
    if (n == 1) return 0;
    const std::ptrdiff_t last = std::ptrdiff_t(n) - 1;
    while (i < 0 || i > last) i = i < 0 ? -i : 2 * last - i;
    return std::size_t(i);
}

struct Square {
    std::vector<float> c, gh, gv, dh, dv, across, r, g, b;
    Square() {
        for (auto* v : {&c, &gh, &gv, &dh, &dv, &across, &r, &g, &b}) v->assign(kSide * kSide, 0.f);
    }
};

} // namespace

void demosaic(const float* mosaic, std::size_t width, std::size_t height, const std::array<uint8_t, 4>& pattern, float* rgba) {
    const std::size_t nx = (width + kInside - 1) / kInside, ny = (height + kInside - 1) / kInside;
    // A row of squares is a piece of work, so its buffers are made once.
    on_threads(ny, [&](std::size_t row) {
        Square s;
        for (std::size_t column = 0; column < nx; ++column) {
            const std::ptrdiff_t x0 = std::ptrdiff_t(column * kInside) - std::ptrdiff_t(kMargin), y0 = std::ptrdiff_t(row * kInside) - std::ptrdiff_t(kMargin);
            // The margin is even, so a place in the square has the colour of its like at the pattern's start.
            static_assert(kMargin % 2 == 0 && kInside % 2 == 0);
            const auto colour = [&](std::size_t x, std::size_t y) { return pattern[(y & 1) * 2 + (x & 1)]; };
            for (std::size_t y = 0; y < kSide; ++y) {
                const float* from = mosaic + mirrored(y0 + std::ptrdiff_t(y), height) * width;
                for (std::size_t x = 0; x < kSide; ++x) s.c[y * kSide + x] = from[mirrored(x0 + std::ptrdiff_t(x), width)];
            }
            const auto each = [&](std::size_t edge, auto work) {
                for (std::size_t y = edge; y < kSide - edge; ++y)
                    for (std::size_t x = edge; x < kSide - edge; ++x) work(x, y, y * kSide + x);
            };
            constexpr std::size_t S = kSide;
            const float* c = s.c.data();

            // Green along the row, and along the column.
            each(2, [&](std::size_t x, std::size_t y, std::size_t i) {
                const bool green = colour(x, y) == 1;
                s.gh[i] = green ? c[i] : (c[i - 1] + c[i + 1]) / 2 + (2 * c[i] - c[i - 2] - c[i + 2]) / 4;
                s.gv[i] = green ? c[i] : (c[i - S] + c[i + S]) / 2 + (2 * c[i] - c[i - 2 * S] - c[i + 2 * S]) / 4;
            });
            // How much the colour difference changes along each.
            std::fill(s.dh.begin(), s.dh.end(), 0.f);
            std::fill(s.dv.begin(), s.dv.end(), 0.f);
            each(4, [&](std::size_t x, std::size_t y, std::size_t i) {
                if (colour(x, y) == 1) return;
                s.dh[i - 2] = std::fabs((c[i - 2] - s.gh[i - 2]) - (c[i] - s.gh[i]));
                s.dh[i] = std::fabs((c[i] - s.gh[i]) - (c[i + 2] - s.gh[i + 2]));
                s.dv[i - 2 * S] = std::fabs((c[i - 2 * S] - s.gv[i - 2 * S]) - (c[i] - s.gv[i]));
                s.dv[i] = std::fabs((c[i] - s.gv[i]) - (c[i + 2 * S] - s.gv[i + 2 * S]));
            });
            each(6, [&](std::size_t x, std::size_t y, std::size_t i) {
                (void)x;
                (void)y;
                const float *h = s.dh.data() + i, *v = s.dv.data() + i;
                const std::ptrdiff_t W = std::ptrdiff_t(S);
                const float along = h[-2 * W] + h[-2 * W - 2] + h[2 * W] + h[2 * W - 2] + h[-W - 1] + h[W - 1] + 3 * (h[0] + h[-2]);
                const float down = v[-2] + v[-2 - 2 * W] + v[2] + v[2 - 2 * W] + v[-1 - W] + v[1 - W] + 3 * (v[0] + v[-2 * W]);
                const float a = along * along, d = down * down;
                s.across[i] = a + d > 0 ? d / (a + d) : 0.5f;  // near 1 where the row runs smooth
                s.g[i] = s.gv[i] + (s.gh[i] - s.gv[i]) * s.across[i];
            });
            // Red and blue where green was seen, by their difference from it.
            each(7, [&](std::size_t x, std::size_t y, std::size_t i) {
                const uint8_t k = colour(x, y);
                if (k != 1) {
                    (k == 0 ? s.r : s.b)[i] = c[i];
                    return;
                }
                const float row_colour = s.g[i] + ((c[i - 1] - s.g[i - 1]) + (c[i + 1] - s.g[i + 1])) / 2;
                const float other = s.g[i] + ((c[i - S] - s.g[i - S]) + (c[i + S] - s.g[i + S])) / 2;
                const bool red_row = colour(x + 1, y) == 0;
                s.r[i] = red_row ? row_colour : other;
                s.b[i] = red_row ? other : row_colour;
            });
            // And each where the other was.
            each(8, [&](std::size_t x, std::size_t y, std::size_t i) {
                const uint8_t k = colour(x, y);
                if (k == 1) return;
                std::vector<float>&have = k == 0 ? s.r : s.b, &want = k == 0 ? s.b : s.r;
                const float h = ((want[i - 1] - have[i - 1]) + (want[i + 1] - have[i + 1])) / 2;
                const float v = ((want[i - S] - have[i - S]) + (want[i + S] - have[i + S])) / 2;
                want[i] = c[i] + v + (h - v) * s.across[i];
            });
            const std::size_t w = std::min(kInside, width - column * kInside), h = std::min(kInside, height - row * kInside);
            for (std::size_t y = 0; y < h; ++y) {
                float* to = rgba + ((row * kInside + y) * width + column * kInside) * 4;
                for (std::size_t x = 0, i = (y + kMargin) * S + kMargin; x < w; ++x, ++i, to += 4) {
                    to[0] = std::max(0.f, s.r[i]);
                    to[1] = std::max(0.f, s.g[i]);
                    to[2] = std::max(0.f, s.b[i]);
                    to[3] = 1;
                }
            }
        }
    });
}

} // namespace broimage::detail
