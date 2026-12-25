// What JPEG XL does to a frame once its numbers are pixels (jxl_frame.h): the
// two filters, upsampling, noise and the colours.

#include "jxl_frame.h"
#include "jxl_tables.h"

#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace broimage::detail::jxl {

namespace {

constexpr uint32_t kBand = 64;  // rows a thread takes at a time

/// Past the edge a picture goes on as in a mirror, its last pixel twice.
int64_t mirrored(int64_t i, int64_t n) {
    while (i < 0 || i >= n) i = i < 0 ? -i - 1 : 2 * n - 1 - i;
    return i;
}

/// `in` with `edge` more pixels around it.
Plane bordered(const Plane& in, uint32_t edge) {
    Plane out(in.w + 2 * edge, in.h + 2 * edge);
    for (uint32_t y = 0; y < out.h; ++y) {
        const float* from = in.row(uint32_t(mirrored(int64_t(y) - edge, in.h)));
        float* to = out.row(y);
        std::memcpy(to + edge, from, in.w * sizeof(float));
        for (uint32_t i = 0; i < edge; ++i) {
            to[i] = from[mirrored(int64_t(i) - edge, in.w)];
            to[edge + in.w + i] = from[mirrored(int64_t(in.w) + i, in.w)];
        }
    }
    return out;
}

template <class Row>
void rows(uint32_t h, Row row) {
    on_threads((std::size_t(h) + kBand - 1) / kBand, [&](std::size_t band) {
        for (uint32_t y = uint32_t(band) * kBand, to = std::min(h, y + kBand); y < to; ++y) row(y);
    });
}

struct Step { int x, y; };

/// One pass of the edge-preserving filter: each pixel with its neighbours,
/// by how alike they are (over a plus of five, or alone).
template <std::size_t N>
void edge_pass(std::array<Plane, 3>& px, const FrameHeader& f, const std::vector<float>& sigma, uint32_t blocks_x,
               const std::array<Step, N>& near, bool plus, float strength) {
    constexpr uint32_t kEdge = 3;
    const std::array<Plane, 3> in{bordered(px[0], kEdge), bordered(px[1], kEdge), bordered(px[2], kEdge)};
    const std::ptrdiff_t stride = in[0].w;
    const std::ptrdiff_t around[5] = {0, -stride, -1, 1, stride};
    const int over = plus ? 5 : 1;
    std::array<std::ptrdiff_t, N> step;
    for (std::size_t i = 0; i < N; ++i) step[i] = near[i].y * stride + near[i].x;
    rows(px[0].h, [&](uint32_t y) {
        for (uint32_t x = 0; x < px[0].w; ++x) {
            const float s = sigma.empty() ? -1.1715728752538099f / f.epf_modular : sigma[std::size_t(y / 8) * blocks_x + x / 8];
            if (s < -3.905242917512697f) continue;  // so sharp a place is left as it is
            const bool rim = x % 8 == 0 || x % 8 == 7 || y % 8 == 0 || y % 8 == 7;
            const float k = s * strength * (rim ? f.epf_border : 1);
            const float* p[3];
            float sum[3], total = 1;
            for (std::size_t c = 0; c < 3; ++c) {
                p[c] = in[c].row(y + kEdge) + x + kEdge;
                sum[c] = *p[c];
            }
            for (const std::ptrdiff_t to : step) {
                float apart = 0;
                for (std::size_t c = 0; c < 3; ++c) {
                    float d = 0;
                    for (int i = 0; i < over; ++i) d += std::fabs(p[c][around[i]] - p[c][around[i] + to]);
                    apart += d * f.epf_scale[c];
                }
                const float w = 1 + apart * k;
                if (w <= 0) continue;
                total += w;
                for (std::size_t c = 0; c < 3; ++c) sum[c] += w * p[c][to];
            }
            for (std::size_t c = 0; c < 3; ++c) px[c].row(y)[x] = sum[c] / total;
        }
    });
}

/// xorshift128+, eight side by side.
class Random {
public:
    Random(uint64_t a, uint64_t b) {
        uint64_t s = a + 0x9E3779B97F4A7C15ull, t = b + 0x9E3779B97F4A7C15ull;
        for (std::size_t i = 0; i < 8; ++i) {
            s_[i] = s = mixed(s);
            t_[i] = t = mixed(t);
        }
    }
    /// Sixteen numbers of 1 to 2.
    void next(float* out) {
        for (std::size_t i = 0; i < 8; ++i) {
            uint64_t s = s_[i];
            const uint64_t t = t_[i], v = s + t;
            s_[i] = t;
            s ^= s << 23;
            t_[i] = s ^ t ^ (s >> 18) ^ (t >> 5);
            const uint32_t half[2] = {uint32_t(v), uint32_t(v >> 32)};
            for (std::size_t k = 0; k < 2; ++k) out[i * 2 + k] = std::bit_cast<float>(half[k] >> 9 | 0x3F800000u);
        }
    }

private:
    static uint64_t mixed(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    std::array<uint64_t, 8> s_, t_;
};

} // namespace

void gaborish(std::array<Plane, 3>& px, const FrameHeader& f) {
    for (std::size_t c = 0; c < 3; ++c) {
        const Plane in = bordered(px[c], 1);
        const std::ptrdiff_t w = in.w;
        const float centre = 1 / (1 + 4 * (f.gab[c][0] + f.gab[c][1])), side = f.gab[c][0] * centre, corner = f.gab[c][1] * centre;
        rows(px[c].h, [&](uint32_t y) {
            const float* p = in.row(y + 1) + 1;
            float* out = px[c].row(y);
            for (std::ptrdiff_t x = 0; x < w - 2; ++x)
                out[x] = p[x] * centre + (p[x - 1] + p[x + 1] + p[x - w] + p[x + w]) * side +
                         (p[x - w - 1] + p[x - w + 1] + p[x + w - 1] + p[x + w + 1]) * corner;
        });
    }
}

void edge_filter(std::array<Plane, 3>& px, const FrameHeader& f, const std::vector<float>& sigma, uint32_t blocks_x) {
    static constexpr std::array<Step, 12> kWide{{{0, -2}, {-1, -1}, {0, -1}, {1, -1}, {-2, 0}, {-1, 0}, {1, 0}, {2, 0}, {-1, 1}, {0, 1}, {1, 1}, {0, 2}}};
    static constexpr std::array<Step, 4> kNear{{{0, -1}, {-1, 0}, {1, 0}, {0, 1}}};
    constexpr float k = 1.65f;
    if (f.epf >= 3) edge_pass(px, f, sigma, blocks_x, kWide, true, k * f.epf_first);
    if (f.epf >= 1) edge_pass(px, f, sigma, blocks_x, kNear, true, k);
    if (f.epf >= 2) edge_pass(px, f, sigma, blocks_x, kNear, false, k * f.epf_last);
}

Plane widen(const Plane& in, int hs, int vs, uint32_t w, uint32_t h) {
    Plane out(w, h);
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            // Three quarters of the pixel it lies in, a quarter of the next nearest.
            const int64_t cx = x >> hs, cy = y >> vs;
            const int64_t nx = hs ? mirrored(cx + (x & 1 ? 1 : -1), in.w) : cx, ny = vs ? mirrored(cy + (y & 1 ? 1 : -1), in.h) : cy;
            const float *a = in.row(uint32_t(cy)), *b = in.row(uint32_t(ny));
            out.row(y)[x] = (a[cx] * 0.75f + a[nx] * 0.25f) * 0.75f + (b[cx] * 0.75f + b[nx] * 0.25f) * 0.25f;
        }
    return out;
}

Plane upsample(const Plane& in, uint32_t factor, uint32_t w, uint32_t h, const ImageHeader& image) {
    if (factor == 1) {
        if (in.w == w && in.h == h) return in;
        Plane out(w, h);
        for (uint32_t y = 0; y < std::min(h, in.h); ++y) std::memcpy(out.row(y), in.row(y), std::min(w, in.w) * sizeof(float));
        return out;
    }
    const std::vector<float>& own = factor == 2 ? image.up2 : factor == 4 ? image.up4 : image.up8;
    const float* table = !own.empty() ? own.data() : factor == 2 ? kUp2 : factor == 4 ? kUp4 : kUp8;
    // [place in the pixel, down then across][25 pixels around it]
    std::vector<std::array<float, 25>> kernel(std::size_t(factor) * factor);
    const uint32_t half = factor / 2, side = half * 5;
    for (uint32_t oy = 0; oy < factor; ++oy)
        for (uint32_t ox = 0; ox < factor; ++ox)
            for (uint32_t i = 0; i < 25; ++i) {
                const uint32_t a = oy < half ? oy * 5 + i / 5 : (factor - 1 - oy) * 5 + 4 - i / 5;
                const uint32_t b = ox < half ? ox * 5 + i % 5 : (factor - 1 - ox) * 5 + 4 - i % 5;
                const uint32_t lo = std::min(a, b), hi = std::max(a, b);
                kernel[oy * factor + ox][i] = table[side * lo - lo * (lo + 1) / 2 + hi];
            }
    const Plane edged = bordered(in, 2);
    Plane out(w, h);
    rows(std::min(h, in.h * factor), [&](uint32_t y) {
        for (uint32_t x = 0; x < std::min(w, in.w * factor); ++x) {
            const auto& k = kernel[y % factor * factor + x % factor];
            float sum = 0, least = std::numeric_limits<float>::max(), most = -least;
            for (uint32_t i = 0; i < 25; ++i) {
                const float v = edged.row(y / factor + i / 5)[x / factor + i % 5];
                sum += v * k[i];
                least = std::min(least, v);
                most = std::max(most, v);
            }
            out.row(y)[x] = std::clamp(sum, least, most);
        }
    });
    return out;
}

void add_noise(Planes& px, const Work& work, const Kept& kept) {
    const uint32_t w = px[0].w, h = px[0].h, side = work.l.group;
    std::array<Plane, 3> raw{Plane(w, h), Plane(w, h), Plane(w, h)};
    for (uint32_t y0 = 0; y0 < h; y0 += side)
        for (uint32_t x0 = 0; x0 < w; x0 += side) {
            Random random(uint64_t(kept.shown) << 32 | kept.unshown, uint64_t(x0) << 32 | y0);
            for (auto& p : raw)
                for (uint32_t y = y0; y < std::min(h, y0 + side); ++y)
                    for (uint32_t x = x0, to = std::min(w, x0 + side); x < to; x += 16) {
                        float v[16];
                        random.next(v);
                        std::memcpy(p.row(y) + x, v, std::min<uint32_t>(16, to - x) * sizeof(float));
                    }
        }
    const std::array<Plane, 3> edged{bordered(raw[0], 2), bordered(raw[1], 2), bordered(raw[2], 2)};
    const auto strength = [&](float v) {
        const float at = std::max(0.f, v * 6);
        const std::size_t i = std::min<std::size_t>(6, std::size_t(std::min(at, 7.f)));
        const float part = std::min(1.f, at - float(i));
        return std::clamp(work.noise[i] + (work.noise[i + 1] - work.noise[i]) * part, 0.f, 1.f);
    };
    rows(h, [&](uint32_t y) {
        for (uint32_t x = 0; x < w; ++x) {
            float n[3];
            for (std::size_t c = 0; c < 3; ++c) {
                float all = 0;
                for (uint32_t i = 0; i < 25; ++i) all += edged[c].row(y + i / 5)[x + i % 5];
                const float centre = edged[c].row(y + 2)[x + 2];
                n[c] = ((all - centre) * 0.16f - centre * 3.84f) * 0.22f;
            }
            float &X = px[0].row(y)[x], &Y = px[1].row(y)[x], &B = px[2].row(y)[x];
            const float r = strength((Y + X) * 0.5f) * (n[0] / 128 + n[2] * 127 / 128);
            const float g = strength((Y - X) * 0.5f) * (n[1] / 128 + n[2] * 127 / 128);
            X += r - g + work.base_x * (r + g);
            Y += r + g;
            B += work.base_b * (r + g);
        }
    });
}

float srgb_encode(float v) {
    const float a = std::fabs(v);
    return std::copysign(a <= 0.0031308f ? a * 12.92f : 1.055f * std::pow(a, 1 / 2.4f) - 0.055f, v);
}

float srgb_decode(float v) {
    const float a = std::fabs(v);
    return std::copysign(a <= 0.04045f ? a / 12.92f : std::pow((a + 0.055f) / 1.055f, 2.4f), v);
}

void make_colours(Planes& px, const ImageHeader& image, const FrameHeader& f) {
    if (!image.xyb && !f.ycbcr) return;
    float root[3];
    for (std::size_t c = 0; c < 3; ++c) root[c] = std::cbrt(image.opsin_bias[c]);
    const auto& m = image.opsin;
    rows(px[0].h, [&](uint32_t y) {
        float *a = px[0].row(y), *b = px[1].row(y), *c = px[2].row(y);
        for (uint32_t x = 0; x < px[0].w; ++x) {
            if (image.xyb) {
                float mix[3] = {b[x] + a[x], b[x] - a[x], c[x]};
                for (std::size_t i = 0; i < 3; ++i) {
                    const float v = mix[i] - root[i];
                    mix[i] = v * v * v + image.opsin_bias[i];
                }
                a[x] = srgb_encode(m[0] * mix[0] + m[1] * mix[1] + m[2] * mix[2]);
                b[x] = srgb_encode(m[3] * mix[0] + m[4] * mix[1] + m[5] * mix[2]);
                c[x] = srgb_encode(m[6] * mix[0] + m[7] * mix[1] + m[8] * mix[2]);
            } else {
                const float cb = a[x], cr = c[x], luma = b[x] + 128 / 255.f;
                a[x] = luma + 1.402f * cr;
                b[x] = luma - 0.114f * 1.772f / 0.587f * cb - 0.299f * 1.402f / 0.587f * cr;
                c[x] = luma + 1.772f * cb;
            }
        }
    });
}

} // namespace broimage::detail::jxl
