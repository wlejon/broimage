// How much of a difference is to be seen (visible.h).

#include "broimage/visible.h"

#include "parallel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace broimage {

namespace {

using Plane = std::vector<float>;
using Lab = std::array<Plane, 3>;

constexpr std::size_t kSizes = 4;
constexpr float kTone[3] = {0.02f, 0.025f, 0.025f};    // a shift that just shows
constexpr float kDetail[3] = {0.02f, 0.05f, 0.05f};    // and detail that does
constexpr float kHides = 0.6f;                         // how far the reference's own detail hides it
constexpr float kGrain[3] = {0.004f, 0.01f, 0.01f};    // texture gone from a place, or come to it, that shows
constexpr float kGrainPart = 0.25f;                    // and the part of what is there that must change to

Lab lab_of(const uint8_t* px, std::size_t count, int channels, float ground) {
    static const auto light = [] {
        std::array<float, 256> t{};
        for (std::size_t i = 0; i < 256; ++i) {
            const double v = double(i) / 255;
            t[i] = float(v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4));
        }
        return t;
    }();
    Lab out;
    for (Plane& p : out) p.resize(count);
    constexpr std::size_t kRun = 65536;
    const bool colour = channels >= 3, clear = channels == 2 || channels == 4;
    detail::on_threads((count + kRun - 1) / kRun, [&](std::size_t k) {
        for (std::size_t i = k * kRun, end = std::min(count, i + kRun); i < end; ++i) {
            const uint8_t* p = px + i * std::size_t(channels);
            const auto over = [&](int c) {  // blended as browsers do it, in the numbers as they are
                if (!clear) return light[p[c]];
                const float a = float(p[channels - 1]) / 255;
                return light[std::size_t(float(p[c]) * a + ground * (1 - a) + 0.5f)];
            };
            const float r = over(0), g = colour ? over(1) : r, b = colour ? over(2) : r;
            const float l = std::cbrt(0.4122214708f * r + 0.5363325363f * g + 0.0514459929f * b);
            const float m = std::cbrt(0.2119034982f * r + 0.6806995451f * g + 0.1073969566f * b);
            const float s = std::cbrt(0.0883024619f * r + 0.2817188376f * g + 0.6299787005f * b);
            out[0][i] = 0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s;
            out[1][i] = 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s;
            out[2][i] = 0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s;
        }
    });
    return out;
}

/// Five wide, 1 4 6 4 1, each way; edges carried on.
Plane blurred(const Plane& in, std::size_t w, std::size_t h) {
    Plane half(in.size()), out(in.size());
    for (std::size_t y = 0; y < h; ++y) {
        const float* p = &in[y * w];
        float* o = &half[y * w];
        for (std::size_t x = 0; x < w; ++x) {
            const std::size_t a = x > 1 ? x - 2 : 0, b = x ? x - 1 : 0, c = std::min(x + 1, w - 1), d = std::min(x + 2, w - 1);
            o[x] = (p[a] + p[d] + 4 * (p[b] + p[c]) + 6 * p[x]) / 16;
        }
    }
    for (std::size_t y = 0; y < h; ++y) {
        const auto row = [&](std::size_t k) { return &half[k * w]; };
        const float *a = row(y > 1 ? y - 2 : 0), *b = row(y ? y - 1 : 0), *m = row(y), *c = row(std::min(y + 1, h - 1)), *d = row(std::min(y + 2, h - 1));
        float* o = &out[y * w];
        for (std::size_t x = 0; x < w; ++x) o[x] = (a[x] + d[x] + 4 * (b[x] + c[x]) + 6 * m[x]) / 16;
    }
    return out;
}

Plane halved(const Plane& in, std::size_t w, std::size_t h) {
    const std::size_t nw = (w + 1) / 2, nh = (h + 1) / 2;
    Plane out(nw * nh);
    for (std::size_t y = 0; y < nh; ++y)
        for (std::size_t x = 0; x < nw; ++x) {
            const std::size_t x0 = x * 2, y0 = y * 2, x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
            out[y * nw + x] = (in[y0 * w + x0] + in[y0 * w + x1] + in[y1 * w + x0] + in[y1 * w + x1]) / 4;
        }
    return out;
}

/// The reference at one size, one channel.
struct Known {
    Plane is, tone;
    Plane room;   // one over how much detail may differ, squared
    Plane grain;  // how strong the detail is around a place
};

/// How strong the detail around each place is: the root of its mean square.
Plane grain_of(const Plane& is, const Plane& tone, std::size_t w, std::size_t h) {
    Plane out(is.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        const float d = is[i] - tone[i];
        out[i] = d * d;
    }
    out = blurred(out, w, h);
    for (float& v : out) v = std::sqrt(v);
    return out;
}

struct Ground {
    float value = 0;
    std::array<std::array<Known, 3>, kSizes> known;
};

} // namespace

struct VisibleDifference::Parts {
    std::size_t w = 0, h = 0;
    std::vector<Ground> grounds;

    double of(const Ground& g, const uint8_t* px, int channels) const {
        Lab now = lab_of(px, w * h, channels, g.value);
        std::array<double, kSizes> sums{};
        std::array<Plane, 3> shown;
        std::size_t cw = w, ch = h;
        for (std::size_t size = 0; size < kSizes; ++size) {
            detail::on_threads(3, [&](std::size_t c) {
                const Known& k = g.known[size][c];
                const Plane tone = blurred(now[c], cw, ch);
                Plane detail(now[c].size());
                for (std::size_t i = 0; i < detail.size(); ++i) {
                    const float d = (now[c][i] - tone[i]) - (k.is[i] - k.tone[i]);
                    detail[i] = d * d;
                }
                detail = blurred(detail, cw, ch);
                const Plane grain = grain_of(now[c], tone, cw, ch);
                const float by = 1 / (kTone[c] * kTone[c]);
                for (std::size_t i = 0; i < detail.size(); ++i) {
                    const float d = tone[i] - k.tone[i], g0 = k.grain[i], change = grain[i] - g0;
                    detail[i] = detail[i] * k.room[i] + d * d * by +
                                change * change / (kGrain[c] * kGrain[c] + kGrainPart * kGrainPart * g0 * g0);
                }
                shown[c] = std::move(detail);
                now[c] = halved(now[c], cw, ch);
            });
            double sum = 0;
            for (std::size_t i = 0; i < cw * ch; ++i) {
                const double d = double(shown[0][i]) + shown[1][i] + shown[2][i];  // squared as it is
                sum += d * d;
            }
            sums[size] = sum / double(cw * ch);
            cw = (cw + 1) / 2;
            ch = (ch + 1) / 2;
        }
        double all = 0;
        for (const double s : sums) all += s / double(kSizes);
        return std::sqrt(std::sqrt(all));
    }
};

VisibleDifference::VisibleDifference(const uint8_t* px, int width, int height, int channels) : parts_(std::make_unique<Parts>()) {
    Parts& p = *parts_;
    if (!px || width < 1 || height < 1 || channels < 1 || channels > 4) return;
    p.w = std::size_t(width);
    p.h = std::size_t(height);
    bool clear = false;
    if (channels == 2 || channels == 4)
        for (std::size_t i = 0; i < p.w * p.h && !clear; ++i) clear = px[(i + 1) * std::size_t(channels) - 1] != 255;
    p.grounds.resize(clear ? 2 : 1);
    if (clear) p.grounds[1].value = 255;
    for (Ground& g : p.grounds) {
        Lab now = lab_of(px, p.w * p.h, channels, g.value);
        detail::on_threads(3, [&](std::size_t c) {
            std::size_t cw = p.w, ch = p.h;
            for (std::size_t size = 0; size < kSizes; ++size) {
                Known& k = g.known[size][c];
                k.is = std::move(now[c]);
                k.tone = blurred(k.is, cw, ch);
                k.grain = grain_of(k.is, k.tone, cw, ch);
                k.room = k.grain;
                for (float& v : k.room) v = 1 / (kDetail[c] * kDetail[c] + kHides * v * v);
                now[c] = halved(k.is, cw, ch);
                cw = (cw + 1) / 2;
                ch = (ch + 1) / 2;
            }
        });
    }
}

VisibleDifference::~VisibleDifference() = default;
VisibleDifference::VisibleDifference(VisibleDifference&&) noexcept = default;
VisibleDifference& VisibleDifference::operator=(VisibleDifference&&) noexcept = default;

double VisibleDifference::of(const uint8_t* px, int channels) const {
    double most = 0;
    if (!parts_ || !px || channels < 1 || channels > 4) return most;
    for (const Ground& g : parts_->grounds) most = std::max(most, parts_->of(g, px, channels));
    return most;
}

} // namespace broimage
