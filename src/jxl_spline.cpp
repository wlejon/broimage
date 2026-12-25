// JPEG XL's splines (jxl_frame.h): soft lines through a few points, their
// colour and width changing along them, drawn over a frame.

#include "jxl_frame.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numbers>

namespace broimage::detail::jxl {

namespace {

constexpr char kBad[] = "JPEG XL: a broken spline";
constexpr int64_t kFar = int64_t(1) << 23;  // no point is further out

using Point = std::array<float, 2>;
Point along(const Point& a, const Point& b, float t) { return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t}; }
float apart(const Point& a, const Point& b) { return std::hypot(b[0] - a[0], b[1] - a[1]); }

/// The curve as short straight lines: a centripetal Catmull-Rom, sixteen to each stretch.
std::vector<Point> curve(std::vector<Point> p) {
    if (p.size() < 2) return p;
    p.insert(p.begin(), along(p[1], p[0], 2));
    p.push_back(along(p[p.size() - 2], p.back(), 2));
    std::vector<Point> out;
    for (std::size_t s = 0; s + 3 < p.size(); ++s) {
        const Point* q = &p[s];
        float d[3], t[4] = {0};
        for (std::size_t k = 0; k < 3; ++k) {
            d[k] = std::sqrt(apart(q[k], q[k + 1]));
            t[k + 1] = t[k] + d[k];
        }
        out.push_back(q[1]);
        for (int i = 1; i < 16; ++i) {
            const float at = d[0] + float(i) / 16 * d[1];
            Point a[3], b[2];
            for (std::size_t k = 0; k < 3; ++k) a[k] = along(q[k], q[k + 1], (at - t[k]) / d[k]);
            for (std::size_t k = 0; k < 2; ++k) b[k] = along(a[k], a[k + 1], (at - t[k]) / (d[k] + d[k + 1]));
            out.push_back(along(b[0], b[1], (at - t[1]) / d[1]));
        }
    }
    out.push_back(p[p.size() - 2]);
    return out;
}

struct Dab { Point at; float weight; };

/// Places a pixel apart along it; the last stands for what is left.
std::vector<Dab> evenly(const std::vector<Point>& p, std::size_t most = std::size_t(1) << 24) {
    std::vector<Dab> out{{p[0], 1}};
    Point at = p[0];
    float gone = 0;
    for (std::size_t next = 0; next < p.size();) {
        const float to = apart(at, p[next]);
        need(out.size() < most, kBad);
        if (gone + to >= 1) {
            at = along(at, p[next], (1 - gone) / to);
            out.push_back({at, 1});
            gone = 0;
        } else {
            gone += to;
            at = p[next++];
        }
    }
    out.push_back({at, gone});
    return out;
}

/// A cosine series of 32 at `t` of 0 to 1.
float series(const std::array<float, 32>& c, float t) {
    float sum = 0;
    for (std::size_t i = 0; i < 32; ++i)
        if (c[i] != 0) sum += c[i] * std::cos(float(i) * std::numbers::pi_v<float> / 32 * (31 * t + 0.5f));
    return sum * std::numbers::sqrt2_v<float>;
}

} // namespace

Splines read_splines(Bits& b, uint32_t w, uint32_t h) {
    const Code code = read_code(b, 6);
    Numbers numbers(code, b);
    const uint32_t most = uint32_t(std::min<uint64_t>(1u << 20, 1024 + uint64_t(w) * h / 2));
    const uint32_t count = numbers.read(2);
    need(count < std::min(most, 1u << 16), kBad);
    Splines out;
    out.all.resize(std::size_t(count) + 1);
    std::vector<std::array<int64_t, 2>> start(out.all.size());
    for (std::size_t i = 0; i < start.size(); ++i) {
        for (std::size_t k = 0; k < 2; ++k) {
            const uint32_t v = numbers.read(1);
            start[i][k] = i ? start[i - 1][k] + unpack_signed(v) : int64_t(v);
            need(std::abs(start[i][k]) < kFar, kBad);
        }
        b.check();
    }
    out.adjust = unpack_signed(numbers.read(0));
    uint64_t points = 0;
    for (std::size_t i = 0; i < out.all.size(); ++i) {
        Spline& s = out.all[i];
        std::array<int64_t, 2> at = start[i], step{};
        s.points.push_back({float(at[0]), float(at[1])});
        const uint32_t more = numbers.read(3);
        points += more;
        need(points <= most, kBad);
        for (uint32_t n = 0; n < more; ++n) {
            const std::array<int64_t, 2> before = at;
            for (std::size_t k = 0; k < 2; ++k) {
                step[k] += unpack_signed(numbers.read(4));
                at[k] += step[k];
                need(std::abs(step[k]) < kFar * 2 && std::abs(at[k]) < kFar, kBad);
            }
            need(at != before, kBad);
            s.points.push_back({float(at[0]), float(at[1])});
            if (!(n & 255)) b.check();
        }
        for (auto& c : s.series) for (int32_t& v : c) v = unpack_signed(numbers.read(5));
        b.check();
    }
    numbers.finish();
    return out;
}

void draw_splines(Planes& px, const Splines& splines, float base_x, float base_b) {
    static constexpr float kWeight[4] = {0.0042f, 0.075f, 0.07f, 0.3333f};
    const float quant = splines.adjust >= 0 ? 1 / (1 + float(splines.adjust) / 8) : 1 - float(splines.adjust) / 8;
    const int64_t w = px[0].w, h = px[0].h;
    double length = 0;
    int64_t work = (int64_t(1) << 26) + 64 * w * h;  // pixels that may be touched in all
    for (const Spline& s : splines.all) {
        // How long the lines between its points are bounds how long it is, near enough.
        for (std::size_t i = 1; i < s.points.size(); ++i) length += apart(s.points[i - 1], s.points[i]);
        need(length < double(1 << 22) + 4.0 * double(w) * double(h), kBad);
        std::array<std::array<float, 32>, 4> c;
        for (std::size_t k = 0; k < 4; ++k)
            for (std::size_t i = 0; i < 32; ++i) c[k][i] = float(s.series[k][i]) * (i ? 1 : std::numbers::sqrt2_v<float> / 2) * kWeight[k] * quant;
        for (std::size_t i = 0; i < 32; ++i) {
            c[0][i] += base_x * c[1][i];
            c[2][i] += base_b * c[1][i];
        }
        const std::vector<Dab> dabs = evenly(curve(s.points));
        const float all = float(dabs.size() - 2) + dabs.back().weight;
        if (!(all > 0)) continue;
        for (std::size_t i = 0; i < dabs.size(); ++i) {
            const Dab& d = dabs[i];
            const float t = std::min(1.f, float(i) / all), sigma = series(c[3], t);
            if (!std::isfinite(sigma) || !std::isfinite(1 / sigma)) continue;
            float colour[3], strongest = 0.01f;
            for (std::size_t k = 0; k < 3; ++k) {
                colour[k] = series(c[k], t);
                strongest = std::max(strongest, std::fabs(colour[k] * d.weight));
            }
            const float reach = std::sqrt(-2 * sigma * sigma * (std::log(0.1f) * 3 - std::log(strongest)));
            if (!std::isfinite(reach) || !std::isfinite(d.at[0]) || !std::isfinite(d.at[1])) continue;
            const auto place = [](float v) { return int64_t(std::llround(std::clamp(v, -2e9f, 2e9f))); };
            const auto first = [&](float v) { return std::max<int64_t>(0, place(v - reach)); };
            const auto last = [&](float v, int64_t n) { return std::min<int64_t>(n - 1, place(v + reach)); };
            const int64_t x0 = first(d.at[0]), x1 = last(d.at[0], w), y0 = first(d.at[1]), y1 = last(d.at[1], h);
            if (x0 > x1 || y0 > y1) continue;
            work -= (x1 - x0 + 1) * (y1 - y0 + 1);
            need(work >= 0, "JPEG XL: splines that take too long to draw");
            for (int64_t y = y0; y <= y1; ++y)
                for (int64_t x = x0; x <= x1; ++x) {
                    constexpr float kHalf = 0.353553391f;
                    const float far = std::hypot(float(x) - d.at[0], float(y) - d.at[1]) / 2;
                    const float edge = std::erf((far + kHalf) / sigma) - std::erf((far - kHalf) / sigma);
                    const float k = sigma / 4 * d.weight * edge * edge;
                    for (std::size_t p = 0; p < 3; ++p) px[p].row(uint32_t(y))[x] += colour[p] * k;
                }
        }
    }
}

} // namespace broimage::detail::jxl
