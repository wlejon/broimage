// Colours from a profile, or from numbered primaries, to a wanted space (icc.h).

#include "icc.h"

#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace broimage::detail {

namespace {

using M3 = std::array<double, 9>;
using V3 = std::array<double, 3>;

constexpr V3 kD50{0.9642, 1.0, 0.8249};

uint32_t be16(const uint8_t* p) { return uint32_t(p[0]) << 8 | p[1]; }
uint32_t be32(const uint8_t* p) { return be16(p) << 16 | be16(p + 2); }
double fixed(const uint8_t* p) { return double(int32_t(be32(p))) / 65536; }

V3 times(const M3& m, const V3& v) {
    return {m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]};
}
M3 times(const M3& a, const M3& b) {
    M3 o{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t k = 0; k < 3; ++k) o[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return o;
}
/// All zeros where there is none.
M3 inverse(const M3& m) {
    const double a = m[4] * m[8] - m[5] * m[7], b = m[5] * m[6] - m[3] * m[8], c = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * a + m[1] * b + m[2] * c;
    if (!(std::fabs(det) > 1e-12)) return {};
    const double k = 1 / det;
    return {a * k, (m[2] * m[7] - m[1] * m[8]) * k, (m[1] * m[5] - m[2] * m[4]) * k,
            b * k, (m[0] * m[8] - m[2] * m[6]) * k, (m[2] * m[3] - m[0] * m[5]) * k,
            c * k, (m[1] * m[6] - m[0] * m[7]) * k, (m[0] * m[4] - m[1] * m[3]) * k};
}

/// XYZ under a white to XYZ under D50 (Bradford).
M3 adapted(const V3& white) {
    constexpr M3 kCones{0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296};
    const V3 from = times(kCones, white), to = times(kCones, kD50);
    M3 scale{};
    for (std::size_t i = 0; i < 3; ++i) scale[i * 4] = std::fabs(from[i]) > 1e-9 ? to[i] / from[i] : 1;
    return times(inverse(kCones), times(scale, kCones));
}

/// Linear light of these primaries to XYZ, its white moved to D50.
M3 to_d50(const std::array<double, 8>& xy) {
    const auto xyz = [](double x, double y) { return y > 1e-9 ? V3{x / y, 1, (1 - x - y) / y} : V3{0, 0, 0}; };
    const V3 r = xyz(xy[0], xy[1]), g = xyz(xy[2], xy[3]), b = xyz(xy[4], xy[5]), w = xyz(xy[6], xy[7]);
    M3 m{r[0], g[0], b[0], r[1], g[1], b[1], r[2], g[2], b[2]};
    const V3 s = times(inverse(m), w);
    for (std::size_t i = 0; i < 9; ++i) m[i] *= s[i % 3];
    return times(adapted(w), m);
}

constexpr std::array<double, 8> k709{0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290};
constexpr std::array<double, 8> kP3{0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.3290};
constexpr std::array<double, 8> k2020{0.708, 0.292, 0.17, 0.797, 0.131, 0.046, 0.3127, 0.3290};

const std::array<double, 8>& primaries_of(ColorSpace s) {
    return s == ColorSpace::DisplayP3 ? kP3 : s == ColorSpace::Rec2020 ? k2020 : k709;
}

/// The curve a space's 8 and 16 bit numbers are under. Below nothing it is mirrored.
double encoded(double v, bool rec2020) {
    const double a = std::fabs(v);
    const double e = rec2020 ? (a < 0.018053968510807 ? 4.5 * a : 1.09929682680944 * std::pow(a, 0.45) - 0.09929682680944)
                             : (a <= 0.0031308 ? 12.92 * a : 1.055 * std::pow(a, 1 / 2.4) - 0.055);
    return std::copysign(e, v);
}
double decoded(double v, bool rec2020) {
    const double a = std::fabs(v);
    const double l = rec2020 ? (a < 0.081242858298635 ? a / 4.5 : std::pow((a + 0.09929682680944) / 1.09929682680944, 1 / 0.45))
                             : (a <= 0.04045 ? a / 12.92 : std::pow((a + 0.055) / 1.055, 2.4));
    return std::copysign(l, v);
}

/// The same from a table, cut off at 0 and 1.
class Encoder {
public:
    explicit Encoder(bool rec2020) {
        for (std::size_t i = 0; i < table_.size(); ++i) table_[i] = float(encoded(double(i) / kSteps, rec2020));
    }
    float operator()(float v) const {
        if (!(v > 0)) return 0;
        if (v >= 1) return 1;
        const float at = v * kSteps;
        const std::size_t i = std::size_t(at);
        return table_[i] + (table_[i + 1] - table_[i]) * (at - float(i));
    }

private:
    static constexpr int kSteps = 16384;
    std::array<float, kSteps + 2> table_;
};
const Encoder& encoder(bool rec2020) {
    static const Encoder srgb(false), wide(true);
    return rec2020 ? wide : srgb;
}

template <class T> constexpr float kMost = std::is_same_v<T, uint8_t> ? 255.f : 65535.f;

} // namespace

std::array<double, 9> between_primaries(const std::array<double, 8>& from, ColorSpace to) {
    return times(inverse(to_d50(primaries_of(to))), to_d50(from));
}

Matrix3 product(const Matrix3& a, const Matrix3& b) { return times(a, b); }
Matrix3 inverted(const Matrix3& m) { return inverse(m); }
Matrix3 adapted_to_d50(double x, double y) { return adapted({x / y, 1, (1 - x - y) / y}); }
Matrix3 from_d50(ColorSpace to) { return inverse(to_d50(primaries_of(to))); }

bool Colour::primaries(int code) {
    switch (code) {
    case 1: xy = k709; return true;
    case 4: xy = {0.67, 0.33, 0.21, 0.71, 0.14, 0.08, 0.310, 0.316}; return true;
    case 5: xy = {0.64, 0.33, 0.29, 0.60, 0.15, 0.06, 0.3127, 0.3290}; return true;
    case 6: case 7: xy = {0.630, 0.340, 0.310, 0.595, 0.155, 0.070, 0.3127, 0.3290}; return true;
    case 8: xy = {0.681, 0.319, 0.243, 0.692, 0.145, 0.049, 0.310, 0.316}; return true;
    case 9: xy = k2020; return true;
    case 11: xy = {0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.314, 0.351}; return true;
    case 12: xy = kP3; return true;
    case 22: xy = {0.630, 0.340, 0.295, 0.605, 0.155, 0.077, 0.3127, 0.3290}; return true;
    default: return false;
    }
}

// ---- Curves and tables ------------------------------------------------------

double ColourTransform::Curve::at(double x) const {
    if (!table.empty()) {
        const double p = std::clamp(x, 0.0, 1.0) * double(table.size() - 1);
        const std::size_t i = std::min(std::size_t(p), table.size() - 1), j = std::min(i + 1, table.size() - 1);
        return table[i] + (table[j] - table[i]) * (p - double(i));
    }
    if (x < d) return c * x + f;
    return std::pow(std::max(0.0, a * x + b), g) + e;
}

bool ColourTransform::read_curve(const uint8_t* d, std::size_t n, Curve& out, std::size_t* took) {
    out = Curve{};
    if (n < 12) return false;
    if (!std::memcmp(d, "curv", 4)) {
        const std::size_t count = be32(d + 8);
        if (count > (n - 12) / 2 || count > 1u << 16) return false;
        if (took) *took = 12 + count * 2;
        if (count == 1) out.g = double(be16(d + 12)) / 256;
        else for (std::size_t i = 0; i < count; ++i) out.table.push_back(float(be16(d + 12 + i * 2)) / 65535);
        return count != 1 || out.g > 0;
    }
    if (std::memcmp(d, "para", 4)) return false;
    const uint32_t kind = be16(d + 8);
    static constexpr std::size_t kCount[5] = {1, 3, 4, 5, 7};
    if (kind > 4 || n < 12 + kCount[kind] * 4) return false;
    if (took) *took = 12 + kCount[kind] * 4;
    double v[7]{};
    for (std::size_t i = 0; i < kCount[kind]; ++i) v[i] = fixed(d + 12 + i * 4);
    out.g = v[0];
    if (!(out.g > 0 && out.g < 100)) return false;
    if (!kind) return true;
    out.a = v[1];
    out.b = v[2];
    if (kind <= 2) {
        if (!(out.a > 0)) return false;
        out.d = -out.b / out.a;
        out.e = out.f = kind == 2 ? v[3] : 0;
    } else {
        out.c = v[3];
        out.d = v[4];
        out.e = v[5];
        out.f = v[6];
    }
    return true;
}

bool ColourTransform::read_table(const uint8_t* d, std::size_t n, int inputs, bool lab, Table& out) {
    out = Table{};
    if (n < 32 || d[8] != inputs || d[9] != 3) return false;
    const std::size_t in = std::size_t(inputs);
    const auto take_grid = [&](const uint8_t* p, std::size_t left, int bytes) {
        std::size_t count = 3;
        for (const uint32_t s : out.side) {
            if (s < 2 || s > 255) return false;
            count *= s;
            if (count > 1u << 24) return false;
        }
        if (count * std::size_t(bytes) > left) return false;
        out.grid.resize(count);
        for (std::size_t i = 0; i < count; ++i) out.grid[i] = bytes == 1 ? float(p[i]) / 255 : float(be16(p + i * 2)) / 65535;
        return true;
    };
    const bool bytes = !std::memcmp(d, "mft1", 4);
    if (bytes || !std::memcmp(d, "mft2", 4)) {
        const int each = bytes ? 1 : 2;
        const std::size_t head = bytes ? 48 : 52;
        if (n < head) return false;
        const std::size_t first = bytes ? 256 : be16(d + 48), last = bytes ? 256 : be16(d + 50);
        if (first < 2 || last < 2 || first > 4096 || last > 4096) return false;
        std::size_t at = head;
        const auto curves = [&](std::size_t many, std::size_t count, std::vector<Curve>& to) {
            if (many * count * std::size_t(each) > n - at) return false;
            to.resize(many);
            for (Curve& c : to)
                for (std::size_t i = 0; i < count; ++i, at += std::size_t(each)) c.table.push_back(bytes ? float(d[at]) / 255 : float(be16(d + at)) / 65535);
            return true;
        };
        if (!curves(in, first, out.first)) return false;
        out.side.assign(in, d[10]);
        if (!take_grid(d + at, n - at, each)) return false;
        at += out.grid.size() * std::size_t(each);
        out.pcs = !lab ? 0 : bytes ? 1 : 2;
        return curves(3, last, out.last);
    }
    if (std::memcmp(d, "mAB ", 4)) return false;
    const auto curves = [&](std::size_t at, std::size_t many, std::vector<Curve>& to) {
        to.resize(many);
        for (Curve& c : to) {
            std::size_t took = 0;
            if (at > n || !read_curve(d + at, n - at, c, &took)) return false;
            at += (took + 3) & ~std::size_t(3);
        }
        return true;
    };
    const std::size_t b = be32(d + 12), matrix = be32(d + 16), m = be32(d + 20), grid = be32(d + 24), a = be32(d + 28);
    if (!b || !curves(b, 3, out.last)) return false;
    if (matrix) {
        if (matrix > n || n - matrix < 48) return false;
        for (std::size_t i = 0; i < 12; ++i) out.matrix[i] = fixed(d + matrix + i * 4);
    }
    if (m && !curves(m, 3, out.middle)) return false;
    if (grid) {
        if (grid > n || n - grid < 20) return false;
        for (std::size_t i = 0; i < in; ++i) out.side.push_back(d[grid + i]);
        const int each = d[grid + 16];
        if ((each != 1 && each != 2) || !take_grid(d + grid + 20, n - grid - 20, each)) return false;
    } else if (inputs != 3) {
        return false;
    }
    if (a && !curves(a, in, out.first)) return false;
    out.pcs = lab ? 1 : 0;
    return true;
}

bool ColourTransform::read_profile(const std::vector<uint8_t>& p) {
    if (p.size() < 132 || std::memcmp(&p[36], "acsp", 4)) return false;
    const uint32_t tags = be32(&p[128]);
    if (tags > 1024 || 132 + std::size_t(tags) * 12 > p.size()) return false;
    const auto find = [&](const char* name, std::size_t& size) -> const uint8_t* {
        for (std::size_t i = 0; i < tags; ++i) {
            const uint8_t* t = &p[132 + i * 12];
            if (std::memcmp(t, name, 4)) continue;
            const std::size_t at = be32(t + 4);
            size = be32(t + 8);
            return at <= p.size() && size <= p.size() - at ? p.data() + at : nullptr;
        }
        return nullptr;
    };
    const bool gray = !std::memcmp(&p[16], "GRAY", 4), cmyk = !std::memcmp(&p[16], "CMYK", 4);
    if (!gray && !cmyk && std::memcmp(&p[16], "RGB ", 4)) return false;
    const bool lab = !std::memcmp(&p[20], "Lab ", 4);
    if (!lab && std::memcmp(&p[20], "XYZ ", 4)) return false;
    inputs_ = gray ? 1 : cmyk ? 4 : 3;
    std::size_t n = 0;
    if (gray) {
        const uint8_t* k = find("kTRC", n);
        if (!k || !read_curve(k, n, curve_[0])) return false;
        curve_[1] = curve_[2] = curve_[0];
        return true;
    }
    for (const char* name : {"A2B0", "A2B1"})
        if (const uint8_t* t = find(name, n); t && read_table(t, n, inputs_, lab, table_)) {
            by_table_ = true;
            return true;
        }
    if (cmyk || lab) return false;
    static constexpr const char* kCurves[3] = {"rTRC", "gTRC", "bTRC"};
    static constexpr const char* kColumns[3] = {"rXYZ", "gXYZ", "bXYZ"};
    for (std::size_t c = 0; c < 3; ++c) {
        const uint8_t* t = find(kCurves[c], n);
        if (!t || !read_curve(t, n, curve_[c])) return false;
        t = find(kColumns[c], n);
        if (!t || n < 20) return false;
        for (std::size_t r = 0; r < 3; ++r) matrix_[r * 3 + c] = fixed(t + 8 + r * 4);
    }
    return true;
}

// ---- From one to the other --------------------------------------------------

std::array<double, 3> ColourTransform::through(const double* in) const {
    double v[4]{};
    const std::size_t n = std::size_t(inputs_);
    for (std::size_t i = 0; i < n; ++i) v[i] = std::clamp(table_.first.empty() ? in[i] : table_.first[i].at(in[i]), 0.0, 1.0);
    V3 o{v[0], v[1], v[2]};
    if (!table_.grid.empty()) {
        std::size_t base[4], step[4], stride = 3;
        double part[4];
        for (std::size_t i = n; i-- > 0;) {
            const double p = v[i] * (table_.side[i] - 1);
            const std::size_t at = std::min<std::size_t>(std::size_t(p), table_.side[i] - 2);
            part[i] = p - double(at);
            base[i] = at * stride;
            step[i] = stride;
            stride *= table_.side[i];
        }
        o = {};
        for (std::size_t corner = 0; corner < std::size_t(1) << n; ++corner) {
            double weight = 1;
            std::size_t at = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const bool far = corner >> i & 1;
                weight *= far ? part[i] : 1 - part[i];
                at += base[i] + (far ? step[i] : 0);
            }
            if (weight > 0) for (std::size_t c = 0; c < 3; ++c) o[c] += weight * table_.grid[at + c];
        }
    }
    if (!table_.middle.empty()) for (std::size_t c = 0; c < 3; ++c) o[c] = table_.middle[c].at(o[c]);
    const auto& m = table_.matrix;
    o = {m[0] * o[0] + m[1] * o[1] + m[2] * o[2] + m[9], m[3] * o[0] + m[4] * o[1] + m[5] * o[2] + m[10], m[6] * o[0] + m[7] * o[1] + m[8] * o[2] + m[11]};
    for (std::size_t c = 0; c < 3; ++c) o[c] = table_.last[c].at(o[c]);
    if (!table_.pcs) {
        for (double& c : o) c *= 65535.0 / 32768;
        return o;
    }
    const bool old = table_.pcs == 2;
    const double l = o[0] * (old ? 100 * 65535.0 / 65280 : 100), a = o[1] * (old ? 65535.0 / 256 : 255) - 128, b = o[2] * (old ? 65535.0 / 256 : 255) - 128;
    const double fy = (l + 16) / 116, f[3] = {fy + a / 500, fy, fy - b / 200};
    for (std::size_t c = 0; c < 3; ++c) o[c] = kD50[c] * (f[c] > 6.0 / 29 ? f[c] * f[c] * f[c] : (f[c] - 16.0 / 116) * 108 / 841);
    return o;
}

std::array<double, 3> ColourTransform::evaluate(const double* in) const {
    if (by_table_) {
        V3 v = through(in);
        for (std::size_t c = 0; c < 3; ++c) v[c] = (v[c] - black_ * kD50[c]) / (1 - black_);
        return times(matrix_, v);
    }
    V3 v;
    for (std::size_t c = 0; c < 3; ++c) {
        const double x = in[inputs_ == 1 ? 0 : c];
        v[c] = x < 0 ? -curve_[c].at(-x) : curve_[c].at(x);
    }
    return inputs_ == 1 ? v : times(matrix_, v);
}

bool ColourTransform::make(const Colour& from, ColorSpace to) {
    *this = ColourTransform{};
    wide_curve_ = to == ColorSpace::Rec2020;
    const M3 out = inverse(to_d50(primaries_of(to)));
    if (!from.icc.empty()) {
        if (!read_profile(from.icc)) return false;
        matrix_ = by_table_ || inputs_ == 1 ? out : times(out, matrix_);
        if (by_table_) {
            // Its darkest colour: all of the inks, or the black alone where that is darker.
            const double none[4] = {}, all[4] = {1, 1, 1, 1}, key[4] = {0, 0, 0, 1};
            black_ = inputs_ == 4 ? std::min(through(all)[1], through(key)[1]) : through(none)[1];
            black_ = std::clamp(black_, 0.0, 0.2);
        }
    } else {
        matrix_ = between_primaries(from.xy, to);
        transfer_ = from.transfer;
        const auto formula = [&](double g, double a, double b, double c, double d) {
            for (Curve& k : curve_) {
                k.g = g;
                k.a = a;
                k.b = b;
                k.c = c;
                k.d = d;
            }
        };
        switch (from.transfer) {
        case 0: formula(from.gamma > 0.01 ? 1 / from.gamma : 1, 1, 0, 0, 0); break;
        case 4: formula(2.2, 1, 0, 0, 0); break;
        case 5: formula(2.8, 1, 0, 0, 0); break;
        case 8: formula(1, 1, 0, 0, 0); break;
        case 17: formula(2.6, 1, 0, 0, 0); break;
        case 16: case 18: {  // light over 203 nits, which is white
            bright_ = true;
            for (Curve& k : curve_) {
                for (int i = 0; i <= 4096; ++i) {
                    const double e = i / 4096.0;
                    double l;
                    if (from.transfer == 16) {
                        const double p = std::pow(e, 1 / 78.84375);
                        l = std::pow(std::max(0.0, p - 0.8359375) / (18.8515625 - 18.6875 * p), 1 / 0.1593017578125) * 10000;
                    } else {
                        l = std::pow(e <= 0.5 ? e * e / 3 : (std::exp((e - 0.55991073) / 0.17883277) + 0.28466892) / 12, 1.2) * 1000;
                    }
                    k.table.push_back(float(l / 203));
                }
            }
            break;
        }
        default: formula(2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045); break;  // sRGB's, BT.709's read as it
        }
    }

    // Whether anything would change: grays and the pure colours, to a step of 8 bits.
    if (inputs_ != 4 && !bright_) {
        same_ = true;
        for (int k = 0; k < 4 && same_; ++k)
            for (int i = 0; i <= 16 && same_; ++i) {
                const double v = i / 16.0, in[4] = {k == 0 || k == 3 ? v : 0, k == 1 || k == 3 ? v : 0, k == 2 || k == 3 ? v : 0, 0};
                if (inputs_ == 1 && k < 3) continue;
                const V3 o = evaluate(in);
                for (std::size_t c = 0; c < 3; ++c) {
                    const double e = encoded(o[c], wide_curve_);
                    same_ = same_ && std::fabs(e - in[inputs_ == 1 ? 0 : c]) < 1.5 / 255;
                }
            }
    }
    if (by_table_) bake();
    return true;
}

void ColourTransform::bake() {
    const std::size_t n = std::size_t(inputs_);
    steps_ = n == 4 ? 17 : 33;
    std::size_t count = 1;
    for (std::size_t i = 0; i < n; ++i) count *= steps_;
    baked_.resize(count * 3);
    on_threads(steps_, [&](std::size_t slice) {
        const std::size_t each = count / steps_;
        for (std::size_t k = slice * each; k < (slice + 1) * each; ++k) {
            double in[4]{};
            for (std::size_t i = n, rest = k; i-- > 0; rest /= steps_) in[i] = double(rest % steps_) / (steps_ - 1);
            const V3 o = evaluate(in);
            for (std::size_t c = 0; c < 3; ++c) baked_[k * 3 + c] = float(encoded(o[c], wide_curve_));
        }
    });
}

void ColourTransform::sample(const float* in, float* out) const {
    const std::size_t n = std::size_t(inputs_);
    std::size_t at = 0, step[4], stride = 3;
    float part[4];
    for (std::size_t i = n; i-- > 0;) {
        const float p = std::clamp(in[i], 0.f, 1.f) * float(steps_ - 1);
        const std::size_t cell = std::min<std::size_t>(std::size_t(p), steps_ - 2);
        part[i] = p - float(cell);
        at += cell * stride;
        step[i] = stride;
        stride *= steps_;
    }
    // From the near corner to the far one, the largest step first: a tetrahedron, or its like in four.
    std::size_t order[4] = {0, 1, 2, 3};
    std::sort(order, order + n, [&](std::size_t a, std::size_t b) { return part[a] > part[b]; });
    float before = 1;
    out[0] = out[1] = out[2] = 0;
    for (std::size_t i = 0; i <= n; ++i) {
        const float next = i < n ? part[order[i]] : 0;
        for (std::size_t c = 0; c < 3; ++c) out[c] += (before - next) * baked_[at + c];
        before = next;
        if (i < n) at += step[order[i]];
    }
}

template <class T, class U>
void ColourTransform::convert(const T* in, U* out, std::size_t width, std::size_t height) const {
    constexpr bool kReal = std::is_same_v<U, float>;
    [[maybe_unused]] const Encoder& enc = encoder(wide_curve_);
    std::array<std::vector<float>, 3> light;  // of each number there is
    if (!by_table_)
        for (std::size_t c = 0; c < 3; ++c) {
            const std::size_t n = std::size_t(kMost<T>) + 1;
            light[c].resize(n);
            for (std::size_t i = 0; i < n; ++i) light[c][i] = float(curve_[c].at(double(i) / kMost<T>));
        }
    std::array<float, 9> m;
    for (std::size_t i = 0; i < 9; ++i) m[i] = inputs_ == 1 ? (i % 4 ? 0.f : 1.f) : float(matrix_[i]);
    on_threads((height + 63) / 64, [&](std::size_t band) {
        const std::size_t end = std::min(height, band * 64 + 64) * width;
        for (std::size_t i = band * 64 * width; i < end; ++i) {
            const T* p = in + i * 4;
            U* o = out + i * 4;
            float v[3];
            if (by_table_) {
                const float c[3] = {float(p[0]) / kMost<T>, float(p[1]) / kMost<T>, float(p[2]) / kMost<T>};
                sample(c, v);
                if constexpr (kReal) for (float& x : v) x = float(decoded(x, wide_curve_));
            } else {
                const float r = light[0][p[0]], g = light[1][p[1]], b = light[2][p[2]];
                for (std::size_t c = 0; c < 3; ++c) v[c] = m[c * 3] * r + m[c * 3 + 1] * g + m[c * 3 + 2] * b;
                if constexpr (!kReal) {
                    // Up to three quarters as it is, and the rest bent into what is left.
                    const float most = bright_ ? std::max({v[0], v[1], v[2]}) : 0;
                    const float k = most > 0.75f ? (0.75f + 0.25f * (1 - std::exp((0.75f - most) * 4))) / most : 1;
                    for (float& x : v) x = enc(x * k);
                }
            }
            if constexpr (kReal) {
                std::copy_n(v, 3, o);
                o[3] = float(p[3]) / kMost<T>;
            } else {
                const U alpha = U(p[3]);
                for (std::size_t c = 0; c < 3; ++c) o[c] = U(std::clamp(v[c], 0.f, 1.f) * kMost<U> + 0.5f);
                o[3] = alpha;
            }
        }
    });
}

void ColourTransform::run(uint8_t* rgba, std::size_t w, std::size_t h) const { if (!same_ && inputs_ != 4) convert<uint8_t, uint8_t>(rgba, rgba, w, h); }
void ColourTransform::run(uint16_t* rgba, std::size_t w, std::size_t h) const { if (!same_ && inputs_ != 4) convert<uint16_t, uint16_t>(rgba, rgba, w, h); }
void ColourTransform::run(const uint8_t* in, float* out, std::size_t w, std::size_t h) const { if (inputs_ != 4) convert(in, out, w, h); }
void ColourTransform::run(const uint16_t* in, float* out, std::size_t w, std::size_t h) const { if (inputs_ != 4) convert(in, out, w, h); }

template <class T>
static void store(const float* in, T* out, std::size_t width, std::size_t height, bool rec2020) {
    const Encoder& enc = encoder(rec2020);
    on_threads((height + 63) / 64, [&](std::size_t band) {
        const std::size_t end = std::min(height, band * 64 + 64) * width * 4;
        for (std::size_t i = band * 64 * width * 4; i < end; ++i) {
            const float v = i % 4 == 3 ? (in[i] > 0 ? std::min(in[i], 1.f) : 0.f) : enc(in[i]);
            out[i] = T(v * kMost<T> + 0.5f);
        }
    });
}
void encode_colour(const float* in, uint8_t* out, std::size_t w, std::size_t h, ColorSpace s) { store(in, out, w, h, s == ColorSpace::Rec2020); }
void encode_colour(const float* in, uint16_t* out, std::size_t w, std::size_t h, ColorSpace s) { store(in, out, w, h, s == ColorSpace::Rec2020); }

void ColourTransform::inks(const uint8_t* cmyk, uint8_t* rgba, std::size_t width, std::size_t height) const {
    if (inputs_ != 4 || baked_.empty()) return;
    on_threads((height + 63) / 64, [&](std::size_t band) {
        const std::size_t end = std::min(height, band * 64 + 64) * width;
        for (std::size_t i = band * 64 * width; i < end; ++i) {
            float c[4], v[3];
            for (std::size_t k = 0; k < 4; ++k) c[k] = 1 - float(cmyk[i * 4 + k]) / 255;
            sample(c, v);
            for (std::size_t k = 0; k < 3; ++k) rgba[i * 4 + k] = uint8_t(std::clamp(v[k], 0.f, 1.f) * 255 + 0.5f);
            rgba[i * 4 + 3] = 255;
        }
    });
}

void ColourTransform::linear(float* rgba, std::size_t width, std::size_t height) const {
    if (by_table_ || inputs_ != 3) return;
    std::array<float, 9> m;
    for (std::size_t i = 0; i < 9; ++i) m[i] = float(matrix_[i]);
    on_threads((height + 63) / 64, [&](std::size_t band) {
        const std::size_t end = std::min(height, band * 64 + 64) * width;
        for (std::size_t i = band * 64 * width; i < end; ++i) {
            float* p = rgba + i * 4;
            const float r = p[0], g = p[1], b = p[2];
            for (std::size_t c = 0; c < 3; ++c) p[c] = m[c * 3] * r + m[c * 3 + 1] * g + m[c * 3 + 2] * b;
        }
    });
}

} // namespace broimage::detail
