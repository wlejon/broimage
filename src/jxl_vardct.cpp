// JPEG XL's lossy pictures (jxl_frame.h): blocks of 8 to 256 a side, each
// under one of 27 transforms, their coefficients quantised by tables and
// predicted from the luma and from a picture an eighth the size.

#include "jxl_frame.h"
#include "jxl_tables.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

namespace broimage::detail::jxl {

namespace {

constexpr char kBad[] = "JPEG XL: a broken lossy picture";

// The 27 strategies: how many blocks each covers, its order and its table.
constexpr uint8_t kWide[27] = {1, 1, 1, 1, 2, 4, 1, 2, 1, 4, 2, 4, 1, 1, 1, 1, 1, 1, 8, 4, 8, 16, 8, 16, 32, 16, 32};
constexpr uint8_t kTall[27] = {1, 1, 1, 1, 2, 4, 2, 1, 4, 1, 4, 2, 1, 1, 1, 1, 1, 1, 8, 8, 4, 16, 16, 8, 32, 32, 16};
constexpr uint8_t kOrderOf[27] = {0, 1, 1, 1, 2, 3, 4, 4, 5, 5, 6, 6, 1, 1, 1, 1, 1, 1, 7, 8, 8, 9, 10, 10, 11, 12, 12};
constexpr uint8_t kTableOf[27] = {0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 10, 10, 11, 12, 12, 13, 14, 14, 15, 16, 16};
struct Side { uint8_t least, most; };  // in blocks
constexpr Side kOrderSide[13] = {{1, 1}, {1, 1}, {2, 2}, {4, 4}, {1, 2}, {1, 4}, {2, 4}, {8, 8}, {4, 8}, {16, 16}, {8, 16}, {32, 32}, {16, 32}};
constexpr Side kTableSide[kQuantTables] = {{1, 1}, {1, 1}, {1, 1}, {1, 1}, {2, 2}, {4, 4}, {1, 2}, {1, 4}, {2, 4},
                                           {1, 1}, {1, 1}, {8, 8}, {4, 8}, {16, 16}, {8, 16}, {32, 32}, {16, 32}};

// ---- Orders -----------------------------------------------------------------

std::vector<uint32_t> natural_order(Side side) {
    const uint32_t cx = side.most, cy = side.least, ratio = cx / cy, wide = cx * 8;
    std::vector<uint32_t> out(std::size_t(cx) * cy * 64);
    uint32_t next = cx * cy;
    const auto put = [&](uint32_t x, uint32_t y, bool turned) {
        if (turned) std::swap(x, y);
        if (y % ratio) return;
        y /= ratio;
        out[x < cx && y < cy ? y * cx + x : next++] = y * wide + x;
    };
    for (uint32_t i = 0; i < wide; ++i)
        for (uint32_t j = 0; j <= i; ++j) put(j, i - j, i & 1);
    for (uint32_t i = wide - 1; i-- > 0;)
        for (uint32_t j = 0; j <= i; ++j) put(wide - 1 - (i - j), wide - 1 - j, i & 1);
    return out;
}

const std::vector<uint32_t>& usual_order(std::size_t order) {
    static const auto all = [] {
        std::array<std::vector<uint32_t>, 13> a;
        for (std::size_t i = 0; i < 13; ++i) a[i] = natural_order(kOrderSide[i]);
        return a;
    }();
    return all[order];
}

// ---- Quantiser tables -------------------------------------------------------

using Bands = std::array<std::vector<float>, 3>;

float step(float v) { return v > 0 ? 1 + v : 1 / (1 - v); }

float between(float pos, float most, const float* a, int n) {
    const float at = pos * float(n - 1) / most;
    const int i = std::clamp(int(at), 0, n - 2);
    return a[i] * std::pow(a[i + 1] / a[i], at - float(i));
}

/// Weights that fall with the distance from the lowest frequency, a channel after another.
std::vector<float> by_distance(uint32_t rows, uint32_t cols, const Bands& bands) {
    std::vector<float> out;
    out.reserve(std::size_t(rows) * cols * 3);
    for (const auto& given : bands) {
        std::vector<float> b = given;
        for (std::size_t i = 1; i < b.size(); ++i) b[i] = b[i - 1] * step(b[i]);
        for (const float v : b) need(v > 1e-8f && v < 1e30f, kBad);
        for (uint32_t y = 0; y < rows; ++y)
            for (uint32_t x = 0; x < cols; ++x) {
                const float dy = float(y) / float(rows - 1), dx = float(x) / float(cols - 1);
                out.push_back(b.size() == 1 ? b[0] : between(std::sqrt(dx * dx + dy * dy), std::numbers::sqrt2_v<float> + 1e-6f, b.data(), int(b.size())));
            }
    }
    return out;
}

/// The settings of a table: `kind` as the file numbers them, 1 to 6.
struct Recipe {
    uint32_t kind = 6;
    std::array<std::vector<float>, 3> own;  // what is not bands
    Bands bands, bands4;
};

std::vector<float> weights_of(const Recipe& r, Side side) {
    if (r.kind == 6) return by_distance(side.least * 8u, side.most * 8u, r.bands);
    std::vector<float> out(192, 1.f);
    const std::vector<float> w48 = r.kind == 4 || r.kind == 5 ? by_distance(4, 8, r.bands) : std::vector<float>{};
    const std::vector<float> w44 = r.kind == 3 ? by_distance(4, 4, r.bands) : r.kind == 5 ? by_distance(4, 4, r.bands4) : std::vector<float>{};
    for (std::size_t c = 0; c < 3; ++c) {
        float* w = &out[c * 64];
        const std::vector<float>& o = r.own[c];
        if (r.kind == 1) {
            std::fill_n(w, 64, o[0]);
            w[1] = w[8] = o[1];
            w[9] = o[2];
        } else if (r.kind == 2) {
            for (std::size_t y = 0; y < 8; ++y)
                for (std::size_t x = 0; x < 8; ++x) {
                    const std::size_t far = std::max(x, y), ring = far < 2 ? 0 : far < 4 ? 1 : 2, half = std::size_t(1) << ring;
                    w[y * 8 + x] = o[ring * 2 + (x >= half && y >= half)];
                }
        } else if (r.kind == 3) {
            for (std::size_t i = 0; i < 64; ++i) w[i] = w44[c * 16 + i / 16 * 4 + i % 8 / 2];
            w[1] /= o[0];
            w[8] /= o[0];
            w[9] /= o[1];
        } else if (r.kind == 4) {
            for (std::size_t i = 0; i < 64; ++i) w[i] = w48[c * 32 + i / 16 * 8 + i % 8];
            w[8] /= o[0];
        } else {
            static constexpr float kFrequency[16] = {
                0, 0, 0.8517778890324296f, 5.37778436506804f, 0, 0, 4.734747904497923f, 5.449245381693219f,
                1.6598270267479331f, 4, 7.275749096817861f, 10.423227632456525f, 2.662932286148962f, 7.630657783650829f, 8.962388608184032f, 12.97166202570235f};
            float b[4] = {o[5]};
            for (std::size_t i = 1; i < 4; ++i) b[i] = b[i - 1] * step(o[5 + i]);
            for (const float v : b) need(v > 1e-8f, kBad);
            for (std::size_t y = 0; y < 4; ++y)
                for (std::size_t x = 0; x < 4; ++x) {
                    if (x > 1 || y > 1)
                        w[y * 16 + x * 2] = between(kFrequency[y * 4 + x] - kFrequency[2], kFrequency[15] - kFrequency[2] + 1e-6f, b, 4);
                    if (x || y) w[y * 16 + x * 2 + 1] = w44[c * 16 + y * 4 + x];
                }
            for (std::size_t y = 0; y < 4; ++y)
                for (std::size_t x = 0; x < 8; ++x) if (x || y) w[(y * 2 + 1) * 8 + x] = w48[c * 32 + y * 8 + x];
            w[8] = o[0];
            w[1] = o[1];
            w[16] = o[2];
            w[2] = o[3];
            w[18] = o[4];
        }
    }
    return out;
}

Recipe usual_recipe(int table) {
    const Bands b48{{{2198.050556016380522f, -0.96269623020744692f, -0.76194253026666783f, -0.6551140670773547f},
                     {764.3655248643528689f, -0.92630200888366945f, -0.9675229603596517f, -0.27845290869168118f},
                     {527.107573587542228f, -1.4594385811273854f, -1.450082094097871593f, -1.5843722511996204f}}};
    const Bands b44{{{2200, 0, 0, 0}, {392, 0, 0, 0}, {112, -0.25f, -0.25f, -0.5f}}};
    const auto large = [](float x, float y, float b) {
        return Bands{{{x, -1.025f, -0.78f, -0.65012f, -0.19041574084286472f, -0.20819395464f, -0.421064f, -0.32733845535848671f},
                      {y, -0.3041958212306401f, -0.3633036457487539f, -0.35660379990111464f, -0.3443074455424403f, -0.33699592683512467f, -0.30180866526242109f, -0.27321683125358037f},
                      {b, -1.2f, -1.2f, -0.8f, -0.7f, -0.7f, -0.4f, -0.5f}}};
    };
    const auto square = [&](float k) { return large(k * 26629.073922049845f, k * 9311.3238710010046f, k * 4992.2486445538634f); };
    const auto oblong = [&](float k) { return large(k * 23629.073922049845f, k * 8611.3238710010046f, k * 4492.2486445538634f); };
    Recipe r;
    switch (table) {
    case 0: r.bands = {{{3150, 0, -0.4f, -0.4f, -0.4f, -2}, {560, 0, -0.3f, -0.3f, -0.3f, -0.3f}, {512, -2, -1, 0, -1, -2}}}; break;
    case 1:
        r.kind = 1;
        r.own = {{{280, 3160, 3160}, {60, 864, 864}, {18, 200, 200}}};
        break;
    case 2:
        r.kind = 2;
        r.own = {{{3840, 2560, 1280, 640, 480, 300}, {960, 640, 320, 180, 140, 120}, {640, 320, 128, 64, 32, 16}}};
        break;
    case 3:
        r.kind = 3;
        r.own = {{{1, 1}, {1, 1}, {1, 1}}};
        r.bands = b44;
        break;
    case 4:
        r.bands = {{{8996.8725711814115328f, -1.3000777393353804f, -0.49424529824571225f, -0.439093774457103443f, -0.6350101832695744f, -0.90177264050827612f, -1.6162099239887414f},
                    {3191.48366296844234752f, -0.67424582104194355f, -0.80745813428471001f, -0.44925837484843441f, -0.35865440981033403f, -0.31322389111877305f, -0.37615025315725483f},
                    {1157.50408145487200256f, -2.0531423165804414f, -1.4f, -0.50687130033378396f, -0.42708730624733904f, -1.4856834539296244f, -4.9209142884401604f}}};
        break;
    case 5:
        r.bands = {{{15718.40830982518931456f, -1.025f, -0.98f, -0.9012f, -0.4f, -0.48819395464f, -0.421064f, -0.27f},
                    {7305.7636810695983104f, -0.8041958212306401f, -0.7633036457487539f, -0.55660379990111464f, -0.49785304658857626f, -0.43699592683512467f, -0.40180866526242109f, -0.27321683125358037f},
                    {3803.53173721215041536f, -3.060733579805728f, -2.0413270132490346f, -2.0235650159727417f, -0.5495389509954993f, -0.4f, -0.4f, -0.3f}}};
        break;
    case 6:
        r.bands = {{{7240.7734393502f, -0.7f, -0.7f, -0.2f, -0.2f, -0.2f, -0.5f},
                    {1448.15468787004f, -0.5f, -0.5f, -0.5f, -0.2f, -0.2f, -0.2f},
                    {506.854140754517f, -1.4f, -0.2f, -0.5f, -0.5f, -1.5f, -3.6f}}};
        break;
    case 7:
        r.bands = {{{16283.2494710648897f, -1.7812845336559429f, -1.6309059012653515f, -1.0382179034313539f, -0.85f, -0.7f, -0.9f, -1.2360638576849587f},
                    {5089.15750884921511936f, -0.320049391452786891f, -0.35362849922161446f, -0.3034f, -0.61f, -0.5f, -0.5f, -0.6f},
                    {3397.77603275308720128f, -0.321327362693153371f, -0.34507619223117997f, -0.7034f, -0.9f, -1, -1, -1.1754605576265209f}}};
        break;
    case 8:
        r.bands = {{{13844.97076442300573f, -0.971138f, -0.658f, -0.42026f, -0.22712f, -0.2206f, -0.226f, -0.6f},
                    {4798.964084220744293f, -0.61125308982767057f, -0.83770786552491361f, -0.79014862079498627f, -0.2692727459704829f, -0.38272769465388551f, -0.22924222653091453f, -0.20719098826199578f},
                    {1807.236946760964614f, -1.2f, -1.2f, -0.7f, -0.7f, -0.7f, -0.4f, -0.5f}}};
        break;
    case 9:
        r.kind = 4;
        r.own = {{{1}, {1}, {1}}};
        r.bands = b48;
        break;
    case 10:
        r.kind = 5;
        r.own = {{{3072, 3072, 256, 256, 256, 414, 0, 0, 0}, {1024, 1024, 50, 50, 50, 58, 0, 0, 0}, {384, 384, 12, 12, 12, 22, -0.25f, -0.25f, -0.25f}}};
        r.bands = b48;
        r.bands4 = b44;
        break;
    case 11: r.bands = square(0.9f); break;
    case 12: r.bands = oblong(0.65f); break;
    case 13: r.bands = square(1.8f); break;
    case 14: r.bands = oblong(1.3f); break;
    case 15: r.bands = square(3.6f); break;
    default: r.bands = oblong(2.6f); break;
    }
    return r;
}

std::vector<float> steps_of(const Recipe& r, Side side) {
    std::vector<float> s = weights_of(r, side);
    for (float& v : s) {
        need(v > 1e-8f && v < 1e8f, kBad);
        v = 1 / v;
    }
    return s;
}

Bands read_bands(Bits& b) {
    Bands out;
    const std::size_t n = b.read(4) + 1;
    for (auto& c : out) {
        for (std::size_t i = 0; i < n; ++i) c.push_back(b.f16());
        c[0] *= 64;
    }
    return out;
}

void read_table(Bits& b, Work& w, int table) {
    const uint32_t kind = b.read(3);
    if (!kind) return;  // the usual one
    const Side side = kTableSide[table];
    need(kind >= 6 || side.most == 1, kBad);
    if (kind == 7) {
        const float unit = b.f16();
        need(unit > 1e-8f, kBad);
        Channels im;
        im.ch.resize(3);
        for (auto& c : im.ch) {
            c.w = side.least * 8u;
            c.h = side.most * 8u;
        }
        read_modular(b, im, quant_stream(w.l, uint32_t(table)), &w.tree).undo(im);
        for (const auto& c : im.ch)
            for (const int32_t v : c.px) {
                need(v > 0, kBad);
                w.steps[std::size_t(table)].push_back(unit * float(v));
            }
        return;
    }
    Recipe r;
    r.kind = kind;
    static constexpr std::size_t kOwn[7] = {0, 3, 6, 2, 1, 9, 0}, kScaled[7] = {0, 3, 6, 0, 0, 6, 0};
    for (auto& c : r.own)
        for (std::size_t i = 0; i < kOwn[kind]; ++i) c.push_back(b.f16() * (i < kScaled[kind] ? 64.f : 1.f));
    if (kind >= 3) r.bands = read_bands(b);
    if (kind == 5) r.bands4 = read_bands(b);
    if (kind == 3 || kind == 4) for (const auto& c : r.own) for (const float v : c) need(std::fabs(v) > 1e-8f, kBad);
    w.steps[std::size_t(table)] = steps_of(r, side);
}

// ---- Transforms -------------------------------------------------------------

/// n rows of m, each column taken back from its frequencies. `t` has room for 2nm.
void idct(float* d, std::size_t n, std::size_t m, float* t) {
    if (n == 1) return;
    if (n == 2) {
        for (std::size_t i = 0; i < m; ++i) {
            const float a = d[i], b = d[m + i];
            d[i] = a + b;
            d[m + i] = a - b;
        }
        return;
    }
    static const auto kHalf = [] {
        std::array<std::array<float, 128>, 9> a{};
        for (std::size_t k = 1; k < 9; ++k)
            for (std::size_t i = 0; i < (std::size_t(1) << k) / 2; ++i)
                a[k][i] = float(0.5 / std::cos((double(i) + 0.5) * std::numbers::pi / double(std::size_t(1) << k)));
        return a;
    }();
    const std::size_t h = n / 2;
    float *even = t, *odd = t + h * m;
    for (std::size_t i = 0; i < h; ++i) {
        std::memcpy(even + i * m, d + 2 * i * m, m * sizeof(float));
        const float* o = d + (2 * i + 1) * m;
        if (i) for (std::size_t k = 0; k < m; ++k) odd[i * m + k] = o[k] + o[std::ptrdiff_t(k) - 2 * std::ptrdiff_t(m)];
        else for (std::size_t k = 0; k < m; ++k) odd[k] = o[k] * std::numbers::sqrt2_v<float>;
    }
    idct(even, h, m, t + n * m);
    idct(odd, h, m, t + n * m);
    const float* half = kHalf[std::size_t(std::countr_zero(n))].data();
    for (std::size_t i = 0; i < h; ++i) {
        const float *a = even + i * m, *b = odd + i * m;
        float *first = d + i * m, *other = d + (n - 1 - i) * m;
        const float k = half[i];
        for (std::size_t x = 0; x < m; ++x) {
            const float v = b[x] * k;
            first[x] = a[x] + v;
            other[x] = a[x] - v;
        }
    }
}

/// A block back from its frequencies, which are stored short side down: tall
/// and square ones turned. `t` has room for 4 blocks; `in` is spoiled.
void idct2(float* in, std::size_t rows, std::size_t cols, float* out, std::size_t stride, float* t) {
    float *a = in, *b = t;
    const auto turn = [](const float* from, std::size_t r, std::size_t c, float* to) {
        for (std::size_t y = 0; y < r; ++y) for (std::size_t x = 0; x < c; ++x) to[x * r + y] = from[y * c + x];
    };
    if (rows < cols) {
        turn(in, rows, cols, t);
        std::swap(a, b);
    }
    float* scratch = t + rows * cols;
    idct(a, cols, rows, scratch);
    turn(a, cols, rows, b);
    idct(b, rows, cols, scratch);
    for (std::size_t y = 0; y < rows; ++y) std::memcpy(out + y * stride, b + y * cols, cols * sizeof(float));
}

/// A block of the picture back from its coefficients.
void inverse(int strategy, float* c, float* out, std::size_t stride, float* t) {
    float block[32];
    // Four means from the four lowest coefficients.
    const auto means = [](const float* s, std::size_t row, std::size_t step, float* d) {
        const float a = s[0], b = s[step], e = s[row], f = s[row + step];
        d[0] = a + b + e + f;
        d[1] = a + b - e - f;
        d[2] = a - b + e - f;
        d[3] = a - b - e + f;
    };
    switch (strategy) {
    case 1: {  // differences from one pixel of each quarter
        float mean[4];
        means(c, 8, 1, mean);
        for (std::size_t y = 0; y < 2; ++y)
            for (std::size_t x = 0; x < 2; ++x) {
                const float* q = c + y * 8 + x;
                float* o = out + y * 4 * stride + x * 4;
                float sum = 0;
                for (std::size_t i = 1; i < 16; ++i) sum += q[i / 4 * 16 + i % 4 * 2];
                const float centre = mean[y * 2 + x] - sum / 16;
                for (std::size_t i = 0; i < 16; ++i) o[i / 4 * stride + i % 4] = centre + (i ? q[i / 4 * 16 + i % 4 * 2] : q[18]);
                o[stride + 1] = centre;
            }
        return;
    }
    case 2: {  // sums and differences, thrice
        float d[64];
        for (std::size_t n = 1; n <= 4; n *= 2) {
            for (std::size_t y = 0; y < n; ++y)
                for (std::size_t x = 0; x < n; ++x) {
                    float m[4];
                    means(c + y * 8 + x, n * 8, n, m);
                    d[y * 16 + x * 2] = m[0];
                    d[y * 16 + x * 2 + 1] = m[1];
                    d[y * 16 + 8 + x * 2] = m[2];
                    d[y * 16 + 8 + x * 2 + 1] = m[3];
                }
            for (std::size_t y = 0; y < 2 * n; ++y) std::memcpy(c + y * 8, d + y * 8, 2 * n * sizeof(float));
        }
        for (std::size_t y = 0; y < 8; ++y) std::memcpy(out + y * stride, c + y * 8, 32);
        return;
    }
    case 3: {  // four of 4x4
        float mean[4];
        means(c, 8, 1, mean);
        for (std::size_t y = 0; y < 2; ++y)
            for (std::size_t x = 0; x < 2; ++x) {
                for (std::size_t i = 0; i < 16; ++i) block[i] = c[(y + i / 4 * 2) * 8 + x + i % 4 * 2];
                block[0] = mean[y * 2 + x];
                idct2(block, 4, 4, out + y * 4 * stride + x * 4, stride, t);
            }
        return;
    }
    case 12:    // two of 4 rows
    case 13: {  // two of 4 columns
        const float mean[2] = {c[0] + c[8], c[0] - c[8]};
        for (std::size_t k = 0; k < 2; ++k) {
            for (std::size_t i = 0; i < 32; ++i) block[i] = c[(k + i / 8 * 2) * 8 + i % 8];
            block[0] = mean[k];
            if (strategy == 12) idct2(block, 4, 8, out + k * 4 * stride, stride, t);
            else idct2(block, 8, 4, out + k * 4, stride, t);
        }
        return;
    }
    case 14: case 15: case 16: case 17: {  // a corner of its own, 4x4 beside it, 4x8 for the rest
        const std::size_t right = std::size_t(strategy - 14) & 1, down = std::size_t(strategy - 14) >> 1;
        const float a = c[0], b = c[1], e = c[8];
        float corner[16];
        for (std::size_t i = 0; i < 16; ++i) corner[i] = c[i / 4 * 16 + i % 4 * 2];
        corner[0] = (a + b + e) * 4;
        for (std::size_t y = 0; y < 4; ++y)
            for (std::size_t x = 0; x < 4; ++x) {
                const std::size_t at = (down ? 3 - y : y) * 4 + (right ? 3 - x : x);
                float v = 0;
                for (std::size_t k = 0; k < 16; ++k) v += corner[k] * kCorner[k][at];
                out[(y + down * 4) * stride + right * 4 + x] = v;
            }
        for (std::size_t i = 0; i < 16; ++i) block[i] = c[i / 4 * 16 + i % 4 * 2 + 1];
        block[0] = a + e - b;
        idct2(block, 4, 4, out + down * 4 * stride + (right ? 0 : 4), stride, t);
        for (std::size_t i = 0; i < 32; ++i) block[i] = c[(1 + i / 8 * 2) * 8 + i % 8];
        block[0] = a - e;
        idct2(block, 4, 8, out + (down ? 0 : 4) * stride, stride, t);
        return;
    }
    default: idct2(c, kTall[strategy] * 8u, kWide[strategy] * 8u, out, stride, t); return;
    }
}

/// The lowest coefficients of a block of cx by cy, from the picture an eighth the size.
void lowest(const float* lf, std::size_t lf_stride, std::size_t cx, std::size_t cy, float* c) {
    // [log2 n][k * n + x]: a cosine, made right for a block 8 times n.
    static const auto kCos = [] {
        std::array<std::vector<float>, 6> a;
        for (std::size_t l = 0; l < 6; ++l) {
            const std::size_t n = std::size_t(1) << l;
            for (std::size_t k = 0; k < n; ++k) {
                const double t = double(k) * std::numbers::pi / double(8 * n);
                const double scale = (k ? std::numbers::sqrt2 : 1.0) / double(n) / (std::cos(t / 2) * std::cos(t) * std::cos(2 * t));
                for (std::size_t x = 0; x < n; ++x) a[l].push_back(float(scale * std::cos((double(x) + 0.5) * double(k) * std::numbers::pi / double(n))));
            }
        }
        return a;
    }();
    const float *across = kCos[std::size_t(std::countr_zero(cx))].data(), *downward = kCos[std::size_t(std::countr_zero(cy))].data();
    std::array<float, 1024> rows;  // [y][h]
    for (std::size_t y = 0; y < cy; ++y)
        for (std::size_t h = 0; h < cx; ++h) {
            float s = 0;
            for (std::size_t x = 0; x < cx; ++x) s += lf[y * lf_stride + x] * across[h * cx + x];
            rows[y * cx + h] = s;
        }
    const std::size_t stride = std::max(cx, cy) * 8;
    for (std::size_t v = 0; v < cy; ++v)
        for (std::size_t h = 0; h < cx; ++h) {
            float s = 0;
            for (std::size_t y = 0; y < cy; ++y) s += rows[y * cx + h] * downward[v * cy + y];
            c[cy >= cx ? h * stride + v : v * stride + h] = s;
        }
}

// ---- Coefficients -----------------------------------------------------------

uint32_t block_context(const BlockContexts& k, uint32_t lf, uint32_t quant, uint32_t order, std::size_t c) {
    std::size_t q = 0;
    for (const uint32_t t : k.quant) q += quant > t;
    std::size_t i = (c < 2 ? c ^ 1 : 2) * 13 + order;
    i = (i * (k.quant.size() + 1) + q) * k.lf_count + lf;
    return k.map[i];
}

uint32_t zeros_context(uint32_t left, uint32_t k, uint32_t covered, int log) {
    static constexpr uint8_t kPlace[64] = {
        0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19, 20, 20, 21, 21, 22, 22,
        23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30};
    left = (left + covered - 1) >> log;
    const uint32_t many = left < 2 ? 0 : left < 3 ? 31 : left < 5 ? 62 : left < 9 ? 93 : left < 13 ? 123 : left < 21 ? 152 : left < 33 ? 180 : 206;
    return (many + kPlace[k >> log]) * 2;
}

struct Rect { uint32_t x, y, w, h; };
Rect lf_rect(const Layout& l, uint32_t group) {
    Rect r{group % l.lx * l.group, group / l.lx * l.group, 0, 0};
    r.w = std::min(l.group, l.bw - r.x);
    r.h = std::min(l.group, l.bh - r.y);
    return r;
}

} // namespace

const std::vector<uint32_t>& plain_order() { return usual_order(0); }
std::vector<float> plain_steps() { return steps_of(usual_recipe(0), kTableSide[0]); }
uint32_t plain_context(uint32_t left, uint32_t k) { return zeros_context(left, k, 1, 0); }

void read_vardct_global(Bits& b, Work& w) {
    w.global_scale = b.u32({11, 1}, {11, 2049}, {12, 4097}, {16, 8193});
    w.quant_lf = b.u32(is(16), {5, 1}, {8, 1}, {16, 1});
    BlockContexts& k = w.contexts;
    if (b.flag()) {
        k.map = {0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14,
                 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14};
    } else {
        for (auto& t : k.lf) {
            t.resize(b.read(4));
            for (auto& v : t) v = unpack_signed(b.u32({4, 0}, {8, 16}, {16, 272}, {32, 65808}));
            k.lf_count *= uint32_t(t.size()) + 1;
        }
        k.quant.resize(b.read(4));
        for (auto& v : k.quant) v = 1 + b.u32({2, 0}, {3, 4}, {5, 12}, {8, 44});
        const std::size_t each = k.lf_count * (k.quant.size() + 1);
        need(each <= 64, kBad);
        k.map.assign(39 * each, 0);
        k.count = uint32_t(read_context_map(b, k.map));
        need(k.count <= 16, kBad);
    }
    if (!b.flag()) {
        w.colour_factor = float(b.u32(is(84), is(256), {8, 2}, {16, 258}));
        w.base_x = b.f16();
        w.base_b = b.f16();
        w.x_lf = int(b.read(8)) - 128;
        w.b_lf = int(b.read(8)) - 128;
    }
    const std::size_t blocks = std::size_t(w.l.bw) * w.l.bh;
    w.shape.assign(blocks, kUnset);
    w.sharp.assign(blocks, 0);
    w.lf_context.assign(blocks, 0);
    w.quant.assign(blocks, 1);
    w.tiles_x = (w.l.bw + 7) / 8;
    w.x_from_y.assign(std::size_t(w.tiles_x) * ((w.l.bh + 7) / 8), 0);
    w.b_from_y = w.x_from_y;
    for (std::size_t c = 0; c < 3; ++c) {
        const uint32_t bw = w.l.bw >> w.f.hs[c], bh = w.l.bh >> w.f.vs[c];
        w.px[c] = Plane(bw * 8, bh * 8);
        if (!w.f.from_lf()) w.lf[c] = Plane(bw, bh);
    }
}

void read_lf(Bits& b, Work& w, uint32_t group) {
    const Rect r = lf_rect(w.l, group);
    const float finer = 1.f / float(1u << b.read(2));
    Channels im;
    im.ch.resize(3);
    for (std::size_t c = 0; c < 3; ++c) {
        Channel& ch = im.ch[c < 2 ? c ^ 1 : c];
        ch.w = r.w >> w.f.hs[c];
        ch.h = r.h >> w.f.vs[c];
    }
    read_modular(b, im, lf_stream(group), &w.tree).undo(im);
    need(im.ch.size() == 3, kBad);
    std::array<float, 3> step;
    for (std::size_t c = 0; c < 3; ++c) step[c] = w.lf_step[c] * finer * 65536.f / float(w.global_scale) / float(w.quant_lf);
    const bool whole = !w.f.halved();
    const float kx = w.base_x + float(w.x_lf) / w.colour_factor, kb = w.base_b + float(w.b_lf) / w.colour_factor;
    for (std::size_t c = 0; c < 3; ++c) {
        const Channel& ch = im.ch[c < 2 ? c ^ 1 : c];
        const float from_y = whole && c != 1 ? (c ? kb : kx) * step[1] : 0;
        for (uint32_t y = 0; y < ch.h; ++y) {
            float* out = w.lf[c].row((r.y >> w.f.vs[c]) + y) + (r.x >> w.f.hs[c]);
            const int32_t *in = ch.row(y), *luma = whole ? im.ch[0].row(y) : in;
            for (uint32_t x = 0; x < ch.w; ++x) out[x] = float(in[x]) * step[c] + float(luma[x]) * from_y;
        }
    }
    if (w.contexts.lf_count < 2) return;
    for (uint32_t y = 0; y < r.h; ++y)
        for (uint32_t x = 0; x < r.w; ++x) {
            uint32_t at = 0;
            for (const std::size_t c : {0, 2, 1}) {
                const int32_t v = im.ch[c < 2 ? c ^ 1 : c].row(y >> w.f.vs[c])[x >> w.f.hs[c]];
                at *= uint32_t(w.contexts.lf[c].size()) + 1;
                for (const int32_t t : w.contexts.lf[c]) at += v > t;
            }
            w.lf_context[w.block(r.x + x, r.y + y)] = uint8_t(at);
        }
}

void read_hf_maps(Bits& b, Work& w, uint32_t group) {
    const Rect r = lf_rect(w.l, group);
    const uint32_t count = b.read(ceil_log2(uint64_t(r.w) * r.h)) + 1;
    Channels im;
    im.ch.resize(4);
    im.ch[0].w = im.ch[1].w = (r.w + 7) / 8;
    im.ch[0].h = im.ch[1].h = (r.h + 7) / 8;
    im.ch[0].hs = im.ch[0].vs = im.ch[1].hs = im.ch[1].vs = 3;
    im.ch[2].w = count;
    im.ch[2].h = 2;
    im.ch[3].w = r.w;
    im.ch[3].h = r.h;
    read_modular(b, im, hf_map_stream(w.l, group), &w.tree).undo(im);
    need(im.ch.size() == 4, kBad);
    for (uint32_t y = 0; y < im.ch[0].h; ++y)
        for (uint32_t x = 0; x < im.ch[0].w; ++x) {
            const std::size_t at = std::size_t(r.y / 8 + y) * w.tiles_x + r.x / 8 + x;
            w.x_from_y[at] = int8_t(std::clamp(im.ch[0].row(y)[x], -128, 127));
            w.b_from_y[at] = int8_t(std::clamp(im.ch[1].row(y)[x], -128, 127));
        }
    const int32_t *shapes = im.ch[2].row(0), *quants = im.ch[2].row(1);
    uint32_t used = 0;
    for (uint32_t y = 0; y < r.h; ++y)
        for (uint32_t x = 0; x < r.w; ++x) {
            const std::size_t at = w.block(r.x + x, r.y + y);
            const int32_t sharp = im.ch[3].row(y)[x];
            need(sharp >= 0 && sharp < 8, kBad);
            w.sharp[at] = uint8_t(sharp);
            if (w.shape[at] != kUnset) continue;
            need(used < count, kBad);
            const int32_t s = shapes[used];
            need(s >= 0 && s < 27, kBad);
            const uint32_t cx = kWide[s], cy = kTall[s];
            need(x % 32 + cx <= 32 && y % 32 + cy <= 32 && x + cx <= r.w && y + cy <= r.h, kBad);
            need(!w.f.halved() || cx * cy == 1, "JPEG XL: large blocks beside halved colours are not read");
            const uint16_t q = uint16_t(1 + std::clamp(quants[used], 0, 255));
            ++used;
            for (uint32_t j = 0; j < cy; ++j)
                for (uint32_t i = 0; i < cx; ++i) {
                    need(w.shape[at + std::size_t(j) * w.l.bw + i] == kUnset, kBad);
                    w.shape[at + std::size_t(j) * w.l.bw + i] = uint8_t(s | (i || j ? kInside : 0));
                    w.quant[at + std::size_t(j) * w.l.bw + i] = q;
                }
        }
}

void smooth_lf(Work& w) {
    const uint32_t bw = w.l.bw, bh = w.l.bh;
    if (bw < 3 || bh < 3) return;
    constexpr float kSide = 0.20345139757231578f, kCornerWeight = 0.0334829185968739f, kCentre = 1 - 4 * (kSide + kCornerWeight);
    const std::array<Plane, 3> in = w.lf;
    std::array<float, 3> step;
    for (std::size_t c = 0; c < 3; ++c) step[c] = w.lf_step[c] * 65536.f / float(w.global_scale) / float(w.quant_lf);
    for (uint32_t y = 1; y + 1 < bh; ++y)
        for (uint32_t x = 1; x + 1 < bw; ++x) {
            float gap = 0.5f, smooth[3];
            for (std::size_t c = 0; c < 3; ++c) {
                const float *m = in[c].row(y) + x, *a = m - bw, *z = m + bw;
                smooth[c] = (a[-1] + a[1] + z[-1] + z[1]) * kCornerWeight + (a[0] + z[0] + m[-1] + m[1]) * kSide + m[0] * kCentre;
                gap = std::max(gap, std::fabs(m[0] - smooth[c]) / step[c]);
            }
            const float k = std::max(0.f, 3 - 4 * gap);
            for (std::size_t c = 0; c < 3; ++c) {
                const float m = in[c].row(y)[x];
                w.lf[c].row(y)[x] = m + (smooth[c] - m) * k;
            }
        }
}

void read_hf_global(Bits& b, Work& w) {
    if (!b.flag()) for (int t = 0; t < kQuantTables; ++t) read_table(b, w, t);
    w.presets = 1 + b.read(ceil_log2(w.l.groups()));
    need(uint64_t(w.presets) * w.contexts.count * w.f.passes.size() <= 1u << 17, kBad);
    w.passes.resize(w.f.passes.size());
    for (HfPass& p : w.passes) {
        const uint32_t used = b.u32(is(0x5F), is(0x13), is(0), {13, 0});
        if (used) {
            const Code code = read_code(b, 8);
            Numbers numbers(code, b);
            for (std::size_t o = 0; o < 13; ++o) {
                if (!(used >> o & 1)) continue;
                const auto& usual = usual_order(o);
                for (auto& order : p.order[o]) {
                    order = read_permutation(numbers, uint32_t(usual.size()), uint32_t(usual.size() / 64));
                    for (auto& i : order) i = usual[i];
                    b.check();
                }
            }
            numbers.finish();
        }
        p.code = read_code(b, std::size_t(w.presets) * w.contexts.count * 495);
    }
}

void fill_steps(Work& w) {
    std::array<bool, kQuantTables> used{};
    for (const uint8_t s : w.shape) {
        need(s != kUnset, kBad);
        used[kTableOf[s & 31]] = true;
    }
    for (int t = 0; t < kQuantTables; ++t)
        if (used[std::size_t(t)] && w.steps[std::size_t(t)].empty()) w.steps[std::size_t(t)] = steps_of(usual_recipe(t), kTableSide[t]);
}

void read_hf_group(std::vector<Bits>& passes, Work& w, uint32_t group) {
    const Layout& l = w.l;
    const uint32_t side = l.group / 8, x0 = group % l.gx * side, y0 = group / l.gx * side;
    const uint32_t x1 = std::min(x0 + side, l.bw), y1 = std::min(y0 + side, l.bh);
    std::array<std::vector<int32_t>, 3> whole;
    for (auto& v : whole) v.assign(std::size_t(x1 - x0) * (y1 - y0) * 64, 0);
    const uint32_t contexts = w.contexts.count;

    for (std::size_t pass = 0; pass < passes.size(); ++pass) {
        Bits& b = passes[pass];
        const HfPass& p = w.passes[pass];
        const uint32_t chosen = b.read(ceil_log2(w.presets));
        need(chosen < w.presets, kBad);
        const std::size_t preset = std::size_t(chosen) * contexts * 495;
        Numbers numbers(p.code, b);
        std::array<std::array<uint8_t, 1024>, 3> counts{};
        std::size_t at = 0;
        for (uint32_t by = y0; by < y1; ++by) {
            b.check();
            for (uint32_t bx = x0; bx < x1; ++bx) {
                const std::size_t place = w.block(bx, by);
                const uint8_t s = w.shape[place];
                if (s & kInside) continue;
                const uint32_t cx = kWide[s], cy = kTall[s], covered = cx * cy, size = covered * 64;
                const int log = std::countr_zero(covered);
                for (const std::size_t c : {1, 0, 2}) {
                    const uint32_t sx = (bx - x0) >> w.f.hs[c], sy = (by - y0) >> w.f.vs[c];
                    if (sx << w.f.hs[c] != bx - x0 || sy << w.f.vs[c] != by - y0) continue;
                    uint8_t* n = &counts[c][sy * 32 + sx];
                    const uint32_t guess = sx && sy ? (uint32_t(n[-1]) + n[-32] + 1) / 2 : sx ? n[-1] : sy ? n[-32] : 32;
                    const uint32_t order = kOrderOf[s], context = block_context(w.contexts, w.lf_context[place], w.quant[place], order, c);
                    uint32_t left = numbers.read(preset + (guess < 8 ? guess : 4 + std::min(guess, 64u) / 2) * contexts + context);
                    need(left <= size - covered, kBad);
                    for (uint32_t j = 0; j < cy; ++j)
                        for (uint32_t i = 0; i < cx; ++i) n[j * 32 + i] = uint8_t((left + covered - 1) >> log);
                    const std::size_t zeros = preset + contexts * 37 + std::size_t(context) * 458;
                    const std::vector<uint32_t>& to = p.order[order][c].empty() ? usual_order(order) : p.order[order][c];
                    int32_t* out = &whole[c][at];
                    uint32_t before = left > size / 16 ? 0 : 1;
                    for (uint32_t k = covered; k < size && left; ++k) {
                        need(left <= size - k, kBad);
                        const uint32_t v = numbers.read(zeros + zeros_context(left, k, covered, log) + before);
                        before = v != 0;
                        left -= before;
                        out[to[k]] = int32_t(uint32_t(out[to[k]]) + (uint32_t(unpack_signed(v)) << w.f.passes[pass].shift));
                    }
                    need(!left, kBad);
                }
                at += size;
            }
        }
        numbers.finish();
    }

    // Unquantised, and back to pixels.
    const float dim[3] = {std::pow(0.8f, float(w.f.x_scale) - 2), 1, std::pow(0.8f, float(w.f.b_scale) - 2)};
    const auto& bias = w.image.quant_bias;
    const bool from_luma = !w.f.halved();
    std::array<std::vector<float>, 3> real;
    std::vector<float> scratch;
    std::size_t at = 0;
    for (uint32_t by = y0; by < y1; ++by)
        for (uint32_t bx = x0; bx < x1; ++bx) {
            const std::size_t place = w.block(bx, by);
            const uint8_t s = w.shape[place];
            if (s & kInside) continue;
            const uint32_t cx = kWide[s], cy = kTall[s], size = cx * cy * 64;
            if (scratch.size() < size * 4) {
                scratch.resize(size * 4);
                for (auto& r : real) r.resize(size);
            }
            const std::vector<float>& steps = w.steps[kTableOf[s]];
            const float scale = 65536.f / float(w.global_scale) / float(w.quant[place]);
            const std::size_t tile = std::size_t(by / 8) * w.tiles_x + bx / 8;
            const float k[3] = {w.base_x + float(w.x_from_y[tile]) / w.colour_factor, 0, w.base_b + float(w.b_from_y[tile]) / w.colour_factor};
            for (const std::size_t c : {1, 0, 2}) {
                const uint32_t sx = bx >> w.f.hs[c], sy = by >> w.f.vs[c];
                if (sx << w.f.hs[c] != bx || sy << w.f.vs[c] != by) continue;
                const int32_t* q = &whole[c][at];
                const float *each = &steps[c * size], mul = scale * dim[c];
                float* r = real[c].data();
                for (uint32_t i = 0; i < size; ++i) {
                    const int32_t v = q[i];
                    r[i] = !v ? 0.f : (v == 1 ? bias[c] : v == -1 ? -bias[c] : float(v) - bias[3] / float(v)) * each[i] * mul;
                }
                if (c != 1 && from_luma) for (uint32_t i = 0; i < size; ++i) r[i] += k[c] * real[1][i];
                if (size == 64) r[0] = w.lf[c].row(sy)[sx];
            }
            for (const std::size_t c : {0, 1, 2}) {
                const uint32_t sx = bx >> w.f.hs[c], sy = by >> w.f.vs[c];
                if (sx << w.f.hs[c] != bx || sy << w.f.vs[c] != by) continue;
                if (size > 64) lowest(w.lf[c].row(sy) + sx, w.lf[c].w, cx, cy, real[c].data());
                inverse(s, real[c].data(), w.px[c].row(sy * 8) + sx * 8, w.px[c].w, scratch.data());
            }
            at += size;
        }
}

} // namespace broimage::detail::jxl
