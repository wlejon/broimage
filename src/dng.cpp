// DNG files (dng.h).

#include "dng.h"

#include "icc.h"
#include "parallel.h"
#include "tiff_ifd.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <new>

namespace broimage::detail {

namespace {

using V3 = std::array<double, 3>;

struct Raw {
    uint32_t width = 0, height = 0, bits = 16, samples = 1, compression = 1;
    uint32_t chunk_w = 0, chunk_h = 0;
    bool tiled = false, little = true;
    std::vector<uint64_t> offsets, counts;
    std::array<uint8_t, 4> pattern{0, 1, 1, 2};
    std::vector<uint32_t> straight;               // what each stored number stands for
    uint32_t black_w = 1, black_h = 1;
    std::vector<double> black, black_across, black_down;
    std::array<double, 3> white{65535, 65535, 65535};
    uint32_t top = 0, left = 0, bottom = 0, right = 0;  // the sensor's lit part
    uint32_t crop_x = 0, crop_y = 0, crop_w = 0, crop_h = 0;  // of it, what is shown
    V3 neutral{1, 1, 1};
    double exposure = 0;
    Matrix3 to_d50{};  // from the camera's colours in balance: (1, 1, 1) is white
};

V3 times(const Matrix3& m, const V3& v) {
    V3 o{};
    for (std::size_t r = 0; r < 3; ++r) for (std::size_t c = 0; c < 3; ++c) o[r] += m[r * 3 + c] * v[c];
    return o;
}
Matrix3 diagonal(const V3& v) { return {v[0], 0, 0, 0, v[1], 0, 0, 0, v[2]}; }

/// The temperature of a light EXIF names by number.
double kelvin(uint32_t light) {
    switch (light) {
    case 3: case 17: return 2856;
    case 24: return 3200;
    case 15: return 3525;
    case 2: case 14: return 4200;
    case 18: return 4874;
    case 13: case 23: return 5003;
    case 1: case 4: case 9: case 20: return 5503;
    case 12: return 6430;
    case 10: case 21: return 6504;
    case 19: return 6774;
    case 11: case 22: return 7504;
    default: return 5003;
    }
}
double kelvin_of(double x, double y) {  // McCamy's
    const double n = (x - 0.3320) / (0.1858 - y);
    return std::clamp(((449 * n + 3525) * n + 6823.3) * n + 5520.33, 1500.0, 25000.0);
}

class Directory {
public:
    Directory(const TiffReader& r, uint64_t at) : r_(r) { ok_ = r.read_ifd(at, e_, static_cast<uint64_t*>(nullptr)); }
    bool ok() const { return ok_; }
    const TiffEntry* find(uint16_t tag) const { return tiff_find(e_, tag); }
    uint32_t one(uint16_t tag, uint32_t otherwise) const {
        uint32_t v = otherwise;
        if (const TiffEntry* e = find(tag)) r_.uint_at(*e, 0, v);
        return v;
    }
    std::vector<double> reals(uint16_t tag, std::size_t most) const {
        std::vector<double> out;
        const TiffEntry* e = find(tag);
        if (!e || e->count > most) return out;
        for (uint64_t i = 0; i < e->count; ++i) {
            double v = 0;
            if (!r_.double_at(*e, i, v) || !std::isfinite(v)) return {};
            out.push_back(v);
        }
        return out;
    }
    std::vector<uint64_t> wholes(uint16_t tag, std::size_t most) const {
        std::vector<uint64_t> out;
        const TiffEntry* e = find(tag);
        if (!e || e->count > most) return out;
        for (uint64_t i = 0; i < e->count; ++i) {
            uint64_t v = 0;
            if (!r_.uint64_at(*e, i, v)) return {};
            out.push_back(v);
        }
        return out;
    }
    bool matrix(uint16_t tag, Matrix3& out) const {
        const std::vector<double> v = reals(tag, 9);
        if (v.size() != 9) return false;
        std::copy(v.begin(), v.end(), out.begin());
        return true;
    }

private:
    const TiffReader& r_;
    std::vector<TiffEntry> e_;
    bool ok_ = false;
};

/// The camera's colours, by the balance it chose.
bool read_colours(const Directory& main, Raw& raw) {
    constexpr Matrix3 kSame{1, 0, 0, 0, 1, 0, 0, 0, 1};
    Matrix3 colour[2]{}, calibration[2] = {kSame, kSame}, forward[2]{};
    bool has_forward[2] = {false, false};
    if (!main.matrix(50721, colour[0])) return false;
    const bool two = main.matrix(50722, colour[1]);
    if (!two) colour[1] = colour[0];
    for (std::size_t i = 0; i < 2; ++i) {
        const uint16_t k = uint16_t(two ? i : 0);
        main.matrix(uint16_t(50723 + k), calibration[i]);
        has_forward[i] = main.matrix(uint16_t(50964 + k), forward[i]);
    }
    const double warm = 1 / kelvin(main.one(50778, 0)), cool = 1 / kelvin(main.one(50779, 0));
    Matrix3 balance = kSame;
    if (const auto v = main.reals(50727, 3); v.size() == 3) balance = diagonal({v[0], v[1], v[2]});
    const auto between = [&](const Matrix3 (&m)[2], double x, double y) {
        const double part = two && std::fabs(warm - cool) > 1e-9 ? std::clamp((1 / kelvin_of(x, y) - cool) / (warm - cool), 0.0, 1.0) : 1;
        Matrix3 o;
        for (std::size_t i = 0; i < 9; ++i) o[i] = m[0][i] * part + m[1][i] * (1 - part);
        return o;
    };
    const auto seen = [&](double x, double y) {  // XYZ to the camera
        return product(product(balance, between(calibration, x, y)), between(colour, x, y));
    };

    double x = 0.3457, y = 0.3585;
    if (const auto n = main.reals(50728, 3); n.size() == 3) {
        raw.neutral = {n[0], n[1], n[2]};
        for (const double v : n) if (!(v > 1e-6)) return false;
        for (int i = 0; i < 30; ++i) {  // the white that it sees so, whose light its matrix depends on
            const V3 w = times(inverted(seen(x, y)), raw.neutral);
            const double sum = w[0] + w[1] + w[2];
            if (!(sum > 1e-9) || !(w[1] > 0)) return false;
            const double nx = w[0] / sum, ny = w[1] / sum;
            const bool there = std::fabs(nx - x) + std::fabs(ny - y) < 1e-7;
            x = nx;
            y = ny;
            if (there) break;
        }
    } else {
        if (const auto w = main.reals(50729, 2); w.size() == 2 && w[0] > 0.01 && w[1] > 0.01) {
            x = w[0];
            y = w[1];
        }
        raw.neutral = times(seen(x, y), {x / y, 1, (1 - x - y) / y});
        const double most = std::max({raw.neutral[0], raw.neutral[1], raw.neutral[2]});
        for (double& v : raw.neutral) {
            v /= most;
            if (!(v > 1e-6)) return false;
        }
    }
    if (has_forward[0] && has_forward[1]) {
        // Made for a reference camera's colours in balance, so by way of those.
        const Matrix3 back = inverted(product(balance, between(calibration, x, y)));
        V3 white = times(back, raw.neutral);
        for (double& v : white) {
            if (!(v > 1e-6)) return false;
            v = 1 / v;
        }
        raw.to_d50 = product(between(forward, x, y), product(diagonal(white), product(back, diagonal(raw.neutral))));
    } else {
        raw.to_d50 = product(adapted_to_d50(x, y), product(inverted(seen(x, y)), diagonal(raw.neutral)));
    }
    // White at a height of 1.
    const V3 white = times(raw.to_d50, {1, 1, 1});
    if (!(white[1] > 1e-9)) return false;
    for (double& v : raw.to_d50) v /= white[1];
    return true;
}

bool read_layout(const uint8_t* d, std::size_t n, Raw& raw) {
    TiffReader r;
    if (!d || n < 8 || (d[0] != 'I' && d[0] != 'M') || !r.open(d, n)) return false;
    const Directory main(r, r.first_ifd());
    if (!main.ok() || !main.find(50706)) return false;
    // The largest picture that is the sensor's.
    std::vector<uint64_t> places{r.first_ifd()};
    for (const uint64_t at : main.wholes(330, 32)) places.push_back(at);
    uint64_t best = 0, area = 0;
    for (const uint64_t at : places) {
        const Directory i(r, at);
        const uint32_t kind = i.one(262, 0);
        const uint64_t a = uint64_t(i.one(256, 0)) * i.one(257, 0);
        if (i.ok() && i.one(254, 0) == 0 && (kind == 32803 || kind == 34892) && a > area) {
            best = at;
            area = a;
        }
    }
    if (!area) return false;
    const Directory i(r, best);
    raw.little = r.little_endian();
    raw.width = i.one(256, 0);
    raw.height = i.one(257, 0);
    raw.bits = i.one(258, 16);
    raw.samples = i.one(277, 1);
    raw.compression = i.one(259, 1);
    const bool mosaic = i.one(262, 0) == 32803;
    if (raw.width > 1u << 16 || raw.height > 1u << 16 || area > uint64_t(1) << 28 || raw.bits < 8 || raw.bits > 16) return false;
    if (raw.samples != (mosaic ? 1u : 3u) || i.one(339, 1) != 1 || i.one(284, 1) != 1 || i.one(266, 1) != 1) return false;
    if (raw.compression != 1 && raw.compression != 7) return false;
    if (area * raw.samples > uint64_t(n) * (raw.compression == 1 ? 1 : 8)) return false;
    if (mosaic) {
        const auto side = i.wholes(33421, 2), kinds = i.wholes(33422, 64), colours = i.wholes(50710, 4);
        if (side.size() != 2 || side[0] != 2 || side[1] != 2 || kinds.size() != 4) return false;
        if (!colours.empty() && (colours.size() != 3 || colours[0] != 0 || colours[1] != 1 || colours[2] != 2)) return false;
        if (i.one(50711, 1) != 1) return false;  // a sensor set in another way than a square one
        int count[3]{};
        for (std::size_t k = 0; k < 4; ++k) {
            if (kinds[k] > 2) return false;
            raw.pattern[k] = uint8_t(kinds[k]);
            ++count[kinds[k]];
        }
        if (count[0] != 1 || count[1] != 2 || count[2] != 1 || (raw.pattern[0] == 1) != (raw.pattern[3] == 1)) return false;
    }

    raw.tiled = i.find(324) != nullptr;
    raw.chunk_w = raw.tiled ? i.one(322, 0) : raw.width;
    raw.chunk_h = raw.tiled ? i.one(323, 0) : std::min(i.one(278, raw.height), raw.height);
    if (!raw.chunk_w || !raw.chunk_h || raw.chunk_w > 1u << 16 || raw.chunk_h > 1u << 16) return false;
    const std::size_t chunks = std::size_t((raw.width + raw.chunk_w - 1) / raw.chunk_w) * ((raw.height + raw.chunk_h - 1) / raw.chunk_h);
    if (chunks > n) return false;
    raw.offsets = i.wholes(uint16_t(raw.tiled ? 324 : 273), 1u << 22);
    raw.counts = i.wholes(uint16_t(raw.tiled ? 325 : 279), 1u << 22);
    if (raw.offsets.size() < chunks || raw.counts.size() < chunks) return false;
    for (std::size_t k = 0; k < chunks; ++k) if (raw.offsets[k] > n || raw.counts[k] > n - raw.offsets[k]) return false;

    for (const uint64_t v : i.wholes(50712, 65536)) raw.straight.push_back(uint32_t(v));
    if (const auto v = i.wholes(50713, 2); v.size() == 2 && v[0] && v[1] && v[0] <= 64 && v[1] <= 64) {
        raw.black_h = uint32_t(v[0]);
        raw.black_w = uint32_t(v[1]);
    }
    raw.black = i.reals(50714, 64 * 64 * 3);
    if (raw.black.size() != std::size_t(raw.black_w) * raw.black_h * raw.samples)
        raw.black.assign(std::size_t(raw.black_w) * raw.black_h * raw.samples, raw.black.size() == 1 ? raw.black[0] : 0.0);
    raw.black_across = i.reals(50715, 1u << 16);
    raw.black_down = i.reals(50716, 1u << 16);
    raw.white.fill(double((1u << raw.bits) - 1));
    if (const auto v = i.reals(50717, 3); !v.empty()) for (std::size_t c = 0; c < 3; ++c) raw.white[c] = v[std::min(c, v.size() - 1)];

    raw.bottom = raw.height;
    raw.right = raw.width;
    if (const auto v = i.wholes(50829, 4); v.size() == 4 && v[0] < v[2] && v[1] < v[3] && v[2] <= raw.height && v[3] <= raw.width) {
        raw.top = uint32_t(v[0]);
        raw.left = uint32_t(v[1]);
        raw.bottom = uint32_t(v[2]);
        raw.right = uint32_t(v[3]);
    }
    raw.crop_w = raw.right - raw.left;
    raw.crop_h = raw.bottom - raw.top;
    const auto from = i.reals(50719, 2), size = i.reals(50720, 2);
    if (from.size() == 2 && size.size() == 2 && from[0] >= 0 && from[1] >= 0 && size[0] >= 1 && size[1] >= 1 &&
        from[0] + size[0] <= raw.crop_w && from[1] + size[1] <= raw.crop_h) {
        raw.crop_x = uint32_t(from[0]);
        raw.crop_y = uint32_t(from[1]);
        raw.crop_w = uint32_t(size[0]);
        raw.crop_h = uint32_t(size[1]);
    }
    if (const auto v = main.reals(50730, 1); v.size() == 1) raw.exposure = std::clamp(v[0], -8.0, 8.0);
    return read_colours(main, raw);
}

/// The stored numbers of the whole sensor.
bool read_samples(const uint8_t* d, const Raw& raw, std::vector<uint16_t>& out) {
    const std::size_t line = std::size_t(raw.width) * raw.samples, across = (raw.width + raw.chunk_w - 1) / raw.chunk_w;
    const std::size_t down = (raw.height + raw.chunk_h - 1) / raw.chunk_h, chunk_line = std::size_t(raw.chunk_w) * raw.samples;
    out.resize(line * raw.height);
    std::atomic<bool> ok{true};
    on_threads(across * down, [&](std::size_t k) {
        if (!ok) return;
        try {
            const uint8_t* p = d + raw.offsets[k];
            const std::size_t n = std::size_t(raw.counts[k]), x0 = k % across * chunk_line, y0 = k / across * raw.chunk_h;
            const std::size_t rows = std::min<std::size_t>(raw.chunk_h, raw.height - y0), stored = raw.tiled ? raw.chunk_h : rows;
            const std::size_t shown = std::min(chunk_line, line - x0);
            if (raw.compression == 7) {
                std::vector<uint16_t> px;
                if (!lossless_jpeg(p, n, chunk_line * stored, px)) {
                    ok = false;
                    return;
                }
                for (std::size_t y = 0; y < rows; ++y) std::copy_n(&px[y * chunk_line], shown, &out[(y0 + y) * line + x0]);
                return;
            }
            const std::size_t bytes = (chunk_line * raw.bits + 7) / 8;
            if (n / bytes < rows) {
                ok = false;
                return;
            }
            for (std::size_t y = 0; y < rows; ++y, p += bytes) {
                uint16_t* to = &out[(y0 + y) * line + x0];
                if (raw.bits == 16) {
                    for (std::size_t x = 0; x < shown; ++x) to[x] = uint16_t(raw.little ? p[x * 2] | p[x * 2 + 1] << 8 : p[x * 2] << 8 | p[x * 2 + 1]);
                    continue;
                }
                uint32_t held = 0, count = 0;  // the high bits first, whatever the file's order
                for (std::size_t x = 0, at = 0; x < shown; ++x) {
                    while (count < raw.bits) {
                        held = held << 8 | p[at++];
                        count += 8;
                    }
                    count -= raw.bits;
                    to[x] = uint16_t(held >> count & ((1u << raw.bits) - 1));
                }
            }
        } catch (const std::bad_alloc&) {
            ok = false;
        }
    });
    return ok;
}

bool develop(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) {
    out = {};
    Raw raw;
    if (!read_layout(d, n, raw)) {
        if (why) *why = "DNG: a raw picture of a kind that is not read";
        return false;
    }
    try {
        std::vector<uint16_t> stored;
        if (!read_samples(d, raw, stored)) {
            if (why) *why = "DNG: the raw picture is broken";
            return false;
        }
        // In balance, the channel that needs the least left as it is: white is where the first is full.
        const double most = std::max({raw.neutral[0], raw.neutral[1], raw.neutral[2]});
        V3 gain;
        for (std::size_t c = 0; c < 3; ++c) gain[c] = most / raw.neutral[c];
        const std::size_t w = raw.right - raw.left, h = raw.bottom - raw.top, spp = raw.samples, line = std::size_t(raw.width) * spp;
        double black = 0;
        for (const double b : raw.black) black = std::max(black, b);
        for (const double v : raw.white) if (!(v > black)) {
            if (why) *why = "DNG: a black brighter than its white";
            return false;
        }
        const auto level = [&](std::size_t x, std::size_t y, std::size_t s, std::size_t colour) {
            uint32_t v = stored[(raw.top + y) * line + (raw.left + x) * spp + s];
            if (!raw.straight.empty()) v = raw.straight[std::min<std::size_t>(v, raw.straight.size() - 1)];
            double b = raw.black[(y % raw.black_h * raw.black_w + x % raw.black_w) * spp + s];
            if (x < raw.black_across.size()) b += raw.black_across[x];
            if (y < raw.black_down.size()) b += raw.black_down[y];
            return float(std::min(1.0, (v - b) / (raw.white[s] - b) * gain[colour]));
        };
        std::vector<float> full(w * h * 4);
        if (spp == 1) {
            std::vector<float> mosaic(w * h);
            on_threads(h, [&](std::size_t y) {
                for (std::size_t x = 0; x < w; ++x) mosaic[y * w + x] = level(x, y, 0, raw.pattern[y % 2 * 2 + x % 2]);
            });
            std::vector<uint16_t>().swap(stored);
            demosaic(mosaic.data(), w, h, raw.pattern, full.data());
        } else {
            on_threads(h, [&](std::size_t y) {
                for (std::size_t x = 0; x < w; ++x) {
                    for (std::size_t c = 0; c < 3; ++c) full[(y * w + x) * 4 + c] = std::max(0.f, level(x, y, c, c));
                    full[(y * w + x) * 4 + 3] = 1;
                }
            });
        }
        Matrix3 m = product(from_d50(ColorSpace::Srgb), raw.to_d50);
        for (double& v : m) v *= std::exp2(raw.exposure);
        out.width = int(raw.crop_w);
        out.height = int(raw.crop_h);
        out.channels = 4;
        out.pixels.resize(std::size_t(raw.crop_w) * raw.crop_h * 4);
        on_threads(raw.crop_h, [&](std::size_t y) {
            const float* p = &full[((raw.crop_y + y) * w + raw.crop_x) * 4];
            float* o = &out.pixels[y * raw.crop_w * 4];
            for (std::size_t x = 0; x < raw.crop_w; ++x, p += 4, o += 4) {
                for (std::size_t c = 0; c < 3; ++c) o[c] = float(m[c * 3] * p[0] + m[c * 3 + 1] * p[1] + m[c * 3 + 2] * p[2]);
                o[3] = 1;
            }
        });
        return true;
    } catch (const std::bad_alloc&) {
        out = {};
        if (why) *why = "DNG: not enough memory";
        return false;
    }
}

template <class Img>
bool develop_as(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    out = Img{};
    ImageF32 light;
    if (!develop(d, n, light, why)) return false;
    const std::size_t w = std::size_t(light.width), h = std::size_t(light.height);
    on_threads(h, [&](std::size_t y) {  // up to three quarters as it is, and the rest bent into what is left
        for (float *p = &light.pixels[y * w * 4], *end = p + w * 4; p < end; p += 4) {
            const float most = std::max({p[0], p[1], p[2]});
            if (most <= 1) continue;
            const float k = (0.75f + 0.25f * (1 - std::exp((0.75f - most) * 4))) / most;
            for (int c = 0; c < 3; ++c) p[c] *= k;
        }
    });
    out.width = light.width;
    out.height = light.height;
    out.channels = 4;
    out.pixels.resize(light.pixels.size());
    encode_colour(light.pixels.data(), out.pixels.data(), w, h, ColorSpace::Srgb);
    return true;
}

} // namespace

bool dng_sniff(const uint8_t* d, std::size_t n) {
    Raw raw;
    return read_layout(d, n, raw);
}

bool dng_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    Raw raw;
    if (!read_layout(d, n, raw)) return false;
    width = int(raw.crop_w);
    height = int(raw.crop_h);
    channels = 3;
    return true;
}

bool dng_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return develop_as(d, n, out, why); }
bool dng_decode_u16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) { return develop_as(d, n, out, why); }
bool dng_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return develop(d, n, out, why); }

} // namespace broimage::detail
