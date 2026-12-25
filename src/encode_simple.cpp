// TIFF, Radiance HDR, PFM, QOI, BMP, TGA and PNM, written (formats.h).

#include "broimage/formats.h"

#include "deflate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace broimage {

namespace {

using Bytes = std::vector<uint8_t>;

void le(Bytes& o, uint32_t v, int bytes) { for (int i = 0; i < bytes; ++i) o.push_back(uint8_t(v >> (8 * i))); }
void be(Bytes& o, uint32_t v, int bytes) { while (bytes-- > 0) o.push_back(uint8_t(v >> (8 * bytes))); }
void text(Bytes& o, const std::string& s) { o.insert(o.end(), s.begin(), s.end()); }

/// The pixels, once their shape has been found sound.
template <class T>
struct Rows {
    const T* pixels = nullptr;
    std::size_t w = 0, h = 0, channels = 0, step = 0;
    const T* row(std::size_t y) const { return pixels + y * step; }

    Rows(Bytes& out, const T* p, int width, int height, int count, int stride, std::initializer_list<int> allowed) {
        out.clear();
        if (!p || width <= 0 || height <= 0 || stride < 0 || std::find(allowed.begin(), allowed.end(), count) == allowed.end()) return;
        const std::size_t least = std::size_t(width) * std::size_t(count);
        if (stride && std::size_t(stride) < least) return;
        pixels = p;
        w = std::size_t(width);
        h = std::size_t(height);
        channels = std::size_t(count);
        step = stride ? std::size_t(stride) : least;
    }
    explicit operator bool() const { return pixels; }
};

template <class T>
bool tiff(Bytes& out, const T* pixels, int width, int height, int channels, int stride) {
    const Rows<T> in(out, pixels, width, height, channels, stride, {1, 2, 3, 4});
    if (!in) return false;
    constexpr bool kReal = std::is_same_v<T, float>;
    const std::size_t row = in.w * in.channels * sizeof(T), many = std::clamp<std::size_t>((std::size_t(1) << 20) / row, 1, in.h);
    out = {'I', 'I', 42, 0, 0, 0, 0, 0};
    std::vector<uint32_t> at, size;
    Bytes strip;
    for (std::size_t y0 = 0; y0 < in.h; y0 += many) {
        strip.clear();
        for (std::size_t y = y0; y < std::min(in.h, y0 + many); ++y) {
            const T* p = in.row(y);
            for (std::size_t i = 0; i < in.w * in.channels; ++i) {
                uint32_t v = 0;
                if constexpr (kReal) std::memcpy(&v, &p[i], 4);
                else v = uint32_t(p[i]) - (i >= in.channels ? uint32_t(p[i - in.channels]) : 0u);
                le(strip, v, int(sizeof(T)));
            }
        }
        const Bytes z = detail::deflated(strip.data(), strip.size());
        if (z.empty() || out.size() + z.size() > 0xFFF00000u) {
            out.clear();
            return false;
        }
        at.push_back(uint32_t(out.size()));
        size.push_back(uint32_t(z.size()));
        out.insert(out.end(), z.begin(), z.end());
    }
    if (out.size() & 1) out.push_back(0);

    struct Entry { uint32_t tag, type; std::vector<uint32_t> v; };  // 3 a short, 4 a long
    const bool alpha = in.channels == 2 || in.channels == 4;
    std::vector<Entry> all{{256, 4, {uint32_t(in.w)}},
                           {257, 4, {uint32_t(in.h)}},
                           {258, 3, std::vector<uint32_t>(in.channels, uint32_t(sizeof(T) * 8))},
                           {259, 3, {8}},
                           {262, 3, {in.channels > 2 ? 2u : 1u}},
                           {273, 4, at},
                           {277, 3, {uint32_t(in.channels)}},
                           {278, 4, {uint32_t(many)}},
                           {279, 4, size},
                           {284, 3, {1}},
                           {317, 3, {kReal ? 1u : 2u}}};
    if (alpha) all.push_back({338, 3, {2}});
    all.push_back({339, 3, std::vector<uint32_t>(in.channels, kReal ? 3u : 1u)});
    std::vector<uint32_t> places;
    for (const Entry& e : all) {  // what does not fit an entry's four bytes goes before the directory
        const int bytes = e.type == 3 ? 2 : 4;
        places.push_back(uint32_t(out.size()));
        if (e.v.size() * std::size_t(bytes) > 4) {
            for (const uint32_t v : e.v) le(out, v, bytes);
            if (out.size() & 1) out.push_back(0);
        }
    }
    const uint32_t directory = uint32_t(out.size());
    for (int i = 0; i < 4; ++i) out[std::size_t(4 + i)] = uint8_t(directory >> (8 * i));
    le(out, uint32_t(all.size()), 2);
    for (std::size_t i = 0; i < all.size(); ++i) {
        const Entry& e = all[i];
        const int bytes = e.type == 3 ? 2 : 4;
        le(out, e.tag, 2);
        le(out, e.type, 2);
        le(out, uint32_t(e.v.size()), 4);
        if (e.v.size() * std::size_t(bytes) > 4) {
            le(out, places[i], 4);
        } else {
            for (const uint32_t v : e.v) le(out, v, bytes);
            le(out, 0, 4 - bytes * int(e.v.size()));
        }
    }
    le(out, 0, 4);
    return true;
}

template <class T>
bool pnm(Bytes& out, const T* pixels, int width, int height, int channels, int stride) {
    const Rows<T> in(out, pixels, width, height, channels, stride, {1, 2, 3, 4});
    if (!in) return false;
    const std::string w = std::to_string(width), h = std::to_string(height), most = sizeof(T) == 1 ? "255" : "65535";
    if (channels == 1 || channels == 3) text(out, (channels == 1 ? "P5\n" : "P6\n") + w + " " + h + "\n" + most + "\n");
    else text(out, "P7\nWIDTH " + w + "\nHEIGHT " + h + "\nDEPTH " + std::to_string(channels) + "\nMAXVAL " + most + "\nTUPLTYPE " +
                       (channels == 2 ? "GRAYSCALE_ALPHA" : "RGB_ALPHA") + "\nENDHDR\n");
    for (std::size_t y = 0; y < in.h; ++y) for (std::size_t i = 0; i < in.w * in.channels; ++i) be(out, in.row(y)[i], int(sizeof(T)));
    return true;
}

} // namespace

bool encode_tiff_memory(Bytes& out, const uint8_t* pixels, int width, int height, int channels, int stride) { return tiff(out, pixels, width, height, channels, stride); }
bool encode_tiff_memory(Bytes& out, const uint16_t* pixels, int width, int height, int channels, int stride) { return tiff(out, pixels, width, height, channels, stride); }
bool encode_tiff_memory(Bytes& out, const float* pixels, int width, int height, int channels, int stride) { return tiff(out, pixels, width, height, channels, stride); }
bool encode_pnm_memory(Bytes& out, const uint8_t* pixels, int width, int height, int channels, int stride) { return pnm(out, pixels, width, height, channels, stride); }
bool encode_pnm_memory(Bytes& out, const uint16_t* pixels, int width, int height, int channels, int stride) { return pnm(out, pixels, width, height, channels, stride); }

bool encode_hdr_memory(Bytes& out, const float* pixels, int width, int height, int channels, int stride) {
    const Rows<float> in(out, pixels, width, height, channels, stride, {3, 4});
    if (!in) return false;
    text(out, "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " + std::to_string(height) + " +X " + std::to_string(width) + "\n");
    const bool packed = in.w >= 8 && in.w < 32768;
    Bytes row(in.w * 4);
    for (std::size_t y = 0; y < in.h; ++y) {
        const float* p = in.row(y);
        for (std::size_t x = 0; x < in.w; ++x, p += channels) {
            float c[3];
            for (int k = 0; k < 3; ++k) c[k] = p[k] > 0 ? std::min(p[k], 1e38f) : 0.f;
            int e = 0;
            const float most = std::max({c[0], c[1], c[2]}), scale = most < 1e-32f ? 0.f : std::frexp(most, &e) * 256.f / most;
            for (std::size_t k = 0; k < 3; ++k) row[k * in.w + x] = uint8_t(c[k] * scale);
            row[3 * in.w + x] = scale > 0 ? uint8_t(e + 128) : 0;
        }
        if (!packed) {
            for (std::size_t x = 0; x < in.w; ++x) for (std::size_t k = 0; k < 4; ++k) out.push_back(row[k * in.w + x]);
            continue;
        }
        be(out, 0x0202, 2);
        be(out, uint32_t(in.w), 2);
        for (std::size_t k = 0; k < 4; ++k) {
            const uint8_t* v = &row[k * in.w];
            for (std::size_t i = 0; i < in.w;) {
                const auto run_at = [&](std::size_t from) {
                    std::size_t n = 1;
                    while (from + n < in.w && n < 127 && v[from + n] == v[from]) ++n;
                    return n;
                };
                if (const std::size_t run = run_at(i); run > 2) {
                    out.push_back(uint8_t(128 + run));
                    out.push_back(v[i]);
                    i += run;
                    continue;
                }
                std::size_t end = i + 1;
                while (end < in.w && end - i < 128 && run_at(end) < 3) ++end;
                out.push_back(uint8_t(end - i));
                out.insert(out.end(), v + i, v + end);
                i = end;
            }
        }
    }
    return true;
}

bool encode_pfm_memory(Bytes& out, const float* pixels, int width, int height, int channels, int stride) {
    const Rows<float> in(out, pixels, width, height, channels, stride, {1, 3, 4});
    if (!in) return false;
    text(out, (channels == 1 ? "Pf\n" : "PF\n") + std::to_string(width) + " " + std::to_string(height) + "\n-1.0\n");
    for (std::size_t y = in.h; y-- > 0;)
        for (std::size_t x = 0; x < in.w; ++x)
            for (std::size_t k = 0; k < (channels == 1 ? 1u : 3u); ++k) {
                uint32_t v;
                std::memcpy(&v, &in.row(y)[x * in.channels + k], 4);
                le(out, v, 4);
            }
    return true;
}

bool encode_qoi_memory(Bytes& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    const Rows<uint8_t> in(out, pixels, width, height, channels, stride, {3, 4});
    if (!in) return false;
    text(out, "qoif");
    be(out, uint32_t(width), 4);
    be(out, uint32_t(height), 4);
    out.push_back(uint8_t(channels));
    out.push_back(0);
    std::array<std::array<uint8_t, 4>, 64> seen{};
    std::array<uint8_t, 4> before{0, 0, 0, 255};
    uint32_t run = 0;
    const auto end_run = [&] {
        if (run) out.push_back(uint8_t(0xC0 | (run - 1)));
        run = 0;
    };
    for (std::size_t y = 0; y < in.h; ++y)
        for (std::size_t x = 0; x < in.w; ++x) {
            const uint8_t* s = in.row(y) + x * in.channels;
            const std::array<uint8_t, 4> p{s[0], s[1], s[2], channels == 4 ? s[3] : uint8_t(255)};
            if (p == before) {
                if (++run == 62) end_run();
                continue;
            }
            end_run();
            const std::size_t slot = (p[0] * 3u + p[1] * 5u + p[2] * 7u + p[3] * 11u) % 64;
            const int r = int8_t(p[0] - before[0]), g = int8_t(p[1] - before[1]), b = int8_t(p[2] - before[2]);
            if (seen[slot] == p) {
                out.push_back(uint8_t(slot));
            } else if (p[3] != before[3]) {
                out.push_back(0xFF);
                out.insert(out.end(), p.begin(), p.end());
            } else if (r >= -2 && r < 2 && g >= -2 && g < 2 && b >= -2 && b < 2) {
                out.push_back(uint8_t(0x40 | (r + 2) << 4 | (g + 2) << 2 | (b + 2)));
            } else if (g >= -32 && g < 32 && r - g >= -8 && r - g < 8 && b - g >= -8 && b - g < 8) {
                out.push_back(uint8_t(0x80 | (g + 32)));
                out.push_back(uint8_t((r - g + 8) << 4 | (b - g + 8)));
            } else {
                out.push_back(0xFE);
                out.insert(out.end(), p.begin(), p.begin() + 3);
            }
            seen[slot] = before = p;
        }
    end_run();
    out.insert(out.end(), {0, 0, 0, 0, 0, 0, 0, 1});
    return true;
}

bool encode_bmp_memory(Bytes& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    const Rows<uint8_t> in(out, pixels, width, height, channels, stride, {1, 3, 4});
    if (!in) return false;
    const std::size_t pad = (4 - in.w * in.channels % 4) % 4, size = (in.w * in.channels + pad) * in.h;
    const uint32_t head = channels == 4 ? 108 : 40, table = channels == 1 ? 1024 : 0, start = 14 + head + table;
    if (size > 0x7FFF0000u) return false;
    text(out, "BM");
    le(out, uint32_t(start + size), 4);
    le(out, 0, 4);
    le(out, start, 4);
    le(out, head, 4);
    le(out, uint32_t(width), 4);
    le(out, uint32_t(height), 4);
    le(out, 1, 2);
    le(out, uint32_t(channels * 8), 2);
    le(out, channels == 4 ? 3 : 0, 4);
    le(out, uint32_t(size), 4);
    le(out, 2835, 4);
    le(out, 2835, 4);
    le(out, channels == 1 ? 256 : 0, 4);
    le(out, 0, 4);
    if (channels == 4) {  // where each colour lies, and that they are sRGB
        for (const uint32_t mask : {0x00FF0000u, 0x0000FF00u, 0x000000FFu, 0xFF000000u, 0x73524742u}) le(out, mask, 4);
        out.resize(14 + head, 0);
    }
    if (channels == 1) for (uint32_t i = 0; i < 256; ++i) le(out, i * 0x010101u, 4);
    for (std::size_t y = in.h; y-- > 0;) {
        const uint8_t* p = in.row(y);
        for (std::size_t x = 0; x < in.w; ++x, p += channels) {
            if (channels == 1) {
                out.push_back(p[0]);
                continue;
            }
            out.insert(out.end(), {p[2], p[1], p[0]});
            if (channels == 4) out.push_back(p[3]);
        }
        out.resize(out.size() + pad, 0);
    }
    return true;
}

bool encode_tga_memory(Bytes& out, const uint8_t* pixels, int width, int height, int channels, int stride) {
    const Rows<uint8_t> in(out, pixels, width, height, channels, stride, {1, 3, 4});
    if (!in || width > 65535 || height > 65535) return false;
    out = {0, 0, uint8_t(channels == 1 ? 11 : 10), 0, 0, 0, 0, 0, 0, 0, 0, 0};
    le(out, uint32_t(width), 2);
    le(out, uint32_t(height), 2);
    out.push_back(uint8_t(channels * 8));
    out.push_back(uint8_t(0x20 | (channels == 4 ? 8 : 0)));  // the top row first
    const std::size_t n = in.channels;
    const auto put = [&](const uint8_t* p) {
        if (n == 1) out.push_back(p[0]);
        else out.insert(out.end(), {p[2], p[1], p[0]});
        if (n == 4) out.push_back(p[3]);
    };
    for (std::size_t y = 0; y < in.h; ++y) {
        const uint8_t* row = in.row(y);
        const auto same = [&](std::size_t a, std::size_t b) { return !std::memcmp(row + a * n, row + b * n, n); };
        for (std::size_t x = 0; x < in.w;) {
            std::size_t end = x + 1;
            while (end < in.w && end - x < 128 && same(x, end)) ++end;
            if (end - x > 1) {
                out.push_back(uint8_t(0x80 | (end - x - 1)));
                put(row + x * n);
            } else {
                while (end < in.w && end - x < 128 && !(end + 1 < in.w && same(end, end + 1))) ++end;
                out.push_back(uint8_t(end - x - 1));
                for (std::size_t i = x; i < end; ++i) put(row + i * n);
            }
            x = end;
        }
    }
    return true;
}

} // namespace broimage
