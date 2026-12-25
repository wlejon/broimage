// QOI and the PNM family (decode_simple.h).

#include "decode_simple.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace broimage::detail {

namespace {

bool refuse(std::string* why, const char* what) {
    if (why) *why = what;
    return false;
}

float light(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }
float srgb(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }

uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }

bool qoi_size(const uint8_t* d, std::size_t n, uint32_t& w, uint32_t& h) {
    if (!qoi_sniff(d, n)) return false;
    w = be32(d + 4);
    h = be32(d + 8);
    // One byte stands for 62 pixels at most.
    return w && h && w < 1u << 30 && h < 1u << 30 && uint64_t(w) * h <= uint64_t(n) * 62 && (d[12] == 3 || d[12] == 4);
}

struct Pnm {
    uint32_t w = 0, h = 0, channels = 1, most = 255;
    bool text = false, bits = false, real = false, little = false;
    std::size_t at = 0;
};

/// The next word of a header; what follows a # is not read.
std::string word(const uint8_t* d, std::size_t n, std::size_t& at) {
    std::string s;
    for (; at < n; ++at) {
        const uint8_t c = d[at];
        if (c == '#' && s.empty()) {
            while (at < n && d[at] != '\n') ++at;
            if (at == n) break;
        } else if (c <= ' ') {
            if (!s.empty()) break;
        } else {
            if (s.size() > 63) break;
            s += char(c);
        }
    }
    return s;
}

bool read_pnm(const uint8_t* d, std::size_t n, Pnm& p) {
    if (!pnm_sniff(d, n)) return false;
    const char kind = char(d[1]);
    std::size_t at = 2;
    const auto number = [&](uint32_t& v) {
        const std::string s = word(d, n, at);
        if (s.empty() || s.size() > 9 || s.find_first_not_of("0123456789") != std::string::npos) return false;
        v = uint32_t(std::strtoul(s.c_str(), nullptr, 10));
        return true;
    };
    if (kind == '7') {
        for (;;) {
            const std::string key = word(d, n, at);
            if (key == "ENDHDR") break;
            if (key == "TUPLTYPE") word(d, n, at);
            else if (!number(key == "WIDTH" ? p.w : key == "HEIGHT" ? p.h : key == "DEPTH" ? p.channels : p.most) || (key != "WIDTH" && key != "HEIGHT" && key != "DEPTH" && key != "MAXVAL"))
                return false;
        }
    } else if (kind == 'F' || kind == 'f') {
        p.real = true;
        p.channels = kind == 'F' ? 3 : 1;
        if (!number(p.w) || !number(p.h)) return false;
        const std::string scale = word(d, n, at);
        if (scale.empty()) return false;
        p.little = scale[0] == '-';
    } else {
        const int k = kind - '0';
        p.text = k <= 3;
        p.bits = k == 1 || k == 4;
        p.channels = k == 3 || k == 6 ? 3 : 1;
        if (!number(p.w) || !number(p.h) || (!p.bits && !number(p.most))) return false;
        if (p.bits) p.most = 1;
    }
    p.at = at + 1;  // one space after the last word
    if (!p.w || !p.h || p.w > 1u << 28 || p.h > 1u << 28 || !p.most || p.most > 65535 || p.channels < 1 || p.channels > 4) return false;
    const uint64_t samples = uint64_t(p.w) * p.h * p.channels;
    const uint64_t bytes = p.real ? samples * 4 : p.text ? samples * (p.bits ? 1 : 2) - 1 : p.bits ? uint64_t((p.w + 7) / 8) * p.h : samples * (p.most > 255 ? 2 : 1);
    return p.at <= n && bytes <= n - p.at;
}

template <class T, class Img>
bool pnm_as(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    Pnm p;
    if (!read_pnm(d, n, p)) return refuse(why, "PNM: a broken header, or data that ends too soon");
    out.width = int(p.w);
    out.height = int(p.h);
    out.channels = 4;
    out.pixels.resize(std::size_t(p.w) * p.h * 4);
    std::size_t at = p.at;
    const std::size_t row_bytes = p.bits ? (std::size_t(p.w) + 7) / 8 : 0;
    for (uint32_t y = 0; y < p.h; ++y)
        for (uint32_t x = 0; x < p.w; ++x) {
            float c[4] = {0, 0, 0, 1};
            for (uint32_t k = 0; k < p.channels; ++k) {
                uint32_t v = 0;
                if (p.real) {  // the lowest row first
                    const uint8_t* s = d + p.at + ((std::size_t(p.h - 1 - y) * p.w + x) * p.channels + k) * 4;
                    v = p.little ? uint32_t(s[0]) | uint32_t(s[1]) << 8 | uint32_t(s[2]) << 16 | uint32_t(s[3]) << 24 : be32(s);
                    std::memcpy(&c[k], &v, 4);
                    continue;
                }
                if (p.text) {
                    while (at < n && (d[at] < '0' || d[at] > '9')) {
                        if (d[at] == '#') while (at < n && d[at] != '\n') ++at;
                        else ++at;
                    }
                    if (at >= n) return refuse(why, "PNM: the data ends too soon");
                    if (p.bits) v = d[at++] - '0';
                    else for (; at < n && d[at] >= '0' && d[at] <= '9'; ++at) v = std::min(v * 10 + (d[at] - '0'), 65536u);
                } else if (p.bits) {
                    v = d[p.at + y * row_bytes + x / 8] >> (7 - x % 8) & 1;
                } else if (p.most > 255) {
                    v = uint32_t(d[at]) << 8 | d[at + 1];
                    at += 2;
                } else {
                    v = d[at++];
                }
                if (p.bits) v = !v;  // 1 is black
                c[k] = float(std::min(v, p.most)) / float(p.most);
            }
            if (p.channels < 3) {
                if (p.channels == 2) c[3] = c[1];
                c[1] = c[2] = c[0];
            }
            T* o = &out.pixels[(std::size_t(y) * p.w + x) * 4];
            for (int k = 0; k < 4; ++k) {
                if constexpr (std::is_same_v<T, float>) {
                    o[k] = k < 3 && !p.real ? light(c[k]) : c[k];
                } else {
                    float v = c[k] > 0 ? std::min(c[k], 1.f) : 0.f;
                    if (p.real && k < 3) v = srgb(v);
                    o[k] = T(v * (std::is_same_v<T, uint8_t> ? 255.f : 65535.f) + 0.5f);
                }
            }
        }
    return true;
}

} // namespace

bool qoi_sniff(const uint8_t* d, std::size_t n) { return d && n >= 14 && !std::memcmp(d, "qoif", 4); }

bool qoi_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    uint32_t w = 0, h = 0;
    if (!qoi_size(d, n, w, h)) return false;
    width = int(w);
    height = int(h);
    channels = d[12];
    return true;
}

bool qoi_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    uint32_t w = 0, h = 0;
    if (!qoi_size(d, n, w, h)) return refuse(why, "QOI: a broken header, or data that ends too soon");
    out.width = int(w);
    out.height = int(h);
    out.channels = 4;
    out.pixels.resize(std::size_t(w) * h * 4);
    std::array<std::array<uint8_t, 4>, 64> seen{};
    std::array<uint8_t, 4> p{0, 0, 0, 255};
    uint32_t run = 0;
    std::size_t at = 14;
    for (std::size_t i = 0; i < out.pixels.size(); i += 4) {
        if (run) {
            --run;
        } else {
            if (at >= n) return refuse(why, "QOI: the data ends too soon");
            const uint8_t b = d[at++];
            const std::size_t more = b == 0xFF ? 4 : b == 0xFE ? 3 : b >> 6 == 2 ? 1 : 0;
            if (more > n - at) return refuse(why, "QOI: the data ends too soon");
            if (b >= 0xFE) {
                std::copy_n(d + at, more, p.begin());
            } else if (b >> 6 == 0) {
                p = seen[b];
            } else if (b >> 6 == 1) {
                p[0] = uint8_t(p[0] + (b >> 4 & 3) - 2);
                p[1] = uint8_t(p[1] + (b >> 2 & 3) - 2);
                p[2] = uint8_t(p[2] + (b & 3) - 2);
            } else if (b >> 6 == 2) {
                const int g = (b & 63) - 32;
                p[0] = uint8_t(p[0] + g - 8 + (d[at] >> 4));
                p[1] = uint8_t(p[1] + g);
                p[2] = uint8_t(p[2] + g - 8 + (d[at] & 15));
            } else {
                run = b & 63;
            }
            at += more;
            seen[(p[0] * 3u + p[1] * 5u + p[2] * 7u + p[3] * 11u) % 64] = p;
        }
        std::copy(p.begin(), p.end(), &out.pixels[i]);
    }
    return true;
}

bool pnm_sniff(const uint8_t* d, std::size_t n) {
    return d && n >= 8 && d[0] == 'P' && ((d[1] >= '1' && d[1] <= '7') || d[1] == 'F' || d[1] == 'f') && (d[2] == '#' || (d[2] >= 9 && d[2] <= 13) || d[2] == ' ');
}

bool pnm_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    Pnm p;
    if (!read_pnm(d, n, p)) return false;
    width = int(p.w);
    height = int(p.h);
    channels = p.channels == 2 ? 4 : int(p.channels);
    return true;
}

bool pnm_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return pnm_as<uint8_t>(d, n, out, why); }
bool pnm_decode_u16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) { return pnm_as<uint16_t>(d, n, out, why); }
bool pnm_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return pnm_as<float>(d, n, out, why); }

} // namespace broimage::detail
