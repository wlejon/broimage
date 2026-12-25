// OpenEXR's DWAA and DWAB (exr_codecs.h): colours in blocks of 8x8 under a
// cosine transform, red, green and blue of a layer as luma and chroma; alpha
// in runs; what is neither deflated.

#include "exr_codecs.h"

#include "half.h"
#include "tiff_codecs.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <numbers>

namespace broimage::detail {

namespace {

enum Scheme : uint8_t { Unknown, Lossy, Runs };

struct Rule {
    std::string suffix;
    uint32_t type;
    Scheme scheme;
    int colour;       // 0 red, 1 green, 2 blue, -1 none of them
    bool any_case;
};

std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}

/// Of files older than the second version, which do not tell theirs.
std::vector<Rule> old_rules() {
    std::vector<Rule> out;
    struct Name { const char* suffix; int colour; };
    for (const Name n : {Name{"r", 0}, Name{"red", 0}, Name{"g", 1}, Name{"grn", 1}, Name{"green", 1}, Name{"b", 2}, Name{"blu", 2}, Name{"blue", 2},
                         Name{"y", -1}, Name{"by", -1}, Name{"ry", -1}})
        for (const uint32_t type : {1u, 2u}) out.push_back({n.suffix, type, Lossy, n.colour, true});
    for (const uint32_t type : {0u, 1u, 2u}) out.push_back({"a", type, Runs, -1, true});
    return out;
}

const std::vector<uint16_t>& to_linear() {
    static const auto table = [] {
        std::vector<uint16_t> t(65536, 0);
        for (uint32_t i = 1; i < 65536; ++i) {
            const float v = half_to_float(uint16_t(i)), size = std::fabs(v);
            if (!std::isfinite(v)) continue;
            const float light = size <= 1 ? std::pow(size, 2.2f) : std::pow(9.02501329f, size - 1);
            t[i] = float_to_half(std::copysign(light, v));
        }
        return t;
    }();
    return table;
}

/// Back from its frequencies, a row of the lowest across first.
void inverse(float* v) {
    static const auto table = [] {
        std::array<std::array<float, 8>, 8> t{};
        for (std::size_t k = 0; k < 8; ++k)
            for (std::size_t x = 0; x < 8; ++x)
                t[k][x] = float((k ? 0.5 : std::numbers::sqrt2 / 4) * std::cos((2 * double(x) + 1) * double(k) * std::numbers::pi / 16));
        return t;
    }();
    float rows[64];
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x) {
            float s = 0;
            for (std::size_t k = 0; k < 8; ++k) s += v[y * 8 + k] * table[k][x];
            rows[y * 8 + x] = s;
        }
    for (std::size_t y = 0; y < 8; ++y)
        for (std::size_t x = 0; x < 8; ++x) {
            float s = 0;
            for (std::size_t k = 0; k < 8; ++k) s += rows[k * 8 + x] * table[k][y];
            v[y * 8 + x] = s;
        }
}

struct Numbers {
    const std::vector<uint16_t>& all;
    std::size_t at = 0;
    bool next(uint16_t& v) {
        if (at >= all.size()) return false;
        v = all[at++];
        return true;
    }
};

/// One channel, or a layer's three, into their places in `whole`.
bool lossy(Numbers& ac, Numbers& dc, const std::vector<const ExrSpan*>& spans, const std::vector<uint8_t*>& to) {
    static constexpr uint8_t kZigzag[64] = {
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
    const std::size_t w = spans[0]->w, h = spans[0]->h, across = (w + 7) / 8, down = (h + 7) / 8, blocks = across * down, many = spans.size();
    if (dc.all.size() - dc.at < blocks * many) return false;
    const uint16_t* const first = dc.all.data() + dc.at;
    dc.at += blocks * many;
    const std::vector<uint16_t>& light = to_linear();
    const bool plain = many == 1 && spans[0]->perceptual;
    float v[3][64];
    for (std::size_t block = 0; block < blocks; ++block) {
        for (std::size_t c = 0; c < many; ++c) {
            std::fill_n(v[c], 64, 0.f);
            v[c][0] = half_to_float(first[c * blocks + block]);
            bool flat = true;
            for (std::size_t k = 1; k < 64;) {
                uint16_t t;
                if (!ac.next(t)) return false;
                if (t == 0xFF00) break;
                if (t >> 8 == 0xFF) {
                    k += t & 0xFF;
                    continue;
                }
                v[c][kZigzag[k++]] = half_to_float(t);
                flat = false;
            }
            if (flat) std::fill_n(v[c], 64, v[c][0] / 8);
            else inverse(v[c]);
        }
        if (many == 3)
            for (std::size_t i = 0; i < 64; ++i) {
                const float y = v[0][i], cb = v[1][i], cr = v[2][i];
                v[0][i] = y + 1.5747f * cr;
                v[1][i] = y - 0.1873f * cb - 0.4682f * cr;
                v[2][i] = y + 1.8556f * cb;
            }
        const std::size_t x0 = block % across * 8, y0 = block / across * 8;
        for (std::size_t c = 0; c < many; ++c)
            for (std::size_t y = y0; y < std::min(h, y0 + 8); ++y)
                for (std::size_t x = x0; x < std::min(w, x0 + 8); ++x) {
                    uint16_t half = float_to_half(v[c][(y - y0) * 8 + x - x0]);
                    if (!plain) half = light[half];
                    if (spans[c]->type == 1) {
                        uint8_t* p = to[c] + (y * w + x) * 2;
                        p[0] = uint8_t(half);
                        p[1] = uint8_t(half >> 8);
                    } else {
                        const float f = half_to_float(half);
                        uint32_t bits;
                        std::memcpy(&bits, &f, 4);
                        uint8_t* p = to[c] + (y * w + x) * 4;
                        for (int k = 0; k < 4; ++k) p[k] = uint8_t(bits >> (8 * k));
                    }
                }
    }
    return true;
}

} // namespace

bool exr_dwa(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size) {
    enum { Version, UnknownRaw, UnknownPacked, AcPacked, DcPacked, RunsPacked, RunsUnpacked, RunsRaw, AcCount, DcCount, AcKind, Fields };
    if (n < Fields * 8) return false;
    std::array<uint64_t, Fields> head{};
    for (std::size_t i = 0; i < Fields * 8; ++i) head[i / 8] |= uint64_t(src[i]) << (i % 8 * 8);
    src += Fields * 8;
    n -= Fields * 8;

    std::vector<Rule> rules;
    if (head[Version] < 2) {
        rules = old_rules();
    } else {
        if (n < 2) return false;
        const std::size_t told = src[0] | std::size_t(src[1]) << 8;
        if (told < 2 || told > n) return false;
        for (std::size_t at = 2; at < told;) {
            const auto end = std::find(src + at, src + told, uint8_t(0));
            if (src + told - end < 3) return false;
            const uint8_t how = end[1], scheme = how >> 2 & 3;
            if (scheme > Runs || how >> 4 > 3 || end[2] > 2) return false;
            rules.push_back({std::string(src + at, end), end[2], Scheme(scheme), int(how >> 4) - 1, (how & 1) != 0});
            at = std::size_t(end - src) + 3;
        }
        src += told;
        n -= told;
    }

    // The four parts, none of them more than the chunk could hold.
    const uint64_t most = uint64_t(size) * 2 + 4096;
    for (const auto i : {UnknownRaw, UnknownPacked, AcPacked, DcPacked, RunsPacked, RunsUnpacked, RunsRaw, AcCount, DcCount})
        if (head[i] > (i == UnknownPacked || i == AcPacked || i == DcPacked || i == RunsPacked ? uint64_t(n) : most)) return false;
    if (head[UnknownPacked] + head[AcPacked] + head[DcPacked] + head[RunsPacked] > n) return false;
    const auto words = [](const std::vector<uint8_t>& b) {
        std::vector<uint16_t> v(b.size() / 2);
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = uint16_t(b[i * 2] | b[i * 2 + 1] << 8);
        return v;
    };
    const auto take = [&](std::size_t bytes) {
        const uint8_t* p = src;
        src += bytes;
        return p;
    };
    std::vector<uint8_t> unknown(static_cast<std::size_t>(head[UnknownRaw]));
    const uint8_t* p = take(std::size_t(head[UnknownPacked]));
    if (!unknown.empty() && !tiff_inflate(p, std::size_t(head[UnknownPacked]), unknown.data(), unknown.size())) return false;
    std::vector<uint16_t> ac_all(static_cast<std::size_t>(head[AcCount]));
    p = take(std::size_t(head[AcPacked]));
    if (!ac_all.empty()) {
        if (head[AcKind] == 0) {
            if (!exr_unhuffman(p, std::size_t(head[AcPacked]), ac_all)) return false;
        } else {
            std::vector<uint8_t> b(ac_all.size() * 2);
            if (head[AcKind] != 1 || !tiff_inflate(p, std::size_t(head[AcPacked]), b.data(), b.size())) return false;
            ac_all = words(b);
        }
    }
    std::vector<uint8_t> dc_bytes(std::size_t(head[DcCount]) * 2);
    p = take(std::size_t(head[DcPacked]));
    if (!dc_bytes.empty() && !exr_zip(p, std::size_t(head[DcPacked]), dc_bytes.data(), dc_bytes.size())) return false;
    const std::vector<uint16_t> dc_all = words(dc_bytes);
    std::vector<uint8_t> runs;
    p = take(std::size_t(head[RunsPacked]));
    if (head[RunsRaw]) {
        std::vector<uint8_t> b(static_cast<std::size_t>(head[RunsUnpacked]));
        if (b.empty() || !tiff_inflate(p, std::size_t(head[RunsPacked]), b.data(), b.size()) || !exr_unrun(b.data(), b.size(), runs, std::size_t(head[RunsRaw]))) return false;
    }

    // What each channel is, by the end of its name, and which make a layer's colours.
    const std::size_t count = chunk.channels.size();
    std::vector<Scheme> scheme(count, Unknown);
    std::vector<std::size_t> start(count);
    std::map<std::string, std::array<int, 3>> layers;
    std::size_t all = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const ExrSpan& s = chunk.channels[i];
        start[i] = all;
        all += std::size_t(s.w) * s.h * (s.type == 1 ? 2 : 4);
        const std::size_t dot = s.name.rfind('.');
        const std::string suffix = dot == std::string::npos ? s.name : s.name.substr(dot + 1), layer = dot == std::string::npos ? "" : s.name.substr(0, dot);
        for (const Rule& r : rules) {
            if (r.type != s.type || (r.any_case ? lower(suffix) : suffix) != r.suffix) continue;
            scheme[i] = r.scheme;
            if (r.colour >= 0) layers.try_emplace(layer, std::array<int, 3>{-1, -1, -1}).first->second[std::size_t(r.colour)] = int(i);
        }
    }
    if (all != size) return false;
    std::vector<uint8_t> whole(size);
    Numbers ac{ac_all}, dc{dc_all};
    std::vector<bool> done(count, false);
    for (const auto& [layer, set] : layers) {
        if (set[0] < 0 || set[1] < 0 || set[2] < 0) continue;
        std::vector<const ExrSpan*> spans;
        std::vector<uint8_t*> to;
        for (const int i : set) {
            spans.push_back(&chunk.channels[std::size_t(i)]);
            to.push_back(whole.data() + start[std::size_t(i)]);
        }
        if (spans[0]->w != spans[1]->w || spans[0]->w != spans[2]->w || spans[0]->h != spans[1]->h || spans[0]->h != spans[2]->h) continue;
        if (!lossy(ac, dc, spans, to)) return false;
        for (const int i : set) done[std::size_t(i)] = true;
    }
    std::size_t unknown_at = 0, runs_at = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (done[i]) continue;
        const ExrSpan& s = chunk.channels[i];
        const std::size_t samples = std::size_t(s.w) * s.h, each = s.type == 1 ? 2 : 4;
        uint8_t* to = whole.data() + start[i];
        if (scheme[i] == Lossy) {
            if (s.type == 0 || (samples && !lossy(ac, dc, {&s}, {to}))) return false;
        } else if (scheme[i] == Runs) {
            if (samples * each > runs.size() - runs_at) return false;
            for (std::size_t k = 0; k < each; ++k)
                for (std::size_t j = 0; j < samples; ++j) to[j * each + k] = runs[runs_at + k * samples + j];
            runs_at += samples * each;
        } else {
            if (samples * each > unknown.size() - unknown_at) return false;
            std::copy_n(unknown.begin() + std::ptrdiff_t(unknown_at), samples * each, to);
            unknown_at += samples * each;
        }
    }
    exr_interleave(chunk, whole.data(), dst);
    return true;
}

} // namespace broimage::detail
