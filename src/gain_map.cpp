// Gain maps found and applied (gain_map.h).

#include "gain_map.h"

#include "broimage/exif.h"
#include "decode_heif.h"
#include "decode_jpeg.h"
#include "heif_parse.h"
#include "jpeg_format.h"
#include "jxl_frame.h"
#include "parallel.h"
#include "tiff_ifd.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace broimage::detail {

namespace {

constexpr char kIso[] = "urn:iso:std:iso:ts:21496:-1";
constexpr char kXmp[] = "http://ns.adobe.com/xap/1.0/";

/// What the segments before a JPEG's scans say.
struct Said {
    std::string xmp;
    std::vector<uint8_t> iso;
    bool has_iso = false;
    std::size_t scan = 0;  // where its first scan is
};

Said listen(const uint8_t* d, std::size_t n, std::size_t from) {
    Said out;
    for (std::size_t at = from + 2; at < n;) {
        const int marker = jpeg::nextMarker(d, n, at);
        if (marker == 0xDA) out.scan = at;
        if (marker == 0xDA || marker == 0xD9 || n - at < 2) break;
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) continue;
        const std::size_t size = std::size_t(d[at]) << 8 | d[at + 1];
        if (size < 2 || size > n - at) break;
        const uint8_t* body = d + at + 2;
        const std::size_t length = size - 2;
        if (marker == 0xE1 && length > sizeof kXmp && !std::memcmp(body, kXmp, sizeof kXmp))
            out.xmp.append(reinterpret_cast<const char*>(body + sizeof kXmp), length - sizeof kXmp);
        if (marker == 0xE2 && length >= sizeof kIso && !std::memcmp(body, kIso, sizeof kIso)) {
            out.has_iso = true;
            out.iso.assign(body + sizeof kIso, body + length);
        }
        at += size;
    }
    return out;
}

/// The numbers of an attribute, or of an element and what is listed in it.
std::vector<double> numbers(const std::string& xmp, const std::string& name) {
    std::vector<double> out;
    for (std::size_t at = 0; (at = xmp.find(name, at)) != std::string::npos;) {
        at += name.size();
        std::size_t p = xmp.find_first_not_of(" \t\r\n", at);
        if (p == std::string::npos) break;
        std::size_t end;
        if (xmp[p] == '=') {
            p = xmp.find_first_of("\"'", p);
            if (p == std::string::npos) break;
            const char quote = xmp[p++];
            end = xmp.find(quote, p);
        } else if (xmp[p] == '>') {
            ++p;
            end = xmp.find("</" + name, p);
        } else {
            continue;
        }
        if (end == std::string::npos) break;
        std::string text = xmp.substr(p, end - p);
        for (std::size_t i = 0, in = 0; i < text.size(); ++i) {  // the tags inside made blank
            if (text[i] == '<') in = 1;
            const bool close = text[i] == '>';
            if (in) text[i] = ' ';
            if (close) in = 0;
        }
        const char* c = text.c_str();
        for (char* next = nullptr; out.size() < 3; c = next) {
            const double v = std::strtod(c, &next);
            if (next == c) break;
            out.push_back(v);
        }
        break;
    }
    return out;
}

bool sane(const GainMap& g) {
    for (std::size_t c = 0; c < 3; ++c) {
        if (!(std::fabs(g.least[c]) < 64) || !(std::fabs(g.most[c]) < 64) || !(g.gamma[c] > 0.001f && g.gamma[c] < 1000)) return false;
        if (!(std::fabs(g.base_offset[c]) < 64) || !(std::fabs(g.bright_offset[c]) < 64)) return false;
    }
    return true;
}

bool from_xmp(const std::string& xmp, GainMap& g) {
    if (numbers(xmp, "hdrgm:GainMapMax").empty()) return false;
    const std::size_t swapped = xmp.find("hdrgm:BaseRenditionIsHDR");
    if (swapped != std::string::npos && xmp.compare(swapped + 24, 6, "=\"True") == 0) return false;
    const auto three = [&](const char* name, GainMap::Three& to) {
        const std::vector<double> v = numbers(xmp, name);
        if (!v.empty()) for (std::size_t c = 0; c < 3; ++c) to[c] = float(v[v.size() == 3 ? c : 0]);
    };
    three("hdrgm:GainMapMin", g.least);
    three("hdrgm:GainMapMax", g.most);
    three("hdrgm:Gamma", g.gamma);
    three("hdrgm:OffsetSDR", g.base_offset);
    three("hdrgm:OffsetHDR", g.bright_offset);
    return sane(g);
}

bool from_iso(const std::vector<uint8_t>& p, GainMap& g) {
    std::size_t at = 5;
    bool ok = p.size() >= 5 && !p[0] && !p[1];  // the least version that reads it
    const auto u32 = [&]() -> uint32_t {
        if (p.size() < at + 4) {
            ok = false;
            return 0;
        }
        at += 4;
        return uint32_t(p[at - 4]) << 24 | uint32_t(p[at - 3]) << 16 | uint32_t(p[at - 2]) << 8 | p[at - 1];
    };
    if (!ok) return false;
    const uint8_t flags = p[4];
    const uint32_t common = flags & 8 ? u32() : 0;
    const auto part = [&](bool sign) {
        const uint32_t n = u32(), d = flags & 8 ? common : u32();
        if (!d) ok = false;
        return d ? float((sign ? double(int32_t(n)) : double(n)) / d) : 0.f;
    };
    const float base = part(false), bright = part(false);
    const std::size_t channels = flags & 0x80 ? 3 : 1;
    for (std::size_t c = 0; c < channels && ok; ++c) {
        g.least[c] = part(true);
        g.most[c] = part(true);
        g.gamma[c] = part(false);
        g.base_offset[c] = part(true);
        g.bright_offset[c] = part(true);
    }
    if (channels == 1)
        for (GainMap::Three* v : {&g.least, &g.most, &g.gamma, &g.base_offset, &g.bright_offset}) (*v)[1] = (*v)[2] = (*v)[0];
    return ok && bright > base && sane(g);
}

/// How far above white Apple's camera let the picture go, from two numbers of its maker note.
float apple_headroom(const uint8_t* data, std::size_t size) {
    const uint8_t* tiff = nullptr;
    std::size_t n = 0;
    TiffReader r;
    std::vector<TiffEntry> ifd, exif;
    if (!find_exif(data, size, tiff, n) || !r.open(tiff, n) || !r.read_ifd(r.first_ifd(), ifd, static_cast<uint64_t*>(nullptr))) return 0;
    uint32_t at = 0;
    const TiffEntry* e = tiff_find(ifd, 0x8769);
    if (!e || !r.uint_at(*e, 0, at) || !r.read_ifd(at, exif, static_cast<uint64_t*>(nullptr))) return 0;
    e = tiff_find(exif, 0x927C);
    if (!e || e->at > n || e->count > n - e->at || e->count < 16) return 0;
    const uint8_t* note = tiff + e->at;
    const std::size_t length = std::size_t(e->count);
    if (std::memcmp(note, "Apple iOS", 10) || std::memcmp(note + 12, "MM", 2)) return 0;
    const auto u16 = [&](std::size_t i) { return uint32_t(note[i]) << 8 | note[i + 1]; };
    const auto u32 = [&](std::size_t i) { return u16(i) << 16 | u16(i + 2); };
    double told[2] = {0, 0};
    bool have[2] = {false, false};
    for (std::size_t i = 0, count = u16(14); i < count && 16 + i * 12 + 12 <= length; ++i) {
        const std::size_t entry = 16 + i * 12;
        const uint32_t tag = u16(entry), where = u32(entry + 8);
        if ((tag != 33 && tag != 48) || u16(entry + 2) != 10 || where > length || length - where < 8 || !u32(where + 4)) continue;
        told[tag == 48] = double(int32_t(u32(where))) / double(int32_t(u32(where + 4)));
        have[tag == 48] = true;
    }
    if (!have[0] || !have[1]) return 0;
    const double k = told[1];
    const double stops = told[0] < 1 ? (k <= 0.01 ? -20 * k + 1.8 : -0.101 * k + 1.601) : (k <= 0.01 ? -70 * k + 3.0 : -0.303 * k + 2.303);
    return float(std::exp2(std::clamp(stops, 0.0, 8.0)));
}

bool from_apple(const uint8_t* data, std::size_t size, const std::string& xmp, GainMap& g) {
    const std::vector<double> told = numbers(xmp, "HDRGainMap:HDRGainMapHeadroom");
    g.headroom = !told.empty() ? float(told[0]) : apple_headroom(data, size);
    return g.headroom > 1 && g.headroom <= 256;
}

} // namespace

bool find_gain_map(const uint8_t* d, std::size_t n, GainMap& out) {
    out = GainMap{};
    if (!d || n < 16) return false;
    if (heif_sniff(d, n)) {
        std::vector<uint8_t> iso;
        if (!heif_gain_map(d, n, out.map, iso)) return false;
        return iso.empty() ? from_apple(d, n, {}, out) : from_iso(iso, out);
    }
    if (!is_jpeg(d, n)) return false;
    const Said base = listen(d, n, 0);
    const bool apple = base.xmp.find("HDRGainMap") != std::string::npos || base.xmp.find("hdrgainmap") != std::string::npos;
    if (!base.scan || (!base.has_iso && !apple && base.xmp.find("hdrgm:") == std::string::npos)) return false;
    // The map is a JPEG behind the picture. Coded data never has these three bytes.
    const std::string_view all(reinterpret_cast<const char*>(d), n);
    std::size_t at = base.scan;
    for (int tries = 0; tries < 16 && (at = all.find("\xFF\xD8\xFF", at)) != std::string_view::npos; ++tries, at += 3) {
        const Said map = listen(d, n, at);
        GainMap g;
        const bool said = (map.has_iso && from_iso(map.iso, g)) || from_xmp(map.xmp, g = GainMap{}) ||
                          (map.xmp.find("hdrgainmap") != std::string::npos && from_apple(d, n, map.xmp, g = GainMap{}));
        if (said && jpeg_decode(d + at, n - at, 8, g.map, nullptr) && !g.map.empty()) {
            out = std::move(g);
            return true;
        }
    }
    return false;
}

void apply_gain_map(const GainMap& g, ImageF32& light) {
    if (g.map.empty() || g.map.channels != 4 || light.empty()) return;
    constexpr std::size_t kSteps = 4096;
    std::array<std::vector<float>, 3> times;  // by the map's number
    for (std::size_t c = 0; c < 3; ++c) {
        times[c].resize(kSteps + 1);
        for (std::size_t i = 0; i <= kSteps; ++i) {
            const float v = float(i) / kSteps;
            times[c][i] = g.headroom > 0 ? 1 + (g.headroom - 1) * jxl::srgb_decode(v)
                                         : std::exp2(g.least[c] + (g.most[c] - g.least[c]) * std::pow(v, 1 / g.gamma[c]));
        }
    }
    const GainMap::Three none{};
    const GainMap::Three &under = g.headroom > 0 ? none : g.base_offset, &over = g.headroom > 0 ? none : g.bright_offset;
    const std::size_t w = std::size_t(light.width), h = std::size_t(light.height);
    const int mw = g.map.width, mh = g.map.height;
    struct Between { std::size_t a, b; float part; };
    const auto between = [](std::size_t i, std::size_t n, int m) {
        const float p = std::max(0.f, (float(i) + 0.5f) * float(m) / float(n) - 0.5f);
        const int a = std::min(int(p), m - 1);
        return Between{std::size_t(a), std::size_t(std::min(a + 1, m - 1)), p - float(a)};
    };
    std::vector<Between> across(w);
    for (std::size_t x = 0; x < w; ++x) across[x] = between(x, w, mw);
    on_threads((h + 63) / 64, [&](std::size_t band) {
        for (std::size_t y = band * 64, end = std::min(h, y + 64); y < end; ++y) {
            const Between down = between(y, h, mh);
            const uint8_t* one = g.map.pixels.data() + down.a * std::size_t(mw) * 4;
            const uint8_t* two = g.map.pixels.data() + down.b * std::size_t(mw) * 4;
            float* p = light.pixels.data() + y * w * 4;
            for (std::size_t x = 0; x < w; ++x, p += 4)
                for (std::size_t c = 0; c < 3; ++c) {
                    const Between& k = across[x];
                    const float top = float(one[k.a * 4 + c]) + (float(one[k.b * 4 + c]) - float(one[k.a * 4 + c])) * k.part;
                    const float low = float(two[k.a * 4 + c]) + (float(two[k.b * 4 + c]) - float(two[k.a * 4 + c])) * k.part;
                    const float v = std::clamp((top + (low - top) * down.part) / 255, 0.f, 1.f);
                    p[c] = (p[c] + under[c]) * times[c][std::size_t(v * kSteps + 0.5f)] - over[c];
                }
        }
    });
}

} // namespace broimage::detail
