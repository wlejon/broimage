// OpenEXR files (exr.h).

#include "broimage/exr.h"

#include "decode_exr.h"
#include "exr_codecs.h"
#include "half.h"
#include "parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace broimage {

namespace {

using detail::ExrChunk;
using detail::ExrSpan;

struct Broken { const char* why; };
void need(bool ok, const char* why) { if (!ok) throw Broken{why}; }
constexpr char kShort[] = "OpenEXR: the data ends too soon";

class In {
public:
    In(const uint8_t* d, std::size_t n) : d_(d), n_(n) {}
    std::size_t at = 0;
    const uint8_t* take(std::size_t n) {
        need(at <= n_ && n <= n_ - at, kShort);
        const uint8_t* p = d_ + at;
        at += n;
        return p;
    }
    uint8_t u8() { return *take(1); }
    uint32_t u32() {
        const uint8_t* p = take(4);
        return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    }
    int32_t i32() { return int32_t(u32()); }
    uint64_t u64() {
        const uint64_t low = u32();
        return low | uint64_t(u32()) << 32;
    }
    std::string text() {
        std::string s;
        for (uint8_t c; (c = u8());) {
            need(s.size() < 255, "OpenEXR: a name that is too long");
            s.push_back(char(c));
        }
        return s;
    }
    const uint8_t* data() const { return d_; }
    std::size_t size() const { return n_; }

private:
    const uint8_t* d_;
    std::size_t n_;
};

struct Sampling { uint32_t x = 1, y = 1; bool perceptual = false; };

struct Part {
    ExrPart out;
    std::vector<Sampling> sampling;
    bool tiled = false, deep = false;
    uint32_t tile_w = 0, tile_h = 0;
    uint32_t levels = 0;          // 0 one, 1 halved both ways at once, 2 each way by itself
    bool up = false;              // halves rounded up
    uint32_t level_x = 0, level_y = 0, place = 0;  // which this is, and of which part of the file
    int64_t chunks = -1;  // as told
    std::vector<uint64_t> offsets;
    uint32_t lines() const {
        switch (out.compression) {
        case ExrCompression::Zip: case ExrCompression::Pxr24: return 16;
        case ExrCompression::Piz: case ExrCompression::B44: case ExrCompression::B44a: case ExrCompression::Dwaa: return 32;
        case ExrCompression::Dwab: return 256;
        default: return 1;
        }
    }
    uint32_t across() const { return tiled ? uint32_t((int64_t(out.width) + tile_w - 1) / tile_w) : 1; }
    uint32_t down() const { return uint32_t((int64_t(out.height) + (tiled ? tile_h : lines()) - 1) / (tiled ? tile_h : lines())); }
};

int64_t floor_div(int64_t a, int64_t b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
/// How many multiples of `every` there are in [from, from + n).
uint32_t samples(int64_t from, int64_t n, uint32_t every) {
    return every == 1 ? uint32_t(n) : uint32_t(floor_div(from + n - 1, every) - floor_div(from - 1, every));
}

/// One header. False where the list of them ends.
bool read_header(In& in, Part& p, bool single_tiled) {
    p.tiled = single_tiled;
    bool window = false, any = false;
    for (;;) {
        const std::string name = in.text();
        if (name.empty()) break;
        any = true;
        const std::string type = in.text();
        const uint32_t size = in.u32();
        const std::size_t start = in.at;
        in.take(size);
        In v(in.data() + start, size);
        if (name == "channels" && type == "chlist") {
            for (;;) {
                ExrChannel c;
                c.name = v.text();
                if (c.name.empty()) break;
                const uint32_t t = v.u32();
                need(t < 3, "OpenEXR: an unknown kind of sample");
                c.type = ExrType(t);
                Sampling s;
                s.perceptual = v.u8() != 0;
                v.take(3);
                s.x = v.u32();
                s.y = v.u32();
                need(s.x && s.y && s.x <= 1024 && s.y <= 1024, "OpenEXR: a broken channel");
                need(p.out.channels.size() < 1024, "OpenEXR: too many channels");
                p.out.channels.push_back(std::move(c));
                p.sampling.push_back(s);
            }
        } else if (name == "compression") {
            const uint8_t k = v.u8();
            need(k < 10, "OpenEXR: an unknown compression");
            p.out.compression = ExrCompression(k);
        } else if (name == "dataWindow" || name == "displayWindow") {
            int32_t w[4];
            for (auto& i : w) i = v.i32();
            if (name[1] == 'i') {
                std::copy_n(w, 4, p.out.display);
                continue;
            }
            const int64_t wide = int64_t(w[2]) - w[0] + 1, high = int64_t(w[3]) - w[1] + 1;
            need(wide > 0 && high > 0 && wide <= 1 << 27 && high <= 1 << 27 && std::abs(int64_t(w[0])) < 1 << 30 && std::abs(int64_t(w[1])) < 1 << 30,
                 "OpenEXR: a broken window");
            p.out.x = w[0];
            p.out.y = w[1];
            p.out.width = int(wide);
            p.out.height = int(high);
            window = true;
        } else if (name == "tiles") {
            p.tile_w = v.u32();
            p.tile_h = v.u32();
            const uint8_t mode = v.u8();
            p.levels = mode & 15;
            p.up = mode >> 4 == 1;
        } else if (name == "name" && type == "string") {
            p.out.name.assign(reinterpret_cast<const char*>(v.data()), size);
        } else if (name == "type" && type == "string") {
            const std::string kind(reinterpret_cast<const char*>(v.data()), size);
            p.tiled = kind == "tiledimage" || kind == "deeptile";
            p.deep = kind.starts_with("deep");
        } else if (name == "chunkCount") {
            p.chunks = v.i32();
        }
    }
    if (!any) return false;
    need(window && !p.out.channels.empty(), "OpenEXR: a header without its window or channels");
    need(!p.tiled || (p.tile_w && p.tile_h && p.tile_w <= 1u << 20 && p.tile_h <= 1u << 20), "OpenEXR: broken tiles");
    return true;
}

std::vector<Part> read_headers(In& in, bool& many) {
    need(in.u32() == 20000630, "not an OpenEXR");
    const uint32_t version = in.u32();
    need((version & 0xFF) == 2, "OpenEXR: an unknown version");
    many = version & 0x1000;
    std::vector<Part> parts;
    do {
        Part p;
        if (!read_header(in, p, (version & 0x200) && !many)) break;
        p.deep = p.deep || (!many && (version & 0x800));
        parts.push_back(std::move(p));
        need(parts.size() <= 256, "OpenEXR: too many parts");
    } while (many);
    need(!parts.empty(), "OpenEXR: no picture in it");
    return parts;
}

void put_samples(const uint8_t* s, ExrType type, float* to, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        if (type == ExrType::Half) {
            to[i] = detail::half_to_float(uint16_t(s[i * 2] | s[i * 2 + 1] << 8));
            continue;
        }
        const uint32_t v = uint32_t(s[i * 4]) | uint32_t(s[i * 4 + 1]) << 8 | uint32_t(s[i * 4 + 2]) << 16 | uint32_t(s[i * 4 + 3]) << 24;
        if (type == ExrType::Float) std::memcpy(&to[i], &v, 4);
        else to[i] = float(v);
    }
}

/// One chunk's samples into the part.
void read_chunk(const uint8_t* d, std::size_t n, bool many, std::size_t part_index, Part& p, std::size_t index) {
    In in(d, n);
    in.at = std::size_t(p.offsets[index]);
    if (many) need(in.u32() == part_index, "OpenEXR: a chunk of another part");
    int64_t x0 = p.out.x, y0 = p.out.y, w = p.out.width, h;
    if (p.tiled) {
        const uint32_t tx = uint32_t(index % p.across()), ty = uint32_t(index / p.across());
        need(in.u32() == tx && in.u32() == ty && in.u32() == p.level_x && in.u32() == p.level_y, "OpenEXR: a tile out of its place");
        x0 += int64_t(tx) * p.tile_w;
        y0 += int64_t(ty) * p.tile_h;
        w = std::min<int64_t>(p.tile_w, p.out.x + int64_t(p.out.width) - x0);
        h = p.tile_h;
    } else {
        y0 += int64_t(index) * p.lines();
        need(in.i32() == y0, "OpenEXR: lines out of their place");
        h = p.lines();
    }
    h = std::min<int64_t>(h, p.out.y + int64_t(p.out.height) - y0);
    const uint32_t stored = in.u32();
    const uint8_t* src = in.take(stored);

    ExrChunk c;
    c.y = int32_t(y0);
    c.lines = uint32_t(h);
    std::size_t size = 0;
    for (std::size_t i = 0; i < p.out.channels.size(); ++i) {
        ExrSpan s;
        s.type = uint32_t(p.out.channels[i].type);
        s.w = samples(x0, w, p.sampling[i].x);
        s.h = samples(y0, h, p.sampling[i].y);
        s.every = p.sampling[i].y;
        s.perceptual = p.sampling[i].perceptual;
        s.name = p.out.channels[i].name;
        size += std::size_t(s.w) * s.h * (s.type == 1 ? 2 : 4);
        c.channels.push_back(s);
    }
    std::vector<uint8_t> raw;
    if (stored < size && p.out.compression != ExrCompression::None) {
        need(uint64_t(stored) * 4096 + 65536 >= size, "OpenEXR: a chunk that holds less than it says");
        raw.resize(size);
        bool ok = false;
        switch (p.out.compression) {
        case ExrCompression::Rle: ok = detail::exr_rle(src, stored, raw.data(), size); break;
        case ExrCompression::Zips: case ExrCompression::Zip: ok = detail::exr_zip(src, stored, raw.data(), size); break;
        case ExrCompression::Piz: ok = detail::exr_piz(src, stored, c, raw.data(), size); break;
        case ExrCompression::Pxr24: ok = detail::exr_pxr24(src, stored, c, raw.data(), size); break;
        case ExrCompression::Dwaa: case ExrCompression::Dwab: ok = detail::exr_dwa(src, stored, c, raw.data(), size); break;
        default: ok = detail::exr_b44(src, stored, c, raw.data(), size); break;
        }
        need(ok, "OpenEXR: a chunk that does not decompress");
        src = raw.data();
    } else {
        need(stored >= size, kShort);
    }
    for (int64_t y = y0; y < y0 + h; ++y)
        for (std::size_t i = 0; i < c.channels.size(); ++i) {
            const Sampling& s = p.sampling[i];
            if (y % s.y) continue;
            // A subsampled row lies close at the start of the full one, and is spread out later.
            float* to = p.out.channels[i].data.data() + std::size_t(y - p.out.y) * std::size_t(p.out.width) + samples(p.out.x, x0 - p.out.x, s.x);
            put_samples(src, p.out.channels[i].type, to, c.channels[i].w);
            src += std::size_t(c.channels[i].w) * (p.out.channels[i].type == ExrType::Half ? 2 : 4);
        }
}

void spread(ExrPart& p, std::vector<float>& v, const Sampling& s) {
    if (s.x == 1 && s.y == 1) return;
    const std::size_t w = std::size_t(p.width);
    const int64_t first = floor_div(int64_t(p.x) + s.x - 1, s.x);
    const std::size_t have = samples(p.x, p.width, s.x);
    std::vector<float> row(w, 0.f);
    for (int64_t y = 0; y < p.height; ++y) {
        float* to = v.data() + std::size_t(y) * w;
        if ((p.y + y) % s.y == 0 && have) {
            for (std::size_t x = 0; x < w; ++x)
                row[x] = to[std::size_t(std::clamp<int64_t>(floor_div(int64_t(p.x) + int64_t(x), s.x) - first, 0, int64_t(have) - 1))];
        }
        std::copy(row.begin(), row.end(), to);
    }
}

/// The sizes a tiled part is there in, the full one first, in the order of the file's table.
std::vector<Part> levels_of(const Part& p) {
    need(p.levels <= 2, "OpenEXR: broken tiles");
    if (!p.levels) return {p};
    const auto size = [&](int whole, uint32_t level) {
        return int(std::max<int64_t>(1, (int64_t(whole) + (p.up ? (int64_t(1) << level) - 1 : 0)) >> level));
    };
    const auto count = [&](int side) {
        uint32_t c = 1;
        while (int64_t(1) << c <= side) ++c;
        return p.up && (int64_t(1) << (c - 1)) < side ? c + 1 : c;
    };
    const uint32_t x = count(p.levels == 1 ? std::max(p.out.width, p.out.height) : p.out.width), y = p.levels == 1 ? 1 : count(p.out.height);
    std::vector<Part> out;
    for (uint32_t j = 0; j < y; ++j)
        for (uint32_t i = 0; i < x; ++i) {
            Part& l = out.emplace_back(p);
            l.level_x = i;
            l.level_y = p.levels == 1 ? i : j;
            l.out.width = size(p.out.width, l.level_x);
            l.out.height = size(p.out.height, l.level_y);
        }
    return out;
}

/// The parts asked for (only the first, or all), at full size or in every size they are there in.
std::vector<Part> read_file(const uint8_t* d, std::size_t n, bool only_first, bool levels = false) {
    In in(d, n);
    bool many = false;
    const std::vector<Part> headers = read_headers(in, many);
    std::vector<Part> parts;
    uint64_t total = 0;
    for (std::size_t i = 0; i < headers.size(); ++i) {
        need(!headers[i].deep, "OpenEXR: deep pictures are not read");
        std::vector<Part> sizes = levels && headers[i].tiled ? levels_of(headers[i]) : std::vector<Part>{headers[i]};
        uint64_t chunks = 0;
        for (const Part& p : sizes) chunks += uint64_t(p.across()) * p.down();
        const uint64_t told = many ? uint64_t(std::max<int64_t>(0, headers[i].chunks)) : chunks;
        need(told >= chunks && told <= n / 8, kShort);
        const std::size_t table = in.at;
        in.take(std::size_t(told) * 8);
        In t(d, in.at);
        t.at = table;
        if (only_first && i) continue;
        for (Part& p : sizes) {
            p.place = uint32_t(i);
            for (uint64_t k = uint64_t(p.across()) * p.down(); k; --k) p.offsets.push_back(t.u64());
            total += uint64_t(p.out.width) * uint64_t(p.out.height) * p.out.channels.size();
            need(total <= 1u << 26 || (total <= uint64_t(1) << 30 && total <= uint64_t(n) * 1024), "OpenEXR: larger than is read");
            parts.push_back(std::move(p));
        }
    }
    for (std::size_t i = 0; i < parts.size(); ++i) {
        Part& p = parts[i];
        for (auto& c : p.out.channels) c.data.assign(std::size_t(p.out.width) * std::size_t(p.out.height), 0.f);
        std::atomic<const char*> why{nullptr};
        std::atomic<bool> any{false};
        detail::on_threads(p.offsets.size(), [&](std::size_t k) {
            if (why || !p.offsets[k]) return;  // a file cut short has no place for what is missing
            try {
                read_chunk(d, n, many, p.place, p, k);
                any = true;
            } catch (const Broken& e) {
                why = e.why;
            } catch (const std::bad_alloc&) {
                why = "OpenEXR: not enough memory";
            }
        });
        need(!why, why);
        need(any, "OpenEXR: no picture in it");
        for (std::size_t c = 0; c < p.out.channels.size(); ++c) spread(p.out, p.out.channels[c].data, p.sampling[c]);
    }
    return parts;
}

template <class Work>
bool guarded(std::string* why, Work work) {
    try {
        work();
        return true;
    } catch (const Broken& e) {
        if (why) *why = e.why;
    } catch (const std::bad_alloc&) {
        if (why) *why = "OpenEXR: not enough memory";
    }
    return false;
}

/// Which channels are the picture's: R, G, B, A, or Y, RY, BY, A.
struct Colours { std::array<const ExrChannel*, 4> c{}; bool luma = false; };
Colours colours_of(const ExrPart& p) {
    const auto with = [&](const std::string& layer) {
        Colours k;
        const auto find = [&](const char* name) -> const ExrChannel* {
            for (const auto& c : p.channels) if (c.name == layer + name) return &c;
            return nullptr;
        };
        k.c = {find("R"), find("G"), find("B"), find("A")};
        if (!k.c[0] && !k.c[1] && !k.c[2]) {
            k.c = {find("Y"), find("RY"), find("BY"), k.c[3]};
            k.luma = k.c[0] != nullptr;
        }
        return k;
    };
    Colours k = with("");
    for (std::size_t i = 0; i < p.channels.size() && !k.c[0] && !k.c[1] && !k.c[2]; ++i) {
        const std::string& name = p.channels[i].name;
        const std::size_t dot = name.rfind('.');
        if (dot != std::string::npos) k = with(name.substr(0, dot + 1));
    }
    if (!k.c[0] && !k.c[1] && !k.c[2]) {  // one channel of any name: a depth, a mask
        k.c = {&p.channels[0], nullptr, nullptr, nullptr};
        k.luma = true;
    }
    return k;
}

float to_srgb(float v) { return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f; }

template <class T, class Img>
bool decode_as(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    out = Img{};
    const bool ok = guarded(why, [&] {
        const std::vector<Part> parts = read_file(d, n, true);
        const ExrPart& p = parts[0].out;
        const Colours k = colours_of(p);
        out.width = p.width;
        out.height = p.height;
        out.channels = 4;
        out.pixels.resize(std::size_t(p.width) * std::size_t(p.height) * 4);
        detail::on_threads((std::size_t(p.height) + 63) / 64, [&](std::size_t band) {
            const std::size_t w = std::size_t(p.width), end = std::min(std::size_t(p.height), band * 64 + 64) * w;
            for (std::size_t i = band * 64 * w; i < end; ++i) {
                float c[4];
                for (std::size_t j = 0; j < 4; ++j) c[j] = k.c[j] ? k.c[j]->data[i] : j == 3 ? 1.f : 0.f;
                if (k.luma) {
                    const float y = c[0], r = (c[1] + 1) * y, b = (c[2] + 1) * y;
                    c[0] = r;
                    c[1] = k.c[1] || k.c[2] ? (y - 0.2126f * r - 0.0722f * b) / 0.7152f : y;
                    c[2] = b;
                }
                if (c[3] > 0 && c[3] < 1) for (int j = 0; j < 3; ++j) c[j] /= c[3];
                T* to = out.pixels.data() + i * 4;
                if constexpr (std::is_same_v<T, float>) {
                    std::copy_n(c, 4, to);
                } else {
                    constexpr float kMost = std::is_same_v<T, uint8_t> ? 255.f : 65535.f;
                    for (int j = 0; j < 4; ++j) {
                        const float v = c[j] > 0 ? std::min(c[j], 1.f) : 0.f;
                        to[j] = T((j < 3 ? to_srgb(v) : v) * kMost + 0.5f);
                    }
                }
            }
        });
    });
    if (!ok) out = Img{};
    return ok;
}

// ---- Written ----------------------------------------------------------------

void put32(std::vector<uint8_t>& o, uint32_t v) { for (int i = 0; i < 32; i += 8) o.push_back(uint8_t(v >> i)); }
void put64(std::vector<uint8_t>& o, uint64_t v) { for (int i = 0; i < 64; i += 8) o.push_back(uint8_t(v >> i)); }
void put_text(std::vector<uint8_t>& o, const std::string& s) {
    o.insert(o.end(), s.begin(), s.end());
    o.push_back(0);
}
void put_attribute(std::vector<uint8_t>& o, const char* name, const char* type, const std::vector<uint8_t>& v) {
    put_text(o, name);
    put_text(o, type);
    put32(o, uint32_t(v.size()));
    o.insert(o.end(), v.begin(), v.end());
}
std::vector<uint8_t> words(std::initializer_list<uint32_t> v) {
    std::vector<uint8_t> o;
    for (const uint32_t w : v) put32(o, w);
    return o;
}
std::vector<uint8_t> bytes_of(const std::string& s) { return {s.begin(), s.end()}; }
uint32_t bits_of(float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    return v;
}

} // namespace

bool decode_exr(const uint8_t* data, std::size_t size, std::vector<ExrPart>& out, std::string* error) {
    out.clear();
    if (!data) return false;
    return guarded(error, [&] {
        std::vector<Part> parts = read_file(data, size, false);
        for (Part& p : parts) out.push_back(std::move(p.out));
    });
}

bool decode_exr_levels(const uint8_t* data, std::size_t size, std::vector<ExrLevel>& out, std::string* error) {
    out.clear();
    if (!data) return false;
    return guarded(error, [&] {
        std::vector<Part> parts = read_file(data, size, false, true);
        for (Part& p : parts) out.push_back({int(p.place), int(p.level_x), int(p.level_y), std::move(p.out)});
    });
}

bool encode_exr(std::vector<uint8_t>& out, const std::vector<ExrPart>& given, int tile, std::string* error) {
    out.clear();
    const auto refuse = [&](const char* why) {
        if (error) *error = why;
        out.clear();
        return false;
    };
    if (given.empty() || given.size() > 256 || tile < 0 || tile > 1 << 16) return refuse("OpenEXR: nothing to write");
    const bool many = given.size() > 1;
    std::vector<Part> parts;
    bool long_names = false;
    for (std::size_t i = 0; i < given.size(); ++i) {
        const ExrPart& g = given[i];
        if (g.width <= 0 || g.height <= 0 || g.width > 1 << 27 || g.height > 1 << 27 || g.channels.empty()) return refuse("OpenEXR: an empty part");
        if (uint8_t(g.compression) > uint8_t(ExrCompression::Zip)) return refuse("OpenEXR: only none, RLE, ZIPS and ZIP are written");
        Part p;
        p.out = {g.name, g.x, g.y, g.width, g.height, {g.display[0], g.display[1], g.display[2], g.display[3]}, g.compression, {}};
        p.tiled = tile > 0;
        p.tile_w = p.tile_h = uint32_t(tile);
        if (many && p.out.name.empty()) p.out.name = "part" + std::to_string(i + 1);
        for (const Part& o : parts) if (o.out.name == p.out.name) return refuse("OpenEXR: two parts of one name");
        std::vector<const ExrChannel*> order;
        for (const ExrChannel& c : g.channels) {
            if (c.name.empty() || c.name.size() > 255 || c.name.find('\0') != std::string::npos ||
                c.data.size() != std::size_t(g.width) * std::size_t(g.height)) return refuse("OpenEXR: a channel without a name, or of another size");
            long_names = long_names || c.name.size() > 31;
            order.push_back(&c);
        }
        std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->name < b->name; });
        for (std::size_t k = 1; k < order.size(); ++k) if (order[k]->name == order[k - 1]->name) return refuse("OpenEXR: two channels of one name");
        if (!g.display[0] && !g.display[1] && !g.display[2] && !g.display[3]) {
            const int all[4] = {g.x, g.y, g.x + g.width - 1, g.y + g.height - 1};
            std::copy_n(all, 4, p.out.display);
        }

        // Its header, and then its chunks.
        std::vector<uint8_t> v;
        for (const ExrChannel* c : order) {
            put_text(v, c->name);
            for (const uint32_t w : {uint32_t(c->type), 0u, 1u, 1u}) put32(v, w);
        }
        v.push_back(0);
        if (!i) {
            put32(out, 20000630);
            put32(out, 2);  // its flags are put right below
        }
        put_attribute(out, "channels", "chlist", v);
        put_attribute(out, "compression", "compression", {uint8_t(g.compression)});
        put_attribute(out, "dataWindow", "box2i", words({uint32_t(g.x), uint32_t(g.y), uint32_t(g.x + g.width - 1), uint32_t(g.y + g.height - 1)}));
        put_attribute(out, "displayWindow", "box2i", words({uint32_t(p.out.display[0]), uint32_t(p.out.display[1]), uint32_t(p.out.display[2]), uint32_t(p.out.display[3])}));
        put_attribute(out, "lineOrder", "lineOrder", {0});
        put_attribute(out, "pixelAspectRatio", "float", words({bits_of(1)}));
        put_attribute(out, "screenWindowCenter", "v2f", words({0, 0}));
        put_attribute(out, "screenWindowWidth", "float", words({bits_of(1)}));
        if (tile) {
            std::vector<uint8_t> t = words({uint32_t(tile), uint32_t(tile)});
            t.push_back(0);
            put_attribute(out, "tiles", "tiledesc", t);
        }
        const std::size_t chunks = std::size_t(p.across()) * p.down();
        if (!p.out.name.empty()) put_attribute(out, "name", "string", bytes_of(p.out.name));
        if (many) {
            put_attribute(out, "type", "string", bytes_of(tile ? "tiledimage" : "scanlineimage"));
            put_attribute(out, "chunkCount", "int", words({uint32_t(chunks)}));
        }
        out.push_back(0);
        p.offsets.resize(chunks);
        parts.push_back(std::move(p));
    }
    if (many) out.push_back(0);
    out[5] = uint8_t((tile && !many ? 2 : 0) | (long_names ? 4 : 0) | (many ? 16 : 0));

    std::size_t table = out.size(), tables = 0;
    for (const Part& p : parts) tables += p.offsets.size();
    out.resize(out.size() + tables * 8);
    for (std::size_t i = 0; i < parts.size(); ++i) {
        const Part& p = parts[i];
        std::vector<const ExrChannel*> order;
        for (const ExrChannel& c : given[i].channels) order.push_back(&c);
        std::sort(order.begin(), order.end(), [](auto* a, auto* b) { return a->name < b->name; });
        const std::size_t width = std::size_t(p.out.width), height = std::size_t(p.out.height), across = p.across();
        std::vector<std::vector<uint8_t>> packed(p.offsets.size());
        detail::on_threads(packed.size(), [&](std::size_t k) {
            const std::size_t tx = k % across, ty = k / across, side_w = tile ? std::size_t(tile) : width, side_h = tile ? std::size_t(tile) : p.lines();
            const std::size_t x0 = tx * side_w, y0 = ty * side_h, x1 = std::min(width, x0 + side_w), y1 = std::min(height, y0 + side_h);
            std::vector<uint8_t> raw;
            for (std::size_t y = y0; y < y1; ++y)
                for (const ExrChannel* c : order)
                    for (std::size_t x = x0; x < x1; ++x) {
                        const float f = c->data[y * width + x];
                        if (c->type == ExrType::Half) {
                            const uint16_t h = detail::float_to_half(f);
                            raw.push_back(uint8_t(h));
                            raw.push_back(uint8_t(h >> 8));
                        } else {
                            put32(raw, c->type == ExrType::Float ? bits_of(f) : !(f > 0) ? 0u : f >= 4294967296.f ? 0xFFFFFFFFu : uint32_t(f));
                        }
                    }
            std::vector<uint8_t> small;
            if (p.out.compression != ExrCompression::None) small = detail::exr_pack(raw.data(), raw.size(), p.out.compression == ExrCompression::Rle);
            if (small.empty()) small = std::move(raw);
            std::vector<uint8_t>& o = packed[k];
            if (many) put32(o, uint32_t(i));
            if (tile) for (const uint32_t v : {uint32_t(tx), uint32_t(ty), 0u, 0u}) put32(o, v);
            else put32(o, uint32_t(p.out.y + int(y0)));
            put32(o, uint32_t(small.size()));
            o.insert(o.end(), small.begin(), small.end());
        });
        for (const auto& c : packed) {
            std::vector<uint8_t> at;
            put64(at, out.size());
            std::copy(at.begin(), at.end(), out.begin() + std::ptrdiff_t(table));
            table += 8;
            out.insert(out.end(), c.begin(), c.end());
        }
    }
    return true;
}

bool encode_exr_memory(std::vector<uint8_t>& out, const float* pixels, int width, int height, int channels, ExrType type,
                       ExrCompression compression) {
    out.clear();
    if (!pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4)) return false;
    ExrPart p;
    p.width = width;
    p.height = height;
    p.compression = compression;
    const std::size_t n = std::size_t(width) * std::size_t(height), nc = std::size_t(channels);
    static constexpr const char* kNames[4] = {"R", "G", "B", "A"};
    for (std::size_t c = 0; c < nc; ++c) {
        ExrChannel ch;
        ch.name = nc == 1 ? "Y" : kNames[c];
        ch.type = type;
        ch.data.resize(n);
        for (std::size_t i = 0; i < n; ++i) ch.data[i] = pixels[i * nc + c] * (nc == 4 && c < 3 ? pixels[i * nc + 3] : 1.f);
        p.channels.push_back(std::move(ch));
    }
    return encode_exr(out, {p});
}

namespace detail {

bool exr_sniff(const uint8_t* d, std::size_t n) { return d && n >= 8 && d[0] == 0x76 && d[1] == 0x2F && d[2] == 0x31 && d[3] == 0x01; }

bool exr_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    return exr_sniff(d, n) && guarded(nullptr, [&] {
        In in(d, n);
        bool many = false;
        const std::vector<Part> parts = read_headers(in, many);
        const Colours k = colours_of(parts[0].out);
        width = parts[0].out.width;
        height = parts[0].out.height;
        channels = k.c[3] ? 4 : k.luma && !k.c[1] ? 1 : 3;
    });
}

bool exr_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return decode_as<uint8_t>(d, n, out, why); }
bool exr_decode_u16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) { return decode_as<uint16_t>(d, n, out, why); }
bool exr_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return decode_as<float>(d, n, out, why); }

} // namespace detail

} // namespace broimage
