// The ICC profile of a JPEG XL (icc.h): commands, and the bytes they lay out,
// most of them told as the difference from what a profile usually has there.

#include "icc.h"

#include <cstring>

namespace broimage::detail {

namespace {

struct Bad {};

struct Bytes {
    const uint8_t* at;
    const uint8_t* end;
    uint8_t byte() {
        if (at == end) throw Bad{};
        return *at++;
    }
    uint64_t number() {
        uint64_t v = 0;
        for (int shift = 0; shift < 63; shift += 7) {
            const uint8_t b = byte();
            v |= uint64_t(b & 127) << shift;
            if (b < 128) return v;
        }
        throw Bad{};
    }
    const uint8_t* take(uint64_t n) {
        if (n > uint64_t(end - at)) throw Bad{};
        const uint8_t* p = at;
        at += n;
        return p;
    }
};

/// Stored first bytes first, then second bytes: back to `width` together.
std::vector<uint8_t> woven(const uint8_t* p, std::size_t n, std::size_t width) {
    std::vector<uint8_t> out(n);
    const std::size_t rows = (n + width - 1) / width;
    for (std::size_t i = 0, from = 0, j = 0; i < n; ++i) {
        out[i] = p[j];
        j += rows;
        if (j >= n) j = ++from;
    }
    return out;
}

} // namespace

std::vector<uint8_t> jxl_profile(const std::vector<uint8_t>& coded) {
    constexpr uint64_t kMostBytes = uint64_t(1) << 24;
    static constexpr char kTags[17][5] = {"cprt", "wtpt", "bkpt", "rXYZ", "gXYZ", "bXYZ", "kXYZ", "rTRC", "gTRC",
                                          "bTRC", "kTRC", "chad", "desc", "chrm", "dmnd", "dmdd", "lumi"};
    static constexpr char kTypes[8][5] = {"XYZ ", "desc", "text", "mluc", "para", "curv", "sf32", "gbd "};
    std::vector<uint8_t> out;
    const auto word = [&](uint64_t v) { for (int s = 24; s >= 0; s -= 8) out.push_back(uint8_t(v >> s)); };
    const auto name = [&](const void* t) {
        const auto* p = static_cast<const uint8_t*>(t);
        out.insert(out.end(), p, p + 4);
    };
    try {
        Bytes all{coded.data(), coded.data() + coded.size()};
        const uint64_t size = all.number(), told = all.number();
        if (size > kMostBytes) return {};
        const uint8_t* first = all.take(told);
        Bytes commands{first, first + told};
        Bytes& data = all;

        // The head, each byte over the usual one.
        uint8_t usual[128]{};
        for (int i = 0; i < 4; ++i) usual[i] = uint8_t(size >> (24 - i * 8));
        usual[8] = 4;
        std::memcpy(usual + 12, "mntrRGB XYZ ", 12);
        std::memcpy(usual + 36, "acsp", 4);
        usual[70] = 246;
        usual[71] = 214;
        usual[73] = 1;
        usual[78] = 211;
        usual[79] = 45;
        for (std::size_t i = 0; i < 128 && i < size; ++i) {
            if (i == 8) std::memcpy(usual + 80, &out[4], 4);
            if (i == 41 && out[40] == 'A') std::memcpy(usual + 41, "PPL", 3);
            if (i == 41 && out[40] == 'M') std::memcpy(usual + 41, "SFT", 3);
            if (i == 42 && out[40] == 'S' && out[41] == 'G') std::memcpy(usual + 42, "I ", 2);
            if (i == 42 && out[40] == 'S' && out[41] == 'U') std::memcpy(usual + 42, "NW", 2);
            out.push_back(uint8_t(data.byte() + usual[i]));
        }
        if (out.size() == size) return out;

        // The list of its tags.
        if (uint64_t tags = commands.number()) {
            if (--tags > 4096) return {};
            word(tags);
            uint64_t start = 128 + tags * 12, length = 0;
            while (commands.at != commands.end) {
                const uint8_t command = commands.byte(), which = command & 63;
                if (!which) break;
                if (which >= 4 + 17) return {};
                char tag[4];
                std::memcpy(tag, which == 1 ? static_cast<const void*>(data.take(4)) : which == 2 ? "rTRC" : which == 3 ? "rXYZ" : kTags[which - 4], 4);
                start = command & 64 ? commands.number() : start + length;
                for (const char* t : {"rXYZ", "gXYZ", "bXYZ", "kXYZ", "wtpt", "bkpt", "lumi"}) if (!std::memcmp(tag, t, 4)) length = 20;
                if (command & 128) length = commands.number();
                if (start > kMostBytes || length > kMostBytes || out.size() > size) return {};
                const auto entry = [&](const void* t, uint64_t at) {
                    name(t);
                    word(at);
                    word(length);
                };
                entry(tag, start);
                if (which == 2) for (const char* t : {"gTRC", "bTRC"}) entry(t, start);
                if (which == 3) {
                    entry("gXYZ", start + length);
                    entry("bXYZ", start + 2 * length);
                }
            }
        }

        while (commands.at != commands.end) {
            if (out.size() > size) return {};
            const uint8_t command = commands.byte();
            if (command >= 1 && command <= 3) {
                const uint64_t n = commands.number();
                const uint8_t* p = data.take(n);
                const std::vector<uint8_t> v = woven(p, std::size_t(n), command == 1 ? 1 : command == 2 ? 2 : 4);
                out.insert(out.end(), v.begin(), v.end());
            } else if (command == 4) {
                const uint8_t how = commands.byte();
                const std::size_t width = std::size_t(how & 3) + 1, order = how >> 2 & 3;
                if (width == 3 || order == 3) return {};
                const uint64_t stride = how & 16 ? commands.number() : width;
                if (stride < width || stride >= (out.size() + 3) / 4) return {};
                const uint64_t n = commands.number();
                const uint8_t* p = data.take(n);
                const std::vector<uint8_t> v = woven(p, std::size_t(n), width);
                const std::size_t start = out.size();
                for (std::size_t i = 0; i < v.size(); ++i) {
                    const std::size_t at = start + i - i % width;
                    uint32_t was[3]{};
                    for (std::size_t k = 0; k <= order; ++k)
                        for (std::size_t b = 0; b < width; ++b) was[k] = was[k] << 8 | out[at - (k + 1) * std::size_t(stride) + b];
                    const uint32_t guess = order == 0 ? was[0] : order == 1 ? 2 * was[0] - was[1] : 3 * was[0] - 3 * was[1] + was[2];
                    out.push_back(uint8_t(v[i] + (guess >> (8 * (width - 1 - i % width)))));
                }
            } else if (command == 10) {
                name("XYZ ");
                word(0);
                const uint8_t* p = data.take(12);
                out.insert(out.end(), p, p + 12);
            } else if (command >= 16 && command < 24) {
                name(kTypes[command - 16]);
                word(0);
            } else {
                return {};
            }
        }
        return out.size() == size ? out : std::vector<uint8_t>{};
    } catch (const Bad&) {
        return {};
    }
}

} // namespace broimage::detail
