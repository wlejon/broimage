// The smallest file that looks as wanted (optimize.h).

#include "broimage/optimize.h"

#include "broimage/decode.h"
#include "broimage/formats.h"
#include "broimage/jpeg_write.h"
#include "broimage/png_small.h"
#include "broimage/visible.h"
#include "broimage/webp.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace broimage {

namespace {

using Bytes = std::vector<uint8_t>;

/// The smallest that passes of those tried on the way to the least quality that does.
template <class Write>
OptimizedFile search(const VisibleDifference& original, int width, int height, double most, Write write) {
    OptimizedFile best;
    Image back;
    for (int low = 1, high = 100; low <= high;) {
        const int quality = (low + high) / 2;
        Bytes file;
        if (!write(file, quality) || !decode_memory(file.data(), file.size(), back) || back.width != width || back.height != height) return {};
        const double seen = original.of(back.pixels.data(), 4);
        if (seen > most) {
            low = quality + 1;
            continue;
        }
        high = quality - 1;
        if (!best.bytes.empty() && best.bytes.size() <= file.size()) continue;
        best.quality = quality;
        best.seen = seen;
        best.bytes = std::move(file);
    }
    return best;
}

} // namespace

std::vector<OptimizedFile> optimize_image(const uint8_t* pixels, int width, int height, int channels, const OptimizeOptions& options) {
    std::vector<OptimizedFile> out;
    if (!pixels || width < 1 || height < 1 || channels < 1 || channels > 4 || width > std::numeric_limits<int>::max() / channels) return out;
    // As few channels as hold it: 1, 3 or 4, which every encoder here takes.
    const std::size_t n = std::size_t(width) * std::size_t(height), step = std::size_t(channels);
    const bool colour = channels >= 3, alpha = channels == 2 || channels == 4;
    bool gray = true, solid = true;
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t* p = pixels + i * step;
        gray = gray && (!colour || (p[0] == p[1] && p[1] == p[2]));
        solid = solid && (!alpha || p[step - 1] == 255);
    }
    const int c = !solid ? 4 : gray ? 1 : 3;
    Bytes own;
    if (c != channels) {
        own.reserve(n * std::size_t(c));
        for (std::size_t i = 0; i < n; ++i) {
            const uint8_t* p = pixels + i * step;
            own.push_back(p[0]);
            if (c == 1) continue;
            own.push_back(p[colour ? 1 : 0]);
            own.push_back(p[colour ? 2 : 0]);
            if (c == 4) own.push_back(p[step - 1]);
        }
        pixels = own.data();
    }

    // The smaller of what a format gives, under its name.
    const auto offer = [&](const char* format, OptimizedFile file) {
        if (file.bytes.empty()) return;
        file.format = format;
        for (OptimizedFile& have : out)
            if (have.format == file.format) {
                if (file.bytes.size() < have.bytes.size()) have = std::move(file);
                return;
            }
        out.push_back(std::move(file));
    };
    const auto lossless = [&](const char* format, bool written, Bytes& bytes) {
        if (!written) return;
        OptimizedFile file;
        file.bytes = std::move(bytes);
        offer(format, std::move(file));
    };
    Bytes bytes;
    if (options.png) lossless("png", encode_png_small(bytes, pixels, width, height, c), bytes);
    if (options.webp) lossless("webp", encode_webp_memory(bytes, pixels, width, height, c), bytes);
    if (options.jxl) lossless("jxl", encode_jxl_memory(bytes, pixels, width, height, c), bytes);

    if (options.seen > 0 && (options.jpeg || options.webp || options.jxl || options.avif)) {
        const VisibleDifference original(pixels, width, height, c);
        const auto find = [&](auto write) { return search(original, width, height, options.seen, write); };
        if (options.jpeg && solid)
            for (const bool full : {false, true}) {
                if (full && c == 1) continue;
                OptimizedFile file = find([&](Bytes& to, int quality) {
                    JpegOptions o;
                    o.quality = quality;
                    o.full_colour = full;
                    return encode_jpeg_small(to, pixels, width, height, c, o);
                });
                file.full_colour = full;
                offer("jpeg", std::move(file));
            }
        if (options.webp) offer("webp", find([&](Bytes& to, int quality) { return encode_webp_lossy_memory(to, pixels, width, height, c, quality); }));
        if (options.jxl) offer("jxl", find([&](Bytes& to, int quality) { return encode_jxl_lossy_memory(to, pixels, width, height, c, quality); }));
        if (options.avif) offer("avif", find(options.avif));
    }
    std::stable_sort(out.begin(), out.end(), [](const OptimizedFile& a, const OptimizedFile& b) { return a.bytes.size() < b.bytes.size(); });
    return out;
}

} // namespace broimage
