// The smallest file that looks as wanted (optimize.h).

#include "broimage/optimize.h"

#include "broimage/decode.h"
#include "broimage/formats.h"
#include "broimage/jpeg_write.h"
#include "broimage/png_small.h"
#include "broimage/visible.h"
#include "broimage/webp.h"
#include "parallel.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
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
    // Each way of writing it is looked into on a thread of its own, and offered in this order.
    struct Job {
        const char* format;
        std::function<OptimizedFile()> run;
        OptimizedFile file;
    };
    std::vector<Job> jobs;
    const auto lossless = [&](const char* format, bool (*write)(Bytes&, const uint8_t*, int, int, int)) {
        jobs.push_back({format, [=] {
            OptimizedFile file;
            if (!write(file.bytes, pixels, width, height, c)) file.bytes.clear();
            return file;
        }, {}});
    };
    if (options.png) lossless("png", [](Bytes& to, const uint8_t* p, int w, int h, int n) { return encode_png_small(to, p, w, h, n); });
    if (options.webp) lossless("webp", [](Bytes& to, const uint8_t* p, int w, int h, int n) { return encode_webp_memory(to, p, w, h, n); });
    if (options.jxl) lossless("jxl", [](Bytes& to, const uint8_t* p, int w, int h, int n) { return encode_jxl_memory(to, p, w, h, n); });

    std::optional<VisibleDifference> original;
    if (options.seen > 0 && (options.jpeg || options.webp || options.jxl || options.avif)) {
        original.emplace(pixels, width, height, c);
        const auto lossy = [&](const char* format, bool full, std::function<bool(Bytes&, int)> write) {
            jobs.push_back({format, [&original, &options, width, height, full, write = std::move(write)] {
                OptimizedFile file = search(*original, width, height, options.seen, write);
                file.full_colour = full;
                return file;
            }, {}});
        };
        if (options.jpeg && solid)
            for (const bool full : {false, true}) {
                if (full && c == 1) continue;
                lossy("jpeg", full, [=](Bytes& to, int quality) {
                    JpegOptions o;
                    o.quality = quality;
                    o.full_colour = full;
                    return encode_jpeg_small(to, pixels, width, height, c, o);
                });
            }
        if (options.webp) lossy("webp", false, [=](Bytes& to, int quality) { return encode_webp_lossy_memory(to, pixels, width, height, c, quality); });
        if (options.jxl) lossy("jxl", false, [=](Bytes& to, int quality) { return encode_jxl_lossy_memory(to, pixels, width, height, c, quality); });
    }
    detail::on_threads(jobs.size(), [&](std::size_t i) { jobs[i].file = jobs[i].run(); });
    for (Job& job : jobs) offer(job.format, std::move(job.file));
    if (original && options.avif) offer("avif", search(*original, width, height, options.seen, options.avif));  // the host's: on its own thread
    std::stable_sort(out.begin(), out.end(), [](const OptimizedFile& a, const OptimizedFile& b) { return a.bytes.size() < b.bytes.size(); });
    return out;
}

} // namespace broimage
