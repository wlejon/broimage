// PNG, written. The picture is cut into strips of rows, each filtered and
// deflated on its own thread and put in an IDAT of its own. A strip looks back
// into the one before it for matches, as one long stream would, so cutting costs
// almost nothing. Where the cuts fall depends on the picture alone: the same
// pixels are the same bytes on any machine.
#include "broimage/encode.h"

#include "parallel.h"
#include "png_pack.h"

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace broimage {

bool encode_png_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int stride_bytes) {
    constexpr std::size_t kStrip = std::size_t{1} << 19;  // bytes of filtered rows, about
    out.clear();
    if (!pixels || width <= 0 || height <= 0 || channels < 1 || channels > 4 || width > (std::numeric_limits<int>::max() - 1) / channels) return false;
    const int bytes = width * channels;
    const std::size_t stride = stride_bytes > 0 ? static_cast<std::size_t>(stride_bytes) : static_cast<std::size_t>(bytes), line = static_cast<std::size_t>(bytes) + 1;
    const std::size_t h = static_cast<std::size_t>(height), rows = std::max<std::size_t>(1, kStrip / line), strips = (h + rows - 1) / rows;

    std::vector<uint8_t> filtered(line * h);
    detail::on_threads(strips, [&](std::size_t s) {
        std::vector<uint8_t> tried(static_cast<std::size_t>(bytes));
        for (std::size_t y = s * rows, to = std::min(y + rows, h); y < to; ++y)
            detail::png_filter_row(pixels + y * stride, y ? pixels + (y - 1) * stride : nullptr, bytes, channels, tried, filtered.data() + y * line);
    });

    std::vector<std::vector<uint8_t>> packed(strips);
    std::vector<uint32_t> sums(strips);
    detail::on_threads(strips, [&](std::size_t s) {
        const std::size_t from = s * rows * line, to = std::min(from + rows * line, filtered.size());
        auto& chunk = packed[s];
        chunk.reserve((to - from) / 2);
        chunk.resize(8);
        if (!s) { chunk.push_back(0x78); chunk.push_back(0x5E); }  // zlib, 32K back
        detail::deflate_run(filtered.data(), from, to, s + 1 == strips, chunk);
        detail::png_close(chunk, 0, "IDAT");
        sums[s] = detail::adler_of(filtered.data() + from, to - from);
    });

    uint32_t sum = 1;
    std::size_t size = 128;
    for (std::size_t s = 0; s < strips; ++s) {
        sum = detail::adler_joined(sum, sums[s], std::min(rows * line, filtered.size() - s * rows * line));
        size += packed[s].size();
    }
    static constexpr std::array<int, 4> kKind{0, 4, 2, 6};  // grey, grey and alpha, RGB, RGBA
    out = detail::png_begin(width, height, 8, kKind[static_cast<std::size_t>(channels - 1)]);
    out.reserve(size);
    for (const auto& chunk : packed) out.insert(out.end(), chunk.begin(), chunk.end());
    std::size_t at = out.size();
    out.resize(at + 12);
    detail::png_put32(out.data() + at + 8, sum);
    detail::png_close(out, at, "IDAT");
    at = out.size();
    out.resize(at + 8);
    detail::png_close(out, at, "IEND");
    return true;
}

}  // namespace broimage
