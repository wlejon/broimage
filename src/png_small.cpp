// PNG, written small (png_small.h).

#include "broimage/png_small.h"

#include "parallel.h"
#include "png_pack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace broimage {

namespace {

/// A picture as PNG can hold it.
struct Form {
    int depth = 8, kind = 6;           // PNG's numbers: 0 gray, 2 RGB, 3 palette, 4 gray and alpha, 6 RGBA
    int bpp = 4;                       // bytes a filter looks back
    std::size_t line = 0;
    std::vector<uint8_t> rows;
    std::vector<uint8_t> colours, clear;  // PLTE and tRNS
};

/// Numbers of 1, 2, 4 or 8 bits, the first highest.
std::vector<uint8_t> packed(const std::vector<uint8_t>& v, std::size_t w, std::size_t h, int depth, std::size_t& line) {
    line = (w * std::size_t(depth) + 7) / 8;
    if (depth == 8) return v;
    std::vector<uint8_t> out(line * h, 0);
    const std::size_t each = std::size_t(8 / depth);
    for (std::size_t y = 0; y < h; ++y)
        for (std::size_t x = 0; x < w; ++x)
            out[y * line + x / each] = uint8_t(out[y * line + x / each] | v[y * w + x] << (8 - depth * int(x % each + 1)));
    return out;
}

/// The forms worth trying: the plainest direct one, and a palette where 256 colours do.
std::vector<Form> forms(const uint8_t* px, std::size_t w, std::size_t h, int channels) {
    const std::size_t n = w * h, step = std::size_t(channels);
    const bool colour = channels >= 3, alpha = channels == 2 || channels == 4;
    std::vector<uint32_t> px32(n);  // alpha, red, green, blue
    bool gray = true, solid = true;
    for (std::size_t i = 0; i < n; ++i) {
        const uint8_t* p = px + i * step;
        const uint32_t r = p[0], g = colour ? p[1] : p[0], b = colour ? p[2] : p[0], a = alpha ? p[step - 1] : 255;
        gray = gray && r == g && g == b;
        solid = solid && a == 255;
        px32[i] = a << 24 | r << 16 | g << 8 | b;
    }
    std::vector<Form> out;
    Form f;
    if (gray && solid) {
        std::vector<uint8_t> v(n);
        int depth = 1;
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = uint8_t(px32[i]);
            while (depth < 8 && v[i] % (255 / ((1 << depth) - 1))) depth *= 2;
        }
        for (uint8_t& g : v) g = uint8_t(g / (255 / ((1 << depth) - 1)));
        f.depth = depth;
        f.kind = 0;
        f.bpp = 1;
        f.rows = packed(v, w, h, depth, f.line);
    } else {
        f.kind = gray ? 4 : solid ? 2 : 6;
        f.bpp = gray ? 2 : solid ? 3 : 4;
        f.line = w * std::size_t(f.bpp);
        f.rows.reserve(f.line * h);
        for (const uint32_t v : px32) {
            f.rows.push_back(uint8_t(v >> 16));
            if (!gray) {
                f.rows.push_back(uint8_t(v >> 8));
                f.rows.push_back(uint8_t(v));
            }
            if (!solid) f.rows.push_back(uint8_t(v >> 24));
        }
    }
    out.push_back(std::move(f));

    std::vector<uint32_t> table;
    for (std::size_t i = 0; i < n; ++i) {
        if (i && px32[i] == px32[i - 1]) continue;
        const auto at = std::lower_bound(table.begin(), table.end(), px32[i]);
        if (at != table.end() && *at == px32[i]) continue;
        if (table.size() == 256) return out;
        table.insert(at, px32[i]);
    }
    // By alpha first, as the solid ones need not tell theirs; then dark to light, so that neighbours are alike.
    const auto weight = [](uint32_t v) { return (v >> 16 & 255) * 299 + (v >> 8 & 255) * 587 + (v & 255) * 114; };
    std::vector<uint32_t> order = table;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (a >> 24 != b >> 24) return a >> 24 < b >> 24;
        return weight(a) != weight(b) ? weight(a) < weight(b) : a < b;
    });
    std::vector<uint8_t> place(table.size());
    Form p;
    p.kind = 3;
    p.bpp = 1;
    p.depth = table.size() <= 2 ? 1 : table.size() <= 4 ? 2 : table.size() <= 16 ? 4 : 8;
    for (std::size_t i = 0; i < order.size(); ++i) {
        place[std::size_t(std::lower_bound(table.begin(), table.end(), order[i]) - table.begin())] = uint8_t(i);
        for (const int s : {16, 8, 0}) p.colours.push_back(uint8_t(order[i] >> s));
        if (order[i] >> 24 != 255) p.clear.push_back(uint8_t(order[i] >> 24));
    }
    std::vector<uint8_t> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = place[std::size_t(std::lower_bound(table.begin(), table.end(), px32[i]) - table.begin())];
    p.rows = packed(v, w, h, p.depth, p.line);
    out.push_back(std::move(p));
    return out;
}

/// Ways of choosing filters: 0 to 4 that one throughout, 5 the least sum in each row, 6 the fewest bits by how often its bytes come.
constexpr int kWays = 7;

std::vector<uint8_t> filtered(const Form& f, std::size_t h, int way) {
    std::vector<uint8_t> out((f.line + 1) * h), tried(f.line);
    const int bytes = int(f.line);
    for (std::size_t y = 0; y < h; ++y) {
        const uint8_t *row = &f.rows[y * f.line], *up = y ? row - f.line : nullptr;
        uint8_t* to = &out[y * (f.line + 1)];
        if (way < 5) {
            to[0] = uint8_t(way);
            detail::png_filter(way, row, up, bytes, f.bpp, to + 1);
        } else if (way == 5) {
            detail::png_filter_row(row, up, bytes, f.bpp, tried, to);
        } else {
            double least = std::numeric_limits<double>::max();
            for (int filter = 0; filter < 5; ++filter) {
                detail::png_filter(filter, row, up, bytes, f.bpp, tried.data());
                std::array<uint32_t, 256> n{};
                for (const uint8_t v : tried) ++n[v];
                double bits = 0;
                for (const uint32_t v : n) if (v) bits -= v * std::log2(double(v) / double(f.line));
                if (bits >= least) continue;
                least = bits;
                to[0] = uint8_t(filter);
                std::copy(tried.begin(), tried.end(), to + 1);
            }
        }
    }
    return out;
}

} // namespace

bool encode_png_small(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels) {
    out.clear();
    if (!pixels || width < 1 || height < 1 || channels < 1 || channels > 4 || width > (std::numeric_limits<int>::max() - 1) / channels) return false;
    const std::size_t h = std::size_t(height);
    const std::vector<Form> all = forms(pixels, std::size_t(width), h, channels);
    // Each way of each form deflated quickly; the best three then with care.
    struct Try { std::size_t form = 0, size = 0; int way = 0; };
    std::vector<Try> tries(all.size() * std::size_t(kWays));
    const auto beside = [](const Form& f) { return (f.colours.empty() ? 0 : f.colours.size() + 12) + (f.clear.empty() ? 0 : f.clear.size() + 12); };
    detail::on_threads(tries.size(), [&](std::size_t i) {
        Try& t = tries[i];
        t.form = i / std::size_t(kWays);
        t.way = int(i % std::size_t(kWays));
        const std::vector<uint8_t> rows = filtered(all[t.form], h, t.way);
        std::vector<uint8_t> z;
        constexpr std::size_t kPiece = std::size_t(1) << 22;
        for (std::size_t from = 0; from < rows.size(); from += kPiece)
            detail::deflate_run(rows.data(), from, std::min(rows.size(), from + kPiece), from + kPiece >= rows.size(), z);
        t.size = z.size() + beside(all[t.form]);
    });
    std::sort(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return a.size != b.size ? a.size < b.size : a.form != b.form ? a.form < b.form : a.way < b.way; });
    std::array<std::vector<uint8_t>, 3> done;
    detail::on_threads(done.size(), [&](std::size_t i) {
        const Form& f = all[tries[i].form];
        const std::vector<uint8_t> rows = filtered(f, h, tries[i].way);
        std::vector<uint8_t>& z = done[i];
        z.resize(8);
        z.insert(z.end(), {0x78, 0xDA});
        detail::deflate_small(rows.data(), rows.size(), z);
        z.resize(z.size() + 4);
        detail::png_put32(z.data() + z.size() - 4, detail::adler_of(rows.data(), rows.size()));
    });
    std::size_t best = 0;
    for (std::size_t i = 1; i < done.size(); ++i)
        if (done[i].size() + beside(all[tries[i].form]) < done[best].size() + beside(all[tries[best].form])) best = i;
    const Form& f = all[tries[best].form];
    out = detail::png_begin(width, height, f.depth, f.kind);
    const auto chunk = [&](const std::vector<uint8_t>& body, const char* kind) {
        const std::size_t at = out.size();
        out.resize(at + 8);
        out.insert(out.end(), body.begin(), body.end());
        detail::png_close(out, at, kind);
    };
    if (!f.colours.empty()) chunk(f.colours, "PLTE");
    if (!f.clear.empty()) chunk(f.clear, "tRNS");
    const std::size_t at = out.size();
    out.insert(out.end(), done[best].begin(), done[best].end());
    detail::png_close(out, at, "IDAT");
    chunk({}, "IEND");
    return true;
}

} // namespace broimage
