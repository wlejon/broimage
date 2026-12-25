// JPEG (decode_jpeg.h): its scans read, its samples made and its colours, on
// as many threads as the file allows. What it gives is what libjpeg-turbo does:
// the constants of its transforms and the weights of its smoothing are from there.
// This software is based in part on the work of the Independent JPEG Group.

#include "decode_jpeg.h"

#include "broimage/decode.h"
#include "jpeg_format.h"
#include "jpeg_pixels.h"
#include "parallel.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

namespace broimage::detail {

bool is_jpeg(const uint8_t* data, std::size_t size) {
    return data && size >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
}

bool jpeg_probe(const uint8_t* data, std::size_t size, int& width, int& height, int& channels) {
    if (!is_jpeg(data, size)) return false;
    std::size_t i = 2;
    while (i + 4 <= size) {
        if (data[i] != 0xFF) return false;
        while (i + 1 < size && data[i + 1] == 0xFF) ++i;  // fill bytes
        if (i + 4 > size) break;
        const uint8_t marker = data[i + 1];
        if (marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) {
            i += 2;
            continue;
        }
        if (marker == 0xDA || marker == 0xD9) return false;  // a scan or the end before any frame header
        const std::size_t len = std::size_t(data[i + 2]) << 8 | data[i + 3];
        if (len < 2 || i + 2 + len > size) return false;
        // SOF0..SOF15, less DHT (C4), JPG (C8) and DAC (CC).
        if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
            if (len < 8) return false;
            const uint8_t* p = data + i + 4;
            height = int(p[1]) << 8 | p[2];
            width = int(p[3]) << 8 | p[4];
            channels = p[5];
            return width > 0 && height > 0;
        }
        i += 2 + len;
    }
    return false;
}

namespace jpeg {
namespace {

/// MCU rows of samples kept at once: those above and below take part in a row's pixels.
constexpr int kKept = 4;

/// Makes the picture's rows of its coefficients, an MCU row after another:
/// the samples of a row first, then, when those of the next are there too, its pixels.
class Output {
public:
    Output(const Picture& picture, const Coefficients& coefficients, int scale, bool smooth, int dryFrom, uint8_t* rgba, int width, int height)
        : p_(picture), c_(coefficients), rgba_(rgba), width_(width), height_(height), lines_(picture.maxV * scale), smooth_(smooth), dryFrom_(dryFrom) {
        for (std::size_t i = 0; i < p_.components.size(); ++i) {
            const Component& c = p_.components[i];
            Plane& s = planes_[i];
            s.side = sideOf(p_, c, scale);
            s.rows = c.v * s.side;
            s.across = p_.maxH * scale / (c.h * s.side);
            s.down = p_.maxV * scale / (c.v * s.side);
            s.width = static_cast<int>((int64_t{p_.width} * c.h * s.side + p_.maxH * 8 - 1) / (p_.maxH * 8));
            s.height = static_cast<int>((int64_t{p_.height} * c.v * s.side + p_.maxV * 8 - 1) / (p_.maxV * 8));
            s.soft = scale > 1;
            s.stride = static_cast<std::size_t>(c.stride) * static_cast<std::size_t>(s.side) + 16;
            s.samples = std::make_unique<uint8_t[]>(s.stride * static_cast<std::size_t>(s.rows * kKept));
            if (s.across > 1 || s.down > 1) {
                s.wide = std::make_unique<uint8_t[]>(static_cast<std::size_t>(s.width) * static_cast<std::size_t>(s.across) + 32);
                s.room = std::make_unique<int16_t[]>(static_cast<std::size_t>(s.width) + 24);
            }
        }
    }

    /// Chroma is transformed at the light's scale, or finer when that saves widening it.
    static int sideOf(const Picture& p, const Component& c, int scale) {
        int side = scale;
        while (side < 8 && p.maxH * scale % (c.h * side * 2) == 0 && p.maxV * scale % (c.v * side * 2) == 0) side *= 2;
        return side;
    }
    /// Whether every component goes into the picture a whole number of times.
    static bool fits(const Picture& p, int scale) {
        for (const Component& c : p.components) {
            const int side = sideOf(p, c, scale), h = c.h * side / scale, v = c.v * side / scale;
            if (p.maxH % h || p.maxV % v) return false;
        }
        return true;
    }

    void samples(int row) {
        for (std::size_t i = 0; i < p_.components.size(); ++i) {
            const Component& c = p_.components[i];
            Plane& s = planes_[i];
            for (int v = 0; v < c.v && row * c.v + v < c.down; ++v) {
                uint8_t* to = s.samples.get() + static_cast<std::size_t>((row % kKept) * s.rows + v * s.side) * s.stride;
                if (smooth_) { smoothRow(i, row, v, to); continue; }
                const int16_t* from = c_[i].row(row * c.v + v);
                for (int x = 0; x < c.across; ++x, from += 64, to += s.side) transform(from, c.quant.data(), s.side, to, s.stride);
            }
        }
    }

    void pixels(int row) {
        const std::size_t n = p_.components.size();
        for (int y = row * lines_, end = std::min(height_, y + lines_); y < end; ++y) {
            std::array<const uint8_t*, 4> from{};
            for (std::size_t i = 0; i < n; ++i) from[i] = line(planes_[i], y);
            uint8_t* const to = rgba_ + static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) * 4;
            switch (p_.colours) {
            case Picture::Grey: colourRgb(from[0], from[0], from[0], width_, to); break;
            case Picture::Rgb: colourRgb(from[0], from[1], from[2], width_, to); break;
            case Picture::YCbCr: colourYcc(from[0], from[1], from[2], width_, to); break;
            case Picture::Cmyk:
            case Picture::Ycck:
                if (p_.inks) {
                    const bool ycc = p_.colours == Picture::Ycck;
                    (ycc ? colourYcc : colourRgb)(from[0], from[1], from[2], width_, to);
                    for (std::size_t x = 0; x < static_cast<std::size_t>(width_); ++x) {
                        if (ycc) for (std::size_t c = 0; c < 3; ++c) to[4 * x + c] = static_cast<uint8_t>(255 - to[4 * x + c]);
                        to[4 * x + 3] = from[3][x];
                    }
                    break;
                }
                colourInks(from[0], from[1], from[2], from[3], p_.colours == Picture::Ycck, width_, to); break;
            }
        }
    }

private:
    struct Plane {
        int side = 8, rows = 8;       // of a block; of an MCU
        int across = 1, down = 1;     // pixels to a sample
        int width = 0, height = 0;    // of the samples that are picture
        bool soft = true;
        std::size_t stride = 0;
        std::unique_ptr<uint8_t[]> samples, wide;
        std::unique_ptr<int16_t[]> room;
    };

    const Picture& p_;
    const Coefficients& c_;
    uint8_t* rgba_;
    int width_, height_, lines_;
    bool smooth_;
    int dryFrom_;
    std::array<Plane, 4> planes_;

    const uint8_t* row(const Plane& s, int y) const {
        y = std::clamp(y, 0, s.height - 1);
        return s.samples.get() + static_cast<std::size_t>(y / s.rows % kKept * s.rows + y % s.rows) * s.stride;
    }

    /// A line of the picture of one component.
    const uint8_t* line(const Plane& s, int y) const {
        const uint8_t* const near = row(s, y / s.down);
        if (s.across == 1 && s.down == 1) return near;
        const bool below = y & 1;
        const uint8_t* const other = row(s, below ? y / 2 + 1 : y / 2 - 1);
        if (s.soft && s.across == 1 && s.down == 2) {
            between(near, other, below, s.width, s.wide.get());
        } else if (s.soft && s.across == 2 && s.down <= 2 && s.width > 2) {
            widen(near, s.down == 2 ? other : nullptr, s.width, s.wide.get(), s.room.get());
        } else {
            for (int x = 0; x < width_; ++x) s.wide[static_cast<std::size_t>(x)] = near[x / s.across];
        }
        return s.wide.get();
    }

    /// Of a progressive picture that is not all there: coefficients not yet
    /// told are guessed from the means of the 5x5 blocks around (T.81 K.8,
    /// with libjpeg-turbo's weights).
    void smoothRow(std::size_t i, int row, int v, uint8_t* to) const {
        const Component& c = p_.components[i];
        const auto& known = row > dryFrom_ ? c.bitsBefore : c.bits;
        static constexpr std::array<std::size_t, 10> kAt{0, 1, 8, 16, 9, 2, 3, 10, 17, 24};
        bool none = true;  // nothing at all but the means: they are smoothed too
        for (std::size_t k = 1; k < 10; ++k) none = none && known[k] == -1;
        // The last row of MCUs may have fewer rows of blocks: rows are counted by its own.
        const int at = row * c.v + v, left = c.down % c.v, rows = row == p_.down - 1 && left ? left : c.v;
        const int number = row * rows + v, all = rows * p_.down;
        std::array<const int16_t*, 5> lines{};
        lines[2] = c_[i].row(at);
        lines[1] = number > 0 ? c_[i].row(at - 1) : lines[2];
        lines[0] = number > 1 ? c_[i].row(at - 2) : lines[1];
        lines[3] = number < all - 1 ? c_[i].row(at + 1) : lines[2];
        lines[4] = number < all - 2 ? c_[i].row(at + 2) : lines[3];
        using Weights = std::array<std::array<int, 5>, 5>;
        static constexpr std::array<Weights, 6> kSome{{
            {},
            {{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {-7, 50, 0, -50, 7}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}},
            {{{0, 0, -7, 0, 0}, {0, 0, 50, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, -50, 0, 0}, {0, 0, 7, 0, 0}}},
            {{{0, 0, -1, 0, 0}, {0, 0, 13, 0, 0}, {0, 0, -24, 0, 0}, {0, 0, 13, 0, 0}, {0, 0, -1, 0, 0}}},
            {{{0, -1, 0, 1, 0}, {-1, 10, 0, -10, 1}, {0, 0, 0, 0, 0}, {1, -10, 0, 10, -1}, {0, 1, 0, -1, 0}}},
            {{{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {-1, 13, -24, 13, -1}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}}}};
        static constexpr std::array<Weights, 10> kNone{{
            {{{-2, -6, -8, -6, -2}, {-6, 6, 42, 6, -6}, {-8, 42, 152, 42, -8}, {-6, 6, 42, 6, -6}, {-2, -6, -8, -6, -2}}},
            {{{-1, -1, 0, 1, 1}, {-3, 13, 0, -13, 3}, {-3, 38, 0, -38, 3}, {-3, 13, 0, -13, 3}, {-1, -1, 0, 1, 1}}},
            {{{-1, -3, -3, -3, -1}, {-1, 13, 38, 13, -1}, {0, 0, 0, 0, 0}, {1, -13, -38, -13, 1}, {1, 3, 3, 3, 1}}},
            {{{0, 0, 1, 0, 0}, {0, 2, 7, 2, 0}, {0, -5, -14, -5, 0}, {0, 2, 7, 2, 0}, {0, 0, 1, 0, 0}}},
            {{{-1, 0, 0, 0, 1}, {0, 9, 0, -9, 0}, {0, 0, 0, 0, 0}, {0, -9, 0, 9, 0}, {1, 0, 0, 0, -1}}},
            {{{0, 0, 0, 0, 0}, {0, 2, -5, 2, 0}, {1, 7, -14, 7, 1}, {0, 2, -5, 2, 0}, {0, 0, 0, 0, 0}}},
            {{{0, 0, 0, 0, 0}, {0, 1, 0, -1, 0}, {0, 2, 0, -2, 0}, {0, 1, 0, -1, 0}, {0, 0, 0, 0, 0}}},
            {{{0, 0, 0, 0, 0}, {0, 1, -3, 1, 0}, {0, 0, 0, 0, 0}, {0, -1, 3, -1, 0}, {0, 0, 0, 0, 0}}},
            {{{0, 0, 0, 0, 0}, {0, 1, 0, -1, 0}, {0, -3, 0, 3, 0}, {0, 1, 0, -1, 0}, {0, 0, 0, 0, 0}}},
            {{{0, 0, 0, 0, 0}, {0, 1, 2, 1, 0}, {0, 0, 0, 0, 0}, {0, -1, -2, -1, 0}, {0, 0, 0, 0, 0}}}}};
        const auto guess = [&](const Weights& w, std::size_t k, int x, int low) {
            int64_t sum = 0;
            for (std::size_t r = 0; r < 5; ++r)
                for (int d = 0; d < 5; ++d) sum += w[r][static_cast<std::size_t>(d)] * lines[r][std::clamp(x + d - 2, 0, c.across - 1) * std::ptrdiff_t{64}];
            sum *= c.quant[0];
            const int64_t q = c.quant[kAt[k]];
            int64_t is = ((q << 7) + (sum < 0 ? -sum : sum)) / (q << 8);
            if (low > 0) is = std::min<int64_t>(is, (int64_t{1} << low) - 1);
            return static_cast<int16_t>(sum < 0 ? -is : is);
        };
        const Plane& s = planes_[i];
        for (int x = 0; x < c.across; ++x, to += s.side) {
            std::array<int16_t, 64> block;
            std::memcpy(block.data(), lines[2] + std::ptrdiff_t{x} * 64, sizeof block);
            for (std::size_t k = 1; k < (none ? 10u : 6u); ++k)
                if (known[k] && !block[kAt[k]]) block[kAt[k]] = guess(none ? kNone[k] : kSome[k], k, x, known[k]);
            if (none) block[0] = guess(kNone[0], 0, x, 0);
            transform(block.data(), c.quant.data(), s.side, to, s.stride);
        }
    }
};

/// Whether guesses are wanted, and can be made.
bool wantsSmoothing(const Picture& p) {
    if (!p.progressive) return false;
    bool some = false;
    for (const Component& c : p.components) {
        if (!c.hasQuant || c.bits[0] < 0) return false;
        for (std::size_t k : {0, 1, 8, 16, 9, 2, 3, 10, 17, 24}) if (!c.quant[k]) return false;
        for (std::size_t k = 1; k < 10; ++k) some = some || c.bits[k];
    }
    return some;
}

/// Every scan, each as soon as those before it that it builds on are done.
/// The last row the last one's data reached.
int readScans(const uint8_t* data, std::size_t size, const Picture& p, const Coefficients& out) {
    const std::size_t n = p.scans.size();
    std::vector<uint8_t> state(n, 0);  // 1 begun, 2 done
    std::mutex m;
    std::condition_variable done;
    int reached = 0;
    bool strayed = false;
    const auto on = [&](std::size_t late, std::size_t early) {
        const Scan &a = p.scans[late], &b = p.scans[early];
        if (a.first > b.last || b.first > a.last) return false;
        for (std::size_t i = 0; i < static_cast<std::size_t>(a.count); ++i)
            for (std::size_t k = 0; k < static_cast<std::size_t>(b.count); ++k)
                if (a.component[i] == b.component[k]) return true;
        return false;
    };
    on_threads(std::min<std::size_t>(n, int64_t{p.width} * p.height < 65536 ? 1 : 8), [&](std::size_t) {
        std::unique_lock lock(m);
        for (;;) {
            std::size_t next = n;
            bool all = true;
            for (std::size_t i = 0; i < n && next == n; ++i) {
                if (state[i]) continue;
                all = false;
                bool ready = true;
                for (std::size_t k = 0; k < i && ready; ++k) ready = state[k] == 2 || !on(i, k);
                if (ready) next = i;
            }
            if (all) return;
            if (next == n) { done.wait(lock); continue; }
            state[next] = 1;
            lock.unlock();
            bool stray = false;
            const int row = readScan(data, size, p, p.scans[next], false, out, nullptr, &stray);
            lock.lock();
            strayed = strayed || stray;
            state[next] = 2;
            if (next == n - 1) reached = row;
            done.notify_all();
        }
    });
    if (strayed) {  // then the order counts
        for (std::size_t i = 0; i < p.components.size(); ++i)
            std::memset(out[i].data.get(), 0, static_cast<std::size_t>(out[i].stride) * static_cast<std::size_t>(out[i].v * out[i].rows) * 128);
        for (const Scan& s : p.scans) reached = readScan(data, size, p, s, false, out);
    }
    return reached;
}

/// A picture of one scan: read on this thread (on several, between restarts),
/// its samples made on a second and its pixels on a third, close behind.
void inOneGo(const uint8_t* data, std::size_t size, const Picture& p, int scale, uint8_t* rgba, int width, int height) {
    const Scan& scan = p.scans[0];
    const Extent e = extent(p, scan);
    const int64_t inRow = int64_t{e.across} * e.rows;
    const bool threads = int64_t{p.width} * p.height >= 65536 && p.down > 3 && threads_for(3) == 3;
    const std::vector<std::size_t> starts = threads ? intervals(data, size, p, scan) : std::vector<std::size_t>{};
    const std::size_t readers = starts.empty() ? 1 : std::min<std::size_t>(threads_for(starts.size()), 8);
    const int64_t spans = starts.empty() ? 1 : scan.interval / inRow + 2;
    const int rows = static_cast<int>(std::min<int64_t>(p.down, std::max<int64_t>(8, spans * static_cast<int64_t>(readers + 2))));
    const Coefficients coefficients = makeBlocks(p, rows);
    Output out(p, coefficients, scale, false, 0, rgba, width, height);

    Progress read, sampled, coloured;
    std::vector<std::thread> behind;
    if (threads) {
        behind.reserve(2);
        try {
            behind.emplace_back([&] {
                for (int y = 0; y < p.down && read.wait(y + 1); ++y) {
                    if (y >= kKept - 1 && !coloured.wait(y - kKept + 2)) return;
                    out.samples(y);
                    sampled.reach(y + 1);
                }
            });
            behind.emplace_back([&] {
                for (int y = 0; y < p.down && sampled.wait(std::min(y + 2, p.down)); ++y) { out.pixels(y); coloured.reach(y + 1); }
            });
        } catch (const std::system_error&) {
            for (Progress* q : {&read, &sampled, &coloured}) q->give_up();
            for (std::thread& t : behind) t.join();
            behind.clear();
        }
    }
    if (behind.empty()) {
        struct : RowWatch {
            Output* out;
            int last;
            void after(int row) override {
                out->samples(row);
                if (row) out->pixels(row - 1);
                if (row == last) out->pixels(row);
            }
        } each;
        each.out = &out;
        each.last = p.down - 1;
        readScan(data, size, p, scan, true, coefficients, &each);
        return;
    }
    if (readers == 1) {
        struct : RowWatch {
            Progress *read, *sampled;
            int rows;
            void before(int row) override { if (row >= rows) sampled->wait(row - rows + 1); }
            void after(int row) override { read->reach(row + 1); }
        } each;
        each.read = &read;
        each.sampled = &sampled;
        each.rows = rows;
        readScan(data, size, p, scan, true, coefficients, &each);
    } else {
        std::mutex m;
        std::vector<bool> done(starts.size());
        std::size_t whole = 0;  // intervals done with none missing before them
        on_threads(starts.size(), [&](std::size_t i) {
            const int64_t from = static_cast<int64_t>(i) * scan.interval, count = std::min<int64_t>(scan.interval, e.count - from);
            const int last = static_cast<int>((from + count - 1) / inRow);
            if (last >= rows) sampled.wait(last - rows + 1);
            readInterval(data, size, starts[i], p, scan, from, count, true, coefficients);
            std::lock_guard lock(m);
            done[i] = true;
            while (whole < done.size() && done[whole]) ++whole;
            read.reach(whole == done.size() ? p.down : static_cast<int>(static_cast<int64_t>(whole) * scan.interval / inRow));
        }, readers);
    }
    for (std::thread& t : behind) t.join();
}

/// A picture of several: all of them, then its rows in as many parts as there are threads.
void inTurns(const uint8_t* data, std::size_t size, const Picture& p, int scale, uint8_t* rgba, int width, int height) {
    const Coefficients coefficients = makeBlocks(p, p.down);
    const int reached = readScans(data, size, p, coefficients);
    const bool smooth = wantsSmoothing(p);
    const std::size_t parts = int64_t{p.width} * p.height < 65536 ? 1 : threads_for(static_cast<std::size_t>(p.down));
    on_threads(parts, [&](std::size_t i) {
        const auto edge = [&](std::size_t k) { return static_cast<int>(static_cast<std::size_t>(p.down) * k / parts); };
        const int from = edge(i), to = edge(i + 1);
        Output out(p, coefficients, scale, smooth, reached, rgba, width, height);
        if (from) out.samples(from - 1);
        out.samples(from);
        for (int y = from; y < to; ++y) {
            if (y + 1 < p.down) out.samples(y + 1);
            out.pixels(y);
        }
    });
}

} // namespace
} // namespace jpeg

bool jpeg_decode(const uint8_t* data, std::size_t size, int scale, Image& out, std::string* why) {
    return jpeg_decode_as(data, size, scale, false, out, why);
}

bool jpeg_decode_as(const uint8_t* data, std::size_t size, int scale, bool inks, Image& out, std::string* why) {
    out = Image{};
    out.channels = 0;
    const auto no = [&](const std::string& reason) {
        if (why) *why = reason;
        return false;
    };
    if (!is_jpeg(data, size)) return no("not a JPEG");
    jpeg::Picture p;
    std::string reason;
    if (!jpeg::read(data, size, p, reason)) return no("JPEG: " + reason);
    if (inks && p.components.size() != 4) return no("JPEG: it is not of four inks");
    p.inks = inks;
    scale = std::clamp(scale, 1, 8);
    const int w = jpeg_scaled_size(p.width, scale), h = jpeg_scaled_size(p.height, scale);
    // One of several scans is all held at once, at its full size.
    if (int64_t{w} * h > int64_t{1} << 28 || (!p.simple() && int64_t{p.width} * p.height > int64_t{1} << 28)) return no("JPEG: image dimensions exceed limit");
    if (!jpeg::Output::fits(p, scale)) return no("JPEG: chroma that does not go into the picture a whole number of times");
    out.pixels.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4);
    (p.simple() ? jpeg::inOneGo : jpeg::inTurns)(data, size, p, scale, out.pixels.data(), w, h);
    out.width = w;
    out.height = h;
    out.channels = 4;
    return true;
}

} // namespace broimage::detail

namespace broimage {

bool decode_jpeg_inks(const uint8_t* data, std::size_t size, Image& out, std::string* error) {
    return detail::jpeg_decode_as(data, size, 8, true, out, error);
}

} // namespace broimage
