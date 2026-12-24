// A JPEG's markers (jpeg_format.h). What is refused and what is let pass, and
// what bytes past the end read as, follow libjpeg.

#include "jpeg_format.h"

#include <algorithm>
#include <cstring>

namespace broimage::detail::jpeg {

const std::array<uint8_t, 80> kPlace{
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63};

namespace {

constexpr int kMostSide = 65500, kMostScans = 200;  // ten or so are usual

/// The file's bytes, then ends of image without end.
struct In {
    const uint8_t* data;
    std::size_t size, at;
    int byte() {
        const std::size_t i = at++;
        return i < size ? data[i] : (i - size) & 1 ? 0xd9 : 0xff;
    }
    int two() { const int a = byte(); return a << 8 | byte(); }
};

/// The tables of motion JPEG, whose frames may come without (T.81 K.3).
HuffmanSpec standard(bool dc, bool chroma) {
    static constexpr uint8_t kCounts[4][16]{
        {0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
        {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0},
        {0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d},
        {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77}};
    // The first of the AC symbols; then all those left, in order.
    static constexpr uint8_t kLight[]{0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
                                      0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72, 0x82};
    static constexpr uint8_t kChroma[]{0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
                                       0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1};
    HuffmanSpec s;
    std::copy_n(kCounts[(dc ? 0 : 2) + chroma], 16, s.count.begin() + 1);
    std::size_t n = 0;
    if (dc) {
        for (; n < 12; ++n) s.symbols[n] = static_cast<uint8_t>(n);
        return s;
    }
    std::array<bool, 256> used{};
    const auto put = [&](uint8_t v) { s.symbols[n++] = v; used[v] = true; };
    if (chroma) for (uint8_t v : kChroma) put(v);
    else for (uint8_t v : kLight) put(v);
    for (int run = 0; run < 16; ++run)
        for (int bits = 1; bits <= 10; ++bits)
            if (const uint8_t v = static_cast<uint8_t>(run << 4 | bits); !used[v]) put(v);
    return s;
}

struct Reader {
    In in;
    Picture& out;
    std::string& why;
    std::array<std::array<uint16_t, 64>, 4> quant{};
    std::array<bool, 4> hasQuant{}, hasDc{}, hasAc{};
    std::array<HuffmanSpec, 4> dc{}, ac{};
    std::array<std::shared_ptr<const Huffman>, 4> builtDc, builtAc;
    int interval = 0, adobe = -1;
    bool jfif = false, frame = false;

    bool no(const char* reason) { why = reason; return false; }

    bool tables(bool huffman) {
        long left = in.two() - 2;
        if (huffman) {
            while (left > 16) {
                const int which = in.byte();
                HuffmanSpec s;
                int n = 0;
                for (std::size_t i = 1; i <= 16; ++i) n += s.count[i] = static_cast<uint8_t>(in.byte());
                left -= 17;
                if (n > 256 || n > left) return no("a Huffman table is wrong");
                for (int i = 0; i < n; ++i) s.symbols[static_cast<std::size_t>(i)] = static_cast<uint8_t>(in.byte());
                left -= n;
                const std::size_t at = static_cast<std::size_t>(which & ~0x10);
                if (at > 3) return no("a Huffman table has no such place");
                (which & 0x10 ? ac : dc)[at] = s;
                (which & 0x10 ? hasAc : hasDc)[at] = true;
                (which & 0x10 ? builtAc : builtDc)[at] = nullptr;
            }
        } else {
            while (left > 0) {
                const int which = in.byte();
                if ((which & 15) > 3) return no("a quantization table has no such place");
                const std::size_t at = static_cast<std::size_t>(which & 15);
                for (std::size_t i = 0; i < 64; ++i) quant[at][kPlace[i]] = static_cast<uint16_t>(which >> 4 ? in.two() : in.byte());
                hasQuant[at] = true;
                left -= which >> 4 ? 129 : 65;
            }
        }
        return !left || no("a table's length is wrong");
    }

    bool start(bool progressive) {
        if (frame) return no("two pictures in one");
        const int length = in.two(), precision = in.byte();
        out.height = in.two();
        out.width = in.two();
        const int n = in.byte();
        if (!out.width || !out.height || !n) return no("the picture is empty");
        if (length != 8 + 3 * n) return no("the frame header's length is wrong");
        if (precision != 8) return no("samples of other than 8 bits");
        if (out.width > kMostSide || out.height > kMostSide) return no("the picture is too large");
        if (n != 1 && n != 3 && n != 4) return no("neither grey, colour nor CMYK");
        out.progressive = progressive;
        out.components.resize(static_cast<std::size_t>(n));
        for (Component& c : out.components) {
            c.id = in.byte();
            const int s = in.byte();
            c.h = s >> 4;
            c.v = s & 15;
            c.table = in.byte();
            if (c.h < 1 || c.h > 4 || c.v < 1 || c.v > 4) return no("the sampling is wrong");
            out.maxH = std::max(out.maxH, c.h);
            out.maxV = std::max(out.maxV, c.v);
            c.bits.fill(-1);
            c.bitsBefore.fill(0);
        }
        const auto up = [](int a, int b) { return (a + b - 1) / b; };
        out.across = up(out.width, 8 * out.maxH);
        out.down = up(out.height, 8 * out.maxV);
        for (Component& c : out.components) {
            c.across = up(out.width * c.h, 8 * out.maxH);
            c.down = up(out.height * c.v, 8 * out.maxV);
            c.stride = out.across * c.h;
        }
        frame = true;
        return true;
    }

    std::shared_ptr<const Huffman> table(bool isDc, int which) {
        const std::size_t at = static_cast<std::size_t>(which);
        if (which > 3) return nullptr;
        auto& built = (isDc ? builtDc : builtAc)[at];
        if (built) return built;
        if ((isDc ? hasDc : hasAc)[at]) built = build((isDc ? dc : ac)[at], isDc);
        else if (!out.progressive && which < 2) built = build(standard(isDc, which), isDc);
        return built;
    }

    bool scan() {
        if (!frame) return no("a scan before the frame");
        const int length = in.two(), n = in.byte();
        if (n < 1 || n > 4 || length != 2 * n + 6) return no("the scan header's length is wrong");
        Scan s;
        s.count = n;
        std::array<int, 4> dcAt{}, acAt{}, chosen{-1, -1, -1, -1};
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            const int id = in.byte(), t = in.byte();
            std::size_t c = 0;
            while (c < out.components.size() && (id != out.components[c].id || chosen[c] >= 0)) ++c;
            if (c == out.components.size() || std::find(chosen.begin(), chosen.end(), static_cast<int>(c)) != chosen.end()) return no("a scan of an unknown component");
            chosen[i] = s.component[i] = static_cast<int>(c);
            dcAt[i] = t >> 4;
            acAt[i] = t & 15;
        }
        const int first = in.byte(), last = in.byte(), bits = in.byte();
        s.interval = interval;
        s.start = in.at;
        if (n > 1) {
            int blocks = 0;
            for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                const Component& c = out.components[static_cast<std::size_t>(s.component[i])];
                blocks += c.h * c.v;
            }
            if (blocks > 10) return no("too much in an MCU");
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            Component& c = out.components[static_cast<std::size_t>(s.component[i])];
            if (c.hasQuant) continue;
            if (c.table > 3 || !hasQuant[static_cast<std::size_t>(c.table)]) return no("a quantization table is missing");
            c.quant = quant[static_cast<std::size_t>(c.table)];
            c.hasQuant = true;
        }
        if (out.progressive) {
            s.first = first;
            s.last = last;
            s.high = bits >> 4;
            s.low = bits & 15;
            if ((!first ? last != 0 : first > last || last > 63 || n != 1) || (s.high && s.low != s.high - 1) || s.low > 13) return no("the progression is wrong");
        }
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            const bool needsDc = !out.progressive || (!s.first && !s.high), needsAc = !out.progressive || s.first;
            if (needsDc && !(s.dc[i] = table(true, dcAt[i]))) return no("a Huffman table is missing or wrong");
            if (needsAc && !(s.ac[i] = table(false, acAt[i]))) return no("a Huffman table is missing or wrong");
        }
        if (out.progressive)
            for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
                Component& c = out.components[static_cast<std::size_t>(s.component[i])];
                for (std::size_t k = static_cast<std::size_t>(std::min(s.first, 1)); k <= static_cast<std::size_t>(std::max(s.last, 9)); ++k) c.bitsBefore[k] = out.scans.empty() ? int8_t{0} : c.bits[k];
                for (std::size_t k = static_cast<std::size_t>(s.first); k <= static_cast<std::size_t>(s.last); ++k) c.bits[k] = static_cast<int8_t>(s.low);
            }
        out.scans.push_back(std::move(s));
        return true;
    }

    void told(int marker) {  // JFIF, Adobe
        const int left = std::max(0, in.two() - 2), n = std::min(left, 14);
        std::array<uint8_t, 14> d{};
        for (int i = 0; i < n; ++i) d[static_cast<std::size_t>(i)] = static_cast<uint8_t>(in.byte());
        in.at += static_cast<std::size_t>(left - n);
        if (marker == 0xe0 && n >= 14 && !std::memcmp(d.data(), "JFIF", 5)) jfif = true;
        if (marker == 0xee && n >= 12 && !std::memcmp(d.data(), "Adobe", 5)) adobe = d[11];
    }

    void colours() {
        const auto& c = out.components;
        if (c.size() == 1) out.colours = Picture::Grey;
        else if (c.size() == 4) out.colours = adobe <= 0 ? Picture::Cmyk : Picture::Ycck;
        else if (jfif) out.colours = Picture::YCbCr;
        else if (adobe >= 0) out.colours = adobe ? Picture::YCbCr : Picture::Rgb;
        else out.colours = c[0].id == 'R' && c[1].id == 'G' && c[2].id == 'B' ? Picture::Rgb : Picture::YCbCr;
    }

    /// Until the end of the image, or of the one scan that is all of it.
    bool run() {
        in.at = 2;
        for (;;) {
            // Behind a scan its restarts are met here too, and passed over.
            const int m = nextMarker(in.data, in.size, in.at);
            if (m == 0xd9) return !out.scans.empty() || no("there is no picture in it");
            if (m == 0xda) {
                if (!scan()) return false;
                if (out.scans.size() == 1) colours();
                if (out.simple() || out.scans.size() == static_cast<std::size_t>(kMostScans)) return true;
                continue;
            }
            if (m == 0xc4 || m == 0xdb) { if (!tables(m == 0xc4)) return false; }
            else if (m == 0xc0 || m == 0xc1 || m == 0xc2) { if (!start(m == 0xc2)) return false; }
            else if (m == 0xc3 || (m >= 0xc5 && m <= 0xcf && m != 0xcc)) return no("a kind of JPEG that is not read (arithmetic, lossless or hierarchical)");
            else if (m == 0xdd) {
                if (in.two() != 4) return no("the restart interval's length is wrong");
                interval = in.two();
            }
            else if (m == 0xe0 || m == 0xee) told(m);
            else if ((m > 0xe0 && m <= 0xef) || m == 0xfe || m == 0xdc || m == 0xcc) in.at += static_cast<std::size_t>(std::max(0, in.two() - 2));
            else if (m >= 0xd0 && m <= 0xd7) continue;
            else if (out.scans.empty() && m != 1) return no(m == 0xd8 ? "two JPEGs in one" : "an unknown marker");
            // Behind a scan it is a byte of that gone wrong.
        }
    }
};

} // namespace

int nextMarker(const uint8_t* data, std::size_t size, std::size_t& at) {
    while (at < size) {
        const void* const found = std::memchr(data + at, 0xff, size - at);
        if (!found) break;
        at = static_cast<std::size_t>(static_cast<const uint8_t*>(found) - data);
        while (at < size && data[at] == 0xff) ++at;
        if (at >= size) break;
        if (const int m = data[at++]) return m;
    }
    at = std::max(at, size);
    return 0xd9;
}

bool read(const uint8_t* data, std::size_t size, Picture& out, std::string& why) {
    Reader r{.in = {data, size, 2}, .out = out, .why = why};
    if (!r.run() && out.scans.empty()) return false;
    why.clear();
    // Below where an only scan ends, nothing was told but the means.
    if (out.scans.size() == 1) for (Component& c : out.components) c.bitsBefore.fill(-1);
    return true;
}

} // namespace broimage::detail::jpeg
