// Lossless JPEG (ITU T.81, annex H), as cameras and DNG converters write it (dng.h).

#include "dng.h"

#include <algorithm>
#include <cstring>

namespace broimage::detail {

namespace {

/// Bits of the coded data, stuffing taken out; nothing but zeros from a marker on.
class Coded {
public:
    Coded(const uint8_t* d, std::size_t n, std::size_t at) : d_(d), n_(n), at_(at) {}
    uint32_t peek16() {
        while (count_ < 16) {
            uint8_t b = 0;
            if (at_ < n_) {
                b = d_[at_];
                if (b == 0xFF && (at_ + 1 >= n_ || d_[at_ + 1])) {
                    b = 0;
                    ++past_;
                } else {
                    at_ += b == 0xFF ? 2 : 1;
                }
            } else {
                ++past_;
            }
            held_ = held_ << 8 | b;
            count_ += 8;
        }
        return uint32_t(held_ >> (count_ - 16)) & 0xFFFF;
    }
    void skip(int n) { count_ -= n; }
    uint32_t read(int n) {
        const uint32_t v = peek16() >> (16 - n);
        skip(n);
        return v;
    }
    bool over() const { return past_ > 8; }
    /// On to behind the restart marker that has to come next.
    bool restart() {
        held_ = 0;
        count_ = past_ = 0;
        while (at_ + 1 < n_ && !(d_[at_] == 0xFF && d_[at_ + 1] && d_[at_ + 1] != 0xFF)) ++at_;
        if (at_ + 1 >= n_ || d_[at_ + 1] < 0xD0 || d_[at_ + 1] > 0xD7) return false;
        at_ += 2;
        return true;
    }

private:
    const uint8_t* d_;
    std::size_t n_, at_;
    uint64_t held_ = 0;
    int count_ = 0, past_ = 0;
};

} // namespace

bool lossless_jpeg(const uint8_t* d, std::size_t n, std::size_t expected, std::vector<uint16_t>& out) {
    out.clear();
    if (!d || n < 4 || d[0] != 0xFF || d[1] != 0xD8) return false;
    std::array<std::vector<uint16_t>, 4> tables;  // by the next 16 bits: length << 8 | how many bits follow
    std::size_t width = 0, height = 0, channels = 0, interval = 0;
    int precision = 0;
    std::array<uint8_t, 4> ids{}, use{};
    for (std::size_t at = 2; n - at >= 4;) {
        if (d[at] != 0xFF) return false;
        const uint8_t marker = d[at + 1];
        if (marker == 0xFF) {
            ++at;
            continue;
        }
        const std::size_t size = std::size_t(d[at + 2]) << 8 | d[at + 3];
        if (size < 2 || size > n - at - 2) return false;
        const uint8_t* p = d + at + 4;
        const std::size_t length = size - 2;
        at += 2 + size;
        if (marker == 0xC4) {
            for (std::size_t i = 0; i < length;) {
                if (length - i < 17 || (p[i] & 0xF) > 3 || p[i] >> 4) return false;
                std::vector<uint16_t>& t = tables[p[i] & 3];
                const uint8_t *count = p + i + 1, *symbol = p + i + 17;
                std::size_t symbols = 0;
                for (int k = 0; k < 16; ++k) symbols += count[k];
                if (symbols > length - i - 17) return false;
                t.assign(65536, 0);
                std::size_t code = 0;  // left against the 16 bits
                for (int bits = 1; bits <= 16; ++bits)
                    for (int k = 0; k < count[bits - 1]; ++k, ++symbol) {
                        const std::size_t span = std::size_t(1) << (16 - bits);
                        if (code + span > 65536 || *symbol > 16) return false;
                        std::fill_n(t.begin() + std::ptrdiff_t(code), span, uint16_t(bits << 8 | *symbol));
                        code += span;
                    }
                i += 17 + symbols;
            }
        } else if (marker == 0xC3) {
            if (length < 6) return false;
            precision = p[0];
            height = std::size_t(p[1]) << 8 | p[2];
            width = std::size_t(p[3]) << 8 | p[4];
            channels = p[5];
            if (precision < 2 || precision > 16 || !width || !height || !channels || channels > 4 || length < 6 + channels * 3) return false;
            for (std::size_t c = 0; c < channels; ++c) {
                ids[c] = p[6 + c * 3];
                if (p[7 + c * 3] != 0x11) return false;
            }
        } else if (marker == 0xDD) {
            if (length < 2) return false;
            interval = std::size_t(p[0]) << 8 | p[1];
        } else if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC8 && marker != 0xCC) {
            return false;
        } else if (marker == 0xDA) {
            if (!channels || length < 4 + channels * 2 || p[0] != channels) return false;
            for (std::size_t c = 0; c < channels; ++c) {
                if (p[1 + c * 2] != ids[c]) return false;
                use[c] = p[2 + c * 2] >> 4;
                if (use[c] > 3 || tables[use[c]].empty()) return false;
            }
            const int predictor = p[1 + channels * 2], shift = p[3 + channels * 2] & 15;
            const std::size_t line = width * channels;
            if (predictor < 1 || predictor > 7 || shift >= precision || line * height < expected || interval % width) return false;
            // A sample takes a bit at the least.
            if (expected / 8 > n - at) return false;
            const std::size_t rows = (expected + line - 1) / line;
            out.resize(rows * line);
            Coded bits(d, n, at);
            for (std::size_t y = 0, first = 0; y < rows; ++y) {
                if (interval && y && y % (interval / width) == 0) {
                    if (!bits.restart()) return false;
                    first = y;
                }
                uint16_t* row = out.data() + y * line;
                const uint16_t* up = y > first ? row - line : nullptr;
                for (std::size_t i = 0; i < line; ++i) {
                    int guess;
                    if (i < channels) {
                        guess = up ? up[i] : 1 << (precision - shift - 1);
                    } else if (!up || predictor == 1) {
                        guess = row[i - channels];
                    } else {
                        const int a = row[i - channels], b = up[i], c = up[i - channels];
                        switch (predictor) {
                        case 2: guess = b; break;
                        case 3: guess = c; break;
                        case 4: guess = a + b - c; break;
                        case 5: guess = a + ((b - c) >> 1); break;
                        case 6: guess = b + ((a - c) >> 1); break;
                        default: guess = (a + b) >> 1; break;
                        }
                    }
                    const uint16_t code = tables[use[i % channels]][bits.peek16()];
                    if (!code) return false;
                    bits.skip(code >> 8);
                    const int more = code & 255;
                    int change = 0;
                    if (more == 16) {
                        change = 32768;
                    } else if (more) {
                        change = int(bits.read(more));
                        if (change < 1 << (more - 1)) change += 1 - (1 << more);
                    }
                    row[i] = uint16_t(guess + change);
                }
                if (bits.over()) return false;
            }
            if (shift) for (uint16_t& v : out) v = uint16_t(v << shift);
            out.resize(expected);
            return true;
        }
    }
    return false;
}

} // namespace broimage::detail
