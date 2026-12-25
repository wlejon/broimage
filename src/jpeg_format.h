#pragma once
// Internal: what a JPEG says before its pixels, and its coefficients.
// jpeg_read.cpp reads the markers, jpeg_scan.cpp the coded coefficients,
// jpeg_pixels.cpp makes pixels of them, decode_jpeg.cpp has them all done.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace broimage::detail::jpeg {

/// Where the k-th coefficient goes. A run may lead past the last: all there.
extern const std::array<uint8_t, 80> kPlace;

/// A Huffman code, ready to be looked up.
struct Huffman {
    static constexpr int kLook = 10;
    struct Whole { int16_t value; uint8_t run, bits; };  // a code and the number after it at once; bits 0: neither fits
    std::array<uint16_t, 1 << kLook> look;  // bits << 8 | symbol; 0 where the code is longer
    std::array<Whole, 1 << kLook> whole;
    std::array<int32_t, 17> last;    // the last code of each length, -1 for none
    std::array<int32_t, 17> offset;  // from a code to its symbol
    std::array<uint8_t, 256> symbols;
};
struct HuffmanSpec {
    std::array<uint8_t, 17> count{};
    std::array<uint8_t, 256> symbols{};
};
/// Null when the lengths make no code, or a DC code has symbols it cannot.
std::shared_ptr<const Huffman> build(const HuffmanSpec& spec, bool dc);

struct Component {
    int id = 0, h = 1, v = 1, table = 0;
    std::array<uint16_t, 64> quant{};  // as they stood at its first scan
    bool hasQuant = false;
    int across = 0, down = 0;   // blocks with picture in them
    int stride = 0;             // blocks in a row, whole MCUs of them
    /// How exactly each coefficient is known: its lowest bit, -1 not at all.
    /// And as it was before the last scan it was in.
    std::array<int8_t, 64> bits, bitsBefore;
};

struct Scan {
    int count = 0;
    std::array<int, 4> component{};
    std::array<std::shared_ptr<const Huffman>, 4> dc, ac;
    int first = 0, last = 63, high = 0, low = 0;  // progressive: which coefficients, which bits
    int interval = 0;                             // MCUs between restarts, or 0
    std::size_t start = 0;                        // in the file, or past its end
};

struct Picture {
    int width = 0, height = 0;
    bool progressive = false;
    int maxH = 1, maxV = 1;
    int across = 0, down = 0;  // MCUs, of all components
    std::vector<Component> components;
    enum { Grey, Rgb, YCbCr, Cmyk, Ycck } colours = Grey;
    std::vector<Scan> scans;
    bool inks = false;         // four components are wanted as they are, not as RGB
    /// One scan with everything in it.
    bool simple() const { return !progressive && scans[0].count == static_cast<int>(components.size()); }
};

/// The file as far as it can be followed: what is wrong after a first scan ends
/// it there. False (`why`) when there is no picture to be had.
bool read(const uint8_t* data, std::size_t size, Picture& out, std::string& why);

/// The next marker at or after `at`, which is left behind it; the end of the
/// data is an end of image.
int nextMarker(const uint8_t* data, std::size_t size, std::size_t& at);

/// A component's coefficients, 64 to a block, `rows` MCU rows of them going round.
struct Blocks {
    std::unique_ptr<int16_t[], void (*)(void*)> data{nullptr, nullptr};
    int stride = 0, v = 1, rows = 1;
    int16_t* row(int blockRow) const {
        return data.get() + static_cast<std::size_t>(blockRow / v % rows * v + blockRow % v) * static_cast<std::size_t>(stride) * 64;
    }
};
using Coefficients = std::array<Blocks, 4>;
Coefficients makeBlocks(const Picture& picture, int rows);

/// Where a scan's restart intervals start, if its markers are all as they should be; else empty.
std::vector<std::size_t> intervals(const uint8_t* data, std::size_t size, const Picture& picture, const Scan& scan);
/// How many MCUs there are in a scan, in a row of them, and rows of them in a row of the picture's.
struct Extent { int64_t count; int across, rows; };
Extent extent(const Picture& picture, const Scan& scan);

/// One interval, `count` MCUs from the `from`th. Blocks are emptied first if `fresh`.
void readInterval(const uint8_t* data, std::size_t size, std::size_t at, const Picture& picture, const Scan& scan, int64_t from, int64_t count, bool fresh, const Coefficients& out);
/// A whole scan, whatever its markers: the last MCU row its data reached. `before(row)` is told
/// ahead of each MCU row, `after` behind it. Damaged, a scan can write past the coefficients it
/// is of; with `strayed` it does not, and says so.
struct RowWatch { virtual void before(int) {} virtual void after(int) {} virtual ~RowWatch() = default; };
int readScan(const uint8_t* data, std::size_t size, const Picture& picture, const Scan& scan, bool fresh, const Coefficients& out, RowWatch* watch = nullptr, bool* strayed = nullptr);

} // namespace broimage::detail::jpeg
