#pragma once
// Internal: what a lossless WebP did to its pixels to make them small, undone.
// A pixel is 0xAARRGGBB.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace broimage::detail {

struct LosslessTransform {
    enum Kind : uint8_t { Predictor, Colour, SubtractGreen, Palette } kind = Predictor;
    int bits = 0;   // of a block's side; for a palette, of the pixels in one
    int width = 0;  // of the picture it gives
    std::vector<uint32_t> data;
};

inline uint32_t addPixels(uint32_t a, uint32_t b) {
    return (((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u) | (((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu);
}

void pixelsToRgba(const uint32_t* from, int n, uint8_t* to);

/// Undoes a picture's transforms, a few rows after a few rows.
class LosslessUndo {
public:
    LosslessUndo(const std::vector<LosslessTransform>& transforms, int width);
    /// Rows y to y + n (16 at most), those before them done already.
    const uint32_t* rows(const uint32_t* stored, int y, int n);

private:
    const std::vector<LosslessTransform>& transforms_;
    std::unique_ptr<uint32_t[]> memory_;
    uint32_t* work_;            // with room for a row above it
    std::vector<uint32_t> above_;  // the predictor's last row
};

} // namespace broimage::detail
