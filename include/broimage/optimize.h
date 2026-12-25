#pragma once

// The smallest file that looks as wanted. Each lossy format's quality is searched
// for the least whose picture, read back by broimage's own decoders, differs from
// the original by no more than is allowed (VisibleDifference, visible.h), and is
// weighed against the lossless forms.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace broimage {

struct OptimizeOptions {
    double seen = 1;   // the most VisibleDifference allowed; 0 or less: lossless forms only
    bool jpeg = true;  // for pictures without alpha
    bool webp = true;  // lossy and lossless
    bool jxl = true;   // lossy and lossless
    bool png = true;
    /// Writes the picture as AVIF at `quality` 1 to 100, for a host with an
    /// encoder: broimage has none. Called on the caller's own thread.
    std::function<bool(std::vector<uint8_t>& out, int quality)> avif;
};

struct OptimizedFile {
    std::string format;          // "jpeg", "webp", "jxl", "png" or "avif"
    int quality = -1;            // the encoder's own, -1 without loss
    bool full_colour = false;    // a JPEG's chroma at full size
    double seen = 0;
    std::vector<uint8_t> bytes;
};

/// One file for each format allowed that could hold the picture as wanted, the
/// smallest first; rows of 1 to 4 channels lie close. Empty when there is none.
/// Slow: some dozens of files are written and read, on several threads; the
/// same picture gives the same files on any number of them.
std::vector<OptimizedFile> optimize_image(const uint8_t* pixels, int width, int height, int channels, const OptimizeOptions& options = {});

} // namespace broimage
