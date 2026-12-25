#pragma once
// Internal: zlib-wrapped Deflate, written by stb_image_write's compressor,
// which its header does not declare. (Reading it: tiff_inflate, tiff_codecs.h.)

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

extern "C" unsigned char* stbi_zlib_compress(unsigned char* data, int data_len, int* out_len, int quality);

namespace broimage::detail {

/// Empty when it cannot be done.
inline std::vector<uint8_t> deflated(const uint8_t* data, std::size_t size) {
    std::vector<uint8_t> out;
    if (size > std::size_t(std::numeric_limits<int>::max()) / 2) return out;
    int n = 0;
    unsigned char* z = stbi_zlib_compress(const_cast<unsigned char*>(data), int(size), &n, 8);
    if (z) out.assign(z, z + n);
    std::free(z);
    return out;
}

} // namespace broimage::detail
