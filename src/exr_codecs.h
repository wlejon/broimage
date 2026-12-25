#pragma once
// Internal: the compressions of an OpenEXR chunk. Each decoder fills exactly
// `size` bytes, laid out as an uncompressed chunk (little-endian samples, line
// by line, and in a line channel by channel), or returns false.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace broimage::detail {

/// One channel's part of a chunk.
struct ExrSpan {
    uint32_t type = 1;     // 0 uint, 1 half, 2 float
    uint32_t w = 0, h = 0; // samples in the chunk
    uint32_t every = 1;    // it has a row on lines that are multiples of this
    bool perceptual = false;  // B44: logarithms were stored; DWA: the numbers are, as they are
    std::string name;         // DWA goes by it
};

struct ExrChunk {
    int32_t y = 0;        // the first line
    uint32_t lines = 0;
    std::vector<ExrSpan> channels;
};

bool exr_rle(const uint8_t* src, std::size_t n, uint8_t* dst, std::size_t size);
bool exr_zip(const uint8_t* src, std::size_t n, uint8_t* dst, std::size_t size);
bool exr_piz(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size);
bool exr_pxr24(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size);
bool exr_b44(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size);

/// DWAA and DWAB, which differ in how many lines a chunk has (exr_dwa.cpp).
bool exr_dwa(const uint8_t* src, std::size_t n, const ExrChunk& chunk, uint8_t* dst, std::size_t size);

/// What several of them are made of. PIZ's Huffman code: as many numbers as `out` has room for.
bool exr_unhuffman(const uint8_t* src, std::size_t n, std::vector<uint16_t>& out);
/// Runs, exactly `size` bytes of them.
bool exr_unrun(const uint8_t* src, std::size_t n, std::vector<uint8_t>& out, std::size_t size);
/// Channels whole, one after another, put in a chunk's order.
void exr_interleave(const ExrChunk& chunk, const uint8_t* whole, uint8_t* dst);

/// Compressed; empty when that is no smaller, and the bytes are to be stored as they are.
std::vector<uint8_t> exr_pack(const uint8_t* src, std::size_t n, bool rle);

} // namespace broimage::detail
