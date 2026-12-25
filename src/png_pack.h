#pragma once
// Internal: what PNG's writers share: Deflate, the rows' filters, the sums and
// the chunks.

#include <cstddef>
#include <cstdint>
#include <vector>

namespace broimage::detail {

/// data[from, to) deflated on to `out`, whole bytes at the end; matches may reach back before `from`.
void deflate_run(const uint8_t* data, std::size_t from, std::size_t to, bool last, std::vector<uint8_t>& out);
/// All of it, for the fewest bits: each piece's matches chosen by what they cost
/// under the codes they lead to, a few times over. Some fifty times slower.
void deflate_small(const uint8_t* data, std::size_t size, std::vector<uint8_t>& out);

/// One row under `filter` (0 to 4), into `out` without the filter's number. `up` is null at the top.
void png_filter(int filter, const uint8_t* row, const uint8_t* up, int bytes, int bpp, uint8_t* out);
/// The same into `out`, its filter first: the one that leaves the least of the five. `tried`: room for a row.
void png_filter_row(const uint8_t* row, const uint8_t* up, int bytes, int bpp, std::vector<uint8_t>& tried, uint8_t* out);

uint32_t adler_of(const uint8_t* p, std::size_t n);
/// Of two runs one after the other, the second `n` long.
uint32_t adler_joined(uint32_t one, uint32_t two, std::size_t n);

void png_put32(uint8_t* p, uint32_t v);
/// The signature and the head.
std::vector<uint8_t> png_begin(int width, int height, int depth, int kind);
/// A chunk of what follows the eight bytes at `at`, left for its length and kind.
void png_close(std::vector<uint8_t>& out, std::size_t at, const char* kind);

} // namespace broimage::detail
