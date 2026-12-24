#pragma once
// Internal: pixels of a JPEG's coefficients: the transform, chroma made as
// fine as the light, and colours. All to the bit as libjpeg-turbo's default
// decode (its accurate integer transform, its "fancy" upsampling); scaled to
// sizes other than 8, 4, 2 and 1 within a level or two of it.

#include <cstddef>
#include <cstdint>

namespace broimage::detail::jpeg {

/// A block, `side` x `side` of it: 1 to 8, 10, 12 or 14.
void transform(const int16_t* coefficients, const uint16_t* quant, int side, uint8_t* to, std::size_t stride);

/// A row of samples twice as wide, each new one three parts the nearer and one the
/// further. `other` is the next nearest row, for one of half the height too. Writes 2n, and up to 15 beyond.
void widen(const uint8_t* near, const uint8_t* other, int n, uint8_t* to, int16_t* room);  // room: n + 24
/// A row of half the height only: `below` when `other` is the one below.
void between(const uint8_t* near, const uint8_t* other, bool below, int n, uint8_t* to);

/// These read and write by sixteens: rows with room to the next multiple.
void colourYcc(const uint8_t* y, const uint8_t* cb, const uint8_t* cr, int n, uint8_t* rgba);
void colourRgb(const uint8_t* r, const uint8_t* g, const uint8_t* b, int n, uint8_t* rgba);
/// Of inks as Adobe writes them, turned over; `ycc`: the first three as YCbCr.
void colourInks(const uint8_t* c, const uint8_t* m, const uint8_t* y, const uint8_t* k, bool ycc, int n, uint8_t* rgba);

} // namespace broimage::detail::jpeg
