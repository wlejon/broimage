#pragma once
// Internal: VP8's work on pixels: guesses from the neighbours, what is added
// to them, the edges smoothed, and colours made of light and chroma.

#include <cstddef>
#include <cstdint>

namespace broimage::detail::vp8 {

/// A block is made in a buffer of rows this far apart, its neighbours' pixels
/// around it: the row above from -kRow - 1 on, the column to the left at -1.
inline constexpr int kRow = 32;

enum Guess : uint8_t { Mean, Gradient, Vertical, Horizontal, DownRight, VerticalRight, DownLeft, VerticalLeft, HorizontalDown, HorizontalUp };

void guess4(Guess how, uint8_t* to);
/// Of 16 or 8 a side; a mean is of the neighbours there are.
void guessBlock(Guess how, int side, bool left, bool above, uint8_t* to);

void addResidual(const int16_t* coefficients, uint8_t* to);  // 4x4
void addFlat(int dc, uint8_t* to);
/// The sixteen first coefficients of a block's 4x4s out of their own transform.
void spreadFirst(const int16_t* in, int16_t* coefficients);

/// How hard an edge is smoothed.
struct Smooth {
    int edge = 0;   // the most the step across it may be
    int inner = 0;  // and those beside it
    int sharp = 0;  // beyond this between neighbours it is left mostly alone
};

/// Sixteen pixels along an edge: of one plane, or eight each of two when `b`
/// is given. Across: `a` is the first pixel after the edge in the first row.
/// Down: `up` is four rows before the edge and `a` the row after it.
void smoothAcross(uint8_t* a, uint8_t* b, std::ptrdiff_t stride, Smooth s, bool blockEdge);
void smoothDown(uint8_t* upA, uint8_t* a, uint8_t* upB, uint8_t* b, std::ptrdiff_t stride, Smooth s, bool blockEdge);
void smoothSimplyAcross(uint8_t* a, std::ptrdiff_t stride, int edge);
void smoothSimplyDown(uint8_t* up, uint8_t* a, std::ptrdiff_t stride, int edge);

/// A row of pixels: its light, and the chroma rows nearest it and next nearest.
struct ChromaRow { const uint8_t *u, *v; };
void colourRow(const uint8_t* light, ChromaRow near, ChromaRow next, int width, uint8_t* rgba);

} // namespace broimage::detail::vp8
