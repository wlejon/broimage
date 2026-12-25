#pragma once
// Internal: what a file says its numbers mean as colours, and the way from
// there to a space a caller asks for. An ICC profile of 1, 3 or 4 inputs: by
// matrix and curves (or a gray curve), or by its tables (mft1, mft2, mAB), the
// perceptual ones first, their black taken to black. Or primaries and a curve
// named by number (H.273), as PNG's cICP, HEIF's nclx and JPEG XL have them.

#include "broimage/decode.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace broimage::detail {

struct Colour {
    std::vector<uint8_t> icc;
    bool coded = false;  // by what follows, where there is no profile
    std::array<double, 8> xy{0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290};  // red, green, blue, white
    int transfer = 13;   // H.273's; 0: a power of 1 / gamma
    double gamma = 1;    // as PNG tells it: 0.45455
    bool plain() const { return icc.empty() && !coded; }
    /// By H.273's number. False for one that is not known; nothing changes then.
    bool primaries(int code);
};

/// What `data` says of its colours; plain where it says nothing, or sRGB.
Colour find_colour(const uint8_t* data, std::size_t size);

class ColourTransform {
public:
    /// False where the profile is none of the kinds read.
    bool make(const Colour& from, ColorSpace to);
    bool same() const { return same_; }      // no change worth making
    int inputs() const { return inputs_; }   // 1, 3 or 4

    /// Straight RGBA as the file has it, in place, to the space's own encoding. Alpha stays.
    void run(uint8_t* rgba, std::size_t width, std::size_t height) const;
    void run(uint16_t* rgba, std::size_t width, std::size_t height) const;
    /// The same, to linear light in the space's primaries, not cut off.
    void run(const uint8_t* in, float* out, std::size_t width, std::size_t height) const;
    void run(const uint16_t* in, float* out, std::size_t width, std::size_t height) const;
    /// Four inks, 1 all of it told as 0 (Photoshop's way), to RGBA.
    void inks(const uint8_t* cmyk, uint8_t* rgba, std::size_t width, std::size_t height) const;
    /// Linear light in the source's primaries to linear light in the space's.
    void linear(float* rgba, std::size_t width, std::size_t height) const;

private:
    struct Curve {
        std::vector<float> table;  // else the formula: x >= d ? (a x + b)^g + e : c x + f
        double g = 1, a = 1, b = 0, c = 0, d = 0, e = 0, f = 0;
        double at(double x) const;
    };
    struct Table {  // curves, a grid, curves, a matrix, curves
        std::vector<Curve> first, middle, last;
        std::vector<uint32_t> side;
        std::vector<float> grid;
        std::array<double, 12> matrix{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
        int pcs = 0;  // 0 XYZ, 1 Lab, 2 Lab as version 2 wrote 16 bits of it
        int outputs = 3;
    };
    static bool read_curve(const uint8_t* d, std::size_t n, Curve& out, std::size_t* took = nullptr);
    static bool read_table(const uint8_t* d, std::size_t n, int inputs, bool lab, Table& out);
    bool read_profile(const std::vector<uint8_t>& p);
    std::array<double, 3> through(const double* in) const;    // the tables, to XYZ by D50
    std::array<double, 3> evaluate(const double* in) const;   // any kind, to linear light in the space
    void bake();
    void sample(const float* in, float* out) const;           // from the baked grid, encoded
    template <class T, class U>
    void convert(const T* in, U* out, std::size_t width, std::size_t height) const;

    int inputs_ = 3, transfer_ = 13;
    bool same_ = false, by_table_ = false, bright_ = false, wide_curve_ = false;
    std::array<Curve, 3> curve_;
    std::array<double, 9> matrix_{};    // to linear light in the space: from the source's, or from XYZ by D50
    Table table_;
    double black_ = 0;
    std::vector<float> baked_;
    uint32_t steps_ = 0;
};

using Matrix3 = std::array<double, 9>;  // a row at a time
Matrix3 product(const Matrix3& a, const Matrix3& b);
Matrix3 inverted(const Matrix3& m);  // all zeros where there is no inverse
/// XYZ under a white of this chromaticity to XYZ under D50, and from there to linear light.
Matrix3 adapted_to_d50(double x, double y);
Matrix3 from_d50(ColorSpace to);

/// The matrix of linear light in `from`'s primaries to linear light in `to`'s.
std::array<double, 9> between_primaries(const std::array<double, 8>& from, ColorSpace to);

/// RGBA in linear light under the space's own curve, cut off at 0 and 1.
void encode_colour(const float* in, uint8_t* out, std::size_t width, std::size_t height, ColorSpace space);
void encode_colour(const float* in, uint16_t* out, std::size_t width, std::size_t height, ColorSpace space);

/// The ICC profile a JPEG XL codes as `coded`; empty where it is broken.
std::vector<uint8_t> jxl_profile(const std::vector<uint8_t>& coded);

} // namespace broimage::detail
