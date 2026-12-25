#pragma once
// Internal: what a JPEG XL codestream says of itself (ISO/IEC 18181-1,
// annexes A, D, E, F): the picture's header and each frame's.

#include "jxl_entropy.h"

#include <array>
#include <cstdint>
#include <vector>

namespace broimage::detail::jxl {

struct Depth { bool real = false; uint32_t bits = 8, exponent = 0; };

struct Extra {
    uint32_t kind = 0;  // 0 alpha, 1 depth, 2 spot colour, 3 selection, 4 black, ...
    Depth depth;
    uint32_t shift = 0;
    bool premultiplied = false;
};

struct ImageHeader {
    uint32_t w = 0, h = 0;
    uint32_t orientation = 1;  // as EXIF's
    bool preview = false;
    uint32_t preview_w = 0, preview_h = 0;
    bool animated = false, timecodes = false;
    uint32_t ticks = 100, tick_parts = 1, loops = 0;  // ticks / tick_parts a second
    Depth depth;
    std::vector<Extra> extra;
    bool xyb = true, icc = false, gray = false;
    uint32_t transfer = 13;  // 1 BT.709, 8 linear, 13 sRGB, 16 PQ, 17 DCI, 18 HLG; 0: by `gamma`
    float gamma = 1;
    float peak = 255;  // nits
    std::array<double, 8> xy{0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290};  // red, green, blue, white
    std::vector<uint8_t> profile;  // as it is coded: jxl_profile() makes an ICC profile of it
    std::array<float, 9> opsin{11.031566901960783f, -9.866943921568629f, -0.16462299647058826f,
                               -3.254147380392157f, 4.418770392156863f, -0.16462299647058826f,
                               -3.6588512862745097f, 2.7129230470588235f, 1.9459282392156863f};
    std::array<float, 3> opsin_bias{-0.0037930732552754493f, -0.0037930732552754493f, -0.0037930732552754493f};
    std::array<float, 4> quant_bias{1 - 0.05465007330715401f, 1 - 0.07005449891748593f, 1 - 0.049935103337343655f, 0.145f};
    std::vector<float> up2, up4, up8;  // empty: the usual ones

    /// The first extra channel that is alpha, or -1.
    int alpha() const {
        for (std::size_t i = 0; i < extra.size(); ++i) if (extra[i].kind == 0) return int(i);
        return -1;
    }
    uint32_t colours() const { return gray && !xyb ? 1u : 3u; }
};

/// From the codestream's first byte. Left where the first frame begins.
ImageHeader read_image_header(Bits& b);

struct Blend { uint32_t mode = 0, alpha = 0, source = 0; bool clamp = false; };  // 0 replace, 1 add, 2 blend, 3 add by alpha, 4 multiply

struct Pass { uint32_t shift = 0; int least = 0, most = 2; };  // and the modular channels it brings, by how often halved

struct FrameHeader {
    enum Kind : uint32_t { Regular, Lf, Reference, Skip };
    uint32_t kind = Regular;
    bool modular = false, ycbcr = false;
    uint64_t flags = 0;
    bool noise() const { return flags & 1; }
    bool patches() const { return flags & 2; }
    bool splines() const { return flags & 16; }
    bool from_lf() const { return flags & 32; }
    bool rough_lf() const { return flags & 128; }  // the smoothing of flat places left out
    std::array<int, 3> hs{}, vs{};  // how often each channel is halved
    uint32_t up = 1;
    std::vector<uint32_t> extra_up;
    uint32_t group_shift = 1, x_scale = 3, b_scale = 2;
    std::vector<Pass> passes{Pass{}};
    uint32_t level = 0;
    bool cropped = false;
    int32_t x0 = 0, y0 = 0;
    uint32_t w = 0, h = 0;  // on the canvas
    Blend blend;
    std::vector<Blend> extra_blend;
    uint32_t duration = 0;
    bool last = true;
    uint32_t save_as = 0;
    bool save_plain = false;  // before the colours are made
    // The filters.
    bool gaborish = true;
    std::array<std::array<float, 2>, 3> gab{{{0.115169525f, 0.061248592f}, {0.115169525f, 0.061248592f}, {0.115169525f, 0.061248592f}}};
    uint32_t epf = 2;
    std::array<float, 8> sharp{0, 1 / 7.f, 2 / 7.f, 3 / 7.f, 4 / 7.f, 5 / 7.f, 6 / 7.f, 1};
    std::array<float, 3> epf_scale{40, 5, 3.5f};
    float epf_quant = 0.46f, epf_first = 0.9f, epf_last = 6.5f, epf_border = 2 / 3.f, epf_modular = 1;

    bool normal() const { return kind == Regular || kind == Skip; }
    bool shown() const { return normal() && (last || duration > 0); }
    bool referable() const { return !last && kind != Lf && (duration == 0 || save_as != 0); }
    bool halved() const { return hs[0] | hs[1] | hs[2] | vs[0] | vs[1] | vs[2]; }
};

/// How a frame is cut up.
struct Layout {
    uint32_t w = 0, h = 0;    // as coded: before upsampling
    uint32_t group = 0;       // a group's side, in pixels
    uint32_t bw = 0, bh = 0;  // in blocks of 8
    uint32_t gx = 0, gy = 0, lx = 0, ly = 0;  // groups, and groups of the low frequencies (8 times the side)
    uint32_t groups() const { return gx * gy; }
    uint32_t lf_groups() const { return lx * ly; }
};
Layout layout_of(const FrameHeader& f);

FrameHeader read_frame_header(Bits& b, const ImageHeader& image);

struct Section { std::size_t at, size; };
/// Where the frame's parts lie, counted from where the table ends.
std::vector<Section> read_sections(Bits& b, const FrameHeader& f, const Layout& l);

} // namespace broimage::detail::jxl
