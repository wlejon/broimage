#pragma once
// Internal: one frame of a JPEG XL (ISO/IEC 18181-1): what is held while its
// parts are read, the lossy half (jxl_vardct.cpp), the filters over it
// (jxl_filter.cpp), and the whole (jxl_frame.cpp).

#include "jxl_entropy.h"
#include "jxl_header.h"
#include "jxl_modular.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace broimage::detail::jxl {

struct Plane {
    uint32_t w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(uint32_t width, uint32_t height) : w(width), h(height), v(std::size_t(width) * height, 0.f) {}
    float* row(uint32_t y) { return v.data() + std::size_t(y) * w; }
    const float* row(uint32_t y) const { return v.data() + std::size_t(y) * w; }
};
using Planes = std::vector<Plane>;  // three of colour, then the extra channels

struct Saved {
    std::shared_ptr<const Planes> planes;
    bool plain = false;  // the colours not yet made
};

/// What frames leave for later ones.
struct Kept {
    std::array<Saved, 4> frames;
    std::array<std::shared_ptr<const Planes>, 4> lf;
    uint32_t shown = 0, unshown = 0;  // counted for the noise's seed
};

/// Which context a block's numbers are in, by its channel, its shape, its
/// low frequency and its quantiser.
struct BlockContexts {
    std::array<std::vector<int32_t>, 3> lf;
    std::vector<uint32_t> quant;
    std::vector<uint8_t> map;
    uint32_t lf_count = 1, count = 15;
};

struct HfPass {
    std::array<std::array<std::vector<uint32_t>, 3>, 13> order;  // empty: the natural one
    Code code;
};

constexpr int kQuantTables = 17;

struct Spline {
    std::vector<std::array<float, 2>> points;
    std::array<std::array<int32_t, 32>, 4> series{};  // X, Y, B and width along it, as stored
};
struct Splines {
    int32_t adjust = 0;  // of the quantiser
    std::vector<Spline> all;
};

struct Work {
    Work(const ImageHeader& image_header, const FrameHeader& frame_header)
        : image(image_header), f(frame_header), l(layout_of(frame_header)) {}
    const ImageHeader& image;
    const FrameHeader& f;
    const Layout l;

    std::array<float, 3> lf_step{1 / 4096.f, 1 / 512.f, 1 / 256.f};
    std::array<float, 8> noise{};
    Splines splines;
    Tree tree;
    Channels modular;
    Transforms transforms;

    // The lossy half.
    uint32_t global_scale = 1, quant_lf = 1;
    BlockContexts contexts;
    float colour_factor = 84, base_x = 0, base_b = 1;
    int x_lf = 0, b_lf = 0;                  // the low frequencies' chroma from luma
    std::vector<uint8_t> shape;              // per block: its strategy, with kInside where another starts it
    std::vector<uint8_t> sharp, lf_context;
    std::vector<uint16_t> quant;
    uint32_t tiles_x = 0;                    // chroma from luma: tiles of 8 blocks
    std::vector<int8_t> x_from_y, b_from_y;
    std::array<Plane, 3> lf, px;             // px: whole blocks, a halved channel at its own size
    uint32_t presets = 1;
    std::vector<HfPass> passes;
    std::array<std::vector<float>, kQuantTables> steps;  // each channel's quantiser steps, one after another

    std::size_t block(uint32_t bx, uint32_t by) const { return std::size_t(by) * l.bw + bx; }
};
constexpr uint8_t kInside = 0x80, kUnset = 0x7F;

/// The modular streams' numbers.
inline uint32_t lf_stream(uint32_t group) { return 1 + group; }
inline uint32_t modular_lf_stream(const Layout& l, uint32_t group) { return 1 + l.lf_groups() + group; }
inline uint32_t hf_map_stream(const Layout& l, uint32_t group) { return 1 + 2 * l.lf_groups() + group; }
inline uint32_t quant_stream(const Layout& l, uint32_t table) { return 1 + 3 * l.lf_groups() + table; }
inline uint32_t modular_hf_stream(const Layout& l, uint32_t pass, uint32_t group) {
    return 1 + 3 * l.lf_groups() + kQuantTables + l.groups() * pass + group;
}

// jxl_vardct.cpp, in the order they are called. The group ones run on several
// threads, a group on each.
void read_vardct_global(Bits& b, Work& w);
void read_lf(Bits& b, Work& w, uint32_t group);
void read_hf_maps(Bits& b, Work& w, uint32_t group);
void smooth_lf(Work& w);
void read_hf_global(Bits& b, Work& w);
/// The quantiser tables the frame's blocks use and the file did not give.
void fill_steps(Work& w);
/// One group, all its passes: a Bits for each, left after the lossy part.
void read_hf_group(std::vector<Bits>& passes, Work& w, uint32_t group);

/// What the writer needs of the plain 8x8 transform: its order, its quantiser
/// steps as they are by default (three channels of 64), and a coefficient's context.
const std::vector<uint32_t>& plain_order();
std::vector<float> plain_steps();
uint32_t plain_context(uint32_t left, uint32_t k);

// jxl_spline.cpp

Splines read_splines(Bits& b, uint32_t w, uint32_t h);
void draw_splines(Planes& px, const Splines& splines, float base_x, float base_b);

// jxl_filter.cpp
void gaborish(std::array<Plane, 3>& px, const FrameHeader& f);
/// `sigma` is 1 / sigma of each block of 8, negative; empty: the same everywhere.
void edge_filter(std::array<Plane, 3>& px, const FrameHeader& f, const std::vector<float>& sigma, uint32_t blocks_x);
Plane upsample(const Plane& in, uint32_t factor, uint32_t w, uint32_t h, const ImageHeader& image);
/// A halved chroma plane at full size.
Plane widen(const Plane& in, int hs, int vs, uint32_t w, uint32_t h);
void add_noise(Planes& px, const Work& w, const Kept& kept);
/// XYB to sRGB, which goes past 1 where the light is above 255 nits; or YCbCr to RGB.
void make_colours(Planes& px, const ImageHeader& image, const FrameHeader& f);

float srgb_encode(float v);
float srgb_decode(float v);

// jxl_frame.cpp

/// The frame's planes, at its own size, colours made; `plain`, when asked
/// for, gets them before that. `data` starts after the frame's table.
Planes decode_frame(const ImageHeader& image, const FrameHeader& f, const std::vector<Section>& sections,
                    const uint8_t* data, std::size_t size, const Kept& kept, std::shared_ptr<const Planes>* plain);

/// `over` blended on `under` in place, by one mode for the colours and one for each extra channel.
struct Place { int64_t x = 0, y = 0; uint32_t from_x = 0, from_y = 0, w = 0, h = 0; };
void blend(Planes& under, const Planes& over, const Place& at, const Blend& colour, const std::vector<Blend>& extra,
           const ImageHeader& image);

} // namespace broimage::detail::jxl
