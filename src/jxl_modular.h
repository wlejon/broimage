#pragma once
// Internal: JPEG XL's modular pictures (ISO/IEC 18181-1, annex H): whole
// numbers in channels, each predicted from those before it in a context a
// tree picks, and the transforms (colour, palette, squeeze) that are undone
// after. Lossless pictures are these, and so is every map in a lossy one.

#include "jxl_entropy.h"

#include <cstdint>
#include <vector>

namespace broimage::detail::jxl {

struct Channel {
    uint32_t w = 0, h = 0;
    int hs = 0, vs = 0;  // how many times halved against the picture; -1 for a palette
    std::vector<int32_t> px;
    int32_t* row(uint32_t y) { return px.data() + std::size_t(y) * w; }
    const int32_t* row(uint32_t y) const { return px.data() + std::size_t(y) * w; }
    void allocate() { px.assign(std::size_t(w) * h, 0); }
};

struct Channels {
    std::vector<Channel> ch;
    std::size_t meta = 0;  // palettes, which come first
    int bits = 8;
};

struct Node {
    int32_t property = -1;  // a leaf where negative
    int32_t split = 0;
    uint32_t above = 0, below = 0;  // where to go when the property is above `split`, and when not
    uint32_t context = 0, predictor = 0, multiplier = 1;
    int32_t offset = 0;
};

struct Tree {
    std::vector<Node> nodes;
    Code code;
    bool empty() const { return nodes.empty(); }
};
Tree read_tree(Bits& b, std::size_t most_nodes);

struct SqueezeStep { bool horizontal, in_place; uint32_t begin, count; };
struct Transform {
    uint32_t kind = 0;  // 0 colour, 1 palette, 2 squeeze
    uint32_t begin = 0, type = 0, count = 0, colours = 0, deltas = 0, predictor = 0;
    std::vector<SqueezeStep> steps;
};

/// The weighted predictor's settings.
struct Weights { uint32_t p1 = 16, p2 = 10, p3[5] = {7, 7, 7, 0, 0}, w[4] = {13, 12, 12, 12}; };

struct Transforms {
    std::vector<Transform> list;
    Weights weights;
    /// Undo them all, last first.
    void undo(Channels& image) const;
};

/// One modular stream into `image`, whose channels tell their sizes. Channels
/// larger than `largest` either way (after the palettes) and all that follow
/// them are left, zeroed, for the groups to fill. `global` is the frame's
/// tree, or null.
Transforms read_modular(Bits& b, Channels& image, uint32_t stream, const Tree* global, uint32_t largest = 0xFFFFFF);

} // namespace broimage::detail::jxl
