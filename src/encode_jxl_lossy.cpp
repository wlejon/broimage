// JPEG XL, written lossy (formats.h): XYB in blocks of 8x8, each quantised by
// how busy it is, chroma foretold from luma, an eighth-size picture for the low
// frequencies, and numbers in contexts whose codes are made for the picture.
// Alpha goes beside it without loss.

#include "broimage/formats.h"

#include "jxl_frame.h"
#include "jxl_write.h"
#include "parallel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <utility>

namespace broimage {

namespace {

using namespace detail::jxl_out;

constexpr uint32_t kGroup = 256, kSide = 32;  // a group's side in pixels and in blocks
constexpr uint32_t kXScale = 3, kBScale = 2;
constexpr float kLfStep[3] = {1 / 4096.f, 1 / 512.f, 1 / 256.f};
constexpr float kColourFactor = 84;

uint32_t pieces(uint32_t a, uint32_t each) { return (a + each - 1) / each; }

// ---- Whole numbers: the low frequencies, the maps, alpha ---------------------

struct Channel {
    uint32_t w = 0, h = 0;
    std::vector<int32_t> px;
    Channel() = default;
    Channel(uint32_t width, uint32_t height, int32_t v = 0) : w(width), h(height), px(std::size_t(width) * height, v) {}
};

struct Node {
    int property = -1;  // 0 channel, 1 stream, 2 row, 10 left less above-left, 11 above-left less above; -1 a leaf
    int32_t split = 0;
    std::size_t above = 0, below = 0;
    uint32_t predictor = 0;  // 0 nothing, 1 the left one, 5 the clamped gradient
    int32_t offset = 0;
    uint32_t context = 0;
};

class Tree {
public:
    std::size_t leaf(uint32_t predictor, int32_t offset = 0) {
        Node n;
        n.predictor = predictor;
        n.offset = offset;
        nodes_.push_back(n);
        return nodes_.size() - 1;
    }
    std::size_t ask(int property, int32_t split, std::size_t above, std::size_t below) {
        Node n;
        n.property = property;
        n.split = split;
        n.above = above;
        n.below = below;
        nodes_.push_back(n);
        return nodes_.size() - 1;
    }
    /// Numbers the leaves, and writes it from its root.
    void write(Writer& w, std::size_t root) {
        root_ = root;
        std::vector<std::pair<std::size_t, uint32_t>> said;
        std::vector<std::size_t> order{root};
        for (std::size_t i = 0; i < order.size(); ++i) {
            Node& n = nodes_[order[i]];
            said.push_back({1, uint32_t(n.property + 1)});
            if (n.property >= 0) {
                said.push_back({0, packed_sign(n.split)});
                const std::size_t above = n.above, below = n.below;
                order.push_back(above);
                order.push_back(below);
            } else {
                n.context = leaves_++;
                said.push_back({2, n.predictor});
                said.push_back({3, packed_sign(n.offset)});
                said.push_back({4, 0});
                said.push_back({5, 0});
            }
        }
        std::vector<Counts> counts(6, Counts{});
        for (const auto& [context, v] : said) ++counts[context][token_of(v).symbol];
        const Codes codes = write_codes(w, counts);
        for (const auto& [context, v] : said) codes.put(w, context, v);
    }
    uint32_t leaves() const { return leaves_; }

    /// each(context, number) for a channel's pixels.
    template <class Each>
    void walk(const Channel& c, int index, uint32_t stream, Each each) const {
        const Node* top = &nodes_[root_];
        while (top->property == 0 || top->property == 1) top = &nodes_[(top->property ? int64_t(stream) : index) > top->split ? top->above : top->below];
        for (uint32_t y = 0; y < c.h; ++y) {
            const int32_t *row = c.px.data() + std::size_t(y) * c.w, *up = y ? row - c.w : nullptr;
            for (uint32_t x = 0; x < c.w; ++x) {
                const int32_t left = x ? row[x - 1] : up ? up[x] : 0, over = up ? up[x] : left, corner = x && up ? up[x - 1] : left;
                const Node* n = top;
                while (n->property >= 0) {
                    const int32_t p = n->property == 2 ? int32_t(y) : n->property == 10 ? left - corner : corner - over;
                    n = &nodes_[p > n->split ? n->above : n->below];
                }
                const int32_t guess = n->predictor == 1 ? left : n->predictor == 5 ? std::clamp(left + over - corner, std::min(left, over), std::max(left, over)) : 0;
                each(n->context, packed_sign(row[x] - guess - n->offset));
            }
        }
    }

private:
    std::vector<Node> nodes_;
    std::size_t root_ = 0;
    uint32_t leaves_ = 0;
};

void modular_head(Writer& w) {
    w.flag(true);  // the common tree
    w.flag(true);  // the usual weights
    w.u32(0);      // no transforms
}

// ---- Blocks -----------------------------------------------------------------

/// An 8x8's frequencies, `out[across * 8 + down]`, the first of them its mean.
void forward(const float* px, std::size_t stride, float* out) {
    static const auto table = [] {
        std::array<std::array<float, 8>, 8> t{};
        for (std::size_t k = 0; k < 8; ++k)
            for (std::size_t i = 0; i < 8; ++i)
                t[k][i] = float((k ? std::numbers::sqrt2 : 1.0) / 8 * std::cos((double(i) + 0.5) * double(k) * std::numbers::pi / 8));
        return t;
    }();
    float rows[8][8];  // [y][frequency across]
    for (std::size_t y = 0; y < 8; ++y, px += stride)
        for (std::size_t k = 0; k < 8; ++k) {
            float s = 0;
            for (std::size_t x = 0; x < 8; ++x) s += px[x] * table[k][x];
            rows[y][k] = s;
        }
    for (std::size_t across = 0; across < 8; ++across)
        for (std::size_t down = 0; down < 8; ++down) {
            float s = 0;
            for (std::size_t y = 0; y < 8; ++y) s += rows[y][across] * table[down][y];
            out[across * 8 + down] = s;
        }
}

int32_t rounded(float v) { return int32_t(std::lround(std::clamp(v, -200000.f, 200000.f))); }

struct Said { uint32_t context, v; };

class Picture {
public:
    Picture(const uint8_t* px, uint32_t w, uint32_t h, std::size_t channels, std::size_t line, float distance)
        : w_(w), h_(h), bw_(pieces(w, 8)), bh_(pieces(h, 8)), lx_(pieces(bw_, kGroup)), ly_(pieces(bh_, kGroup)),
          gx_(pieces(w, kGroup)), gy_(pieces(h, kGroup)), distance_(distance), alpha_(channels == 4) {
        const float fine = 0.79f / distance;  // the quantiser of a middling block
        global_ = uint32_t(std::clamp(std::lround(65536 * fine / 16), 1L, 65535L));
        const float low = 1.1f / std::max(distance * 0.5f, std::min(distance, std::pow(distance, 0.83f) * 1.07f));
        quant_lf_ = uint32_t(std::clamp(std::lround(low * 65536 / float(global_)), 1L, 65535L));
        for (std::size_t c = 0; c < 3; ++c) lf_step_[c] = kLfStep[c] * 65536 / float(global_) / float(quant_lf_);
        colours(px, channels, line);
        blocks();
    }

    bool write(std::vector<uint8_t>& out) {
        const uint32_t lf_groups = lx_ * ly_, groups = gx_ * gy_;
        const bool one = groups == 1;
        // What the modular streams hold.
        std::vector<std::array<Channel, 3>> low(lf_groups);
        std::vector<std::array<Channel, 4>> maps(lf_groups);
        for (uint32_t g = 0; g < lf_groups; ++g) {
            const uint32_t x0 = g % lx_ * kGroup, y0 = g / lx_ * kGroup, w = std::min(kGroup, bw_ - x0), h = std::min(kGroup, bh_ - y0);
            for (std::size_t c = 0; c < 3; ++c) low[g][c] = part(lf_[c < 2 ? c ^ 1 : c], x0, y0, w, h);  // luma first
            maps[g][0] = part(from_y_[0], x0 / 8, y0 / 8, pieces(w, 8), pieces(h, 8));
            maps[g][1] = part(from_y_[1], x0 / 8, y0 / 8, pieces(w, 8), pieces(h, 8));
            maps[g][2] = Channel(w * h, 2);
            const Channel q = part(quant_, x0, y0, w, h);
            for (std::size_t i = 0; i < q.px.size(); ++i) maps[g][2].px[q.px.size() + i] = q.px[i] - 1;
            maps[g][3] = Channel(w, h, kSharp);
        }
        const bool whole_alpha = alpha_ && w_ <= kGroup && h_ <= kGroup;
        std::vector<Channel> through(alpha_ && !whole_alpha ? groups : 0);
        for (uint32_t g = 0; g < through.size(); ++g) {
            const uint32_t x0 = g % gx_ * kGroup, y0 = g / gx_ * kGroup;
            through[g] = part(clear_, x0, y0, std::min(kGroup, w_ - x0), std::min(kGroup, h_ - y0));
        }

        Tree tree;
        const auto busy = [&](int32_t by) {  // by which way it slopes beside and above
            const std::size_t across = tree.ask(10, by, tree.leaf(5), tree.ask(10, -by - 1, tree.leaf(5), tree.leaf(5)));
            const std::size_t right = tree.ask(10, by, tree.leaf(5), tree.ask(10, -by - 1, tree.leaf(5), tree.leaf(5)));
            const std::size_t level = tree.ask(10, by, tree.leaf(5), tree.ask(10, -by - 1, tree.leaf(5), tree.leaf(5)));
            return tree.ask(11, by, across, tree.ask(11, -by - 1, level, right));
        };
        const auto alpha_leaf = [&] { return tree.leaf(5); };
        const std::size_t map_tree = tree.ask(0, 2, tree.leaf(0, kSharp), tree.ask(0, 1, tree.ask(2, 0, tree.leaf(1), tree.leaf(0)), tree.ask(0, 0, tree.leaf(5), tree.leaf(5))));
        const std::size_t low_tree = tree.ask(0, 1, busy(1), tree.ask(0, 0, busy(1), busy(3)));
        const std::size_t root = tree.ask(1, int32_t(lf_groups), tree.ask(1, int32_t(3 * lf_groups + detail::jxl::kQuantTables), alpha_leaf(), map_tree),
                                          tree.ask(1, 0, low_tree, alpha_leaf()));

        Writer global;
        global.flag(true);  // the usual low-frequency steps
        if (global_ <= 2048) global.u32(0, global_ - 1, 11);
        else if (global_ <= 4096) global.u32(1, global_ - 2049, 11);
        else if (global_ <= 8192) global.u32(2, global_ - 4097, 12);
        else global.u32(3, global_ - 8193, 16);
        if (quant_lf_ <= 32) global.u32(1, quant_lf_ - 1, 5);
        else if (quant_lf_ <= 256) global.u32(2, quant_lf_ - 1, 8);
        else global.u32(3, quant_lf_ - 1, 16);
        global.flag(false);  // blocks told apart by their channel alone
        global.put(0, 16);
        global.flag(true);
        global.put(2, 2);
        for (uint32_t c = 0; c < 3; ++c) for (int i = 0; i < 13; ++i) global.put(c, 2);
        global.flag(true);  // chroma from luma as usual
        global.flag(true);  // a tree
        tree.write(global, root);

        std::vector<Counts> counts(tree.leaves(), Counts{});
        const auto streams = [&](auto each) {  // each(which part, stream, channels, how many)
            if (whole_alpha) each(0, 0u, &clear_, 1);
            for (uint32_t g = 0; g < lf_groups; ++g) {
                each(1, 1 + g, low[g].data(), 3);
                each(2, 1 + 2 * lf_groups + g, maps[g].data(), 4);
            }
            for (uint32_t g = 0; g < through.size(); ++g) each(3, 1 + 3 * lf_groups + uint32_t(detail::jxl::kQuantTables) + g, &through[g], 1);
        };
        streams([&](int, uint32_t stream, const Channel* ch, int n) {
            for (int i = 0; i < n; ++i) tree.walk(ch[i], i, stream, [&](uint32_t context, uint32_t v) { ++counts[context][token_of(v).symbol]; });
        });
        const Codes codes = write_codes(global, counts);
        const auto modular = [&](Writer& w, uint32_t stream, const Channel* ch, int n) {
            modular_head(w);
            for (int i = 0; i < n; ++i) tree.walk(ch[i], i, stream, [&](uint32_t context, uint32_t v) { codes.put(w, context, v); });
        };
        if (whole_alpha) modular(global, 0, &clear_, 1);
        else if (alpha_) modular_head(global);  // it comes with the groups

        const auto low_group = [&](Writer& w, uint32_t g) {
            w.put(0, 2);  // no finer
            modular(w, 1 + g, low[g].data(), 3);
            const uint32_t n = maps[g][3].w * maps[g][3].h;
            w.put(n - 1, log_up(n));
            modular(w, 1 + 2 * lf_groups + g, maps[g].data(), 4);
        };

        // The blocks' numbers.
        std::vector<std::vector<Said>> said(groups);
        std::vector<std::vector<Counts>> each(groups);
        detail::on_threads(groups, [&](std::size_t g) {
            said[g] = numbers(uint32_t(g));
            each[g].assign(kContexts, Counts{});
            for (const Said& s : said[g]) ++each[g][s.context][token_of(s.v).symbol];
        });
        std::vector<Counts> all(kContexts, Counts{});
        for (const auto& g : each) for (std::size_t k = 0; k < kContexts; ++k) for (std::size_t i = 0; i < kTokens; ++i) all[k][i] += g[k][i];
        Codes block_codes;
        const auto high_global = [&](Writer& w) {
            w.flag(true);            // the usual quantiser tables
            w.put(0, log_up(groups));  // one set of codes
            w.u32(2);                // the natural orders
            block_codes = write_codes(w, all);
        };
        const auto group = [&](Writer& w, uint32_t g) {
            for (const Said& s : said[g]) block_codes.put(w, s.context, s.v);
            if (!through.empty()) modular(w, 1 + 3 * lf_groups + uint32_t(detail::jxl::kQuantTables) + g, &through[g], 1);
        };

        std::vector<std::vector<uint8_t>> parts;
        if (one) {
            low_group(global, 0);
            high_global(global);
            group(global, 0);
            parts.push_back(std::move(global.aligned()));
        } else {
            parts.resize(2 + std::size_t(lf_groups) + groups);
            parts[0] = std::move(global.aligned());
            for (uint32_t g = 0; g < lf_groups; ++g) {
                Writer w;
                low_group(w, g);
                parts[1 + g] = std::move(w.aligned());
            }
            Writer w;
            high_global(w);
            parts[1 + lf_groups] = std::move(w.aligned());
            detail::on_threads(groups, [&](std::size_t g) {
                Writer to;
                group(to, uint32_t(g));
                parts[2 + lf_groups + g] = std::move(to.aligned());
            });
        }
        Writer first;
        header(first);
        return write_parts(first, parts, out);
    }

private:
    static constexpr std::size_t kContexts = 3 * 495;
    static constexpr int32_t kSharp = 4;  // how much each block's edges are smoothed, of 7

    uint32_t w_, h_, bw_, bh_, lx_, ly_, gx_, gy_;
    float distance_;
    bool alpha_;
    uint32_t global_ = 1, quant_lf_ = 1;
    std::array<float, 3> lf_step_{};
    std::array<std::vector<float>, 3> px_;                    // X, Y, B in whole blocks
    std::array<Channel, 3> lf_;
    std::array<Channel, 2> from_y_;                           // X's and B's, a tile of 64 pixels each
    Channel quant_, clear_;
    std::array<std::vector<int32_t>, 3> numbers_;             // 64 to a block

    static Channel part(const Channel& c, uint32_t x0, uint32_t y0, uint32_t w, uint32_t h) {
        Channel out(w, h);
        for (uint32_t y = 0; y < h; ++y) std::copy_n(c.px.begin() + std::ptrdiff_t(std::size_t(y0 + y) * c.w + x0), w, out.px.begin() + std::ptrdiff_t(std::size_t(y) * w));
        return out;
    }

    /// To XYB, the last pixels repeated to whole blocks.
    void colours(const uint8_t* px, std::size_t channels, std::size_t line) {
        static const auto linear = [] {
            std::array<float, 256> t{};
            for (std::size_t i = 0; i < 256; ++i) t[i] = detail::jxl::srgb_decode(float(i) / 255);
            return t;
        }();
        const std::size_t across = std::size_t(bw_) * 8, down = std::size_t(bh_) * 8;
        for (auto& p : px_) p.resize(across * down);
        if (alpha_) clear_ = Channel(w_, h_);
        const float bias = 0.0037930732552754493f, root = std::cbrt(bias);
        detail::on_threads(bh_, [&](std::size_t band) {
            for (std::size_t y = band * 8; y < band * 8 + 8; ++y) {
                const uint8_t* row = px + std::min<std::size_t>(y, h_ - 1) * line;
                for (std::size_t x = 0; x < across; ++x) {
                    const uint8_t* p = row + std::min<std::size_t>(x, w_ - 1) * channels;
                    const float r = linear[p[0]], g = linear[p[channels > 1 ? 1 : 0]], b = linear[p[channels > 1 ? 2 : 0]];
                    const float l = std::cbrt(0.30f * r + 0.622f * g + 0.078f * b + bias) - root;
                    const float m = std::cbrt(0.23f * r + 0.692f * g + 0.078f * b + bias) - root;
                    const float s = std::cbrt(0.24342268924547819f * r + 0.20476744424496821f * g + 0.55180986650955360f * b + bias) - root;
                    const std::size_t at = y * across + x;
                    px_[0][at] = (l - m) / 2;
                    px_[1][at] = (l + m) / 2;
                    px_[2][at] = s;
                    if (alpha_ && x < w_ && y < h_) clear_.px[y * w_ + x] = p[3];
                }
            }
        });
    }

    /// Everything about the blocks, a row of tiles at a time.
    void blocks() {
        for (auto& c : lf_) c = Channel(bw_, bh_);
        const uint32_t tx = pieces(bw_, 8), ty = pieces(bh_, 8);
        for (auto& c : from_y_) c = Channel(tx, ty);
        quant_ = Channel(bw_, bh_);
        for (auto& n : numbers_) n.resize(std::size_t(bw_) * bh_ * 64);
        const std::vector<float> steps = detail::jxl::plain_steps();
        const float dim[3] = {std::pow(0.8f, float(kXScale) - 2), 1, std::pow(0.8f, float(kBScale) - 2)};
        const std::array<float, 4> bias = detail::jxl::ImageHeader{}.quant_bias;
        const std::size_t across = std::size_t(bw_) * 8;
        const float unit = 65536 / float(global_);
        detail::on_threads(ty, [&](std::size_t row) {
            std::vector<std::array<std::array<float, 64>, 3>> c(64);
            for (uint32_t t = 0; t < tx; ++t) {
                const uint32_t x0 = t * 8, y0 = uint32_t(row) * 8, w = std::min(8u, bw_ - x0), h = std::min(8u, bh_ - y0);
                double luma = 0, by_x = 0, by_b = 0;
                for (uint32_t i = 0; i < w * h; ++i) {
                    const std::size_t from = (std::size_t(y0 + i / w) * across + x0 + i % w) * 8;
                    for (std::size_t k = 0; k < 3; ++k) forward(px_[k].data() + from, across, c[i][k].data());
                    for (std::size_t k = 1; k < 64; ++k) {
                        const double y = c[i][1][k];
                        luma += y * y;
                        by_x += y * c[i][0][k];
                        by_b += y * (c[i][2][k] - y);
                    }
                }
                const auto factor = [&](double by) { return int32_t(std::clamp(std::lround(by / (luma + 1e-6) * kColourFactor), -127L, 127L)); };
                const std::size_t tile = row * tx + t;
                from_y_[0].px[tile] = factor(by_x);
                from_y_[1].px[tile] = factor(by_b);
                const float k[3] = {float(from_y_[0].px[tile]) / kColourFactor, 0, 1 + float(from_y_[1].px[tile]) / kColourFactor};
                for (uint32_t i = 0; i < w * h; ++i) {
                    const std::size_t at = std::size_t(y0 + i / w) * bw_ + x0 + i % w;
                    // The low one of each, chroma less what luma tells.
                    const float base = c[i][1][0];
                    lf_[1].px[at] = rounded(base / lf_step_[1]);
                    lf_[0].px[at] = rounded(c[i][0][0] / lf_step_[0]);
                    lf_[2].px[at] = rounded((c[i][2][0] - float(lf_[1].px[at]) * lf_step_[1]) / lf_step_[2]);
                    // A busy block hides more.
                    float busy = 0;
                    for (std::size_t j = 1; j < 64; ++j) busy += c[i][1][j] * c[i][1][j];
                    const int32_t q = std::clamp(rounded(16 * std::pow(0.02f / (std::sqrt(busy) + 0.005f), 0.2f)), 10, 24);
                    quant_.px[at] = q;
                    std::array<float, 64> seen{};  // luma as it will be read
                    for (const std::size_t p : {1, 0, 2}) {
                        int32_t* n = &numbers_[p][at * 64];
                        for (std::size_t j = 1; j < 64; ++j) {
                            const float step = steps[p * 64 + j] * unit / float(q) * dim[p], v = (c[i][p][j] - k[p] * seen[j]) / step;
                            n[j] = std::fabs(v) < 0.6f ? 0 : rounded(v);
                        }
                        if (p == 1)
                            for (std::size_t j = 1; j < 64; ++j)
                                if (const int32_t v = n[j])
                                    seen[j] = (std::abs(v) == 1 ? float(v) * bias[1] : float(v) - bias[3] / float(v)) * steps[64 + j] * unit / float(q);
                    }
                }
            }
        });
        for (auto& p : px_) p = {};
    }

    /// A group's coefficients, each with its context, as read_hf_group() asks for them.
    std::vector<Said> numbers(uint32_t group) const {
        const uint32_t x0 = group % gx_ * kSide, y0 = group / gx_ * kSide, x1 = std::min(x0 + kSide, bw_), y1 = std::min(y0 + kSide, bh_);
        const std::vector<uint32_t>& order = detail::jxl::plain_order();
        std::vector<Said> out;
        std::array<std::array<uint32_t, kSide * kSide>, 3> had{};
        for (uint32_t y = y0; y < y1; ++y)
            for (uint32_t x = x0; x < x1; ++x)
                for (const std::size_t c : {1, 0, 2}) {
                    const int32_t* n = &numbers_[c][(std::size_t(y) * bw_ + x) * 64];
                    uint32_t left = 0;
                    for (std::size_t j = 1; j < 64; ++j) left += n[j] != 0;
                    const uint32_t sx = x - x0, sy = y - y0;
                    uint32_t* h = &had[c][sy * kSide + sx];
                    const uint32_t guess = sx && sy ? (h[-1] + *(h - kSide) + 1) / 2 : sx ? h[-1] : sy ? *(h - kSide) : 32;
                    const uint32_t channel = c == 1 ? 0 : c == 0 ? 1 : 2;
                    *h = left;
                    out.push_back({(guess < 8 ? guess : 4 + std::min(guess, 64u) / 2) * 3 + channel, left});
                    uint32_t before = left > 4 ? 0 : 1;
                    for (uint32_t k = 1; left; ++k) {
                        const int32_t v = n[order[k]];
                        out.push_back({3 * 37 + channel * 458 + detail::jxl::plain_context(left, k) + before, packed_sign(v)});
                        before = v != 0;
                        left -= before;
                    }
                }
        return out;
    }

    void header(Writer& w) const {
        write_size(w, w_, h_);
        w.flag(false);  // not all as usual
        w.flag(false);  // upright, still
        w.flag(false);
        w.u32(0);       // 8 bits
        w.flag(true);
        w.u32(alpha_ ? 1 : 0);
        if (alpha_) w.flag(true);
        w.flag(true);   // XYB
        w.flag(true);   // of an sRGB picture
        w.put(0, 2);
        w.flag(true);
        w.aligned();

        // The frame.
        w.flag(false);
        w.put(0, 2);
        w.flag(false);  // not modular
        w.put(0, 2);
        w.put(0, 2);
        if (alpha_) w.put(0, 2);
        w.put(kXScale, 3);
        w.put(kBScale, 3);
        w.u32(0);       // one pass
        w.flag(false);
        w.u32(0);
        if (alpha_) w.u32(0);
        w.flag(true);   // the last
        w.u32(0);
        w.flag(false);  // the filters: edges smoothed the more the coarser it is
        w.flag(false);
        const uint32_t smooth = distance_ < 0.7f ? 0 : distance_ < 1.5f ? 1 : distance_ < 4 ? 2 : 3;
        w.put(smooth, 2);
        if (smooth) w.put(0, 3);
        w.put(0, 2);
        w.put(0, 2);
    }
};

} // namespace

bool encode_jxl_lossy_memory(std::vector<uint8_t>& out, const uint8_t* pixels, int width, int height, int channels, int quality, int stride) {
    out.clear();
    if (!pixels || width <= 0 || height <= 0 || width > 1 << 20 || height > 1 << 20 || (channels != 1 && channels != 3 && channels != 4)) return false;
    const std::size_t line = stride ? std::size_t(stride) : std::size_t(width) * std::size_t(channels);
    if (stride < 0 || line < std::size_t(width) * std::size_t(channels)) return false;
    // A distance of 1 at 90, as other writers have it.
    const float q = float(std::clamp(quality, 0, 100));
    const float distance = q >= 30 ? 0.1f + (100 - q) * 0.09f : 53.f / 3000 * q * q - 23.f / 20 * q + 25;
    Picture picture(pixels, uint32_t(width), uint32_t(height), std::size_t(channels), line, distance);
    return picture.write(out);
}

} // namespace broimage
