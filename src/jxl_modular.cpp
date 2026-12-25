// JPEG XL's modular pictures (jxl_modular.h).

#include "jxl_modular.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace broimage::detail::jxl {

namespace {

constexpr char kBad[] = "JPEG XL: a broken modular picture";
constexpr uint32_t kPredictors = 14, kWeighted = 6;
constexpr std::size_t kMostChannels = 4096;

int64_t clamped_gradient(int64_t w, int64_t n, int64_t nw) {
    return std::clamp(w + n - nw, std::min(w, n), std::max(w, n));
}

/// The pixels around one: names as on a compass.
struct Around { int64_t w, n, nw, ne, nn, ww, nee; };

Around around(const int32_t* row, const int32_t* up, const int32_t* up2, uint32_t x, uint32_t width) {
    Around a;
    a.w = x ? row[x - 1] : up ? up[x] : 0;
    a.n = up ? up[x] : a.w;
    a.nw = x && up ? up[x - 1] : a.w;
    a.ne = x + 1 < width && up ? up[x + 1] : a.n;
    a.ww = x > 1 ? row[x - 2] : a.w;
    a.nn = up2 ? up2[x] : a.n;
    a.nee = x + 2 < width && up ? up[x + 2] : a.ne;
    return a;
}

int64_t predict(uint32_t predictor, const Around& a, int64_t weighted) {
    switch (predictor) {
    case 0: return 0;
    case 1: return a.w;
    case 2: return a.n;
    case 3: return (a.w + a.n) / 2;
    case 4: {
        const int64_t p = a.w + a.n - a.nw;
        return std::llabs(p - a.w) < std::llabs(p - a.n) ? a.w : a.n;
    }
    case 5: return clamped_gradient(a.w, a.n, a.nw);
    case 6: return weighted;
    case 7: return a.ne;
    case 8: return a.nw;
    case 9: return a.ww;
    case 10: return (a.w + a.nw) / 2;
    case 11: return (a.n + a.nw) / 2;
    case 12: return (a.n + a.ne) / 2;
    default: return (6 * a.n - 2 * a.nn + 7 * a.w + a.ww + a.nee + 3 * a.ne + 8) / 16;
    }
}

/// Four predictions weighed by how far off each has been near by.
class Weighted {
public:
    Weighted(const Weights& h, uint32_t width) : h_(h), width_(width), row_(std::size_t(width) + 2), error_(row_ * 2) {
        for (auto& e : errors_) e.assign(row_ * 2, 0);
    }
    /// The prediction; `worst` is the largest error near by.
    int64_t at(uint32_t x, uint32_t y, const Around& a, int32_t& worst) {
        static const auto kDivide = [] { std::array<uint32_t, 64> t; for (uint32_t i = 0; i < 64; ++i) t[i] = (1u << 24) / (i + 1); return t; }();
        const std::size_t here = y & 1 ? 0 : row_, above = y & 1 ? row_ : 0;
        const std::size_t n = above + x, ne = x + 1 < width_ ? n + 1 : n, nw = x ? n - 1 : n;
        std::array<uint64_t, 4> w;
        for (std::size_t i = 0; i < 4; ++i) {
            const uint64_t sum = uint64_t(errors_[i][n]) + errors_[i][ne] + errors_[i][nw];
            const int shift = std::max(0, int(std::bit_width(sum + 1)) - 6);
            w[i] = 4 + ((uint64_t(h_.w[i]) * kDivide[std::size_t(sum >> shift)]) >> shift);
        }
        const int64_t N = a.n * 8, W = a.w * 8, NE = a.ne * 8, NW = a.nw * 8, NN = a.nn * 8;
        const int64_t eW = x ? error_[here + x - 1] : 0, eN = error_[n], eNW = error_[nw], eNE = error_[ne];
        int64_t p = eW;
        for (const int64_t e : {eN, eNW, eNE}) if (std::llabs(e) > std::llabs(p)) p = e;
        worst = int32_t(p);
        guess_[0] = W + NE - N;
        guess_[1] = N - (((eN + eW + eNE) * int64_t(h_.p1)) >> 5);
        guess_[2] = W - (((eN + eW + eNW) * int64_t(h_.p2)) >> 5);
        guess_[3] = N - ((eNW * int64_t(h_.p3[0]) + eN * int64_t(h_.p3[1]) + eNE * int64_t(h_.p3[2]) +
                          (NN - N) * int64_t(h_.p3[3]) + (NW - W) * int64_t(h_.p3[4])) >> 5);
        const int down = int(std::bit_width(w[0] + w[1] + w[2] + w[3])) - 5;
        uint64_t total = 0;
        for (auto& v : w) total += v >>= down;
        int64_t sum = int64_t(total >> 1) - 1;
        for (std::size_t i = 0; i < 4; ++i) sum += guess_[i] * int64_t(w[i]);
        guess_all_ = (sum * int64_t(kDivide[std::size_t(total - 1)])) >> 24;
        // Errors all to one side are trusted; else it stays among the neighbours.
        if (((eN ^ eW) | (eN ^ eNW)) <= 0) guess_all_ = std::clamp(guess_all_, std::min({W, NE, N}), std::max({W, NE, N}));
        return (guess_all_ + 3) >> 3;
    }
    void learn(uint32_t x, uint32_t y, int64_t value) {
        const std::size_t here = y & 1 ? 0 : row_, above = y & 1 ? row_ : 0;
        value *= 8;
        error_[here + x] = int32_t(guess_all_ - value);
        for (std::size_t i = 0; i < 4; ++i) {
            const uint32_t e = uint32_t((std::llabs(guess_[i] - value) + 3) >> 3);
            errors_[i][here + x] = e;
            errors_[i][above + x + 1] += e;
        }
    }

private:
    const Weights h_;
    uint32_t width_;
    std::size_t row_;
    std::vector<int32_t> error_;
    std::array<std::vector<uint32_t>, 4> errors_;
    std::array<int64_t, 4> guess_{};
    int64_t guess_all_ = 0;
};

/// The part of the tree one channel of one stream can reach.
std::vector<Node> reachable(const std::vector<Node>& tree, int32_t channel, int32_t stream) {
    std::vector<Node> out;
    std::vector<std::pair<uint32_t, uint32_t>> todo{{0, 0}};  // from, to
    out.emplace_back();
    for (std::size_t i = 0; i < todo.size(); ++i) {
        const Node* n = &tree[todo[i].first];
        while (n->property == 0 || n->property == 1)
            n = &tree[(n->property ? stream : channel) > n->split ? n->above : n->below];
        Node made = *n;
        if (n->property >= 0) {
            const uint32_t at = uint32_t(out.size());
            made.above = at;
            made.below = at + 1;
            todo.push_back({n->above, at});
            todo.push_back({n->below, at + 1});
            out.resize(out.size() + 2);
        }
        out[todo[i].second] = made;
    }
    return out;
}

void read_channel(Channels& image, std::size_t index, uint32_t stream, const Tree& tree, const Weights& weights,
                  Numbers& numbers, const Bits& bits) {
    Channel& c = image.ch[index];
    const std::vector<Node> nodes = reachable(tree.nodes, int32_t(index), int32_t(stream));
    const std::vector<uint8_t>& map = tree.code.map;
    const uint32_t width = c.w;

    if (nodes.size() == 1 && nodes[0].predictor != kWeighted) {
        const Node& leaf = nodes[0];
        const uint32_t cluster = map[leaf.context];
        for (uint32_t y = 0; y < c.h; ++y) {
            bits.check();
            int32_t* row = c.row(y);
            const int32_t *up = y ? row - width : nullptr, *up2 = y > 1 ? up - width : nullptr;
            for (uint32_t x = 0; x < width; ++x) {
                const int64_t v = int64_t(unpack_signed(numbers.in_cluster(cluster))) * leaf.multiplier + leaf.offset;
                row[x] = int32_t(leaf.predictor ? v + predict(leaf.predictor, around(row, up, up2, x, width), 0) : v);
            }
        }
        return;
    }

    int32_t most = 15;
    bool weigh = false;
    for (const Node& n : nodes) {
        most = std::max(most, n.property);
        weigh = weigh || n.property == 15 || (n.property < 0 && n.predictor == kWeighted);
    }
    // Channels before this one, of its shape, that the tree asks about.
    std::vector<const Channel*> before;
    const std::size_t asked = std::size_t(most - 12) / 4;
    for (std::size_t j = index; j-- > 0 && before.size() < asked;) {
        const Channel& o = image.ch[j];
        if (o.w == c.w && o.h == c.h && o.hs == c.hs && o.vs == c.vs) before.push_back(&o);
    }
    std::vector<int32_t> p(16 + asked * 4, 0);
    Weighted weighted(weights, weigh ? width : 0);
    for (uint32_t y = 0; y < c.h; ++y) {
        bits.check();
        int32_t* row = c.row(y);
        const int32_t *up = y ? row - width : nullptr, *up2 = y > 1 ? up - width : nullptr;
        p[2] = int32_t(y);
        p[9] = 0;
        for (uint32_t x = 0; x < width; ++x) {
            const Around a = around(row, up, up2, x, width);
            p[3] = int32_t(x);
            p[4] = int32_t(std::llabs(a.n));
            p[5] = int32_t(std::llabs(a.w));
            p[6] = int32_t(a.n);
            p[7] = int32_t(a.w);
            p[8] = int32_t(a.w - p[9]);
            p[9] = int32_t(a.w + a.n - a.nw);
            p[10] = int32_t(a.w - a.nw);
            p[11] = int32_t(a.nw - a.n);
            p[12] = int32_t(a.n - a.ne);
            p[13] = int32_t(a.n - a.nn);
            p[14] = int32_t(a.w - a.ww);
            const int64_t guess = weigh ? weighted.at(x, y, a, p[15]) : 0;
            for (std::size_t j = 0; j < before.size(); ++j) {
                const int32_t* r = before[j]->row(y);
                const int32_t* ru = y ? r - width : nullptr;
                const int64_t v = r[x], rw = x ? r[x - 1] : 0, rn = ru ? ru[x] : rw, rnw = x && ru ? ru[x - 1] : rw;
                const int64_t off = v - clamped_gradient(rw, rn, rnw);
                int32_t* q = &p[16 + j * 4];
                q[0] = int32_t(std::llabs(v));
                q[1] = int32_t(v);
                q[2] = int32_t(std::llabs(off));
                q[3] = int32_t(off);
            }
            const Node* n = nodes.data();
            while (n->property >= 0) n = &nodes[p[std::size_t(n->property)] > n->split ? n->above : n->below];
            const int64_t v = int64_t(unpack_signed(numbers.in_cluster(map[n->context]))) * n->multiplier + n->offset;
            row[x] = int32_t(v + predict(n->predictor, a, guess));
            if (weigh) weighted.learn(x, y, row[x]);
        }
    }
}

// ---- Transforms -------------------------------------------------------------

bool alike(const Channels& im, std::size_t begin, std::size_t count) {
    if (begin + count > im.ch.size() || !count) return false;
    for (std::size_t i = begin; i < begin + count; ++i)
        if (im.ch[i].w != im.ch[begin].w || im.ch[i].h != im.ch[begin].h) return false;
    return true;
}

std::vector<SqueezeStep> usual_steps(const Channels& im) {
    std::vector<SqueezeStep> out;
    const uint32_t first = uint32_t(im.meta), n = uint32_t(im.ch.size()) - first;
    if (!n) return out;
    uint32_t w = im.ch[first].w, h = im.ch[first].h;
    if (n > 2 && im.ch[first + 1].w == w && im.ch[first + 1].h == h) {  // the chroma first
        out.push_back({true, false, first + 1, 2});
        out.push_back({false, false, first + 1, 2});
    }
    const auto halve = [&](bool horizontal) {
        out.push_back({horizontal, true, first, n});
        uint32_t& side = horizontal ? w : h;
        side = (side + 1) / 2;
    };
    if (w <= h && h > 8) halve(false);
    while (w > 8 || h > 8) {
        if (w > 8) halve(true);
        if (h > 8) halve(false);
    }
    return out;
}

/// What the transform does to the channels' shapes.
void shape(Channels& im, Transform& t) {
    if (t.kind == 0) {
        need(alike(im, t.begin, 3) && t.type < 42, kBad);
    } else if (t.kind == 1) {
        need(alike(im, t.begin, t.count), kBad);
        if (t.begin >= im.meta) {
            ++im.meta;
        } else {
            need(t.begin + t.count <= im.meta, kBad);
            im.meta = im.meta + 2 - t.count;
        }
        im.ch.erase(im.ch.begin() + t.begin + 1, im.ch.begin() + t.begin + t.count);
        Channel palette;
        palette.w = t.colours + t.deltas;
        palette.h = t.count;
        palette.hs = palette.vs = -1;
        im.ch.insert(im.ch.begin(), std::move(palette));
    } else {
        if (t.steps.empty()) t.steps = usual_steps(im);
        for (const SqueezeStep& s : t.steps) {
            const std::size_t end = std::size_t(s.begin) + s.count;
            need(end <= im.ch.size() && im.ch.size() + s.count <= kMostChannels, kBad);
            if (s.begin < im.meta) {
                need(end <= im.meta && s.in_place, kBad);
                im.meta += s.count;
            }
            const std::size_t to = s.in_place ? end : im.ch.size();
            for (std::size_t i = 0; i < s.count; ++i) {
                Channel& c = im.ch[s.begin + i];
                need(c.w && c.h && c.hs < 30 && c.vs < 30, kBad);
                Channel rest;
                uint32_t& side = s.horizontal ? c.w : c.h;
                int& halved = s.horizontal ? c.hs : c.vs;
                const uint32_t whole = side;
                side = (whole + 1) / 2;
                if (halved >= 0) ++halved;
                rest.w = c.w;
                rest.h = c.h;
                rest.hs = c.hs;
                rest.vs = c.vs;
                (s.horizontal ? rest.w : rest.h) = whole / 2;
                im.ch.insert(im.ch.begin() + std::ptrdiff_t(to + i), std::move(rest));
            }
        }
    }
}

void undo_colour(Channels& im, const Transform& t) {
    const uint32_t order = t.type / 7, kind = t.type % 7;
    std::vector<int32_t>* in[3];
    for (std::size_t i = 0; i < 3; ++i) in[i] = &im.ch[t.begin + i].px;
    const std::size_t n = in[0]->size();
    int32_t *a = in[0]->data(), *b = in[1]->data(), *c = in[2]->data();
    const auto add = [](int32_t x, int32_t y) { return int32_t(uint32_t(x) + uint32_t(y)); };
    const auto sub = [](int32_t x, int32_t y) { return int32_t(uint32_t(x) - uint32_t(y)); };
    if (kind == 6) {
        for (std::size_t i = 0; i < n; ++i) {
            const int32_t rest = sub(a[i], c[i] >> 1), g = add(c[i], rest), blue = sub(rest, b[i] >> 1);
            a[i] = add(blue, b[i]);
            b[i] = g;
            c[i] = blue;
        }
    } else if (kind) {
        for (std::size_t i = 0; i < n; ++i) {
            if (kind & 1) c[i] = add(c[i], a[i]);
            if (kind >> 1 == 1) b[i] = add(b[i], a[i]);
            else if (kind >> 1 == 2) b[i] = add(b[i], int32_t((int64_t(a[i]) + c[i]) >> 1));
        }
    }
    if (order) {
        std::array<std::vector<int32_t>, 3> got{std::move(*in[0]), std::move(*in[1]), std::move(*in[2])};
        *in[order % 3] = std::move(got[0]);
        *in[(order + 1 + order / 3) % 3] = std::move(got[1]);
        *in[(order + 2 - order / 3) % 3] = std::move(got[2]);
    }
}

constexpr int16_t kDeltas[72][3] = {
    {0, 0, 0}, {4, 4, 4}, {11, 0, 0}, {0, 0, -13}, {0, -12, 0}, {-10, -10, -10}, {-18, -18, -18}, {-27, -27, -27},
    {-18, -18, 0}, {0, 0, -32}, {-32, 0, 0}, {-37, -37, -37}, {0, -32, -32}, {24, 24, 45}, {50, 50, 50}, {-45, -24, -24},
    {-24, -45, -45}, {0, -24, -24}, {-34, -34, 0}, {-24, 0, -24}, {-45, -45, -24}, {64, 64, 64}, {-32, 0, -32}, {0, -32, 0},
    {-32, 0, 32}, {-24, -45, -24}, {45, 24, 45}, {24, -24, -45}, {-45, -24, 24}, {80, 80, 80}, {64, 0, 0}, {0, 0, -64},
    {0, -64, -64}, {-24, -24, 45}, {96, 96, 96}, {64, 64, 0}, {45, -24, -24}, {34, -34, 0}, {112, 112, 112}, {24, -45, -45},
    {45, 45, -24}, {0, -32, 32}, {24, -24, 45}, {0, 96, 96}, {45, -24, 24}, {24, -45, -24}, {-24, -45, 24}, {0, -64, 0},
    {96, 0, 0}, {128, 128, 128}, {64, 0, 64}, {144, 144, 144}, {96, 96, 0}, {-36, -36, 36}, {45, -24, -45}, {45, -45, -24},
    {0, 0, -96}, {0, 128, 128}, {0, 96, 0}, {45, 24, -45}, {-128, 0, 0}, {24, -45, 24}, {-45, 24, -45}, {64, 0, -64},
    {64, -64, -64}, {96, 0, 96}, {45, -45, 24}, {24, 45, -45}, {64, 64, -64}, {128, 128, 0}, {0, 0, -128}, {-24, 45, -45}};

int64_t colour_of(const Channel& palette, int64_t index, uint32_t c, int bits) {
    const int64_t size = palette.w, top = (int64_t(1) << bits) - 1;
    if (index >= 0 && index < size) return palette.row(c)[index];
    if (c >= 3) return 0;
    if (index < 0) {
        index = -(index + 1) % 143;
        const int64_t v = kDeltas[(index + 1) >> 1][c] * (index & 1 ? 1 : -1);
        return bits > 8 ? v * (int64_t(1) << (bits - 8)) : v;
    }
    index -= size;
    if (index < 64) return (index >> (c * 2)) % 4 * top / 4 + (int64_t(1) << std::max(0, bits - 3));
    index -= 64;
    for (uint32_t i = 0; i < c; ++i) index /= 5;
    return index % 5 * top / 4;
}

void undo_palette(Channels& im, const Transform& t, const Weights& weights) {
    const Channel palette = std::move(im.ch[0]);
    im.ch.erase(im.ch.begin());
    if (t.begin >= im.meta - 1) --im.meta;
    else im.meta = im.meta + t.count - 2;
    const Channel index = im.ch[t.begin];
    im.ch.insert(im.ch.begin() + t.begin + 1, t.count - 1, index);
    for (uint32_t c = 0; c < t.count; ++c) {
        Channel& out = im.ch[t.begin + c];
        const bool weigh = t.predictor == kWeighted;
        Weighted weighted(weights, weigh ? out.w : 0);
        for (uint32_t y = 0; y < out.h; ++y) {
            const int32_t* from = index.row(y);
            int32_t* row = out.row(y);
            const int32_t *up = y ? row - out.w : nullptr, *up2 = y > 1 ? up - out.w : nullptr;
            for (uint32_t x = 0; x < out.w; ++x) {
                int64_t v = colour_of(palette, from[x], c, im.bits);
                int32_t unused = 0;
                if (weigh || (t.predictor && from[x] < int64_t(t.deltas))) {
                    const Around a = around(row, up, up2, x, out.w);
                    const int64_t guess = weigh ? weighted.at(x, y, a, unused) : 0;
                    if (from[x] < int64_t(t.deltas)) v += predict(t.predictor, a, guess);
                }
                row[x] = int32_t(v);
                if (weigh) weighted.learn(x, y, row[x]);
            }
        }
    }
}

/// How the difference of two neighbours is expected to go, from the averages around.
int64_t tendency(int64_t b, int64_t a, int64_t n) {
    int64_t d = 0;
    if (b >= a && a >= n) {
        d = (4 * b - 3 * n - a + 6) / 12;
        if (d - (d & 1) > 2 * (b - a)) d = 2 * (b - a) + 1;
        if (d + (d & 1) > 2 * (a - n)) d = 2 * (a - n);
    } else if (b <= a && a <= n) {
        d = (4 * b - 3 * n - a - 6) / 12;
        if (d + (d & 1) < 2 * (b - a)) d = 2 * (b - a) - 1;
        if (d - (d & 1) < 2 * (a - n)) d = 2 * (a - n);
    }
    return d;
}

void unsqueeze(Channel& c, const Channel& rest, bool horizontal) {
    Channel out;
    out.w = c.w + (horizontal ? rest.w : 0);
    out.h = c.h + (horizontal ? 0 : rest.h);
    out.hs = c.hs - (horizontal && c.hs > 0);
    out.vs = c.vs - (!horizontal && c.vs > 0);
    out.allocate();
    // The same steps either way, over rows across or columns down.
    const std::size_t lines = horizontal ? c.h : c.w, pairs = horizontal ? rest.w : rest.h, have = horizontal ? c.w : c.h;
    const std::size_t step = horizontal ? 1 : c.w, line = horizontal ? c.w : 1;
    const std::size_t rest_line = horizontal ? rest.w : 1, out_line = horizontal ? out.w : 1;
    const auto one = [&](std::size_t l, std::size_t i) {
        const int32_t *avg = c.px.data() + l * line, *diff = rest.px.data() + l * rest_line;
        int32_t* to = out.px.data() + l * out_line;
        const int64_t a = avg[i * step];
        if (i >= pairs) {
            to[2 * i * step] = int32_t(a);
            return;
        }
        const int64_t next = i + 1 < have ? avg[(i + 1) * step] : a, prev = i ? to[(2 * i - 1) * step] : a;
        const int64_t d = diff[i * step] + tendency(prev, a, next), first = a + d / 2;
        to[2 * i * step] = int32_t(first);
        to[(2 * i + 1) * step] = int32_t(first - d);
    };
    if (horizontal) for (std::size_t l = 0; l < lines; ++l) for (std::size_t i = 0; i < have; ++i) one(l, i);
    else for (std::size_t i = 0; i < have; ++i) for (std::size_t l = 0; l < lines; ++l) one(l, i);
    c = std::move(out);
}

Transform read_transform(Bits& b) {
    static constexpr Way kBegin[4] = {{3, 0}, {6, 8}, {10, 72}, {13, 1096}};
    const auto begin = [&] { return b.u32(kBegin[0], kBegin[1], kBegin[2], kBegin[3]); };
    Transform t;
    t.kind = b.read(2);
    need(t.kind < 3, kBad);
    if (t.kind == 2) {
        const uint32_t n = b.u32(is(0), {4, 1}, {6, 9}, {8, 41});
        for (uint32_t i = 0; i < n; ++i) {
            SqueezeStep s{};
            s.horizontal = b.flag();
            s.in_place = b.flag();
            s.begin = begin();
            s.count = b.u32(is(1), is(2), is(3), {4, 4});
            t.steps.push_back(s);
        }
        return t;
    }
    t.begin = begin();
    if (t.kind == 0) {
        t.type = b.u32(is(6), {2, 0}, {4, 2}, {6, 10});
        return t;
    }
    t.count = b.u32(is(1), is(3), is(4), {13, 1});
    t.colours = b.u32({8, 0}, {10, 256}, {12, 1280}, {16, 5376});
    t.deltas = b.u32(is(0), {8, 1}, {10, 257}, {16, 1281});
    t.predictor = b.read(4);
    need(t.predictor < kPredictors, kBad);
    return t;
}

} // namespace

Tree read_tree(Bits& b, std::size_t most_nodes) {
    Tree t;
    const Code code = read_code(b, 6);
    Numbers numbers(code, b);
    std::size_t todo = 1;
    uint32_t leaves = 0;
    while (todo) {
        need(t.nodes.size() < most_nodes, "JPEG XL: a tree that is too large");
        b.check();
        --todo;
        Node n;
        const uint32_t property = numbers.read(1);
        need(property <= 256, kBad);
        n.property = int32_t(property) - 1;
        if (n.property < 0) {
            n.predictor = numbers.read(2);
            need(n.predictor < kPredictors, kBad);
            n.offset = unpack_signed(numbers.read(3));
            const uint32_t log = numbers.read(4);
            need(log < 31, kBad);
            const uint32_t bits = numbers.read(5);
            need(bits < (1u << (31 - log)) - 1, kBad);
            n.multiplier = (bits + 1) << log;
            n.context = leaves++;
        } else {
            n.split = unpack_signed(numbers.read(0));
            n.above = uint32_t(t.nodes.size() + todo + 1);
            n.below = n.above + 1;
            todo += 2;
        }
        t.nodes.push_back(n);
    }
    numbers.finish();
    t.code = read_code(b, (t.nodes.size() + 1) / 2);
    return t;
}

void Transforms::undo(Channels& image) const {
    for (std::size_t i = list.size(); i-- > 0;) {
        const Transform& t = list[i];
        if (t.kind == 0) undo_colour(image, t);
        else if (t.kind == 1) undo_palette(image, t, weights);
        else for (std::size_t s = t.steps.size(); s-- > 0;) {
            const SqueezeStep& q = t.steps[s];
            const std::size_t end = std::size_t(q.begin) + q.count, from = q.in_place ? end : image.ch.size() - q.count;
            if (q.begin < image.meta) image.meta -= q.count;
            for (std::size_t c = 0; c < q.count; ++c) unsqueeze(image.ch[q.begin + c], image.ch[from + c], q.horizontal);
            image.ch.erase(image.ch.begin() + std::ptrdiff_t(from), image.ch.begin() + std::ptrdiff_t(from + q.count));
        }
    }
}

Transforms read_modular(Bits& b, Channels& image, uint32_t stream, const Tree* global, uint32_t largest) {
    Transforms t;
    if (image.ch.empty()) return t;
    const bool shared = b.flag();
    if (!b.flag()) {
        Weights& w = t.weights;
        w.p1 = b.read(5);
        w.p2 = b.read(5);
        for (auto& p : w.p3) p = b.read(5);
        for (auto& v : w.w) v = b.read(4);
    }
    const uint32_t count = b.u32(is(0), is(1), {4, 2}, {8, 18});
    std::size_t palettes = 0;
    for (uint32_t i = 0; i < count; ++i) {
        b.check();
        t.list.push_back(read_transform(b));
        Transform& last = t.list.back();
        if (last.kind == 1) {
            palettes += std::size_t(last.colours + last.deltas) * last.count;
            need(palettes <= std::size_t(1) << 23, kBad);
        }
        shape(image, last);
    }
    std::size_t end = 0, pixels = 0;
    uint32_t width = 0;
    bool any = false;
    for (; end < image.ch.size(); ++end) {
        const Channel& c = image.ch[end];
        if (!c.w || !c.h) continue;
        if (end >= image.meta && (c.w > largest || c.h > largest)) break;
        width = std::max(width, c.w);
        pixels += std::size_t(c.w) * c.h;
        any = true;
    }
    for (auto& c : image.ch) c.allocate();
    if (!any) return t;
    Tree own;
    if (!shared) own = read_tree(b, std::min<std::size_t>(std::size_t(1) << 20, 1024 + pixels));
    const Tree* tree = shared ? global : &own;
    need(tree && !tree->empty(), "JPEG XL: a modular picture without its tree");
    Numbers numbers(tree->code, b, width);
    for (std::size_t i = 0; i < end; ++i)
        if (image.ch[i].w && image.ch[i].h) read_channel(image, i, stream, *tree, t.weights, numbers, b);
    numbers.finish();
    return t;
}

} // namespace broimage::detail::jxl
