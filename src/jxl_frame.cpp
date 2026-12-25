// One frame of a JPEG XL, from its parts to pixels (jxl_frame.h).

#include "jxl_frame.h"

#include "parallel.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <new>

namespace broimage::detail::jxl {

namespace {

constexpr char kBadPatch[] = "JPEG XL: a broken patch";

/// work(i) for every i under `count`, on several threads; what one throws is thrown here.
template <class Work>
void each(std::size_t count, Work work) {
    std::mutex m;
    const char* why = nullptr;
    std::atomic<bool> stop{false};
    on_threads(count, [&](std::size_t i) {
        if (stop) return;
        const char* told = nullptr;
        try {
            work(i);
        } catch (const Error& e) {
            told = e.why;
        } catch (const std::bad_alloc&) {
            told = "JPEG XL: not enough memory";
        }
        if (told) {
            std::lock_guard lock(m);
            if (!why) why = told;
            stop = true;
        }
    });
    if (why) bad(why);
}

struct Patch {
    uint32_t frame = 0;
    Place place;
    Blend colour;
    std::vector<Blend> extra;
};

std::vector<Patch> read_patches(Bits& b, const Work& w, const Kept& kept) {
    const Code code = read_code(b, 10);
    Numbers numbers(code, b);
    std::vector<Patch> out;
    const std::size_t extra = w.image.extra.size();
    const uint64_t most = 1024 * 1024 + uint64_t(w.l.w) * w.l.h * 16;  // pixels put down in all
    uint64_t area = 0;
    for (uint32_t kinds = numbers.read(0); kinds; --kinds) {
        b.check();
        Patch p;
        p.frame = numbers.read(1);
        need(p.frame < 4, kBadPatch);
        p.place.from_x = numbers.read(3);
        p.place.from_y = numbers.read(3);
        p.place.w = numbers.read(2) + 1;
        p.place.h = numbers.read(2) + 1;
        const Saved& from = kept.frames[p.frame];
        need(from.planes && from.plain, "JPEG XL: patches from a frame that was not kept");
        const Plane& f = (*from.planes)[0];
        need(uint64_t(p.place.from_x) + p.place.w <= f.w && uint64_t(p.place.from_y) + p.place.h <= f.h, kBadPatch);
        const uint32_t count = numbers.read(7) + 1;
        for (uint32_t i = 0; i < count; ++i) {
            b.check();
            if (i) {
                p.place.x += unpack_signed(numbers.read(6));
                p.place.y += unpack_signed(numbers.read(6));
            } else {
                p.place.x = numbers.read(4);
                p.place.y = numbers.read(4);
            }
            need(p.place.x >= 0 && p.place.y >= 0 && p.place.x + p.place.w <= w.l.w && p.place.y + p.place.h <= w.l.h, kBadPatch);
            area += uint64_t(p.place.w) * p.place.h;
            need(area <= most && out.size() < 1u << 20, kBadPatch);
            p.extra.assign(extra, Blend{});
            for (std::size_t k = 0; k <= extra; ++k) {
                static constexpr uint32_t kModes[8] = {5, 0, 1, 4, 2, 6, 3, 7};  // as blend() numbers them
                const uint32_t mode = numbers.read(5);
                need(mode < 8, kBadPatch);
                Blend& to = k ? p.extra[k - 1] : p.colour;
                to.mode = kModes[mode];
                if (mode >= 4 && extra > 1) to.alpha = numbers.read(8);
                need(!to.alpha || to.alpha < extra, kBadPatch);
                if (mode >= 3) to.clamp = numbers.read(9) != 0;
            }
            out.push_back(p);
        }
    }
    numbers.finish();
    return out;
}

/// The channels of a group's part of the picture, into their place.
void read_modular_group(Bits& b, Work& w, uint32_t x, uint32_t y, uint32_t side, int least, int most, uint32_t stream) {
    std::vector<Channel>& all = w.modular.ch;
    std::size_t first = w.modular.meta;
    while (first < all.size() && all[first].w <= w.l.group && all[first].h <= w.l.group) ++first;
    struct From { std::size_t channel; uint32_t x, y; };
    std::vector<From> from;
    Channels part;
    part.bits = w.modular.bits;
    for (std::size_t i = first; i < all.size(); ++i) {
        const Channel& c = all[i];
        const int halved = std::min(c.hs, c.vs);
        if (halved < least || halved > most || c.hs > 30 || c.vs > 30) continue;
        const uint32_t cx = x >> c.hs, cy = y >> c.vs;
        if (cx >= c.w || cy >= c.h) continue;
        Channel p;
        p.w = std::min(side >> c.hs, c.w - cx);
        p.h = std::min(side >> c.vs, c.h - cy);
        if (!p.w || !p.h) continue;
        p.hs = c.hs;
        p.vs = c.vs;
        part.ch.push_back(std::move(p));
        from.push_back({i, cx, cy});
    }
    if (part.ch.empty()) return;
    read_modular(b, part, stream, &w.tree).undo(part);
    need(part.ch.size() == from.size(), "JPEG XL: a broken modular picture");
    for (std::size_t i = 0; i < from.size(); ++i) {
        const Channel& p = part.ch[i];
        Channel& c = all[from[i].channel];
        for (uint32_t r = 0; r < p.h; ++r) std::memcpy(c.row(from[i].y + r) + from[i].x, p.row(r), p.w * sizeof(int32_t));
    }
}

Plane to_real(const Channel& c, const Depth& d) {
    Plane out(c.w, c.h);
    if (!d.real) {
        const double k = 1.0 / double((uint64_t(1) << d.bits) - 1);
        for (std::size_t i = 0; i < c.px.size(); ++i) out.v[i] = float(c.px[i] * k);
        return out;
    }
    const uint32_t mantissa = d.bits - d.exponent - 1, bias = (1u << (d.exponent - 1)) - 1;
    for (std::size_t i = 0; i < c.px.size(); ++i) {
        const uint32_t v = uint32_t(c.px[i]);
        if (d.bits == 32) {
            out.v[i] = std::bit_cast<float>(v);
            continue;
        }
        const uint32_t e = v >> mantissa & ((1u << d.exponent) - 1), m = v & ((1u << mantissa) - 1);
        const float size = std::ldexp(float(e ? m | 1u << mantissa : m), int(e ? e : 1) - int(bias) - int(mantissa));
        out.v[i] = v >> (d.bits - 1) & 1 ? -size : size;
    }
    return out;
}

void read_global(Bits& b, Work& w, const Kept& kept, std::vector<Patch>& patches) {
    const FrameHeader& f = w.f;
    if (f.patches()) patches = read_patches(b, w, kept);
    if (f.splines()) w.splines = read_splines(b, w.l.w, w.l.h);
    if (f.noise()) for (auto& v : w.noise) v = float(b.read(10)) / 1024;
    if (!b.flag())
        for (auto& s : w.lf_step) {
            s = b.f16() / 128;
            need(s > 1e-8f, "JPEG XL: a broken quantiser");
        }
    if (!f.modular) read_vardct_global(b, w);
    const uint32_t colours = f.modular ? (f.ycbcr ? 3 : w.image.colours()) : 0;
    const auto div = [](uint32_t a, uint32_t d) { return uint32_t((uint64_t(a) + d - 1) / d); };
    w.modular.bits = int(w.image.depth.bits);
    for (uint32_t c = 0; c < colours; ++c) {
        Channel ch;
        ch.hs = f.hs[c];
        ch.vs = f.vs[c];
        ch.w = div(w.l.w, 1u << ch.hs);
        ch.h = div(w.l.h, 1u << ch.vs);
        w.modular.ch.push_back(std::move(ch));
    }
    for (const uint32_t up : f.extra_up) {
        Channel ch;
        ch.hs = ch.vs = ceil_log2(up) - ceil_log2(f.up);
        ch.w = div(f.w, up);
        ch.h = div(f.h, up);
        w.modular.ch.push_back(std::move(ch));
    }
    if (b.flag()) {
        const uint64_t pixels = uint64_t(w.l.bw) * w.l.bh * 64 * (3 + f.extra_up.size());
        w.tree = read_tree(b, std::size_t(std::min<uint64_t>(1u << 22, 1024 + pixels / 16)));
    }
    w.transforms = read_modular(b, w.modular, 0, &w.tree, w.l.group);
    b.check();
}

void read_parts(Work& w, const std::vector<Section>& sections, const uint8_t* data, std::size_t size, const Kept& kept,
                std::vector<Patch>& patches) {
    const FrameHeader& f = w.f;
    const Layout& l = w.l;
    const bool one = sections.size() == 1;
    const auto open = [&](std::size_t i) {
        const Section& s = sections[i];
        need(s.at <= size && s.size <= size - s.at, "JPEG XL: the data ends too soon");
        return Bits(data + s.at, s.size);
    };
    Bits first = open(0);
    read_global(first, w, kept, patches);
    if (f.from_lf()) {
        const auto& lf = kept.lf[f.level < 4 ? f.level : 0];
        need(f.level < 4 && lf && (*lf)[0].w == l.bw && (*lf)[0].h == l.bh, "JPEG XL: a frame without its low frequencies");
        if (!f.modular) for (std::size_t c = 0; c < 3; ++c) w.lf[c] = (*lf)[c];
    }
    const auto lf_group = [&](Bits& b, uint32_t g) {
        if (!f.modular && !f.from_lf()) read_lf(b, w, g);
        read_modular_group(b, w, g % l.lx * l.group * 8, g / l.lx * l.group * 8, l.group * 8, 3, 1000, modular_lf_stream(l, g));
        if (!f.modular) read_hf_maps(b, w, g);
        b.check();
    };
    if (one) lf_group(first, 0);
    else each(l.lf_groups(), [&](std::size_t g) {
        Bits b = open(1 + g);
        lf_group(b, uint32_t(g));
    });
    if (!f.modular) {
        if (!f.rough_lf() && !f.from_lf() && !f.halved()) smooth_lf(w);
        Bits b = one ? first : open(1 + std::size_t(l.lf_groups()));
        read_hf_global(b, w);
        b.check();
        first = b;
        fill_steps(w);
    }
    each(l.groups(), [&](std::size_t g) {
        std::vector<Bits> passes;
        for (std::size_t p = 0; p < f.passes.size(); ++p)
            passes.push_back(one ? first : open(2 + std::size_t(l.lf_groups()) + p * l.groups() + g));
        if (!f.modular) read_hf_group(passes, w, uint32_t(g));
        for (std::size_t p = 0; p < passes.size(); ++p) {
            read_modular_group(passes[p], w, uint32_t(g % l.gx) * l.group, uint32_t(g / l.gx) * l.group, l.group,
                               f.passes[p].least, f.passes[p].most, modular_hf_stream(l, uint32_t(p), uint32_t(g)));
            passes[p].check();
        }
    });
    w.transforms.undo(w.modular);
}

float mixed(const Blend& how, float under, float over, float under_a, float over_a, bool premultiplied, bool is_alpha) {
    uint32_t mode = how.mode;
    if (mode > 5) {  // the other way round
        std::swap(under, over);
        std::swap(under_a, over_a);
        mode -= 4;
    }
    if (how.clamp) over_a = std::clamp(over_a, 0.f, 1.f);
    switch (mode) {
    case 0: return over;
    case 1: return under + over;
    case 2: {
        const float a = 1 - (1 - over_a) * (1 - under_a);
        if (is_alpha) return a;
        if (premultiplied) return over + under * (1 - over_a);
        return a > 0 ? (over * over_a + under * under_a * (1 - over_a)) / a : 0;
    }
    case 3: return is_alpha ? under : under + over * over_a;
    case 4: return under * (how.clamp ? std::clamp(over, 0.f, 1.f) : over);
    default: return under;
    }
}

} // namespace

void blend(Planes& under, const Planes& over, const Place& at, const Blend& colour, const std::vector<Blend>& extra,
           const ImageHeader& image) {
    const std::size_t extras = image.extra.size();
    std::vector<std::vector<float>> before(extras);
    const int64_t left = std::max<int64_t>(0, -at.x), right = std::min<int64_t>(at.w, int64_t(under[0].w) - at.x);
    if (right <= left) return;
    for (uint32_t y = 0; y < at.h; ++y) {
        const int64_t to = at.y + y;
        if (to < 0 || to >= under[0].h) continue;
        // The alphas as they were: every channel is blended by those.
        for (std::size_t i = 0; i < extras; ++i) {
            const float* r = under[3 + i].row(uint32_t(to)) + at.x;
            before[i].assign(r + left, r + right);
        }
        for (std::size_t c = 0; c < 3 + extras; ++c) {
            const Blend& how = c < 3 ? colour : extra[c - 3];
            if (how.mode == 5) continue;
            const bool by_alpha = extras && how.mode != 0 && how.mode != 1 && how.mode != 4;
            const float* o = over[c].row(at.from_y + y) + at.from_x;
            const float* oa = by_alpha ? over[3 + how.alpha].row(at.from_y + y) + at.from_x : nullptr;
            float* u = under[c].row(uint32_t(to)) + at.x;
            const bool premultiplied = by_alpha && image.extra[how.alpha].premultiplied, is_alpha = c >= 3 && c - 3 == how.alpha;
            for (int64_t x = left; x < right; ++x)
                u[x] = mixed(how, u[x], o[x], by_alpha ? before[how.alpha][std::size_t(x - left)] : 1, oa ? oa[x] : 1, premultiplied, is_alpha);
        }
    }
}

Planes decode_frame(const ImageHeader& image, const FrameHeader& f, const std::vector<Section>& sections,
                    const uint8_t* data, std::size_t size, const Kept& kept, std::shared_ptr<const Planes>* plain) {
    Work w(image, f);
    std::vector<Patch> patches;
    read_parts(w, sections, data, size, kept, patches);

    std::array<Plane, 3> px;
    std::size_t extra_from = 0;
    if (f.modular) {
        const std::vector<Channel>& ch = w.modular.ch;
        if (image.xyb) {
            const float* k = w.lf_step.data();
            for (std::size_t c = 0; c < 3; ++c) px[c] = Plane(w.l.w, w.l.h);
            for (std::size_t i = 0; i < ch[0].px.size(); ++i) {
                px[0].v[i] = float(ch[1].px[i]) * k[0];
                px[1].v[i] = float(ch[0].px[i]) * k[1];
                px[2].v[i] = float(int64_t(ch[2].px[i]) + ch[0].px[i]) * k[2];
            }
            extra_from = 3;
        } else if (!f.ycbcr && image.colours() == 1) {
            px[0] = to_real(ch[0], image.depth);
            px[1] = px[2] = px[0];
            extra_from = 1;
        } else {
            for (std::size_t c = 0; c < 3; ++c) px[c] = to_real(ch[c], image.depth);
            extra_from = 3;
        }
    } else {
        px = std::move(w.px);
    }
    for (std::size_t c = 0; c < 3; ++c)
        px[c] = f.hs[c] || f.vs[c] ? widen(px[c], f.hs[c], f.vs[c], w.l.w, w.l.h) : upsample(px[c], 1, w.l.w, w.l.h, image);

    if (f.gaborish) gaborish(px, f);
    if (f.epf) {
        std::vector<float> sigma;
        if (!f.modular) {
            sigma.resize(w.quant.size());
            const float k = f.epf_quant * 65536 / float(w.global_scale) / -1.1715728752538099f;
            for (std::size_t i = 0; i < sigma.size(); ++i) sigma[i] = 1 / std::min(-1e-4f, k / float(w.quant[i]) * f.sharp[w.sharp[i]]);
        }
        edge_filter(px, f, sigma, w.l.bw);
    }

    Planes out(3 + image.extra.size());
    for (std::size_t c = 0; c < 3; ++c) out[c] = std::move(px[c]);
    for (std::size_t i = 0; i < image.extra.size(); ++i)
        out[3 + i] = upsample(to_real(w.modular.ch[extra_from + i], image.extra[i].depth), f.extra_up[i] / f.up, w.l.w, w.l.h, image);
    for (const Patch& p : patches) blend(out, *kept.frames[p.frame].planes, p.place, p.colour, p.extra, image);
    if (f.splines()) draw_splines(out, w.splines, w.base_x, w.base_b);
    if (f.up > 1) for (auto& p : out) p = upsample(p, f.up, f.w, f.h, image);
    if (f.noise()) add_noise(out, w, kept);
    if (plain) *plain = std::make_shared<const Planes>(out);
    make_colours(out, image, f);
    return out;
}

} // namespace broimage::detail::jxl
