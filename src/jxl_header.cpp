// JPEG XL's headers (jxl_header.h).

#include "jxl_header.h"

#include <algorithm>
#include <cstddef>
#include <initializer_list>

namespace broimage::detail::jxl {

namespace {

constexpr std::size_t kMostExtra = 32;

struct Size { uint32_t w, h; };

uint32_t by_ratio(uint32_t ratio, uint32_t h) {
    static constexpr uint32_t kUp[8] = {0, 1, 12, 4, 3, 16, 5, 2}, kDown[8] = {1, 1, 10, 3, 2, 9, 4, 1};
    return uint32_t(std::min<uint64_t>(uint64_t(h) * kUp[ratio] / kDown[ratio], 0xFFFFFFFF));
}

Size read_size(Bits& b) {
    const bool small = b.flag();
    const auto side = [&] { return small ? (b.read(5) + 1) * 8 : b.u32({9, 1}, {13, 1}, {18, 1}, {30, 1}); };
    Size s{};
    s.h = side();
    const uint32_t ratio = b.read(3);
    s.w = ratio ? by_ratio(ratio, s.h) : side();
    return s;
}

Size read_preview_size(Bits& b) {
    const bool by8 = b.flag();
    const auto side = [&] {
        return by8 ? 8 * b.u32(is(16), is(32), {5, 1}, {9, 33}) : b.u32({6, 1}, {8, 65}, {10, 321}, {12, 1345});
    };
    Size s{};
    s.h = side();
    const uint32_t ratio = b.read(3);
    s.w = ratio ? by_ratio(ratio, s.h) : side();
    return s;
}

Depth read_depth(Bits& b) {
    Depth d;
    d.real = b.flag();
    if (d.real) {
        d.bits = b.u32(is(32), is(16), is(24), {6, 1});
        d.exponent = b.read(4) + 1;
        need(d.exponent >= 2 && d.exponent <= 8 && d.bits >= d.exponent + 3 && d.bits <= d.exponent + 24,
             "JPEG XL: an unknown kind of sample");
    } else {
        d.bits = b.u32(is(8), is(10), is(12), {6, 1});
        need(d.bits <= 31, "JPEG XL: samples of more than 31 bits");
    }
    return d;
}

void skip_name(Bits& b) {
    for (uint32_t n = b.u32(is(0), {4, 0}, {5, 16}, {10, 48}); n; --n) b.read(8);
}

void skip_extensions(Bits& b) {
    const uint64_t which = b.u64();
    uint64_t bits = 0;
    for (int i = 0; i < 64; ++i)
        if (which >> i & 1) {
            const uint64_t n = b.u64();
            need(n < uint64_t(1) << 32, "JPEG XL: a broken extension");
            bits += n;
        }
    for (; bits; bits -= std::min<uint64_t>(bits, 32)) {
        b.read(int(std::min<uint64_t>(bits, 32)));
        b.check();
    }
}

Extra read_extra(Bits& b) {
    Extra e;
    if (b.flag()) return e;
    e.kind = b.enumeration();
    e.depth = read_depth(b);
    e.shift = b.u32(is(0), is(3), is(4), {3, 1});
    skip_name(b);
    if (e.kind == 0) e.premultiplied = b.flag();
    if (e.kind == 2) for (int i = 0; i < 4; ++i) b.f16();
    if (e.kind == 5) b.u32(is(1), {2, 0}, {4, 3}, {8, 19});
    need(e.shift <= 3, "JPEG XL: an extra channel that is too small");
    return e;
}

void read_colours(Bits& b, ImageHeader& im) {
    if (b.flag()) return;
    const auto point = [&](std::size_t at) {
        for (std::size_t i = at; i < at + 2; ++i) im.xy[i] = unpack_signed(b.u32({19, 0}, {19, 524288}, {20, 1048576}, {21, 2097152})) * 1e-6;
    };
    const auto put = [&](std::size_t at, std::initializer_list<double> v) { std::copy(v.begin(), v.end(), im.xy.begin() + std::ptrdiff_t(at)); };
    im.icc = b.flag();
    const uint32_t space = b.enumeration();
    im.gray = space == 1;
    if (im.icc) return;
    if (space != 2) {
        const uint32_t white = b.enumeration();
        if (white == 2) point(6);
        else if (white == 10) put(6, {1 / 3.0, 1 / 3.0});
        else if (white == 11) put(6, {0.314, 0.351});
    }
    if (space != 2 && space != 1) {
        const uint32_t primaries = b.enumeration();
        if (primaries == 2) for (std::size_t i = 0; i < 3; ++i) point(i * 2);
        else if (primaries == 9) put(0, {0.708, 0.292, 0.17, 0.797, 0.131, 0.046});
        else if (primaries == 11) put(0, {0.68, 0.32, 0.265, 0.69, 0.15, 0.06});
    }
    if (space == 2) {
        im.transfer = 0;
        im.gamma = 1 / 3.f;
    } else if (b.flag()) {
        im.transfer = 0;
        im.gamma = float(b.read(24)) * 1e-7f;
        need(im.gamma > 0 && im.gamma <= 1, "JPEG XL: an impossible gamma");
    } else {
        im.transfer = b.enumeration();
    }
    b.enumeration();  // the rendering intent
}

// Read to its end whatever its size; one of more than 4 MB is not kept.
void read_profile(Bits& b, std::vector<uint8_t>& out) {
    const uint64_t size = b.u64();
    need(size <= uint64_t(1) << 28, "JPEG XL: a colour profile that is too large");
    const Code code = read_code(b, 41);
    Numbers numbers(code, b);
    const auto near = [](uint32_t c) -> uint32_t {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 0;
        if ((c >= '0' && c <= '9') || c == '.' || c == ',') return 1;
        if (c <= 1) return 2 + c;
        return c < 16 ? 4 : c == 255 ? 6 : c > 240 ? 5 : 7;
    };
    const auto far = [](uint32_t c) -> uint32_t {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return 0;
        if ((c >= '0' && c <= '9') || c == '.' || c == ',') return 1;
        return c < 16 ? 2 : c > 240 ? 3 : 4;
    };
    uint32_t one = 0, two = 0;
    for (uint64_t i = 0; i < size; ++i) {
        const uint32_t v = numbers.read(i <= 128 ? 0 : 1 + near(one) + far(two) * 8);
        need(v < 256, "JPEG XL: a broken colour profile");
        two = one;
        one = v;
        if (size <= uint64_t(1) << 22) out.push_back(uint8_t(v));
        if (!(i & 1023)) b.check();
    }
    numbers.finish();
}

void read_kernel(Bits& b, std::vector<float>& to, std::size_t n) {
    to.resize(n);
    for (auto& v : to) v = b.f16();
}

Blend read_blend(Bits& b, bool extra, bool partial) {
    Blend k;
    k.mode = b.u32(is(0), is(1), is(2), {2, 3});
    need(k.mode <= 4, "JPEG XL: an unknown blend");
    const bool by_alpha = k.mode == 2 || k.mode == 3;
    if (extra && by_alpha) k.alpha = b.u32(is(0), is(1), is(2), {3, 3});
    if ((extra && by_alpha) || k.mode == 4) k.clamp = b.flag();
    if (k.mode || partial) k.source = b.read(2);
    return k;
}

void read_passes(Bits& b, FrameHeader& f) {
    const uint32_t n = b.u32(is(1), is(2), is(3), {3, 4});
    f.passes.assign(n, Pass{});
    uint32_t down[4]{}, last[4]{}, downs = 0;
    if (n > 1) {
        downs = b.u32(is(0), is(1), is(2), {1, 3});
        for (uint32_t i = 0; i + 1 < n; ++i) f.passes[i].shift = b.read(2);
        for (uint32_t i = 0; i < downs; ++i) down[i] = b.u32(is(1), is(2), is(4), is(8));
        for (uint32_t i = 0; i < downs; ++i) last[i] = b.u32(is(0), is(1), is(2), {3, 0});
    }
    int least = 3, most = 2;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t k = 0; k < downs; ++k) if (last[k] == i) least = ceil_log2(down[k]);
        if (i + 1 == n) least = 0;
        f.passes[i].least = least;
        f.passes[i].most = most;
        most = least - 1;
    }
}

void read_filters(Bits& b, FrameHeader& f) {
    if (b.flag()) return;
    f.gaborish = b.flag();
    if (f.gaborish && b.flag())
        for (auto& g : f.gab) {
            g = {b.f16(), b.f16()};
            need(std::fabs(1 + 4 * (g[0] + g[1])) > 1e-8f, "JPEG XL: a broken filter");
        }
    f.epf = b.read(2);
    if (f.epf) {
        if (!f.modular && b.flag()) for (auto& s : f.sharp) s = b.f16();
        if (b.flag()) {
            for (auto& s : f.epf_scale) s = b.f16();
            b.f16();
            b.f16();
        }
        if (b.flag()) {
            if (!f.modular) f.epf_quant = b.f16();
            f.epf_first = b.f16();
            f.epf_last = b.f16();
            f.epf_border = b.f16();
        }
        if (f.modular) f.epf_modular = b.f16();
        need(!f.modular || f.epf_modular >= 1e-8f, "JPEG XL: a broken filter");
    }
    skip_extensions(b);
}

} // namespace

ImageHeader read_image_header(Bits& b) {
    ImageHeader im;
    need(b.read(16) == 0x0AFF, "not a JPEG XL");
    const Size size = read_size(b);
    im.w = size.w;
    im.h = size.h;
    if (!b.flag()) {
        const bool more = b.flag();
        if (more) {
            im.orientation = b.read(3) + 1;
            if (b.flag()) read_size(b);
            im.preview = b.flag();
            if (im.preview) {
                const Size p = read_preview_size(b);
                im.preview_w = p.w;
                im.preview_h = p.h;
            }
            im.animated = b.flag();
            if (im.animated) {
                im.ticks = b.u32(is(100), is(1000), {10, 1}, {30, 1});
                im.tick_parts = b.u32(is(1), is(1001), {8, 1}, {10, 1});
                im.loops = b.u32(is(0), {3, 0}, {16, 0}, {32, 0});
                im.timecodes = b.flag();
            }
        }
        im.depth = read_depth(b);
        b.flag();  // whether 16 bits hold the modular numbers
        const uint32_t n = b.u32(is(0), is(1), {4, 2}, {12, 1});
        need(n <= kMostExtra, "JPEG XL: more extra channels than are read");
        for (uint32_t i = 0; i < n; ++i) im.extra.push_back(read_extra(b));
        im.xyb = b.flag();
        read_colours(b, im);
        if (more && !b.flag()) {
            im.peak = b.f16();
            need(im.peak > 0, "JPEG XL: a picture without light");
            b.f16();
            b.flag();
            b.f16();
        }
        skip_extensions(b);
    }
    if (!b.flag()) {
        if (im.xyb && !b.flag()) {
            for (auto& v : im.opsin) v = b.f16();
            for (auto& v : im.opsin_bias) v = b.f16();
            for (auto& v : im.quant_bias) v = b.f16();
        }
        const uint32_t own = b.read(3);
        if (own & 1) read_kernel(b, im.up2, 15);
        if (own & 2) read_kernel(b, im.up4, 55);
        if (own & 4) read_kernel(b, im.up8, 210);
    }
    b.check();
    if (im.icc) read_profile(b, im.profile);
    b.align();
    b.check();
    return im;
}

Layout layout_of(const FrameHeader& f) {
    const auto div = [](uint32_t a, uint32_t d) { return uint32_t((uint64_t(a) + d - 1) / d); };
    const int hs = std::max({f.hs[0], f.hs[1], f.hs[2]}), vs = std::max({f.vs[0], f.vs[1], f.vs[2]});
    Layout l;
    l.w = div(f.w, f.up);
    l.h = div(f.h, f.up);
    l.group = 128u << f.group_shift;
    l.bw = div(l.w, 8u << hs) << hs;
    l.bh = div(l.h, 8u << vs) << vs;
    l.gx = div(l.w, l.group);
    l.gy = div(l.h, l.group);
    l.lx = div(l.bw, l.group);
    l.ly = div(l.bh, l.group);
    return l;
}

FrameHeader read_frame_header(Bits& b, const ImageHeader& im) {
    FrameHeader f;
    f.w = im.w;
    f.h = im.h;
    f.extra_up.assign(im.extra.size(), 1);
    f.extra_blend.assign(im.extra.size(), Blend{});
    if (b.flag()) {
        for (std::size_t i = 0; i < im.extra.size(); ++i) f.extra_up[i] = 1u << im.extra[i].shift;
        return f;
    }
    f.kind = b.read(2);
    f.modular = b.flag();
    f.flags = b.u64();
    if (!im.xyb) f.ycbcr = b.flag();
    if (!f.from_lf()) {
        if (f.ycbcr) {
            static constexpr int kH[4] = {0, 1, 1, 0}, kV[4] = {0, 1, 0, 1};
            std::array<uint32_t, 3> mode;
            for (auto& m : mode) m = b.read(2);
            int h = 0, v = 0;
            for (const uint32_t m : mode) {
                h = std::max(h, kH[m]);
                v = std::max(v, kV[m]);
            }
            for (std::size_t c = 0; c < 3; ++c) {
                f.hs[c] = h - kH[mode[c]];
                f.vs[c] = v - kV[mode[c]];
            }
        }
        f.up = 1u << b.read(2);
        for (std::size_t i = 0; i < im.extra.size(); ++i) {
            f.extra_up[i] = 1u << (b.read(2) + im.extra[i].shift);
            need(f.extra_up[i] <= 8 && f.extra_up[i] >= f.up, "JPEG XL: an extra channel of an unknown size");
        }
    }
    if (f.modular) f.group_shift = b.read(2);
    if (im.xyb && !f.modular) {
        f.x_scale = b.read(3);
        f.b_scale = b.read(3);
    } else {
        f.x_scale = f.b_scale = 2;
    }
    if (f.kind != FrameHeader::Reference) read_passes(b, f);
    bool partial = false;
    if (f.kind == FrameHeader::Lf) {
        f.level = 1 + b.read(2);
        f.w = uint32_t((uint64_t(im.w) + (1ull << (3 * f.level)) - 1) >> (3 * f.level));
        f.h = uint32_t((uint64_t(im.h) + (1ull << (3 * f.level)) - 1) >> (3 * f.level));
    } else {
        f.cropped = b.flag();
        if (f.cropped) {
            const auto number = [&] { return b.u32({8, 0}, {11, 256}, {14, 2304}, {30, 18688}); };
            if (f.normal()) {
                f.x0 = unpack_signed(number());
                f.y0 = unpack_signed(number());
            }
            f.w = number();
            f.h = number();
            need(f.w && f.h, "JPEG XL: an empty frame");
            partial = f.normal() && (f.x0 > 0 || f.y0 > 0 || int64_t(f.x0) + f.w < im.w || int64_t(f.y0) + f.h < im.h);
        }
    }
    if (f.normal()) {
        f.blend = read_blend(b, !im.extra.empty(), partial);
        for (auto& k : f.extra_blend) k = read_blend(b, true, partial);
        for (const Blend& k : f.extra_blend) need(k.alpha < im.extra.size(), "JPEG XL: a blend by a channel there is not");
        need(im.extra.empty() || f.blend.alpha < im.extra.size(), "JPEG XL: a blend by a channel there is not");
        if (im.animated) {
            f.duration = b.u32(is(0), is(1), {8, 0}, {32, 0});
            if (im.timecodes) b.read(32);
        }
        f.last = b.flag();
    } else {
        f.last = false;
    }
    if (f.kind != FrameHeader::Lf && !f.last) f.save_as = b.read(2);
    if (f.kind == FrameHeader::Lf) f.save_plain = true;
    else if (f.kind == FrameHeader::Reference || (f.referable() && !f.blend.mode && !partial)) f.save_plain = b.flag();
    skip_name(b);
    read_filters(b, f);
    skip_extensions(b);
    b.check();
    return f;
}

std::vector<Section> read_sections(Bits& b, const FrameHeader& f, const Layout& l) {
    const uint64_t parts = uint64_t(l.groups()) * f.passes.size();
    const uint64_t count = parts == 1 ? 1 : 2 + l.lf_groups() + parts;
    need(count <= 1u << 20, "JPEG XL: a frame in too many parts");
    std::vector<uint32_t> order;
    if (b.flag()) {
        need(count <= 1u << 16, "JPEG XL: a frame in too many parts");
        const Code code = read_code(b, 8);
        Numbers numbers(code, b);
        order = read_permutation(numbers, uint32_t(count), 0);
        numbers.finish();
    }
    b.align();
    std::vector<Section> stored(count);
    std::size_t at = 0;
    for (auto& s : stored) {
        s.at = at;
        s.size = b.u32({10, 0}, {14, 1024}, {22, 17408}, {30, 4211712});
        at += s.size;
        if (b.over()) break;
    }
    b.align();
    b.check();
    if (order.empty()) return stored;
    std::vector<Section> out(count);
    for (std::size_t i = 0; i < count; ++i) out[i] = stored[order[i]];
    return out;
}

} // namespace broimage::detail::jxl
