// JPEG XL files (decode_jxl.h): the container, the frames put one on another,
// and what comes out.

#include "decode_jxl.h"

#include "jxl_frame.h"
#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <type_traits>
#include <utility>

namespace broimage::detail {

namespace {

using namespace jxl;

constexpr uint8_t kBox[12] = {0, 0, 0, 12, 'J', 'X', 'L', ' ', 0x0D, 0x0A, 0x87, 0x0A};

struct Bytes {
    const uint8_t* data = nullptr;
    std::size_t size = 0;
    std::vector<uint8_t> own;  // a codestream that lay in pieces
};

Bytes codestream(const uint8_t* d, std::size_t n) {
    Bytes out;
    if (n < 12 || std::memcmp(d, kBox, 12)) {
        out.data = d;
        out.size = n;
        return out;
    }
    const auto u32 = [&](std::size_t i) { return uint64_t(d[i]) << 24 | uint64_t(d[i + 1]) << 16 | uint64_t(d[i + 2]) << 8 | d[i + 3]; };
    for (std::size_t at = 0; n - at >= 8;) {
        uint64_t size = u32(at);
        std::size_t head = 8;
        if (size == 1) {
            if (n - at < 16) break;
            size = u32(at + 8) << 32 | u32(at + 12);
            head = 16;
        }
        if (!size || size > n - at) size = n - at;  // to the end; one cut short gives what there is
        need(size >= head, "JPEG XL: a broken container");
        const uint8_t* body = d + at + head;
        const std::size_t length = std::size_t(size) - head;
        if (!std::memcmp(d + at + 4, "jxlc", 4)) {
            out.data = body;
            out.size = length;
            return out;
        }
        if (!std::memcmp(d + at + 4, "jxlp", 4) && length >= 4) out.own.insert(out.own.end(), body + 4, body + length);
        at += std::size_t(size);
    }
    need(!out.own.empty(), "JPEG XL: a container without a picture");
    out.data = out.own.data();
    out.size = out.own.size();
    return out;
}

class Reader {
public:
    Reader(const uint8_t* data, std::size_t size) : bytes_(codestream(data, size)) {
        Bits b(bytes_.data, bytes_.size);
        image_ = read_image_header(b);
        check_size(image_.w, image_.h);
        start_ = b.at() / 8;
        if (image_.preview) {
            ImageHeader small = image_;
            small.w = image_.preview_w;
            small.h = image_.preview_h;
            start_ = look(start_, small).end;
        }
        at_ = start_;
    }
    const ImageHeader& image() const { return image_; }
    const Planes& canvas() const { return canvas_; }
    void rewind() {
        at_ = start_;
        kept_ = {};
        done_ = false;
    }
    /// On to the next frame that shows. False after the last.
    bool next() {
        while (!done_) {
            const Frame frame = look(at_, image_);
            const FrameHeader& f = frame.header;
            check_size(f.w, f.h);
            std::shared_ptr<const Planes> plain;
            const bool save = f.referable();
            Planes got = decode_frame(image_, f, frame.sections, bytes_.data + frame.data, bytes_.size - frame.data, kept_,
                                      f.kind == FrameHeader::Lf || (save && f.save_plain) ? &plain : nullptr);
            at_ = frame.end;
            done_ = f.last;
            if (f.kind == FrameHeader::Lf) {
                kept_.lf[f.level - 1] = plain;
            } else if (f.normal()) {
                put(std::move(got), f);
                if (save) kept_.frames[f.save_as] = {f.save_plain ? plain : std::make_shared<const Planes>(canvas_), f.save_plain};
            } else if (save) {
                kept_.frames[f.save_as] = {f.save_plain ? plain : std::make_shared<const Planes>(std::move(got)), f.save_plain};
            }
            if (f.shown()) {
                ++kept_.shown;
                kept_.unshown = 0;
                return true;
            }
            ++kept_.unshown;
        }
        return false;
    }
    /// How long each frame shows, in ticks, from the headers alone. What a file cut short still tells.
    std::vector<uint32_t> durations() const {
        std::vector<uint32_t> out;
        try {
            for (std::size_t at = start_;;) {
                const Frame f = look(at, image_);
                if (f.header.shown()) out.push_back(f.header.duration);
                if (f.header.last) break;
                at = f.end;
            }
        } catch (const Error&) {
            if (out.empty()) throw;
        }
        return out;
    }

private:
    struct Frame {
        FrameHeader header;
        std::vector<Section> sections;
        std::size_t data = 0, end = 0;
    };
    Frame look(std::size_t at, const ImageHeader& image) const {
        need(at < bytes_.size, "JPEG XL: the data ends too soon");
        Bits b(bytes_.data + at, bytes_.size - at);
        Frame f;
        f.header = read_frame_header(b, image);
        f.sections = read_sections(b, f.header, layout_of(f.header));
        f.data = at + b.at() / 8;
        std::size_t end = 0;
        for (const Section& s : f.sections) end = std::max(end, s.at + s.size);
        f.end = f.data + end;
        return f;
    }
    /// 16 megapixels always; as many as 128 from a file that could hold them.
    /// Channels past the fourth count as more pixels.
    void check_size(uint32_t w, uint32_t h) const {
        need(w <= 1u << 27 && h <= 1u << 27, "JPEG XL: larger than is read");
        const uint64_t pixels = uint64_t(w) * h * std::max<std::size_t>(4, 3 + image_.extra.size()) / 4;
        need(w && h && (pixels <= 1u << 24 || (pixels <= 1u << 27 && pixels <= uint64_t(bytes_.size) * 4096)),
             "JPEG XL: larger than is read");
    }
    void put(Planes got, const FrameHeader& f) {
        bool alone = !f.blend.mode && !f.x0 && !f.y0 && f.w == image_.w && f.h == image_.h;
        for (const Blend& k : f.extra_blend) alone = alone && !k.mode;
        if (alone) {
            canvas_ = std::move(got);
            return;
        }
        Planes under(got.size());
        for (std::size_t c = 0; c < under.size(); ++c) {
            const Saved& from = kept_.frames[c < 3 ? f.blend.source : f.extra_blend[c - 3].source];
            if (from.planes && (*from.planes)[c].w == image_.w && (*from.planes)[c].h == image_.h) {
                need(!from.plain || c >= 3 || !image_.xyb, "JPEG XL: a frame blended on one whose colours are not made");
                under[c] = (*from.planes)[c];
            } else {
                under[c] = Plane(image_.w, image_.h);
            }
        }
        blend(under, got, Place{f.x0, f.y0, 0, 0, f.w, f.h}, f.blend, f.extra_blend, image_);
        canvas_ = std::move(under);
    }

    Bytes bytes_;
    ImageHeader image_;
    std::size_t start_ = 0, at_ = 0;
    bool done_ = false;
    Kept kept_;
    Planes canvas_;
};

// ---- What comes out ---------------------------------------------------------

float linear(float v, uint32_t transfer, float gamma, float peak) {
    const float a = std::fabs(v);
    float l;
    switch (transfer) {
    case 1: l = a < 0.081f ? a / 4.5f : std::pow((a + 0.099f) / 1.099f, 1 / 0.45f); break;
    case 8: l = a; break;
    case 16: {
        const float p = std::pow(std::min(a, 1.f), 1 / 78.84375f);
        l = std::pow(std::max(0.f, p - 0.8359375f) / (18.8515625f - 18.6875f * p), 1 / 0.1593017578125f) * 10000 / 255;
        break;
    }
    case 17: l = std::pow(a, 2.6f); break;
    case 18: {
        const float e = a <= 0.5f ? a * a / 3 : (std::exp((a - 0.55991073f) / 0.17883277f) + 0.28466892f) / 12;
        l = std::pow(e, 1.2f) * std::max(peak, 1000.f) / 255;
        break;
    }
    case 0: l = std::pow(a, 1 / gamma); break;
    default: l = srgb_decode(a); break;
    }
    return std::copysign(l, v);
}

template <class T>
void emit(const Planes& px, const ImageHeader& im, std::vector<T>& rgba, int& width, int& height) {
    const uint32_t W = im.w, H = im.h, turn = im.orientation;
    const uint32_t w = turn > 4 ? H : W, h = turn > 4 ? W : H;
    width = int(w);
    height = int(h);
    rgba.resize(std::size_t(w) * h * 4);
    const int alpha = im.alpha();
    const bool premultiplied = alpha >= 0 && im.extra[std::size_t(alpha)].premultiplied;
    const uint32_t transfer = im.xyb ? 13 : im.transfer;
    const bool bright = im.xyb ? im.peak > 255 : transfer == 16 || transfer == 18;
    const bool as_is = !std::is_same_v<T, float> && !bright && (transfer == 13 || transfer == 1 || transfer == 2);
    on_threads((std::size_t(h) + 63) / 64, [&](std::size_t band) {
        for (uint32_t y = uint32_t(band) * 64, to = std::min(h, y + 64); y < to; ++y) {
            T* d = rgba.data() + std::size_t(y) * w * 4;
            for (uint32_t x = 0; x < w; ++x, d += 4) {
                const uint32_t across = turn > 4 ? y : x, down = turn > 4 ? x : y;
                const uint32_t sx = turn == 2 || turn == 3 || turn == 7 || turn == 8 ? W - 1 - across : across;
                const uint32_t sy = turn == 3 || turn == 4 || turn == 6 || turn == 7 ? H - 1 - down : down;
                float c[4] = {px[0].row(sy)[sx], px[1].row(sy)[sx], px[2].row(sy)[sx], alpha < 0 ? 1.f : px[3 + std::size_t(alpha)].row(sy)[sx]};
                if (premultiplied && c[3] > 0) for (int i = 0; i < 3; ++i) c[i] /= c[3];
                if (!as_is) {
                    for (int i = 0; i < 3; ++i) c[i] = linear(c[i], transfer, im.gamma, im.peak);
                    if constexpr (!std::is_same_v<T, float>) {
                        const float most = std::max({c[0], c[1], c[2]});
                        // Up to three quarters as it is, and the rest bent into what is left.
                        const float k = bright && most > 0.75f ? (0.75f + 0.25f * (1 - std::exp((0.75f - most) * 4))) / most : 1;
                        for (int i = 0; i < 3; ++i) c[i] = srgb_encode(c[i] * k);
                    }
                }
                if constexpr (std::is_same_v<T, float>) {
                    std::copy_n(c, 4, d);
                } else {
                    constexpr float kMost = std::is_same_v<T, uint8_t> ? 255.f : 65535.f;
                    for (int i = 0; i < 4; ++i) d[i] = !(c[i] > 0) ? T(0) : T(std::min(c[i], 1.f) * kMost + 0.5f);
                }
            }
        }
    });
}

/// work(), with what the decoder throws made a reason.
template <class Work>
bool guarded(std::string* why, Work work) {
    try {
        work();
        return true;
    } catch (const Error& e) {
        if (why) *why = e.why;
    } catch (const std::bad_alloc&) {
        if (why) *why = "JPEG XL: not enough memory";
    }
    return false;
}

template <class Img>
bool decode_as(const uint8_t* data, std::size_t size, Img& out, std::string* why) {
    out = Img{};
    const bool ok = data && guarded(why, [&] {
        Reader r(data, size);
        need(r.next(), "JPEG XL: no frame that shows");
        emit(r.canvas(), r.image(), out.pixels, out.width, out.height);
        out.channels = 4;
    });
    if (!ok) out = Img{};
    return ok;
}

class JxlFrames final : public FrameDecoder {
public:
    JxlFrames(const uint8_t* data, std::size_t size, SharedBytes keep) : keep_(std::move(keep)), reader_(data, size) {
        const ImageHeader& im = reader_.image();
        for (const uint32_t d : reader_.durations())
            delays_.push_back(int(std::min(2e9, double(d) * 1000 * im.tick_parts / std::max(1u, im.ticks) + 0.5)));
    }
    int width() const override { return int(reader_.image().orientation > 4 ? reader_.image().h : reader_.image().w); }
    int height() const override { return int(reader_.image().orientation > 4 ? reader_.image().w : reader_.image().h); }
    int frame_count() const override { return int(delays_.size()); }
    int loop_count() const override { return reader_.image().animated ? int(std::min(reader_.image().loops, 0x7FFFFFFFu)) : 1; }
    const std::vector<int>& delays_ms() const override { return delays_; }
    int index() const override { return index_; }
    bool rewind() override {
        reader_.rewind();
        index_ = 0;
        failed_ = false;
        return true;
    }
    bool next(AnimationFrame& out, std::string* error) override {
        if (error) error->clear();
        if (failed_ || index_ >= frame_count()) return false;
        bool any = false;
        const bool ok = guarded(error, [&] {
            any = reader_.next();
            int w = 0, h = 0;
            if (any) emit(reader_.canvas(), reader_.image(), out.rgba, w, h);
        });
        if (!ok) failed_ = true;
        if (!ok || !any) return false;
        out.delay_ms = delays_[std::size_t(index_++)];
        return true;
    }

private:
    SharedBytes keep_;
    Reader reader_;
    std::vector<int> delays_;
    int index_ = 0;
    bool failed_ = false;
};

} // namespace

bool jxl_sniff(const uint8_t* d, std::size_t n) {
    return d && ((n >= 2 && d[0] == 0xFF && d[1] == 0x0A) || (n >= 12 && !std::memcmp(d, kBox, 12)));
}

bool jxl_probe(const uint8_t* d, std::size_t n, int& width, int& height, int& channels) {
    return jxl_sniff(d, n) && guarded(nullptr, [&] {
        const Bytes s = codestream(d, n);
        Bits b(s.data, s.size);
        const ImageHeader im = read_image_header(b);
        need(im.w && im.h && im.w < 1u << 30 && im.h < 1u << 30, "JPEG XL: larger than is read");
        width = int(im.orientation > 4 ? im.h : im.w);
        height = int(im.orientation > 4 ? im.w : im.h);
        channels = im.alpha() >= 0 ? 4 : im.gray ? 1 : 3;
    });
}

bool jxl_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) { return decode_as(d, n, out, why); }
bool jxl_decode_u16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) { return decode_as(d, n, out, why); }
bool jxl_decode_f32(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) { return decode_as(d, n, out, why); }

bool jxl_is_animated(const uint8_t* d, std::size_t n) {
    bool animated = false;
    return jxl_sniff(d, n) && guarded(nullptr, [&] {
        const Bytes s = codestream(d, n);
        Bits b(s.data, s.size);
        animated = read_image_header(b).animated;
    }) && animated;
}

bool jxl_colour(const uint8_t* d, std::size_t n, Colour& out, bool& wide) {
    out = Colour{};
    wide = false;
    return jxl_sniff(d, n) && guarded(nullptr, [&] {
        const Bytes s = codestream(d, n);
        Bits b(s.data, s.size);
        const ImageHeader im = read_image_header(b);
        wide = im.xyb;
        if (im.xyb) return;
        if (im.icc) out.icc = jxl_profile(im.profile);
        out.coded = !im.icc && !im.gray && im.xy != Colour{}.xy;
        out.xy = im.xy;
    });
}

std::unique_ptr<FrameDecoder> jxl_open(const uint8_t* d, std::size_t n, SharedBytes keep, std::string* why) {
    std::unique_ptr<FrameDecoder> out;
    guarded(why, [&] { out = std::make_unique<JxlFrames>(d, n, std::move(keep)); });
    return out;
}

} // namespace broimage::detail
