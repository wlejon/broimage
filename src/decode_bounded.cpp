// Bounded and animated decode (decode.h): the size of what a decode would
// produce is read from the headers and checked before anything is decoded.

#include "broimage/decode.h"
#include "broimage/codec.h"

#include "apng.h"
#include "colour_find.h"
#include "decode_gif.h"
#include "decode_webp.h"
#include "decode_ico.h"
#include "decode_jpeg.h"
#include "decode_tiff.h"
#include "decode_heif.h"
#include "decode_exr.h"
#include "decode_jxl.h"
#include "decode_psd.h"
#include "decode_simple.h"
#include "dng.h"
#include "heif_parse.h"

#include <stb_image.h>

#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

namespace broimage {

namespace {

void fail(std::string* error, const char* why, Animation& out) {
    out = Animation{};
    if (error) *error = why;
}

} // namespace

int gif_frame_count(const uint8_t* data, std::size_t size) {
    detail::GifScan s;
    if (!data || !detail::gif_scan(data, size, s)) return 0;
    return s.frames;
}

bool decode_memory_bounded(const uint8_t* data, std::size_t size, const DecodeLimits& limits,
                           Animation& out, std::string* error) {
    out = Animation{};
    if (!data || size == 0 || size > std::size_t(std::numeric_limits<int>::max())) {
        fail(error, "no data, or more than a decoder takes", out);
        return false;
    }
    auto within = [&](uint64_t w, uint64_t h, uint64_t frames) {
        if (w == 0 || h == 0 || frames == 0) {
            fail(error, "invalid image dimensions", out);
            return false;
        }
        if ((limits.max_width > 0 && w > uint64_t(limits.max_width)) ||
            (limits.max_height > 0 && h > uint64_t(limits.max_height))) {
            fail(error, "image dimensions exceed the limit", out);
            return false;
        }
        constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
        if (w > (kMaxU64 / 4) / h) {
            fail(error, "decoded size exceeds the limit", out);
            return false;
        }
        const uint64_t bytes = w * h * 4;
        if (limits.max_bytes > 0 && (bytes > limits.max_bytes || frames > limits.max_bytes / bytes)) {
            fail(error, "decoded size exceeds the limit", out);
            return false;
        }
        return true;
    };

    // Animations — a GIF, a WebP, or a registered format with frames —
    // a frame at a time: the frame count from the headers is the bound, and
    // the decoder holds one canvas, not every frame.
    const Codec* reg = find_registered_codec(data, size);
    std::unique_ptr<FrameDecoder> frames;
    std::string why;
    if (reg && reg->open_frames)
        frames = reg->open_frames(std::make_shared<const std::vector<uint8_t>>(data, data + size), &why);
    else if (detail::is_gif(data, size))
        frames = detail::gif_open(data, size, nullptr, &why);
    else if (detail::webp_is_animated(data, size))
        frames = detail::webp_open(data, size, nullptr, &why);
    else if (detail::jxl_is_animated(data, size))
        frames = detail::jxl_open(data, size, nullptr, &why);
    else if (detail::apng_is_animated(data, size))
        frames = detail::apng_open(data, size, nullptr, &why);  // where it cannot, the PNG's own picture follows below
    if (!(reg && reg->open_frames)) frames = detail::in_srgb(std::move(frames), data, size);
    if (frames) {
        const int count = frames->frame_count();
        if (count <= 0) {
            fail(error, "an animation without frames", out);
            return false;
        }
        if (!within(uint64_t(frames->width()), uint64_t(frames->height()), uint64_t(count))) return false;
        out.width = frames->width();
        out.height = frames->height();
        out.frames.reserve(std::size_t(count));
        AnimationFrame f;
        while (int(out.frames.size()) < count && frames->next(f, &why)) out.frames.push_back(std::move(f));
        if (out.frames.empty()) {
            fail(error, why.empty() ? "the animation decoded no frame" : why.c_str(), out);
            return false;
        }
        return true;
    }
    if (detail::is_gif(data, size) || detail::webp_is_animated(data, size) || detail::jxl_is_animated(data, size) ||
        (reg && reg->open_frames)) {
        fail(error, why.empty() ? "the animation could not be read" : why.c_str(), out);
        return false;
    }

    if (reg && reg->probe) {
        int w = 0, h = 0, c = 0;
        if (reg->probe(data, size, w, h, c) && w > 0 && h > 0) {
            if (!within(uint64_t(w), uint64_t(h), 1)) return false;
            Image img;
            if (reg->decode(data, size, img, &why) && img.width == w && img.height == h) {
                out.width = w;
                out.height = h;
                out.frames.resize(1);
                out.frames[0].rgba = std::move(img.pixels);
                return true;
            }
        }
    }

    if (detail::is_webp(data, size)) {
        int w = 0, h = 0, c = 0;
        if (!detail::webp_probe(data, size, w, h, c)) {
            fail(error, "the WebP's size could not be read", out);
            return false;
        }
        if (!within(uint64_t(w), uint64_t(h), 1)) return false;
        Image img;
        if (!detail::webp_decode(data, size, img, &why)) {
            fail(error, why.c_str(), out);
            return false;
        }
        detail::to_space(data, size, ColorSpace::Srgb, img);
        out.width = img.width;
        out.height = img.height;
        out.frames.resize(1);
        out.frames[0].rgba = std::move(img.pixels);
        return true;
    }

    if (detail::heif_sniff(data, size)) {
        int w = 0, h = 0, c = 0;
        if (!detail::heif_probe(data, size, w, h, c)) {
            fail(error, "HEIF: the image's size could not be read", out);
            return false;
        }
        if (!within(uint64_t(w), uint64_t(h), 1)) return false;
        Image img;
        if (!detail::heif_decode(data, size, img, &why)) {
            fail(error, why.c_str(), out);
            return false;
        }
        if (img.width <= 0 || img.height <= 0 || !within(uint64_t(img.width), uint64_t(img.height), 1))
            return false;
        detail::to_space(data, size, ColorSpace::Srgb, img);
        out.width = img.width;
        out.height = img.height;
        out.frames.resize(1);
        out.frames[0].rgba = std::move(img.pixels);
        return true;
    }

    // Those whose probe tells the size a decode gives.
    struct Sized {
        bool (*sniff)(const uint8_t*, std::size_t);
        bool (*probe)(const uint8_t*, std::size_t, int&, int&, int&);
        bool (*decode)(const uint8_t*, std::size_t, Image&, std::string*);
    };
    static constexpr Sized kSized[] = {
        {detail::dng_sniff, detail::dng_probe, detail::dng_decode},
        {detail::jxl_sniff, detail::jxl_probe, detail::jxl_decode}, {detail::exr_sniff, detail::exr_probe, detail::exr_decode},
        {detail::psd_sniff, detail::psd_probe, detail::psd_decode}, {detail::pnm_sniff, detail::pnm_probe, detail::pnm_decode},
        {detail::qoi_sniff, detail::qoi_probe, detail::qoi_decode}, {detail::dds_sniff, detail::dds_probe, detail::dds_decode}};
    for (const Sized& s : kSized) {
        if (!s.sniff(data, size)) continue;
        int w = 0, h = 0, c = 0;
        if (!s.probe(data, size, w, h, c)) {
            fail(error, "the image's size could not be read", out);
            return false;
        }
        if (!within(uint64_t(w), uint64_t(h), 1)) return false;
        Image img;
        if (!s.decode(data, size, img, &why)) {
            fail(error, why.empty() ? "decode failed" : why.c_str(), out);
            return false;
        }
        detail::to_space(data, size, ColorSpace::Srgb, img);
        out.width = img.width;
        out.height = img.height;
        out.frames.resize(1);
        out.frames[0].rgba = std::move(img.pixels);
        return true;
    }

    if (detail::is_tiff(data, size)) {
        detail::TiffLayout l;
        if (!detail::tiff_layout(data, size, l, &why)) {
            fail(error, why.c_str(), out);
            return false;
        }
        if (!within(l.width, l.height, 1)) return false;
        Image img;
        if (!detail::tiff_decode(data, size, l, img.pixels, &why)) {
            fail(error, why.c_str(), out);
            return false;
        }
        out.width = img.width = int(l.width);
        out.height = img.height = int(l.height);
        img.channels = 4;
        detail::to_space(data, size, ColorSpace::Srgb, img);
        out.frames.resize(1);
        out.frames[0].rgba = std::move(img.pixels);
        return true;
    }

    if (int jw = 0, jh = 0, jc = 0; detail::jpeg_probe(data, size, jw, jh, jc)) {
        if (!within(uint64_t(jw), uint64_t(jh), 1)) return false;
        Image img;
        std::string why;
        if (detail::jpeg_in_space(data, size, 8, ColorSpace::Srgb, img, &why)) {
            out.width = img.width;
            out.height = img.height;
            out.frames.resize(1);
            out.frames[0].rgba = std::move(img.pixels);
            return true;
        }
        fail(error, why.c_str(), out);
        return false;
    }

    if (int iw = 0, ih = 0; detail::ico_probe(data, size, iw, ih)) {
        if (!within(uint64_t(iw), uint64_t(ih), 1)) return false;
        out.frames.resize(1);
        if (!detail::ico_decode(data, size, iw, ih, out.frames[0].rgba)) {
            fail(error, "ICO image could not be decoded", out);
            return false;
        }
        out.width = iw;
        out.height = ih;
        return true;
    }

    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(data, int(size), &w, &h, &c) || w <= 0 || h <= 0) {
        fail(error, stbi_failure_reason() ? stbi_failure_reason() : "unrecognized image", out);
        return false;
    }
    if (!within(uint64_t(w), uint64_t(h), 1)) return false;
    const std::size_t frame_bytes = std::size_t(w) * std::size_t(h) * 4;
    int dw = 0, dh = 0, dc = 0;
    stbi_uc* px = stbi_load_from_memory(data, int(size), &dw, &dh, &dc, 4);
    if (!px || dw != w || dh != h) {
        if (px) stbi_image_free(px);
        fail(error, stbi_failure_reason() ? stbi_failure_reason() : "decode failed", out);
        return false;
    }
    Image img;
    out.width = img.width = w;
    out.height = img.height = h;
    img.channels = 4;
    img.pixels.assign(px, px + frame_bytes);
    stbi_image_free(px);
    detail::to_space(data, size, ColorSpace::Srgb, img);
    out.frames.resize(1);
    out.frames[0].rgba = std::move(img.pixels);
    return true;
}

} // namespace broimage
