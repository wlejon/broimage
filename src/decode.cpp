#include "broimage/decode.h"

#include "broimage/buffer.h"

#include <stb_image.h>

#include "decode_cr3.h"
#include "decode_ico.h"
#include "decode_jpeg.h"
#include "decode_tiff.h"
#include "decode_gif.h"
#include "decode_webp.h"
#include "decode_heif.h"
#include "decode_exr.h"
#include "decode_jxl.h"
#include "decode_psd.h"
#include "decode_simple.h"
#include "dng.h"
#include "heif_parse.h"
#include "colour_find.h"
#include "gain_map.h"

#include "broimage/codec.h"
#include "file_bytes.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace broimage {

namespace {

// ---- broimage's own decoders ------------------------------------------------
//
// Formats stb_image has no reader for, tried before it. Each is recognised
// by its signature; one that recognises the bytes but cannot decode them
// still lets stb try, and its reason is the one reported if stb fails too.
// A new format is a row in kOwn.

struct OwnDecoder {
    bool (*sniff)(const uint8_t*, std::size_t);
    bool (*probe)(const uint8_t*, std::size_t, int& w, int& h, int& channels);
    bool (*decode8)(const uint8_t*, std::size_t, Image& out, std::string* why);
    bool (*decode16)(const uint8_t*, std::size_t, ImageU16& out, std::string* why);  // may be null
    bool (*decode32f)(const uint8_t*, std::size_t, ImageF32& out, std::string* why); // may be null
};

bool ico_probe(const uint8_t* d, std::size_t n, int& w, int& h, int& c) {
    c = 4;
    return detail::ico_probe(d, n, w, h);
}

bool ico_decode(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;
    if (!detail::ico_decode(d, n, w, h, rgba)) {
        if (why) *why = "ICO image could not be decoded";
        return false;
    }
    out.width = w;
    out.height = h;
    out.channels = 4;
    out.pixels = std::move(rgba);
    return true;
}

bool tiff_probe(const uint8_t* d, std::size_t n, int& w, int& h, int& c) {
    detail::TiffLayout l;
    if (!detail::tiff_layout(d, n, l)) return false;
    w = int(l.width);
    h = int(l.height);
    c = l.channels();
    return true;
}

template <class Img>
bool tiff_decode_into(const uint8_t* d, std::size_t n, Img& out, std::string* why) {
    detail::TiffLayout l;
    if (!detail::tiff_layout(d, n, l, why) || !detail::tiff_decode(d, n, l, out.pixels, why)) return false;
    out.width = int(l.width);
    out.height = int(l.height);
    out.channels = 4;
    return true;
}

bool tiff_decode8(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    return tiff_decode_into(d, n, out, why);
}

bool tiff_decode16(const uint8_t* d, std::size_t n, ImageU16& out, std::string* why) {
    return tiff_decode_into(d, n, out, why);
}

bool tiff_decode32f(const uint8_t* d, std::size_t n, ImageF32& out, std::string* why) {
    return tiff_decode_into(d, n, out, why);
}

bool gif_probe(const uint8_t* d, std::size_t n, int& w, int& h, int& c) {
    detail::GifScan s;
    if (!detail::gif_scan(d, n, s) || s.width <= 0 || s.height <= 0) return false;
    w = s.width;
    h = s.height;
    c = 4;
    return true;
}

// The first frame, composed as the frame decoder composes every frame.
bool gif_decode8(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    std::unique_ptr<FrameDecoder> dec = detail::gif_open(d, n, nullptr, why);
    AnimationFrame f;
    if (!dec || !dec->next(f, why)) return false;
    out.width = dec->width();
    out.height = dec->height();
    out.channels = 4;
    out.pixels = std::move(f.rgba);
    return true;
}

bool heif_decode8(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    return detail::heif_decode(d, n, out, why);
}

bool jpeg_sniff(const uint8_t* d, std::size_t n) { return detail::is_jpeg(d, n); }

bool jpeg_probe(const uint8_t* d, std::size_t n, int& w, int& h, int& c) {
    if (!detail::jpeg_probe(d, n, w, h, c)) return false;
    c = c == 1 ? 1 : 3;
    return true;
}

bool jpeg_decode8(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    return detail::jpeg_decode(d, n, 8, out, why);
}

// A Canon CR3 is its embedded full-size JPEG (the preview without one): the
// RAW data is not decoded. The orientation is CMT1's, read_exif's.
detail::Cr3Span cr3_jpeg(const uint8_t* d, std::size_t n) {
    detail::Cr3Parts p;
    if (!detail::cr3_parts(d, n, p)) return {};
    return p.full ? p.full : p.preview ? p.preview : p.thumbnail;
}

bool cr3_probe(const uint8_t* d, std::size_t n, int& w, int& h, int& c) {
    detail::Cr3Parts p;
    if (!detail::cr3_parts(d, n, p)) return false;
    if (p.full) return jpeg_probe(p.full.data, p.full.size, w, h, c);
    if (p.full_width > 0 && p.full_height > 0) {  // only the head of the file
        w = p.full_width;
        h = p.full_height;
        c = 3;
        return true;
    }
    const detail::Cr3Span s = cr3_jpeg(d, n);
    return s && jpeg_probe(s.data, s.size, w, h, c);
}

bool cr3_decode8(const uint8_t* d, std::size_t n, Image& out, std::string* why) {
    const detail::Cr3Span s = cr3_jpeg(d, n);
    if (!s) {
        if (why) *why = "CR3 without an embedded JPEG (RAW decoding is not supported)";
        return false;
    }
    return decode_memory(s.data, s.size, out, why);
}

const OwnDecoder kOwn[] = {
    {jpeg_sniff, jpeg_probe, jpeg_decode8, nullptr, nullptr},
    {detail::cr3_sniff, cr3_probe, cr3_decode8, nullptr, nullptr},
    {detail::heif_sniff, detail::heif_probe, heif_decode8, nullptr, nullptr},
    {detail::is_ico, ico_probe, ico_decode, nullptr, nullptr},
    {detail::dng_sniff, detail::dng_probe, detail::dng_decode, detail::dng_decode_u16, detail::dng_decode_f32},
    {detail::is_tiff, tiff_probe, tiff_decode8, tiff_decode16, tiff_decode32f},
    {detail::is_gif, gif_probe, gif_decode8, nullptr, nullptr},
    {detail::is_webp, detail::webp_probe, detail::webp_decode, nullptr, nullptr},
    {detail::jxl_sniff, detail::jxl_probe, detail::jxl_decode, detail::jxl_decode_u16, detail::jxl_decode_f32},
    {detail::exr_sniff, detail::exr_probe, detail::exr_decode, detail::exr_decode_u16, detail::exr_decode_f32},
    {detail::psd_sniff, detail::psd_probe, detail::psd_decode, detail::psd_decode_u16, detail::psd_decode_f32},
    {detail::pnm_sniff, detail::pnm_probe, detail::pnm_decode, detail::pnm_decode_u16, detail::pnm_decode_f32},
    {detail::qoi_sniff, detail::qoi_probe, detail::qoi_decode, nullptr, nullptr},
    {detail::dds_sniff, detail::dds_probe, detail::dds_decode, nullptr, detail::dds_decode_f32},
};

const OwnDecoder* own_decoder(const uint8_t* data, std::size_t size) {
    if (!data) return nullptr;
    for (const OwnDecoder& d : kOwn)
        if (d.sniff(data, size)) return &d;
    return nullptr;
}

bool fits_int(std::size_t size) { return size <= std::size_t(std::numeric_limits<int>::max()); }

template <class Img>
bool fail_decode(Img& out, std::string* error, const std::string& own_why, const char* stb_default) {
    if (error) {
        const char* r = stbi_failure_reason();
        *error = !own_why.empty() ? own_why : (r ? r : stb_default);
    }
    out = Img{};
    if constexpr (std::is_same_v<Img, Image>) out.channels = 0;
    return false;
}

bool decode_raw(const uint8_t* data, std::size_t size, Image& out, std::string* error);
bool decode_raw(const uint8_t* data, std::size_t size, ImageU16& out, std::string* error);

void mirror_h_inplace(Image& img) {
    const int w = img.width, h = img.height, c = img.channels;
    for (int y = 0; y < h; ++y) {
        uint8_t* row = img.pixels.data() + std::size_t(y) * w * c;
        for (int x = 0; x < w / 2; ++x) {
            uint8_t* a = row + std::size_t(x) * c;
            uint8_t* b = row + std::size_t(w - 1 - x) * c;
            for (int k = 0; k < c; ++k) std::swap(a[k], b[k]);
        }
    }
}

void mirror_v_inplace(Image& img) {
    const int w = img.width, h = img.height, c = img.channels;
    const std::size_t row_bytes = std::size_t(w) * c;
    std::vector<uint8_t> tmp(row_bytes);
    for (int y = 0; y < h / 2; ++y) {
        uint8_t* a = img.pixels.data() + std::size_t(y) * row_bytes;
        uint8_t* b = img.pixels.data() + std::size_t(h - 1 - y) * row_bytes;
        std::memcpy(tmp.data(), a, row_bytes);
        std::memcpy(a, b, row_bytes);
        std::memcpy(b, tmp.data(), row_bytes);
    }
}

// Build a new buffer by mapping each dst (x, y) to a src coordinate.
template <typename Map>
void remap_into(Image& img, int new_w, int new_h, Map map) {
    const int c = img.channels;
    std::vector<uint8_t> out(std::size_t(new_w) * new_h * c);
    for (int y = 0; y < new_h; ++y) {
        for (int x = 0; x < new_w; ++x) {
            int sx, sy;
            map(x, y, sx, sy);
            const uint8_t* sp = img.pixels.data() +
                                (std::size_t(sy) * img.width + sx) * c;
            uint8_t* dp = out.data() + (std::size_t(y) * new_w + x) * c;
            for (int k = 0; k < c; ++k) dp[k] = sp[k];
        }
    }
    img.width = new_w;
    img.height = new_h;
    img.pixels = std::move(out);
}

} // namespace

void apply_exif_orientation(Image& img, ExifOrientation orient) {
    if (img.empty() || orient == ExifOrientation::Normal) return;
    const int W = img.width, H = img.height;
    switch (orient) {
        case ExifOrientation::Normal: return;
        case ExifOrientation::FlipH:     mirror_h_inplace(img); return;
        case ExifOrientation::Rotate180:
            mirror_h_inplace(img); mirror_v_inplace(img); return;
        case ExifOrientation::FlipV:     mirror_v_inplace(img); return;
        case ExifOrientation::Transpose:
            remap_into(img, H, W, [](int x, int y, int& sx, int& sy) {
                sx = y; sy = x;
            });
            return;
        case ExifOrientation::Rotate90CW:
            remap_into(img, H, W, [H](int x, int y, int& sx, int& sy) {
                sx = y; sy = H - 1 - x;
            });
            return;
        case ExifOrientation::Transverse:
            remap_into(img, H, W, [H, W](int x, int y, int& sx, int& sy) {
                sx = W - 1 - y; sy = H - 1 - x;
            });
            return;
        case ExifOrientation::Rotate90CCW:
            remap_into(img, H, W, [W](int x, int y, int& sx, int& sy) {
                sx = W - 1 - y; sy = x;
            });
            return;
    }
}

bool decode_file(const std::string& path, Image& out, std::string* error) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bytes(path, bytes)) {
        if (error) *error = "can't fopen";
        out = Image{};
        out.channels = 0;
        return false;
    }
    return decode_memory(bytes.data(), bytes.size(), out, error);
}

bool decode_memory(const uint8_t* data, std::size_t size, Image& out, std::string* error) {
    return decode_memory(data, size, ColorSpace::Srgb, out, error);
}

bool decode_memory(const uint8_t* data, std::size_t size, ColorSpace space, Image& out, std::string* error) {
    if (jpeg_sniff(data, size) && !find_registered_codec(data, size) && detail::jpeg_in_space(data, size, 8, space, out, nullptr)) return true;
    if (!decode_raw(data, size, out, error)) return false;
    detail::to_space(data, size, space, out);
    return true;
}

namespace {

/// In the file's own colours.
bool decode_raw(const uint8_t* data, std::size_t size, Image& out, std::string* error) {
    std::string own_why;
    if (const Codec* reg = find_registered_codec(data, size)) {
        if (reg->decode(data, size, out, &own_why) && !out.pixels.empty()) {
            out.channels = 4;
            return true;
        }
        out = Image{};
    }
    if (const OwnDecoder* own = own_decoder(data, size)) {
        std::string why;
        if (own->decode8(data, size, out, &why)) return true;
        if (own_why.empty()) own_why = why;
    }
    if (!data || !fits_int(size)) return fail_decode(out, error, own_why, "no data");
    int w = 0, h = 0, channels = 0;
    unsigned char* pixels = stbi_load_from_memory(data, static_cast<int>(size),
                                                  &w, &h, &channels, 4);
    if (!pixels) return fail_decode(out, error, own_why, "stbi_load_from_memory failed");
    out.width = w;
    out.height = h;
    out.channels = 4;
    out.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * h * 4);
    stbi_image_free(pixels);
    return true;
}

} // namespace

bool probe_dimensions_memory(const uint8_t* data, std::size_t size,
                             int* width, int* height, int* channels) {
    int w = 0, h = 0, c = 0;
    bool ok = false;
    if (const Codec* reg = find_registered_codec(data, size); reg && reg->probe)
        ok = reg->probe(data, size, w, h, c);
    if (!ok)
        if (const OwnDecoder* own = own_decoder(data, size)) ok = own->probe(data, size, w, h, c);
    if (!ok && (!data || !fits_int(size) || !stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &c)))
        return false;
    if (width)    *width    = w;
    if (height)   *height   = h;
    if (channels) *channels = c;
    return true;
}

// ---- 16-bit / HDR decode ---------------------------------------------------

bool decode_file_u16(const std::string& path, ImageU16& out, std::string* error) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bytes(path, bytes)) {
        if (error) *error = "can't fopen";
        out = {};
        return false;
    }
    return decode_memory_u16(bytes.data(), bytes.size(), out, error);
}

bool decode_memory_u16(const uint8_t* data, std::size_t size, ImageU16& out, std::string* error) {
    return decode_memory_u16(data, size, ColorSpace::Srgb, out, error);
}

bool decode_memory_u16(const uint8_t* data, std::size_t size, ColorSpace space, ImageU16& out, std::string* error) {
    if (!decode_raw(data, size, out, error)) return false;
    detail::to_space(data, size, space, out);
    return true;
}

namespace {

bool decode_raw(const uint8_t* data, std::size_t size, ImageU16& out, std::string* error) {
    std::string own_why;
    if (const OwnDecoder* own = own_decoder(data, size); own && own->decode16) {
        if (own->decode16(data, size, out, &own_why)) return true;
    }
    if (!data || !fits_int(size)) return fail_decode(out, error, own_why, "no data");
    int w = 0, h = 0, channels = 0;
    stbi_us* pixels = stbi_load_16_from_memory(data, static_cast<int>(size),
                                               &w, &h, &channels, 4);
    if (!pixels) return fail_decode(out, error, own_why, "stbi_load_16_from_memory failed");
    out.width = w; out.height = h; out.channels = 4;
    out.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * h * 4);
    stbi_image_free(pixels);
    return true;
}

/// Numbers under a curve, and so not a file of floats, as linear light in the space.
bool light_of(const uint8_t* data, std::size_t size, const detail::Colour& from, ColorSpace space, ImageF32& out) {
    detail::ColourTransform t;
    if ((!t.make(from, space) || t.inputs() == 4) && !t.make(detail::Colour{}, space)) return false;
    const auto give = [&](const auto& img) {
        out.width = img.width;
        out.height = img.height;
        out.channels = 4;
        out.pixels.resize(img.pixels.size());
        t.run(img.pixels.data(), out.pixels.data(), std::size_t(img.width), std::size_t(img.height));
        return true;
    };
    const OwnDecoder* own = own_decoder(data, size);
    ImageU16 deep;
    if ((!own || own->decode16) && decode_raw(data, size, deep, nullptr)) return give(deep);
    Image plain;
    return decode_raw(data, size, plain, nullptr) && plain.channels == 4 && give(plain);
}

} // namespace

bool decode_file_f32(const std::string& path, ImageF32& out, std::string* error) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bytes(path, bytes)) {
        if (error) *error = "can't fopen";
        out = {};
        return false;
    }
    return decode_memory_f32(bytes.data(), bytes.size(), out, error);
}

bool decode_memory_f32(const uint8_t* data, std::size_t size, ImageF32& out, std::string* error) {
    return decode_memory_f32(data, size, ColorSpace::Srgb, out, error);
}

namespace {
bool decode_light(const uint8_t* data, std::size_t size, ColorSpace space, ImageF32& out, std::string* error);
}

bool decode_memory_f32(const uint8_t* data, std::size_t size, ColorSpace space, ImageF32& out, std::string* error) {
    if (detail::GainMap map; !find_registered_codec(data, size) && detail::find_gain_map(data, size, map)) {
        // In the picture's own primaries, where the map was made.
        const detail::Colour from = detail::find_colour(data, size);
        detail::ColourTransform t;
        ColorSpace own = ColorSpace::Srgb;
        if (from.coded && from.xy[0] == 0.708) own = ColorSpace::Rec2020;
        else if (!from.plain() && t.make(from, ColorSpace::DisplayP3) && t.same()) own = ColorSpace::DisplayP3;
        if (decode_light(data, size, own, out, nullptr)) {
            detail::apply_gain_map(map, out);
            detail::Colour in;
            in.coded = in.primaries(own == ColorSpace::Srgb ? 1 : own == ColorSpace::DisplayP3 ? 12 : 9);
            if (own != space && t.make(in, space)) t.linear(out.pixels.data(), std::size_t(out.width), std::size_t(out.height));
            return true;
        }
    }
    return decode_light(data, size, space, out, error);
}

namespace {

bool decode_light(const uint8_t* data, std::size_t size, ColorSpace space, ImageF32& out, std::string* error) {
    std::string own_why;
    const detail::Colour from = detail::find_colour(data, size);
    const OwnDecoder* own = own_decoder(data, size);
    // Linear light already, in the file's primaries.
    const auto moved = [&] {
        detail::ColourTransform t;
        if ((!from.plain() || space != ColorSpace::Srgb) && (t.make(from, space) || t.make(detail::Colour{}, space)) && !t.same())
            t.linear(out.pixels.data(), std::size_t(out.width), std::size_t(out.height));
        return true;
    };
    if (own && own->decode32f) {
        const bool tiff = own->sniff == detail::is_tiff;
        const bool deep_psd = own->sniff == detail::psd_sniff && size > 23 && data[23] == 32;
        if (!tiff && !deep_psd && !from.icc.empty() && light_of(data, size, from, space, out)) return true;
        if (own->decode32f(data, size, out, &own_why)) return tiff || moved();
    } else if (data && fits_int(size) && !stbi_is_hdr_from_memory(data, int(size)) && light_of(data, size, from, space, out)) {
        return true;
    }
    if (!data || !fits_int(size)) return fail_decode(out, error, own_why, "no data");
    int w = 0, h = 0, channels = 0;
    float* pixels = stbi_loadf_from_memory(data, static_cast<int>(size),
                                           &w, &h, &channels, 4);
    if (!pixels) return fail_decode(out, error, own_why, "stbi_loadf_from_memory failed");
    out.width = w; out.height = h; out.channels = 4;
    out.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * h * 4);
    stbi_image_free(pixels);
    return moved();
}

} // namespace

bool decode_file_oriented(const std::string& path, Image& out,
                          std::string* error) {
    std::vector<uint8_t> bytes;
    if (!detail::read_file_bytes(path, bytes)) {
        if (error) *error = "can't fopen";
        out = Image{};
        out.channels = 0;
        return false;
    }
    return decode_memory_oriented(bytes.data(), bytes.size(), out, error);
}

bool decode_memory_oriented(const uint8_t* data, std::size_t size, Image& out,
                            std::string* error) {
    const ExifOrientation orient = read_exif_orientation(data, size);
    if (!decode_memory(data, size, out, error)) return false;
    apply_exif_orientation(out, orient);
    return true;
}

} // namespace broimage
