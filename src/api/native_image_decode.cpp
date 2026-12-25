// Decode / probe / EXIF entry points: decodeU16, decodeF32, decodeOriented,
// probeDimensions, readExifOrientation and applyExifOrientation, the decode
// paths beyond the plain 8-bit one brokit supplies.
//
// Every filename argument goes through readPath first (the host's resolver,
// then its access gate), as encodePngFile goes through writePath, so a
// relative path means what it means to the host's app rather than to the
// process CWD.

#include "host_image_internal.h"

#include <broimage/decode.h>
#include <broimage/exif.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace broimage::api {

namespace {

bool bytesArg(Value v, const uint8_t*& data, size_t& size) {
    ev::TypedArrayInfo info = ev::typedArrayInfo(v);
    if (!info.data) return false;
    data = info.data;
    size = info.byteLength;
    return true;
}

// { width, height, channels, pixels } — the shape every decode entry point
// returned before the transition.
Value decodeResult(int w, int h, int channels, ElementKind kind,
                   const void* data, size_t bytes, size_t elementCount) {
    ObjectBuilder obj;
    obj.set("width", static_cast<double>(w));
    obj.set("height", static_cast<double>(h));
    obj.set("channels", static_cast<double>(channels));
    ev::Persistent px(typedArrayFrom(kind, data, bytes,
                                     static_cast<uint32_t>(elementCount)));
    obj.set("pixels", px.get());
    return obj.build();
}

// decodeU16(pathOrBytes) -> { width, height, channels, pixels: Uint16Array }
// or null. 16-bit PNG depth maps keep their precision here.
Value imageDecodeU16(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeU16(pathOrBytes)");
    broimage::ImageU16 out;
    std::string err;
    bool ok = false;
    if (ev::isString(args[0])) {
        ok = broimage::decode_file_u16(readPath(ev::toUtf8(args[0])), out, &err);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("decodeU16: expected path string or bytes");
        }
        ok = broimage::decode_memory_u16(p, n, out, &err);
    }
    if (!ok) return ev::null();
    return decodeResult(out.width, out.height, out.channels, ev::elements::Uint16,
                        out.pixels.data(), out.pixels.size() * sizeof(uint16_t),
                        out.pixels.size());
}

// decodeF32(pathOrBytes) -> { width, height, channels, pixels: Float32Array }
// or null. The HDR / Radiance path.
Value imageDecodeF32(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeF32(pathOrBytes)");
    broimage::ImageF32 out;
    std::string err;
    bool ok = false;
    if (ev::isString(args[0])) {
        ok = broimage::decode_file_f32(readPath(ev::toUtf8(args[0])), out, &err);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("decodeF32: expected path string or bytes");
        }
        ok = broimage::decode_memory_f32(p, n, out, &err);
    }
    if (!ok) return ev::null();
    return decodeResult(out.width, out.height, out.channels, ev::elements::Float32,
                        out.pixels.data(), out.pixels.size() * sizeof(float),
                        out.pixels.size());
}

// decodeOriented(pathOrBytes) -> { width, height, channels, pixels: Uint8Array }
// RGBA8 with the EXIF orientation already applied, so phone JPEGs load upright.
Value imageDecodeOriented(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeOriented(pathOrBytes)");
    broimage::Image out;
    std::string err;
    if (ev::isString(args[0])) {
        broimage::decode_file_oriented(readPath(ev::toUtf8(args[0])), out, &err);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("decodeOriented: expected path string or bytes");
        }
        broimage::decode_memory_oriented(p, n, out, &err);
    }
    // A failure is an empty image (0 x 0) carrying `error`: why it did not
    // decode (an AVIF without an AV1 decoder, a HEIC without the OS codec).
    Value r = decodeResult(out.width, out.height, out.channels, ev::elements::Uint8,
                           out.pixels.data(), out.pixels.size(), out.pixels.size());
    if (out.pixels.empty()) {
        ObjectBuilder ob(r);
        ob.set("error", err.empty() ? std::string("the image could not be decoded") : err);
        return ob.build();
    }
    return r;
}

const char* scaledPathName(broimage::ScaledDecodePath p) {
    switch (p) {
        case broimage::ScaledDecodePath::Full: return "full";
        case broimage::ScaledDecodePath::Dct: return "dct";
        case broimage::ScaledDecodePath::ExifThumbnail: return "exif-thumbnail";
        case broimage::ScaledDecodePath::HeifThumbnail: return "heif-thumbnail";
        case broimage::ScaledDecodePath::RawPreview: return "raw-preview";
    }
    return "full";
}

// decodeScaled(pathOrBytes, { width, height, fit: 'contain' | 'cover',
// embedded: true }) -> { width, height, channels, pixels, path, dctScale,
// sourceWidth, sourceHeight, decodedWidth, decodedHeight }: upright RGBA8 the
// size of the box (never larger than the image), decoded at what that size
// needs (decode.h's decode_memory_scaled). A failure is an empty image with
// `error`, as decodeOriented's.
Value imageDecodeScaled(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeScaled(pathOrBytes, { width, height, fit, embedded })");
    broimage::ScaledDecodeOptions o;
    if (args.size() > 1 && ev::isObject(args[1])) {
        int32_t w = 0, h = 0;
        std::string fit;
        if (!getPropI32(args[1], "width", &w, 0) || !getPropI32(args[1], "height", &h, 0) ||
            !getPropStr(args[1], "fit", &fit, "contain"))
            return ev::undefined();
        if (fit != "contain" && fit != "cover") return ev::throwTypeError("decodeScaled: fit must be 'contain' or 'cover'");
        o.width = std::max(0, w);
        o.height = std::max(0, h);
        o.fit = fit == "cover" ? broimage::ScaleFit::Cover : broimage::ScaleFit::Contain;
        const Value emb = ev::getProperty(args[1], "embedded");
        if (!ev::isUndefined(emb) && !ev::isNull(emb)) o.embedded_thumbnail = ev::toBool(emb);
    }
    broimage::Image out;
    broimage::ScaledDecodeInfo info;
    std::string err;
    if (ev::isString(args[0])) {
        broimage::decode_file_scaled(readPath(ev::toUtf8(args[0])), o, out, &err, &info);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) return ev::throwTypeError("decodeScaled: expected path string or bytes");
        broimage::decode_memory_scaled(p, n, o, out, &err, &info);
    }
    Value r = decodeResult(out.width, out.height, out.channels, ev::elements::Uint8,
                           out.pixels.data(), out.pixels.size(), out.pixels.size());
    ObjectBuilder ob(r);
    if (out.pixels.empty()) {
        ob.set("error", err.empty() ? std::string("the image could not be decoded") : err);
        return ob.build();
    }
    ob.set("path", std::string(scaledPathName(info.path)));
    ob.set("dctScale", static_cast<double>(info.dct_scale));
    ob.set("sourceWidth", static_cast<double>(info.source_width));
    ob.set("sourceHeight", static_cast<double>(info.source_height));
    ob.set("decodedWidth", static_cast<double>(info.decoded_width));
    ob.set("decodedHeight", static_cast<double>(info.decoded_height));
    return ob.build();
}

// decodeExifThumbnail(pathOrBytes) -> { width, height, channels, pixels } or
// null: the camera's own small thumbnail (a JPEG's EXIF one, a CR3's THMB),
// upright and cropped of its bars. A path reads only the file's head.
Value imageDecodeExifThumbnail(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeExifThumbnail(pathOrBytes)");
    broimage::Image out;
    bool ok = false;
    if (ev::isString(args[0])) {
        ok = broimage::decode_file_exif_thumbnail(readPath(ev::toUtf8(args[0])), out);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) return ev::throwTypeError("decodeExifThumbnail: expected path string or bytes");
        ok = broimage::decode_exif_thumbnail(p, n, out);
    }
    if (!ok) return ev::null();
    return decodeResult(out.width, out.height, out.channels, ev::elements::Uint8,
                        out.pixels.data(), out.pixels.size(), out.pixels.size());
}

// probeDimensions(bytes) -> { width, height, channels } or null — reads the
// header only, without decoding any pixels.
Value imageProbeDimensions(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("probeDimensions(bytes)");
    const uint8_t* p = nullptr;
    size_t n = 0;
    if (!bytesArg(args[0], p, n)) {
        return ev::throwTypeError("probeDimensions: expected bytes");
    }
    int w = 0, h = 0, c = 0;
    if (!broimage::probe_dimensions_memory(p, n, &w, &h, &c)) return ev::null();
    ObjectBuilder obj;
    obj.set("width", static_cast<double>(w));
    obj.set("height", static_cast<double>(h));
    obj.set("channels", static_cast<double>(c));
    return obj.build();
}

// readExifOrientation(pathOrBytes) -> the raw EXIF orientation code (1..8;
// 1 = upright, 0 = none found).
Value imageReadExifOrientation(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("readExifOrientation(pathOrBytes)");
    broimage::ExifOrientation o{};
    if (ev::isString(args[0])) {
        o = broimage::read_exif_orientation_file(readPath(ev::toUtf8(args[0])));
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("readExifOrientation: expected path string or bytes");
        }
        o = broimage::read_exif_orientation(p, n);
    }
    return ev::fromDouble(static_cast<double>(static_cast<int>(o)));
}

// readExif(pathOrBytes) -> { make, model, lensMake, lensModel, exposureTime,
// exposureTimeText, fNumber, iso, focalLength, focalLength35mm, dateTaken,
// offsetTime, subSecTime, latitude, longitude, altitude, orientation } with only the
// fields the file carries, or null when it has no EXIF block. JPEG, TIFF,
// WebP, PNG, HEIF and Canon CR3.
Value imageReadExif(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("readExif(pathOrBytes)");
    broimage::ExifInfo e;
    bool ok = false;
    if (ev::isString(args[0])) {
        ok = broimage::read_exif_file(readPath(ev::toUtf8(args[0])), e);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("readExif: expected path string or bytes");
        }
        ok = broimage::read_exif(p, n, e);
    }
    if (!ok) return ev::null();
    ObjectBuilder obj;
    auto str = [&](const char* key, const std::string& v) {
        if (!v.empty()) obj.set(key, v);
    };
    auto num = [&](const char* key, const auto& v) {
        if (v) obj.set(key, static_cast<double>(*v));
    };
    str("make", e.make);
    str("model", e.model);
    str("lensMake", e.lens_make);
    str("lensModel", e.lens_model);
    num("exposureTime", e.exposure_time);
    str("exposureTimeText", e.exposure_time_text);
    num("fNumber", e.f_number);
    num("iso", e.iso);
    num("focalLength", e.focal_length);
    num("focalLength35mm", e.focal_length_35mm);
    str("dateTaken", e.date_taken);
    str("offsetTime", e.offset_time);
    str("subSecTime", e.sub_sec_time);
    num("latitude", e.latitude);
    num("longitude", e.longitude);
    num("altitude", e.altitude);
    num("orientation", e.orientation);
    return obj.build();
}

// applyExifOrientation(pixels, w, h, orient) -> a new
// { width, height, channels, pixels } with the rotation/flip applied. The
// transposing orientations swap width and height, which is why this returns a
// fresh buffer instead of writing in place.
Value imageApplyExifOrientation(Value, std::span<const Value> args) {
    if (args.size() < 4) {
        return ev::throwTypeError("applyExifOrientation(pixels, w, h, orient)");
    }
    TypedArrayView px;
    if (!unpackTypedArray(args[0], "pixels", &px)) return ev::undefined();
    if (px.bytesPerElement != 1) {
        return ev::throwTypeError("applyExifOrientation: pixels must be a Uint8Array (RGBA8)");
    }
    int32_t w = 0, h = 0;
    if (!countArg(args[1], "applyExifOrientation", "width", &w) ||
        !countArg(args[2], "applyExifOrientation", "height", &h))
        return ev::undefined();
    if (!ev::isNumber(args[3]))
        return ev::throwTypeError("applyExifOrientation: orient must be a number");
    const double od = ev::toDouble(args[3]);
    // EXIF orientations are 1..8; anything else is left as-is (Normal).
    const int32_t orient = (od >= 1 && od <= 8) ? static_cast<int32_t>(od) : 1;
    if (!requireImage(px, w, h, 4, 0, 1, "applyExifOrientation")) return ev::undefined();
    if (!resolveViews({&px})) return ev::undefined();

    broimage::Image img;
    img.width = w;
    img.height = h;
    img.channels = 4;
    img.pixels.assign(px.data, px.data + static_cast<size_t>(w) * h * 4);
    broimage::apply_exif_orientation(img, static_cast<broimage::ExifOrientation>(orient));
    return decodeResult(img.width, img.height, img.channels, ev::elements::Uint8,
                        img.pixels.data(), img.pixels.size(), img.pixels.size());
}

Value buildGeoTiffInfoObj(const broimage::GeoTiffInfo& info) {
    ev::Persistent scaleVal(info.has_pixel_scale
        ? hostArrayOf(3, [&](size_t i) { return ev::fromDouble(info.pixel_scale[i]); })
        : ev::null());
    ev::Persistent tieVal(hostArrayOf(info.tiepoints.size(), [&](size_t i) {
        return ev::fromDouble(info.tiepoints[i]);
    }));
    ev::Persistent transformVal(!info.model_transform.empty()
        ? hostArrayOf(info.model_transform.size(), [&](size_t i) {
              return ev::fromDouble(info.model_transform[i]);
          })
        : ev::null());

    ObjectBuilder obj;
    obj.set("width", static_cast<double>(info.width));
    obj.set("height", static_cast<double>(info.height));
    obj.set("channels", static_cast<double>(info.channels));
    obj.set("bitsPerSample", static_cast<double>(info.bits_per_sample));
    obj.set("sampleFormat", static_cast<double>(info.sample_format));
    obj.set("tileWidth", static_cast<double>(info.tile_width));
    obj.set("tileHeight", static_cast<double>(info.tile_height));
    obj.set("isTiled", info.is_tiled);
    obj.set("isBigTiff", info.is_bigtiff);
    obj.set("pixelScale", scaleVal.get());
    obj.set("tiepoints", tieVal.get());
    obj.set("modelTransform", transformVal.get());
    obj.set("noData", info.has_nodata ? ev::fromDouble(info.nodata) : ev::null());
    obj.set("epsg", info.epsg > 0 ? ev::fromDouble(static_cast<double>(info.epsg)) : ev::null());
    return obj.build();
}

// readGeoTiffInfo(pathOrBytes) -> { width, height, channels, bitsPerSample,
// sampleFormat, tileWidth, tileHeight, isTiled, isBigTiff, pixelScale,
// tiepoints, modelTransform, noData, epsg } or null.
Value imageReadGeoTiffInfo(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("readGeoTiffInfo(pathOrBytes)");
    broimage::GeoTiffInfo info;
    std::string err;
    bool ok = false;
    if (ev::isString(args[0])) {
        ok = broimage::read_geotiff_info_file(readPath(ev::toUtf8(args[0])), info, &err);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(args[0], p, n)) {
            return ev::throwTypeError("readGeoTiffInfo: expected path string or bytes");
        }
        ok = broimage::read_geotiff_info_memory(p, n, info, &err);
    }
    if (!ok) return ev::null();
    return buildGeoTiffInfoObj(info);
}

// decodeGeoTiff(pathOrBytes[, { x, y, width, height }]) -> { width, height,
// channels, samples: Float32Array, pixels: Float32Array, info } or null.
Value imageDecodeGeoTiff(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("decodeGeoTiff(pathOrBytes[, { x, y, width, height }])");
    ev::Persistent srcArg(args[0]);
    broimage::RasterWindow win;
    if (args.size() > 1 && ev::isObject(args[1])) {
        ev::Persistent optArg(args[1]);
        int32_t x = 0, y = 0, w = 0, h = 0;
        if (!getPropI32(optArg.get(), "x", &x, 0) ||
            !getPropI32(optArg.get(), "y", &y, 0) ||
            !getPropI32(optArg.get(), "width", &w, 0) ||
            !getPropI32(optArg.get(), "height", &h, 0)) {
            return ev::undefined();
        }
        win.x = x;
        win.y = y;
        win.width = w;
        win.height = h;
    }

    broimage::RasterF32 out;
    std::string err;
    bool ok = false;
    if (ev::isString(srcArg.get())) {
        ok = broimage::decode_geotiff_file_f32(readPath(ev::toUtf8(srcArg.get())), out, win, &err);
    } else {
        const uint8_t* p = nullptr;
        size_t n = 0;
        if (!bytesArg(srcArg.get(), p, n)) {
            return ev::throwTypeError("decodeGeoTiff: expected path string or bytes");
        }
        ok = broimage::decode_geotiff_memory_f32(p, n, out, win, &err);
    }
    if (!ok) return ev::null();

    ev::Persistent samples(typedArrayFrom(ev::elements::Float32, out.samples.data(),
                                          out.samples.size() * sizeof(float),
                                          static_cast<uint32_t>(out.samples.size())));
    ev::Persistent infoVal(buildGeoTiffInfoObj(out.info));
    ObjectBuilder obj;
    obj.set("width", static_cast<double>(out.width));
    obj.set("height", static_cast<double>(out.height));
    obj.set("channels", static_cast<double>(out.channels));
    obj.set("samples", samples.get());
    obj.set("pixels", samples.get());
    obj.set("info", infoVal.get());
    return obj.build();
}

} // namespace

void installDecodeOnto(Value imageObj) {
    ObjectBuilder b(imageObj);
    b.def("decodeU16", 1, imageDecodeU16);
    b.def("decodeF32", 1, imageDecodeF32);
    b.def("decodeOriented", 1, imageDecodeOriented);
    b.def("decodeScaled", 2, imageDecodeScaled);
    b.def("decodeExifThumbnail", 1, imageDecodeExifThumbnail);
    b.def("probeDimensions", 1, imageProbeDimensions);
    b.def("readExifOrientation", 1, imageReadExifOrientation);
    b.def("readExif", 1, imageReadExif);
    b.def("applyExifOrientation", 4, imageApplyExifOrientation);
    b.def("readGeoTiffInfo", 1, imageReadGeoTiffInfo);
    b.def("decodeGeoTiff", 2, imageDecodeGeoTiff);
    installHeifOnto(b.get());
    installFormatsOnto(b.get());
    installSmallOnto(b.get());
}

} // namespace broimage::api
