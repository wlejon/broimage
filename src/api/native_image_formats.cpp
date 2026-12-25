// The formats beside PNG and JPEG, and the files of several pictures:
//
//   encodeImage(pixels, w, h, channels, format)          -> Uint8Array or null
//   encodeImageFile(path, pixels, w, h, channels, format?) -> true; the format
//                                                           is the path's extension
//   readExr(src, { levels }?)    -> [part], or null
//   encodeExr(parts, { tile }?)  -> Uint8Array
//   readPsd(src, { pixels }?)    -> document, or null
//   encodePsd(document)          -> Uint8Array
//
// `src` is a path or bytes, as decodeOriented takes.

#include "host_image_internal.h"

#include "file_bytes.h"

#include <broimage/exr.h>
#include <broimage/formats.h>
#include <broimage/psd.h>
#include <broimage/webp.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace broimage::api {

namespace {

// The bytes of a path or a typed array, copied. False, with a TypeError
// pending, for neither; a path that cannot be read gives none.
bool sourceBytes(Value v, const char* who, std::vector<uint8_t>& out) {
    if (ev::isString(v)) {
        detail::read_file_bytes(readPath(ev::toUtf8(v)), out);
        return true;
    }
    const ev::TypedArrayInfo info = ev::typedArrayInfo(v);
    if (!info.data) {
        ev::throwTypeError(std::string(who) + ": expected path string or bytes");
        return false;
    }
    out.assign(info.data, info.data + info.byteLength);
    return true;
}

Value bytesValue(const std::vector<uint8_t>& v) {
    return typedArrayFrom(ev::elements::Uint8, v.data(), v.size(), uint32_t(v.size()));
}

template <class T>
bool copied(Value v, ElementKind kind, std::vector<T>& out) {
    const ev::TypedArrayInfo info = ev::typedArrayInfo(v);
    if (!info.data || info.bytesPerElement != sizeof(T) || (sizeof(T) > 1 && info.elementKind != kind)) return false;
    out.resize(info.byteLength / sizeof(T));
    std::memcpy(out.data(), info.data, out.size() * sizeof(T));
    return true;
}

bool present(Value v) { return !ev::isUndefined(v) && !ev::isNull(v); }

bool flagOf(Value obj, const char* key, bool usual) {
    const Value v = ev::getProperty(obj, key);
    return present(v) ? ev::toBool(v) : usual;
}

// ---- One picture ------------------------------------------------------------

template <class T>
bool encodeAs(const std::string& f, std::vector<uint8_t>& out, const T* p, int w, int h, int c) {
    if (f == "tif" || f == "tiff") return encode_tiff_memory(out, p, w, h, c);
    if constexpr (std::is_same_v<T, float>) {
        if (f == "exr") return encode_exr_memory(out, p, w, h, c);
        if (f == "hdr") return encode_hdr_memory(out, p, w, h, c);
        if (f == "pfm") return encode_pfm_memory(out, p, w, h, c);
    } else {
        if (f == "jxl") return encode_jxl_memory(out, p, w, h, c);
        if (f == "pnm" || f == "ppm" || f == "pgm" || f == "pam") return encode_pnm_memory(out, p, w, h, c);
    }
    if constexpr (std::is_same_v<T, uint8_t>) {
        if (f == "webp") return encode_webp_memory(out, p, w, h, c);
        if (f == "qoi") return encode_qoi_memory(out, p, w, h, c);
        if (f == "bmp") return encode_bmp_memory(out, p, w, h, c);
        if (f == "tga") return encode_tga_memory(out, p, w, h, c);
    }
    return false;
}

// a[first]: pixels, width, height, channels. False with an error pending, or `out` empty where the format does not take them.
bool encodeArgs(std::span<const Value> a, size_t first, const char* who, std::string format, std::vector<uint8_t>& out) {
    for (char& c : format) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (!format.empty() && format[0] == '.') format.erase(0, 1);
    static constexpr const char* kKnown[] = {"tif", "tiff", "exr", "hdr", "pfm", "jxl", "pnm", "ppm", "pgm", "pam", "qoi", "bmp", "tga", "webp"};
    if (std::none_of(std::begin(kKnown), std::end(kKnown), [&](const char* k) { return format == k; })) {
        ev::throwTypeError(std::string(who) + ": unknown format '" + format + "'");
        return false;
    }
    TypedArrayView px;
    int32_t w = 0, h = 0, c = 0;
    if (!unpackTypedArray(a[first], "pixels", &px)) return false;
    if (!countArg(a[first + 1], who, "width", &w) || !countArg(a[first + 2], who, "height", &h) || !countArg(a[first + 3], who, "channels", &c)) return false;
    const bool u8 = px.bytesPerElement == 1, u16 = px.kind == ev::elements::Uint16, f32 = px.kind == ev::elements::Float32;
    if (!u8 && !u16 && !f32) {
        ev::throwTypeError(std::string(who) + ": pixels must be a Uint8Array, a Uint16Array or a Float32Array");
        return false;
    }
    if (!requireImage(px, w, h, c, 0, px.bytesPerElement, who) || !resolveViews({&px})) return false;
    if (u8) encodeAs(format, out, px.data, w, h, c);
    else if (u16) encodeAs(format, out, reinterpret_cast<const uint16_t*>(px.data), w, h, c);
    else encodeAs(format, out, reinterpret_cast<const float*>(px.data), w, h, c);
    return true;
}

Value imageEncodeImage(Value, std::span<const Value> a) {
    if (a.size() < 5 || !ev::isString(a[4])) return ev::throwTypeError("encodeImage(pixels, w, h, channels, format)");
    std::vector<uint8_t> out;
    if (!encodeArgs(a, 0, "encodeImage", ev::toUtf8(a[4]), out)) return ev::undefined();
    return out.empty() ? ev::null() : bytesValue(out);
}

Value imageEncodeImageFile(Value, std::span<const Value> a) {
    if (a.size() < 5 || !ev::isString(a[0])) return ev::throwTypeError("encodeImageFile(path, pixels, w, h, channels, format?)");
    const std::string given = ev::toUtf8(a[0]);
    const size_t dot = given.find_last_of("./\\");
    std::string format = dot != std::string::npos && given[dot] == '.' ? given.substr(dot + 1) : "";
    if (a.size() > 5 && ev::isString(a[5])) format = ev::toUtf8(a[5]);
    std::vector<uint8_t> out;
    if (!encodeArgs(a, 1, "encodeImageFile", format, out)) return ev::undefined();
    if (out.empty()) return ev::throwError("encodeImageFile: " + format + " does not take pixels of this kind or channel count");
    const std::string path = writePath(given);
    if (!detail::write_file_bytes(path, out)) return ev::throwError("encodeImageFile: could not write " + path);
    return ev::fromBool(true);
}

// ---- OpenEXR ----------------------------------------------------------------

constexpr const char* kExrTypes[] = {"uint", "half", "float"};
constexpr const char* kExrCompressions[] = {"none", "rle", "zips", "zip", "piz", "pxr24", "b44", "b44a", "dwaa", "dwab"};

Value imageReadExr(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("readExr(pathOrBytes, { levels }?)");
    std::vector<uint8_t> bytes;
    ev::Persistent opts(args.size() > 1 ? args[1] : ev::undefined());
    if (!sourceBytes(args[0], "readExr", bytes)) return ev::undefined();
    const bool levels = ev::isObject(opts.get()) && flagOf(opts.get(), "levels", false);
    std::vector<ExrLevel> found;
    if (levels) {
        if (!decode_exr_levels(bytes.data(), bytes.size(), found)) return ev::null();
    } else {
        std::vector<ExrPart> parts;
        if (!decode_exr(bytes.data(), bytes.size(), parts)) return ev::null();
        for (ExrPart& p : parts) found.push_back({int(found.size()), 0, 0, std::move(p)});
    }
    return hostArrayOf(found.size(), [&](size_t i) -> Value {
        ExrPart& p = found[i].picture;
        ObjectBuilder o;
        if (levels) {
            o.set("part", double(found[i].part));
            o.set("levelX", double(found[i].x));
            o.set("levelY", double(found[i].y));
        }
        o.set("name", p.name);
        o.set("x", double(p.x));
        o.set("y", double(p.y));
        o.set("width", double(p.width));
        o.set("height", double(p.height));
        ObjectBuilder shown;
        shown.set("x", double(p.display[0]));
        shown.set("y", double(p.display[1]));
        shown.set("width", double(p.display[2]) - p.display[0] + 1);
        shown.set("height", double(p.display[3]) - p.display[1] + 1);
        o.set("display", shown.get());
        o.set("compression", kExrCompressions[size_t(p.compression)]);
        o.set("channels", hostArrayOf(p.channels.size(), [&](size_t k) -> Value {
            ExrChannel& c = p.channels[k];
            ObjectBuilder ch;
            ch.set("name", c.name);
            ch.set("type", kExrTypes[size_t(c.type)]);
            ch.set("data", typedArrayFrom(ev::elements::Float32, c.data.data(), c.data.size() * 4, uint32_t(c.data.size())));
            c.data = {};  // copied into the heap: let it go
            return ch.get();
        }));
        return o.get();
    });
}

// Each element of an array; `each` answers false with an error pending.
template <class Each>
bool forEach(Value array, const char* what, Each each) {
    ev::Persistent list(array);
    if (!ev::isArray(list.get())) {
        ev::throwTypeError(std::string(what) + " must be an array");
        return false;
    }
    const Value length = ev::getProperty(list.get(), "length");
    const uint32_t n = uint32_t(ev::toDouble(length));
    for (uint32_t i = 0; i < n; ++i) {
        ev::Persistent item(ev::getElement(list.get(), i));
        if (!ev::isObject(item.get())) {
            ev::throwTypeError(std::string(what) + " must hold objects");
            return false;
        }
        if (!each(item)) return false;
    }
    return true;
}

template <size_t N>
bool oneOf(Value obj, const char* key, const char* const (&names)[N], size_t usual, size_t* out) {
    std::string s;
    if (!getPropStr(obj, key, &s, names[usual])) return false;
    for (size_t i = 0; i < N; ++i)
        if (s == names[i]) {
            *out = i;
            return true;
        }
    ev::throwTypeError(std::string(key) + ": unknown '" + s + "'");
    return false;
}

Value imageEncodeExr(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("encodeExr(parts, { tile }?)");
    ev::Persistent opts(args.size() > 1 ? args[1] : ev::undefined());
    std::vector<ExrPart> parts;
    const bool read = forEach(args[0], "encodeExr: parts", [&](ev::Persistent& part) {
        ExrPart& p = parts.emplace_back();
        size_t compression = 0;
        if (!getPropStr(part.get(), "name", &p.name) || !getPropI32(part.get(), "x", &p.x, 0) || !getPropI32(part.get(), "y", &p.y, 0) ||
            !getPropI32(part.get(), "width", &p.width, 0) || !getPropI32(part.get(), "height", &p.height, 0) ||
            !oneOf(part.get(), "compression", kExrCompressions, 3, &compression))
            return false;
        p.compression = ExrCompression(compression);
        ev::Persistent shown(ev::getProperty(part.get(), "display"));
        if (ev::isObject(shown.get())) {
            int32_t w = 0, h = 0;
            if (!getPropI32(shown.get(), "x", &p.display[0], 0) || !getPropI32(shown.get(), "y", &p.display[1], 0) ||
                !getPropI32(shown.get(), "width", &w, 0) || !getPropI32(shown.get(), "height", &h, 0))
                return false;
            p.display[2] = int32_t(std::clamp<int64_t>(int64_t(p.display[0]) + w - 1, INT32_MIN, INT32_MAX));
            p.display[3] = int32_t(std::clamp<int64_t>(int64_t(p.display[1]) + h - 1, INT32_MIN, INT32_MAX));
        }
        return forEach(ev::getProperty(part.get(), "channels"), "encodeExr: channels", [&](ev::Persistent& channel) {
            ExrChannel& c = p.channels.emplace_back();
            size_t type = 0;
            if (!getPropStr(channel.get(), "name", &c.name) || !oneOf(channel.get(), "type", kExrTypes, 1, &type)) return false;
            c.type = ExrType(type);
            if (copied(ev::getProperty(channel.get(), "data"), ev::elements::Float32, c.data)) return true;
            ev::throwTypeError("encodeExr: a channel's data must be a Float32Array");
            return false;
        });
    });
    if (!read) return ev::undefined();
    int32_t tile = 0;
    if (ev::isObject(opts.get()) && !getPropI32(opts.get(), "tile", &tile, 0)) return ev::undefined();
    std::vector<uint8_t> out;
    std::string why;
    if (!encode_exr(out, parts, tile, &why)) return ev::throwError("encodeExr: " + why);
    return bytesValue(out);
}

// ---- Photoshop --------------------------------------------------------------

constexpr const char* kPsdKinds[] = {"pixels", "group", "closed-group", "group-end"};

Value pixelsValue(PsdPixels& p) {
    Value v = ev::null();
    if (!p.u8.empty()) v = typedArrayFrom(ev::elements::Uint8, p.u8.data(), p.u8.size(), uint32_t(p.u8.size()));
    else if (!p.u16.empty()) v = typedArrayFrom(ev::elements::Uint16, p.u16.data(), p.u16.size() * 2, uint32_t(p.u16.size()));
    else if (!p.f32.empty()) v = typedArrayFrom(ev::elements::Float32, p.f32.data(), p.f32.size() * 4, uint32_t(p.f32.size()));
    p.u8 = {};
    p.u16 = {};
    p.f32 = {};
    return v;
}

Value imageReadPsd(Value, std::span<const Value> args) {
    if (args.empty()) return ev::throwTypeError("readPsd(pathOrBytes, { pixels }?)");
    std::vector<uint8_t> bytes;
    ev::Persistent opts(args.size() > 1 ? args[1] : ev::undefined());
    if (!sourceBytes(args[0], "readPsd", bytes)) return ev::undefined();
    const bool pixels = !ev::isObject(opts.get()) || flagOf(opts.get(), "pixels", true);
    PsdDocument doc;
    if (!decode_psd(bytes.data(), bytes.size(), doc, pixels)) return ev::null();
    ObjectBuilder o;
    o.set("width", double(doc.width));
    o.set("height", double(doc.height));
    o.set("depth", double(doc.depth));
    o.set("pixels", pixelsValue(doc.merged));
    o.set("layers", hostArrayOf(doc.layers.size(), [&](size_t i) -> Value {
        PsdLayer& l = doc.layers[i];
        ObjectBuilder b;
        b.set("name", l.name);
        b.set("kind", kPsdKinds[size_t(l.kind)]);
        b.set("x", double(l.x));
        b.set("y", double(l.y));
        b.set("width", double(l.pixels.width));
        b.set("height", double(l.pixels.height));
        b.set("blend", l.blend);
        b.set("opacity", double(l.opacity));
        b.set("visible", l.visible);
        b.set("clipped", l.clipped);
        b.set("pixels", pixelsValue(l.pixels));
        if (l.mask.pixels.width > 0 && l.mask.pixels.height > 0) {
            ObjectBuilder m;
            m.set("x", double(l.mask.x));
            m.set("y", double(l.mask.y));
            m.set("width", double(l.mask.pixels.width));
            m.set("height", double(l.mask.pixels.height));
            m.set("outside", double(l.mask.outside));
            m.set("enabled", l.mask.enabled);
            m.set("pixels", pixelsValue(l.mask.pixels));
            b.set("mask", m.get());
        } else {
            b.set("mask", ev::null());
        }
        return b.get();
    }));
    return o.get();
}

// obj.pixels, and the size beside it. None at all is fine.
bool readPixels(ev::Persistent& obj, PsdPixels& p) {
    if (!getPropI32(obj.get(), "width", &p.width, 0) || !getPropI32(obj.get(), "height", &p.height, 0)) return false;
    ev::Persistent v(ev::getProperty(obj.get(), "pixels"));
    if (!present(v.get()) || copied(v.get(), ev::elements::Uint8, p.u8) || copied(v.get(), ev::elements::Uint16, p.u16)) return true;
    ev::throwTypeError("encodePsd: pixels must be a Uint8Array, or a Uint16Array for 16 bits");
    return false;
}

Value imageEncodePsd(Value, std::span<const Value> args) {
    if (args.empty() || !ev::isObject(args[0])) return ev::throwTypeError("encodePsd({ width, height, depth?, layers, pixels? })");
    ev::Persistent given(args[0]);
    PsdDocument doc;
    if (!readPixels(given, doc.merged) || !getPropI32(given.get(), "depth", &doc.depth, 8)) return ev::undefined();
    doc.width = doc.merged.width;
    doc.height = doc.merged.height;
    ev::Persistent layers(ev::getProperty(given.get(), "layers"));
    const bool read = !present(layers.get()) || forEach(layers.get(), "encodePsd: layers", [&](ev::Persistent& layer) {
        PsdLayer& l = doc.layers.emplace_back();
        size_t kind = 0;
        double opacity = 1;
        if (!getPropStr(layer.get(), "name", &l.name) || !getPropStr(layer.get(), "blend", &l.blend, "normal") ||
            !oneOf(layer.get(), "kind", kPsdKinds, 0, &kind) || !getPropI32(layer.get(), "x", &l.x, 0) || !getPropI32(layer.get(), "y", &l.y, 0) ||
            !getPropF64(layer.get(), "opacity", &opacity, 1) || !readPixels(layer, l.pixels))
            return false;
        l.kind = PsdLayer::Kind(kind);
        l.opacity = opacity > 0 ? float(std::min(opacity, 1.0)) : 0.f;
        l.visible = flagOf(layer.get(), "visible", true);
        l.clipped = flagOf(layer.get(), "clipped", false);
        ev::Persistent mask(ev::getProperty(layer.get(), "mask"));
        if (!ev::isObject(mask.get())) return true;
        double outside = 0;
        if (!getPropI32(mask.get(), "x", &l.mask.x, 0) || !getPropI32(mask.get(), "y", &l.mask.y, 0) ||
            !getPropF64(mask.get(), "outside", &outside, 0) || !readPixels(mask, l.mask.pixels))
            return false;
        l.mask.outside = outside > 0 ? float(std::min(outside, 1.0)) : 0.f;
        l.mask.enabled = flagOf(mask.get(), "enabled", true);
        return true;
    });
    if (!read) return ev::undefined();
    std::vector<uint8_t> out;
    std::string why;
    if (!encode_psd(out, doc, &why)) return ev::throwError("encodePsd: " + why);
    return bytesValue(out);
}

} // namespace

void installFormatsOnto(Value imageObj) {
    ObjectBuilder b(imageObj);
    b.def("encodeImage", 5, imageEncodeImage);
    b.def("encodeImageFile", 5, imageEncodeImageFile);
    b.def("readExr", 1, imageReadExr);
    b.def("encodeExr", 1, imageEncodeExr);
    b.def("readPsd", 1, imageReadPsd);
    b.def("encodePsd", 1, imageEncodePsd);
}

} // namespace broimage::api
