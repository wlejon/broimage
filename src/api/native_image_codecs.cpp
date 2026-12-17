#include "host_image_internal.h"

#include <broimage/encode.h>
#include <broimage/png_text.h>
#if defined(BROIMAGE_HAS_KTX2)
#include <broimage/ktx2.h>
#endif

#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace broimage::api {

namespace {

bool bytesOf(Value v, std::span<const uint8_t>& out) {
    if (auto info = ev::typedArrayInfo(v)) {
        if (!info.data) return false;
        out = std::span<const uint8_t>(info.data, info.byteLength);
        return true;
    }
    if (auto ab = ev::arrayBufferInfo(v)) {
        if (!ab.data) return false;
        out = std::span<const uint8_t>(ab.data, ab.byteLength);
        return true;
    }
    return false;
}

Value transcodeKtx2Value(Value, std::span<const Value> args) {
#if defined(BROIMAGE_HAS_KTX2)
    if (args.empty()) return ev::throwTypeError("transcodeKTX2 requires (bytes: a typed array)");
    // The format string is read first: `bytes` is a raw pointer into the
    // moving heap, so nothing that might allocate may run after it is taken.
    broimage::Ktx2Format target = broimage::Ktx2Format::RGBA8;
    if (args.size() > 1 && ev::isString(args[1])) {
        const std::string f = ev::toUtf8(args[1]);
        if (f == "bc1") target = broimage::Ktx2Format::BC1;
        else if (f == "bc3") target = broimage::Ktx2Format::BC3;
        else if (f == "bc4") target = broimage::Ktx2Format::BC4;
        else if (f == "bc5") target = broimage::Ktx2Format::BC5;
        else if (f == "bc7") target = broimage::Ktx2Format::BC7;
        else if (f != "rgba8")
            return ev::throwTypeError(("transcodeKTX2: unknown format '" + f + "'").c_str());
    }
    std::span<const uint8_t> bytes;
    if (!bytesOf(args[0], bytes)) {
        return ev::throwTypeError("transcodeKTX2 requires (bytes: a typed array)");
    }

    broimage::Ktx2Image img = broimage::transcode_ktx2(bytes.data(), bytes.size(), target);
    if (!img.ok()) return ev::throwTypeError(img.error.c_str());

    const char* formatName = "rgba8";
    switch (img.format) {
        case broimage::Ktx2Format::BC1: formatName = "bc1"; break;
        case broimage::Ktx2Format::BC3: formatName = "bc3"; break;
        case broimage::Ktx2Format::BC4: formatName = "bc4"; break;
        case broimage::Ktx2Format::BC5: formatName = "bc5"; break;
        case broimage::Ktx2Format::BC7: formatName = "bc7"; break;
        default: break;
    }

    ObjectBuilder out;
    out.set("width", ev::fromDouble(img.width));
    out.set("height", ev::fromDouble(img.height));
    out.set("hasAlpha", ev::fromBool(img.hasAlpha));
    out.set("srgb", ev::fromBool(img.srgb));
    out.set("format", ev::fromUtf8(formatName));
    out.set("mips", hostArrayOf(img.mips.size(), [&](size_t i) -> Value {
        const broimage::Ktx2Level& level = img.mips[i];
        ObjectBuilder mip;
        mip.set("width", ev::fromDouble(level.width));
        mip.set("height", ev::fromDouble(level.height));
        mip.set("data", typedArrayFrom(ev::elements::Uint8, level.data.data(),
                                       level.data.size(),
                                       static_cast<uint32_t>(level.data.size())));
        return mip.get();
    }));
    return out.get();
#else
    (void)args;
    return ev::throwTypeError("transcodeKTX2: KTX2 support not compiled in");
#endif
}

bool parsePngTextEntries(Value textVal, const char* who, std::vector<broimage::PngTextEntry>& out) {
    if (ev::isUndefined(textVal) || ev::isNull(textVal)) return true;
    if (!ev::isObject(textVal)) {
        ev::throwTypeError(std::string(who) + ": text must be an object or array of {keyword, text}");
        return false;
    }
    ev::Persistent tv(textVal);
    if (ev::isArray(tv.get())) {
        Value lenV = ev::getProperty(tv.get(), "length");
        const uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
        out.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            Value item = ev::getProperty(tv.get(), std::to_string(i));
            if (!ev::isObject(item)) {
                ev::throwTypeError(std::string(who) + ": text array entries must be {keyword, text} objects");
                return false;
            }
            ev::Persistent ip(item);
            Value kw = ev::getProperty(ip.get(), "keyword");
            Value tx = ev::getProperty(ip.get(), "text");
            if (!ev::isString(kw)) {
                ev::throwTypeError(std::string(who) + ": text entry keyword must be a string");
                return false;
            }
            out.push_back({ev::toUtf8(kw), ev::isUndefined(tx) || ev::isNull(tx) ? std::string() : ev::toUtf8(tx)});
        }
        return true;
    }
    ev::GlobalValue g = ev::globalValue("Object");
    if (!g.found || !ev::isObject(g.value)) {
        ev::throwError(std::string(who) + ": Object is missing from this realm");
        return false;
    }
    ev::Persistent objCtor(g.value);
    ev::Persistent keysFn(ev::getProperty(objCtor.get(), "keys"));
    const Value callArgs[1] = {tv.get()};
    ev::CallResult r = ev::call(keysFn.get(), objCtor.get(), std::span<const Value>(callArgs, 1));
    if (r.thrown) {
        ev::throwValue(r.value);
        return false;
    }
    ev::Persistent keysArr(r.value);
    Value lenV = ev::getProperty(keysArr.get(), "length");
    const uint32_t n = ev::isNumber(lenV) ? static_cast<uint32_t>(ev::toDouble(lenV)) : 0u;
    out.reserve(n);
    for (uint32_t i = 0; i < n; ++i) {
        Value kv = ev::getProperty(keysArr.get(), std::to_string(i));
        std::string key = ev::toUtf8(kv);
        Value vv = ev::getProperty(tv.get(), key);
        if (ev::isUndefined(vv) || ev::isNull(vv)) continue;
        out.push_back({std::move(key), ev::toUtf8(vv)});
    }
    return true;
}

// The shared argument shape of the four encoders: pixels, w, h, channels and
// one optional trailing integer (PNG row stride, JPEG quality) — or for PNG
// encoders, an options object `{ strideBytes?, text? }`, starting at
// a[first]. The pixel view is checked against what the encoder will read —
// h rows of the stride (or w*channels) bytes — and left unresolved; the
// caller resolves it after its last allocating call.
struct EncodeArgs {
    TypedArrayView px;
    int32_t w = 0, h = 0, c = 0, extra = 0;
    std::vector<broimage::PngTextEntry> pngText;
};

bool readEncodeArgs(std::span<const Value> a, size_t first, const char* who, bool extraIsStride,
                    int32_t extraDefault, EncodeArgs* out) {
    if (!unpackTypedArray(a[first], "pixels", &out->px)) return false;
    if (out->px.bytesPerElement != 1) {
        ev::throwTypeError(std::string(who) + ": pixels must be a Uint8Array");
        return false;
    }
    if (!countArg(a[first + 1], who, "width", &out->w) ||
        !countArg(a[first + 2], who, "height", &out->h) ||
        !countArg(a[first + 3], who, "channels", &out->c))
        return false;
    if (out->c > 4) {
        ev::throwRangeError(std::string(who) + ": channels must be 1 to 4");
        return false;
    }
    out->extra = extraDefault;
    if (a.size() > first + 4 && !ev::isUndefined(a[first + 4])) {
        if (extraIsStride && ev::isObject(a[first + 4]) && !ev::isNull(a[first + 4])) {
            ev::Persistent optsP(a[first + 4]);
            Value strideV = ev::getProperty(optsP.get(), "strideBytes");
            if (!ev::isUndefined(strideV)) {
                if (!ev::isNumber(strideV)) {
                    ev::throwTypeError(std::string(who) + ": strideBytes must be a number");
                    return false;
                }
                const double d = std::trunc(ev::toDouble(strideV));
                if (!(d >= 0 && d <= static_cast<double>(INT32_MAX))) {
                    ev::throwRangeError(std::string(who) + ": strideBytes is out of range");
                    return false;
                }
                out->extra = static_cast<int32_t>(d);
            }
            Value textV = ev::getProperty(optsP.get(), "text");
            if (!parsePngTextEntries(textV, who, out->pngText)) return false;
        } else {
            if (!ev::isNumber(a[first + 4])) {
                ev::throwTypeError(std::string(who) + (extraIsStride ? ": strideBytes" : ": quality") +
                                   " must be a number");
                return false;
            }
            const double d = std::trunc(ev::toDouble(a[first + 4]));
            if (!(d >= 0 && d <= static_cast<double>(INT32_MAX))) {
                ev::throwRangeError(std::string(who) + (extraIsStride ? ": strideBytes" : ": quality") +
                                    " is out of range");
                return false;
            }
            out->extra = static_cast<int32_t>(d);
        }
    }
    return requireImage(out->px, out->w, out->h, out->c, extraIsStride ? out->extra : 0, 1, who);
}

Value encodePngFileValue(Value, std::span<const Value> a) {
    if (a.size() < 5) return ev::throwTypeError("encodePngFile(path, pixels, w, h, channels, strideBytesOrOpts?)");
    if (!ev::isString(a[0])) return ev::throwTypeError("encodePngFile: path must be a string");
    EncodeArgs e;
    if (!readEncodeArgs(a, 1, "encodePngFile", true, 0, &e)) return ev::undefined();
    std::string path = writePath(ev::toUtf8(a[0]));
    if (!resolveViews({&e.px})) return ev::undefined();
    if (e.pngText.empty()) {
        if (!broimage::encode_png_file(path, e.px.data, e.w, e.h, e.c, e.extra))
            return ev::throwError("encodePngFile: could not write " + path);
        return ev::fromBool(true);
    }
    std::vector<uint8_t> bytes;
    if (!broimage::encode_png_memory_with_text(bytes, e.px.data, e.w, e.h, e.c, e.pngText, e.extra)) {
        return ev::throwError("encodePngFile: could not encode PNG with text chunks");
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs || !ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))) {
        return ev::throwError("encodePngFile: could not write " + path);
    }
    return ev::fromBool(true);
}

Value encodePngValue(Value, std::span<const Value> a) {
    if (a.size() < 4) return ev::throwTypeError("encodePng(pixels, w, h, channels, strideBytesOrOpts?)");
    EncodeArgs e;
    if (!readEncodeArgs(a, 0, "encodePng", true, 0, &e)) return ev::undefined();
    if (!resolveViews({&e.px})) return ev::undefined();
    std::vector<uint8_t> out;
    const bool ok = e.pngText.empty()
        ? broimage::encode_png_memory(out, e.px.data, e.w, e.h, e.c, e.extra)
        : broimage::encode_png_memory_with_text(out, e.px.data, e.w, e.h, e.c, e.pngText, e.extra);
    if (!ok) return ev::null();
    return typedArrayFrom(ev::elements::Uint8, out.data(), out.size(), static_cast<uint32_t>(out.size()));
}

Value readPngInfoValue(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("readPngInfo(pathOrBytes)");
    std::vector<uint8_t> fileBuf;
    std::span<const uint8_t> pngBytes;
    if (ev::isString(a[0])) {
        std::string path = readPath(ev::toUtf8(a[0]));
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) return ev::null();
        const auto sz = ifs.tellg();
        if (sz <= 0) return ev::null();
        fileBuf.resize(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(fileBuf.data()), sz)) return ev::null();
        pngBytes = fileBuf;
    } else if (!bytesOf(a[0], pngBytes)) {
        return ev::throwTypeError("readPngInfo: expected path string or bytes");
    }
    broimage::PngInfo info;
    std::string err;
    if (!broimage::read_png_info(pngBytes.data(), pngBytes.size(), info, &err)) {
        return ev::null();
    }
    ObjectBuilder textMap;
    for (const auto& entry : info.text) {
        textMap.set(entry.keyword, ev::fromUtf8(entry.text));
    }
    ev::Persistent textObj(textMap.get());
    ev::Persistent entriesArr(hostArrayOf(info.text.size(), [&](size_t i) -> Value {
        ObjectBuilder item;
        item.set("keyword", ev::fromUtf8(info.text[i].keyword));
        item.set("text", ev::fromUtf8(info.text[i].text));
        return item.get();
    }));
    ObjectBuilder out;
    out.set("width", ev::fromDouble(info.width));
    out.set("height", ev::fromDouble(info.height));
    out.set("bitDepth", ev::fromDouble(info.bit_depth));
    out.set("colorType", ev::fromDouble(info.color_type));
    out.set("text", textObj.get());
    out.set("entries", entriesArr.get());
    return out.get();
}

Value encodeJpegFileValue(Value, std::span<const Value> a) {
    if (a.size() < 5) return ev::throwTypeError("encodeJpegFile(path, pixels, w, h, channels, quality?)");
    if (!ev::isString(a[0])) return ev::throwTypeError("encodeJpegFile: path must be a string");
    EncodeArgs e;
    if (!readEncodeArgs(a, 1, "encodeJpegFile", false, 90, &e)) return ev::undefined();
    std::string path = writePath(ev::toUtf8(a[0]));
    if (!resolveViews({&e.px})) return ev::undefined();
    if (!broimage::encode_jpeg_file(path, e.px.data, e.w, e.h, e.c, e.extra))
        return ev::throwError("encodeJpegFile: could not write " + path);
    return ev::fromBool(true);
}

Value encodeJpegValue(Value, std::span<const Value> a) {
    if (a.size() < 4) return ev::throwTypeError("encodeJpeg(pixels, w, h, channels, quality?)");
    EncodeArgs e;
    if (!readEncodeArgs(a, 0, "encodeJpeg", false, 90, &e)) return ev::undefined();
    if (!resolveViews({&e.px})) return ev::undefined();
    std::vector<uint8_t> out;
    if (!broimage::encode_jpeg_memory(out, e.px.data, e.w, e.h, e.c, e.extra)) return ev::null();
    return typedArrayFrom(ev::elements::Uint8, out.data(), out.size(), static_cast<uint32_t>(out.size()));
}

} // namespace

void installCodecsOnto(Value imageObj) {
    ObjectBuilder b(imageObj);
    b.def("transcodeKTX2", 2, transcodeKtx2Value);
    b.def("readPngInfo", 1, readPngInfoValue);
    b.def("encodePngFile", 5, encodePngFileValue);
    b.def("encodePng", 4, encodePngValue);
    b.def("encodeJpegFile", 5, encodeJpegFileValue);
    b.def("encodeJpeg", 4, encodeJpegValue);
}

} // namespace broimage::api
