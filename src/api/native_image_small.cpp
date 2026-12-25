// Files that are to be small, and animations:
//
//   encodeSmall(pixels, w, h, channels, format, { quality, fullColour }?) -> Uint8Array or null
//   optimizeImage(pixels, w, h, channels, { seen, formats }?)
//                 -> [{ format, quality, fullColour, seen, bytes }], the smallest first
//   encodeAnimation({ width, height, frames: [{ pixels, delay }], loopCount }, format?) -> Uint8Array

#include "host_image_internal.h"

#include <broimage/animation.h>
#include <broimage/formats.h>
#include <broimage/jpeg_write.h>
#include <broimage/optimize.h>
#include <broimage/png_small.h>
#include <broimage/webp.h>

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace broimage::api {

namespace {

Value bytesValue(const std::vector<uint8_t>& v) {
    return typedArrayFrom(ev::elements::Uint8, v.data(), v.size(), uint32_t(v.size()));
}

struct Pixels {
    TypedArrayView view;
    int32_t w = 0, h = 0, channels = 0;
};

// a[0] to a[3]. False with an error pending; `view.data` is still to be resolved.
bool pixelsOf(std::span<const Value> a, const char* who, Pixels& p) {
    if (!unpackTypedArray(a[0], "pixels", &p.view)) return false;
    if (!countArg(a[1], who, "width", &p.w) || !countArg(a[2], who, "height", &p.h) || !countArg(a[3], who, "channels", &p.channels)) return false;
    if (p.view.bytesPerElement != 1) {
        ev::throwTypeError(std::string(who) + ": pixels must be a Uint8Array");
        return false;
    }
    return requireImage(p.view, p.w, p.h, p.channels, 0, 1, who);
}

Value imageEncodeSmall(Value, std::span<const Value> a) {
    if (a.size() < 5 || !ev::isString(a[4])) return ev::throwTypeError("encodeSmall(pixels, w, h, channels, format, { quality, fullColour }?)");
    ev::Persistent opts(a.size() > 5 ? a[5] : ev::undefined());
    const std::string format = ev::toUtf8(a[4]);
    const bool jpeg = format == "jpeg" || format == "jpg", png = format == "png", webp = format == "webp";
    if (!jpeg && !png && !webp && format != "jxl") return ev::throwTypeError("encodeSmall: unknown format '" + format + "'");
    Pixels p;
    if (!pixelsOf(a, "encodeSmall", p)) return ev::undefined();
    int32_t quality = -1;  // none told: without loss, where the format can
    bool full = false;
    if (ev::isObject(opts.get())) {
        if (!getPropI32(opts.get(), "quality", &quality, -1)) return ev::undefined();
        if (quality < -1 || quality > 100) return ev::throwRangeError("encodeSmall: quality must be 0 to 100");
        full = ev::toBool(ev::getProperty(opts.get(), "fullColour"));
    }
    if (png && quality >= 0) return ev::throwTypeError("encodeSmall: a PNG has no quality");
    if (!resolveViews({&p.view})) return ev::undefined();
    std::vector<uint8_t> out;
    if (jpeg) {
        JpegOptions o;
        if (quality >= 0) o.quality = std::max(1, int(quality));
        o.full_colour = full;
        encode_jpeg_small(out, p.view.data, p.w, p.h, p.channels, o);
    } else if (png) {
        encode_png_small(out, p.view.data, p.w, p.h, p.channels);
    } else if (webp) {
        if (quality < 0) encode_webp_memory(out, p.view.data, p.w, p.h, p.channels);
        else encode_webp_lossy_memory(out, p.view.data, p.w, p.h, p.channels, quality);
    } else {
        if (quality < 0) encode_jxl_memory(out, p.view.data, p.w, p.h, p.channels);
        else encode_jxl_lossy_memory(out, p.view.data, p.w, p.h, p.channels, quality);
    }
    return out.empty() ? ev::null() : bytesValue(out);
}

// options.formats: only those named. False with an error pending.
bool formatsOf(Value options, OptimizeOptions& o) {
    ev::Persistent list(ev::getProperty(options, "formats"));
    if (ev::isUndefined(list.get()) || ev::isNull(list.get())) return true;
    if (!ev::isArray(list.get())) {
        ev::throwTypeError("optimizeImage: formats must be an array");
        return false;
    }
    o.jpeg = o.webp = o.jxl = o.png = false;
    const Value length = ev::getProperty(list.get(), "length");
    const uint32_t n = uint32_t(ev::toDouble(length));
    for (uint32_t i = 0; i < n; ++i) {
        const Value item = ev::getElement(list.get(), i);
        const std::string name = ev::isString(item) ? ev::toUtf8(item) : "";
        if (name == "jpeg") o.jpeg = true;
        else if (name == "webp") o.webp = true;
        else if (name == "jxl") o.jxl = true;
        else if (name == "png") o.png = true;
        else {
            ev::throwTypeError("optimizeImage: unknown format '" + name + "'");
            return false;
        }
    }
    return true;
}

Value imageOptimize(Value, std::span<const Value> a) {
    if (a.size() < 4) return ev::throwTypeError("optimizeImage(pixels, w, h, channels, { seen, formats }?)");
    ev::Persistent opts(a.size() > 4 ? a[4] : ev::undefined());
    Pixels p;
    if (!pixelsOf(a, "optimizeImage", p)) return ev::undefined();
    if (p.channels > 4) return ev::throwRangeError("optimizeImage: channels must be 1 to 4");
    OptimizeOptions o;
    if (ev::isObject(opts.get()) && (!getPropF64(opts.get(), "seen", &o.seen, 1) || !formatsOf(opts.get(), o))) return ev::undefined();
    if (!resolveViews({&p.view})) return ev::undefined();
    std::vector<OptimizedFile> files = optimize_image(p.view.data, p.w, p.h, p.channels, o);
    return hostArrayOf(files.size(), [&](size_t i) -> Value {
        OptimizedFile& f = files[i];
        ObjectBuilder b;
        b.set("format", f.format);
        b.set("quality", f.quality < 0 ? ev::null() : ev::fromDouble(f.quality));
        b.set("fullColour", f.full_colour);
        b.set("seen", f.seen);
        b.set("bytes", bytesValue(f.bytes));
        f.bytes = {};  // copied into the heap: let it go
        return b.get();
    });
}

Value imageEncodeAnimation(Value, std::span<const Value> a) {
    if (a.empty() || !ev::isObject(a[0])) return ev::throwTypeError("encodeAnimation({ width, height, frames, loopCount? }, 'png' or 'webp')");
    ev::Persistent given(a[0]);
    const std::string format = a.size() > 1 && ev::isString(a[1]) ? ev::toUtf8(a[1]) : "png";
    if (format != "png" && format != "webp") return ev::throwTypeError("encodeAnimation: unknown format '" + format + "'");
    Animation anim;
    int32_t loops = 0;
    if (!getPropI32(given.get(), "width", &anim.width, 0) || !getPropI32(given.get(), "height", &anim.height, 0) ||
        !getPropI32(given.get(), "loopCount", &loops, 0))
        return ev::undefined();
    if (anim.width < 1 || anim.height < 1) return ev::throwRangeError("encodeAnimation: width and height must be positive");
    const uint64_t bytes = satMul({uint64_t(anim.width), uint64_t(anim.height), 4});
    ev::Persistent frames(ev::getProperty(given.get(), "frames"));
    if (!ev::isArray(frames.get())) return ev::throwTypeError("encodeAnimation: frames must be an array");
    const Value length = ev::getProperty(frames.get(), "length");
    const uint32_t n = uint32_t(ev::toDouble(length));
    if (!n) return ev::throwRangeError("encodeAnimation: there are no frames");
    for (uint32_t i = 0; i < n; ++i) {
        ev::Persistent item(ev::getElement(frames.get(), i));
        if (!ev::isObject(item.get())) return ev::throwTypeError("encodeAnimation: frames must hold objects");
        AnimationFrame f;
        if (!getPropI32(item.get(), "delay", &f.delay_ms, 0)) return ev::undefined();
        const ev::TypedArrayInfo px = ev::typedArrayInfo(ev::getProperty(item.get(), "pixels"));
        if (!px.data || px.bytesPerElement != 1 || px.byteLength != bytes)
            return ev::throwTypeError("encodeAnimation: a frame's pixels must be a Uint8Array of width * height * 4");
        f.rgba.assign(px.data, px.data + px.byteLength);
        anim.frames.push_back(std::move(f));
    }
    std::vector<uint8_t> out;
    const bool ok = format == "png" ? encode_apng_memory(out, anim, loops) : encode_webp_animation_memory(out, anim, loops);
    if (!ok) return ev::throwRangeError("encodeAnimation: too large for the format");
    return bytesValue(out);
}

} // namespace

void installSmallOnto(Value imageObj) {
    ObjectBuilder b(imageObj);
    b.def("encodeSmall", 5, imageEncodeSmall);
    b.def("optimizeImage", 4, imageOptimize);
    b.def("encodeAnimation", 1, imageEncodeAnimation);
}

} // namespace broimage::api
