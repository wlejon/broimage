// bro.image.encodeSmall, optimizeImage and encodeAnimation from script: what is
// written is read back, and what is wrong throws.

#include "embed/embed.h"
#include "eval/eval.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

namespace ev = bronze::embed;

void fail(const std::string& what) {
    std::cerr << "  small files check failed: " << what << std::endl;
    std::exit(1);
}

} // namespace

void broimageTestSmall() {
    std::cout << "Checking bro.image.encodeSmall, optimizeImage and encodeAnimation..." << std::endl;
    const char* script = R"JS(
        (function() {
            const image = bro.image;
            const threw = (f) => { try { f(); return false; } catch (e) { return true; } };
            const w = 40, h = 24, rgb = new Uint8Array(w * h * 3);
            for (let i = 0; i < w * h; i++) {
                rgb[i * 3] = 60 + (i % w) * 3;
                rgb[i * 3 + 1] = 90 + ((i / w) | 0) * 4;
                rgb[i * 3 + 2] = 120;
            }
            const worst = (bytes) => {
                const back = image.decodeOriented(bytes);
                if (!back || back.width !== w || back.height !== h) return 999;
                let most = 0;
                for (let i = 0; i < w * h; i++)
                    for (let c = 0; c < 3; c++) most = Math.max(most, Math.abs(back.pixels[i * 4 + c] - rgb[i * 3 + c]));
                return most;
            };
            for (const format of ['png', 'webp', 'jxl'])
                if (worst(image.encodeSmall(rgb, w, h, 3, format)) !== 0) return format + ' without loss';
            for (const format of ['jpeg', 'webp', 'jxl']) {
                const far = worst(image.encodeSmall(rgb, w, h, 3, format, { quality: 90, fullColour: true }));
                if (far > 40) return format + ' lossy, off by ' + far;
            }
            if (!threw(() => image.encodeSmall(rgb, w, h, 3, 'png', { quality: 50 }))) return 'PNG with a quality';
            if (!threw(() => image.encodeSmall(rgb, w, h, 3, 'jpeg', { quality: 101 }))) return 'quality of 101';
            if (!threw(() => image.encodeSmall(rgb, w, h, 3, 'gif'))) return 'unknown format';
            if (!threw(() => image.encodeSmall(rgb, w, 1000, 3, 'png'))) return 'too few pixels';

            const files = image.optimizeImage(rgb, w, h, 3, { seen: 1, formats: ['jpeg', 'png'] });
            if (files.length !== 2) return 'optimized files: ' + files.length;
            if (files[0].bytes.length > files[1].bytes.length) return 'order';
            for (const f of files) {
                if (f.format !== 'jpeg' && f.format !== 'png') return 'format ' + f.format;
                if ((f.quality === null) !== (f.format === 'png')) return 'quality of ' + f.format;
                if (f.seen > 1 || worst(f.bytes) === 999) return 'optimized ' + f.format;
            }
            const exact = image.optimizeImage(rgb, w, h, 3, { seen: 0 });
            if (exact.length !== 3 || exact.some(f => f.quality !== null || worst(f.bytes) !== 0)) return 'without loss';
            if (!threw(() => image.optimizeImage(rgb, w, h, 3, { formats: ['gif'] }))) return 'unknown format to optimize';

            const frames = [0, 1, 2].map(k => {
                const pixels = new Uint8Array(5 * 4 * 4).fill(255);
                pixels[k * 4 + 1] = 10 + k;
                return { pixels, delay: 50 + k };
            });
            for (const format of ['png', 'webp']) {
                const back = image.decodeFrames(image.encodeAnimation({ width: 5, height: 4, frames, loopCount: 3 }, format));
                if (!back || back.frames.length !== 3 || back.width !== 5) return 'animated ' + format;
                for (let k = 0; k < 3; k++) {
                    if (back.frames[k].delay !== 50 + k) return 'delay in ' + format;
                    if (back.frames[k].pixels.join() !== frames[k].pixels.join()) return 'frame ' + k + ' in ' + format;
                }
            }
            if (!threw(() => image.encodeAnimation({ width: 5, height: 4, frames: [] }))) return 'no frames';
            if (!threw(() => image.encodeAnimation({ width: 6, height: 4, frames }))) return 'frames of another size';
            return 'ok';
        })()
    )JS";
    ev::CallResult res = bronze::eval::evalScript(script);
    if (res.thrown) fail("threw: " + ev::toUtf8(res.value));
    const std::string got = ev::toUtf8(res.value);
    if (got != "ok") fail(got);
    std::cout << "  small files OK" << std::endl;
}
