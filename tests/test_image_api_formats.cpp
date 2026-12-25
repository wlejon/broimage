// bro.image.encodeImage, readExr / encodeExr and readPsd / encodePsd from
// script: what is written is read back, and what is wrong throws.

#include "embed/embed.h"
#include "eval/eval.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

namespace ev = bronze::embed;

void fail(const std::string& what) {
    std::cerr << "  formats check failed: " << what << std::endl;
    std::exit(1);
}

} // namespace

void broimageTestFormats() {
    std::cout << "Checking bro.image.encodeImage, EXR and PSD..." << std::endl;
    const char* script = R"JS(
        (function() {
            const image = bro.image;
            const threw = (f) => { try { f(); return false; } catch (e) { return true; } };
            const rgb = new Uint8Array([1, 2, 3, 40, 50, 60]);
            for (const format of ['jxl', 'tiff', '.PPM', 'qoi', 'bmp', 'tga']) {
                const file = image.encodeImage(rgb, 2, 1, 3, format);
                const back = file && image.decodeOriented(file);
                if (!back || Array.from(back.pixels).join() !== '1,2,3,255,40,50,60,255') return format;
            }
            const deep = image.decodeU16(image.encodeImage(new Uint16Array([1000, 65535]), 2, 1, 1, 'jxl'));
            if (!deep || deep.pixels[0] !== 1000 || deep.pixels[4] !== 65535) return '16 bits';
            const light = image.decodeF32(image.encodeImage(new Float32Array([0.5, 2, 8]), 1, 1, 3, 'exr'));
            if (!light || Array.from(light.pixels).join() !== '0.5,2,8,1') return 'floats';
            if (image.encodeImage(rgb, 2, 1, 3, 'exr') !== null) return 'bytes as EXR';
            if (!threw(() => image.encodeImage(rgb, 2, 1, 3, 'xyz'))) return 'unknown format';
            if (!threw(() => image.encodeImage(rgb, 200, 1, 3, 'qoi'))) return 'too few pixels';

            const parts = [{ name: 'a', x: 3, width: 2, height: 1, compression: 'zips', channels: [
                { name: 'Z', type: 'float', data: new Float32Array([1.25, 7]) }, { name: 'id', type: 'uint', data: new Float32Array([4, 5]) }] },
                { name: 'b', width: 1, height: 1, channels: [{ name: 'R', data: new Float32Array([2]) }] }];
            const exr = image.readExr(image.encodeExr(parts, { tile: 16 }));
            if (!exr || exr.length !== 2 || exr[0].name !== 'a' || exr[0].x !== 3 || exr[0].compression !== 'zips') return 'EXR parts';
            if (exr[0].display.x !== 3 || exr[0].display.width !== 2) return 'EXR window';
            if (exr[0].channels[0].type !== 'float' || exr[0].channels[0].data[1] !== 7 || exr[0].channels[1].data[0] !== 4) return 'EXR channels';
            if (exr[1].channels[0].type !== 'half' || exr[1].channels[0].data[0] !== 2) return 'EXR second part';
            const sizes = image.readExr(image.encodeExr(parts, { tile: 16 }), { levels: true });
            if (sizes.length !== 2 || sizes[1].part !== 1 || sizes[1].levelX !== 0 || sizes[1].levelY !== 0 || sizes[1].channels[0].data[0] !== 2) return 'EXR levels';
            if (image.readExr(rgb) !== null) return 'EXR junk';
            if (!threw(() => image.encodeExr([{ width: 1, height: 1, channels: [] }]))) return 'EXR without channels';

            const doc = { width: 2, height: 1, layers: [
                { name: 'ground', width: 2, height: 1, pixels: new Uint8Array([9, 8, 7, 255, 6, 5, 4, 255]) },
                { name: 'top', x: 1, width: 1, height: 1, blend: 'screen', opacity: 0, visible: false, pixels: new Uint8Array([1, 2, 3, 4]),
                  mask: { x: 1, width: 1, height: 1, outside: 1, pixels: new Uint8Array([33]) } }] };
            const file = image.encodePsd(doc);
            const psd = image.readPsd(file);
            if (!psd || psd.width !== 2 || psd.depth !== 8 || psd.layers.length !== 2) return 'PSD';
            if (Array.from(psd.pixels).join() !== '9,8,7,255,6,5,4,255') return 'PSD merged ' + Array.from(psd.pixels).join();
            const top = psd.layers[1];
            if (top.name !== 'top' || top.kind !== 'pixels' || top.x !== 1 || top.blend !== 'screen' || top.opacity !== 0 || top.visible) return 'PSD layer';
            if (Array.from(top.pixels).join() !== '1,2,3,4' || top.mask.outside !== 1 || top.mask.pixels[0] !== 33) return 'PSD layer pixels';
            if (psd.layers[0].mask !== null) return 'PSD no mask';
            const names = image.readPsd(file, { pixels: false });
            if (names.pixels !== null || names.layers[0].pixels !== null || names.layers[0].width !== 2) return 'PSD names';
            if (image.readPsd(rgb) !== null) return 'PSD junk';
            if (!threw(() => image.encodePsd({ width: 2, height: 2, layers: [{ kind: 'group' }] }))) return 'PSD open group';
            return 'ok';
        })()
    )JS";
    ev::CallResult res = bronze::eval::evalScript(script);
    if (res.thrown) fail("threw: " + ev::toUtf8(res.value));
    const std::string got = ev::toUtf8(res.value);
    if (got != "ok") fail(got);
    std::cout << "  formats OK" << std::endl;
}
