// broimage_compare_files <file> <reference>...: decodes pairs of pictures and
// prints how far apart their RGBA bytes are. For checking a decoder against a
// file another program wrote.
#include "broimage/decode.h"

#include <cstdio>
#include <cstdlib>
#include <string>

int main(int argc, char** argv) {
    int bad = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        broimage::Image a, b;
        std::string error;
        if (!broimage::decode_file(argv[i], a, &error)) { std::printf("%s: %s\n", argv[i], error.c_str()); ++bad; continue; }
        if (!broimage::decode_file(argv[i + 1], b, &error)) { std::printf("%s: %s\n", argv[i + 1], error.c_str()); ++bad; continue; }
        if (a.width != b.width || a.height != b.height || a.pixels.size() != b.pixels.size()) {
            std::printf("%s: %dx%d, reference %dx%d\n", argv[i], a.width, a.height, b.width, b.height);
            ++bad;
            continue;
        }
        double sum = 0;
        int most = 0;
        std::size_t off = 0;
        for (std::size_t k = 0; k < a.pixels.size(); ++k) {
            const int d = std::abs(int(a.pixels[k]) - int(b.pixels[k]));
            sum += d;
            if (d > most) { most = d; off = k; }
        }
        std::printf("%s: %dx%d mean %.4f most %d at %zu,%zu channel %zu\n", argv[i], a.width, a.height, sum / double(a.pixels.size()), most,
                    (off / 4) % std::size_t(a.width), (off / 4) / std::size_t(a.width), off % 4);
    }
    return bad;
}
