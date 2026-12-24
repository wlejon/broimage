#include "broimage/encode.h"

#include "file_bytes.h"

#include <stb_image_write.h>

#include <cstdint>
#include <string>
#include <vector>

namespace broimage {

namespace {

struct MemSink {
    std::vector<uint8_t>* out;
};

void mem_write_cb(void* ctx, void* data, int size) {
    auto* sink = static_cast<MemSink*>(ctx);
    const uint8_t* p = static_cast<const uint8_t*>(data);
    sink->out->insert(sink->out->end(), p, p + size);
}

} // namespace

bool encode_png_file(const std::string& path,
                     const uint8_t* pixels, int width, int height, int channels,
                     int stride_bytes) {
    std::vector<uint8_t> bytes;
    return encode_png_memory(bytes, pixels, width, height, channels, stride_bytes) &&
           detail::write_file_bytes(path, bytes);
}

bool encode_jpeg_file(const std::string& path,
                      const uint8_t* pixels, int width, int height, int channels,
                      int quality) {
    std::vector<uint8_t> bytes;
    return encode_jpeg_memory(bytes, pixels, width, height, channels, quality) &&
           detail::write_file_bytes(path, bytes);
}

bool encode_jpeg_memory(std::vector<uint8_t>& out,
                        const uint8_t* pixels, int width, int height, int channels,
                        int quality) {
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;
    out.clear();
    MemSink sink{ &out };
    return stbi_write_jpg_to_func(&mem_write_cb, &sink,
                                  width, height, channels, pixels,
                                  quality) != 0;
}

} // namespace broimage
