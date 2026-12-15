#include "broimage/ktx2.h"

#include "basisu_transcoder.h"

#include <limits>
#include <mutex>

namespace broimage {

namespace {

// The transcoder's global tables build once per process.
void ensureTranscoderInit() {
    static std::once_flag once;
    std::call_once(once, [] { basist::basisu_transcoder_init(); });
}

basist::transcoder_texture_format basisFormatOf(Ktx2Format f) {
    switch (f) {
        case Ktx2Format::BC1: return basist::transcoder_texture_format::cTFBC1_RGB;
        case Ktx2Format::BC3: return basist::transcoder_texture_format::cTFBC3_RGBA;
        case Ktx2Format::BC4: return basist::transcoder_texture_format::cTFBC4_R;
        case Ktx2Format::BC5: return basist::transcoder_texture_format::cTFBC5_RG;
        case Ktx2Format::BC7: return basist::transcoder_texture_format::cTFBC7_RGBA;
        default: return basist::transcoder_texture_format::cTFRGBA32;
    }
}

size_t blockBytesOf(Ktx2Format f) {
    switch (f) {
        case Ktx2Format::BC1:
        case Ktx2Format::BC4: return 8;
        default: return 16;  // BC3/BC5/BC7
    }
}

}  // namespace

Ktx2Image transcode_ktx2(const uint8_t* data, std::size_t size, Ktx2Format target) {
    ensureTranscoderInit();

    Ktx2Image out;
    if (!data || size == 0 || size > std::numeric_limits<uint32_t>::max()) {
        out.error = "ktx2: empty or oversized buffer";
        return out;
    }

    basist::ktx2_transcoder transcoder;
    if (!transcoder.init(data, static_cast<uint32_t>(size))) {
        out.error = "ktx2: not a KTX2 file (or unsupported payload)";
        return out;
    }
    if (!transcoder.start_transcoding()) {
        out.error = "ktx2: start_transcoding failed (corrupt or unsupported "
                    "supercompression)";
        return out;
    }

    out.width = static_cast<int>(transcoder.get_width());
    out.height = static_cast<int>(transcoder.get_height());
    out.layers = static_cast<int>(transcoder.get_layers() ? transcoder.get_layers() : 1);
    out.faces = static_cast<int>(transcoder.get_faces());
    out.hasAlpha = transcoder.get_has_alpha() != 0;
    out.srgb = transcoder.is_srgb();

    // BC1 asked of an image that carries alpha would silently drop it —
    // answer RGBA8 instead and let the caller see `format`.
    Ktx2Format format = target;
    if (format == Ktx2Format::BC1 && out.hasAlpha) format = Ktx2Format::RGBA8;
    out.format = format;

    const basist::transcoder_texture_format basisFormat = basisFormatOf(format);
    const uint32_t levelCount = transcoder.get_levels() ? transcoder.get_levels() : 1;
    constexpr uint32_t kMaxKtx2Levels = 32;
    constexpr uint32_t kMaxKtx2Side = 16384;
    constexpr uint64_t kMaxKtx2Bytes = 256ull * 1024ull * 1024ull;
    if (levelCount > kMaxKtx2Levels) {
        out.error = "ktx2: too many mip levels";
        return out;
    }
    uint64_t totalBytes = 0;

    for (uint32_t level = 0; level < levelCount; ++level) {
        basist::ktx2_image_level_info info;
        if (!transcoder.get_image_level_info(info, level, /*layer=*/0, /*face=*/0)) {
            out.error = "ktx2: level info unavailable";
            out.mips.clear();
            return out;
        }
        if (info.m_orig_width == 0 || info.m_orig_height == 0 ||
            info.m_orig_width > kMaxKtx2Side || info.m_orig_height > kMaxKtx2Side) {
            out.error = "ktx2: level dimensions exceed limit";
            out.mips.clear();
            return out;
        }

        Ktx2Level mip;
        mip.width = static_cast<int>(info.m_orig_width);
        mip.height = static_cast<int>(info.m_orig_height);

        uint64_t unitCount64 = 0;
        uint64_t levelBytes = 0;
        if (format == Ktx2Format::RGBA8) {
            unitCount64 = uint64_t(info.m_orig_width) * uint64_t(info.m_orig_height);
            levelBytes = unitCount64 * 4ull;
        } else {
            const uint64_t bw = (uint64_t(info.m_orig_width) + 3ull) / 4ull;
            const uint64_t bh = (uint64_t(info.m_orig_height) + 3ull) / 4ull;
            unitCount64 = bw * bh;
            levelBytes = unitCount64 * uint64_t(blockBytesOf(format));
        }
        if (unitCount64 > std::numeric_limits<uint32_t>::max() ||
            levelBytes > kMaxKtx2Bytes || totalBytes > kMaxKtx2Bytes - levelBytes) {
            out.error = "ktx2: transcoded image exceeds size limit";
            out.mips.clear();
            return out;
        }
        totalBytes += levelBytes;
        const uint32_t unitCount = static_cast<uint32_t>(unitCount64);
        mip.data.resize(static_cast<size_t>(levelBytes));

        if (!transcoder.transcode_image_level(level, /*layer=*/0, /*face=*/0,
                                              mip.data.data(), unitCount, basisFormat)) {
            out.error = "ktx2: transcode failed at level " + std::to_string(level);
            out.mips.clear();
            return out;
        }
        out.mips.push_back(std::move(mip));
    }

    return out;
}

}  // namespace broimage
