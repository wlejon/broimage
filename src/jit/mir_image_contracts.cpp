#include "broimage/jit/mir_image_kernels.h"

namespace broimage::jit {

brass::verify::GpuKernelContract mir_image_kernel_contract(MirKernelKind kind) {
    brass::verify::GpuKernelContract c;
    c.local_size_x = 64;
    switch (kind) {
        case MirKernelKind::AffineClampF32:
            c.buffers = {
                {0, 0, 2, 4, 4, -1, -1, 1},
                {1, 0, 2, 4, 4, -1, -1, 1},
            };
            c.param_constraints = {{2, UINT32_MAX, 1, 0}};
            break;
        case MirKernelKind::RgbToGrayF32:
            c.buffers = {
                {0, 0, 2, 4, 4, 3, -1, 3},
                {1, 0, 2, 4, 4, 3, -1, 1},
            };
            c.param_constraints = {
                {2, UINT32_MAX, 1, 0},
                {3, UINT32_MAX, 1, 0},
            };
            break;
        case MirKernelKind::ChwNormalizeF32:
            c.buffers = {
                {0, 0, 2, 4, 4, 3, -1, 3},
                {1, 0, 2, 4, 4, 3, -1, 3},
            };
            c.param_constraints = {
                {2, UINT32_MAX, 1, 0},
                {3, UINT32_MAX, 1, 0},
            };
            break;
        case MirKernelKind::SeparableBlurHF32:
        case MirKernelKind::SeparableBlurVF32:
            c.buffers = {
                {0, 0, 3, 4, 4, 4, -1, 1},
                {1, 0, 3, 4, 4, 4, -1, 1},
                {2, 0, 5, 4, 4, -1, -1, 2, 1},
            };
            c.param_constraints = {
                {3, UINT32_MAX, 1, 0},
                {4, UINT32_MAX, 1, 0},
                {5, UINT32_MAX, 0, 0},
            };
            break;
        case MirKernelKind::BilinearResizeF32:
            c.buffers = {
                {0, 0, 2, 4, 4, 3, -1, 1},
                {1, 0, 4, 4, 4, 5, -1, 1},
            };
            c.param_constraints = {
                {2, UINT32_MAX, 1, 0},
                {3, UINT32_MAX, 1, 0},
                {4, UINT32_MAX, 1, 0},
                {5, UINT32_MAX, 1, 0},
            };
            break;
    }
    return c;
}

} // namespace broimage::jit
