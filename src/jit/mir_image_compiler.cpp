#include "broimage/jit/mir_image_kernels.h"

#include <brass/cache/artifact_cache.hpp>
#include <brass/cache/native_module_cache.hpp>
#include <brass/gpu/vulkan_driver.hpp>
#include <brass/mir/gpu_opt.hpp>
#include <brass/target/host_cpu.hpp>
#include <brass/target/target.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace broimage::jit {

namespace {

constexpr uint32_t kGpuBlockSizeX = 64;

const char* default_mir_kernel_name(MirKernelKind kind, MirExecTarget target) {
    const bool gpu = (target == MirExecTarget::Gpu);
    switch (kind) {
        case MirKernelKind::AffineClampF32:
            return gpu ? "mir_affine_clamp_f32_gpu" : "mir_affine_clamp_f32_cpu";
        case MirKernelKind::RgbToGrayF32:
            return gpu ? "mir_rgb_to_gray_f32_gpu" : "mir_rgb_to_gray_f32_cpu";
        case MirKernelKind::ChwNormalizeF32:
            return gpu ? "mir_chw_normalize_f32_gpu" : "mir_chw_normalize_f32_cpu";
        case MirKernelKind::SeparableBlurHF32:
            return gpu ? "mir_separable_blur_h_f32_gpu" : "mir_separable_blur_h_f32_cpu";
        case MirKernelKind::SeparableBlurVF32:
            return gpu ? "mir_separable_blur_v_f32_gpu" : "mir_separable_blur_v_f32_cpu";
        case MirKernelKind::BilinearResizeF32:
            return gpu ? "mir_bilinear_resize_f32_gpu" : "mir_bilinear_resize_f32_cpu";
    }
    return "mir_image_kernel";
}

brass::cache::ArtifactCache& mir_artifact_store() {
    static constexpr uint64_t kMaxBytes = 64ULL * 1024 * 1024;
    static auto* store = new brass::cache::ArtifactCache(
        brass::cache::default_cache_dir("broimage", "mir_kernels", "BROIMAGE_CACHE_DIR"),
        kMaxBytes);
    return *store;
}

brass::cache::NativeModuleCache& mir_native_cache() {
    static auto* cache = new brass::cache::NativeModuleCache(mir_artifact_store());
    return *cache;
}

brass::codegen::KernelOptions make_cpu_simd_options() {
    brass::codegen::KernelOptions opts;
    opts.opt_level = 2;
    opts.enable_optimizations = true;
    opts.enable_sroa = true;
    opts.enable_bce = true;
    opts.enable_smt_guard_elim = true;
    opts.enable_superopt = false;
    opts.enable_avx2 = brass::host_has_avx2();
    opts.enable_fma = brass::host_has_fma();
    opts.enable_fp_reassociation = true;
    opts.enable_vectorize = true;
    opts.enable_slp = true;
    opts.enable_unroll = true;
    opts.unroll_factor = 4;
    opts.enable_parallel = false;
    opts.enable_ftz_daz = true;
    return opts;
}

std::mutex& vk_module_cache_mutex() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<uint8_t, std::shared_ptr<brass::gpu::VulkanModule>>& vk_module_cache() {
    static std::unordered_map<uint8_t, std::shared_ptr<brass::gpu::VulkanModule>> cache;
    return cache;
}

std::shared_ptr<brass::gpu::VulkanModule> get_or_load_vulkan_module(
    MirKernelKind kind,
    const brass::target::SpirvKernel& kernel
) {
    const uint8_t key = static_cast<uint8_t>(kind);
    {
        std::lock_guard<std::mutex> lock(vk_module_cache_mutex());
        auto it = vk_module_cache().find(key);
        if (it != vk_module_cache().end() && it->second && it->second->valid()) {
            return it->second;
        }
    }
    std::string err;
    auto loaded = std::make_shared<brass::gpu::VulkanModule>(brass::gpu::VulkanModule::load(kernel, &err));
    if (!loaded->valid()) return nullptr;
    std::lock_guard<std::mutex> lock(vk_module_cache_mutex());
    auto [it, inserted] = vk_module_cache().emplace(key, std::move(loaded));
    return it->second;
}

bool launch_vulkan_1d(
    MirKernelKind kind,
    const brass::target::SpirvKernel& kernel,
    uint32_t total_items,
    const std::vector<brass::gpu::VulkanArg>& args
) {
    if (total_items == 0) return true;
    auto mod = get_or_load_vulkan_module(kind, kernel);
    if (!mod || !mod->valid()) return false;
    brass::gpu::VulkanDispatch dispatch;
    dispatch.block[0] = kGpuBlockSizeX;
    dispatch.block[1] = 1;
    dispatch.block[2] = 1;
    dispatch.grid[0] = (total_items + kGpuBlockSizeX - 1u) / kGpuBlockSizeX;
    dispatch.grid[1] = 1;
    dispatch.grid[2] = 1;
    std::string err;
    return mod->launch(dispatch, args, &err);
}

bool validate_dispatch(MirKernelKind kind, std::span<const brass::verify::GpuDispatchArg> args) {
    return brass::verify::validate_gpu_dispatch_contract(mir_image_kernel_contract(kind), args);
}

} // namespace

MirImageKernelCompiler& MirImageKernelCompiler::instance() {
    static MirImageKernelCompiler s_instance;
    return s_instance;
}

bool MirImageKernelCompiler::is_cpu_supported() {
    return brass::Target::host().is_x64() || brass::Target::host().is_aarch64();
}

bool MirImageKernelCompiler::is_gpu_vulkan_available() {
    return brass::gpu::vulkan_available();
}

void MirImageKernelCompiler::clear_cache() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cpu_cache_.clear();
        spirv_cache_.clear();
    }
    {
        std::lock_guard<std::mutex> lock(vk_module_cache_mutex());
        vk_module_cache().clear();
    }
}

size_t MirImageKernelCompiler::cpu_cache_size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return cpu_cache_.size();
}

size_t MirImageKernelCompiler::gpu_cache_size() {
    std::lock_guard<std::mutex> lock(mutex_);
    return spirv_cache_.size();
}

template <typename FnPtr>
FnPtr MirImageKernelCompiler::get_or_compile_cpu(MirKernelKind kind) {
    if (!is_cpu_supported()) return nullptr;
    const uint8_t key = static_cast<uint8_t>(kind);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = cpu_cache_.find(key);
        if (it != cpu_cache_.end() && it->second.is_valid()) {
            return it->second.as<FnPtr>();
        }
    }

    const char* name = default_mir_kernel_name(kind, MirExecTarget::CpuSimd);
    const brass::codegen::KernelOptions opts = make_cpu_simd_options();

    brass::cache::KeyBuilder kb("broimage.mir-cpu/1");
    kb.add_brass_codegen()
      .add("name", name)
      .add_u64("kind", static_cast<uint64_t>(kind))
      .add_u64("opt_level", static_cast<uint64_t>(opts.opt_level))
      .add_bool("avx2", opts.enable_avx2)
      .add_bool("fma", opts.enable_fma)
      .add_bool("ftz_daz", opts.enable_ftz_daz);

    brass::cache::NativeOptions nopts;
    nopts.key_by_codegen = true;
    brass::codegen::KernelFunction kfn;
    std::string cache_err;
    auto native_mod = mir_native_cache().get_or_build_object(
        kb.finish(),
        [&](brass::object::ObjectFile& obj, std::string& err) -> bool {
            brass::Module mod(name);
            if (!build_mir_image_kernel(mod, kind, MirExecTarget::CpuSimd, name)) {
                err = "failed to build MIR image kernel";
                return false;
            }
            brass::codegen::KernelJit jit(opts);
            obj = jit.compile_object(mod);
            return true;
        },
        nopts,
        &cache_err);
    if (native_mod) {
        if (void* sym = native_mod->symbol(name)) {
            kfn = brass::codegen::KernelFunction::from_owner(name, sym, 0, std::move(native_mod));
        }
    }
    if (!kfn.is_valid()) {
        brass::Module mod(name);
        if (!build_mir_image_kernel(mod, kind, MirExecTarget::CpuSimd, name)) return nullptr;
        brass::codegen::KernelJit jit(opts);
        kfn = jit.compile(mod, name);
        if (!kfn.is_valid()) return nullptr;
    }

    FnPtr ptr = kfn.as<FnPtr>();
    std::lock_guard<std::mutex> lock(mutex_);
    cpu_cache_[key] = std::move(kfn);
    return ptr;
}

const brass::target::SpirvKernel* MirImageKernelCompiler::get_or_compile_spirv(MirKernelKind kind) {
    const uint8_t key = static_cast<uint8_t>(kind);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = spirv_cache_.find(key);
        if (it != spirv_cache_.end()) {
            return &it->second;
        }
    }

    const char* name = default_mir_kernel_name(kind, MirExecTarget::Gpu);
    const brass::cache::CacheKey spv_key = brass::cache::KeyBuilder("broimage.mir-spirv/1")
        .add_brass_gpu_codegen()
        .add("name", name)
        .add_u64("kind", static_cast<uint64_t>(kind))
        .add_u64("block_x", kGpuBlockSizeX)
        .finish();

    if (auto art = mir_artifact_store().get(spv_key)) {
        brass::target::SpirvKernel cached;
        if (brass::target::deserialize_spirv_kernel(art->bytes("spirv"), cached) && !cached.words.empty()) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto [it, inserted] = spirv_cache_.emplace(key, std::move(cached));
            (void)inserted;
            return &it->second;
        }
    }

    brass::Module mod(name);
    brass::Function* fn = build_mir_image_kernel(mod, kind, MirExecTarget::Gpu, name);
    if (!fn) return nullptr;

    const brass::verify::GpuKernelContract contract = mir_image_kernel_contract(kind);
    brass::GpuOptOptions gopt;
    gopt.opt_level = 2;
    gopt.enable_fma = true;
    gopt.enable_load_coalesce = true;
    gopt.enable_proof_guided_opt = true;
    gopt.contract = &contract;
    brass::optimize_gpu_function(*fn, mod, gopt);

    brass::DiagnosticReporter diag;
    if (!brass::verify_gpu_portability(*fn, {}, &diag)) {
        return nullptr;
    }

    brass::target::SpirvOptions spv_opts;
    spv_opts.stage = brass::target::SpirvStage::Compute;
    spv_opts.local_size_x = kGpuBlockSizeX;
    brass::target::SpirvKernel spv = brass::target::SpirvTarget::compile(*fn, spv_opts);
    if (spv.words.empty()) return nullptr;

    const std::vector<uint8_t> blob = brass::target::serialize_spirv_kernel(spv);
    if (!blob.empty()) {
        mir_artifact_store().put(spv_key, {brass::cache::BlobRef("spirv", blob)});
    }

    std::lock_guard<std::mutex> lock(mutex_);
    auto [it, inserted] = spirv_cache_.emplace(key, std::move(spv));
    (void)inserted;
    return &it->second;
}

bool MirImageKernelCompiler::execute_affine_clamp_f32_cpu(
    const float* src, float* dst, int width, int height, int channels,
    float alpha, float beta, float clamp_lo, float clamp_hi
) {
    if (!src || !dst || width <= 0 || height <= 0 || channels <= 0) return false;
    auto fn = get_or_compile_cpu<MirAffineClampF32Fn>(MirKernelKind::AffineClampF32);
    if (!fn) return false;
    const int32_t total = static_cast<int32_t>(width) * height * channels;
    fn(src, dst, total, alpha, beta, clamp_lo, clamp_hi);
    return true;
}

bool MirImageKernelCompiler::execute_rgb_to_gray_f32_cpu(
    const float* src_rgb, float* dst_gray, int width, int height
) {
    if (!src_rgb || !dst_gray || width <= 0 || height <= 0) return false;
    auto fn = get_or_compile_cpu<MirRgbToGrayF32Fn>(MirKernelKind::RgbToGrayF32);
    if (!fn) return false;
    fn(src_rgb, dst_gray, width, height);
    return true;
}

bool MirImageKernelCompiler::execute_chw_normalize_f32_cpu(
    const float* src_chw, float* dst_chw, int width, int height,
    const float mean[3], const float std_dev[3]
) {
    if (!src_chw || !dst_chw || width <= 0 || height <= 0) return false;
    const float def_m[3] = {0.0f, 0.0f, 0.0f};
    const float def_s[3] = {1.0f, 1.0f, 1.0f};
    const float* m = mean ? mean : def_m;
    const float* s = std_dev ? std_dev : def_s;
    const float inv_s[3] = {
        s[0] != 0.0f ? (1.0f / s[0]) : 0.0f,
        s[1] != 0.0f ? (1.0f / s[1]) : 0.0f,
        s[2] != 0.0f ? (1.0f / s[2]) : 0.0f,
    };
    auto fn = get_or_compile_cpu<MirChwNormalizeF32Fn>(MirKernelKind::ChwNormalizeF32);
    if (!fn) return false;
    fn(src_chw, dst_chw, width, height, m[0], m[1], m[2], inv_s[0], inv_s[1], inv_s[2]);
    return true;
}

bool MirImageKernelCompiler::execute_separable_blur_1d_f32_cpu(
    const float* src, float* dst, const float* weights,
    int width, int height, int radius, bool horizontal
) {
    if (!src || !dst || !weights || width <= 0 || height <= 0 || radius < 0) return false;
    const MirKernelKind kind = horizontal ? MirKernelKind::SeparableBlurHF32
                                          : MirKernelKind::SeparableBlurVF32;
    auto fn = get_or_compile_cpu<MirSeparableBlur1DF32Fn>(kind);
    if (!fn) return false;
    fn(src, dst, weights, width, height, radius);
    return true;
}

bool MirImageKernelCompiler::execute_separable_blur_f32_cpu(
    const float* src, float* dst, const float* weights,
    int width, int height, int radius
) {
    if (!src || !dst || !weights || width <= 0 || height <= 0 || radius < 0) return false;
    std::vector<float> tmp(static_cast<size_t>(width) * height);
    return execute_separable_blur_1d_f32_cpu(src, tmp.data(), weights, width, height, radius, true) &&
           execute_separable_blur_1d_f32_cpu(tmp.data(), dst, weights, width, height, radius, false);
}

bool MirImageKernelCompiler::execute_bilinear_resize_f32_cpu(
    const float* src, int src_w, int src_h,
    float* dst, int dst_w, int dst_h
) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    auto fn = get_or_compile_cpu<MirBilinearResizeF32Fn>(MirKernelKind::BilinearResizeF32);
    if (!fn) return false;
    fn(src, dst, src_w, src_h, dst_w, dst_h);
    return true;
}

bool MirImageKernelCompiler::execute_affine_clamp_f32_gpu(
    const float* src, float* dst, int width, int height, int channels,
    float alpha, float beta, float clamp_lo, float clamp_hi
) {
    if (!src || !dst || width <= 0 || height <= 0 || channels <= 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const auto* spv = get_or_compile_spirv(MirKernelKind::AffineClampF32);
    if (!spv) return false;

    const size_t total = static_cast<size_t>(width) * height * channels;
    const size_t bytes = total * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(bytes);
    if (!d_src.valid() || !d_dst.valid() || !d_src.upload(src, bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(bytes),
        brass::verify::GpuDispatchArg::buffer(bytes),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(total)),
    };
    if (!validate_dispatch(MirKernelKind::AffineClampF32, cargs)) return false;

    if (!launch_vulkan_1d(
            MirKernelKind::AffineClampF32, *spv, static_cast<uint32_t>(total),
            {d_src, d_dst, static_cast<int32_t>(total), alpha, beta, clamp_lo, clamp_hi})) {
        return false;
    }
    return d_dst.download(dst, bytes);
}

bool MirImageKernelCompiler::execute_rgb_to_gray_f32_gpu(
    const float* src_rgb, float* dst_gray, int width, int height
) {
    if (!src_rgb || !dst_gray || width <= 0 || height <= 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const auto* spv = get_or_compile_spirv(MirKernelKind::RgbToGrayF32);
    if (!spv) return false;

    const size_t total = static_cast<size_t>(width) * height;
    const size_t src_bytes = total * 3 * sizeof(float);
    const size_t dst_bytes = total * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(src_bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(dst_bytes);
    if (!d_src.valid() || !d_dst.valid() || !d_src.upload(src_rgb, src_bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(src_bytes),
        brass::verify::GpuDispatchArg::buffer(dst_bytes),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(width)),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(height)),
    };
    if (!validate_dispatch(MirKernelKind::RgbToGrayF32, cargs)) return false;

    if (!launch_vulkan_1d(
            MirKernelKind::RgbToGrayF32, *spv, static_cast<uint32_t>(total),
            {d_src, d_dst, static_cast<int32_t>(width), static_cast<int32_t>(height)})) {
        return false;
    }
    return d_dst.download(dst_gray, dst_bytes);
}

bool MirImageKernelCompiler::execute_chw_normalize_f32_gpu(
    const float* src_chw, float* dst_chw, int width, int height,
    const float mean[3], const float std_dev[3]
) {
    if (!src_chw || !dst_chw || width <= 0 || height <= 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const auto* spv = get_or_compile_spirv(MirKernelKind::ChwNormalizeF32);
    if (!spv) return false;

    const float def_m[3] = {0.0f, 0.0f, 0.0f};
    const float def_s[3] = {1.0f, 1.0f, 1.0f};
    const float* m = mean ? mean : def_m;
    const float* s = std_dev ? std_dev : def_s;
    const float inv_s[3] = {
        s[0] != 0.0f ? (1.0f / s[0]) : 0.0f,
        s[1] != 0.0f ? (1.0f / s[1]) : 0.0f,
        s[2] != 0.0f ? (1.0f / s[2]) : 0.0f,
    };

    const size_t plane = static_cast<size_t>(width) * height;
    const size_t bytes = plane * 3 * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(bytes);
    if (!d_src.valid() || !d_dst.valid() || !d_src.upload(src_chw, bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(bytes),
        brass::verify::GpuDispatchArg::buffer(bytes),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(width)),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(height)),
    };
    if (!validate_dispatch(MirKernelKind::ChwNormalizeF32, cargs)) return false;

    if (!launch_vulkan_1d(
            MirKernelKind::ChwNormalizeF32, *spv, static_cast<uint32_t>(plane),
            {d_src, d_dst, static_cast<int32_t>(width), static_cast<int32_t>(height),
             m[0], m[1], m[2], inv_s[0], inv_s[1], inv_s[2]})) {
        return false;
    }
    return d_dst.download(dst_chw, bytes);
}

bool MirImageKernelCompiler::execute_separable_blur_1d_f32_gpu(
    const float* src, float* dst, const float* weights,
    int width, int height, int radius, bool horizontal
) {
    if (!src || !dst || !weights || width <= 0 || height <= 0 || radius < 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const MirKernelKind kind = horizontal ? MirKernelKind::SeparableBlurHF32
                                          : MirKernelKind::SeparableBlurVF32;
    const auto* spv = get_or_compile_spirv(kind);
    if (!spv) return false;

    const size_t total = static_cast<size_t>(width) * height;
    const size_t img_bytes = total * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(radius * 2 + 1) * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(img_bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(img_bytes);
    brass::gpu::VulkanBuffer d_weights = brass::gpu::VulkanBuffer::alloc(w_bytes);
    if (!d_src.valid() || !d_dst.valid() || !d_weights.valid()) return false;
    if (!d_src.upload(src, img_bytes) || !d_weights.upload(weights, w_bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(img_bytes), brass::verify::GpuDispatchArg::buffer(img_bytes),
        brass::verify::GpuDispatchArg::buffer(w_bytes), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(width)),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(height)), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(radius)),
    };
    if (!validate_dispatch(kind, cargs)) return false;

    if (!launch_vulkan_1d(
            kind, *spv, static_cast<uint32_t>(total),
            {d_src, d_dst, d_weights,
             static_cast<int32_t>(width), static_cast<int32_t>(height), static_cast<int32_t>(radius)})) {
        return false;
    }
    return d_dst.download(dst, img_bytes);
}

bool MirImageKernelCompiler::execute_separable_blur_f32_gpu(
    const float* src, float* dst, const float* weights,
    int width, int height, int radius
) {
    if (!src || !dst || !weights || width <= 0 || height <= 0 || radius < 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const auto* spv_h = get_or_compile_spirv(MirKernelKind::SeparableBlurHF32);
    const auto* spv_v = get_or_compile_spirv(MirKernelKind::SeparableBlurVF32);
    if (!spv_h || !spv_v) return false;

    const size_t total = static_cast<size_t>(width) * height;
    const size_t img_bytes = total * sizeof(float);
    const size_t w_bytes = static_cast<size_t>(radius * 2 + 1) * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(img_bytes);
    brass::gpu::VulkanBuffer d_tmp = brass::gpu::VulkanBuffer::alloc(img_bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(img_bytes);
    brass::gpu::VulkanBuffer d_weights = brass::gpu::VulkanBuffer::alloc(w_bytes);
    if (!d_src.valid() || !d_tmp.valid() || !d_dst.valid() || !d_weights.valid()) return false;
    if (!d_src.upload(src, img_bytes) || !d_weights.upload(weights, w_bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(img_bytes), brass::verify::GpuDispatchArg::buffer(img_bytes),
        brass::verify::GpuDispatchArg::buffer(w_bytes), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(width)),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(height)), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(radius)),
    };
    if (!validate_dispatch(MirKernelKind::SeparableBlurHF32, cargs) ||
        !validate_dispatch(MirKernelKind::SeparableBlurVF32, cargs)) return false;

    if (!launch_vulkan_1d(
            MirKernelKind::SeparableBlurHF32, *spv_h, static_cast<uint32_t>(total),
            {d_src, d_tmp, d_weights,
             static_cast<int32_t>(width), static_cast<int32_t>(height), static_cast<int32_t>(radius)})) {
        return false;
    }
    if (!launch_vulkan_1d(
            MirKernelKind::SeparableBlurVF32, *spv_v, static_cast<uint32_t>(total),
            {d_tmp, d_dst, d_weights,
             static_cast<int32_t>(width), static_cast<int32_t>(height), static_cast<int32_t>(radius)})) {
        return false;
    }
    return d_dst.download(dst, img_bytes);
}

bool MirImageKernelCompiler::execute_bilinear_resize_f32_gpu(
    const float* src, int src_w, int src_h,
    float* dst, int dst_w, int dst_h
) {
    if (!src || !dst || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return false;
    if (!is_gpu_vulkan_available()) return false;
    const auto* spv = get_or_compile_spirv(MirKernelKind::BilinearResizeF32);
    if (!spv) return false;

    const size_t src_bytes = static_cast<size_t>(src_w) * src_h * sizeof(float);
    const size_t dst_total = static_cast<size_t>(dst_w) * dst_h;
    const size_t dst_bytes = dst_total * sizeof(float);
    brass::gpu::VulkanBuffer d_src = brass::gpu::VulkanBuffer::alloc(src_bytes);
    brass::gpu::VulkanBuffer d_dst = brass::gpu::VulkanBuffer::alloc(dst_bytes);
    if (!d_src.valid() || !d_dst.valid() || !d_src.upload(src, src_bytes)) return false;
    const brass::verify::GpuDispatchArg cargs[] = {
        brass::verify::GpuDispatchArg::buffer(src_bytes), brass::verify::GpuDispatchArg::buffer(dst_bytes),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(src_w)), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(src_h)),
        brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(dst_w)), brass::verify::GpuDispatchArg::scalar(static_cast<uint64_t>(dst_h)),
    };
    if (!validate_dispatch(MirKernelKind::BilinearResizeF32, cargs)) return false;

    if (!launch_vulkan_1d(
            MirKernelKind::BilinearResizeF32, *spv, static_cast<uint32_t>(dst_total),
            {d_src, d_dst,
             static_cast<int32_t>(src_w), static_cast<int32_t>(src_h),
             static_cast<int32_t>(dst_w), static_cast<int32_t>(dst_h)})) {
        return false;
    }
    return d_dst.download(dst, dst_bytes);
}

} // namespace broimage::jit

namespace broimage {

bool mir_affine_clamp_f32(
    const float* src, float* dst, int width, int height, int channels,
    float alpha, float beta, float clamp_lo, float clamp_hi, bool prefer_gpu
) {
    auto& c = jit::MirImageKernelCompiler::instance();
    if (prefer_gpu && jit::MirImageKernelCompiler::is_gpu_vulkan_available()) {
        if (c.execute_affine_clamp_f32_gpu(src, dst, width, height, channels, alpha, beta, clamp_lo, clamp_hi)) {
            return true;
        }
    }
    return c.execute_affine_clamp_f32_cpu(src, dst, width, height, channels, alpha, beta, clamp_lo, clamp_hi);
}

bool mir_rgb_to_gray_f32(
    const float* src_rgb, float* dst_gray, int width, int height, bool prefer_gpu
) {
    auto& c = jit::MirImageKernelCompiler::instance();
    if (prefer_gpu && jit::MirImageKernelCompiler::is_gpu_vulkan_available()) {
        if (c.execute_rgb_to_gray_f32_gpu(src_rgb, dst_gray, width, height)) {
            return true;
        }
    }
    return c.execute_rgb_to_gray_f32_cpu(src_rgb, dst_gray, width, height);
}

bool mir_chw_normalize_f32(
    const float* src_chw, float* dst_chw, int width, int height,
    const float mean[3], const float std_dev[3], bool prefer_gpu
) {
    auto& c = jit::MirImageKernelCompiler::instance();
    if (prefer_gpu && jit::MirImageKernelCompiler::is_gpu_vulkan_available()) {
        if (c.execute_chw_normalize_f32_gpu(src_chw, dst_chw, width, height, mean, std_dev)) {
            return true;
        }
    }
    return c.execute_chw_normalize_f32_cpu(src_chw, dst_chw, width, height, mean, std_dev);
}

bool mir_separable_blur_f32(
    const float* src, float* dst, int width, int height,
    const float* weights, int radius, bool prefer_gpu
) {
    auto& c = jit::MirImageKernelCompiler::instance();
    if (prefer_gpu && jit::MirImageKernelCompiler::is_gpu_vulkan_available()) {
        if (c.execute_separable_blur_f32_gpu(src, dst, weights, width, height, radius)) {
            return true;
        }
    }
    return c.execute_separable_blur_f32_cpu(src, dst, weights, width, height, radius);
}

bool mir_bilinear_resize_f32(
    const float* src, int src_w, int src_h,
    float* dst, int dst_w, int dst_h, bool prefer_gpu
) {
    auto& c = jit::MirImageKernelCompiler::instance();
    if (prefer_gpu && jit::MirImageKernelCompiler::is_gpu_vulkan_available()) {
        if (c.execute_bilinear_resize_f32_gpu(src, src_w, src_h, dst, dst_w, dst_h)) {
            return true;
        }
    }
    return c.execute_bilinear_resize_f32_cpu(src, src_w, src_h, dst, dst_w, dst_h);
}

} // namespace broimage
