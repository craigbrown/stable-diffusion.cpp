#include "common.h"
#include "core/ggml_extensions.h"
#include "flash_attn_source.h"
#include "ggml-ext-metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_fa {

    using sd_metal::align256;
    using sd_metal::bind_tensor;
    using sd_metal::fusion_disabled;
    using sd_metal::is_aligned_view;
    using sd_metal::mpp_device_eligible;
    using sd_metal::op_param_f32;

    struct FaParams {
        int32_t lq;
        int32_t lkv;
        int32_t n_head;
        int32_t n_kv_head;
        int32_t n_batch;
        int32_t n_kv_batch;
        int32_t sk;
        int32_t sv;
        uint64_t q_nb1, q_nb2, q_nb3;
        uint64_t k_nb1, k_nb2, k_nb3;
        uint64_t v_nb1, v_nb2, v_nb3;
        float scale;
        float out_scale;
    };
    static_assert(sizeof(FaParams) == 112, "FaParams layout mismatch");

    struct Kernels {
        id<MTLComputePipelineState> pad_64   = nil;
        id<MTLComputePipelineState> pad_128  = nil;
        id<MTLComputePipelineState> fa_64    = nil;
        id<MTLComputePipelineState> fa_128   = nil;
        bool supports_d64                    = false;
        bool supports_d128                   = false;
        ggml_ext_metal_buffer_fn buffer      = nullptr;
        ggml_ext_metal_submit_fn submit      = nullptr;

        ~Kernels() {
            [pad_64 release];
            [pad_128 release];
            [fa_64 release];
            [fa_128 release];
        }
    };

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* const* nodes;
        int count;
        Kernels* kernels;
    };

    static constexpr int FA_Q = 32;
    static constexpr int FA_C = 64;

    static size_t fa_smem_bytes(int64_t d) {
        return (FA_Q * size_t(d) * 2 + FA_Q * FA_C * 4 + FA_Q * 4 + 16 + 15) / 16 * 16;
    }

    static bool supports_fa_node(const ggml_tensor* op, const Kernels* kernels) {
        if (!op || op->op != GGML_OP_FLASH_ATTN_EXT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op))
            return false;
        const auto* q = op->src[0];
        const auto* k = op->src[1];
        const auto* v = op->src[2];
        if (!q || !k || !v || op->src[3] || op->src[4] || op->src[5])
            return false;
        if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16)
            return false;
        const int64_t d = q->ne[0];
        if ((d != 64 && d != 128) || k->ne[0] != d || v->ne[0] != d)
            return false;
        if (kernels && ((d == 64 && !kernels->supports_d64) || (d == 128 && !kernels->supports_d128)))
            return false;
        if (q->nb[0] != sizeof(float) || k->nb[0] != sizeof(ggml_fp16_t) || v->nb[0] != sizeof(ggml_fp16_t))
            return false;
        if (!is_aligned_view(q, 16) || !is_aligned_view(k, sizeof(ggml_fp16_t)) ||
            !is_aligned_view(v, sizeof(ggml_fp16_t)) || !is_aligned_view(op, sizeof(float)))
            return false;
        if (q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0)
            return false;
        if (k->nb[1] % sizeof(ggml_fp16_t) != 0 || k->nb[2] % sizeof(ggml_fp16_t) != 0 || k->nb[3] % sizeof(ggml_fp16_t) != 0)
            return false;
        if (v->nb[1] % sizeof(ggml_fp16_t) != 0 || v->nb[2] % sizeof(ggml_fp16_t) != 0 || v->nb[3] % sizeof(ggml_fp16_t) != 0)
            return false;
        if (k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[3] != v->ne[3])
            return false;
        if (q->ne[2] % k->ne[2] != 0 || q->ne[3] % k->ne[3] != 0)
            return false;
        if (q->ne[1] > INT_MAX || k->ne[1] > INT_MAX || q->ne[2] > INT_MAX || q->ne[3] > INT_MAX ||
            k->ne[2] * k->ne[3] > INT_MAX)
            return false;
        if (op_param_f32(op, 1) != 0.0f || op_param_f32(op, 2) != 0.0f)
            return false;
        const int64_t sk = int64_t(k->nb[1] / sizeof(ggml_fp16_t));
        const int64_t sv = int64_t(v->nb[1] / sizeof(ggml_fp16_t));
        if (sk > INT_MAX || sv > INT_MAX)
            return false;
        return true;
    }

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        return supports_fa_node(node, static_cast<const Kernels*>(user_data));
    }

    // Prefer MPP Q=32 attention on pre-M5 Apple Silicon (where ggml disables its native tensor path
    // and falls back to Q=8) when query and key sequences are long enough to amortize 32x64 tiling.
    static bool preferred(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        if (!supports_fa_node(node, static_cast<const Kernels*>(user_data)))
            return false;
        return node->src[0]->ne[1] >= 64 && node->src[1]->ne[1] >= 128;
    }

    static int match_fa_scale(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* user_data) {
        if (fusion_disabled())
            return 0;
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* fa    = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (!preferred(nullptr, fa, user_data))
            return 0;
        if (scale->op != GGML_OP_SCALE || scale->src[0] != fa || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || !ggml_are_same_shape(fa, scale) || op_param_f32(scale, 1) != 0.0f ||
            !is_aligned_view(scale, sizeof(float)))
            return 0;
        if (scale->view_src && (scale->view_src != fa || scale->view_offs != 0))
            return 0;
        return 2;
    }

    static size_t tail_pad_bytes(const ggml_tensor* fa) {
        if (fa->src[1]->ne[1] % FA_C == 0)
            return 0;
        const int64_t d  = fa->src[0]->ne[0];
        const size_t one = size_t(fa->src[1]->ne[2]) * size_t(fa->src[1]->ne[3]) * FA_C * size_t(d) * sizeof(ggml_fp16_t);
        return align256(one) * 2;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = tail_pad_bytes(nodes[0]);
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e          = *static_cast<Execution*>(user_data);
        auto* kernels    = e.kernels;
        const auto* fa   = e.nodes[0];
        const auto* dst  = e.nodes[e.count - 1];
        const auto* q    = fa->src[0];
        const auto* k    = fa->src[1];
        const auto* v    = fa->src[2];
        const int64_t d  = q->ne[0];

        ggml_ext_metal_buffer bq, bk, bv, bdst;
        if (!bind_tensor(kernels->buffer, q, bq) || !bind_tensor(kernels->buffer, k, bk) ||
            !bind_tensor(kernels->buffer, v, bv) || !bind_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;

        const bool has_tail = (k->ne[1] % FA_C) != 0;
        ggml_ext_metal_buffer bkp = bk, bvp = bv;
        if (has_tail) {
            const size_t one = align256(size_t(k->ne[2]) * size_t(k->ne[3]) * FA_C * size_t(d) * sizeof(ggml_fp16_t));
            if (!e.context->workspace ||
                !kernels->buffer(e.context->workspace, 0, one, &bkp) ||
                !kernels->buffer(e.context->workspace, one, one, &bvp))
                return GGML_STATUS_FAILED;
        }

        const float scale     = op_param_f32(fa, 0);
        const float out_scale = e.count == 2 ? op_param_f32(e.nodes[1], 0) : 1.0f;

        FaParams params = {
            int32_t(q->ne[1]),
            int32_t(k->ne[1]),
            int32_t(q->ne[2]),
            int32_t(k->ne[2]),
            int32_t(q->ne[3]),
            int32_t(k->ne[3]),
            int32_t(k->nb[1] / sizeof(ggml_fp16_t)),
            int32_t(v->nb[1] / sizeof(ggml_fp16_t)),
            uint64_t(q->nb[1]), uint64_t(q->nb[2]), uint64_t(q->nb[3]),
            uint64_t(k->nb[1]), uint64_t(k->nb[2]), uint64_t(k->nb[3]),
            uint64_t(v->nb[1]), uint64_t(v->nb[2]), uint64_t(v->nb[3]),
            scale,
            out_scale,
        };

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

        if (has_tail) {
            id<MTLComputePipelineState> pad_pso = (d == 128) ? kernels->pad_128 : kernels->pad_64;
            [encoder setComputePipelineState:pad_pso];
            [encoder setBytes:&params length:sizeof(params) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bv.buffer offset:bv.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:3];
            [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:4];
            [encoder dispatchThreads:MTLSizeMake(size_t(d), FA_C, size_t(k->ne[2] * k->ne[3]))
               threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        }

        id<MTLComputePipelineState> fa_pso = (d == 128) ? kernels->fa_128 : kernels->fa_64;
        const size_t smem                  = fa_smem_bytes(d);
        [encoder setComputePipelineState:fa_pso];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bv.buffer offset:bv.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:6];
        [encoder setThreadgroupMemoryLength:smem atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(q->ne[1]) + FA_Q - 1) / FA_Q, size_t(q->ne[2]), size_t(q->ne[3]))
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

}

void sd_ggml_register_metal_flash_attn(ggml_backend_dev_t device) {
    using namespace sd_metal_fa;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_FA_DISABLE"))
        return;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
            if (!mpp_device_eligible(metal, "SD_METAL_FA_ENABLE"))
                return;
            NSError* error             = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion    = static_cast<MTLLanguageVersion>(4 << 16);
            id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_fa_mpp_source] options:options error:&error];
            [options release];
            if (!library) {
                NSLog(@"sd.cpp Metal FlashAttention MPP compilation failed: %@", error);
                return;
            }
            auto kernels    = std::make_unique<Kernels>();
            kernels->buffer = get_buffer;
            kernels->submit = submit;
            auto pipeline   = [&](NSString* name) {
                id<MTLFunction> fn             = [library newFunctionWithName:name];
                id<MTLComputePipelineState> ps = fn ? [metal newComputePipelineStateWithFunction:fn error:&error] : nil;
                [fn release];
                return ps;
            };
            kernels->pad_64  = pipeline(@"sd_fa_pad_tail_d64");
            kernels->pad_128 = pipeline(@"sd_fa_pad_tail_d128");
            kernels->fa_64   = pipeline(@"sd_fa_mpp_d64");
            kernels->fa_128  = pipeline(@"sd_fa_mpp_d128");
            [library release];

            const NSUInteger max_tg_mem = metal.maxThreadgroupMemoryLength;
            auto variant_ok             = [&](id<MTLComputePipelineState> pad_ps, id<MTLComputePipelineState> fa_ps, int64_t d) {
                return pad_ps != nil && fa_ps != nil &&
                       pad_ps.maxTotalThreadsPerThreadgroup >= 128 &&
                       fa_ps.threadExecutionWidth == 32 &&
                       fa_ps.maxTotalThreadsPerThreadgroup >= 256 &&
                       fa_ps.staticThreadgroupMemoryLength + fa_smem_bytes(d) <= max_tg_mem;
            };
            kernels->supports_d64  = variant_ok(kernels->pad_64, kernels->fa_64, 64);
            kernels->supports_d128 = variant_ok(kernels->pad_128, kernels->fa_128, 128);
            if (!kernels->supports_d64 && !kernels->supports_d128) {
                NSLog(@"sd.cpp Metal FlashAttention MPP pipeline unavailable: %@", error);
                return;
            }

            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.name                 = "sd.flash_attn_ext.metal.mpp.v1";
            desc.op                   = GGML_OP_FLASH_ATTN_EXT;
            desc.priority             = 100;
            desc.supports             = supports;
            desc.preferred            = preferred;
            desc.prepare              = prepare;
            desc.destroy              = [](void*, void*) {};
            desc.execute              = execute;
            desc.user_data            = kernels.get();
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));

            desc.name      = "sd.flash_attn_ext_scale.metal.mpp.v1";
            desc.priority  = 200;
            desc.supports  = nullptr;
            desc.preferred = nullptr;
            desc.match     = match_fa_scale;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));

            static std::vector<std::unique_ptr<Kernels>> registrations;
            registrations.push_back(std::move(kernels));
        }
    }
}
