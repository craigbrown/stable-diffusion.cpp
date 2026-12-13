#include "common.h"
#include "core/ggml_extensions.h"
#include "gemm_source.h"
#include "ggml-ext-metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace sd_metal_gemm {

    using sd_metal::align256;
    using sd_metal::bind_tensor;
    using sd_metal::fusion_disabled;
    using sd_metal::is_aligned_view;
    using sd_metal::mpp_device_eligible;
    using sd_metal::op_param_f32;
    using sd_metal::storage_of;

    struct DeqParams {
        uint32_t k;
        uint32_t m;
    };
    static_assert(sizeof(DeqParams) == 8, "DeqParams layout mismatch");

    struct CastParams {
        uint64_t count4;
        float scale;
    };
    static_assert(sizeof(CastParams) == 16, "CastParams layout mismatch");

    struct GemmParams {
        int32_t M;
        int32_t N;
        int32_t K;
        float out_scale;
    };
    static_assert(sizeof(GemmParams) == 16, "GemmParams layout mismatch");

    struct LoraAddParams {
        int32_t M;
        int32_t N;
        int32_t K;
        float delta_scale;
        float out_scale;
    };
    static_assert(sizeof(LoraAddParams) == 20, "LoraAddParams layout mismatch");

    struct Kernels {
        id<MTLComputePipelineState> deq_q4_k      = nil;
        id<MTLComputePipelineState> cast_f16      = nil;
        id<MTLComputePipelineState> cast_bf16     = nil;
        id<MTLComputePipelineState> gemm_f16_f32  = nil;
        id<MTLComputePipelineState> gemm_bf16_f32 = nil;
        id<MTLComputePipelineState> lora_add_bf16 = nil;
        id<MTLComputePipelineState> lora_add_f16  = nil;
        bool supports_q4_k                        = false;
        bool supports_f16                         = false;
        bool supports_f16_f16                     = false;
        bool supports_bf16                        = false;
        bool supports_lora_bf16                   = false;
        bool supports_lora_f16                    = false;
        ggml_ext_metal_buffer_fn buffer           = nullptr;
        ggml_ext_metal_submit_fn submit           = nullptr;

        ~Kernels() {
            [deq_q4_k release];
            [cast_f16 release];
            [cast_bf16 release];
            [gemm_f16_f32 release];
            [gemm_bf16_f32 release];
            [lora_add_bf16 release];
            [lora_add_f16 release];
        }
    };

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* const* nodes;
        int count;
        Kernels* kernels;
    };

    static constexpr size_t max_scratch_bytes = size_t(1024) * 1024 * 1024;

    static std::mutex& registry_mutex() {
        static std::mutex m;
        return m;
    }

    static std::unordered_map<ggml_backend_dev_t, const Kernels*>& device_kernels() {
        static std::unordered_map<ggml_backend_dev_t, const Kernels*> map;
        return map;
    }

    static bool supports_gemm_node(const ggml_tensor* op, const Kernels* kernels) {
        if (!op || op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op))
            return false;
        const auto* w = op->src[0];
        const auto* x = op->src[1];
        if (!w || !x || !ggml_is_contiguous(w) || !ggml_is_contiguous(x))
            return false;
        const bool is_q4   = w->type == GGML_TYPE_Q4_K;
        const bool is_f16  = w->type == GGML_TYPE_F16;
        const bool is_bf16 = w->type == GGML_TYPE_BF16;
        if (!is_q4 && !is_f16 && !is_bf16)
            return false;
        const bool x_f16 = x->type == GGML_TYPE_F16;
        if (x->type != GGML_TYPE_F32 && !(is_f16 && x_f16))
            return false;
        const enum ggml_prec src1_prec = ggml_prec_get_src(op, 1);
        if (src1_prec == GGML_PREC_F32)
            return false;
        if (!is_bf16 && src1_prec == GGML_PREC_BF16)
            return false;
        if (kernels) {
            if (is_q4 && !kernels->supports_q4_k)
                return false;
            if (is_f16 && !x_f16 && !kernels->supports_f16)
                return false;
            if (is_f16 && x_f16 && !kernels->supports_f16_f16)
                return false;
            if (is_bf16 && !kernels->supports_bf16)
                return false;
        }
        if (!is_aligned_view(op, sizeof(float)))
            return false;
        if (!is_aligned_view(x, x_f16 ? sizeof(ggml_fp16_t) : 16))
            return false;
        if ((is_f16 || is_bf16) && !is_aligned_view(w, 2))
            return false;
        if (w->ne[2] != 1 || w->ne[3] != 1)
            return false;
        // Only flatten batched outer dims when activations are already F16; flattening F32 activations
        // with small per-plane ne[1] (e.g. [K, 1, 256, 1]) would replace native F32 mul_mv with F16/BF16.
        if (!x_f16 && (x->ne[2] != 1 || x->ne[3] != 1))
            return false;
        const int64_t K = w->ne[0];
        const int64_t M = w->ne[1];
        const int64_t N = x->ne[1] * x->ne[2] * x->ne[3];
        if (K != x->ne[0] || K < 32 || M > INT_MAX || N > INT_MAX || K > INT_MAX)
            return false;
        if (is_q4 && K % 256 != 0)
            return false;
        if ((is_f16 || is_bf16) && K % 16 != 0)
            return false;
        if (!x_f16 && (N * K) % 4 != 0)
            return false;
        const size_t w_scratch = is_q4 ? align256(size_t(M) * size_t(K) * 2) : 0;
        const size_t x_scratch = x_f16 ? 0 : align256(size_t(N) * size_t(K) * 2);
        if (w_scratch + x_scratch > max_scratch_bytes)
            return false;
        return true;
    }

    static bool supports_gemm(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        return supports_gemm_node(node, static_cast<const Kernels*>(user_data));
    }

    // Dequant-once + MPP 64x64 GEMM beats ggml's 64x32 kernel on large token counts.
    static bool preferred_gemm(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        if (!supports_gemm_node(node, static_cast<const Kernels*>(user_data)))
            return false;
        const int64_t M = node->src[0]->ne[1];
        const int64_t N = node->src[1]->ne[1] * node->src[1]->ne[2] * node->src[1]->ne[3];
        if (M < 64)
            return false;
        return node->src[0]->type == GGML_TYPE_F16 ? N >= 512 : N >= 256;
    }

    static int match_gemm_scale(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* user_data) {
        if (fusion_disabled())
            return 0;
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* mm    = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (!preferred_gemm(nullptr, mm, user_data))
            return 0;
        if (scale->op != GGML_OP_SCALE || scale->src[0] != mm || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || !ggml_are_same_shape(mm, scale) || op_param_f32(scale, 1) != 0.0f ||
            !is_aligned_view(scale, sizeof(float)))
            return 0;
        if (scale->view_src && (scale->view_src != mm || scale->view_offs != 0))
            return 0;
        return 2;
    }

    static bool valid_lora_up(const ggml_tensor* up, const Kernels* kernels) {
        if (!up || up->op != GGML_OP_MUL_MAT || up->type != GGML_TYPE_F32 || !ggml_is_contiguous(up) || up->view_src)
            return false;
        if (ggml_prec_get_src(up, 1) == GGML_PREC_F32)
            return false;
        const auto* w = up->src[0];
        const auto* h = up->src[1];
        if (!w || !h || (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_F16) || h->type != GGML_TYPE_F32)
            return false;
        if (kernels && ((w->type == GGML_TYPE_BF16 && !kernels->supports_lora_bf16) ||
                        (w->type == GGML_TYPE_F16 && !kernels->supports_lora_f16)))
            return false;
        if (!ggml_is_contiguous(w) || !ggml_is_contiguous(h) || w->view_src || h->view_src)
            return false;
        if (!is_aligned_view(h, 16) || !is_aligned_view(w, 2))
            return false;
        if (w->ne[2] != 1 || w->ne[3] != 1 || h->ne[2] != 1 || h->ne[3] != 1)
            return false;
        const int64_t K = w->ne[0];
        const int64_t M = w->ne[1];
        const int64_t N = h->ne[1];
        if (K != h->ne[0] || K < 32 || K > 256 || K % 8 != 0 || M <= K || N < 256)
            return false;
        if (M > INT_MAX || N > INT_MAX || (N * K) % 4 != 0)
            return false;
        if (align256(size_t(N) * size_t(K) * 2) > max_scratch_bytes)
            return false;
        return true;
    }

    static bool can_fuse_lora_for_device(ggml_backend_dev_t device, const ggml_tensor* lora_up) {
        if (fusion_disabled() || !device || !lora_up)
            return false;
        const Kernels* kernels = nullptr;
        {
            std::lock_guard<std::mutex> lock(registry_mutex());
            auto it = device_kernels().find(device);
            if (it == device_kernels().end())
                return false;
            kernels = it->second;
        }
        return valid_lora_up(lora_up, kernels);
    }

    // Matches out-of-place runtime LoRA-up chains (ggml_ext_can_fuse rejects external in-place final writes):
    //   2-node: [MUL_MAT(lora_B, h), ADD(base, delta)]
    //   3-node: [MUL_MAT(lora_B, h), ADD(base, delta), SCALE(sum, out_scale)]
    //   3-node: [MUL_MAT(lora_B, h), SCALE(delta, s), ADD(base, scaled)]
    //   4-node: [MUL_MAT(lora_B, h), SCALE(delta, s), ADD(base, scaled), SCALE(sum, out_scale)]
    static int match_lora_add(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* user_data) {
        if (fusion_disabled())
            return 0;
        const auto* kernels = static_cast<const Kernels*>(user_data);
        auto* g             = const_cast<ggml_cgraph*>(graph);
        const int n         = ggml_graph_n_nodes(g);
        if (first + 1 >= n)
            return 0;
        const auto* up = ggml_graph_node(g, first);
        if (!valid_lora_up(up, kernels))
            return 0;

        int pos              = first + 1;
        const auto* delta_in = up;
        if (pos < n) {
            const auto* maybe_scale = ggml_graph_node(g, pos);
            if (maybe_scale->op == GGML_OP_SCALE && maybe_scale->src[0] == up &&
                maybe_scale->type == GGML_TYPE_F32 && ggml_is_contiguous(maybe_scale) &&
                !maybe_scale->view_src && op_param_f32(maybe_scale, 1) == 0.0f) {
                delta_in = maybe_scale;
                ++pos;
            }
        }
        if (pos >= n)
            return 0;
        const auto* add = ggml_graph_node(g, pos);
        if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || add->view_src)
            return 0;
        const ggml_tensor* base = nullptr;
        if (add->src[1] == delta_in && add->src[0] != delta_in)
            base = add->src[0];
        else if (add->src[0] == delta_in && add->src[1] != delta_in)
            base = add->src[1];
        else
            return 0;
        if (!base || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base) || !ggml_are_same_shape(base, up) ||
            !is_aligned_view(base, sizeof(float)))
            return 0;
        const auto* base_storage = storage_of(base);
        if (base_storage == storage_of(up->src[0]) || base_storage == storage_of(up->src[1]))
            return 0;
        // Reject base aliasing any intermediate consumed by this match.
        for (int i = first; i < pos; ++i) {
            if (base_storage == storage_of(ggml_graph_node(g, i)))
                return 0;
        }
        ++pos;

        // Optional trailing SCALE.
        if (pos < n) {
            const auto* tail = ggml_graph_node(g, pos);
            if (tail->op == GGML_OP_SCALE && tail->src[0] == add && tail->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(tail) && ggml_are_same_shape(add, tail) && op_param_f32(tail, 1) == 0.0f &&
                is_aligned_view(tail, sizeof(float)) &&
                (!tail->view_src || (tail->view_src == add && tail->view_offs == 0))) {
                ++pos;
            }
        }
        return pos - first;
    }

    static ggml_status prepare_gemm(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        const auto* mm       = nodes[0];
        const auto* w        = mm->src[0];
        const auto* x        = mm->src[1];
        const int64_t N      = x->ne[1] * x->ne[2] * x->ne[3];
        const size_t w_bytes = w->type == GGML_TYPE_Q4_K ? align256(size_t(w->ne[1]) * size_t(w->ne[0]) * 2) : 0;
        const size_t x_bytes = x->type == GGML_TYPE_F16 ? 0 : align256(size_t(N) * size_t(x->ne[0]) * 2);
        *bytes               = w_bytes + x_bytes;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status prepare_lora_add(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        const auto* h = nodes[0]->src[1];
        *bytes        = align256(size_t(h->ne[1]) * size_t(h->ne[0]) * 2);
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status encode_gemm(void* command_buffer, void* user_data) {
        auto& e            = *static_cast<Execution*>(user_data);
        auto* kernels      = e.kernels;
        const auto* mm     = e.nodes[0];
        const auto* dst    = e.nodes[e.count - 1];
        const auto* w      = mm->src[0];
        const auto* x      = mm->src[1];
        const int64_t K    = w->ne[0];
        const int64_t M    = w->ne[1];
        const int64_t N    = x->ne[1] * x->ne[2] * x->ne[3];
        const bool is_q4   = w->type == GGML_TYPE_Q4_K;
        const bool is_bf16 = w->type == GGML_TYPE_BF16;
        const bool x_f16   = x->type == GGML_TYPE_F16;

        ggml_ext_metal_buffer bw, bx, bdst, bw16, bx16;
        if (!bind_tensor(kernels->buffer, w, bw) || !bind_tensor(kernels->buffer, x, bx) || !bind_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;
        if ((is_q4 || !x_f16) && !e.context->workspace)
            return GGML_STATUS_FAILED;

        size_t ws_off = 0;
        if (is_q4) {
            const size_t w_bytes = align256(size_t(M) * size_t(K) * 2);
            if (!kernels->buffer(e.context->workspace, ws_off, w_bytes, &bw16))
                return GGML_STATUS_FAILED;
            ws_off += w_bytes;
        } else {
            bw16 = bw;
        }
        if (!x_f16) {
            const size_t x_bytes = align256(size_t(N) * size_t(K) * 2);
            if (!kernels->buffer(e.context->workspace, ws_off, x_bytes, &bx16))
                return GGML_STATUS_FAILED;
        } else {
            bx16 = bx;
        }

        const float out_scale = e.count == 2 ? op_param_f32(e.nodes[1], 0) : 1.0f;

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

        if (is_q4) {
            DeqParams dp = {uint32_t(K), uint32_t(M)};
            [encoder setComputePipelineState:kernels->deq_q4_k];
            [encoder setBytes:&dp length:sizeof(dp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bw.buffer offset:bw.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bw16.buffer offset:bw16.offset atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(size_t(K / 16), size_t(M), 1)
               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        }

        if (!x_f16) {
            CastParams cp = {uint64_t(N * K / 4), 1.0f};
            [encoder setComputePipelineState:is_bf16 ? kernels->cast_bf16 : kernels->cast_f16];
            [encoder setBytes:&cp length:sizeof(cp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bx16.buffer offset:bx16.offset atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(size_t(cp.count4), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        GemmParams gp = {int32_t(M), int32_t(N), int32_t(K), out_scale};
        [encoder setComputePipelineState:is_bf16 ? kernels->gemm_bf16_f32 : kernels->gemm_f16_f32];
        [encoder setBytes:&gp length:sizeof(gp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bw16.buffer offset:bw16.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bx16.buffer offset:bx16.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(N) + 63) / 64, (size_t(M) + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status encode_lora_add(void* command_buffer, void* user_data) {
        auto& e         = *static_cast<Execution*>(user_data);
        auto* kernels   = e.kernels;
        const auto* up  = e.nodes[0];
        const auto* w   = up->src[0];
        const auto* h   = up->src[1];
        const auto* dst = e.nodes[e.count - 1];

        int pos              = 1;
        float delta_scale    = 1.0f;
        const auto* delta_in = up;
        if (pos < e.count && e.nodes[pos]->op == GGML_OP_SCALE && e.nodes[pos]->src[0] == up) {
            delta_scale = op_param_f32(e.nodes[pos], 0);
            delta_in    = e.nodes[pos];
            ++pos;
        }
        const auto* add  = e.nodes[pos++];
        const auto* base = (add->src[1] == delta_in) ? add->src[0] : add->src[1];
        float out_scale  = 1.0f;
        if (pos < e.count && e.nodes[pos]->op == GGML_OP_SCALE) {
            out_scale = op_param_f32(e.nodes[pos], 0);
        }

        const int64_t K    = w->ne[0];
        const int64_t M    = w->ne[1];
        const int64_t N    = h->ne[1];
        const bool is_bf16 = w->type == GGML_TYPE_BF16;

        ggml_ext_metal_buffer bw, bh, bbase, bdst, bh16;
        if (!bind_tensor(kernels->buffer, w, bw) || !bind_tensor(kernels->buffer, h, bh) ||
            !bind_tensor(kernels->buffer, base, bbase) || !bind_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;
        const size_t h_bytes = align256(size_t(N) * size_t(K) * 2);
        if (!e.context->workspace || !kernels->buffer(e.context->workspace, 0, h_bytes, &bh16))
            return GGML_STATUS_FAILED;

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

        CastParams cp = {uint64_t(N * K / 4), 1.0f};
        [encoder setComputePipelineState:is_bf16 ? kernels->cast_bf16 : kernels->cast_f16];
        [encoder setBytes:&cp length:sizeof(cp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bh.buffer offset:bh.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bh16.buffer offset:bh16.offset atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(size_t(cp.count4), 1, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        LoraAddParams lp = {int32_t(M), int32_t(N), int32_t(K), delta_scale, out_scale};
        [encoder setComputePipelineState:is_bf16 ? kernels->lora_add_bf16 : kernels->lora_add_f16];
        [encoder setBytes:&lp length:sizeof(lp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bw.buffer offset:bw.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bh16.buffer offset:bh16.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bbase.buffer offset:bbase.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(N) + 63) / 64, (size_t(M) + 63) / 64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute_gemm(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode_gemm, &e);
    }

    static ggml_status execute_lora_add(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode_lora_add, &e);
    }

}

void sd_ggml_register_metal_gemm(ggml_backend_dev_t device) {
    using namespace sd_metal_gemm;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_GEMM_DISABLE"))
        return;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
            if (!mpp_device_eligible(metal, "SD_METAL_GEMM_ENABLE"))
                return;
            NSError* error             = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion    = static_cast<MTLLanguageVersion>(4 << 16);
            id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_gemm_mpp_source] options:options error:&error];
            [options release];
            if (!library) {
                NSLog(@"sd.cpp Metal GEMM MPP compilation failed: %@", error);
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
            kernels->deq_q4_k      = pipeline(@"sd_dequant_q4_K_f16");
            kernels->cast_f16      = pipeline(@"sd_cast_f32_f16_scale");
            kernels->cast_bf16     = pipeline(@"sd_cast_f32_bf16");
            kernels->gemm_f16_f32  = pipeline(@"sd_gemm_f16_f32_64x64");
            kernels->gemm_bf16_f32 = pipeline(@"sd_gemm_bf16_f32_64x64");
            kernels->lora_add_bf16 = pipeline(@"sd_lora_up_add_bf16");
            kernels->lora_add_f16  = pipeline(@"sd_lora_up_add_f16");
            [library release];

            auto ok_threads = [](id<MTLComputePipelineState> ps, NSUInteger min_threads, bool require_simd32) {
                return ps != nil && ps.maxTotalThreadsPerThreadgroup >= min_threads &&
                       (!require_simd32 || ps.threadExecutionWidth == 32);
            };
            const bool cast_f16_ok  = ok_threads(kernels->cast_f16, 256, false);
            const bool cast_bf16_ok = ok_threads(kernels->cast_bf16, 256, false);
            const bool deq_ok       = ok_threads(kernels->deq_q4_k, 256, false);
            const bool gemm_f16_ok  = ok_threads(kernels->gemm_f16_f32, 128, true);
            const bool gemm_bf16_ok = ok_threads(kernels->gemm_bf16_f32, 128, true);

            kernels->supports_f16       = cast_f16_ok && gemm_f16_ok;
            kernels->supports_f16_f16   = gemm_f16_ok;
            kernels->supports_bf16      = cast_bf16_ok && gemm_bf16_ok;
            kernels->supports_q4_k      = deq_ok && cast_f16_ok && gemm_f16_ok;
            kernels->supports_lora_f16  = cast_f16_ok && ok_threads(kernels->lora_add_f16, 128, true);
            kernels->supports_lora_bf16 = cast_bf16_ok && ok_threads(kernels->lora_add_bf16, 128, true);

            if (!kernels->supports_f16 && !kernels->supports_f16_f16 && !kernels->supports_bf16 &&
                !kernels->supports_q4_k && !kernels->supports_lora_f16 && !kernels->supports_lora_bf16) {
                NSLog(@"sd.cpp Metal GEMM MPP pipeline unavailable: %@", error);
                return;
            }

            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.destroy              = [](void*, void*) {};
            desc.user_data            = kernels.get();

            if (kernels->supports_f16 || kernels->supports_f16_f16 || kernels->supports_bf16 || kernels->supports_q4_k) {
                desc.name      = "sd.mul_mat.metal.mpp.v1";
                desc.op        = GGML_OP_MUL_MAT;
                desc.priority  = 100;
                desc.supports  = supports_gemm;
                desc.preferred = preferred_gemm;
                desc.prepare   = prepare_gemm;
                desc.execute   = execute_gemm;
                GGML_ASSERT(ggml_ext_register_kernel(device, &desc));

                desc.name      = "sd.mul_mat_scale.metal.mpp.v1";
                desc.priority  = 200;
                desc.supports  = nullptr;
                desc.preferred = nullptr;
                desc.match     = match_gemm_scale;
                GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            }

            if (kernels->supports_lora_f16 || kernels->supports_lora_bf16) {
                desc.name      = "sd.lora_up_add.metal.mpp.v1";
                desc.op        = GGML_OP_MUL_MAT;
                desc.priority  = 300;
                desc.supports  = nullptr;
                desc.preferred = nullptr;
                desc.match     = match_lora_add;
                desc.prepare   = prepare_lora_add;
                desc.execute   = execute_lora_add;
                GGML_ASSERT(ggml_ext_register_kernel(device, &desc));

                std::lock_guard<std::mutex> lock(registry_mutex());
                device_kernels()[device] = kernels.get();
                sd_ggml_set_metal_lora_fuse_predicate(can_fuse_lora_for_device);
            }

            static std::vector<std::unique_ptr<Kernels>> registrations;
            registrations.push_back(std::move(kernels));
        }
    }
}
