#include "common.h"
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "modulate_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_modulate {

    using sd_metal::bind_tensor;
    using sd_metal::fusion_disabled;
    using sd_metal::is_aligned_view;
    using sd_metal::op_param_f32;
    using sd_metal::overlaps;
    using sd_metal::storage_of;

    struct ModulateParams {
        uint32_t ne[4];
        uint32_t scale_ne[4];
        uint32_t shift_ne[4];
        uint64_t x_stride[4];
        uint64_t scale_stride[4];
        uint64_t shift_stride[4];
        uint64_t count;
        uint32_t has_shift;
        uint32_t pad;
    };
    static_assert(sizeof(ModulateParams) == 160, "ModulateParams layout mismatch");

    struct ModulateRowsParams {
        uint32_t d4;
        uint32_t nrows;
        uint32_t has_shift;
        uint32_t pad;
    };
    static_assert(sizeof(ModulateRowsParams) == 16, "ModulateRowsParams layout mismatch");

    struct RmsModParams {
        uint32_t d;
        uint32_t nrows;
        uint32_t ne1;
        uint32_t ne2;
        uint64_t x_nb1;
        uint64_t x_nb2;
        uint64_t x_nb3;
        float eps;
        uint32_t has_weight;
        uint32_t has_shift;
        float out_scale;
    };
    static_assert(sizeof(RmsModParams) == 56, "RmsModParams layout mismatch");

    struct SwigluScaleParams {
        uint32_t ne0;
        uint32_t nrows;
        uint64_t src_nb1;
        uint32_t i00;
        uint32_t i10;
        float scale;
        uint32_t pad;
    };
    static_assert(sizeof(SwigluScaleParams) == 32, "SwigluScaleParams layout mismatch");

    struct Kernels {
        id<MTLComputePipelineState> modulate      = nil;
        id<MTLComputePipelineState> modulate_rows = nil;
        id<MTLComputePipelineState> rms_modulate  = nil;
        id<MTLComputePipelineState> swiglu_scale  = nil;
        ggml_ext_metal_buffer_fn buffer           = nullptr;
        ggml_ext_metal_submit_fn submit           = nullptr;

        ~Kernels() {
            [modulate release];
            [modulate_rows release];
            [rms_modulate release];
            [swiglu_scale release];
        }
    };

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* const* nodes;
        int count;
        Kernels* kernels;
    };

    static bool is_modulate(const ggml_tensor* node) {
        return node && ggml_ext_op_get(node) == sd_ggml_modulate_op();
    }

    static bool is_row_vec_f32(const ggml_tensor* t, int64_t width) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
               t->ne[0] == width && ggml_nelements(t) == width && is_aligned_view(t, 16);
    }

    // ---- Standalone sd.modulate.metal.v1 ----

    static bool supports_modulate(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        if (!sd_ggml_modulate_describe(node) || ggml_nelements(node) > UINT32_MAX)
            return false;
        const ggml_tensor* tensors[] = {node, node->src[0], node->src[1], node->src[2]};
        for (const auto* t : tensors) {
            if (!t)
                continue;
            if (!is_aligned_view(t, sizeof(float)))
                return false;
            for (int d = 0; d < 4; ++d) {
                if (t->nb[d] % sizeof(float) != 0 || t->ne[d] > UINT32_MAX)
                    return false;
            }
        }
        return true;
    }

    static ggml_status prepare_modulate(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        *bytes = sd_ggml_modulate_workspace_size(nodes[0]);
        return GGML_STATUS_SUCCESS;
    }

    static bool can_use_modulate_rows(const Kernels* kernels,
                                      const ggml_tensor* x,
                                      const ggml_tensor* scale,
                                      const ggml_tensor* shift,
                                      const ggml_tensor* dst) {
        if (!kernels->modulate_rows)
            return false;
        const int64_t width = x->ne[0];
        const int64_t nrows = ggml_nrows(x);
        if (width % 4 != 0 || width / 4 > UINT32_MAX || nrows > UINT32_MAX)
            return false;
        if (!ggml_is_contiguous(x) || !is_aligned_view(x, 16) || !is_aligned_view(dst, 16))
            return false;
        return is_row_vec_f32(scale, width) && (!shift || is_row_vec_f32(shift, width));
    }

    static ggml_status encode_modulate(void* command_buffer, void* user_data) {
        auto& e           = *static_cast<Execution*>(user_data);
        auto* kernels     = e.kernels;
        const auto* dst   = e.nodes[0];
        const auto* x     = dst->src[0];
        const auto* scale = dst->src[1];
        const auto* shift = dst->src[2];

        ggml_ext_metal_buffer bx, bs, bh, bdst;
        if (!bind_tensor(kernels->buffer, x, bx) || !bind_tensor(kernels->buffer, scale, bs) || !bind_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;
        if (shift) {
            if (!bind_tensor(kernels->buffer, shift, bh))
                return GGML_STATUS_FAILED;
        } else {
            bh = bs;
        }

        const size_t dst_bytes = ggml_nbytes(dst);
        const bool alias       = overlaps(bx, ggml_nbytes(x), bdst, dst_bytes) ||
                                 overlaps(bs, ggml_nbytes(scale), bdst, dst_bytes) ||
                                 (shift && overlaps(bh, ggml_nbytes(shift), bdst, dst_bytes));
        ggml_ext_metal_buffer bout = bdst;
        if (alias) {
            if (!e.context->workspace || !kernels->buffer(e.context->workspace, 0, dst_bytes, &bout))
                return GGML_STATUS_FAILED;
        }

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!alias && can_use_modulate_rows(kernels, x, scale, shift, dst)) {
            ModulateRowsParams rp = {
                uint32_t(x->ne[0] / 4),
                uint32_t(ggml_nrows(x)),
                shift ? 1u : 0u,
                0u,
            };
            const NSUInteger tg = std::min<NSUInteger>(256, kernels->modulate_rows.maxTotalThreadsPerThreadgroup);
            [encoder setComputePipelineState:kernels->modulate_rows];
            [encoder setBytes:&rp length:sizeof(rp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bs.buffer offset:bs.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)bh.buffer offset:bh.offset atIndex:3];
            [encoder setBuffer:(id<MTLBuffer>)bout.buffer offset:bout.offset atIndex:4];
            [encoder dispatchThreads:MTLSizeMake(size_t(rp.d4), size_t(rp.nrows), 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        } else {
            ModulateParams p = {};
            p.count          = uint64_t(ggml_nelements(dst));
            p.has_shift      = shift ? 1u : 0u;
            for (int d = 0; d < 4; ++d) {
                p.ne[d]           = uint32_t(x->ne[d]);
                p.scale_ne[d]     = uint32_t(scale->ne[d]);
                p.shift_ne[d]     = shift ? uint32_t(shift->ne[d]) : 1u;
                p.x_stride[d]     = uint64_t(x->nb[d] / sizeof(float));
                p.scale_stride[d] = uint64_t(scale->nb[d] / sizeof(float));
                p.shift_stride[d] = shift ? uint64_t(shift->nb[d] / sizeof(float)) : 0u;
            }
            const NSUInteger tg = std::min<NSUInteger>(256, kernels->modulate.maxTotalThreadsPerThreadgroup);
            [encoder setComputePipelineState:kernels->modulate];
            [encoder setBytes:&p length:sizeof(p) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bs.buffer offset:bs.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)bh.buffer offset:bh.offset atIndex:3];
            [encoder setBuffer:(id<MTLBuffer>)bout.buffer offset:bout.offset atIndex:4];
            [encoder dispatchThreads:MTLSizeMake(size_t(p.count), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        }
        [encoder endEncoding];

        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)bout.buffer sourceOffset:bout.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset
                            size:dst_bytes];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute_modulate(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode_modulate, &e);
    }

    // ---- Fused [RMS_NORM, (MUL(weight)?), SD_MODULATE, (SCALE?)] ----

    static int match_rms_modulate(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (fusion_disabled())
            return 0;
        auto* g     = const_cast<ggml_cgraph*>(graph);
        const int n = ggml_graph_n_nodes(g);
        if (first + 1 >= n)
            return 0;
        const auto* norm = ggml_graph_node(g, first);
        if (norm->op != GGML_OP_RMS_NORM || norm->type != GGML_TYPE_F32)
            return 0;
        const auto* x = norm->src[0];
        if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] % 4 != 0 ||
            !is_aligned_view(x, 16) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0)
            return 0;
        const int64_t width = x->ne[0];
        const int64_t nrows = ggml_nrows(x);
        if (width > UINT32_MAX || nrows > UINT32_MAX || x->ne[1] > UINT32_MAX || x->ne[2] > UINT32_MAX)
            return 0;

        int pos                  = first + 1;
        const auto* mod_in       = norm;
        const auto* next         = ggml_graph_node(g, pos);
        const auto* norm_storage = storage_of(norm);
        if (next->op == GGML_OP_MUL && next->src[0] == norm && next->src[1] != norm && next->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(norm, next) && is_row_vec_f32(next->src[1], width) &&
            storage_of(next->src[1]) != norm_storage && !next->view_src) {
            mod_in = next;
            ++pos;
            if (pos >= n)
                return 0;
            next = ggml_graph_node(g, pos);
        }
        if (!is_modulate(next) || !sd_ggml_modulate_describe(next) || next->src[0] != mod_in)
            return 0;
        if (!is_row_vec_f32(next->src[1], width))
            return 0;
        if (next->src[2] && !is_row_vec_f32(next->src[2], width))
            return 0;
        if (next->view_src || !is_aligned_view(next, 16))
            return 0;
        // Reject scale/shift aliasing any intermediate consumed by the match.
        for (int i = first; i < pos; ++i) {
            const auto* s = storage_of(ggml_graph_node(g, i));
            if (storage_of(next->src[1]) == s || (next->src[2] && storage_of(next->src[2]) == s))
                return 0;
        }
        ++pos;

        // Optional trailing contiguous scalar SCALE (e.g., 1/128 linear input scale).
        if (pos < n) {
            const auto* tail = ggml_graph_node(g, pos);
            if (tail->op == GGML_OP_SCALE && tail->src[0] == next && tail->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(tail) && ggml_are_same_shape(next, tail) && op_param_f32(tail, 1) == 0.0f &&
                is_aligned_view(tail, 16) &&
                (!tail->view_src || (tail->view_src == next && tail->view_offs == 0))) {
                ++pos;
            }
        }
        return pos - first;
    }

    static ggml_status prepare_rms_modulate(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        const auto* dst = nodes[count - 1];
        *bytes          = dst->data || dst->view_src ? ggml_nbytes(dst) : 0;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status encode_rms_modulate(void* command_buffer, void* user_data) {
        auto& e                   = *static_cast<Execution*>(user_data);
        auto* kernels             = e.kernels;
        const auto* norm          = e.nodes[0];
        const auto* x             = norm->src[0];
        int pos                   = 1;
        const ggml_tensor* weight = nullptr;
        if (e.nodes[pos]->op == GGML_OP_MUL) {
            weight = e.nodes[pos]->src[1];
            ++pos;
        }
        const auto* mod   = e.nodes[pos++];
        const auto* scale = mod->src[1];
        const auto* shift = mod->src[2];
        const auto* dst   = e.nodes[e.count - 1];
        float out_scale   = 1.0f;
        if (pos < e.count && e.nodes[pos]->op == GGML_OP_SCALE) {
            out_scale = op_param_f32(e.nodes[pos], 0);
        }

        ggml_ext_metal_buffer bx, bw, bs, bh, bdst;
        if (!bind_tensor(kernels->buffer, x, bx) || !bind_tensor(kernels->buffer, scale, bs) || !bind_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;
        if (weight) {
            if (!bind_tensor(kernels->buffer, weight, bw))
                return GGML_STATUS_FAILED;
        } else {
            bw = bs;
        }
        if (shift) {
            if (!bind_tensor(kernels->buffer, shift, bh))
                return GGML_STATUS_FAILED;
        } else {
            bh = bs;
        }

        const size_t dst_bytes = ggml_nbytes(dst);
        const bool alias       = overlaps(bx, ggml_nbytes(x), bdst, dst_bytes) ||
                                 overlaps(bs, ggml_nbytes(scale), bdst, dst_bytes) ||
                                 (weight && overlaps(bw, ggml_nbytes(weight), bdst, dst_bytes)) ||
                                 (shift && overlaps(bh, ggml_nbytes(shift), bdst, dst_bytes));
        ggml_ext_metal_buffer bout = bdst;
        if (alias) {
            if (!e.context->workspace || !kernels->buffer(e.context->workspace, 0, dst_bytes, &bout))
                return GGML_STATUS_FAILED;
        }

        RmsModParams p = {
            uint32_t(x->ne[0]),
            uint32_t(ggml_nrows(x)),
            uint32_t(x->ne[1]),
            uint32_t(x->ne[2]),
            uint64_t(x->nb[1]),
            uint64_t(x->nb[2]),
            uint64_t(x->nb[3]),
            op_param_f32(norm, 0),
            weight ? 1u : 0u,
            shift ? 1u : 0u,
            out_scale,
        };

        const uint32_t d4     = uint32_t(x->ne[0] / 4);
        const uint32_t max_th = uint32_t(kernels->rms_modulate.maxTotalThreadsPerThreadgroup);
        uint32_t nth          = 32;
        while (nth < d4 && nth < max_th)
            nth *= 2;
        nth = std::min(nth, max_th);
        nth = std::min(nth, (d4 + 31) / 32 * 32);

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:kernels->rms_modulate];
        [encoder setBytes:&p length:sizeof(p) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bw.buffer offset:bw.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bs.buffer offset:bs.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bh.buffer offset:bh.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bout.buffer offset:bout.offset atIndex:5];
        [encoder setThreadgroupMemoryLength:32 * sizeof(float) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(p.nrows), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(nth, 1, 1)];
        [encoder endEncoding];

        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)bout.buffer sourceOffset:bout.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset
                            size:dst_bytes];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute_rms_modulate(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode_rms_modulate, &e);
    }

    // ---- Fused [SWIGLU, SCALE] ----

    static int match_swiglu_scale(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (fusion_disabled())
            return 0;
        auto* g = const_cast<ggml_cgraph*>(graph);
        if (first + 1 >= ggml_graph_n_nodes(g))
            return 0;
        const auto* glu   = ggml_graph_node(g, first);
        const auto* scale = ggml_graph_node(g, first + 1);
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] != nullptr)
            return 0;
        if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || glu->view_src)
            return 0;
        const auto* src = glu->src[0];
        if (!src || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || !is_aligned_view(src, sizeof(float)))
            return 0;
        if (scale->op != GGML_OP_SCALE || scale->src[0] != glu || scale->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scale) || !ggml_are_same_shape(glu, scale) || op_param_f32(scale, 1) != 0.0f ||
            !is_aligned_view(scale, sizeof(float)))
            return 0;
        if (scale->view_src && (scale->view_src != glu || scale->view_offs != 0))
            return 0;
        if (glu->ne[0] > UINT32_MAX || ggml_nrows(glu) > UINT32_MAX)
            return 0;
        return 2;
    }

    static ggml_status encode_swiglu_scale(void* command_buffer, void* user_data) {
        auto& e           = *static_cast<Execution*>(user_data);
        auto* kernels     = e.kernels;
        const auto* glu   = e.nodes[0];
        const auto* scale = e.nodes[1];
        const auto* src   = glu->src[0];
        const int32_t swp = glu->op_params[1];

        ggml_ext_metal_buffer bsrc, bdst;
        if (!bind_tensor(kernels->buffer, src, bsrc) || !bind_tensor(kernels->buffer, scale, bdst))
            return GGML_STATUS_FAILED;

        const uint32_t ne0   = uint32_t(glu->ne[0]);
        const uint32_t nrows = uint32_t(ggml_nrows(glu));
        SwigluScaleParams p  = {
            ne0,
            nrows,
            uint64_t(src->ne[0]) * sizeof(float),
            swp ? ne0 : 0u,
            swp ? 0u : ne0,
            op_param_f32(scale, 0),
            0u,
        };

        const NSUInteger tg                  = std::min<NSUInteger>(256, kernels->swiglu_scale.maxTotalThreadsPerThreadgroup);
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:kernels->swiglu_scale];
        [encoder setBytes:&p length:sizeof(p) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bsrc.buffer offset:bsrc.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(size_t(ne0), size_t(nrows), 1)
           threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute_swiglu_scale(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        Execution e = {context, nodes, count, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode_swiglu_scale, &e);
    }

}

void sd_ggml_register_metal_modulate(ggml_backend_dev_t device) {
    using namespace sd_metal_modulate;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_MODULATE_DISABLE"))
        return;
    @autoreleasepool {
        id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
        if (!metal)
            return;
        NSError* error             = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_modulate_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal modulate compilation failed: %@", error);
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
        kernels->modulate      = pipeline(@"sd_modulate_f32");
        kernels->modulate_rows = pipeline(@"sd_modulate_rows_f32");
        kernels->rms_modulate  = pipeline(@"sd_rms_modulate_f32");
        kernels->swiglu_scale  = pipeline(@"sd_swiglu_scale_f32");
        [library release];

        bool any_registered       = false;
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.destroy              = [](void*, void*) {};
        desc.user_data            = kernels.get();

        if (kernels->modulate && kernels->modulate.maxTotalThreadsPerThreadgroup >= 1) {
            if (kernels->modulate_rows && kernels->modulate_rows.maxTotalThreadsPerThreadgroup < 1) {
                [kernels->modulate_rows release];
                kernels->modulate_rows = nil;
            }
            desc.name      = "sd.modulate.metal.v1";
            desc.op        = GGML_OP_CUSTOM;
            desc.custom_op = sd_ggml_modulate_op();
            desc.priority  = 100;
            desc.supports  = supports_modulate;
            desc.prepare   = prepare_modulate;
            desc.execute   = execute_modulate;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            any_registered = true;
        }

        if (kernels->rms_modulate &&
            kernels->rms_modulate.threadExecutionWidth == 32 &&
            kernels->rms_modulate.maxTotalThreadsPerThreadgroup >= 32 &&
            kernels->rms_modulate.staticThreadgroupMemoryLength + 32 * sizeof(float) <= metal.maxThreadgroupMemoryLength) {
            desc.name      = "sd.rms_modulate.metal.v1";
            desc.op        = GGML_OP_RMS_NORM;
            desc.custom_op = nullptr;
            desc.priority  = 200;
            desc.supports  = nullptr;
            desc.match     = match_rms_modulate;
            desc.prepare   = prepare_rms_modulate;
            desc.execute   = execute_rms_modulate;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            any_registered = true;
        }

        if (kernels->swiglu_scale && kernels->swiglu_scale.maxTotalThreadsPerThreadgroup >= 1) {
            desc.name      = "sd.swiglu_scale.metal.v1";
            desc.op        = GGML_OP_GLU;
            desc.custom_op = nullptr;
            desc.priority  = 200;
            desc.supports  = nullptr;
            desc.match     = match_swiglu_scale;
            desc.prepare   = nullptr;
            desc.execute   = execute_swiglu_scale;
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            any_registered = true;
        }

        if (!any_registered) {
            NSLog(@"sd.cpp Metal modulate pipeline unavailable: %@", error);
            return;
        }

        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
