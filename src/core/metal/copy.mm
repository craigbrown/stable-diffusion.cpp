#include "common.h"
#include "copy_source.h"
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_copy {

    using sd_metal::bind_tensor;
    using sd_metal::fusion_disabled;
    using sd_metal::op_param_f32;
    using sd_metal::overlaps;

    struct SDMetalCopyArgs {
        int64_t ne[4];
        int64_t nb[4];
        int64_t nbk, nbp, nbq;
        int64_t dsk, dsp, dsq;
        int32_t nek, nep;
        float scale;
        int32_t pad;
    };
    static_assert(sizeof(SDMetalCopyArgs) == 128, "copy argument layout mismatch");

    enum Kind { LINEAR,
                ROWS,
                TRANSPOSE,
                KINDS };

    struct Kernels {
        // [kind][source is F16][destination is F16]
        id<MTLComputePipelineState> pipelines[KINDS][2][2] = {};
        ggml_ext_metal_buffer_fn buffer                    = nullptr;
        ggml_ext_metal_submit_fn submit                    = nullptr;

        ~Kernels() {
            for (auto& kind : pipelines)
                for (auto& source : kind)
                    for (auto& pipeline : source)
                        [pipeline release];
        }
    };

    struct Execution {
        const ggml_ext_execution_context* context;
        const ggml_tensor* src;
        const ggml_tensor* dst;
        float scale;
        bool fused;
        Kernels* kernels;
    };

    static constexpr int64_t min_elements = 1 << 16;

    static bool float_type(ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16;
    }

    // Source dims tiled against dim 0 by the transpose kernel: the one with the smallest stride, then the rest.
    static void transpose_dims(const ggml_tensor* src, int& k, int& p, int& q) {
        k = 1;
        for (int d = 2; d < 4; ++d)
            if (src->ne[d] > 1 && (src->ne[k] == 1 || src->nb[d] < src->nb[k]))
                k = d;
        p = k == 1 ? 2 : 1;
        q = k == 3 ? 2 : 3;
    }

    static Kind kind_of(const ggml_tensor* src) {
        if (ggml_is_contiguous(src))
            return LINEAR;
        return src->nb[0] == ggml_type_size(src->type) && src->ne[0] >= 32 ? ROWS : TRANSPOSE;
    }

    static bool supports_pair(const ggml_tensor* src, const ggml_tensor* dst) {
        if (!src || !dst || !float_type(src->type) || !float_type(dst->type) || !ggml_is_contiguous(dst) ||
            ggml_nelements(src) != ggml_nelements(dst))
            return false;
        for (int d = 0; d < 4; ++d)
            if (src->nb[d] % ggml_type_size(src->type))
                return false;
        switch (kind_of(src)) {
            case LINEAR:
                return ggml_nelements(src) <= int64_t(UINT32_MAX) * 1024;
            case ROWS:
                return src->ne[1] <= UINT32_MAX && src->ne[2] * src->ne[3] <= UINT32_MAX;
            case TRANSPOSE: {
                int k, p, q;
                transpose_dims(src, k, p, q);
                return src->ne[k] <= INT_MAX && src->ne[p] <= INT_MAX && src->ne[p] * src->ne[q] <= UINT32_MAX &&
                       (src->ne[0] + 31) / 32 <= UINT32_MAX;
            }
            default:
                return false;
        }
    }

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return supports_pair(node->src[0], node);
    }

    // Matches [SCALE, CPY] and [CONT, SCALE, CPY] so strided scaled casts (e.g. V 1/128 -> F16) run in one pass.
    static int match_scale_cpy(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (fusion_disabled())
            return 0;
        auto* g     = const_cast<ggml_cgraph*>(graph);
        const int n = ggml_graph_n_nodes(g);
        if (first + 1 >= n)
            return 0;
        int pos = first;
        const auto* n0    = ggml_graph_node(g, pos);
        const ggml_tensor* src = nullptr;
        const ggml_tensor* scale_in = nullptr;
        if (n0->op == GGML_OP_CONT && !n0->view_src) {
            src      = n0->src[0];
            scale_in = n0;
            ++pos;
            if (pos + 1 >= n)
                return 0;
        } else {
            src      = n0->src[0];
            scale_in = src;
        }
        const auto* scale = ggml_graph_node(g, pos);
        const auto* cpy   = ggml_graph_node(g, pos + 1);
        if (scale->op != GGML_OP_SCALE || scale->src[0] != scale_in || scale->type != GGML_TYPE_F32 ||
            op_param_f32(scale, 1) != 0.0f)
            return 0;
        if (scale->view_src && (n0->op != GGML_OP_CONT || scale->view_src != n0 || scale->view_offs != 0))
            return 0;
        if (cpy->op != GGML_OP_CPY || cpy->src[0] != scale || cpy->view_src || !ggml_are_same_shape(scale, cpy))
            return 0;
        if (!src || src->type != GGML_TYPE_F32 || !ggml_are_same_shape(src, scale))
            return 0;
        if (ggml_nelements(cpy) < min_elements || !supports_pair(src, cpy))
            return 0;
        if (kind_of(src) == TRANSPOSE) {
            int k, p, q;
            transpose_dims(src, k, p, q);
            if (src->ne[0] < 16 || src->ne[k] < 16)
                return 0;
        }
        return (pos + 2) - first;
    }

    // Small copies stay on ggml's kernel, since each extension kernel splits the native graph around it, and so
    // do narrow transposes, where a 32 x 32 tile leaves most of each SIMD group idle.
    static bool preferred(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        const auto* src = node->src[0];
        if (ggml_nelements(node) < min_elements)
            return false;
        if (kind_of(src) != TRANSPOSE)
            return true;
        int k, p, q;
        transpose_dims(src, k, p, q);
        return src->ne[0] >= 16 && src->ne[k] >= 16;
    }

    static ggml_status prepare_scale_cpy(ggml_backend_t, ggml_tensor* const* nodes, int count, void**, size_t* bytes, void*) {
        const auto* dst = nodes[count - 1];
        *bytes          = dst->data || dst->view_src ? ggml_nbytes(dst) : 0;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e          = *static_cast<Execution*>(user_data);
        const auto* src  = e.src;
        const auto* node = e.dst;
        ggml_ext_metal_buffer bsrc, bdst;
        if (!bind_tensor(e.kernels->buffer, src, bsrc) || !bind_tensor(e.kernels->buffer, node, bdst))
            return GGML_STATUS_FAILED;

        const size_t dst_bytes     = ggml_nbytes(node);
        const bool alias           = e.fused && overlaps(bsrc, ggml_nbytes(src), bdst, dst_bytes);
        ggml_ext_metal_buffer bout = bdst;
        if (alias) {
            if (!e.context || !e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &bout))
                return GGML_STATUS_FAILED;
        }

        SDMetalCopyArgs args = {};
        args.scale           = e.scale;
        for (int d = 0; d < 4; ++d) {
            args.ne[d] = src->ne[d];
            args.nb[d] = int64_t(src->nb[d]);
        }
        const Kind kind                      = kind_of(src);
        id<MTLComputePipelineState> pipeline = e.kernels->pipelines[kind][src->type == GGML_TYPE_F16][node->type == GGML_TYPE_F16];
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:(id<MTLBuffer>)bsrc.buffer offset:bsrc.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bout.buffer offset:bout.offset atIndex:2];
        const NSUInteger max_threads = pipeline.maxTotalThreadsPerThreadgroup;
        if (kind == LINEAR) {
            args.ne[0]               = ggml_nelements(src);
            const NSUInteger threads = std::min<NSUInteger>(256, max_threads);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((args.ne[0] + threads * 4 - 1) / (threads * 4), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else if (kind == ROWS) {
            const NSUInteger threads = std::min<NSUInteger>(std::min<NSUInteger>(256, max_threads), (src->ne[0] + 31) / 32 * 32);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((src->ne[0] + threads - 1) / threads, src->ne[1], src->ne[2] * src->ne[3])
                    threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        } else {
            int k, p, q;
            transpose_dims(src, k, p, q);
            int64_t ds[4] = {1, src->ne[0], src->ne[0] * src->ne[1], src->ne[0] * src->ne[1] * src->ne[2]};
            args.nbk      = args.nb[k];
            args.nbp      = args.nb[p];
            args.nbq      = args.nb[q];
            args.dsk      = ds[k];
            args.dsp      = ds[p];
            args.dsq      = ds[q];
            args.nek      = int32_t(src->ne[k]);
            args.nep      = int32_t(src->ne[p]);
            [encoder setBytes:&args length:sizeof(args) atIndex:0];
            [encoder setThreadgroupMemoryLength:32 * 33 * ggml_type_size(src->type) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((src->ne[0] + 31) / 32, (src->ne[k] + 31) / 32, src->ne[p] * src->ne[q])
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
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

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int count, void*, void* user_data) {
        const ggml_tensor* src = nodes[0]->src[0];
        const ggml_tensor* dst = nodes[count - 1];
        float scale            = 1.0f;
        if (count == 2) {
            scale = op_param_f32(nodes[0], 0);
        } else if (count == 3) {
            scale = op_param_f32(nodes[1], 0);
        }
        Execution e = {context, src, dst, scale, count > 1, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

}

void sd_ggml_register_metal_copy(ggml_backend_dev_t device) {
    using namespace sd_metal_copy;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    if (std::getenv("SD_METAL_COPY_DISABLE"))
        return;
    @autoreleasepool {
        id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
        if (!metal)
            return;
        auto kernels               = std::make_unique<Kernels>();
        kernels->buffer            = get_buffer;
        kernels->submit            = submit;
        NSError* error             = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_copy_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal copy compilation failed: %@", error);
            return;
        }
        static const char* kinds[KINDS] = {"linear", "rows", "transpose"};
        static const char* types[2]     = {"f32", "f16"};
        bool complete                   = true;
        for (int kind = 0; kind < KINDS; ++kind) {
            for (int s = 0; s < 2; ++s) {
                for (int d = 0; d < 2; ++d) {
                    NSString* name                 = [NSString stringWithFormat:@"sd_copy_%s_%s_%s", kinds[kind], types[s], types[d]];
                    id<MTLFunction> function       = [library newFunctionWithName:name];
                    kernels->pipelines[kind][s][d] = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
                    complete                       = complete && kernels->pipelines[kind][s][d];
                    [function release];
                }
            }
        }
        [library release];
        if (!complete) {
            NSLog(@"sd.cpp Metal copy pipeline unavailable: %@", error);
            return;
        }
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.cont.metal.v1";
        desc.op                   = GGML_OP_CONT;
        desc.priority             = 100;
        desc.supports             = supports;
        desc.preferred            = preferred;
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name = "sd.cpy.metal.v1";
        desc.op   = GGML_OP_CPY;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name      = "sd.scale_cpy.metal.v1";
        desc.op        = GGML_OP_SCALE;
        desc.priority  = 200;
        desc.supports  = nullptr;
        desc.preferred = nullptr;
        desc.match     = match_scale_cpy;
        desc.prepare   = prepare_scale_cpy;
        desc.destroy   = [](void*, void*) {};
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name = "sd.cont_scale_cpy.metal.v1";
        desc.op   = GGML_OP_CONT;
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
