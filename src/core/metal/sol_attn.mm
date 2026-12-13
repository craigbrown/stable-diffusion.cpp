#include "common.h"
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "sol_attn_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace sd_metal_sol {

    using sd_metal::is_aligned_view;

    static constexpr int SOL_DIM                = 128;
    static constexpr int SOL_BLOCK              = 64;
    static constexpr int SOL_Q                  = 32;
    static constexpr int SPARK_LANDMARKS        = 32;
    static constexpr int SPARK_MAX_BLOCKS       = 2048;
    static constexpr size_t MAX_WORKSPACE_BYTES = size_t(2) * 1024 * 1024 * 1024;

    struct SolParams {
        int32_t lq;
        int32_t blocks;
        int32_t padded_blocks;
        int32_t tokens_pad;
        int32_t route_words;
        int32_t n_head;
        int32_t n_batch;
        int32_t exact_prefix_blocks;
        uint64_t q_nb1, q_nb2, q_nb3;
        uint64_t k_nb1, k_nb2, k_nb3;
        uint64_t v_nb1, v_nb2, v_nb3;
        float scale_log2;
        float tau;
    };
    static_assert(sizeof(SolParams) == 112, "SolParams layout mismatch");

    struct SparkParams {
        int32_t lq;
        int32_t prefix;
        int32_t video_len;
        int32_t blocks;
        int32_t video_blocks;
        int32_t padded_blocks;
        int32_t tokens_pad;
        int32_t route_words;
        int32_t n_head;
        int32_t n_batch;
        int32_t exact_prefix_blocks;
        int32_t keep_video;
        int32_t groups;
        int32_t pow2_blocks;
        uint64_t q_nb1, q_nb2, q_nb3;
        uint64_t k_nb1, k_nb2, k_nb3;
        uint64_t v_nb1, v_nb2, v_nb3;
        float scale_log2;
        int32_t reserved;
    };
    static_assert(sizeof(SparkParams) == 136, "SparkParams layout mismatch");

    static int32_t next_pow2(int64_t v) {
        int32_t p = 1;
        while (p < v && p < SPARK_MAX_BLOCKS)
            p <<= 1;
        return p;
    }

    static bool checked_mul(size_t a, size_t b, size_t& out) {
        if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
            return false;
        out = a * b;
        return true;
    }

    static bool checked_add(size_t a, size_t b, size_t& out) {
        if (b > std::numeric_limits<size_t>::max() - a)
            return false;
        out = a + b;
        return true;
    }

    static bool checked_align256(size_t bytes, size_t& out) {
        size_t padded = 0;
        if (!checked_add(bytes, 255, padded))
            return false;
        out = (padded / 256) * 256;
        return true;
    }

    static bool checked_alloc(size_t& total, size_t a, size_t b, size_t elem_size, size_t& off, size_t& sz) {
        size_t n = 0;
        size_t bytes = 0;
        size_t aligned = 0;
        size_t next = 0;
        if (!checked_mul(a, b, n) || !checked_mul(n, elem_size, bytes) ||
            !checked_align256(bytes, aligned) || !checked_add(total, aligned, next))
            return false;
        off   = total;
        sz    = aligned;
        total = next;
        return total <= MAX_WORKSPACE_BYTES;
    }

    struct SolLayout {
        int64_t lq            = 0;
        int64_t n_head        = 0;
        int64_t n_batch       = 0;
        int64_t planes        = 0;
        int64_t blocks        = 0;
        int64_t padded_blocks = 0;
        int64_t tokens_pad    = 0;
        int64_t route_words   = 0;

        size_t kp_off = 0, kp_sz = 0;
        size_t vp_off = 0, vp_sz = 0;
        size_t kc_off = 0, kc_sz = 0;
        size_t vc_off = 0, vc_sz = 0;
        size_t qm_off = 0, qm_sz = 0;
        size_t stats_off = 0, stats_sz = 0;
        size_t routes_off = 0, routes_sz = 0;
        size_t total_bytes = 0;
        bool valid         = false;

        explicit SolLayout(const ggml_tensor* q) {
            lq            = q->ne[1];
            n_head        = q->ne[2];
            n_batch       = q->ne[3];
            planes        = n_head * n_batch;
            blocks        = (lq + SOL_BLOCK - 1) / SOL_BLOCK;
            padded_blocks = ((blocks + SOL_BLOCK - 1) / SOL_BLOCK) * SOL_BLOCK;
            tokens_pad    = blocks * SOL_BLOCK;
            route_words   = (blocks + 31) / 32;

            size_t plane_blocks = 0;
            if (!checked_mul(size_t(planes), size_t(blocks), plane_blocks))
                return;

            valid =
                checked_alloc(total_bytes, size_t(planes), size_t(tokens_pad), SOL_DIM * 2, kp_off, kp_sz) &&
                checked_alloc(total_bytes, size_t(planes), size_t(tokens_pad), SOL_DIM * 2, vp_off, vp_sz) &&
                checked_alloc(total_bytes, size_t(planes), size_t(padded_blocks), SOL_DIM * 2, kc_off, kc_sz) &&
                checked_alloc(total_bytes, size_t(planes), size_t(padded_blocks), SOL_DIM * 2, vc_off, vc_sz) &&
                checked_alloc(total_bytes, size_t(planes), size_t(blocks), SOL_DIM * sizeof(float), qm_off, qm_sz) &&
                checked_alloc(total_bytes, size_t(planes), 2, SOL_DIM * sizeof(float), stats_off, stats_sz) &&
                checked_alloc(total_bytes, plane_blocks, size_t(route_words), sizeof(uint32_t), routes_off, routes_sz);
        }
    };

    struct SparkLayout {
        SolLayout base;
        int64_t prefix              = 0;
        int64_t video_len           = 0;
        int64_t exact_prefix_blocks = 0;
        int64_t video_blocks        = 0;
        int32_t pow2_blocks         = 1;

        size_t km_off = 0, km_sz = 0;
        size_t anchor_off = 0, anchor_sz = 0;
        size_t bias_off = 0, bias_sz = 0;
        size_t landmarks_off = 0, landmarks_sz = 0;
        size_t features_off = 0, features_sz = 0;
        size_t directions_off = 0, directions_sz = 0;
        size_t order_a_off = 0, order_a_sz = 0;
        size_t order_b_off = 0, order_b_sz = 0;
        size_t scores_a_off = 0, scores_a_sz = 0;
        size_t scores_b_off = 0, scores_b_sz = 0;
        size_t total_bytes = 0;
        bool valid         = false;

        SparkLayout(const ggml_tensor* q, int64_t exact_prefix)
            : base(q) {
            if (!base.valid)
                return;
            prefix              = std::min<int64_t>(base.lq, ((exact_prefix + SOL_BLOCK - 1) / SOL_BLOCK) * SOL_BLOCK);
            video_len           = base.lq - prefix;
            exact_prefix_blocks = prefix / SOL_BLOCK;
            video_blocks        = base.blocks - exact_prefix_blocks;
            pow2_blocks         = next_pow2(base.blocks);
            total_bytes         = base.total_bytes;

            const size_t planes = size_t(base.planes);
            size_t rows         = 0;
            if (!checked_mul(planes, size_t(base.lq), rows))
                return;

            valid =
                checked_alloc(total_bytes, planes, size_t(base.blocks), SOL_DIM * sizeof(float), km_off, km_sz) &&
                checked_alloc(total_bytes, planes, SOL_DIM, sizeof(float), anchor_off, anchor_sz) &&
                checked_alloc(total_bytes, planes, size_t(base.padded_blocks), sizeof(float), bias_off, bias_sz) &&
                checked_alloc(total_bytes, planes, SPARK_LANDMARKS, SOL_DIM * 2, landmarks_off, landmarks_sz) &&
                checked_alloc(total_bytes, planes, size_t(std::max<int64_t>(1, video_len)), SPARK_LANDMARKS * sizeof(float), features_off, features_sz) &&
                checked_alloc(total_bytes, planes, size_t(std::max<int64_t>(1, video_blocks)), SPARK_LANDMARKS * sizeof(float), directions_off, directions_sz) &&
                checked_alloc(total_bytes, rows, 1, sizeof(int32_t), order_a_off, order_a_sz) &&
                checked_alloc(total_bytes, rows, 1, sizeof(int32_t), order_b_off, order_b_sz) &&
                checked_alloc(total_bytes, rows, 1, sizeof(uint32_t), scores_a_off, scores_a_sz) &&
                checked_alloc(total_bytes, rows, 1, sizeof(uint32_t), scores_b_off, scores_b_sz);
        }
    };

    struct Kernels {
        id<MTLComputePipelineState> sol_pack_summarize = nil;
        id<MTLComputePipelineState> sol_statistics     = nil;
        id<MTLComputePipelineState> sol_route_mask     = nil;
        id<MTLComputePipelineState> sol_fa_mpp         = nil;

        id<MTLComputePipelineState> spark_sample     = nil;
        id<MTLComputePipelineState> spark_embed      = nil;
        id<MTLComputePipelineState> spark_init_order = nil;
        id<MTLComputePipelineState> spark_directions = nil;
        id<MTLComputePipelineState> spark_score      = nil;
        id<MTLComputePipelineState> spark_sort       = nil;
        id<MTLComputePipelineState> spark_pack_means = nil;
        id<MTLComputePipelineState> spark_anchor     = nil;
        id<MTLComputePipelineState> spark_reweight   = nil;
        id<MTLComputePipelineState> spark_topk       = nil;
        id<MTLComputePipelineState> spark_fa_mpp     = nil;

        bool supports_sol   = false;
        bool supports_spark = false;

        ggml_ext_metal_buffer_fn buffer = nullptr;
        ggml_ext_metal_submit_fn submit = nullptr;

        ~Kernels() {
            [sol_pack_summarize release];
            [sol_statistics release];
            [sol_route_mask release];
            [sol_fa_mpp release];
            [spark_sample release];
            [spark_embed release];
            [spark_init_order release];
            [spark_directions release];
            [spark_score release];
            [spark_sort release];
            [spark_pack_means release];
            [spark_anchor release];
            [spark_reweight release];
            [spark_topk release];
            [spark_fa_mpp release];
        }
    };

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* const* nodes;
        Kernels* kernels;
    };

    static size_t fa_smem_bytes() {
        return (SOL_Q * size_t(SOL_DIM) * 2 + SOL_Q * size_t(SOL_BLOCK) * 4 + SOL_Q * 4 + 16 + SOL_Q * 4 + 15) / 16 * 16;
    }

    static size_t spark_embed_smem_bytes() {
        return 32 * SOL_DIM * 2 + 32 * SPARK_LANDMARKS * sizeof(float);
    }

    static size_t spark_topk_smem_bytes(int32_t pow2_blocks, int64_t route_words) {
        const size_t raw = size_t(pow2_blocks) * (sizeof(float) + sizeof(int32_t)) +
                           SOL_DIM * sizeof(float) + size_t(route_words) * sizeof(uint32_t);
        return (raw + 15) / 16 * 16;
    }

    static bool bind_strided_tensor(ggml_ext_metal_buffer_fn get_buffer,
                                    const ggml_tensor* tensor,
                                    ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        size_t span         = ggml_type_size(tensor->type);
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (tensor->ne[d] > 1) {
                size_t delta = 0;
                if (!checked_mul(size_t(tensor->ne[d] - 1), tensor->nb[d], delta) ||
                    !checked_add(span, delta, span))
                    return false;
            }
        }
        return get_buffer(buffer, offset, span, &result);
    }

    static bool common_sparse_supports(const ggml_tensor* op) {
        const auto* q = op->src[0];
        const auto* k = op->src[1];
        const auto* v = op->src[2];
        if (q->ne[1] > INT_MAX - SOL_BLOCK || q->ne[2] > INT_MAX || q->ne[3] > INT_MAX ||
            q->ne[2] * q->ne[3] > INT_MAX)
            return false;
        return is_aligned_view(q, sizeof(float)) && is_aligned_view(k, sizeof(float)) &&
               is_aligned_view(v, sizeof(float)) && is_aligned_view(op, sizeof(float));
    }

    static bool sol_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
        SDSolAttentionParams params;
        if (!sd_ggml_sol_attn_describe(op, &params) || !common_sparse_supports(op))
            return false;
        if (op->src[0]->ne[1] - params.exact_prefix < 256)
            return false;
        return SolLayout(op->src[0]).valid;
    }

    static ggml_status sol_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        const SolLayout layout(nodes[0]->src[0]);
        if (!layout.valid)
            return GGML_STATUS_FAILED;
        *bytes = layout.total_bytes;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status sol_encode(void* command_buffer, void* user_data) {
        auto& e         = *static_cast<Execution*>(user_data);
        auto* kernels   = e.kernels;
        const auto* dst = e.nodes[0];
        SDSolAttentionParams sol_params;
        if (!sd_ggml_sol_attn_describe(dst, &sol_params))
            return GGML_STATUS_FAILED;

        const auto* q = dst->src[0];
        const auto* k = dst->src[1];
        const auto* v = dst->src[2];
        const SolLayout layout(q);
        if (!layout.valid)
            return GGML_STATUS_FAILED;

        ggml_ext_metal_buffer bq, bk, bv, bdst;
        if (!bind_strided_tensor(kernels->buffer, q, bq) || !bind_strided_tensor(kernels->buffer, k, bk) ||
            !bind_strided_tensor(kernels->buffer, v, bv) || !bind_strided_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;

        if (!e.context->workspace)
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer bkp, bvp, bkc, bvc, bqm, bstats, broutes;
        if (!kernels->buffer(e.context->workspace, layout.kp_off, layout.kp_sz, &bkp) ||
            !kernels->buffer(e.context->workspace, layout.vp_off, layout.vp_sz, &bvp) ||
            !kernels->buffer(e.context->workspace, layout.kc_off, layout.kc_sz, &bkc) ||
            !kernels->buffer(e.context->workspace, layout.vc_off, layout.vc_sz, &bvc) ||
            !kernels->buffer(e.context->workspace, layout.qm_off, layout.qm_sz, &bqm) ||
            !kernels->buffer(e.context->workspace, layout.stats_off, layout.stats_sz, &bstats) ||
            !kernels->buffer(e.context->workspace, layout.routes_off, layout.routes_sz, &broutes))
            return GGML_STATUS_FAILED;

        constexpr float kLog2E            = 1.44269504088896340736f;
        const int32_t exact_prefix_blocks = int32_t((sol_params.exact_prefix + SOL_BLOCK - 1) / SOL_BLOCK);
        SolParams params                  = {
            int32_t(layout.lq),
            int32_t(layout.blocks),
            int32_t(layout.padded_blocks),
            int32_t(layout.tokens_pad),
            int32_t(layout.route_words),
            int32_t(layout.n_head),
            int32_t(layout.n_batch),
            exact_prefix_blocks,
            uint64_t(q->nb[1]), uint64_t(q->nb[2]), uint64_t(q->nb[3]),
            uint64_t(k->nb[1]), uint64_t(k->nb[2]), uint64_t(k->nb[3]),
            uint64_t(v->nb[1]), uint64_t(v->nb[2]), uint64_t(v->nb[3]),
            sol_params.scale * kLog2E,
            sol_params.tau,
        };

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

        [encoder setComputePipelineState:kernels->sol_pack_summarize];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bv.buffer offset:bv.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)bqm.buffer offset:bqm.offset atIndex:6];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:7];
        [encoder setBuffer:(id<MTLBuffer>)bvc.buffer offset:bvc.offset atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(layout.padded_blocks), size_t(layout.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(SOL_DIM, 1, 1)];

        [encoder setComputePipelineState:kernels->sol_statistics];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bstats.buffer offset:bstats.offset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(layout.planes), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(SOL_DIM, 1, 1)];

        [encoder setComputePipelineState:kernels->sol_route_mask];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bqm.buffer offset:bqm.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bstats.buffer offset:bstats.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)broutes.buffer offset:broutes.offset atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(layout.blocks), size_t(layout.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [encoder setComputePipelineState:kernels->sol_fa_mpp];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bvc.buffer offset:bvc.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)broutes.buffer offset:broutes.offset atIndex:6];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:7];
        // Slots 8 (bias) and 9 (order) are unused by WEIGHTED=false; bind valid buffers to satisfy Metal validation.
        [encoder setBuffer:(id<MTLBuffer>)bstats.buffer offset:bstats.offset atIndex:8];
        [encoder setBuffer:(id<MTLBuffer>)broutes.buffer offset:broutes.offset atIndex:9];
        [encoder setThreadgroupMemoryLength:fa_smem_bytes() atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(layout.lq) + SOL_Q - 1) / SOL_Q, size_t(layout.n_head), size_t(layout.n_batch))
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status sol_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {context, nodes, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, sol_encode, &e);
    }

    static bool spark_supports(ggml_backend_dev_t, const ggml_tensor* op, void*) {
        SDSparkAttentionParams params;
        if (!sd_ggml_spark_attn_describe(op, &params) || !common_sparse_supports(op))
            return false;
        const auto* q        = op->src[0];
        const int64_t length = q->ne[1];
        const int64_t prefix = ((params.exact_prefix + SOL_BLOCK - 1) / SOL_BLOCK) * SOL_BLOCK;
        const int64_t blocks = (length + SOL_BLOCK - 1) / SOL_BLOCK;
        if (blocks > SPARK_MAX_BLOCKS || length - prefix < 4 * SOL_BLOCK ||
            q->ne[2] * q->ne[3] * length > INT_MAX)
            return false;
        return SparkLayout(q, params.exact_prefix).valid;
    }

    static ggml_status spark_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        SDSparkAttentionParams params;
        if (!sd_ggml_spark_attn_describe(nodes[0], &params))
            return GGML_STATUS_FAILED;
        const SparkLayout layout(nodes[0]->src[0], params.exact_prefix);
        if (!layout.valid)
            return GGML_STATUS_FAILED;
        *bytes = layout.total_bytes;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status spark_encode(void* command_buffer, void* user_data) {
        auto& e         = *static_cast<Execution*>(user_data);
        auto* kernels   = e.kernels;
        const auto* dst = e.nodes[0];
        SDSparkAttentionParams spark_params;
        if (!sd_ggml_spark_attn_describe(dst, &spark_params))
            return GGML_STATUS_FAILED;

        const auto* q = dst->src[0];
        const auto* k = dst->src[1];
        const auto* v = dst->src[2];
        const SparkLayout sl(q, spark_params.exact_prefix);
        if (!sl.valid)
            return GGML_STATUS_FAILED;
        const auto& bl = sl.base;

        ggml_ext_metal_buffer bq, bk, bv, bdst;
        if (!bind_strided_tensor(kernels->buffer, q, bq) || !bind_strided_tensor(kernels->buffer, k, bk) ||
            !bind_strided_tensor(kernels->buffer, v, bv) || !bind_strided_tensor(kernels->buffer, dst, bdst))
            return GGML_STATUS_FAILED;

        if (!e.context->workspace)
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer bkp, bvp, bkc, bvc, bqm, broutes;
        ggml_ext_metal_buffer bkm, banchor, bbias, blandmarks, bfeatures, bdirections;
        ggml_ext_metal_buffer border_a, border_b, bscores_a, bscores_b;
        auto get_ws = [&](size_t off, size_t sz, ggml_ext_metal_buffer& out) {
            return kernels->buffer(e.context->workspace, off, sz, &out);
        };
        if (!get_ws(bl.kp_off, bl.kp_sz, bkp) ||
            !get_ws(bl.vp_off, bl.vp_sz, bvp) ||
            !get_ws(bl.kc_off, bl.kc_sz, bkc) ||
            !get_ws(bl.vc_off, bl.vc_sz, bvc) ||
            !get_ws(bl.qm_off, bl.qm_sz, bqm) ||
            !get_ws(bl.routes_off, bl.routes_sz, broutes) ||
            !get_ws(sl.km_off, sl.km_sz, bkm) ||
            !get_ws(sl.anchor_off, sl.anchor_sz, banchor) ||
            !get_ws(sl.bias_off, sl.bias_sz, bbias) ||
            !get_ws(sl.landmarks_off, sl.landmarks_sz, blandmarks) ||
            !get_ws(sl.features_off, sl.features_sz, bfeatures) ||
            !get_ws(sl.directions_off, sl.directions_sz, bdirections) ||
            !get_ws(sl.order_a_off, sl.order_a_sz, border_a) ||
            !get_ws(sl.order_b_off, sl.order_b_sz, border_b) ||
            !get_ws(sl.scores_a_off, sl.scores_a_sz, bscores_a) ||
            !get_ws(sl.scores_b_off, sl.scores_b_sz, bscores_b))
            return GGML_STATUS_FAILED;

        constexpr float kLog2E   = 1.44269504088896340736f;
        const int32_t keep_video = int32_t(std::ceil(spark_params.density * float(sl.video_blocks)));
        const float scale_log2   = spark_params.scale * kLog2E;

        SparkParams sp = {
            int32_t(bl.lq),
            int32_t(sl.prefix),
            int32_t(sl.video_len),
            int32_t(bl.blocks),
            int32_t(sl.video_blocks),
            int32_t(bl.padded_blocks),
            int32_t(bl.tokens_pad),
            int32_t(bl.route_words),
            int32_t(bl.n_head),
            int32_t(bl.n_batch),
            int32_t(sl.exact_prefix_blocks),
            keep_video,
            1,
            sl.pow2_blocks,
            uint64_t(q->nb[1]), uint64_t(q->nb[2]), uint64_t(q->nb[3]),
            uint64_t(k->nb[1]), uint64_t(k->nb[2]), uint64_t(k->nb[3]),
            uint64_t(v->nb[1]), uint64_t(v->nb[2]), uint64_t(v->nb[3]),
            scale_log2,
            0,
        };

        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];

        [encoder setComputePipelineState:kernels->spark_init_order];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:1];
        [encoder dispatchThreads:MTLSizeMake(size_t(bl.lq), size_t(bl.planes), 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [encoder setComputePipelineState:kernels->spark_sample];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)blandmarks.buffer offset:blandmarks.offset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(SPARK_LANDMARKS, size_t(bl.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(SOL_DIM, 1, 1)];

        [encoder setComputePipelineState:kernels->spark_embed];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)blandmarks.buffer offset:blandmarks.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bfeatures.buffer offset:bfeatures.offset atIndex:3];
        [encoder setThreadgroupMemoryLength:spark_embed_smem_bytes() atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(sl.video_len) + 31) / 32, size_t(bl.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        for (int32_t groups = 1; groups < sl.video_blocks; groups *= 2) {
            sp.groups = groups;
            [encoder setComputePipelineState:kernels->spark_directions];
            [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bfeatures.buffer offset:bfeatures.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)bdirections.buffer offset:bdirections.offset atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(size_t(groups), size_t(bl.planes), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [encoder setComputePipelineState:kernels->spark_score];
            [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bfeatures.buffer offset:bfeatures.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)bdirections.buffer offset:bdirections.offset atIndex:3];
            [encoder setBuffer:(id<MTLBuffer>)bscores_a.buffer offset:bscores_a.offset atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake((size_t(sl.video_len) + 3) / 4, size_t(bl.planes), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

            [encoder setComputePipelineState:kernels->spark_sort];
            [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)bscores_a.buffer offset:bscores_a.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)bscores_b.buffer offset:bscores_b.offset atIndex:2];
            [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:3];
            [encoder setBuffer:(id<MTLBuffer>)border_b.buffer offset:border_b.offset atIndex:4];
            [encoder dispatchThreadgroups:MTLSizeMake(size_t(groups), size_t(bl.planes), 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        }

        [encoder setComputePipelineState:kernels->spark_pack_means];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bv.buffer offset:bv.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:6];
        [encoder setBuffer:(id<MTLBuffer>)bqm.buffer offset:bqm.offset atIndex:7];
        [encoder setBuffer:(id<MTLBuffer>)bkm.buffer offset:bkm.offset atIndex:8];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(bl.blocks), size_t(bl.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(SOL_DIM, 1, 1)];

        [encoder setComputePipelineState:kernels->spark_anchor];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bqm.buffer offset:bqm.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)banchor.buffer offset:banchor.offset atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(bl.planes), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(SOL_DIM, 1, 1)];

        [encoder setComputePipelineState:kernels->spark_reweight];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bk.buffer offset:bk.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bv.buffer offset:bv.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)banchor.buffer offset:banchor.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)bvc.buffer offset:bvc.offset atIndex:6];
        [encoder setBuffer:(id<MTLBuffer>)bbias.buffer offset:bbias.offset atIndex:7];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(bl.padded_blocks), size_t(bl.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

        [encoder setComputePipelineState:kernels->spark_topk];
        [encoder setBytes:&sp length:sizeof(sp) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bqm.buffer offset:bqm.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bkm.buffer offset:bkm.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)broutes.buffer offset:broutes.offset atIndex:3];
        [encoder setThreadgroupMemoryLength:spark_topk_smem_bytes(sl.pow2_blocks, bl.route_words) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake(size_t(bl.blocks), size_t(bl.planes), 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        SolParams fa_params = {
            int32_t(bl.lq),
            int32_t(bl.blocks),
            int32_t(bl.padded_blocks),
            int32_t(bl.tokens_pad),
            int32_t(bl.route_words),
            int32_t(bl.n_head),
            int32_t(bl.n_batch),
            int32_t(sl.exact_prefix_blocks),
            uint64_t(q->nb[1]), uint64_t(q->nb[2]), uint64_t(q->nb[3]),
            uint64_t(k->nb[1]), uint64_t(k->nb[2]), uint64_t(k->nb[3]),
            uint64_t(v->nb[1]), uint64_t(v->nb[2]), uint64_t(v->nb[3]),
            scale_log2,
            0.0f,
        };
        [encoder setComputePipelineState:kernels->spark_fa_mpp];
        [encoder setBytes:&fa_params length:sizeof(fa_params) atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bq.buffer offset:bq.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bkp.buffer offset:bkp.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)bvp.buffer offset:bvp.offset atIndex:3];
        [encoder setBuffer:(id<MTLBuffer>)bkc.buffer offset:bkc.offset atIndex:4];
        [encoder setBuffer:(id<MTLBuffer>)bvc.buffer offset:bvc.offset atIndex:5];
        [encoder setBuffer:(id<MTLBuffer>)broutes.buffer offset:broutes.offset atIndex:6];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:7];
        [encoder setBuffer:(id<MTLBuffer>)bbias.buffer offset:bbias.offset atIndex:8];
        [encoder setBuffer:(id<MTLBuffer>)border_a.buffer offset:border_a.offset atIndex:9];
        [encoder setThreadgroupMemoryLength:fa_smem_bytes() atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((size_t(bl.lq) + SOL_Q - 1) / SOL_Q, size_t(bl.n_head), size_t(bl.n_batch))
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];

        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status spark_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {context, nodes, static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, spark_encode, &e);
    }

}

void sd_ggml_register_metal_sol_attn(ggml_backend_dev_t device) {
    using namespace sd_metal_sol;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    const bool sol_disabled   = std::getenv("SD_METAL_SOL_DISABLE") != nullptr;
    const bool spark_disabled = std::getenv("SD_METAL_SPARK_DISABLE") != nullptr;
    if ((sol_disabled && spark_disabled) || std::getenv("GGML_METAL_TENSOR_DISABLE"))
        return;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
            // Unlike dense GEMM/FlashAttention, ggml has no native Metal Sol/Spark sparse-attention
            // kernel on M5/M6, so gate directly on Metal 4 support rather than Apple9-only eligibility.
            constexpr MTLGPUFamily kMetal4 = static_cast<MTLGPUFamily>(5002);
            if (!metal || ![metal supportsFamily:kMetal4])
                return;
            NSError* error             = nil;
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.languageVersion    = static_cast<MTLLanguageVersion>(4 << 16);
            id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_sol_attn_mpp_source] options:options error:&error];
            [options release];
            if (!library) {
                NSLog(@"sd.cpp Metal Sparse-Attn MPP compilation failed: %@", error);
                return;
            }
            auto kernels    = std::make_unique<Kernels>();
            kernels->buffer = get_buffer;
            kernels->submit = submit;
            auto pipeline   = [&](NSString* name) {
                NSError* ps_err                = nil;
                id<MTLFunction> fn             = [library newFunctionWithName:name];
                id<MTLComputePipelineState> ps = fn ? [metal newComputePipelineStateWithFunction:fn error:&ps_err] : nil;
                if (!ps && ps_err) {
                    NSLog(@"sd.cpp Metal Sparse-Attn pipeline %@ failed: %@", name, ps_err);
                }
                [fn release];
                return ps;
            };
            kernels->sol_pack_summarize = pipeline(@"sd_sol_pack_summarize");
            kernels->sol_statistics     = pipeline(@"sd_sol_statistics");
            kernels->sol_route_mask     = pipeline(@"sd_sol_route_mask");
            kernels->sol_fa_mpp         = pipeline(@"sd_sol_fa_mpp_d128");

            kernels->spark_sample     = pipeline(@"sd_spark_sample_queries");
            kernels->spark_embed      = pipeline(@"sd_spark_embed_keys");
            kernels->spark_init_order = pipeline(@"sd_spark_init_order");
            kernels->spark_directions = pipeline(@"sd_spark_split_directions");
            kernels->spark_score      = pipeline(@"sd_spark_score_split");
            kernels->spark_sort       = pipeline(@"sd_spark_segment_radix_sort");
            kernels->spark_pack_means = pipeline(@"sd_spark_pack_and_means");
            kernels->spark_anchor     = pipeline(@"sd_spark_query_anchor");
            kernels->spark_reweight   = pipeline(@"sd_spark_reweight");
            kernels->spark_topk       = pipeline(@"sd_spark_topk");
            kernels->spark_fa_mpp     = pipeline(@"sd_spark_fa_mpp_d128");
            [library release];

            const NSUInteger max_tg_mem = metal.maxThreadgroupMemoryLength;
            auto ok_ps                  = [](id<MTLComputePipelineState> ps, NSUInteger min_threads, bool simd32) {
                return ps != nil && ps.maxTotalThreadsPerThreadgroup >= min_threads &&
                       (!simd32 || ps.threadExecutionWidth == 32);
            };
            kernels->supports_sol = !sol_disabled &&
                ok_ps(kernels->sol_pack_summarize, 128, false) &&
                ok_ps(kernels->sol_statistics, 128, false) &&
                ok_ps(kernels->sol_route_mask, 128, true) &&
                ok_ps(kernels->sol_fa_mpp, 256, true) &&
                kernels->sol_fa_mpp.staticThreadgroupMemoryLength + fa_smem_bytes() <= max_tg_mem;

            kernels->supports_spark = !spark_disabled &&
                ok_ps(kernels->spark_sample, 128, false) &&
                ok_ps(kernels->spark_embed, 128, true) &&
                kernels->spark_embed.staticThreadgroupMemoryLength + spark_embed_smem_bytes() <= max_tg_mem &&
                ok_ps(kernels->spark_init_order, 256, false) &&
                ok_ps(kernels->spark_directions, 32, true) &&
                ok_ps(kernels->spark_score, 128, true) &&
                ok_ps(kernels->spark_sort, 256, true) &&
                ok_ps(kernels->spark_pack_means, 128, false) &&
                ok_ps(kernels->spark_anchor, 128, false) &&
                ok_ps(kernels->spark_reweight, 128, true) &&
                ok_ps(kernels->spark_topk, 256, true) &&
                kernels->spark_topk.staticThreadgroupMemoryLength + spark_topk_smem_bytes(SPARK_MAX_BLOCKS, SPARK_MAX_BLOCKS / 32) <= max_tg_mem &&
                ok_ps(kernels->spark_fa_mpp, 256, true) &&
                kernels->spark_fa_mpp.staticThreadgroupMemoryLength + fa_smem_bytes() <= max_tg_mem;

            if (!kernels->supports_sol && !kernels->supports_spark)
                return;

            ggml_ext_kernel_desc desc = {};
            desc.abi_version          = GGML_EXT_ABI_VERSION;
            desc.op                   = GGML_OP_CUSTOM;
            desc.priority             = 100;
            desc.destroy              = [](void*, void*) {};
            desc.user_data            = kernels.get();

            if (kernels->supports_sol) {
                desc.name      = "sd.sol_attn.metal.mpp.v1";
                desc.custom_op = sd_ggml_sol_attn_op();
                desc.supports  = sol_supports;
                desc.prepare   = sol_prepare;
                desc.execute   = sol_execute;
                GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            }
            if (kernels->supports_spark) {
                desc.name      = "sd.spark_attn.metal.mpp.v1";
                desc.custom_op = sd_ggml_spark_attn_op();
                desc.supports  = spark_supports;
                desc.prepare   = spark_prepare;
                desc.execute   = spark_execute;
                GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
            }

            static std::vector<std::unique_ptr<Kernels>> registrations;
            registrations.push_back(std::move(kernels));
        }
    }
}
