#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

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
    int32_t _pad0;
};

static inline uint32_t float_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f to +0.0f to match CUB ordering
    uint32_t u = as_type<uint32_t>(f);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

static inline int spark_boundary(int group, int groups, int video_blocks, int prefix, int length) {
    return min(length, prefix + (group * video_blocks / groups) * 64);
}

// ============================================================================
// Sol-Attn kernels
// ============================================================================

kernel void sd_sol_pack_summarize(
    constant SolParams& p [[buffer(0)]],
    device const char* q_buf [[buffer(1)]],
    device const char* k_buf [[buffer(2)]],
    device const char* v_buf [[buffer(3)]],
    device bfloat* kp [[buffer(4)]],
    device bfloat* vp [[buffer(5)]],
    device float* qm [[buffer(6)]],
    device bfloat* kc [[buffer(7)]],
    device bfloat* vc [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int BLK = 64;
    const int blk = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int d = int(tid);
    const uint64_t kc_off = ((uint64_t)plane * p.padded_blocks + blk) * D + d;
    if (blk >= p.blocks) {
        kc[kc_off] = bfloat(0.0f);
        vc[kc_off] = bfloat(0.0f);
        return;
    }

    const int head = plane % p.n_head;
    const int batch = plane / p.n_head;
    device const char* q_plane = q_buf + (uint64_t)head * p.q_nb2 + (uint64_t)batch * p.q_nb3;
    device const char* k_plane = k_buf + (uint64_t)head * p.k_nb2 + (uint64_t)batch * p.k_nb3;
    device const char* v_plane = v_buf + (uint64_t)head * p.v_nb2 + (uint64_t)batch * p.v_nb3;

    const int tok0 = blk * BLK;
    const int count = min(BLK, p.lq - tok0);
    const uint64_t dst_plane = (uint64_t)plane * p.tokens_pad;
    float sum_q = 0.0f;
    float sum_k = 0.0f;
    float sum_v = 0.0f;
    for (int i = 0; i < BLK; ++i) {
        const uint64_t dst_off = (dst_plane + tok0 + i) * D + d;
        if (i < count) {
            const int tok = tok0 + i;
            const bfloat qb = bfloat(((device const float*)(q_plane + (uint64_t)tok * p.q_nb1))[d]);
            const bfloat kb = bfloat(((device const float*)(k_plane + (uint64_t)tok * p.k_nb1))[d]);
            const bfloat vb = bfloat(((device const float*)(v_plane + (uint64_t)tok * p.v_nb1))[d]);
            kp[dst_off] = kb;
            vp[dst_off] = vb;
            sum_q += float(qb);
            sum_k += float(kb);
            sum_v += float(vb);
        } else {
            kp[dst_off] = bfloat(0.0f);
            vp[dst_off] = bfloat(0.0f);
        }
    }
    const float inv = 1.0f / float(count);
    qm[((uint64_t)plane * p.blocks + blk) * D + d] = sum_q * inv;
    kc[kc_off] = bfloat(sum_k * inv);
    vc[kc_off] = bfloat(sum_v * inv);
}

kernel void sd_sol_statistics(
    constant SolParams& p [[buffer(0)]],
    device const bfloat* kc [[buffer(1)]],
    device float* stats [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 128;
    const int plane = int(tgpig.x);
    const int d = int(tid);
    device const bfloat* kc_p = kc + (uint64_t)plane * p.padded_blocks * D + d;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int b = 0; b < p.blocks; ++b) {
        const float val = float(kc_p[(uint64_t)b * D]);
        sum += val;
        sum_sq += val * val;
    }
    const float inv = 1.0f / float(p.blocks);
    const float mean = sum * inv;
    stats[((uint64_t)plane * 2 + 0) * D + d] = mean;
    stats[((uint64_t)plane * 2 + 1) * D + d] = max(sum_sq * inv - mean * mean, 0.0f);
}

kernel void sd_sol_route_mask(
    constant SolParams& p [[buffer(0)]],
    device const float* qm [[buffer(1)]],
    device const bfloat* kc [[buffer(2)]],
    device const float* stats [[buffer(3)]],
    device uint32_t* routes [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 128;
    const int q_blk = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int tiitg = int(sgitg) * 32 + int(tiisg);

    threadgroup float tq[D];
    threadgroup float sm[4];
    threadgroup float sv[4];
    threadgroup float tg_thresh;
    threadgroup uint32_t tg_sel[32];

    const float q_val = qm[((uint64_t)plane * p.blocks + q_blk) * D + tiitg];
    tq[tiitg] = q_val;
    const float m_part = simd_sum(q_val * stats[((uint64_t)plane * 2 + 0) * D + tiitg]);
    const float v_part = simd_sum(q_val * q_val * stats[((uint64_t)plane * 2 + 1) * D + tiitg]);
    if (tiisg == 0) {
        sm[sgitg] = m_part;
        sv[sgitg] = v_part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        const float mean = sm[0] + sm[1] + sm[2] + sm[3];
        const float var = sv[0] + sv[1] + sv[2] + sv[3];
        tg_thresh = mean * p.scale_log2 + p.tau * sqrt(max(var * p.scale_log2 * p.scale_log2, 0.0f) + 1.0e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float thresh = tg_thresh;
    device const bfloat* kc_p = kc + (uint64_t)plane * p.padded_blocks * D;
    device uint32_t* route_dst = routes + ((uint64_t)plane * p.blocks + q_blk) * p.route_words;

    for (int w = 0; w < p.route_words; ++w) {
        for (int c = int(sgitg); c < 32; c += 4) {
            const int b = w * 32 + c;
            bool sel = false;
            if (b < p.blocks) {
                if (q_blk < p.exact_prefix_blocks || b < p.exact_prefix_blocks || abs(q_blk - b) <= 1) {
                    sel = true;
                } else {
                    device const bfloat* kb = kc_p + (uint64_t)b * D;
                    float dot = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int d = k * 32 + int(tiisg);
                        dot += tq[d] * float(kb[d]);
                    }
                    dot = simd_sum(dot);
                    sel = (dot * p.scale_log2) > thresh;
                }
            }
            if (tiisg == 0) {
                tg_sel[c] = sel ? (1u << c) : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            const uint32_t mask = simd_sum(tg_sel[tiisg]);
            if (tiisg == 0) {
                route_dst[w] = mask;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// Spark-Attn clustering, reweighting, and top-k routing kernels
// ============================================================================

kernel void sd_spark_sample_queries(
    constant SparkParams& p [[buffer(0)]],
    device const char* q_buf [[buffer(1)]],
    device bfloat* landmarks [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int LM = 32;
    const int i = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int d = int(tid);
    const int head = plane % p.n_head;
    const int batch = plane / p.n_head;
    const int tok = int(((int64_t)i * 2 + 1) * p.lq / (2 * LM));
    device const char* q_row = q_buf + (uint64_t)tok * p.q_nb1 + (uint64_t)head * p.q_nb2 + (uint64_t)batch * p.q_nb3;
    landmarks[((uint64_t)plane * LM + i) * D + d] = bfloat(((device const float*)q_row)[d]);
}

kernel void sd_spark_embed_keys(
    constant SparkParams& p [[buffer(0)]],
    device const char* k_buf [[buffer(1)]],
    device const bfloat* landmarks [[buffer(2)]],
    device float* features [[buffer(3)]],
    threadgroup char* shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int LM = 32;
    constexpr int TK = 32;
    constexpr int NSG = 4;
    const int plane = int(tgpig.y);
    const int first = int(tgpig.x) * TK;
    const int tiitg = int(sgitg) * 32 + int(tiisg);
    const int head = plane % p.n_head;
    const int batch = plane / p.n_head;
    device const char* k_plane = k_buf + (uint64_t)head * p.k_nb2 + (uint64_t)batch * p.k_nb3;

    threadgroup bfloat* sk = (threadgroup bfloat*)shmem;            // [32, 128] = 8192 B
    threadgroup float*  sp = (threadgroup float*)(sk + TK * D);     // [32, 32]  = 4096 B

    for (int i = tiitg; i < TK * D; i += NSG * 32) {
        const int r = i / D;
        const int d = i % D;
        const int vtok = first + r;
        float val = 0.0f;
        if (vtok < p.video_len) {
            val = ((device const float*)(k_plane + (uint64_t)(p.prefix + vtok) * p.k_nb1))[d];
        }
        sk[i] = bfloat(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tk = tensor(sk, dextents<int32_t, 2>(D, TK));
    auto tl = tensor((device bfloat*)(landmarks + (uint64_t)plane * LM * D),
                     dextents<int32_t, 2>(D, LM), array<int, 2>({1, D}));
    auto tp = tensor(sp, dextents<int32_t, 2>(LM, TK));

    matmul2d<matmul2d_descriptor(TK, LM, D, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<NSG>> mm;
    mm.run(tk, tl, tp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = int(sgitg); r < TK; r += NSG) {
        const int vtok = first + r;
        if (vtok < p.video_len) {
            const float x = sp[r * LM + tiisg];
            const float norm2 = simd_sum(x * x);
            features[((uint64_t)plane * p.video_len + vtok) * LM + tiisg] = norm2 > 0.0f ? (x * rsqrt(norm2)) : 0.0f;
        }
    }
}

kernel void sd_spark_init_order(
    constant SparkParams& p [[buffer(0)]],
    device int32_t* order [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    const int tok = int(gid.x);
    const int plane = int(gid.y);
    if (tok < p.lq && plane < p.n_head * p.n_batch) {
        order[(uint64_t)plane * p.lq + tok] = tok;
    }
}

kernel void sd_spark_split_directions(
    constant SparkParams& p [[buffer(0)]],
    device const int32_t* order [[buffer(1)]],
    device const float* features [[buffer(2)]],
    device float* directions [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]])
{
    constexpr int LM = 32;
    const int group = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int begin = spark_boundary(group, p.groups, p.video_blocks, p.prefix, p.lq);
    const int end = spark_boundary(group + 1, p.groups, p.video_blocks, p.prefix, p.lq);
    const uint64_t dir_off = ((uint64_t)plane * p.groups + group) * LM + lane;
    if (end - begin <= 64) {
        directions[dir_off] = 0.0f;
        return;
    }

    device const int32_t* rows = order + (uint64_t)plane * p.lq;
    device const float* emb = features + (uint64_t)plane * p.video_len * LM;

    auto get_feat = [&](int sample) -> float {
        const int idx = begin + ((2 * sample + 1) * (end - begin)) / (2 * LM);
        const int tok = rows[idx] - p.prefix;
        return emb[(uint64_t)tok * LM + lane];
    };

    float left = get_feat(0);
    float right = left;
    float smallest = INFINITY;
    for (int i = 0; i < LM; ++i) {
        const float val = get_feat(i);
        const float sim = simd_sum(val * left);
        if (sim < smallest) {
            smallest = sim;
            right = val;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        float lsum = 0.0f;
        float rsum = 0.0f;
        for (int i = 0; i < LM; ++i) {
            const float val = get_feat(i);
            if (simd_sum(val * (right - left)) > 0.0f) {
                rsum += val;
            } else {
                lsum += val;
            }
        }
        const float lnorm = simd_sum(lsum * lsum);
        const float rnorm = simd_sum(rsum * rsum);
        if (lnorm > 0.0f) left = lsum * rsqrt(lnorm);
        if (rnorm > 0.0f) right = rsum * rsqrt(rnorm);
    }
    directions[dir_off] = right - left;
}

kernel void sd_spark_score_split(
    constant SparkParams& p [[buffer(0)]],
    device const int32_t* order [[buffer(1)]],
    device const float* features [[buffer(2)]],
    device const float* directions [[buffer(3)]],
    device uint32_t* scores [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int LM = 32;
    const int plane = int(tgpig.y);
    const int vtok = int(tgpig.x) * 4 + int(sgitg);
    if (vtok >= p.video_len) return;
    const int tok = p.prefix + vtok;
    const int blk = vtok / 64;
    const int group = ((blk + 1) * p.groups - 1) / p.video_blocks;
    const uint64_t idx = (uint64_t)plane * p.lq + tok;
    const int orig = order[idx] - p.prefix;
    const float val = features[((uint64_t)plane * p.video_len + orig) * LM + lane];
    const float dir = directions[((uint64_t)plane * p.groups + group) * LM + lane];
    const float sc = simd_sum(val * dir);
    if (lane == 0) {
        scores[idx] = float_to_sortable_u32(sc);
    }
}

// Stable 8-pass 4-bit (16-bin) segmented radix sort of (uint32_t key, int32_t order) pairs.
// Runs 1 threadgroup (256 threads = 8 simdgroups) per segment; even pass count writes back into A.
kernel void sd_spark_segment_radix_sort(
    constant SparkParams& p [[buffer(0)]],
    device uint32_t* keys_a [[buffer(1)]],
    device uint32_t* keys_b [[buffer(2)]],
    device int32_t* vals_a [[buffer(3)]],
    device int32_t* vals_b [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    const int group = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int begin = spark_boundary(group, p.groups, p.video_blocks, p.prefix, p.lq);
    const int end = spark_boundary(group + 1, p.groups, p.video_blocks, p.prefix, p.lq);
    if (end - begin <= 64) return;

    const int tiitg = int(sgitg) * 32 + int(lane);
    const uint64_t base_off = (uint64_t)plane * p.lq;

    threadgroup uint32_t tg_sg_cnt[8][16];
    threadgroup uint32_t tg_off[16];

    for (int pass = 0; pass < 8; ++pass) {
        const uint shift = uint(pass) * 4u;
        device const uint32_t* src_k = ((pass & 1) == 0 ? keys_a : keys_b) + base_off;
        device uint32_t*       dst_k = ((pass & 1) == 0 ? keys_b : keys_a) + base_off;
        device const int32_t*  src_v = ((pass & 1) == 0 ? vals_a : vals_b) + base_off;
        device int32_t*        dst_v = ((pass & 1) == 0 ? vals_b : vals_a) + base_off;

        uint32_t lc[16];
#pragma unroll
        for (uint b = 0; b < 16; ++b) lc[b] = 0u;

        for (int chunk = begin; chunk < end; chunk += 256) {
            const int idx = chunk + tiitg;
            const bool valid = idx < end;
            const uint d = valid ? ((src_k[idx] >> shift) & 15u) : 16u;
#pragma unroll
            for (uint b = 0; b < 16; ++b) {
                const uint64_t vote = uint64_t(simd_vote::vote_t(simd_ballot(valid && d == b)));
                if (lane == 0) lc[b] += uint32_t(popcount(vote));
            }
        }
        if (lane == 0) {
#pragma unroll
            for (uint b = 0; b < 16; ++b) tg_sg_cnt[sgitg][b] = lc[b];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            uint32_t acc = 0u;
            for (uint b = 0; b < 16; ++b) {
                uint32_t tot = 0u;
                for (uint s = 0; s < 8; ++s) tot += tg_sg_cnt[s][b];
                tg_off[b] = acc;
                acc += tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int chunk = begin; chunk < end; chunk += 256) {
            const int idx = chunk + tiitg;
            const bool valid = idx < end;
            const uint32_t key = valid ? src_k[idx] : 0u;
            const int32_t val = valid ? src_v[idx] : 0;
            const uint d = valid ? ((key >> shift) & 15u) : 16u;
            uint32_t my_in_sg = 0u;
            const uint64_t lane_mask = (1ULL << uint(lane)) - 1ULL;
#pragma unroll
            for (uint b = 0; b < 16; ++b) {
                const uint64_t vote = uint64_t(simd_vote::vote_t(simd_ballot(valid && d == b)));
                if (lane == 0) tg_sg_cnt[sgitg][b] = uint32_t(popcount(vote));
                if (valid && d == b) my_in_sg = uint32_t(popcount(vote & lane_mask));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                uint32_t before = 0u;
                for (uint s = 0; s < uint(sgitg); ++s) before += tg_sg_cnt[s][d];
                const uint32_t pos = uint32_t(begin) + tg_off[d] + before + my_in_sg;
                dst_k[pos] = key;
                dst_v[pos] = val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tiitg < 16) {
                uint32_t ctot = 0u;
                for (uint s = 0; s < 8; ++s) ctot += tg_sg_cnt[s][tiitg];
                tg_off[tiitg] += ctot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Ensure device-memory writes from all simdgroups are visible before the next pass reads them.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void sd_spark_pack_and_means(
    constant SparkParams& p [[buffer(0)]],
    device const char* q_buf [[buffer(1)]],
    device const char* k_buf [[buffer(2)]],
    device const char* v_buf [[buffer(3)]],
    device const int32_t* order [[buffer(4)]],
    device bfloat* kp [[buffer(5)]],
    device bfloat* vp [[buffer(6)]],
    device float* qm [[buffer(7)]],
    device float* km [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int BLK = 64;
    const int blk = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int d = int(tid);
    const int head = plane % p.n_head;
    const int batch = plane / p.n_head;

    device const char* q_plane = q_buf + (uint64_t)head * p.q_nb2 + (uint64_t)batch * p.q_nb3;
    device const char* k_plane = k_buf + (uint64_t)head * p.k_nb2 + (uint64_t)batch * p.k_nb3;
    device const char* v_plane = v_buf + (uint64_t)head * p.v_nb2 + (uint64_t)batch * p.v_nb3;
    device const int32_t* ord_p = order + (uint64_t)plane * p.lq;

    const int tok0 = blk * BLK;
    const int count = min(BLK, p.lq - tok0);
    const uint64_t dst_plane = (uint64_t)plane * p.tokens_pad;
    float sq = 0.0f;
    float sk = 0.0f;
    for (int i = 0; i < BLK; ++i) {
        const uint64_t dst_off = (dst_plane + tok0 + i) * D + d;
        if (i < count) {
            const int orig = ord_p[tok0 + i];
            const float qf = ((device const float*)(q_plane + (uint64_t)orig * p.q_nb1))[d];
            const float kf = ((device const float*)(k_plane + (uint64_t)orig * p.k_nb1))[d];
            const float vf = ((device const float*)(v_plane + (uint64_t)orig * p.v_nb1))[d];
            kp[dst_off] = bfloat(kf);
            vp[dst_off] = bfloat(vf);
            sq += qf;
            sk += kf;
        } else {
            kp[dst_off] = bfloat(0.0f);
            vp[dst_off] = bfloat(0.0f);
        }
    }
    const float inv = 1.0f / float(count);
    const uint64_t m_off = ((uint64_t)plane * p.blocks + blk) * D + d;
    qm[m_off] = sq * inv;
    km[m_off] = sk * inv;
}

kernel void sd_spark_query_anchor(
    constant SparkParams& p [[buffer(0)]],
    device const float* qm [[buffer(1)]],
    device float* anchor [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr int D = 128;
    const int plane = int(tgpig.x);
    const int d = int(tid);
    device const float* qm_p = qm + (uint64_t)plane * p.blocks * D + d;
    float sum = 0.0f;
    for (int b = 0; b < p.blocks; ++b) {
        const int cnt = min(64, p.lq - b * 64);
        sum += qm_p[(uint64_t)b * D] * float(cnt);
    }
    anchor[(uint64_t)plane * D + d] = sum / float(p.lq);
}

// Computes anchor-reweighted block proxies (kc, vc, bias) directly from F32 strided K/V
// before converting the final proxy vectors to bfloat (matching CUDA spark_reweight).
kernel void sd_spark_reweight(
    constant SparkParams& p [[buffer(0)]],
    device const char* k_buf [[buffer(1)]],
    device const char* v_buf [[buffer(2)]],
    device const int32_t* order [[buffer(3)]],
    device const float* anchor [[buffer(4)]],
    device bfloat* kc [[buffer(5)]],
    device bfloat* vc [[buffer(6)]],
    device float* bias [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int BLK = 64;
    constexpr float kNegInf = -FLT_MAX / 2.0f;
    const int blk = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int d = int(sgitg) * 32 + int(lane);

    const uint64_t kc_off = ((uint64_t)plane * p.padded_blocks + blk) * D + d;
    const uint64_t b_off = (uint64_t)plane * p.padded_blocks + blk;
    if (blk >= p.blocks) {
        kc[kc_off] = bfloat(0.0f);
        vc[kc_off] = bfloat(0.0f);
        if (d == 0) bias[b_off] = 0.0f;
        return;
    }

    const int head = plane % p.n_head;
    const int batch = plane / p.n_head;
    device const char* k_plane = k_buf + (uint64_t)head * p.k_nb2 + (uint64_t)batch * p.k_nb3;
    device const char* v_plane = v_buf + (uint64_t)head * p.v_nb2 + (uint64_t)batch * p.v_nb3;

    const int tok0 = blk * BLK;
    const int count = min(BLK, p.lq - tok0);
    device const int32_t* ord_blk = order + (uint64_t)plane * p.lq + tok0;
    device const float* q_anc = anchor + (uint64_t)plane * D;

    threadgroup float tq[D];
    threadgroup float w[BLK];
    threadgroup int32_t tg_ord[BLK];
    threadgroup float mass;
    threadgroup float dots[4];

    tq[d] = q_anc[d];
    if (d < BLK) {
        tg_ord[d] = (d < count) ? ord_blk[d] : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(sgitg); i < BLK; i += 4) {
        float dot = 0.0f;
        if (i < count) {
            device const float* ki = (device const float*)(k_plane + (uint64_t)tg_ord[i] * p.k_nb1);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ch = k * 32 + int(lane);
                dot += tq[ch] * ki[ch];
            }
        }
        dot = simd_sum(dot);
        if (lane == 0) {
            w[i] = (i < count) ? (dot * p.scale_log2) : kNegInf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        const float a = w[lane];
        const float b = w[lane + 32];
        const float mx = simd_max(max(a, b));
        const float wa = (int(lane) < count) ? exp2(a - mx) : 0.0f;
        const float wb = (int(lane) + 32 < count) ? exp2(b - mx) : 0.0f;
        const float sum = simd_sum(wa + wb);
        const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
        w[lane] = wa * inv;
        w[lane + 32] = wb * inv;
        if (lane == 0) mass = mx + log2(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sk = 0.0f;
    float sv = 0.0f;
    for (int i = 0; i < count; ++i) {
        const float wi = w[i];
        const uint64_t orig = (uint64_t)tg_ord[i];
        sk += wi * ((device const float*)(k_plane + orig * p.k_nb1))[d];
        sv += wi * ((device const float*)(v_plane + orig * p.v_nb1))[d];
    }
    const bfloat kb = bfloat(sk);
    kc[kc_off] = kb;
    vc[kc_off] = bfloat(sv);

    const float dot_part = simd_sum(tq[d] * float(kb));
    if (lane == 0) dots[sgitg] = dot_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
        bias[b_off] = mass - p.scale_log2 * (dots[0] + dots[1] + dots[2] + dots[3]);
    }
}

// Top-k block selection per query block using threadgroup bitonic sort (up to 2048 blocks).
kernel void sd_spark_topk(
    constant SparkParams& p [[buffer(0)]],
    device const float* qm [[buffer(1)]],
    device const float* km [[buffer(2)]],
    device uint32_t* routes [[buffer(3)]],
    threadgroup char* shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 128;
    const int q_blk = int(tgpig.x);
    const int plane = int(tgpig.y);
    const int tiitg = int(sgitg) * 32 + int(lane);
    const int P = p.pow2_blocks;

    device uint32_t* route_dst = routes + ((uint64_t)plane * p.blocks + q_blk) * p.route_words;

    // Keep audio/text prefix query blocks 100% exact over all KV blocks.
    if (q_blk < p.exact_prefix_blocks) {
        for (int w = tiitg; w < p.route_words; w += 256) {
            const int rem = min(32, p.blocks - w * 32);
            route_dst[w] = (rem == 32) ? 0xffffffffu : ((1u << uint(rem)) - 1u);
        }
        return;
    }

    threadgroup float*   sc  = (threadgroup float*)shmem;         // [P]
    threadgroup int32_t* idx = (threadgroup int32_t*)(sc + P);    // [P]
    threadgroup float*   tq  = (threadgroup float*)(idx + P);     // [128]
    threadgroup atomic_uint* sel = (threadgroup atomic_uint*)(tq + D); // [route_words]

    if (tiitg < D) {
        tq[tiitg] = qm[((uint64_t)plane * p.blocks + q_blk) * D + tiitg];
    }
    for (int w = tiitg; w < p.route_words; w += 256) {
        atomic_store_explicit(&sel[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* km_p = km + (uint64_t)plane * p.blocks * D;
    for (int b = int(sgitg); b < P; b += 8) {
        if (b < p.blocks) {
            float val = FLT_MAX;
            if (b >= p.exact_prefix_blocks) {
                device const float* kb = km_p + (uint64_t)b * D;
                float dot = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int d = k * 32 + int(lane);
                    dot += tq[d] * kb[d];
                }
                val = simd_sum(dot);
            }
            if (lane == 0) {
                sc[b] = val;
                idx[b] = b;
            }
        } else if (lane == 0) {
            sc[b] = -FLT_MAX;
            idx[b] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort descending by sc[i] (ties broken by smaller idx[i]).
    for (int k = 2; k <= P; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tiitg; i < P; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool desc = ((i & k) == 0);
                    const float a = sc[i];
                    const float b = sc[ixj];
                    const int32_t ia = idx[i];
                    const int32_t ib = idx[ixj];
                    const bool a_gt_b = (a > b) || (a == b && ia < ib);
                    const bool swap = desc ? (!a_gt_b) : a_gt_b;
                    if (swap) {
                        sc[i] = b;
                        sc[ixj] = a;
                        idx[i] = ib;
                        idx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int keep = min(p.blocks, p.exact_prefix_blocks + p.keep_video);
    for (int i = tiitg; i < keep; i += 256) {
        const int b = idx[i];
        if (b < p.blocks) {
            atomic_fetch_or_explicit(&sel[b >> 5], 1u << uint(b & 31), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int w = tiitg; w < p.route_words; w += 256) {
        route_dst[w] = atomic_load_explicit(&sel[w], memory_order_relaxed);
    }
}

// ============================================================================
// Shared Single-Pass Metal 4 MPP Sparse FlashAttention (Q=32, C=64, D=128)
// ============================================================================

template <typename T, bool WEIGHTED>
kernel void sd_sparse_fa_mpp_d128(
    constant SolParams& p [[buffer(0)]],
    device const char* q_buf [[buffer(1)]],
    device const T* kp [[buffer(2)]],
    device const T* vp [[buffer(3)]],
    device const T* kc [[buffer(4)]],
    device const T* vc [[buffer(5)]],
    device const uint32_t* routes [[buffer(6)]],
    device float* dst_buf [[buffer(7)]],
    device const float* bias [[buffer(8)]],
    device const int32_t* order [[buffer(9)]],
    threadgroup char* shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int D = 128;
    constexpr int Q = 32;
    constexpr int C = 64;
    constexpr int NSG = 8;
    constexpr int NW = 32;
    constexpr int NT = NSG * NW;
    constexpr int NQ = Q / NSG;

    const int iq3 = int(tgpig.z);
    const int iq2 = int(tgpig.y);
    const int iq1 = int(tgpig.x) * Q;
    const int q_blk = iq1 / C;
    const int plane = iq3 * p.n_head + iq2;
    const int tiitg = int(sgitg) * NW + int(tiisg);

    threadgroup T*          sq = (threadgroup T*)shmem;             // [Q, D]
    threadgroup float*      ss = (threadgroup float*)(sq + Q * D);  // [Q, C]
    threadgroup float*      sr = (threadgroup float*)(ss + Q * C);  // [Q]
    threadgroup atomic_int* sf = (threadgroup atomic_int*)(sr + Q); // [1]
    threadgroup int32_t*    so = (threadgroup int32_t*)(sf + 4);    // [Q] (row order for WEIGHTED)

    device const int32_t* ord_p = WEIGHTED ? (order + (uint64_t)plane * p.lq) : nullptr;
    if constexpr (WEIGHTED) {
        if (tiitg < Q) {
            so[tiitg] = (iq1 + tiitg < p.lq) ? ord_p[iq1 + tiitg] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const char* q_plane = q_buf + (uint64_t)iq2 * p.q_nb2 + (uint64_t)iq3 * p.q_nb3;
    for (int i = tiitg; i < Q * D; i += NT) {
        const int row = i / D;
        const int col = i % D;
        float val = 0.0f;
        if (iq1 + row < p.lq) {
            const int src_row = WEIGHTED ? so[row] : (iq1 + row);
            val = ((device const float*)(q_plane + (uint64_t)src_row * p.q_nb1))[col];
        }
        sq[i] = T(val);
    }

    constexpr float kNegInf = -FLT_MAX / 2.0f;
    float M[NQ];
    float S[NQ];
    bool started[NQ];
#pragma unroll
    for (int jj = 0; jj < NQ; ++jj) {
        M[jj] = kNegInf;
        S[jj] = 0.0f;
        started[jj] = false;
    }
    if (tiitg == 0) atomic_store_explicit(sf, 0, memory_order_relaxed);

    auto tq = tensor(sq, dextents<int32_t, 2>(D, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C, Q));

    matmul2d<matmul2d_descriptor(Q, C, D, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<NSG>> mm_qk;
    matmul2d<matmul2d_descriptor(Q, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T*)vp, dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(ts), decltype(tv0), float>();
#pragma unroll
    for (uint i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const uint32_t* route = routes + ((uint64_t)plane * p.blocks + q_blk) * p.route_words;
    device const T* kc_plane = kc + (uint64_t)plane * p.padded_blocks * D;
    device const T* vc_plane = vc + (uint64_t)plane * p.padded_blocks * D;
    device const T* kp_plane = kp + (uint64_t)plane * p.tokens_pad * D;
    device const T* vp_plane = vp + (uint64_t)plane * p.tokens_pad * D;
    device const float* bias_plane = WEIGHTED ? (bias + (uint64_t)plane * p.padded_blocks) : nullptr;

    int iter = 0;

    // 1. Proxy attention over unselected KV blocks (in groups of 64 blocks).
    for (int g = 0; g < p.blocks; g += C) {
        const int w0 = g / 32;
        const uint32_t lo = route[w0];
        const uint32_t hi = (w0 + 1 < p.route_words) ? route[w0 + 1] : 0u;
        const uint64_t mask64 = uint64_t(lo) | (uint64_t(hi) << 32);
        const int rem_b = min(C, p.blocks - g);
        const uint64_t valid64 = (rem_b == C) ? ~0ULL : ((1ULL << rem_b) - 1ULL);
        if ((mask64 & valid64) == valid64) continue;

        ++iter;
        {
            auto tkc = tensor((device T*)(kc_plane + (uint64_t)g * D),
                              dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
            mm_qk.run(tq, tkc, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int c0 = int(tiisg) * 2;
        const int c1 = c0 + 1;
        const int b0 = g + c0;
        const int b1 = g + c1;
        const bool v0 = (b0 < p.blocks) && !((mask64 >> c0) & 1ULL);
        const bool v1 = (b1 < p.blocks) && !((mask64 >> c1) & 1ULL);
        const float bias0 = (WEIGHTED && v0) ? bias_plane[b0] : 0.0f;
        const float bias1 = (WEIGHTED && v1) ? bias_plane[b1] : 0.0f;
        const float cnt0 = WEIGHTED ? 1.0f : (v0 ? float(min(C, p.lq - b0 * C)) : 0.0f);
        const float cnt1 = WEIGHTED ? 1.0f : (v1 ? float(min(C, p.lq - b1 * C)) : 0.0f);

#pragma unroll
        for (int jj = 0; jj < NQ; ++jj) {
            const int j = jj * NSG + int(sgitg);
            const float2 raw = ((threadgroup float2*)ss)[j * (C / 2) + tiisg] * p.scale_log2;
            const float s0 = v0 ? (raw[0] + bias0) : kNegInf;
            const float s1 = v1 ? (raw[1] + bias1) : kNegInf;
            const float m_old = M[jj];
            const float m_new = simd_max(max(m_old, max(s0, s1)));
            const float ms = started[jj] ? exp2(m_old - m_new) : 0.0f;
            const float p0 = v0 ? (exp2(s0 - m_new) * cnt0) : 0.0f;
            const float p1 = v1 ? (exp2(s1 - m_new) * cnt1) : 0.0f;
            if (tiisg == 0 && started[jj] && m_new > m_old) {
                atomic_store_explicit(sf, iter, memory_order_relaxed);
            }
            M[jj] = m_new;
            S[jj] = S[jj] * ms + simd_sum(p0 + p1);
            started[jj] = true;
            if (tiisg == 0) sr[j] = ms;
            ((threadgroup float2*)ss)[j * (C / 2) + tiisg] = float2(p0, p1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(sf, memory_order_relaxed) == iter) {
#pragma unroll
            for (uint i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }
        {
            auto tvc = tensor((device T*)(vc_plane + (uint64_t)g * D),
                              dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
            mm_pv.run(ts, tvc, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Exact token attention over routed KV blocks.
    const int tail_rem = p.lq - (p.blocks - 1) * C;
    for (int w = 0; w < p.route_words; ++w) {
        uint32_t bits = route[w];
        while (bits != 0u) {
            const int bit = ctz(bits);
            bits &= (bits - 1u);
            const int b = w * 32 + bit;
            if (b >= p.blocks) break;

            ++iter;
            const uint64_t kv_off = (uint64_t)b * C * D;
            {
                auto tk = tensor((device T*)(kp_plane + kv_off),
                                 dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
                mm_qk.run(tq, tk, ts);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int blk_len = (b == p.blocks - 1) ? tail_rem : C;
#pragma unroll
            for (int jj = 0; jj < NQ; ++jj) {
                const int j = jj * NSG + int(sgitg);
                const int c0 = int(tiisg) * 2;
                const int c1 = c0 + 1;
                const float2 raw = ((threadgroup float2*)ss)[j * (C / 2) + tiisg] * p.scale_log2;
                const float s0 = (c0 < blk_len) ? raw[0] : kNegInf;
                const float s1 = (c1 < blk_len) ? raw[1] : kNegInf;
                const float m_old = M[jj];
                const float m_new = simd_max(max(m_old, max(s0, s1)));
                const float ms = started[jj] ? exp2(m_old - m_new) : 0.0f;
                const float p0 = (c0 < blk_len) ? exp2(s0 - m_new) : 0.0f;
                const float p1 = (c1 < blk_len) ? exp2(s1 - m_new) : 0.0f;
                if (tiisg == 0 && started[jj] && m_new > m_old) {
                    atomic_store_explicit(sf, iter, memory_order_relaxed);
                }
                M[jj] = m_new;
                S[jj] = S[jj] * ms + simd_sum(p0 + p1);
                started[jj] = true;
                if (tiisg == 0) sr[j] = ms;
                ((threadgroup float2*)ss)[j * (C / 2) + tiisg] = float2(p0, p1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (atomic_load_explicit(sf, memory_order_relaxed) == iter) {
#pragma unroll
                for (uint i = 0; i < co.get_capacity(); ++i) {
                    if (co.is_valid_element(i)) {
                        co[i] *= sr[co.get_multidimensional_index(i)[1]];
                    }
                }
            }
            {
                auto tv = tensor((device T*)(vp_plane + kv_off),
                                 dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
                mm_pv.run(ts, tv, co);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#pragma unroll
    for (int jj = 0; jj < NQ; ++jj) {
        const int j = jj * NSG + int(sgitg);
        if (tiisg == 0) sr[j] = (S[jj] > 0.0f) ? (1.0f / S[jj]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            auto idx = co.get_multidimensional_index(i);
            const int d = idx[0];
            const int r = idx[1];
            if (iq1 + r < p.lq) {
                const int dst_row = WEIGHTED ? so[r] : (iq1 + r);
                const uint64_t out_off = ((uint64_t)iq3 * p.lq + dst_row) * (uint64_t)p.n_head * D + (uint64_t)iq2 * D + d;
                dst_buf[out_off] = co[i] * sr[r];
            }
        }
    }
}

template [[host_name("sd_sol_fa_mpp_d128")]] kernel void sd_sparse_fa_mpp_d128<bfloat, false>(
    constant SolParams&, device const char*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const bfloat*, device const uint32_t*, device float*,
    device const float*, device const int32_t*, threadgroup char*, uint3, ushort, ushort);
template [[host_name("sd_spark_fa_mpp_d128")]] kernel void sd_sparse_fa_mpp_d128<bfloat, true>(
    constant SolParams&, device const char*, device const bfloat*, device const bfloat*,
    device const bfloat*, device const bfloat*, device const uint32_t*, device float*,
    device const float*, device const int32_t*, threadgroup char*, uint3, ushort, ushort);
