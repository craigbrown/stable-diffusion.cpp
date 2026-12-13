#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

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

template <int D>
kernel void sd_fa_pad_tail(
    constant FaParams& p [[buffer(0)]],
    device const char* k_buf [[buffer(1)]],
    device const char* v_buf [[buffer(2)]],
    device half* k_pad [[buffer(3)]],
    device half* v_pad [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    constexpr int C = 64;
    const int d = int(gid.x);
    const int c = int(gid.y);
    const int head_batch = int(gid.z);
    if (d >= D || c >= C || head_batch >= p.n_kv_head * p.n_kv_batch) return;
    const int ikv2 = head_batch % p.n_kv_head;
    const int ikv3 = head_batch / p.n_kv_head;
    const int full_kv = (p.lkv / C) * C;
    const int rem = p.lkv - full_kv;
    const uint64_t dst_off = ((uint64_t)head_batch * C + c) * D + d;
    if (c < rem) {
        device const half* kp = (device const half*)(k_buf + (uint64_t)(full_kv + c) * p.k_nb1 + (uint64_t)ikv2 * p.k_nb2 + (uint64_t)ikv3 * p.k_nb3);
        device const half* vp = (device const half*)(v_buf + (uint64_t)(full_kv + c) * p.v_nb1 + (uint64_t)ikv2 * p.v_nb2 + (uint64_t)ikv3 * p.v_nb3);
        k_pad[dst_off] = kp[d];
        v_pad[dst_off] = vp[d];
    } else {
        k_pad[dst_off] = half(0.0h);
        v_pad[dst_off] = half(0.0h);
    }
}

template [[host_name("sd_fa_pad_tail_d64")]] kernel void sd_fa_pad_tail<64>(
    constant FaParams&, device const char*, device const char*, device half*, device half*, uint3);
template [[host_name("sd_fa_pad_tail_d128")]] kernel void sd_fa_pad_tail<128>(
    constant FaParams&, device const char*, device const char*, device half*, device half*, uint3);

// Exact online-softmax FlashAttention using Metal 4 MPP matmul2d (Q=32, C=64, NSG=8).
// Keeps Q in half and P/O in float with exact per-block rescaling, matching ggml fa_f16 precision
// on pre-M5 Apple Silicon where ggml's native tensor path is disabled.
template <int D>
kernel void sd_fa_mpp(
    constant FaParams& p [[buffer(0)]],
    device const char* q_buf [[buffer(1)]],
    device const char* k_buf [[buffer(2)]],
    device const char* v_buf [[buffer(3)]],
    device const half* k_pad [[buffer(4)]],
    device const half* v_pad [[buffer(5)]],
    device float* dst_buf [[buffer(6)]],
    threadgroup char* shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]])
{
    constexpr int Q = 32;
    constexpr int C = 64;
    constexpr int NSG = 8;
    constexpr int NW = 32;
    constexpr int NT = NSG * NW;
    constexpr int NQ = Q / NSG; // 4 rows per simdgroup

    const int iq3 = int(tgpig.z);
    const int iq2 = int(tgpig.y);
    const int iq1 = int(tgpig.x) * Q;
    const int tiitg = int(sgitg) * NW + int(tiisg);

    threadgroup half*       sq = (threadgroup half*)shmem;          // [Q, D]
    threadgroup float*      ss = (threadgroup float*)(sq + Q * D);  // [Q, C] (also holds float P in-place)
    threadgroup float*      sr = (threadgroup float*)(ss + Q * C);  // [Q]
    threadgroup atomic_int* sf = (threadgroup atomic_int*)(sr + Q); // [1]

    device const char* q_ptr = q_buf + (uint64_t)iq1 * p.q_nb1 + (uint64_t)iq2 * p.q_nb2 + (uint64_t)iq3 * p.q_nb3;
    const int ikv2 = iq2 / (p.n_head / p.n_kv_head);
    const int ikv3 = iq3 / (p.n_batch / p.n_kv_batch);
    device const char* k_ptr = k_buf + (uint64_t)ikv2 * p.k_nb2 + (uint64_t)ikv3 * p.k_nb3;
    device const char* v_ptr = v_buf + (uint64_t)ikv2 * p.v_nb2 + (uint64_t)ikv3 * p.v_nb3;

    for (int i = tiitg; i < Q * D / 4; i += NT) {
        const int row = i / (D / 4);
        const int col4 = i % (D / 4);
        float4 q4 = 0.0f;
        if (iq1 + row < p.lq) {
            q4 = ((device const float4*)(q_ptr + (uint64_t)row * p.q_nb1))[col4];
        }
        ((threadgroup half4*)sq)[i] = (half4)q4;
    }

    float M[NQ];
    float S[NQ];
#pragma unroll
    for (int jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX / 2.0f;
        S[jj] = 0.0f;
    }
    if (tiitg == 0) atomic_store_explicit(sf, 0, memory_order_relaxed);

    auto tq = tensor(sq, dextents<int32_t, 2>(D, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C, Q));

    matmul2d<matmul2d_descriptor(Q, C, D, false, true, false, matmul2d_descriptor::mode::multiply),
             execution_simdgroups<NSG>> mm_qk;
    matmul2d<matmul2d_descriptor(Q, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device half*)v_ptr, dextents<int32_t, 2>(D, C), array<int, 2>({1, p.sv}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(ts), decltype(tv0), float>();
#pragma unroll
    for (uint i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Hot loop over full C=64 KV blocks (branch-free)
    const int full_blocks = p.lkv / C;
    for (int ic0 = 0, ic = 0; ic0 < full_blocks; ++ic0, ic += C) {
        {
            auto tk = tensor((device half*)(k_ptr + (uint64_t)ic * p.k_nb1),
                             dextents<int32_t, 2>(D, C), array<int, 2>({1, p.sk}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int jj = 0; jj < NQ; ++jj) {
            const int j = jj * NSG + int(sgitg);
            const float2 s2 = ((threadgroup float2*)ss)[j * (C / 2) + tiisg] * p.scale;
            const float m_old = M[jj];
            const float m_new = simd_max(max(m_old, max(s2[0], s2[1])));
            const float ms = (ic0 == 0) ? 0.0f : exp(m_old - m_new);
            const float2 p2 = exp(s2 - m_new);
            M[jj] = m_new;
            if (tiisg == 0 && ic0 > 0 && m_new > m_old) atomic_store_explicit(sf, ic0 + 1, memory_order_relaxed);
            ((threadgroup float2*)ss)[j * (C / 2) + tiisg] = p2;
            S[jj] = S[jj] * ms + simd_sum(p2[0] + p2[1]);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(sf, memory_order_relaxed) == ic0 + 1) {
#pragma unroll
            for (uint i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }
        {
            auto tv = tensor((device half*)(v_ptr + (uint64_t)ic * p.v_nb1),
                             dextents<int32_t, 2>(D, C), array<int, 2>({1, p.sv}));
            mm_pv.run(ts, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Peeled partial tail block when lkv % 64 != 0
    const int rem = p.lkv - full_blocks * C;
    if (rem > 0) {
        const uint64_t pad_off = ((uint64_t)ikv3 * p.n_kv_head + ikv2) * C * D;
        {
            auto tk = tensor((device half*)(k_pad + pad_off),
                             dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int jj = 0; jj < NQ; ++jj) {
            const int j = jj * NSG + int(sgitg);
            const int c0 = int(tiisg) * 2;
            const int c1 = c0 + 1;
            const float2 raw = ((threadgroup float2*)ss)[j * (C / 2) + tiisg] * p.scale;
            const float s0 = (c0 < rem) ? raw[0] : (-FLT_MAX / 2.0f);
            const float s1 = (c1 < rem) ? raw[1] : (-FLT_MAX / 2.0f);
            const float m_old = M[jj];
            const float m_new = simd_max(max(m_old, max(s0, s1)));
            const float ms = (full_blocks == 0) ? 0.0f : exp(m_old - m_new);
            const float p0 = (c0 < rem) ? exp(s0 - m_new) : 0.0f;
            const float p1 = (c1 < rem) ? exp(s1 - m_new) : 0.0f;
            M[jj] = m_new;
            if (tiisg == 0 && full_blocks > 0 && m_new > m_old) atomic_store_explicit(sf, -1, memory_order_relaxed);
            ((threadgroup float2*)ss)[j * (C / 2) + tiisg] = float2(p0, p1);
            S[jj] = S[jj] * ms + simd_sum(p0 + p1);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(sf, memory_order_relaxed) == -1) {
#pragma unroll
            for (uint i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }
        {
            auto tv = tensor((device half*)(v_pad + pad_off),
                             dextents<int32_t, 2>(D, C), array<int, 2>({1, D}));
            mm_pv.run(ts, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#pragma unroll
    for (int jj = 0; jj < NQ; ++jj) {
        const int j = jj * NSG + int(sgitg);
        if (tiisg == 0) sr[j] = (S[jj] == 0.0f) ? 0.0f : (1.0f / S[jj]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            auto idx = co.get_multidimensional_index(i);
            const int d = idx[0];
            const int r = idx[1];
            if (iq1 + r < p.lq) {
                const uint64_t out_off = ((uint64_t)iq3 * p.lq + (iq1 + r)) * (uint64_t)p.n_head * D + (uint64_t)iq2 * D + d;
                float val = co[i] * sr[r];
                if (p.out_scale != 1.0f) val *= p.out_scale;
                dst_buf[out_off] = val;
            }
        }
    }
}

template [[host_name("sd_fa_mpp_d64")]] kernel void sd_fa_mpp<64>(
    constant FaParams&, device const char*, device const char*, device const char*,
    device const half*, device const half*, device float*, threadgroup char*, uint3, ushort, ushort);
template [[host_name("sd_fa_mpp_d128")]] kernel void sd_fa_mpp<128>(
    constant FaParams&, device const char*, device const char*, device const char*,
    device const half*, device const half*, device float*, threadgroup char*, uint3, ushort, ushort);
