#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_tensor>
using namespace metal;
using namespace mpp::tensor_ops;

#pragma clang fp contract(off)

#define QK_K 256
#define K_SCALE_SIZE 12

struct block_q4_K {
    half d;
    half dmin;
    uchar scales[K_SCALE_SIZE];
    uchar qs[QK_K / 2];
};

static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar* q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

struct DeqParams {
    uint32_t k;
    uint32_t m;
};

// Dequantizes Q4_K [K, M] to F16 [K, M] once per matmul using the exact same arithmetic as ggml's dequantize_q4_K.
kernel void sd_dequant_q4_K_f16(
    constant DeqParams& p [[buffer(0)]],
    device const block_q4_K* src [[buffer(1)]],
    device half* dst [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint32_t slices_per_row = p.k / 16;
    if (gid.x >= slices_per_row || gid.y >= p.m) return;

    const uint32_t nb_row = p.k / QK_K;
    const uint32_t blk_idx = gid.x / 16;
    const short il = short(gid.x & 15);
    device const block_q4_K* xb = src + (uint64_t)gid.y * nb_row + blk_idx;

    const short is = (il / 4) * 2;
    device const uchar* q = xb->qs + (il / 4) * 32 + 16 * (il & 1);
    const short il4 = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il4 / 2, xb->scales);
    const float d   = il4 < 2 ? float(xb->d) : float(xb->d / 16.h);
    const float min = float(xb->dmin);
    const float dl  = d * sc[0];
    const float ml  = min * sc[1];
    const ushort mask = il4 < 2 ? 0x0F : 0xF0;

    device half4* out4 = (device half4*)(dst + (uint64_t)gid.y * p.k + (uint64_t)gid.x * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half4 v;
        v[0] = half(dl * (q[4 * i + 0] & mask) - ml);
        v[1] = half(dl * (q[4 * i + 1] & mask) - ml);
        v[2] = half(dl * (q[4 * i + 2] & mask) - ml);
        v[3] = half(dl * (q[4 * i + 3] & mask) - ml);
        out4[i] = v;
    }
}

struct CastParams {
    uint64_t count4;
    float scale;
};

kernel void sd_cast_f32_f16_scale(
    constant CastParams& p [[buffer(0)]],
    device const float4* src [[buffer(1)]],
    device half4* dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count4) return;
    dst[gid] = (half4)(src[gid] * p.scale);
}

kernel void sd_cast_f32_bf16(
    constant CastParams& p [[buffer(0)]],
    device const float4* src [[buffer(1)]],
    device bfloat4* dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count4) return;
    dst[gid] = (bfloat4)(src[gid]);
}

struct GemmParams {
    int32_t M;
    int32_t N;
    int32_t K;
    float out_scale;
};

// Metal 4 MPP matmul2d: Y[N, M] (F32) = X[N, K] (T) * W^T[K, M] (T) * out_scale
// Tile 64x64 with 4 simdgroups (128 threads).
template <typename T>
kernel void sd_gemm_mpp_64x64(
    constant GemmParams& p [[buffer(0)]],
    device T* W [[buffer(1)]],
    device T* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]])
{
    constexpr int TM = 64;
    constexpr int TN = 64;
    const int rM = int(tgpig.y) * TM;
    const int rN = int(tgpig.x) * TN;
    if (rM >= p.M || rN >= p.N) return;

    const int tileM = min(TM, p.M - rM);
    const int tileN = min(TN, p.N - rN);

    auto tW = tensor(W + (uint64_t)rM * p.K, dextents<int32_t, 2>(p.K, tileM), array<int, 2>({1, p.K}));
    auto tX = tensor(X + (uint64_t)rN * p.K, dextents<int32_t, 2>(p.K, tileN), array<int, 2>({1, p.K}));

    constexpr auto desc = matmul2d_descriptor(TN, TM, dynamic_extent, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    mm.run(tX, tW, acc);

    if (p.out_scale != 1.0f) {
#pragma unroll
        for (uint i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] *= p.out_scale;
        }
    }
    device float* dstTile = Y + (uint64_t)rN * p.M + rM;
    auto tY = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, p.M}));
    acc.store(tY);
}

template [[host_name("sd_gemm_f16_f32_64x64")]] kernel void sd_gemm_mpp_64x64<half>(
    constant GemmParams&, device half*, device half*, device float*, uint2);
template [[host_name("sd_gemm_bf16_f32_64x64")]] kernel void sd_gemm_mpp_64x64<bfloat>(
    constant GemmParams&, device bfloat*, device bfloat*, device float*, uint2);

// Fused LoRA-up residual add (+ optional output scale):
// Y[N, M] = (base[N, M] + delta_scale * (H[N, K] * W^T[K, M])) * out_scale
// Eliminates materializing the [N, M] LoRA delta buffer and separate ADD / SCALE passes.
struct LoraAddParams {
    int32_t M;
    int32_t N;
    int32_t K;
    float delta_scale;
    float out_scale;
};

template <typename T>
kernel void sd_lora_up_add_mpp(
    constant LoraAddParams& p [[buffer(0)]],
    device T* W [[buffer(1)]],
    device T* H [[buffer(2)]],
    device const float* base [[buffer(3)]],
    device float* Y [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]])
{
    constexpr int TM = 64;
    constexpr int TN = 64;
    const int rM = int(tgpig.y) * TM;
    const int rN = int(tgpig.x) * TN;
    if (rM >= p.M || rN >= p.N) return;

    const int tileM = min(TM, p.M - rM);
    const int tileN = min(TN, p.N - rN);

    auto tW = tensor(W + (uint64_t)rM * p.K, dextents<int32_t, 2>(p.K, tileM), array<int, 2>({1, p.K}));
    auto tH = tensor(H + (uint64_t)rN * p.K, dextents<int32_t, 2>(p.K, tileN), array<int, 2>({1, p.K}));

    constexpr auto desc = matmul2d_descriptor(TN, TM, dynamic_extent, false, true, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(tH), decltype(tW), float>();
    mm.run(tH, tW, acc);

#pragma unroll
    for (uint i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto idx = acc.get_multidimensional_index(i);
            const int col = rM + idx[0];
            const int row = rN + idx[1];
            if (col < p.M && row < p.N) {
                const uint64_t off = (uint64_t)row * p.M + col;
                const float scaled = acc[i] * p.delta_scale;
                float v = base[off] + scaled;
                if (p.out_scale != 1.0f) v = v * p.out_scale;
                Y[off] = v;
            }
        }
    }
}

template [[host_name("sd_lora_up_add_bf16")]] kernel void sd_lora_up_add_mpp<bfloat>(
    constant LoraAddParams&, device bfloat*, device bfloat*, device const float*, device float*, uint2);
template [[host_name("sd_lora_up_add_f16")]] kernel void sd_lora_up_add_mpp<half>(
    constant LoraAddParams&, device half*, device half*, device const float*, device float*, uint2);
