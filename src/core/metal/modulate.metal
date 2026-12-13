#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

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

// General 4D broadcast modulation with 64-bit physical offsets:
// dst = (x + x * scale) + (has_shift ? shift : 0)
kernel void sd_modulate_f32(
    constant ModulateParams& p [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* shift [[buffer(3)]],
    device float* dst [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint64_t i = uint64_t(gid);
    if (i >= p.count) return;
    uint64_t idx = i;
    uint64_t xi = 0, si = 0, hi = 0;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const uint64_t coord = idx % uint64_t(p.ne[d]);
        idx /= uint64_t(p.ne[d]);
        xi += coord * p.x_stride[d];
        si += (coord % uint64_t(p.scale_ne[d])) * p.scale_stride[d];
        if (p.has_shift) {
            hi += (coord % uint64_t(p.shift_ne[d])) * p.shift_stride[d];
        }
    }
    const float xv = x[xi];
    const float prod = xv * scale[si];
    float v = xv + prod;
    if (p.has_shift) v = v + shift[hi];
    dst[i] = v;
}

struct ModulateRowsParams {
    uint32_t d4;
    uint32_t nrows;
    uint32_t has_shift;
    uint32_t pad;
};

// Fast row-broadcast modulation (contiguous F32 x [D, nrows], 1D row scale/shift [D], D % 4 == 0).
kernel void sd_modulate_rows_f32(
    constant ModulateRowsParams& p [[buffer(0)]],
    device const float4* x [[buffer(1)]],
    device const float4* scale [[buffer(2)]],
    device const float4* shift [[buffer(3)]],
    device float4* dst [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.d4 || r >= p.nrows) return;
    const uint64_t idx = uint64_t(r) * p.d4 + c;
    const float4 xv = x[idx];
    const float4 prod = xv * scale[c];
    float4 v = xv + prod;
    if (p.has_shift) v = v + shift[c];
    dst[idx] = v;
}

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

// Fused RMSNorm (+ optional affine weight) + Modulate (+ optional trailing scale) in a single pass.
// Matches ggml's kernel_rms_norm_mul_f32_4 reduction order and separate MUL/ADD rounding.
kernel void sd_rms_modulate_f32(
    constant RmsModParams& p [[buffer(0)]],
    device const char* x_buf [[buffer(1)]],
    device const float4* weight [[buffer(2)]],
    device const float4* scale [[buffer(3)]],
    device const float4* shift [[buffer(4)]],
    device float4* dst_buf [[buffer(5)]],
    threadgroup float* shmem [[threadgroup(0)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    uint ntg [[threads_per_threadgroup]])
{
    if (sgitg == 0) shmem[tiisg] = 0.0f;
    const uint row = tgpig;
    if (row >= p.nrows) return;
    const uint i1 = row % p.ne1;
    const uint rem = row / p.ne1;
    const uint i2 = rem % p.ne2;
    const uint i3 = rem / p.ne2;

    device const float4* x = (device const float4*)(x_buf + uint64_t(i1) * p.x_nb1 + uint64_t(i2) * p.x_nb2 + uint64_t(i3) * p.x_nb3);
    const uint d4 = p.d >> 2;
    device float4* dst = dst_buf + uint64_t(row) * d4;

    float sum = 0.0f;
    for (uint c = tiitg; c < d4; c += ntg) {
        sum += dot(x[c], x[c]);
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shmem[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = shmem[tiisg];
    sum = simd_sum(sum);

    const float mean = sum / float(p.d);
    const float inv_rms = 1.0f / sqrt(mean + p.eps);

    for (uint c = tiitg; c < d4; c += ntg) {
        float4 y = x[c] * inv_rms;
        if (p.has_weight) y = y * weight[c];
        const float4 prod = y * scale[c];
        y = y + prod;
        if (p.has_shift) y = y + shift[c];
        if (p.out_scale != 1.0f) y = y * p.out_scale;
        dst[c] = y;
    }
}

struct SwigluScaleParams {
    uint32_t ne0;
    uint32_t nrows;
    uint64_t src_nb1;
    uint32_t i00;
    uint32_t i10;
    float scale;
    uint32_t pad;
};

// Fused SwiGLU + trailing scalar scale: dst = (silu(x0) * x1) * scale.
kernel void sd_swiglu_scale_f32(
    constant SwigluScaleParams& p [[buffer(0)]],
    device const char* src_buf [[buffer(1)]],
    device float* dst_buf [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.ne0 || row >= p.nrows) return;
    device const float* src_row = (device const float*)(src_buf + uint64_t(row) * p.src_nb1);
    const float x0 = src_row[p.i00 + col];
    const float x1 = src_row[p.i10 + col];
    const float silu = x0 / (1.0f + exp(-x0));
    dst_buf[uint64_t(row) * p.ne0 + col] = (silu * x1) * p.scale;
}
