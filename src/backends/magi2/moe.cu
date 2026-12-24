typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#define __half uint16_t
__device__ __forceinline__ float __half2float(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return __uint_as_float(f);
}

// Exact MAGI-2 router top-k per head per token:
// logits: [S, E] row-major (E=256), expert_bias: [E] (added for selection ONLY, NOT probs!)
// topk_idx: [S, 6] int32, topk_w: [S, 6] float (normalized to sum=1 eps=1e-12, then * route_scale=4.9)
extern "C" __global__ void magi2_router_topk_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    int S, int E, float route_scale
) {
    int s = blockIdx.x;
    if (s >= S) return;
    int tid = threadIdx.x; // 256 threads, E == 256
    float prob = 0.0f;
    float sel = -1e38f;
    if (tid < E) {
        float l = logits[(size_t)s * E + tid];
        prob = 1.0f / (1.0f + expf(-l));
        sel = prob + bias[tid];
    }
    __shared__ float s_val[256];
    __shared__ float s_p[256];
    s_val[tid] = sel;
    s_p[tid] = prob;
    __syncthreads();

    if (tid == 0) {
        int oi[6];
        float op[6];
        float sum_p = 0.0f;
        for (int k = 0; k < 6; ++k) {
            float best = -1e38f;
            int bi = 0;
            for (int e = 0; e < E; ++e) {
                float v = s_val[e];
                if (v > best) { best = v; bi = e; }
            }
            oi[k] = bi;
            op[k] = s_p[bi];
            sum_p += s_p[bi];
            s_val[bi] = -1e38f;
        }
        float inv = route_scale / (sum_p + 1e-12f);
        for (int k = 0; k < 6; ++k) {
            topk_idx[(size_t)s * 6 + k] = oi[k];
            topk_w[(size_t)s * 6 + k] = op[k] * inv;
        }
    }
}

extern "C" __global__ void magi2_compute_srow_gu(
    const __half* __restrict__ wg_sc,
    const __half* __restrict__ wu_sc,
    float* __restrict__ srow_gu,
    int E
) {
    int e = blockIdx.x, d = threadIdx.x;
    if (e >= E) return;
    float mx = 0.0f;
    size_t base = ((size_t)e * 256 + d) * 5;
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
        mx = fmaxf(mx, __half2float(wg_sc[base + g]));
        mx = fmaxf(mx, __half2float(wu_sc[base + g]));
    }
    srow_gu[(size_t)e * 256 + d] = (mx > 1e-12f ? mx : 1e-12f) / 15.875f;
}

extern "C" __global__ void magi2_compute_sw_down_i8(
    const __half* __restrict__ wd_sc, // [E, 1280]
    float* __restrict__ sw_all,       // [E]
    int E
) {
    int e = blockIdx.x;
    if (e >= E) return;
    int tid = threadIdx.x; // 256
    const __half* row = wd_sc + (size_t)e * 1280;
    float mx = 0.0f;
    #pragma unroll
    for (int g = 0; g < 5; ++g) mx = fmaxf(mx, __half2float(row[g * 256 + tid]));
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float mm = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
        if (lane == 0) sw_all[e] = (mm > 1e-12f ? mm : 1e-12f) / 15.875f;
    }
}

// Writes W_gu[E, K=256, N=2560] row-major (gate=0..1279, up=1280..2559) for OP_N, OP_N!
// Exact nibble direction -> 100% coalesced uint2 writes, ZERO shared memory!
extern "C" __global__ void magi2_unpack_fold_gu_opnn_i8(
    const uint32_t* __restrict__ wg_qw,
    const uint32_t* __restrict__ wu_qw,
    const __half* __restrict__ wg_sc,
    const __half* __restrict__ wu_sc,
    const float* __restrict__ srow_gu,
    int8_t* __restrict__ wgu8,
    int E
) {
    size_t per_e = 32ULL * 20 * 32 * 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)E * per_e) return;

    int e = (int)(idx / per_e);
    size_t rem = idx - (size_t)e * per_e;
    int t2 = (int)(rem & 1); rem >>= 1;
    int t4 = (int)(rem & 3); rem >>= 2;
    int r8 = (int)(rem & 7); rem >>= 3;
    int k64 = (int)(rem % 20);
    int n8 = (int)(rem / 20);

    int d = (n8 << 3) + r8; // K in 0..255
    int t_idx = t4 + (t2 << 2);
    int j_base = (k64 << 6) + (t_idx << 3); // N in 0..1272
    int g = j_base >> 8;

    float inv_sr = 1.0f / srow_gu[(size_t)e * 256 + d];
    float sg = __half2float(wg_sc[((size_t)e * 256 + d) * 5 + g]) * inv_sr;
    float su = __half2float(wu_sc[((size_t)e * 256 + d) * 5 + g]) * inv_sr;

    uint32_t pg = wg_qw[idx];
    uint32_t pu = wu_qw[idx];
    uint32_t glo = 0, ghi = 0, ulo = 0, uhi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int ng0 = (int)((pg >> (i * 4)) & 0xF); if (ng0 >= 8) ng0 -= 16;
        int ng1 = (int)((pg >> ((i + 4) * 4)) & 0xF); if (ng1 >= 8) ng1 -= 16;
        int nu0 = (int)((pu >> (i * 4)) & 0xF); if (nu0 >= 8) nu0 -= 16;
        int nu1 = (int)((pu >> ((i + 4) * 4)) & 0xF); if (nu1 >= 8) nu1 -= 16;
        int qg0 = __float2int_rn((float)ng0 * sg); qg0 = qg0 > 127 ? 127 : (qg0 < -127 ? -127 : qg0);
        int qg1 = __float2int_rn((float)ng1 * sg); qg1 = qg1 > 127 ? 127 : (qg1 < -127 ? -127 : qg1);
        int qu0 = __float2int_rn((float)nu0 * su); qu0 = qu0 > 127 ? 127 : (qu0 < -127 ? -127 : qu0);
        int qu1 = __float2int_rn((float)nu1 * su); qu1 = qu1 > 127 ? 127 : (qu1 < -127 ? -127 : qu1);
        glo |= ((uint32_t)(uint8_t)qg0) << (i * 8);
        ghi |= ((uint32_t)(uint8_t)qg1) << (i * 8);
        ulo |= ((uint32_t)(uint8_t)qu0) << (i * 8);
        uhi |= ((uint32_t)(uint8_t)qu1) << (i * 8);
    }
    size_t row_off = ((size_t)e * 256 + d) * 2560;
    *(uint2*)(wgu8 + row_off + j_base) = make_uint2(glo, ghi);
    *(uint2*)(wgu8 + row_off + 1280 + j_base) = make_uint2(ulo, uhi);
}

// Writes W_down[E, K=1280, N=256] FP32 for OP_N, OP_N (default H3_MAGI2_WDOWN=fp32!)
extern "C" __global__ void magi2_unpack_down_opnn_f32(
    const uint32_t* __restrict__ wd_qw,
    const __half* __restrict__ wd_sc,
    float* __restrict__ wd_f32,
    int E
) {
    size_t per_e = 160ULL * 4 * 32 * 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)E * per_e) return;
    int e = (int)(idx / per_e);
    size_t rem = idx - (size_t)e * per_e;
    int t2 = (int)(rem & 1); rem >>= 1;
    int t4 = (int)(rem & 3); rem >>= 2;
    int r8 = (int)(rem & 7); rem >>= 3;
    int k64 = (int)(rem & 3);
    int n8 = (int)(rem >> 2);
    int j = (n8 << 3) + r8; // K in 0..1279
    int t_idx = t4 + (t2 << 2);
    int d_base = (k64 << 6) + (t_idx << 3); // N in 0..248
    float sc = __half2float(wd_sc[(size_t)e * 1280 + j]);
    uint32_t p = wd_qw[idx];
    float4 o0, o1;
    int v0=(int)(p&0xF); if(v0>=8)v0-=16; o0.x=v0*sc;
    int v1=(int)((p>>4)&0xF); if(v1>=8)v1-=16; o0.y=v1*sc;
    int v2=(int)((p>>8)&0xF); if(v2>=8)v2-=16; o0.z=v2*sc;
    int v3=(int)((p>>12)&0xF); if(v3>=8)v3-=16; o0.w=v3*sc;
    int v4=(int)((p>>16)&0xF); if(v4>=8)v4-=16; o1.x=v4*sc;
    int v5=(int)((p>>20)&0xF); if(v5>=8)v5-=16; o1.y=v5*sc;
    int v6=(int)((p>>24)&0xF); if(v6>=8)v6-=16; o1.z=v6*sc;
    int v7=(int)((p>>28)&0xF); if(v7>=8)v7-=16; o1.w=v7*sc;
    float* dst = wd_f32 + ((size_t)e * 1280 + j) * 256 + d_base;
    *(float4*)dst = o0;
    *(float4*)(dst + 4) = o1;
}

// Writes W_down[E, K=1280, N=256] INT8 with per-expert sw_all[e] folded (100% wd_sc absorbed!)
extern "C" __global__ void magi2_unpack_down_opnn_i8(
    const uint32_t* __restrict__ wd_qw,
    const __half* __restrict__ wd_sc,
    const float* __restrict__ sw_all,
    int8_t* __restrict__ wd8,
    int E
) {
    size_t per_e = 160ULL * 4 * 32 * 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)E * per_e) return;
    int e = (int)(idx / per_e);
    size_t rem = idx - (size_t)e * per_e;
    int t2 = (int)(rem & 1); rem >>= 1;
    int t4 = (int)(rem & 3); rem >>= 2;
    int r8 = (int)(rem & 7); rem >>= 3;
    int k64 = (int)(rem & 3);
    int n8 = (int)(rem >> 2);
    int j = (n8 << 3) + r8;
    int t_idx = t4 + (t2 << 2);
    int d_base = (k64 << 6) + (t_idx << 3);
    float sc = __half2float(wd_sc[(size_t)e * 1280 + j]) / sw_all[e];
    uint32_t p = wd_qw[idx];
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int a = (int)((p >> (i * 4)) & 0xF); if (a >= 8) a -= 16;
        int b = (int)((p >> ((i + 4) * 4)) & 0xF); if (b >= 8) b -= 16;
        int qa = __float2int_rn((float)a * sc); qa = qa > 127 ? 127 : (qa < -127 ? -127 : qa);
        int qb = __float2int_rn((float)b * sc); qb = qb > 127 ? 127 : (qb < -127 ? -127 : qb);
        lo |= ((uint32_t)(uint8_t)qa) << (i * 8);
        hi |= ((uint32_t)(uint8_t)qb) << (i * 8);
    }
    *(uint2*)(wd8 + ((size_t)e * 1280 + j) * 256 + d_base) = make_uint2(lo, hi);
}

extern "C" __global__ void magi2_moe_gather_quant_i8(
    const float* __restrict__ xh,
    const int* __restrict__ tok_idx,
    const int* __restrict__ exp_idx,
    const float* __restrict__ srow_gu,
    int8_t* __restrict__ x8_all,
    float* __restrict__ xsc_all,
    int total_pad
) {
    int p = blockIdx.x, d = threadIdx.x;
    if (p >= total_pad) return;
    int tok = tok_idx[p];
    if (tok < 0) {
        x8_all[(size_t)p * 256 + d] = 0;
        if (d == 0) xsc_all[p] = 0.0f;
        return;
    }
    int e = exp_idx[p];
    float v = xh[(size_t)tok * 256 + d] * srow_gu[(size_t)e * 256 + d];
    float av = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, off));
    __shared__ float sm[8];
    int wid = d >> 5, lane = d & 31;
    if (lane == 0) sm[wid] = av;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) sm[0] = m;
    }
    __syncthreads();
    float sc = (sm[0] > 1e-12f) ? (sm[0] / 127.0f) : 1e-12f;
    int q = __float2int_rn(v / sc);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    x8_all[(size_t)p * 256 + d] = (int8_t)q;
    if (d == 0) xsc_all[p] = sc;
}

extern "C" __global__ void magi2_swiglu7_i32_to_f32(
    const int32_t* __restrict__ cgu,
    const float* __restrict__ xsc,
    float* __restrict__ a_f32,
    int M_real, int M_pad
) {
    int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M_pad) return;
    if (m >= M_real) {
        #pragma unroll
        for (int g = 0; g < 5; ++g) a_f32[(size_t)m * 1280 + g * 256 + tid] = 0.0f;
        return;
    }
    float xm = xsc[m];
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
        int j = g * 256 + tid;
        float gv = fminf((float)cgu[(size_t)m * 2560 + j] * xm, 7.0f);
        float uv = fminf(fmaxf((float)cgu[(size_t)m * 2560 + 1280 + j] * xm, -7.0f), 7.0f);
        a_f32[(size_t)m * 1280 + j] = (gv / (1.0f + expf(-1.702f * gv))) * (uv + 1.0f);
    }
}

extern "C" __global__ void magi2_swiglu7_i32_to_i8(
    const int32_t* __restrict__ cgu,
    const float* __restrict__ xsc,
    int8_t* __restrict__ a8,
    float* __restrict__ asc,
    int M_real, int M_pad
) {
    int m = blockIdx.x, tid = threadIdx.x;
    if (m >= M_pad) return;
    if (m >= M_real) {
        #pragma unroll
        for (int g = 0; g < 5; ++g) a8[(size_t)m * 1280 + g * 256 + tid] = 0;
        if (tid == 0) asc[m] = 0.0f;
        return;
    }
    float xm = xsc[m];
    float vals[5];
    float am = 0.0f;
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
        int j = g * 256 + tid;
        float gv = fminf((float)cgu[(size_t)m * 2560 + j] * xm, 7.0f);
        float uv = fminf(fmaxf((float)cgu[(size_t)m * 2560 + 1280 + j] * xm, -7.0f), 7.0f);
        float av = (gv / (1.0f + expf(-1.702f * gv))) * (uv + 1.0f);
        vals[g] = av;
        am = fmaxf(am, fabsf(av));
    }
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mm = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, off));
        if (lane == 0) sm[0] = mm;
    }
    __syncthreads();
    float sc = (sm[0] > 1e-12f) ? (sm[0] / 127.0f) : 1e-12f;
    #pragma unroll
    for (int g = 0; g < 5; ++g) {
        int q = __float2int_rn(vals[g] / sc);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        a8[(size_t)m * 1280 + g * 256 + tid] = (int8_t)q;
    }
    if (tid == 0) asc[m] = sc;
}

extern "C" __global__ void magi2_moe_scatter_add_f32(
    const float* __restrict__ ye,
    const int* __restrict__ tok_idx,
    const float* __restrict__ w_route,
    float* __restrict__ yh,
    int M_real
) {
    int m = blockIdx.x, d = threadIdx.x;
    if (m >= M_real) return;
    int tok = tok_idx[m];
    atomicAdd(&yh[(size_t)tok * 256 + d], ye[(size_t)m * 256 + d] * w_route[m]);
}

extern "C" __global__ void magi2_moe_scatter_add_i32(
    const int32_t* __restrict__ cd,
    const float* __restrict__ asc,
    const float* __restrict__ sw_all,
    int e,
    const int* __restrict__ tok_idx,
    const float* __restrict__ w_route,
    float* __restrict__ yh,
    int M_real
) {
    int m = blockIdx.x, d = threadIdx.x;
    if (m >= M_real) return;
    int tok = tok_idx[m];
    float v = (float)cd[(size_t)m * 256 + d] * (asc[m] * sw_all[e]) * w_route[m];
    atomicAdd(&yh[(size_t)tok * 256 + d], v);
}
