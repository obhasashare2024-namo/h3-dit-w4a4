typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
#define __half uint16_t

__device__ __forceinline__ float h2f(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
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

// Inverse of preswizzle_ampere_b + scales_group256 -> row-major [N, K] FP32
extern "C" __global__ void magi2_dequant_w4_f32(
    float* __restrict__ dst_f32,
    const uint32_t* __restrict__ qw,
    const __half* __restrict__ scales,
    int N, int K
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t k8_cnt = (size_t)(K >> 3);
    size_t total_u32 = (size_t)N * k8_cnt;
    if (idx >= total_u32) return;

    int row = (int)(idx / k8_cnt);
    int k8 = (int)(idx - (size_t)row * k8_cnt);
    int n8 = row >> 3;
    int r8 = row & 7;
    int k64 = k8 >> 3;
    int kin = k8 & 7;
    int t2 = kin >> 2;
    int t4 = kin & 3;
    int k64_cnt = K >> 6;
    size_t qw_idx = ((((size_t)n8 * k64_cnt + k64) * 8 + r8) * 4 + t4) * 2 + t2;
    uint32_t packed = qw[qw_idx];
    int g = (k8 * 8) >> 8;
    float sc = h2f(scales[(size_t)row * (K >> 8) + g]);
    size_t out_base = (size_t)row * K + (size_t)k8 * 8;
    float4 o0, o1;
    int v0 = (int)(packed & 0xF); if (v0 >= 8) v0 -= 16; o0.x = v0 * sc;
    int v1 = (int)((packed >> 4) & 0xF); if (v1 >= 8) v1 -= 16; o0.y = v1 * sc;
    int v2 = (int)((packed >> 8) & 0xF); if (v2 >= 8) v2 -= 16; o0.z = v2 * sc;
    int v3 = (int)((packed >> 12) & 0xF); if (v3 >= 8) v3 -= 16; o0.w = v3 * sc;
    int v4 = (int)((packed >> 16) & 0xF); if (v4 >= 8) v4 -= 16; o1.x = v4 * sc;
    int v5 = (int)((packed >> 20) & 0xF); if (v5 >= 8) v5 -= 16; o1.y = v5 * sc;
    int v6 = (int)((packed >> 24) & 0xF); if (v6 >= 8) v6 -= 16; o1.z = v6 * sc;
    int v7 = (int)((packed >> 28) & 0xF); if (v7 >= 8) v7 -= 16; o1.w = v7 * sc;
    *(float4*)(dst_f32 + out_base) = o0;
    *(float4*)(dst_f32 + out_base + 4) = o1;
}

// MultiModalityRMSNorm matching MAGI-2 (weight_bias=1.0, num_modality=1 or 3, optional num_heads!)
// x: [S, num_heads, D], weight: [num_modality, num_heads, D], cu_sizes: [num_modality+1]
extern "C" __global__ void magi2_rmsnorm_mod(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const int* __restrict__ cu_sizes,
    float* __restrict__ out,
    int S, int num_heads, int D, int num_mod, float eps, float w_bias
) {
    int r = blockIdx.x; // 0 .. S * num_heads - 1
    if (r >= S * num_heads) return;
    int tok = r / num_heads;
    int h = r - tok * num_heads;
    int m = 0;
    if (num_mod > 1) {
        for (int i = 0; i < num_mod; ++i) {
            if (tok >= cu_sizes[i] && tok < cu_sizes[i + 1]) { m = i; break; }
        }
    }
    int tid = threadIdx.x;
    const float* xr = x + (size_t)r * D;
    (void)h;
    const float* wr = w + (size_t)m * D;
    float* orow = out + (size_t)r * D;
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float sm[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) sm[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        orow[i] = xr[i] * inv * (wr[i] + w_bias);
    }
}

// EXACT MAGI-2 interleaved SwiGLU7: x[..., ::2] = gate, x[..., 1::2] = linear
extern "C" __global__ void magi2_swiglu7_f32(
    const float* __restrict__ x, // [S, 2*inter]
    float* __restrict__ out,     // [S, inter]
    size_t total_out
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    float g = fminf(x[idx * 2], 7.0f);
    float u = fminf(fmaxf(x[idx * 2 + 1], -7.0f), 7.0f);
    out[idx] = (g / (1.0f + expf(-1.702f * g))) * (u + 1.0f);
}

extern "C" __global__ void magi2_add_inplace_f32(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) a[idx] += b[idx];
}

// out[s, h, d] *= sigmoid(g[s, h])
extern "C" __global__ void magi2_sigmoid_mul_gate_f32(
    float* __restrict__ out, const float* __restrict__ g, int S, int H, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * H * D;
    if (idx >= tot) return;
    size_t sh = idx / D;
    float sig = 1.0f / (1.0f + expf(-g[sh]));
    out[idx] *= sig;
}

// Gather rows: dst[i, :] = src[map[i], :] (row width = W)
extern "C" __global__ void magi2_permute_rows_f32(
    const float* __restrict__ src, const int* __restrict__ map, float* __restrict__ dst, int S, int W
) {
    int i = blockIdx.x;
    if (i >= S) return;
    int s = map[i];
    const float* sr = src + (size_t)s * W;
    float* dr = dst + (size_t)i * W;
    for (int c = threadIdx.x; c < W; c += blockDim.x) dr[c] = sr[c];
}

// [S, H, D] -> [H, S, D]
extern "C" __global__ void magi2_shd_to_hsd_f32(
    const float* __restrict__ src, float* __restrict__ dst, int S, int H, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * H * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    size_t sh = idx / D;
    int h = (int)(sh % H);
    int s = (int)(sh / H);
    dst[((size_t)h * S + s) * D + d] = src[idx];
}

// [H, S, D] -> [S, H, D]
extern "C" __global__ void magi2_hsd_to_shd_f32(
    const float* __restrict__ src, float* __restrict__ dst, int S, int H, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * H * D;
    if (idx >= tot) return;
    int d = (int)(idx % D);
    size_t hs = idx / D;
    int s = (int)(hs % S);
    int h = (int)(hs / S);
    dst[((size_t)s * H + h) * D + d] = src[idx];
}

// Extract slice from fused qkv [S, (Hq + 2*Hkv)*D] -> q, k, v ([S, H*D])
extern "C" __global__ void magi2_split_qkv_f32(
    const float* __restrict__ qkv, float* __restrict__ q, float* __restrict__ k, float* __restrict__ v,
    int S, int q_dim, int kv_dim
) {
    int s = blockIdx.x;
    if (s >= S) return;
    int stride = q_dim + 2 * kv_dim;
    const float* row = qkv + (size_t)s * stride;
    for (int c = threadIdx.x; c < q_dim; c += blockDim.x) q[(size_t)s * q_dim + c] = row[c];
    for (int c = threadIdx.x; c < kv_dim; c += blockDim.x) {
        k[(size_t)s * kv_dim + c] = row[q_dim + c];
        v[(size_t)s * kv_dim + c] = row[q_dim + kv_dim + c];
    }
}

// Pre/Post adapter helpers: out[dst_idx[i], :] = src[i, :]
extern "C" __global__ void magi2_scatter_rows_f32(
    const float* __restrict__ src, const int* __restrict__ idx_map, float* __restrict__ dst, int N, int W
) {
    int i = blockIdx.x;
    if (i >= N) return;
    int di = idx_map[i];
    for (int c = threadIdx.x; c < W; c += blockDim.x) dst[(size_t)di * W + c] = src[(size_t)i * W + c];
}
extern "C" __global__ void magi2_add_bias_f32(float* __restrict__ x, const float* __restrict__ b, int S, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)S * D) x[idx] += b[idx % D];
}

// Extract head h slice [S, D] -> [S, dh] directly on GPU (eliminates 432× CPU transpose + PCIe bounce)
extern "C" __global__ void magi2_extract_head_f32(
    const float* __restrict__ src, float* __restrict__ dst, int S, int D, int h_off, int dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * dh;
    if (idx < tot) {
        int s = (int)(idx / dh);
        int c = (int)(idx % dh);
        dst[idx] = src[(size_t)s * D + h_off + c];
    }
}
extern "C" __global__ void magi2_insert_head_f32(
    const float* __restrict__ src, float* __restrict__ dst, int S, int D, int h_off, int dh
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S * dh;
    if (idx < tot) {
        int s = (int)(idx / dh);
        int c = (int)(idx % dh);
        dst[(size_t)s * D + h_off + c] = src[idx];
    }
}

// Per-output-row scale for group-256 W4 -> INT8 folding (range [-8, 7] -> [-127, 127]).
// scales: [N, K/256] fp16 -> w_sc: [N] f32
extern "C" __global__ void magi2_compute_w_row_scale(
    const __half* __restrict__ scales,
    float* __restrict__ w_sc,
    int N, int G
) {
    int r = blockIdx.x;
    if (r >= N) return;
    int tid = threadIdx.x;
    const __half* sr = scales + (size_t)r * G;
    float mx = 0.0f;
    for (int g = tid; g < G; g += blockDim.x) {
        mx = fmaxf(mx, fabsf(h2f(sr[g])));
    }
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float sm[8];
    int w = tid >> 5, l = tid & 31;
    if (l == 0) sm[w] = mx;
    __syncthreads();
    if (w == 0) {
        float bm = (tid < 8) ? sm[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        if (tid == 0) w_sc[r] = fmaxf(8.0f * bm / 127.0f, 1e-20f);
    }
}

// Inverse of preswizzle_ampere_b + scales_group256 -> W_i8[K, N] (OP_N row-major for cublasGemmEx)
// Shared-memory tile [32 rows][64 K] -> coalesced write of [K][N]!
extern "C" __global__ void magi2_dequant_w4_i8_opnn_fold(
    signed char* __restrict__ dst_i8,
    const uint32_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const float* __restrict__ w_sc,
    int N, int K
) {
    // 1 block handles n_tile=32 rows, k_tile=64 cols (8 u32 per row -> 256 u32 = 256 threads)
    int n_blk = blockIdx.x;
    int k_blk = blockIdx.y;
    int n0 = n_blk * 32;
    int k0 = k_blk * 64;
    int tid = threadIdx.x; // 0..255
    int r_loc = tid >> 3;  // 0..31
    int kin = tid & 7;     // 0..7 (8 u32 along k64)
    int row = n0 + r_loc;
    int G = K >> 8;
    int k64_cnt = K >> 6;
    __shared__ signed char tile[64][36]; // pad stride 36 avoids bank conflicts

    if (row < N) {
        int n8 = row >> 3;
        int r8 = row & 7;
        int t2 = kin >> 2;
        int t4 = kin & 3;
        size_t qw_idx = ((((size_t)n8 * k64_cnt + k_blk) * 8 + r8) * 4 + t4) * 2 + t2;
        uint32_t packed = qw[qw_idx];
        int g = k0 >> 8; // since 64 divides 256, all 64 K share the same group g!
        float inv_r = h2f(scales[(size_t)row * G + g]) / w_sc[row];
        int kbase = kin * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int v = (int)((packed >> (j * 4)) & 0xF);
            if (v >= 8) v -= 16;
            int q = __float2int_rn((float)v * inv_r);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            tile[kbase + j][r_loc] = (signed char)q;
        }
    }
    __syncthreads();
    // Coalesced write: 256 threads write 64*32 = 2048 bytes (8 bytes each -> k_loc = tid>>5 (0..7)*8, r = tid&31)
    int r_out = tid & 31;
    int row_out = n0 + r_out;
    if (row_out < N) {
        int k_grp = tid >> 5; // 0..7
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int kl = k_grp * 8 + j;
            dst_i8[(size_t)(k0 + kl) * N + row_out] = tile[kl][r_out];
        }
    }
}

// Per-token dynamic INT8 activation quantization with optional zero-padding to M_pad.
// x: [M, K] f32 -> x_i8: [M_pad, K] i8, x_sc: [M] f32
extern "C" __global__ void magi2_quant_act_i8_row(
    const float* __restrict__ x,
    signed char* __restrict__ x_i8,
    float* __restrict__ x_sc,
    int M, int M_pad, int K
) {
    int r = blockIdx.x;
    if (r >= M_pad) return;
    int tid = threadIdx.x;
    signed char* yr = x_i8 + (size_t)r * K;
    if (r >= M) {
        for (int i = tid; i < K; i += blockDim.x) yr[i] = 0;
        return;
    }
    const float* xr = x + (size_t)r * K;
    float am = 0.0f;
    int k4 = K >> 2;
    const float4* x4 = (const float4*)xr;
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = x4[i];
        am = fmaxf(am, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    __shared__ float sm[8];
    int w = tid >> 5, l = tid & 31;
    if (l == 0) sm[w] = am;
    __syncthreads();
    if (w == 0) {
        float bm = (tid < 8) ? sm[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        if (tid == 0) sm[0] = fmaxf(bm / 127.0f, 1e-20f);
    }
    __syncthreads();
    float s = sm[0];
    float inv = 1.0f / s;
    if (tid == 0) x_sc[r] = s;
    char4* y4 = (char4*)yr;
    for (int i = tid; i < k4; i += blockDim.x) {
        float4 v = x4[i];
        char4 o;
        int q0 = __float2int_rn(v.x * inv); if (q0 > 127) q0 = 127; if (q0 < -127) q0 = -127; o.x = (signed char)q0;
        int q1 = __float2int_rn(v.y * inv); if (q1 > 127) q1 = 127; if (q1 < -127) q1 = -127; o.y = (signed char)q1;
        int q2 = __float2int_rn(v.z * inv); if (q2 > 127) q2 = 127; if (q2 < -127) q2 = -127; o.z = (signed char)q2;
        int q3 = __float2int_rn(v.w * inv); if (q3 > 127) q3 = 127; if (q3 < -127) q3 = -127; o.w = (signed char)q3;
        y4[i] = o;
    }
}

// Dequant INT32 GEMM output [M, N] -> FP32 [M, N] using xs[M] and ws[N] (N divisible by 4).
extern "C" __global__ void magi2_deq_i32_to_f32(
    const int* __restrict__ c32,
    const float* __restrict__ x_sc,
    const float* __restrict__ w_sc,
    float* __restrict__ y,
    int M, int N
) {
    size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = (size_t)(N >> 2);
    size_t tot4 = (size_t)M * n4;
    if (idx4 >= tot4) return;
    int r = (int)(idx4 / n4);
    int c4 = (int)(idx4 - (size_t)r * n4);
    float xs = x_sc[r];
    int4 cv = ((const int4*)c32)[idx4];
    float4 wv = ((const float4*)w_sc)[c4];
    float4 ov;
    ov.x = (float)cv.x * (xs * wv.x);
    ov.y = (float)cv.y * (xs * wv.y);
    ov.z = (float)cv.z * (xs * wv.z);
    ov.w = (float)cv.w * (xs * wv.w);
    ((float4*)y)[idx4] = ov;
}
