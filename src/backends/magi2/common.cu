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
