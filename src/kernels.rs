//! Custom CUDA kernels (compiled once with NVRTC): dequantization of the ComfyUI quantized
//! formats, fused per-head RMSNorm + split-half RoPE, and adaLN modulation/gating by per-token
//! table rows.

use std::sync::OnceLock;

use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::{CudaStorage, WrapErr};
use candle_core::{CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Storage, Tensor};

const SRC: &str = r#"
typedef unsigned short u16;
typedef unsigned char u8;
typedef unsigned int u32;

__device__ __forceinline__ float bf2f(u16 v) { return __uint_as_float(((u32)v) << 16); }
__device__ __forceinline__ u16 f2bf(float f) {
    u32 u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (u16)(u >> 16);
}
__device__ __forceinline__ float h2f(u16 v) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(v)); return f; }
__device__ __forceinline__ u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }

// kind: 0 = f32, 1 = f16, 2 = bf16
__device__ __forceinline__ float ldf(const void* p, int kind, size_t i) {
    if (kind == 0) return ((const float*)p)[i];
    if (kind == 1) return h2f(((const u16*)p)[i]);
    return bf2f(((const u16*)p)[i]);
}
__device__ __forceinline__ void stf(void* p, int kind, size_t i, float v) {
    if (kind == 0) ((float*)p)[i] = v;
    else if (kind == 1) ((u16*)p)[i] = f2h(v);
    else if (kind == 2) ((u16*)p)[i] = f2bf(v);
    else ((signed char*)p)[i] = (signed char)__float2int_rn(fmaxf(-128.0f, fminf(127.0f, v)));
}

// int8 rows * (per-row or scalar) f32 scale -> out
extern "C" __global__ void dequant_i8(const signed char* q, const float* scale, void* out,
                                      unsigned long long rows, unsigned long long cols, int per_row, int okind) {
    unsigned long long n = rows * cols;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / cols;
        float s = per_row ? scale[r] : scale[0];
        stf(out, okind, i, (float)q[i] * s);
    }
}

__device__ __forceinline__ float fp8e4m3(u8 v) {
    int sgn = v >> 7, e = (v >> 3) & 15, m = v & 7;
    float r;
    if (e == 0) r = ldexpf((float)m / 8.0f, -6);
    else if (e == 15 && m == 7) r = __int_as_float(0x7fc00000);
    else r = ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return sgn ? -r : r;
}

__constant__ float E2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// NVFP4: q [N, K/2] packed hi-first, block scales fp8 e4m3 in the cuBLAS 128x4 swizzled layout,
// global f32 scale. out [N, K].
extern "C" __global__ void dequant_nvfp4(const u8* q, const u8* bscale, const float* gscale, void* out,
                                         unsigned long long nrows, unsigned long long k, int okind) {
    unsigned long long n = nrows * k;
    unsigned long long nb = k / 16;
    unsigned long long ncb = (nb + 3) / 4;
    float g = gscale[0];
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / k, c = i % k;
        u8 byte = q[r * (k / 2) + c / 2];
        int nib = (c & 1) ? (byte & 15) : (byte >> 4);
        unsigned long long b = c / 16;
        unsigned long long rb = r / 128, rin = r % 128, cb = b / 4, cin = b % 4;
        unsigned long long off = (rb * ncb + cb) * 512 + (rin % 32) * 16 + (rin / 32) * 4 + cin;
        stf(out, okind, i, E2M1[nib] * fp8e4m3(bscale[off]) * g);
    }
}


// Dequantize W4A8 (asym_w4a8_int8) directly to signed int8:
// q: packed 4-bit nibbles [N, K/2] (lo nibble = even col, hi nibble = odd col)
// s_rel: [N, K/16] fp8 e4m3
// cb: [16] codebook floats
// out: [N, K] signed int8 [-128, 127]
extern "C" __global__ void dequant_w4a8_to_i8(const u8* q, const u8* s_rel, const float* cb,
                                             signed char* out, unsigned long long N, unsigned long long K) {
    unsigned long long n = N * K;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / K;
        unsigned long long c = i % K;
        u8 byte = q[r * (K / 2) + c / 2];
        int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        u8 sr_byte = s_rel[r * (K / 16) + c / 16];
        float s = fp8e4m3(sr_byte);
        float v = cb[nib] * s;
        int iv = __float2int_rn(v);
        out[i] = (signed char)max(-128, min(127, iv));
    }
}

// Full float dequantization of W4A8: out[i] = (cb[nib] * s_rel) * s_channel
extern "C" __global__ void dequant_w4a8(const u8* q, const u8* s_rel, const float* s_channel,
                                        const float* cb, void* out, unsigned long long N,
                                        unsigned long long K, int okind) {
    unsigned long long n = N * K;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / K;
        unsigned long long c = i % K;
        u8 byte = q[r * (K / 2) + c / 2];
        int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        u8 sr_byte = s_rel[r * (K / 16) + c / 16];
        float s = fp8e4m3(sr_byte);
        float sc = s_channel[r];
        float v = cb[nib] * s * sc;
        stf(out, okind, i, v);
    }
}

// Dequantize SymW4A4 (sym_w4a4_convrot):
// q: packed signed 4-bit nibbles [N, K/2] (lo nibble = even col, hi nibble = odd col)
// scale: [N, K/256] in fp16 (u16)
// out: [N, K] in target float dtype (0=f32, 1=f16, 2=bf16)

extern "C" __global__ void unswizzle_ampere_w4a4_to_i8(
    const int* b_preswizzled,
    const u16* s_grp,
    u8* out_i8,
    float* out_row_scale,
    int N,
    int K
) {
    __shared__ float s_max_sh[256];
    int n = blockIdx.x;
    if (n >= N) return;
    int tid = threadIdx.x;
    int G = K >> 8; // K / 256
    float local_max = 0.0f;
    for (int g = tid; g < G; g += blockDim.x) {
        float sg = fabsf(h2f(s_grp[(size_t)n * G + g]));
        if (sg * 7.0f > local_max) local_max = sg * 7.0f;
    }
    s_max_sh[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_max_sh[tid + off] > s_max_sh[tid]) {
            s_max_sh[tid] = s_max_sh[tid + off];
        }
        __syncthreads();
    }
    float row_scale = fmaxf(s_max_sh[0] / 127.0f, 1e-12f);
    if (tid == 0) out_row_scale[n] = row_scale;
    float inv_row = 1.0f / row_scale;

    int U = K >> 3; // K / 8
    int k64 = K >> 6;
    int d0 = n >> 3;
    int d1 = n & 7;
    for (int u = tid; u < U; u += blockDim.x) {
        int d2 = u >> 3;
        int d3 = (u >> 2) & 1;
        int d4 = u & 3;
        int lane = (d1 << 2) | d4;
        size_t src_idx = ((((size_t)d0 * k64 + d2) << 5) + lane) * 2 + d3;
        int packed = b_preswizzled[src_idx];
        int g = u >> 5;
        float sg = h2f(s_grp[(size_t)n * G + g]) * inv_row;
        size_t dst_base = (size_t)n * K + (size_t)u * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int nib = (packed << (28 - i * 4)) >> 28; // sign-extend 4-bit [-8..7]
            int q = __float2int_rn((float)nib * sg);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_i8[dst_base + i] = (u8)((signed char)q);
        }
    }
}


extern "C" __global__ void unswizzle_ampere_w4a4_to_i8_kn(
    const int* __restrict__ b_preswizzled,
    const u16* __restrict__ s_grp,
    u8* __restrict__ out_kn,
    float* __restrict__ out_row_scale,
    int N,
    int K
) {
    __shared__ float sm_inv_row[32];
    int tx = threadIdx.x; // 0..31 (along N, coalesced stores!)
    int ty = threadIdx.y; // 0..7  (along u = K/8)
    int n_base = blockIdx.x * 32;
    int n = n_base + tx;
    int G = K >> 8;
    if (n >= N) return;
    if (ty == 0) {
        float local_max = 0.0f;
        for (int g = 0; g < G; ++g) {
            float sg = fabsf(h2f(s_grp[(size_t)n * G + g]));
            if (sg * 7.0f > local_max) local_max = sg * 7.0f;
        }
        float row_scale = fmaxf(local_max / 127.0f, 1e-12f);
        out_row_scale[n] = row_scale;
        sm_inv_row[tx] = 1.0f / row_scale;
    }
    __syncthreads();
    float inv_row = sm_inv_row[tx];
    int U = K >> 3;
    int k64 = K >> 6;
    int d0 = n >> 3;
    int d1 = n & 7;
    for (int u = ty; u < U; u += 8) {
        int d2 = u >> 3;
        int d3 = (u >> 2) & 1;
        int d4 = u & 3;
        int lane = (d1 << 2) | d4;
        size_t src_idx = ((((size_t)d0 * k64 + d2) << 5) + lane) * 2 + d3;
        int packed = b_preswizzled[src_idx];
        int g = u >> 5;
        float sg = h2f(s_grp[(size_t)n * G + g]) * inv_row;
        size_t k_base = (size_t)u * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int nib = (packed << (28 - i * 4)) >> 28;
            int q = __float2int_rn((float)nib * sg);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out_kn[(k_base + i) * (size_t)N + n] = (u8)((signed char)q);
        }
    }
}

extern "C" __global__ void dequant_sym_w4a4(const u8* q, const u16* scale, void* out,
                                            unsigned long long N, unsigned long long K, int okind) {
    unsigned long long n = N * K;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / K;
        unsigned long long c = i % K;
        u8 byte = q[r * (K / 2) + c / 2];
        int nib = (c & 1) ? (byte >> 4) : (byte & 15);
        int s4 = (nib >= 8) ? (nib - 16) : nib;
        u16 s_h = scale[r * (K / 256) + c / 256];
        float s = h2f(s_h);
        stf(out, okind, i, (float)s4 * s);
    }
}

// Per (token, head) row: optional RMSNorm (optional weight), then split-half RoPE over the first
// rot dims. x is read at x + s*row_stride + col_off + h*D (elements); out is contiguous [S, H, D].
// cs: [S, rot/2] cos then sin tables as f32 (cs = cos, cs + S*rot/2 = sin). D <= 256.
extern "C" __global__ void qk_norm_rope(const void* x, int xkind, unsigned long long row_stride,
                                        unsigned long long col_off, unsigned long long head_stride,
                                        const void* w, int wkind, int has_w,
                                        int do_norm, float eps, const float* cs, int rot, void* out,
                                        int okind, int S, int H, int D) {
    __shared__ float buf[256];
    __shared__ float red[32];
    int row = blockIdx.x;
    int s = row / H, h = row % H;
    int d = threadIdx.x;
    float v = 0.f;
    if (d < D) v = ldf(x, xkind, (size_t)s * row_stride + col_off + (size_t)h * head_stride + d);
    if (do_norm) {
        float sq = v * v;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
        if ((d & 31) == 0) red[d >> 5] = sq;
        __syncthreads();
        if (d < 32) {
            float t = (d < (blockDim.x + 31) / 32) ? red[d] : 0.f;
            for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
            if (d == 0) red[0] = t;
        }
        __syncthreads();
        float inv = rsqrtf(red[0] / (float)D + eps);
        v = v * inv * (has_w && d < D ? ldf(w, wkind, d) : 1.f);
    }
    buf[d] = v;
    __syncthreads();
    if (d < D) {
        float o = v;
        int half = rot / 2;
        if (d < rot) {
            int j = d % half;
            float c = cs[(size_t)s * half + j];
            float sn = cs[(size_t)S * half + (size_t)s * half + j];
            if (d < half) o = v * c - buf[d + half] * sn;
            else o = v * c + buf[d - half] * sn;
        }
        stf(out, okind, (size_t)row * D + d, o);
    }
}

// BigVGAN anti-aliased activation, fused: x [B*C, L] -> down2(snakebeta(up2(x))) [B*C, L].
// up2: replicate pad 5, conv_transpose stride 2 with fu[12] * 2, crop 15/15.
// down2: replicate pad (5, 6), conv stride 2 with fd[12]. alpha/beta are log-scale per channel.
extern "C" __global__ void act1d(const float* x, const float* fu, const float* fd, const float* la,
                                 const float* lb, float* out, int C, int L, int rows) {
    unsigned long long n_out = (unsigned long long)rows * L;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n_out;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        int r = i / L, n = i % L, c = r % C;
        const float* xr = x + (size_t)r * L;
        float alpha = expf(la[c]), beta = expf(lb[c]);
        float inv_b = 1.0f / (beta + 1e-9f);
        float acc = 0.f;
        for (int k = 0; k < 12; ++k) {
            int m = 2 * n + k - 5;
            m = m < 0 ? 0 : (m > 2 * L - 1 ? 2 * L - 1 : m);
            // up2 sample m: 2 * sum_i xp[i] * fu[m + 15 - 2i], xp[i] = x[clamp(i - 5)]
            float u = 0.f;
            // taps kk = m + 15 - 2i in [0, 11]  <=>  i in [ceil((m+4)/2), floor((m+15)/2)]
            int i_lo = (m + 5) / 2;
            int i_hi = (m + 15) / 2;
            for (int ii = i_lo; ii <= i_hi; ++ii) {
                int kk = m + 15 - 2 * ii;
                if (kk < 0 || kk > 11) continue;
                int xi = ii - 5;
                xi = xi < 0 ? 0 : (xi > L - 1 ? L - 1 : xi);
                u += xr[xi] * fu[kk];
            }
            u *= 2.0f;
            float sn = sinf(alpha * u);
            acc += (u + inv_b * sn * sn) * fd[k];
        }
        out[i] = acc;
    }
}

// per-row int8 quantization with a fused ConvRot rotation (256-group regular Hadamard, applied as
// four radix-4 butterfly stages). blockDim = 256, K = G * 256 with G <= 64.
extern "C" __global__ void quant_rows_i8_rot(const void* x, int kind, signed char* q, float* scale, int K) {
    __shared__ float sm[256];
    __shared__ float red[8];
    const int r = blockIdx.x, i = threadIdx.x, G = K / 256;
    const size_t base = (size_t)r * K;
    float v[64];
    float m = 0.f;
    #pragma unroll
    for (int g = 0; g < 64; ++g) {
        if (g < G) {
            sm[i] = ldf(x, kind, base + g * 256 + i);
            __syncthreads();
            #pragma unroll
            for (int st = 0, stride = 1; st < 4; ++st, stride *= 4) {
                const int p = (i / stride) & 3;
                const int i0 = i - p * stride;
                const float a0 = sm[i0], a1 = sm[i0 + stride], a2 = sm[i0 + 2 * stride], a3 = sm[i0 + 3 * stride];
                // rows of [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
                float o;
                if (p == 0) o = a0 + a1 + a2 - a3;
                else if (p == 1) o = a0 + a1 - a2 + a3;
                else if (p == 2) o = a0 - a1 + a2 + a3;
                else o = -a0 + a1 + a2 + a3;
                __syncthreads();
                sm[i] = o;
                __syncthreads();
            }
            v[g] = sm[i] * (1.f / 16.f);
            m = fmaxf(m, fabsf(v[g]));
            __syncthreads();
        }
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((i & 31) == 0) red[i >> 5] = m;
    __syncthreads();
    if (i < 32) {
        float t = i < 8 ? red[i] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, o));
        if (i == 0) red[0] = t;
    }
    __syncthreads();
    const float s = fmaxf(red[0] / 127.f, 1e-30f), inv = 1.f / s;
    if (i == 0) scale[r] = s;
    #pragma unroll
    for (int g = 0; g < 64; ++g) {
        if (g < G) q[base + g * 256 + i] = (signed char)fminf(fmaxf(rintf(v[g] * inv), -128.f), 127.f);
    }
}

// Warp-level ConvRot rotation + per-row int8 quantization. One block (8 warps) per row; each warp
// transforms 256-groups held as 8 contiguous values per lane. Regular Hadamard H4 applied per
// base-4 digit of the in-group index: out_p = sum(a) - 2 * a_{3-p}.
__device__ __forceinline__ float h4(float s, float partner) { return s - 2.f * partner; }

// Warp-level ConvRot rotation + per-row int8 quantization for any dtype (kind 0=F32, 1=F16, 2=BF16).
// Zero __syncthreads() inside the Hadamard loop + vectorized uint2 (8B) coalesced stores (DEF-417).
extern "C" __global__ void quant_rows_i8_rot2_any(const void* x, int kind, signed char* q, float* scale, int K) {
    __shared__ float red[8];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = K / 256;
    const size_t base = (size_t)r * K;
    float v[7][8];
    float m = 0.f;
    #pragma unroll
    for (int gi = 0; gi < 7; ++gi) {
        const int g = warp + gi * 8;
        if (g >= G) break;
        const size_t off = base + (size_t)g * 256 + (size_t)lane * 8;
        float a[8];
        if (kind == 0) {
            float4 f0 = *(const float4*)((const float*)x + off);
            float4 f1 = *(const float4*)((const float*)x + off + 4);
            a[0] = f0.x; a[1] = f0.y; a[2] = f0.z; a[3] = f0.w;
            a[4] = f1.x; a[5] = f1.y; a[6] = f1.z; a[7] = f1.w;
        } else if (kind == 1) {
            uint4 raw = *(const uint4*)((const u16*)x + off);
            a[0] = h2f(raw.x & 0xffff); a[1] = h2f(raw.x >> 16); a[2] = h2f(raw.y & 0xffff); a[3] = h2f(raw.y >> 16);
            a[4] = h2f(raw.z & 0xffff); a[5] = h2f(raw.z >> 16); a[6] = h2f(raw.w & 0xffff); a[7] = h2f(raw.w >> 16);
        } else {
            uint4 raw = *(const uint4*)((const u16*)x + off);
            a[0] = bf2f(raw.x & 0xffff); a[1] = bf2f(raw.x >> 16); a[2] = bf2f(raw.y & 0xffff); a[3] = bf2f(raw.y >> 16);
            a[4] = bf2f(raw.z & 0xffff); a[5] = bf2f(raw.z >> 16); a[6] = bf2f(raw.w & 0xffff); a[7] = bf2f(raw.w >> 16);
        }
        #pragma unroll
        for (int hb = 0; hb < 8; hb += 4) {
            float s = a[hb] + a[hb + 1] + a[hb + 2] + a[hb + 3];
            float b0 = h4(s, a[hb + 3]), b1 = h4(s, a[hb + 2]), b2 = h4(s, a[hb + 1]), b3 = h4(s, a[hb]);
            a[hb] = b0; a[hb + 1] = b1; a[hb + 2] = b2; a[hb + 3] = b3;
        }
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float lo = a[e], hi = a[e + 4];
            float s = lo + hi;
            s += __shfl_xor_sync(0xffffffff, s, 1);
            float plo = __shfl_xor_sync(0xffffffff, hi, 1);
            float phi = __shfl_xor_sync(0xffffffff, lo, 1);
            a[e] = h4(s, plo);
            a[e + 4] = h4(s, phi);
        }
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            const int sh = d == 0 ? 1 : 3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float s = a[e];
                s += __shfl_xor_sync(0xffffffff, s, 1 << sh);
                s += __shfl_xor_sync(0xffffffff, s, 2 << sh);
                float p = __shfl_xor_sync(0xffffffff, a[e], 3 << sh);
                a[e] = h4(s, p);
            }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[gi][e] = a[e] * (1.f / 16.f);
            m = fmaxf(m, fabsf(v[gi][e]));
        }
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    float mx = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    const float s = fmaxf(mx / 127.f, 1e-30f), inv = 1.f / s;
    if (threadIdx.x == 0) scale[r] = s;
    #pragma unroll
    for (int gi = 0; gi < 7; ++gi) {
        const int g = warp + gi * 8;
        if (g >= G) break;
        u32 lo = 0, hi = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int qv = __float2int_rn(v[gi][e] * inv);
            qv = max(-128, min(127, qv)) & 0xff;
            if (e < 4) lo |= (u32)qv << (8 * e); else hi |= (u32)qv << (8 * (e - 4));
        }
        *(uint2*)(q + base + (size_t)g * 256 + (size_t)lane * 8) = make_uint2(lo, hi);
    }
}

extern "C" __global__ void quant_rows_i8_rot2(const u16* x, signed char* q, float* scale, int K) {
    __shared__ float red[8];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = K / 256;
    const size_t base = (size_t)r * K;
    float v[7][8];
    float m = 0.f;
    #pragma unroll
    for (int gi = 0; gi < 7; ++gi) {
        const int g = warp + gi * 8;
        if (g >= G) break;
        uint4 raw = *(const uint4*)(x + base + g * 256 + lane * 8);
        float a[8];
        a[0] = bf2f(raw.x & 0xffff); a[1] = bf2f(raw.x >> 16); a[2] = bf2f(raw.y & 0xffff); a[3] = bf2f(raw.y >> 16);
        a[4] = bf2f(raw.z & 0xffff); a[5] = bf2f(raw.z >> 16); a[6] = bf2f(raw.w & 0xffff); a[7] = bf2f(raw.w >> 16);
        // digit 0 (e & 3): in-thread
        #pragma unroll
        for (int hb = 0; hb < 8; hb += 4) {
            float s = a[hb] + a[hb + 1] + a[hb + 2] + a[hb + 3];
            float b0 = h4(s, a[hb + 3]), b1 = h4(s, a[hb + 2]), b2 = h4(s, a[hb + 1]), b3 = h4(s, a[hb]);
            a[hb] = b0; a[hb + 1] = b1; a[hb + 2] = b2; a[hb + 3] = b3;
        }
        // digit 1 = (e >> 2) + 2 * (lane & 1): partners e ^ 4 in-thread, lane ^ 1
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float lo = a[e], hi = a[e + 4];
            float s = lo + hi;
            s += __shfl_xor_sync(0xffffffff, s, 1);
            float plo = __shfl_xor_sync(0xffffffff, hi, 1); // partner of (lo) is (hi) on lane^1
            float phi = __shfl_xor_sync(0xffffffff, lo, 1);
            a[e] = h4(s, plo);
            a[e + 4] = h4(s, phi);
        }
        // digit 2 = (lane >> 1) & 3, digit 3 = (lane >> 3) & 3
        #pragma unroll
        for (int d = 0; d < 2; ++d) {
            const int sh = d == 0 ? 1 : 3;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float s = a[e];
                s += __shfl_xor_sync(0xffffffff, s, 1 << sh);
                s += __shfl_xor_sync(0xffffffff, s, 2 << sh);
                float p = __shfl_xor_sync(0xffffffff, a[e], 3 << sh);
                a[e] = h4(s, p);
            }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[gi][e] = a[e] * (1.f / 16.f);
            m = fmaxf(m, fabsf(v[gi][e]));
        }
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    float mx = red[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) mx = fmaxf(mx, red[i]);
    const float s = fmaxf(mx / 127.f, 1e-30f), inv = 1.f / s;
    if (threadIdx.x == 0) scale[r] = s;
    #pragma unroll
    for (int gi = 0; gi < 7; ++gi) {
        const int g = warp + gi * 8;
        if (g >= G) break;
        u32 lo = 0, hi = 0;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int qv = __float2int_rn(v[gi][e] * inv);
            qv = max(-128, min(127, qv)) & 0xff;
            if (e < 4) lo |= (u32)qv << (8 * e); else hi |= (u32)qv << (8 * (e - 4));
        }
        *(uint2*)(q + base + g * 256 + lane * 8) = make_uint2(lo, hi);
    }
}

// per-row symmetric int8 quantization: one block per row (vectorized F32/u32 path when K % 4 == 0)
extern "C" __global__ void quant_rows_i8(const void* x, int kind, signed char* q, float* scale, int K) {
    __shared__ float red[32];
    int r = blockIdx.x;
    size_t base = (size_t)r * K;
    float m = 0.f;
    if (kind == 0 && (K & 3) == 0) {
        const float4* xf = (const float4*)((const float*)x + base);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            float4 v = xf[i];
            m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) m = fmaxf(m, fabsf(ldf(x, kind, base + i)));
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffff, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    float s = fmaxf(red[0] / 127.f, 1e-30f);
    if (threadIdx.x == 0) scale[r] = s;
    float inv = 1.f / s;
    if (kind == 0 && (K & 3) == 0) {
        const float4* xf = (const float4*)((const float*)x + base);
        u32* q4 = (u32*)(q + base);
        const int K4 = K >> 2;
        for (int i = threadIdx.x; i < K4; i += blockDim.x) {
            float4 v = xf[i];
            int q0 = max(-128, min(127, __float2int_rn(v.x * inv))) & 0xff;
            int q1 = max(-128, min(127, __float2int_rn(v.y * inv))) & 0xff;
            int q2 = max(-128, min(127, __float2int_rn(v.z * inv))) & 0xff;
            int q3 = max(-128, min(127, __float2int_rn(v.w * inv))) & 0xff;
            q4[i] = (u32)q0 | ((u32)q1 << 8) | ((u32)q2 << 16) | ((u32)q3 << 24);
        }
    } else {
        for (int i = threadIdx.x; i < K; i += blockDim.x) {
            float v = rintf(ldf(x, kind, base + i) * inv);
            q[base + i] = (signed char)fminf(fmaxf(v, -128.f), 127.f);
        }
    }
}

// DEF-418: rowwise quantization telemetry kernel: stats[0]=nan_inf_rows, stats[1]=zero_rows, stats[2]=high_crest_rows (crest > 6.2)
extern "C" __global__ void quant_telemetry_rows(const void* x, int kind, int K, unsigned int* stats) {
    __shared__ float sm_max[32];
    __shared__ float sm_sq[32];
    __shared__ unsigned int sm_nan;
    if (threadIdx.x == 0) sm_nan = 0u;
    __syncthreads();
    const int r = blockIdx.x;
    const size_t base = (size_t)r * K;
    float mx = 0.f;
    float sq = 0.f;
    unsigned int local_nan = 0u;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        float v = ldf(x, kind, base + i);
        if (!isfinite(v)) {
            local_nan = 1u;
        } else {
            float av = fabsf(v);
            mx = fmaxf(mx, av);
            sq += v * v;
        }
    }
    if (local_nan) atomicOr(&sm_nan, 1u);
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        sq += __shfl_xor_sync(0xffffffff, sq, o);
    }
    if ((threadIdx.x & 31) == 0) {
        sm_max[threadIdx.x >> 5] = mx;
        sm_sq[threadIdx.x >> 5] = sq;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float g_mx = 0.f;
        float g_sq = 0.f;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) {
            g_mx = fmaxf(g_mx, sm_max[w]);
            g_sq += sm_sq[w];
        }
        if (sm_nan) atomicAdd(&stats[0], 1u);
        else if (g_mx == 0.f) atomicAdd(&stats[1], 1u);
        else {
            float rms = sqrtf(g_sq / (float)K);
            if (rms > 0.f && (g_mx / rms) > 6.2f) atomicAdd(&stats[2], 1u);
        }
    }
}

// out[m, n] = acc[m, n] * xs[m] * ws[n or 0] (+ bias[n]); grid (ceil(N/4/256), M), 4 columns per thread
__device__ __forceinline__ void st4(void* out, int okind, size_t i, float a, float b, float c, float d) {
    if (okind == 2) {
        uint2 v; v.x = (u32)f2bf(a) | ((u32)f2bf(b) << 16); v.y = (u32)f2bf(c) | ((u32)f2bf(d) << 16);
        *(uint2*)((u16*)out + i) = v;
    } else if (okind == 1) {
        uint2 v; v.x = (u32)f2h(a) | ((u32)f2h(b) << 16); v.y = (u32)f2h(c) | ((u32)f2h(d) << 16);
        *(uint2*)((u16*)out + i) = v;
    } else {
        *(float4*)((float*)out + i) = make_float4(a, b, c, d);
    }
}

extern "C" __global__ void int8_epilogue(const int* acc, const float* xs, const float* ws, int ws_per_row,
                                         const float* bias, int has_bias, void* out, int okind,
                                         unsigned long long M, unsigned long long N) {
    const int m = blockIdx.y;
    const int n = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (n >= (int)N) return;
    const float x = xs[m];
    const int4 a = *(const int4*)(acc + (size_t)m * N + n);
    float4 w = ws_per_row ? *(const float4*)(ws + n) : make_float4(ws[0], ws[0], ws[0], ws[0]);
    float4 bb = has_bias ? *(const float4*)(bias + n) : make_float4(0.f, 0.f, 0.f, 0.f);
    st4(out, okind, (size_t)m * N + n, a.x * x * w.x + bb.x, a.y * x * w.y + bb.y, a.z * x * w.z + bb.z, a.w * x * w.w + bb.w);
}

__device__ __forceinline__ float silu_r(float g, int okind) {
    if (okind == 2) g = bf2f(f2bf(g));
    float s = g / (1.f + __expf(-g));
    return okind == 2 ? bf2f(f2bf(s)) : s;
}

// swiglu epilogue: acc [M, 2F] -> out[m, j] = silu(gate) * up (gate = col j, up = col F + j)
extern "C" __global__ void int8_epilogue_swiglu(const int* acc, const float* xs, const float* ws, int ws_per_row,
                                                const float* bias, int has_bias, void* out, int okind,
                                                unsigned long long M, unsigned long long F) {
    const int m = blockIdx.y;
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (j >= (int)F) return;
    const float x = xs[m];
    const int* row = acc + (size_t)m * 2 * F;
    const int4 ga = *(const int4*)(row + j);
    const int4 ua = *(const int4*)(row + F + j);
    float4 wg = ws_per_row ? *(const float4*)(ws + j) : make_float4(ws[0], ws[0], ws[0], ws[0]);
    float4 wu = ws_per_row ? *(const float4*)(ws + F + j) : wg;
    float4 bg = has_bias ? *(const float4*)(bias + j) : make_float4(0.f, 0.f, 0.f, 0.f);
    float4 bu = has_bias ? *(const float4*)(bias + F + j) : make_float4(0.f, 0.f, 0.f, 0.f);
    auto up = [&](float v) { return okind == 2 ? bf2f(f2bf(v)) : v; };
    st4(out, okind, (size_t)m * F + j,
        silu_r(ga.x * x * wg.x + bg.x, okind) * up(ua.x * x * wu.x + bu.x),
        silu_r(ga.y * x * wg.y + bg.y, okind) * up(ua.y * x * wu.y + bu.y),
        silu_r(ga.z * x * wg.z + bg.z, okind) * up(ua.z * x * wu.z + bu.z),
        silu_r(ga.w * x * wg.w + bg.w, okind) * up(ua.w * x * wu.w + bu.w));
}

// fused RMSNorm(weight w) + adaLN modulate, one block per row; rounding matches the unfused path
extern "C" __global__ void rms_modulate(const void* x, int kind, const void* w, float eps, const float* scale,
                                        const float* shift, const u32* idx, void* out, int C) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const size_t base = (size_t)r * C;
    float sq = 0.f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) { float v = ldf(x, kind, base + c); sq += v * v; }
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffff, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    const float inv = rsqrtf(red[0] / (float)C + eps);
    const size_t row = (size_t)idx[r] * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float n = ldf(x, kind, base + c) * inv * ldf(w, kind, c);
        float sc = scale[row + c], sh = shift[row + c];
        if (kind == 2) { n = bf2f(f2bf(n)); sc = bf2f(f2bf(sc)); sh = bf2f(f2bf(sh)); }
        else if (kind == 1) { n = h2f(f2h(n)); sc = h2f(f2h(sc)); sh = h2f(f2h(sh)); }
        stf(out, kind, base + c, n * (1.f + sc) + sh);
    }
}

// out[s, c] = x[s, c] * (1 + scale[idx[s], c]) + shift[idx[s], c]; tables f32 [R, C]
extern "C" __global__ void modulate(const void* x, int kind, const float* scale, const float* shift,
                                    const u32* idx, void* out, unsigned long long S, unsigned long long C) {
    unsigned long long n = S * C;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long s = i / C, c = i % C;
        unsigned long long r = idx[s];
        float sc = bf2f(f2bf(scale[r * C + c])), sh = bf2f(f2bf(shift[r * C + c]));
        if (kind == 1) { sc = h2f(f2h(scale[r * C + c])); sh = h2f(f2h(shift[r * C + c])); }
        stf(out, kind, i, ldf(x, kind, i) * (1.f + sc) + sh);
    }
}

// out[s, c] = x[s, c] + y[s, c] * gate[idx[s], c]
extern "C" __global__ void gate_add(const void* x, const void* y, int kind, const float* gate,
                                    const u32* idx, void* out, unsigned long long S, unsigned long long C) {
    unsigned long long n = S * C;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long s = i / C, c = i % C;
        float g = gate[(unsigned long long)idx[s] * C + c];
        g = (kind == 1) ? h2f(f2h(g)) : bf2f(f2bf(g));
        stf(out, kind, i, ldf(x, kind, i) + ldf(y, kind, i) * g);
    }
}

// ---- latent upscaler (frames-first x[T, C, S]: S = H*W) ----

// GroupNorm statistics: block (g * split + k) sums a strided share of group g over all T and S
// (double accumulators: single pass, no cancellation). Group g is channels [g*cg, (g+1)*cg).
extern "C" __global__ void gn_partial(const void* x, int kind, unsigned long long T, unsigned long long C,
                                      unsigned long long S, int groups, int split, double* part) {
    int g = blockIdx.x / split, k = blockIdx.x % split;
    unsigned long long cg = C / groups, per = cg * S, n = T * per;
    double s1 = 0.0, s2 = 0.0;
    for (unsigned long long e = (unsigned long long)k * blockDim.x + threadIdx.x; e < n;
         e += (unsigned long long)split * blockDim.x) {
        unsigned long long t = e / per, r = e % per;
        double v = (double)ldf(x, kind, t * C * S + (unsigned long long)g * cg * S + r);
        s1 += v;
        s2 += v * v;
    }
    __shared__ double sh1[256], sh2[256];
    sh1[threadIdx.x] = s1;
    sh2[threadIdx.x] = s2;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            sh1[threadIdx.x] += sh1[threadIdx.x + o];
            sh2[threadIdx.x] += sh2[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        part[2 * blockIdx.x] = sh1[0];
        part[2 * blockIdx.x + 1] = sh2[0];
    }
}

// mr[2g] = mean, mr[2g+1] = 1/sqrt(var + eps)
extern "C" __global__ void gn_final(const double* part, int groups, int split, double n, float eps, float* mr) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    double s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < split; k++) {
        s1 += part[2 * (g * split + k)];
        s2 += part[2 * (g * split + k) + 1];
    }
    double mean = s1 / n, var = s2 / n - mean * mean;
    if (var < 0.0) var = 0.0;
    mr[2 * g] = (float)mean;
    mr[2 * g + 1] = (float)rsqrt(var + (double)eps);
}

// out = silu((x - mean) * rstd * gamma[c] + beta[c])
extern "C" __global__ void gn_silu(const void* x, int kind, unsigned long long T, unsigned long long C,
                                   unsigned long long S, int groups, const float* mr, const float* gamma,
                                   const float* beta, void* out) {
    unsigned long long n = T * C * S, cg = C / groups;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long c = (i / S) % C;
        int g = (int)(c / cg);
        float y = (ldf(x, kind, i) - mr[2 * g]) * mr[2 * g + 1] * gamma[c] + beta[c];
        stf(out, kind, i, y / (1.f + __expf(-y)));
    }
}

// depthwise conv over T (zero padded, K taps centered), per channel weights w[C, K] and bias b[C]
extern "C" __global__ void dw_time(const void* x, int kind, const float* w, const float* b, void* out,
                                   unsigned long long T, unsigned long long C, unsigned long long S, int K) {
    unsigned long long n = T * C * S;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long s = i % S, c = (i / S) % C;
        long long t = (long long)(i / (S * C));
        float acc = b[c];
        for (int k = 0; k < K; k++) {
            long long tt = t + k - K / 2;
            if (tt >= 0 && tt < (long long)T) acc += w[c * K + k] * ldf(x, kind, ((unsigned long long)tt * C + c) * S + s);
        }
        stf(out, kind, i, acc);
    }
}

// bilinear resize of planes x[N, H, W] -> [N, Ho, Wo], align_corners = false (PyTorch)
extern "C" __global__ void bilinear_hw(const void* x, int kind, void* out, unsigned long long N, int H, int W,
                                       int Ho, int Wo) {
    unsigned long long n = N * Ho * Wo;
    float sy = (float)H / (float)Ho, sx = (float)W / (float)Wo;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        int ox = (int)(i % Wo), oy = (int)((i / Wo) % Ho);
        unsigned long long p = i / ((unsigned long long)Wo * Ho);
        float fy = fmaxf(sy * ((float)oy + 0.5f) - 0.5f, 0.f), fx = fmaxf(sx * ((float)ox + 0.5f) - 0.5f, 0.f);
        int y0 = (int)fy, x0 = (int)fx;
        int y1 = min(y0 + 1, H - 1), x1 = min(x0 + 1, W - 1);
        float ly = fy - (float)y0, lx = fx - (float)x0;
        const unsigned long long base = p * (unsigned long long)H * W;
        float a = ldf(x, kind, base + (unsigned long long)y0 * W + x0), bb = ldf(x, kind, base + (unsigned long long)y0 * W + x1);
        float c = ldf(x, kind, base + (unsigned long long)y1 * W + x0), d = ldf(x, kind, base + (unsigned long long)y1 * W + x1);
        stf(out, kind, i, (a * (1.f - lx) + bb * lx) * (1.f - ly) + (c * (1.f - lx) + d * lx) * ly);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
struct U2 { u32 x, y; };
struct U4 { u32 x, y, z, w; };

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 a; asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p)); return a;
}

__device__ __forceinline__ void ptx_ldmatrix_x4(u32 a[4], const void* p) {
    u32 addr = smem_u32(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ptx_mma_m16n8k64_s4(
    int d[4], const u32 a[4], const u32 b[2], const int c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}

__device__ __forceinline__ u32 pack_f32x8_to_s4x8(const float v[8], float inv_scale) {
    u32 packed = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = __float2int_rn(v[i] * inv_scale);
        q = max(-7, min(7, q));
        packed |= (((u32)(q & 0xF)) << (i * 4));
    }
    return packed;
}

__device__ __forceinline__ void hadamard4_in_register(
    float& x0, float& x1, float& x2, float& x3
) {
    float s = (x0 + x1) + (x2 + x3);
    float orig_x0 = x0;
    float orig_x1 = x1;
    x0 = __fmaf_rn(-2.0f, x3, s);
    x1 = __fmaf_rn(-2.0f, x2, s);
    x2 = __fmaf_rn(-2.0f, orig_x1, s);
    x3 = __fmaf_rn(-2.0f, orig_x0, s);
}

__device__ __forceinline__ void convrot_h256_warp_inplace(float r[8]) {
    constexpr unsigned int FULL_MASK = 0xffffffffu;

    // Stage 1: Stride = 1 (inside register)
    hadamard4_in_register(r[0], r[1], r[2], r[3]);
    hadamard4_in_register(r[4], r[5], r[6], r[7]);

    // Stage 2: Stride = 4
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float u0 = r[k];
        float u1 = r[k + 4];
        float v0 = __shfl_xor_sync(FULL_MASK, u0, 1);
        float v1 = __shfl_xor_sync(FULL_MASK, u1, 1);
        float s  = (u0 + u1) + (v0 + v1);
        r[k]     = __fmaf_rn(-2.0f, v1, s);
        r[k + 4] = __fmaf_rn(-2.0f, v0, s);
    }

    // Stage 3: Stride = 16
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float val = r[m];
        float s   = val + __shfl_xor_sync(FULL_MASK, val, 2);
        s        += __shfl_xor_sync(FULL_MASK, s, 4);
        float opp = __shfl_xor_sync(FULL_MASK, val, 6);
        r[m]      = __fmaf_rn(-2.0f, opp, s);
    }

    // Stage 4: Stride = 64
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float val = r[m];
        float s   = val + __shfl_xor_sync(FULL_MASK, val, 8);
        s        += __shfl_xor_sync(FULL_MASK, s, 16);
        float opp = __shfl_xor_sync(FULL_MASK, val, 24);
        r[m]      = __fmaf_rn(-2.0f, opp, s) * 0.0625f;
    }
}

// 融合 ConvRot 的量化算子：直接接收原始未旋轉的 X (BF16)，在寄存器內正交變換後動態量化
extern "C" __global__ void quant_act_w4a4_group256_fused_convrot(
    const u16* __restrict__ X,
    u32* __restrict__ A_packed,
    u16* __restrict__ S_x,
    int M, int K
) {
    int num_groups = K >> 8;
    int total_groups = M * num_groups;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int group_idx = tid >> 5;
    int lane_id = tid & 31;

    if (group_idx >= total_groups) return;

    int m = group_idx / num_groups;
    int g = group_idx % num_groups;

    int k_base = (g << 8) + (lane_id << 3);
    const u16* x_ptr = X + (size_t)m * K + k_base;

    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf2f(x_ptr[i]);
    }

    // 在寄存器內就地進行 ConvRot (H_256) 正交旋轉變換
    convrot_h256_warp_inplace(v);

    float max_abs = 1e-7f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        max_abs = fmaxf(max_abs, fabsf(v[i]));
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, mask));
    }

    float scale = fmaxf(max_abs / 7.0f, 1e-4f);
    float inv_scale = 1.0f / scale;

    u32 packed = pack_f32x8_to_s4x8(v, inv_scale);
    A_packed[(size_t)m * (K >> 3) + (g << 5) + lane_id] = packed;
    if (lane_id == 0) {
        S_x[(size_t)m * num_groups + g] = f2h(scale);
    }
}

extern "C" __global__ void quant_act_w4a4_group256(
    const u16* __restrict__ X,
    u32* __restrict__ A_packed,
    u16* __restrict__ S_x,
    int M, int K
) {
    int num_groups = K >> 8;
    int total_groups = M * num_groups;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int group_idx = tid >> 5;
    int lane_id = tid & 31;

    if (group_idx >= total_groups) return;

    int m = group_idx / num_groups;
    int g = group_idx % num_groups;

    int k_base = (g << 8) + (lane_id << 3);
    const u16* x_ptr = X + (size_t)m * K + k_base;

    float v[8];
    float max_abs = 1e-7f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf2f(x_ptr[i]);
        max_abs = fmaxf(max_abs, fabsf(v[i]));
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        max_abs = fmaxf(max_abs, __shfl_xor_sync(0xffffffffu, max_abs, mask));
    }

    // sp001 審核優化：對稱映射至 [-7, 7]，消除 -6.67% 峰值偏差；下界防範 FP16 下溢
    float scale = fmaxf(max_abs / 7.0f, 1e-4f);
    float inv_scale = 1.0f / scale;

    u32 packed = pack_f32x8_to_s4x8(v, inv_scale);
    A_packed[(size_t)m * (K >> 3) + (g << 5) + lane_id] = packed;
    if (lane_id == 0) {
        S_x[(size_t)m * num_groups + g] = f2h(scale);
    }
}

extern "C" __global__ __launch_bounds__(128, 2)
void ampere_w4a4_group256_gemm_sm86(
    const u32* __restrict__ A_packed,
    const U2* __restrict__ B_preswizzled,
    const u16* __restrict__ S_x,
    const u16* __restrict__ S_w,
    u16* __restrict__ Y_out,
    int M, int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK_U32 = 32;
    constexpr int SMEM_A_STRIDE = BK_U32 + 4;

    __shared__ alignas(16) u32 s_A[BM][SMEM_A_STRIDE];
    __shared__ alignas(16) U2  s_B[8][4][32];
    __shared__ float s_scale_x[BM];
    __shared__ float s_scale_w[BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int warp_m_idx = warp_id >> 1;
    const int warp_n_idx = warp_id & 1;

    const int cta_m_base = blockIdx.y * BM;
    const int cta_n_base = blockIdx.x * BN;

    const int num_groups = K >> 8;
    const int k_u32_global_stride = K >> 3;
    const int k_tile64_global_stride = K >> 6;

    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    float acc_f32[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                acc_f32[mi][ni][r] = 0.0f;
            }
        }
    }

    for (int g = 0; g < num_groups; ++g) {
        #pragma unroll
        for (int load_idx = tid; load_idx < (BM * (BK_U32 / 4)); load_idx += 128) {
            int row = load_idx >> 3;
            int col_u32 = (load_idx & 7) << 2;
            int global_m = cta_m_base + row;
            int global_k_u32 = (g << 5) + col_u32;

            U4 vec_a = {0u, 0u, 0u, 0u};
            if (global_m < M) {
                vec_a = *reinterpret_cast<const U4*>(
                    &A_packed[(size_t)global_m * k_u32_global_stride + global_k_u32]
                );
            }
            *reinterpret_cast<U4*>(&s_A[row][col_u32]) = vec_a;
        }

        #pragma unroll
        for (int load_idx = tid; load_idx < (8 * 4 * 32); load_idx += 128) {
            int n_tile_local = load_idx >> 7;
            int k_step_local = (load_idx >> 5) & 3;
            int l_id         = load_idx & 31;

            int global_n_tile = (cta_n_base >> 3) + n_tile_local;
            int global_k_tile = (g << 2) + k_step_local;

            U2 val_b = {0u, 0u};
            if ((global_n_tile << 3) < N) {
                size_t b_offset = ((size_t)global_n_tile * k_tile64_global_stride + global_k_tile) * 32 + l_id;
                val_b = B_preswizzled[b_offset];
            }
            s_B[n_tile_local][k_step_local][l_id] = val_b;
        }

        if (tid < BM) {
            int gm = cta_m_base + tid;
            s_scale_x[tid] = (gm < M) ? h2f(S_x[(size_t)gm * num_groups + g]) : 0.0f;
        } else if (tid < BM + BN) {
            int local_n = tid - BM;
            int gn = cta_n_base + local_n;
            s_scale_w[local_n] = (gn < N) ? h2f(S_w[(size_t)gn * num_groups + g]) : 0.0f;
        }

        __syncthreads();

        int acc_s32[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    acc_s32[mi][ni][r] = 0;
                }
            }
        }

        #pragma unroll
        for (int k_step = 0; k_step < 4; ++k_step) {
            u32 reg_a[2][4];
            u32 reg_b[4][2];

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int grp = lane_id >> 3;
                int tid8 = lane_id & 7;
                int a_row = (warp_m_idx << 5) + (mi << 4) + ((grp & 1) << 3) + tid8;
                int a_col = (k_step << 3) + ((grp >> 1) << 2);
                ptx_ldmatrix_x4(reg_a[mi], &s_A[a_row][a_col]);
            }

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int n_tile_local = (warp_n_idx << 2) + ni;
                U2 raw_b = s_B[n_tile_local][k_step][lane_id];
                reg_b[ni][0] = raw_b.x;
                reg_b[ni][1] = raw_b.y;
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    ptx_mma_m16n8k64_s4(acc_s32[mi][ni], reg_a[mi], reg_b[ni], acc_s32[mi][ni]);
                }
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int m0_local = (warp_m_idx << 5) + (mi << 4) + group_id;
            int m1_local = m0_local + 8;
            float sx0 = s_scale_x[m0_local];
            float sx1 = s_scale_x[m1_local];

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int n0_local = (warp_n_idx << 5) + (ni << 3) + (tid_in_group << 1);
                int n1_local = n0_local + 1;
                float sw0 = s_scale_w[n0_local];
                float sw1 = s_scale_w[n1_local];

                acc_f32[mi][ni][0] += (float)acc_s32[mi][ni][0] * (sx0 * sw0);
                acc_f32[mi][ni][1] += (float)acc_s32[mi][ni][1] * (sx0 * sw1);
                acc_f32[mi][ni][2] += (float)acc_s32[mi][ni][2] * (sx1 * sw0);
                acc_f32[mi][ni][3] += (float)acc_s32[mi][ni][3] * (sx1 * sw1);
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int global_m0 = cta_m_base + (warp_m_idx << 5) + (mi << 4) + group_id;
        int global_m1 = global_m0 + 8;

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int global_n0 = cta_n_base + (warp_n_idx << 5) + (ni << 3) + (tid_in_group << 1);

            if (global_m0 < M && (global_n0 + 1) < N) {
                u16 p0 = f2bf(acc_f32[mi][ni][0]);
                u16 p1 = f2bf(acc_f32[mi][ni][1]);
                *reinterpret_cast<u32*>(&Y_out[(size_t)global_m0 * N + global_n0]) = ((u32)p1 << 16) | (u32)p0;
            }
            if (global_m1 < M && (global_n0 + 1) < N) {
                u16 p0 = f2bf(acc_f32[mi][ni][2]);
                u16 p1 = f2bf(acc_f32[mi][ni][3]);
                *reinterpret_cast<u32*>(&Y_out[(size_t)global_m1 * N + global_n0]) = ((u32)p1 << 16) | (u32)p0;
            }
        }
    }
}

#endif // __CUDA_ARCH__ >= 800

extern "C" __global__ void copy_slice_col(void* dst, const void* src,
                                         unsigned long long rows, unsigned long long dst_cols, unsigned long long src_cols,
                                         unsigned long long col_offset, int kind) {
    unsigned long long n = rows * src_cols;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; i < n;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        unsigned long long r = i / src_cols;
        unsigned long long c = i % src_cols;
        unsigned long long dst_idx = r * dst_cols + col_offset + c;
        stf(dst, kind, dst_idx, ldf(src, kind, i));
    }
}


extern "C" __global__ void gather_groups_to_rows(void* dst, const void* src,
                                                unsigned long long N, unsigned long long G, unsigned long long W, int kind) {
    unsigned long long row = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (row >= N) return;
    unsigned long long g = blockIdx.y;
    if (g >= G) return;

    unsigned long long src_idx = (g * N + row) * W;
    unsigned long long dst_idx = (row * G + g) * W;

    if ((kind == 1 || kind == 2) && (W % 2 == 0)) {
        const u32* src32 = (const u32*)((const u16*)src + src_idx);
        u32* dst32 = (u32*)((u16*)dst + dst_idx);
        unsigned long long num_u32 = W / 2;
        for (unsigned long long i = 0; i < num_u32; i++) {
            dst32[i] = src32[i];
        }
    } else {
        for (unsigned long long i = 0; i < W; i++) {
            stf(dst, kind, dst_idx + i, ldf(src, kind, src_idx + i));
        }
    }
}

// ==================== 9004 GGUF K-Quants Dequant Kernels ====================
#define QK_K 256
#define QK4_0 32
#define QK8_0 32

#pragma pack(push, 1)
struct block_q4_0 {
    u16 d;
    u8  qs[QK4_0 / 2];
};

struct block_q8_0 {
    u16 d;
    signed char qs[QK8_0];
};

struct block_q2_K {
    u8  scales[QK_K / 16];
    u8  qs[QK_K / 4];
    u16 d;
    u16 dmin;
};

struct block_q3_K {
    u8  hmask[QK_K / 8];
    u8  qs[QK_K / 4];
    u8  scales[12];
    u16 d;
};

struct block_q4_K {
    u16 d;
    u16 dmin;
    u8  scales[12];
    u8  qs[QK_K / 2];
};

struct block_q5_K {
    u16 d;
    u16 dmin;
    u8  scales[12];
    u8  qh[QK_K / 8];
    u8  qs[QK_K / 2];
};

struct block_q6_K {
    u8  ql[QK_K / 2];
    u8  qh[QK_K / 4];
    signed char scales[QK_K / 16];
    u16 d;
};
#pragma pack(pop)

__device__ __forceinline__ void get_scale_min_k4(int j, const u8* q, u8& d, u8& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

extern "C" __global__ void dequant_gguf_q4_0(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q4_0* x = reinterpret_cast<const block_q4_0*>(vx);
    const int tid = threadIdx.x;
    if (tid >= 16) return;
    const float d = h2f(x[i].d);
    const u8 q = x[i].qs[tid];
    const size_t base = i * QK4_0;
    stf(yy, kind, base + tid,      d * ((float)(q & 0xF) - 8.0f));
    stf(yy, kind, base + tid + 16, d * ((float)(q >>  4) - 8.0f));
}

extern "C" __global__ void dequant_gguf_q8_0(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q8_0* x = reinterpret_cast<const block_q8_0*>(vx);
    const int tid = threadIdx.x;
    const float d = h2f(x[i].d);
    stf(yy, kind, i * QK8_0 + tid, d * (float)x[i].qs[tid]);
}

extern "C" __global__ void dequant_gguf_q2_k(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q2_K* x = reinterpret_cast<const block_q2_K*>(vx);
    const size_t tid = threadIdx.x;
    const size_t n   = tid / 32;
    const size_t l   = tid - 32 * n;
    const size_t is  = 8 * n + l / 16;

    const u8 q = x[i].qs[32 * n + l];
    const float dall = h2f(x[i].d);
    const float dmin = h2f(x[i].dmin);
    const size_t base = i * QK_K + 128 * n;

    stf(yy, kind, base + l +  0, dall * (float)(x[i].scales[is + 0] & 0xF) * (float)((q >> 0) & 3) - dmin * (float)(x[i].scales[is + 0] >> 4));
    stf(yy, kind, base + l + 32, dall * (float)(x[i].scales[is + 2] & 0xF) * (float)((q >> 2) & 3) - dmin * (float)(x[i].scales[is + 2] >> 4));
    stf(yy, kind, base + l + 64, dall * (float)(x[i].scales[is + 4] & 0xF) * (float)((q >> 4) & 3) - dmin * (float)(x[i].scales[is + 4] >> 4));
    stf(yy, kind, base + l + 96, dall * (float)(x[i].scales[is + 6] & 0xF) * (float)((q >> 6) & 3) - dmin * (float)(x[i].scales[is + 6] >> 4));
}

extern "C" __global__ void dequant_gguf_q3_k(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q3_K* x = reinterpret_cast<const block_q3_K*>(vx);

    const int r   = threadIdx.x / 4;
    const int tid = r / 2;
    const int is0 = r % 2;
    const int l0  = 16 * is0 + 4 * (threadIdx.x % 4);
    const int n   = tid / 4;
    const int j   = tid - 4 * n;

    const u8 m = 1 << (4 * n + j);
    const int is = 8 * n + 2 * j + is0;
    const int shift = 2 * j;

    const signed char us = is <  4 ? (x[i].scales[is - 0] & 0xF) | (((x[i].scales[is + 8] >> 0) & 3) << 4) :
                           is <  8 ? (x[i].scales[is - 0] & 0xF) | (((x[i].scales[is + 4] >> 2) & 3) << 4) :
                           is < 12 ? (x[i].scales[is - 8] >>  4) | (((x[i].scales[is + 0] >> 4) & 3) << 4) :
                                     (x[i].scales[is - 8] >>  4) | (((x[i].scales[is - 4] >> 6) & 3) << 4);
    const float d_all = h2f(x[i].d);
    const float dl = d_all * (float)(us - 32);

    const size_t y_base = i * QK_K + 128 * n + 32 * j;
    const u8* q  = x[i].qs + 32 * n;
    const u8* hm = x[i].hmask;

    #pragma unroll
    for (int l = l0; l < l0 + 4; ++l) {
        float val = dl * (float)((signed char)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
        stf(yy, kind, y_base + l, val);
    }
}

extern "C" __global__ void dequant_gguf_q4_k(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q4_K* x = reinterpret_cast<const block_q4_K*>(vx);

    const int tid = threadIdx.x;
    const int il  = tid / 8;
    const int ir  = tid % 8;
    const int is  = 2 * il;
    const int n   = 4;

    const size_t y_base = i * QK_K + 64 * il + n * ir;
    const float dall = h2f(x[i].d);
    const float dmin = h2f(x[i].dmin);
    const u8* q = x[i].qs + 32 * il + n * ir;

    u8 sc, m;
    get_scale_min_k4(is + 0, x[i].scales, sc, m);
    const float d1 = dall * (float)sc; const float m1 = dmin * (float)m;
    get_scale_min_k4(is + 1, x[i].scales, sc, m);
    const float d2 = dall * (float)sc; const float m2 = dmin * (float)m;

    #pragma unroll
    for (int l = 0; l < n; ++l) {
        stf(yy, kind, y_base + l +  0, d1 * (float)(q[l] & 0xF) - m1);
        stf(yy, kind, y_base + l + 32, d2 * (float)(q[l] >>  4) - m2);
    }
}

extern "C" __global__ void dequant_gguf_q5_k(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q5_K* x = reinterpret_cast<const block_q5_K*>(vx);

    const int tid = threadIdx.x;
    const int il  = tid / 16;
    const int ir  = tid % 16;
    const int is  = 2 * il;

    const size_t y_base = i * QK_K + 64 * il + 2 * ir;
    const float dall = h2f(x[i].d);
    const float dmin = h2f(x[i].dmin);

    const u8* ql = x[i].qs + 32 * il + 2 * ir;
    const u8* qh = x[i].qh + 2 * ir;

    u8 sc, m;
    get_scale_min_k4(is + 0, x[i].scales, sc, m);
    const float d1 = dall * (float)sc; const float m1 = dmin * (float)m;
    get_scale_min_k4(is + 1, x[i].scales, sc, m);
    const float d2 = dall * (float)sc; const float m2 = dmin * (float)m;

    u8 hm = 1 << (2 * il);
    stf(yy, kind, y_base +  0, d1 * (float)((ql[0] & 0xF) + ((qh[0] & hm) ? 16 : 0)) - m1);
    stf(yy, kind, y_base +  1, d1 * (float)((ql[1] & 0xF) + ((qh[1] & hm) ? 16 : 0)) - m1);
    hm <<= 1;
    stf(yy, kind, y_base + 32, d2 * (float)((ql[0] >>  4) + ((qh[0] & hm) ? 16 : 0)) - m2);
    stf(yy, kind, y_base + 33, d2 * (float)((ql[1] >>  4) + ((qh[1] & hm) ? 16 : 0)) - m2);
}

extern "C" __global__ void dequant_gguf_q6_k(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_q6_K* x = reinterpret_cast<const block_q6_K*>(vx);

    const int tid = threadIdx.x;
    const int ip  = tid / 32;
    const int il  = tid - 32 * ip;
    const int is  = 8 * ip + il / 16;

    const size_t y_base = i * QK_K + 128 * ip + il;
    const float d = h2f(x[i].d);

    const u8* ql = x[i].ql + 64 * ip + il;
    const u8  qh = x[i].qh[32 * ip + il];
    const signed char* sc = x[i].scales + is;

    stf(yy, kind, y_base +  0, d * (float)sc[0] * (float)((signed char)((ql[ 0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
    stf(yy, kind, y_base + 32, d * (float)sc[2] * (float)((signed char)((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
    stf(yy, kind, y_base + 64, d * (float)sc[4] * (float)((signed char)((ql[ 0] >>  4) | (((qh >> 4) & 3) << 4)) - 32));
    stf(yy, kind, y_base + 96, d * (float)sc[6] * (float)((signed char)((ql[32] >>  4) | (((qh >> 6) & 3) << 4)) - 32));
}

// Direct MMQ for Q3_K
// x: [M, K] in BF16 (u16)
// w: [N, (K/256) * 110] raw block_q3_K bytes
// y: [M, N] in BF16 (u16)
extern "C" __global__ void mmq_q3_k_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m = blockIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m >= M || n >= N) return;

    int num_blocks = K / QK_K;
    const block_q3_K* w_row = ((const block_q3_K*)w_raw) + (size_t)n * num_blocks;
    const u16* x_row = x + (size_t)m * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q3_K* blk = &w_row[b];
        float d_all = h2f(blk->d);

        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            int n_idx = s / 8;
            int r = s % 8;
            int j = r / 2;
            int is0 = r % 2;

            u8 mask = 1 << (4 * n_idx + j);
            int shift = 2 * j;
            int is = 8 * n_idx + 2 * j + is0;

            signed char us = is < 4 ? (blk->scales[is - 0] & 0xF) | (((blk->scales[is + 8] >> 0) & 3) << 4) :
                             is < 8 ? (blk->scales[is - 0] & 0xF) | (((blk->scales[is + 4] >> 2) & 3) << 4) :
                             is < 12 ? (blk->scales[is - 8] >> 4) | (((blk->scales[is + 0] >> 4) & 3) << 4) :
                                       (blk->scales[is - 8] >> 4) | (((blk->scales[is - 4] >> 6) & 3) << 4);

            float dl = d_all * (float)(us - 32);

            const u8* q = blk->qs + 32 * n_idx;
            const u8* hm = blk->hmask;
            int l_offset = 16 * is0;

            int k_sub_base = b * QK_K + 128 * n_idx + 32 * j + l_offset;

            float sub_dot = 0.0f;
            #pragma unroll
            for (int l = 0; l < 16; ++l) {
                int l_curr = l_offset + l;
                float w_val = (float)((signed char)((q[l_curr] >> shift) & 3) - ((hm[l_curr] & mask) ? 0 : 4));
                float x_val = bf2f(x_row[k_sub_base + l]);
                sub_dot += x_val * w_val;
            }

            acc += dl * sub_dot;
        }
    }

    y[(size_t)m * N + n] = f2bf(acc);
}

extern "C" __global__ void mmq_q5_k_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK_K;
    const block_q5_K* w_row = ((const block_q5_K*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q5_K* blk = &w_row[b];
        float dall = h2f(blk->d);
        float dmin = h2f(blk->dmin);

        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            int is = 2 * il;
            u8 sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk->scales, sc1, m1);
            get_scale_min_k4(is + 1, blk->scales, sc2, m2);

            float d1 = dall * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = dall * (float)sc2;
            float min2 = dmin * (float)m2;

            u8 hm1 = 1 << (2 * il);
            u8 hm2 = hm1 << 1;

            const u8* ql = blk->qs + 32 * il;
            const u8* qh = blk->qh;

            int k_base1 = b * QK_K + 64 * il;
            int k_base2 = k_base1 + 32;

            float dot1 = 0.0f;
            float dot2 = 0.0f;

            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float w1 = (float)((ql[l] & 0xF) + ((qh[l] & hm1) ? 16 : 0));
                float x1 = bf2f(x_row[k_base1 + l]);
                dot1 += x1 * (d1 * w1 - min1);

                float w2 = (float)((ql[l] >> 4) + ((qh[l] & hm2) ? 16 : 0));
                float x2 = bf2f(x_row[k_base2 + l]);
                dot2 += x2 * (d2 * w2 - min2);
            }

            acc += dot1 + dot2;
        }
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}

extern "C" __global__ void mmq_q4_k_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK_K;
    const block_q4_K* w_row = ((const block_q4_K*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q4_K* blk = &w_row[b];
        float dall = h2f(blk->d);
        float dmin = h2f(blk->dmin);

        #pragma unroll
        for (int il = 0; il < 4; ++il) {
            int is = 2 * il;
            u8 sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, blk->scales, sc1, m1);
            get_scale_min_k4(is + 1, blk->scales, sc2, m2);

            float d1 = dall * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = dall * (float)sc2;
            float min2 = dmin * (float)m2;

            const u8* q = blk->qs + 32 * il;

            int k_base1 = b * QK_K + 64 * il;
            int k_base2 = k_base1 + 32;

            float dot1 = 0.0f;
            float dot2 = 0.0f;

            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                float w1 = (float)(q[l] & 0xF);
                float x1 = bf2f(x_row[k_base1 + l]);
                dot1 += x1 * (d1 * w1 - min1);

                float w2 = (float)(q[l] >> 4);
                float x2 = bf2f(x_row[k_base2 + l]);
                dot2 += x2 * (d2 * w2 - min2);
            }

            acc += dot1 + dot2;
        }
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}

extern "C" __global__ void mmq_q8_0_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK8_0;
    const block_q8_0* w_row = ((const block_q8_0*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q8_0* blk = &w_row[b];
        float d = h2f(blk->d);
        const signed char* qs = blk->qs;
        int k_base = b * QK8_0;

        float sub_dot = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            float w_val = (float)qs[l];
            float x_val = bf2f(x_row[k_base + l]);
            sub_dot += x_val * w_val;
        }

        acc += d * sub_dot;
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}


extern "C" __global__ void mmq_q6_k_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK_K;
    const block_q6_K* w_row = ((const block_q6_K*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q6_K* blk = &w_row[b];
        float d = h2f(blk->d);

        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const u8* ql_base = blk->ql + 64 * ip;
            const u8* qh_base = blk->qh + 32 * ip;
            const signed char* sc_base = blk->scales + 8 * ip;
            int k_half = b * QK_K + 128 * ip;

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const signed char* sc = sc_base + sub;
                float s0 = d * (float)sc[0];
                float s2 = d * (float)sc[2];
                float s4 = d * (float)sc[4];
                float s6 = d * (float)sc[6];

                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    int il = sub * 16 + l;
                    u8 ql_0 = ql_base[il];
                    u8 ql_32 = ql_base[32 + il];
                    u8 qh = qh_base[il];

                    float w0 = (float)((signed char)((ql_0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                    float w1 = (float)((signed char)((ql_32 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                    float w2 = (float)((signed char)((ql_0 >> 4) | (((qh >> 4) & 3) << 4)) - 32);
                    float w3 = (float)((signed char)((ql_32 >> 4) | (((qh >> 6) & 3) << 4)) - 32);

                    float x0 = bf2f(x_row[k_half + il + 0]);
                    float x1 = bf2f(x_row[k_half + il + 32]);
                    float x2 = bf2f(x_row[k_half + il + 64]);
                    float x3 = bf2f(x_row[k_half + il + 96]);

                    acc += s0 * (w0 * x0) + s2 * (w1 * x1) + s4 * (w2 * x2) + s6 * (w3 * x3);
                }
            }
        }
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}


extern "C" __global__ void mmq_q4_0_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK4_0;
    const block_q4_0* w_row = ((const block_q4_0*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q4_0* blk = &w_row[b];
        float d = h2f(blk->d);
        const u8* qs = blk->qs;
        int k_base = b * QK4_0;

        float sub_dot = 0.0f;
        #pragma unroll
        for (int l = 0; l < 16; ++l) {
            u8 q = qs[l];
            float w0 = (float)(q & 0xF) - 8.0f;
            float w1 = (float)(q >> 4) - 8.0f;
            float x0 = bf2f(x_row[k_base + l]);
            float x1 = bf2f(x_row[k_base + 16 + l]);
            sub_dot += x0 * w0 + x1 * w1;
        }

        acc += d * sub_dot;
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}


extern "C" __global__ void mmq_q2_k_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK_K;
    const block_q2_K* w_row = ((const block_q2_K*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_q2_K* blk = &w_row[b];
        float dall = h2f(blk->d);
        float dmin = h2f(blk->dmin);

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const u8* qs = blk->qs + 32 * n;
            const u8* sc_base = blk->scales + 8 * n;
            int k_half = b * QK_K + 128 * n;

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const u8* sc = sc_base + sub;
                float d0 = dall * (float)(sc[0] & 0xF);
                float m0 = dmin * (float)(sc[0] >> 4);
                float d2 = dall * (float)(sc[2] & 0xF);
                float m2 = dmin * (float)(sc[2] >> 4);
                float d4 = dall * (float)(sc[4] & 0xF);
                float m4 = dmin * (float)(sc[4] >> 4);
                float d6 = dall * (float)(sc[6] & 0xF);
                float m6 = dmin * (float)(sc[6] >> 4);

                #pragma unroll
                for (int l = 0; l < 16; ++l) {
                    int il = sub * 16 + l;
                    u8 q = qs[il];

                    float w0 = (float)((q >> 0) & 3);
                    float w1 = (float)((q >> 2) & 3);
                    float w2 = (float)((q >> 4) & 3);
                    float w3 = (float)((q >> 6) & 3);

                    float x0 = bf2f(x_row[k_half + il +  0]);
                    float x1 = bf2f(x_row[k_half + il + 32]);
                    float x2 = bf2f(x_row[k_half + il + 64]);
                    float x3 = bf2f(x_row[k_half + il + 96]);

                    acc += x0 * (d0 * w0 - m0)
                         + x1 * (d2 * w1 - m2)
                         + x2 * (d4 * w2 - m4)
                         + x3 * (d6 * w3 - m6);
                }
            }
        }
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}


typedef signed char i8;

#pragma pack(push, 1)
typedef struct {
    u16 d;
    u16 scales_h;
    u8  scales_l[4];
    u8  qs[128];
} block_iq4_xs;
#pragma pack(pop)

__constant__ i8 kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

extern "C" __global__ void dequant_gguf_iq4_xs(const void* __restrict__ vx, void* __restrict__ yy, int kind) {
    const size_t i = blockIdx.x;
    const block_iq4_xs* x = reinterpret_cast<const block_iq4_xs*>(vx);
    const int tid = threadIdx.x;
    if (tid >= 128) return;

    const float d = h2f(x[i].d);
    const u16 scales_h = x[i].scales_h;
    const u8* scales_l = x[i].scales_l;

    int ib = tid / 16;
    int j = tid % 16;

    int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);

    u8 q = x[i].qs[tid];
    float v0 = dl * (float)kvalues_iq4nl[q & 0xF];
    float v1 = dl * (float)kvalues_iq4nl[q >> 4];

    size_t base = i * QK_K + 32 * ib;
    stf(yy, kind, base + j, v0);
    stf(yy, kind, base + 16 + j, v1);
}

extern "C" __global__ void mmq_iq4_xs_direct(
    const u16* __restrict__ x,
    const void* __restrict__ w_raw,
    u16* __restrict__ y,
    int M,
    int N,
    int K
) {
    int m_idx = blockIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx >= M || n_idx >= N) return;

    int num_blocks = K / QK_K;
    const block_iq4_xs* w_row = ((const block_iq4_xs*)w_raw) + (size_t)n_idx * num_blocks;
    const u16* x_row = x + (size_t)m_idx * K;

    float acc = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        const block_iq4_xs* blk = &w_row[b];
        float d = h2f(blk->d);
        u16 scales_h = blk->scales_h;
        const u8* scales_l = blk->scales_l;
        const u8* qs = blk->qs;

        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);

            int k_base = b * QK_K + 32 * ib;
            const u8* sub_qs = qs + 16 * ib;

            float sub_dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                u8 q = sub_qs[j];
                float v0 = (float)kvalues_iq4nl[q & 0xF];
                float v1 = (float)kvalues_iq4nl[q >> 4];

                float x0 = bf2f(x_row[k_base + j]);
                float x1 = bf2f(x_row[k_base + 16 + j]);

                sub_dot += x0 * v0 + x1 * v1;
            }

            acc += dl * sub_dot;
        }
    }

    y[(size_t)m_idx * N + n_idx] = f2bf(acc);
}


extern "C" __global__ void apply_score_mask(
    float* s, unsigned long long bh, int nq, int nk,
    int q_g_lo, int k_g_lo, int causal, int causal_shift, int window
) {
    unsigned long long total = bh * (unsigned long long)nq * (unsigned long long)nk;
    for (unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x; idx < total;
         idx += (unsigned long long)blockDim.x * gridDim.x) {
        int j = (int)(idx % (unsigned long long)nk);
        int i = (int)((idx / (unsigned long long)nk) % (unsigned long long)nq);
        int qi = q_g_lo + i;
        int kj = k_g_lo + j;
        bool masked = false;
        if (causal && kj > qi + causal_shift) masked = true;
        if (window >= 0 && (kj + window < qi || kj > qi + window)) masked = true;
        if (masked) s[idx] = __int_as_float((int)0xff800000);
    }
}


// Per-row absmax normalization for D2S6/DS4 MMQ: scales each row to [-127, 127] so FP16 block scales/sums
// in block_q8_1_mmq never overflow (>65504) on SwiGLU spikes or underflow (<6e-5) on low-energy audio tokens.
extern "C" __global__ void row_scale_norm_f32(
    const float* __restrict__ x, float* __restrict__ x_scaled, float* __restrict__ row_scale,
    int m, int k)
{
    int r = blockIdx.x;
    if (r >= m) return;
    const float* row = x + (size_t)r * k;
    float* out_row = x_scaled + (size_t)r * k;

    float local_max = 0.0f;
    int has_nan = 0;
    int k4 = k >> 2;
    const float4* row4 = (const float4*)row;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        float4 v = row4[i];
        if (!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w)) {
            has_nan = 1;
        } else {
            local_max = fmaxf(local_max, fabsf(v.x));
            local_max = fmaxf(local_max, fabsf(v.y));
            local_max = fmaxf(local_max, fabsf(v.z));
            local_max = fmaxf(local_max, fabsf(v.w));
        }
    }
    for (int i = (k4 << 2) + threadIdx.x; i < k; i += blockDim.x) {
        float v = row[i];
        if (!isfinite(v)) has_nan = 1;
        else local_max = fmaxf(local_max, fabsf(v));
    }

    __shared__ float smax[256];
    __shared__ int snan[256];
    smax[threadIdx.x] = local_max;
    snan[threadIdx.x] = has_nan;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
            snan[threadIdx.x] |= snan[threadIdx.x + s];
        }
        __syncthreads();
    }

    float amax = smax[0];
    int row_nan = snan[0];
    float scale = 0.0f;
    float inv = 0.0f;
    if (row_nan) {
        scale = __int_as_float(0x7fc00000);
        inv = 1.0f;
    } else if (amax > 0.0f) {
        scale = amax * (1.0f / 127.0f);
        inv = 127.0f / amax;
    }
    if (threadIdx.x == 0) row_scale[r] = scale;

    float4* out4 = (float4*)out_row;
    for (int i = threadIdx.x; i < k4; i += blockDim.x) {
        float4 v = row4[i];
        out4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    for (int i = (k4 << 2) + threadIdx.x; i < k; i += blockDim.x) {
        out_row[i] = row[i] * inv;
    }
}

extern "C" __global__ void row_unscale_inplace_f32(
    float* __restrict__ y, const float* __restrict__ row_scale, int m, int n)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * n;
    if (idx >= total) return;
    int r = (int)(idx / (size_t)n);
    y[idx] *= row_scale[r];
}

extern "C" __global__ void online_softmax_update_f32(
    float* __restrict__ s,     // [total_rows, nk], overwritten in-place with P
    float* __restrict__ m_arr, // [total_rows]
    float* __restrict__ l_arr, // [total_rows]
    float* __restrict__ acc,   // [total_rows, d]
    long long total_rows,
    int nq,
    int nk,
    int d,
    float scale,
    long long q_g_lo,
    long long k_g_lo,
    int causal,
    long long causal_shift,
    long long window
) {
    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;         // 0..31
    const float NEG_INF = __int_as_float((int)0xff800000);

    __shared__ float sm_buf[8];
    __shared__ int   sm_any[8];
    __shared__ float sh_m_new;
    __shared__ float sh_alpha;
    __shared__ int   sh_row_any;

    for (long long r = blockIdx.x; r < total_rows; r += (long long)gridDim.x) {
        int i = (int)(r % (long long)nq);
        long long qi = q_g_lo + (long long)i;
        float* srow = s + r * (long long)nk;

        float vals[4];
        unsigned int vmask = 0u;
        float rm = NEG_INF;
        bool local_any = false;

        #pragma unroll
        for (int k_idx = 0; k_idx < 4; ++k_idx) {
            int j = tid + k_idx * 256;
            if (j < nk) {
                long long kj = k_g_lo + (long long)j;
                bool vis = !(causal && kj > qi + causal_shift)
                        && !(window >= 0 && (kj + window < qi || kj > qi + window));
                float sv = vis ? (srow[j] * scale) : NEG_INF;
                vals[k_idx] = sv;
                if (vis) {
                    vmask |= (1u << k_idx);
                    local_any = true;
                    if (sv > rm) rm = sv;
                }
            }
        }

        // Warp max + any reduction (lockstep safe on sm_61)
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o = __shfl_xor_sync(0xffffffff, rm, off);
            if (o > rm) rm = o;
        }
        unsigned int w_ballot = __ballot_sync(0xffffffff, local_any);
        if (lane == 0) {
            sm_buf[warp] = rm;
            sm_any[warp] = (w_ballot != 0u) ? 1 : 0;
        }
        __syncthreads();

        if (warp == 0) {
            float bm = (tid < 8 && sm_any[tid]) ? sm_buf[tid] : NEG_INF;
            int bany = (tid < 8) ? sm_any[tid] : 0;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float o = __shfl_xor_sync(0xffffffff, bm, off);
                if (o > bm) bm = o;
                bany |= __shfl_xor_sync(0xffffffff, bany, off);
            }
            if (tid == 0) {
                sh_row_any = bany;
                if (bany) {
                    float m_old = m_arr[r];
                    float m_new = (m_old == NEG_INF || bm > m_old) ? bm : m_old;
                    float alpha = (m_old == NEG_INF) ? 0.0f : expf(m_old - m_new);
                    m_arr[r] = m_new;
                    sh_m_new = m_new;
                    sh_alpha = alpha;
                } else {
                    sh_m_new = NEG_INF;
                    sh_alpha = 1.0f;
                }
            }
        }
        __syncthreads();

        float l_part = 0.0f;
        if (sh_row_any) {
            float m_new = sh_m_new;
            float alpha = sh_alpha;
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                int j = tid + k_idx * 256;
                if (j < nk) {
                    float pv = (vmask & (1u << k_idx)) ? expf(vals[k_idx] - m_new) : 0.0f;
                    srow[j] = pv;
                    l_part += pv;
                }
            }
            for (int di = tid; di < d; di += 256) {
                acc[r * (long long)d + di] *= alpha;
            }
        } else {
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                int j = tid + k_idx * 256;
                if (j < nk) srow[j] = 0.0f;
            }
        }

        // Reduce l_part across block (every thread hits uniform shfl + barrier)
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            l_part += __shfl_xor_sync(0xffffffff, l_part, off);
        }
        if (lane == 0) sm_buf[warp] = l_part;
        __syncthreads();

        if (warp == 0) {
            float bs = (tid < 8) ? sm_buf[tid] : 0.0f;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                bs += __shfl_xor_sync(0xffffffff, bs, off);
            }
            if (tid == 0 && sh_row_any) {
                l_arr[r] = l_arr[r] * sh_alpha + bs;
            }
        }
        __syncthreads();
    }
}


extern "C" __global__ void k_mean_bshd_f32(
    const float* __restrict__ K,
    float* __restrict__ k_mean,
    int B, int Sk, int Hkv, int D
) {
    int total_cols = B * Hkv * D;
    __shared__ float ssum[256];
    for (int col = blockIdx.x; col < total_cols; col += gridDim.x) {
        int bh = col / D;
        int d = col - bh * D;
        int b = bh / Hkv;
        int h = bh - b * Hkv;
        const float* base = K + ((size_t)b * Sk * Hkv + h) * D + d;
        size_t stride = (size_t)Hkv * D;
        float acc = 0.0f;
        for (int s = threadIdx.x; s < Sk; s += blockDim.x) {
            acc += base[(size_t)s * stride];
        }
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            k_mean[col] = (Sk > 0) ? (ssum[0] / (float)Sk) : 0.0f;
        }
        __syncthreads();
    }
}

extern "C" __global__ void quant_bshd_to_bhsd_i8(
    const float* __restrict__ X,
    const float* __restrict__ k_mean,
    signed char* __restrict__ out_i8,
    float* __restrict__ out_scale,
    float* __restrict__ out_qbias,
    int B, int S, int H, int Hkv, int D, int S_pad,
    int subtract_mean, int compute_bias, float attn_scale
) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int total_warps = B * H * S;
    if (warp_global >= total_warps) return;
    int lane = threadIdx.x & 31;
    int s = warp_global % S;
    int bh = warp_global / S;
    int b = bh / H;
    int h = bh - b * H;
    int rep = H / Hkv;
    int hkv = h / rep;

    const float* xrow = X + (((size_t)b * S + s) * H + h) * D;
    const float* mrow = k_mean ? (k_mean + ((size_t)b * Hkv + hkv) * D) : nullptr;
    signed char* yrow = out_i8 + ((size_t)bh * S_pad + s) * D;

    float amax = 0.0f;
    float bias_part = 0.0f;
    for (int d = lane; d < D; d += 32) {
        float xv = xrow[d];
        float mv = mrow ? mrow[d] : 0.0f;
        if (compute_bias) bias_part += xv * mv;
        if (subtract_mean) xv -= mv;
        amax = fmaxf(amax, fabsf(xv));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (compute_bias) bias_part += __shfl_xor_sync(0xffffffff, bias_part, off);
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    for (int d = lane; d < D; d += 32) {
        float xv = xrow[d];
        if (subtract_mean && mrow) xv -= mrow[d];
        int q = __float2int_rn(xv * inv);
        q = max(-127, min(127, q));
        yrow[d] = (signed char)q;
    }
    if (lane == 0) {
        out_scale[(size_t)bh * S + s] = sc;
        if (compute_bias && out_qbias) {
            out_qbias[(size_t)bh * S + s] = bias_part * attn_scale;
        }
        if (s == S - 1 && S_pad > S) {
            for (int sp = S; sp < S_pad; ++sp) {
                signed char* prow = out_i8 + ((size_t)bh * S_pad + sp) * D;
                for (int d = 0; d < D; ++d) prow[d] = 0;
            }
        }
    }
}

extern "C" __global__ void quant_v_tile_bhsd_i8(
    const float* __restrict__ V,
    signed char* __restrict__ v_i8,
    float* __restrict__ v_scale,
    int B, int Sk, int Hkv, int D,
    int k0, int nk, int nk_pad
) {
    int total_vecs = B * Hkv * D;
    __shared__ float smax[256];
    for (int vec = blockIdx.x; vec < total_vecs; vec += gridDim.x) {
        int bh = vec / D;
        int d = vec - bh * D;
        int b = bh / Hkv;
        int h = bh - b * Hkv;
        const float* base = V + ((size_t)b * Sk * Hkv + h) * D + d;
        size_t stride = (size_t)Hkv * D;

        float amax = 0.0f;
        for (int j = threadIdx.x; j < nk; j += blockDim.x) {
            amax = fmaxf(amax, fabsf(base[(size_t)(k0 + j) * stride]));
        }
        smax[threadIdx.x] = amax;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + off]);
            __syncthreads();
        }
        float sc = fmaxf(smax[0] * (1.0f / 127.0f), 1e-20f);
        float inv = 1.0f / sc;
        if (threadIdx.x == 0) v_scale[vec] = sc;

        signed char* out = v_i8 + (size_t)vec * nk_pad;
        for (int j = threadIdx.x; j < nk_pad; j += blockDim.x) {
            if (j < nk) {
                float val = base[(size_t)(k0 + j) * stride];
                int q = __float2int_rn(val * inv);
                out[j] = (signed char)max(-127, min(127, q));
            } else {
                out[j] = 0;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void online_softmax_i32_update(
    const int* __restrict__ s_i32,    // [B*H, nq_pad, nk_pad]
    const float* __restrict__ q_scale,// [B*H, Sq]
    const float* __restrict__ k_scale,// [B*Hkv, Sk]
    const float* __restrict__ q_bias, // [B*H, Sq] (already multiplied by attn_scale)
    float* __restrict__ m_arr,        // [B*H, nq]
    float* __restrict__ l_arr,        // [B*H, nq]
    float* __restrict__ acc,          // [B*H, nq, d]
    float* __restrict__ p_f32_out,    // [B*H, nq, nk] when quant_p == 0
    signed char* __restrict__ p_i8_out, // [B*H, nq_pad, nk_pad] when quant_p != 0
    float* __restrict__ p_scale_out,  // [B*H, nq] when quant_p != 0
    long long total_rows,
    int H, int Hkv, int nq, int nq_pad, int nk, int nk_pad, int Sq, int Sk, int d,
    float scale,
    long long q_g_lo, long long k_g_lo, int q0, int k0,
    int causal, long long causal_shift, long long window, int quant_p
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float NEG_INF = __int_as_float((int)0xff800000);

    __shared__ float sm_buf[8];
    __shared__ int   sm_any[8];
    __shared__ float sh_m_new;
    __shared__ float sh_rm;
    __shared__ float sh_alpha;
    __shared__ int   sh_row_any;

    int rep = H / Hkv;
    for (long long r = blockIdx.x; r < total_rows; r += (long long)gridDim.x) {
        int bh = (int)(r / (long long)nq);
        int i = (int)(r - (long long)bh * nq);
        int b = bh / H;
        int h = bh - b * H;
        int hkv = h / rep;
        int bh_kv = b * Hkv + hkv;

        long long qi = q_g_lo + (long long)i;
        const int* srow = s_i32 + ((size_t)bh * nq_pad + i) * (size_t)nk_pad;
        float q_sc_eff = q_scale[(size_t)bh * Sq + q0 + i] * scale;
        float q_b = q_bias ? q_bias[(size_t)bh * Sq + q0 + i] : 0.0f;
        const float* ks_row = k_scale + (size_t)bh_kv * Sk + k0;

        float vals[4];
        unsigned int vmask = 0u;
        float rm = NEG_INF;
        bool local_any = false;

        #pragma unroll
        for (int k_idx = 0; k_idx < 4; ++k_idx) {
            int j = tid + k_idx * 256;
            if (j < nk) {
                long long kj = k_g_lo + (long long)j;
                bool vis = !(causal && kj > qi + causal_shift)
                        && !(window >= 0 && (kj + window < qi || kj > qi + window));
                float sv = vis ? ((float)srow[j] * (q_sc_eff * ks_row[j]) + q_b) : NEG_INF;
                vals[k_idx] = sv;
                if (vis) {
                    vmask |= (1u << k_idx);
                    local_any = true;
                    if (sv > rm) rm = sv;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o = __shfl_xor_sync(0xffffffff, rm, off);
            if (o > rm) rm = o;
        }
        unsigned int w_ballot = __ballot_sync(0xffffffff, local_any);
        if (lane == 0) {
            sm_buf[warp] = rm;
            sm_any[warp] = (w_ballot != 0u) ? 1 : 0;
        }
        __syncthreads();

        if (warp == 0) {
            float bm = (tid < 8 && sm_any[tid]) ? sm_buf[tid] : NEG_INF;
            int bany = (tid < 8) ? sm_any[tid] : 0;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float o = __shfl_xor_sync(0xffffffff, bm, off);
                if (o > bm) bm = o;
                bany |= __shfl_xor_sync(0xffffffff, bany, off);
            }
            if (tid == 0) {
                sh_row_any = bany;
                sh_rm = bm;
                if (bany) {
                    float m_old = m_arr[r];
                    float m_new = (m_old == NEG_INF || bm > m_old) ? bm : m_old;
                    float alpha = (m_old == NEG_INF) ? 0.0f : expf(m_old - m_new);
                    m_arr[r] = m_new;
                    sh_m_new = m_new;
                    sh_alpha = alpha;
                } else {
                    sh_m_new = NEG_INF;
                    sh_alpha = 1.0f;
                }
            }
        }
        __syncthreads();

        float l_part = 0.0f;
        if (sh_row_any) {
            float m_new = sh_m_new;
            float alpha = sh_alpha;
            float p_inv = 0.0f;
            if (quant_p) {
                float p_max = expf(sh_rm - m_new);
                float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
                p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
                if (tid == 0) p_scale_out[r] = p_sc;
            }
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                int j = tid + k_idx * 256;
                if (j < nk) {
                    float pv = (vmask & (1u << k_idx)) ? expf(vals[k_idx] - m_new) : 0.0f;
                    l_part += pv;
                    if (quant_p) {
                        int q = __float2int_rn(pv * p_inv);
                        p_i8_out[((size_t)bh * nq_pad + i) * (size_t)nk_pad + j] = (signed char)max(0, min(127, q));
                    } else {
                        p_f32_out[r * (size_t)nk + j] = pv;
                    }
                } else if (quant_p && j < nk_pad) {
                    p_i8_out[((size_t)bh * nq_pad + i) * (size_t)nk_pad + j] = 0;
                }
            }
            for (int di = tid; di < d; di += 256) {
                acc[r * (long long)d + di] *= alpha;
            }
        } else {
            if (quant_p && tid == 0) p_scale_out[r] = 0.0f;
            #pragma unroll
            for (int k_idx = 0; k_idx < 4; ++k_idx) {
                int j = tid + k_idx * 256;
                if (quant_p) {
                    if (j < nk_pad) p_i8_out[((size_t)bh * nq_pad + i) * (size_t)nk_pad + j] = 0;
                } else {
                    if (j < nk) p_f32_out[r * (size_t)nk + j] = 0.0f;
                }
            }
        }

        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            l_part += __shfl_xor_sync(0xffffffff, l_part, off);
        }
        if (lane == 0) sm_buf[warp] = l_part;
        __syncthreads();

        if (warp == 0) {
            float bs = (tid < 8) ? sm_buf[tid] : 0.0f;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                bs += __shfl_xor_sync(0xffffffff, bs, off);
            }
            if (tid == 0 && sh_row_any) {
                l_arr[r] = l_arr[r] * sh_alpha + bs;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void acc_add_i32_scaled(
    float* __restrict__ acc,          // [bh_total, nq, d]
    const int* __restrict__ c_i32,    // [bh_total, nq_pad, d]
    const float* __restrict__ p_scale,// [bh_total, nq]
    const float* __restrict__ v_scale,// [B*Hkv, d]
    int bh_total, int H, int Hkv, int nq, int nq_pad, int d
) {
    size_t total = (size_t)bh_total * nq * d;
    int rep = H / Hkv;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)blockDim.x * gridDim.x) {
        int di = (int)(idx % (size_t)d);
        size_t r = idx / (size_t)d;
        int bh = (int)(r / (size_t)nq);
        int i = (int)(r - (size_t)bh * nq);
        int b = bh / H;
        int h = bh - b * H;
        int bh_kv = b * Hkv + (h / rep);
        int cv = c_i32[((size_t)bh * nq_pad + i) * (size_t)d + di];
        acc[idx] += (float)cv * p_scale[r] * v_scale[(size_t)bh_kv * d + di];
    }
}


extern "C" __global__ void fa_k_mean_bshd(
    const float* __restrict__ K, float* __restrict__ k_mean,
    int B, int Sk, int Hkv, int D
) {
    int bh = blockIdx.x;
    if (bh >= B * Hkv) return;
    int b = bh / Hkv, h = bh - b * Hkv;
    int d = threadIdx.x;
    int ty = threadIdx.y;
    if (d >= D) return;
    const float* base = K + ((size_t)b * Sk * Hkv + h) * D + d;
    size_t stride = (size_t)Hkv * D;
    float acc = 0.0f;
    for (int s = ty; s < Sk; s += blockDim.y) acc += base[(size_t)s * stride];
    __shared__ float sm[8][128];
    sm[ty][d] = acc;
    __syncthreads();
    if (ty == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) tot += sm[r][d];
        k_mean[bh * D + d] = (Sk > 0) ? (tot / (float)Sk) : 0.0f;
    }
}

extern "C" __global__ void fa_quant_qk_bshd(
    const float* __restrict__ X, const float* __restrict__ k_mean,
    signed char* __restrict__ out_i8, float* __restrict__ out_scale, float* __restrict__ out_qbias,
    int B, int S, int H, int Hkv, int D, int S_pad,
    int subtract_mean, int compute_bias, float attn_scale
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int tot = B * H * S;
    if (wg >= tot) return;
    int lane = threadIdx.x & 31;
    int s = wg % S, bh = wg / S;
    int b = bh / H, h = bh - b * H;
    int hkv = h / (H / Hkv);

    const float* xr = X + (((size_t)b * S + s) * H + h) * D;
    const float* mr = k_mean ? (k_mean + ((size_t)b * Hkv + hkv) * D) : nullptr;
    signed char* yr = out_i8 + ((size_t)bh * S_pad + s) * D;

    float v[4];
    float amax = 0.0f;
    float bias_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        float x = xr[d];
        float mv = mr ? mr[d] : 0.0f;
        if (compute_bias) bias_part += x * mv;
        if (subtract_mean) x -= mv;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (compute_bias) bias_part += __shfl_xor_sync(0xffffffff, bias_part, off);
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int d = lane + i * 32;
        int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        yr[d] = (signed char)q;
    }
    if (lane == 0) {
        out_scale[(size_t)bh * S + s] = sc;
        if (compute_bias && out_qbias) {
            out_qbias[(size_t)bh * S + s] = bias_part * attn_scale;
        }
        if (s == S - 1 && S_pad > S) {
            for (int sp = S; sp < S_pad; ++sp) {
                signed char* pr = out_i8 + ((size_t)bh * S_pad + sp) * D;
                for (int d = 0; d < D; ++d) pr[d] = 0;
            }
        }
    }
}

extern "C" __global__ void fa_quant_v_tiles64(
    const float* __restrict__ V,
    signed char* __restrict__ v_i8,
    float* __restrict__ v_scale,
    int B, int Sk, int Hkv, int num_bc
) {
    int bh_bc = blockIdx.x;
    if (bh_bc >= B * Hkv * num_bc) return;
    int bc_idx = bh_bc % num_bc;
    int bh = bh_bc / num_bc;
    int b = bh / Hkv;
    int h = bh - b * Hkv;
    int d = threadIdx.x;
    int k0 = bc_idx * 64;

    const float* base = V + ((size_t)b * Sk * Hkv + h) * 128 + d;
    size_t stride = (size_t)Hkv * 128;

    float vals[64];
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        int kj = k0 + j;
        float vv = (kj < Sk) ? base[(size_t)kj * stride] : 0.0f;
        vals[j] = vv;
        amax = fmaxf(amax, fabsf(vv));
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    v_scale[(size_t)bh_bc * 128 + d] = sc;

    signed char* out = v_i8 + ((size_t)bh_bc * 128 + d) * 64;
    int* out_i = (int*)out;
    for (int j4 = 0; j4 < 16; ++j4) {
        int j = j4 * 4;
        int q0 = max(-127, min(127, __float2int_rn(vals[j + 0] * inv))) & 0xff;
        int q1 = max(-127, min(127, __float2int_rn(vals[j + 1] * inv))) & 0xff;
        int q2 = max(-127, min(127, __float2int_rn(vals[j + 2] * inv))) & 0xff;
        int q3 = max(-127, min(127, __float2int_rn(vals[j + 3] * inv))) & 0xff;
        out_i[j4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

__device__ __forceinline__ int fa_dp4a_s8(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ float fa_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

extern "C" __global__ void __launch_bounds__(256, 2)
flash_attn_dp4a_d128(
    const signed char* __restrict__ Q8,
    const float* __restrict__ Qs,
    const float* __restrict__ Qbias,
    const signed char* __restrict__ K8,
    const float* __restrict__ Ks,
    const signed char* __restrict__ V8,
    const float* __restrict__ Vs,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int B, int Hq, int Hkv, int Sq, int Sk, int Sq_pad, int Sk_pad, int num_bc,
    float scale_log2,
    int causal, long long causal_shift, long long window, long long q_g_lo, long long k_g_lo,
    float pv_skip_thresh_log2
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty = lane >> 4;   // 0..1
    const int tx = lane & 15;   // 0..15

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / Hq;
    const int hq = bh - b * Hq;
    const int hkv = hq / (Hq / Hkv);
    const int bh_kv = b * Hkv + hkv;
    const int q_base = q_block * 64;
    if (q_base >= Sq) return;

    __shared__ __align__(16) signed char sm_Q[64 * 144];
    __shared__ __align__(16) signed char sm_K[64 * 144];
    __shared__ __align__(16) signed char sm_V[128 * 80];
    __shared__ __align__(16) signed char sm_P[64 * 80];
    __shared__ float sm_kscale[64];
    __shared__ float sm_vscale[128];
    __shared__ float sm_pscale[64];

    const float NEG_INF = __int_as_float((int)0xff800000);

    {
        const int4* Q4 = (const int4*)(Q8 + ((size_t)bh * Sq_pad + q_base) * 128);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 3;
            int c16 = idx & 7;
            *(int4*)(sm_Q + r * 144 + c16 * 16) = (q_base + r < Sq) ? Q4[r * 8 + c16] : make_int4(0, 0, 0, 0);
        }
    }

    float q_sc[4];
    float m_run[4], l_run[4];
    float o_acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        q_sc[r] = (qr < Sq) ? (Qs[(size_t)bh * Sq + qr] * scale_log2) : 0.0f;
        m_run[r] = NEG_INF;
        l_run[r] = 0.0f;
        #pragma unroll
        for (int di = 0; di < 8; ++di) o_acc[r][di] = 0.0f;
    }
    __syncthreads();

    int q_end_row = min(q_base + 63, Sq - 1);
    long long qg_lo_b = q_g_lo + (long long)q_base;
    long long qg_hi_b = q_g_lo + (long long)q_end_row;
    long long k_min_local = 0;
    long long k_max_local = (long long)Sk - 1;
    if (window >= 0) {
        long long wlo = qg_lo_b - window - k_g_lo;
        if (wlo > k_min_local) k_min_local = wlo;
        long long whi = qg_hi_b + window - k_g_lo;
        if (whi < k_max_local) k_max_local = whi;
    }
    if (causal) {
        long long chi = qg_hi_b + causal_shift - k_g_lo;
        if (chi < k_max_local) k_max_local = chi;
    }
    int bc_lo = (k_min_local <= 0) ? 0 : (int)(k_min_local / 64);
    int bc_hi = (k_max_local < 0) ? -1 : (int)(min(k_max_local, (long long)(Sk - 1)) / 64);

    int n_bc_iter = bc_hi - bc_lo + 1;
    bool use_pv_skip = (!causal) && (window < 0) && (pv_skip_thresh_log2 > -50.0f) && (n_bc_iter > 1);
    for (int bc_step = 0; bc_step < n_bc_iter; ++bc_step) {
        int bc = use_pv_skip
            ? (bc_lo + ((bc_step + q_block) % n_bc_iter))
            : (bc_lo + bc_step);
        int k_base = bc * 64;
        {
            const int4* K4 = (const int4*)(K8 + ((size_t)bh_kv * Sk_pad + k_base) * 128);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int r = idx >> 3;
                int c16 = idx & 7;
                *(int4*)(sm_K + r * 144 + c16 * 16) = (k_base + r < Sk) ? K4[r * 8 + c16] : make_int4(0, 0, 0, 0);
            }
            if (!use_pv_skip) {
                const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 128 * 64);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    int vd = idx >> 2;
                    int vk16 = idx & 3;
                    *(int4*)(sm_V + vd * 80 + vk16 * 16) = V4[idx];
                }
                if (tid < 128) sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 128 + tid];
            }
            if (tid < 64) sm_kscale[tid] = (k_base + tid < Sk) ? Ks[(size_t)bh_kv * Sk + k_base + tid] : 0.0f;
        }
        __syncthreads();

        int s_acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_acc[r][c] = 0;
        }
        #pragma unroll 8
        for (int k16 = 0; k16 < 8; ++k16) {
            int4 qv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                qv[r] = *(const int4*)(sm_Q + (warp * 8 + ty + r * 2) * 144 + k16 * 16);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int kc = tx + c * 16;
                int4 kv = *(const int4*)(sm_K + kc * 144 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[r][c] = fa_dp4a_s8(qv[r].x, kv.x, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].y, kv.y, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].z, kv.z, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].w, kv.w, s_acc[r][c]);
                }
            }
        }

        float alphas[4];
        const bool fast_full = (!causal) && (window < 0) && (q_base + 63 < Sq) && (k_base + 63 < Sk);
        if (fast_full) {
            if (use_pv_skip) {
                int local_keep = 0;
                float rms[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float sc_r = q_sc[r];
                    float rm = NEG_INF;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float val = (float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16];
                        rm = fmaxf(rm, val);
                    }
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 8));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 4));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
                    rms[r] = rm;
                    if (m_run[r] == NEG_INF || (rm - m_run[r]) >= pv_skip_thresh_log2) local_keep = 1;
                }
                if (__syncthreads_or(local_keep) == 0) {
                    continue;
                }
                // Lazy V load only for kept tiles!
                const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 128 * 64);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    *(int4*)(sm_V + (idx >> 2) * 80 + (idx & 3) * 16) = V4[idx];
                }
                if (tid < 128) sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 128 + tid];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int sm_row = warp * 8 + ty + r * 2;
                    float rm = rms[r];
                    float m_old = m_run[r];
                    float m_new = fmaxf(m_old, rm);
                    float alpha = (m_old == NEG_INF) ? 0.0f : fa_ex2_approx(m_old - m_new);
                    alphas[r] = alpha;
                    m_run[r] = m_new;
                    float p_max = fa_ex2_approx(rm - m_new);
                    float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
                    float p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
                    if (tx == 0) sm_pscale[sm_row] = p_sc;
                    float sc_r = q_sc[r];
                    float lp = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float sv_c = (float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16];
                        float pv = fa_ex2_approx(sv_c - m_new);
                        lp += pv;
                        sm_P[sm_row * 80 + tx + c * 16] = (signed char)max(0, min(127, __float2int_rn(pv * p_inv)));
                    }
                    lp += __shfl_xor_sync(0xffffffff, lp, 8);
                    lp += __shfl_xor_sync(0xffffffff, lp, 4);
                    lp += __shfl_xor_sync(0xffffffff, lp, 2);
                    lp += __shfl_xor_sync(0xffffffff, lp, 1);
                    l_run[r] = l_run[r] * alpha + lp;
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int sm_row = warp * 8 + ty + r * 2;
                    float sc_r = q_sc[r];
                    float sv[4];
                    float rm = NEG_INF;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float val = (float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16];
                        sv[c] = val;
                        rm = fmaxf(rm, val);
                    }
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 8));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 4));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
                    rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
                    float m_old = m_run[r];
                    float m_new = fmaxf(m_old, rm);
                    float alpha = (m_old == NEG_INF) ? 0.0f : fa_ex2_approx(m_old - m_new);
                    alphas[r] = alpha;
                    m_run[r] = m_new;
                    float p_max = fa_ex2_approx(rm - m_new);
                    float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
                    float p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
                    if (tx == 0) sm_pscale[sm_row] = p_sc;
                    float lp = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float pv = fa_ex2_approx(sv[c] - m_new);
                        lp += pv;
                        sm_P[sm_row * 80 + tx + c * 16] = (signed char)max(0, min(127, __float2int_rn(pv * p_inv)));
                    }
                    lp += __shfl_xor_sync(0xffffffff, lp, 8);
                    lp += __shfl_xor_sync(0xffffffff, lp, 4);
                    lp += __shfl_xor_sync(0xffffffff, lp, 2);
                    lp += __shfl_xor_sync(0xffffffff, lp, 1);
                    l_run[r] = l_run[r] * alpha + lp;
                }
            }
        } else {
            if (use_pv_skip) {
                const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 128 * 64);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int idx = tid + p * 256;
                    *(int4*)(sm_V + (idx >> 2) * 80 + (idx & 3) * 16) = V4[idx];
                }
                if (tid < 128) sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 128 + tid];
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int sm_row = warp * 8 + ty + r * 2;
                int qr = q_base + sm_row;
                float sc_r = q_sc[r];
                float sv[4];
                float rm = NEG_INF;
                unsigned int vmask = 0u;
                bool local_any = false;
                long long qi = q_g_lo + (long long)qr;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc = k_base + tx + c * 16;
                    long long kj = k_g_lo + (long long)kc;
                    bool vis = (qr < Sq) && (kc < Sk)
                        && !(causal && kj > qi + causal_shift)
                        && !(window >= 0 && (kj + window < qi || kj > qi + window));
                    float val = vis ? ((float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16]) : NEG_INF;
                    sv[c] = val;
                    if (vis) {
                        vmask |= (1u << c);
                        local_any = true;
                        if (val > rm) rm = val;
                    }
                }
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 8));
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 4));
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
                rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
                unsigned int any_i = local_any ? 1u : 0u;
                any_i |= __shfl_xor_sync(0xffffffff, any_i, 8);
                any_i |= __shfl_xor_sync(0xffffffff, any_i, 4);
                any_i |= __shfl_xor_sync(0xffffffff, any_i, 2);
                any_i |= __shfl_xor_sync(0xffffffff, any_i, 1);
                bool had_tile = (any_i != 0u);
                float m_old = m_run[r];
                float m_new = had_tile ? ((m_old == NEG_INF || rm > m_old) ? rm : m_old) : m_old;
                float alpha = (!had_tile || m_old == NEG_INF) ? (had_tile ? 0.0f : 1.0f) : fa_ex2_approx(m_old - m_new);
                alphas[r] = alpha;
                m_run[r] = m_new;
                float p_max = had_tile ? fa_ex2_approx(rm - m_new) : 0.0f;
                float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
                float p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
                if (tx == 0) sm_pscale[sm_row] = had_tile ? p_sc : 0.0f;
                float lp = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc_local = tx + c * 16;
                    float pv = (vmask & (1u << c)) ? fa_ex2_approx(sv[c] - m_new) : 0.0f;
                    lp += pv;
                    int q = max(0, min(127, __float2int_rn(pv * p_inv)));
                    sm_P[sm_row * 80 + kc_local] = (signed char)q;
                }
                lp += __shfl_xor_sync(0xffffffff, lp, 8);
                lp += __shfl_xor_sync(0xffffffff, lp, 4);
                lp += __shfl_xor_sync(0xffffffff, lp, 2);
                lp += __shfl_xor_sync(0xffffffff, lp, 1);
                l_run[r] = l_run[r] * alpha + lp;
            }
        }
        __syncthreads();

        int pv_acc[4][8];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int di = 0; di < 8; ++di) pv_acc[r][di] = 0;
        }
        #pragma unroll 4
        for (int k16 = 0; k16 < 4; ++k16) {
            int4 pv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                pv[r] = *(const int4*)(sm_P + (warp * 8 + ty + r * 2) * 80 + k16 * 16);
            }
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d_idx = tx + di * 16;
                int4 vv = *(const int4*)(sm_V + d_idx * 80 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].x, vv.x, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].y, vv.y, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].z, vv.z, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].w, vv.w, pv_acc[r][di]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm_row = warp * 8 + ty + r * 2;
            float psc = sm_pscale[sm_row];
            float al = alphas[r];
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                int d_idx = tx + di * 16;
                o_acc[r][di] = o_acc[r][di] * al + (float)pv_acc[r][di] * (psc * sm_vscale[d_idx]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        if (qr < Sq) {
            float inv_l = (l_run[r] > 1e-38f) ? (1.0f / l_run[r]) : 0.0f;
            float* orow = O + (((size_t)b * Sq + qr) * Hq + hq) * 128;
            #pragma unroll
            for (int di = 0; di < 8; ++di) orow[tx + di * 16] = o_acc[r][di] * inv_l;
            if (LSE && tx == 0) {
                float qb = Qbias ? Qbias[(size_t)bh * Sq + qr] : 0.0f;
                LSE[(size_t)bh * Sq + qr] = (l_run[r] > 1e-38f)
                    ? (m_run[r] * 0.69314718056f + logf(l_run[r]) + qb)
                    : NEG_INF;
            }
        }
    }
}



extern "C" __global__ void nan_to_num_k(const void* __restrict__ in, void* __restrict__ out, int kind, unsigned long long n, float maxv) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = ldf(in, kind, i);
    if (!(v == v)) v = 0.0f;
    else if (v > maxv) v = maxv;
    else if (v < -maxv) v = -maxv;
    stf(out, kind, i, v);
}

extern "C" __global__ void fa_quant_qk_bshd_d64(
    const float* __restrict__ X, const float* __restrict__ k_mean,
    signed char* __restrict__ out_i8, float* __restrict__ out_scale, float* __restrict__ out_qbias,
    int B, int S, int H, int Hkv, int S_pad,
    int subtract_mean, int compute_bias, float attn_scale
) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int tot = B * H * S;
    if (wg >= tot) return;
    int lane = threadIdx.x & 31;
    int s = wg % S, bh = wg / S;
    int b = bh / H, h = bh - b * H;
    int hkv = h / (H / Hkv);

    const float* xr = X + (((size_t)b * S + s) * H + h) * 64;
    const float* mr = k_mean ? (k_mean + ((size_t)b * Hkv + hkv) * 64) : nullptr;
    signed char* yr = out_i8 + ((size_t)bh * S_pad + s) * 64;

    float v[2];
    float amax = 0.0f;
    float bias_part = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int d = lane + i * 32;
        float x = xr[d];
        float mv = mr ? mr[d] : 0.0f;
        if (compute_bias) bias_part += x * mv;
        if (subtract_mean) x -= mv;
        v[i] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
        if (compute_bias) bias_part += __shfl_xor_sync(0xffffffff, bias_part, off);
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int d = lane + i * 32;
        int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        yr[d] = (signed char)q;
    }
    if (lane == 0) {
        out_scale[(size_t)bh * S + s] = sc;
        if (compute_bias && out_qbias) {
            out_qbias[(size_t)bh * S + s] = bias_part * attn_scale;
        }
        if (s == S - 1 && S_pad > S) {
            for (int sp = S; sp < S_pad; ++sp) {
                signed char* pr = out_i8 + ((size_t)bh * S_pad + sp) * 64;
                for (int d = 0; d < 64; ++d) pr[d] = 0;
            }
        }
    }
}

extern "C" __global__ void fa_quant_v_tiles64_d64(
    const float* __restrict__ V,
    signed char* __restrict__ v_i8,
    float* __restrict__ v_scale,
    int B, int Sk, int Hkv, int num_bc
) {
    int bh_bc = blockIdx.x;
    if (bh_bc >= B * Hkv * num_bc) return;
    int bc_idx = bh_bc % num_bc;
    int bh = bh_bc / num_bc;
    int b = bh / Hkv;
    int h = bh - b * Hkv;
    int d = threadIdx.x;
    int k0 = bc_idx * 64;

    const float* base = V + ((size_t)b * Sk * Hkv + h) * 64 + d;
    size_t stride = (size_t)Hkv * 64;

    float vals[64];
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        int kj = k0 + j;
        float vv = (kj < Sk) ? base[(size_t)kj * stride] : 0.0f;
        vals[j] = vv;
        amax = fmaxf(amax, fabsf(vv));
    }
    float sc = fmaxf(amax * (1.0f / 127.0f), 1e-20f);
    float inv = 1.0f / sc;
    v_scale[(size_t)bh_bc * 64 + d] = sc;

    signed char* out = v_i8 + ((size_t)bh_bc * 64 + d) * 64;
    int* out_i = (int*)out;
    for (int j4 = 0; j4 < 16; ++j4) {
        int j = j4 * 4;
        int q0 = max(-127, min(127, __float2int_rn(vals[j + 0] * inv))) & 0xff;
        int q1 = max(-127, min(127, __float2int_rn(vals[j + 1] * inv))) & 0xff;
        int q2 = max(-127, min(127, __float2int_rn(vals[j + 2] * inv))) & 0xff;
        int q3 = max(-127, min(127, __float2int_rn(vals[j + 3] * inv))) & 0xff;
        out_i[j4] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3)
flash_attn_dp4a_d64(
    const signed char* __restrict__ Q8,
    const float* __restrict__ Qs,
    const float* __restrict__ Qbias,
    const signed char* __restrict__ K8,
    const float* __restrict__ Ks,
    const signed char* __restrict__ V8,
    const float* __restrict__ Vs,
    float* __restrict__ O,
    float* __restrict__ LSE,
    int B, int Hq, int Hkv, int Sq, int Sk, int Sq_pad, int Sk_pad, int num_bc,
    float scale_log2,
    int causal, long long causal_shift, long long window, long long q_g_lo, long long k_g_lo
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty = lane >> 4;
    const int tx = lane & 15;

    const int q_block = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / Hq;
    const int hq = bh - b * Hq;
    const int hkv = hq / (Hq / Hkv);
    const int bh_kv = b * Hkv + hkv;
    const int q_base = q_block * 64;
    if (q_base >= Sq) return;

    __shared__ __align__(16) signed char sm_Q[64 * 80];
    __shared__ __align__(16) signed char sm_K[64 * 80];
    __shared__ __align__(16) signed char sm_V[64 * 80];
    __shared__ __align__(16) signed char sm_P[64 * 80];
    __shared__ float sm_kscale[64];
    __shared__ float sm_vscale[64];
    __shared__ float sm_pscale[64];

    const float NEG_INF = __int_as_float((int)0xff800000);

    {
        const int4* Q4 = (const int4*)(Q8 + ((size_t)bh * Sq_pad + q_base) * 64);
        int r = tid >> 2;
        int c16 = tid & 3;
        *(int4*)(sm_Q + r * 80 + c16 * 16) = (q_base + r < Sq) ? Q4[r * 4 + c16] : make_int4(0, 0, 0, 0);
    }

    float q_sc[4];
    float m_run[4], l_run[4];
    float o_acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        q_sc[r] = (qr < Sq) ? (Qs[(size_t)bh * Sq + qr] * scale_log2) : 0.0f;
        m_run[r] = NEG_INF;
        l_run[r] = 0.0f;
        #pragma unroll
        for (int di = 0; di < 4; ++di) o_acc[r][di] = 0.0f;
    }
    __syncthreads();

    int q_end_row = min(q_base + 63, Sq - 1);
    long long qg_lo_b = q_g_lo + (long long)q_base;
    long long qg_hi_b = q_g_lo + (long long)q_end_row;
    long long k_min_local = 0;
    long long k_max_local = (long long)Sk - 1;
    if (window >= 0) {
        long long wlo = qg_lo_b - window - k_g_lo;
        if (wlo > k_min_local) k_min_local = wlo;
        long long whi = qg_hi_b + window - k_g_lo;
        if (whi < k_max_local) k_max_local = whi;
    }
    if (causal) {
        long long chi = qg_hi_b + causal_shift - k_g_lo;
        if (chi < k_max_local) k_max_local = chi;
    }
    int bc_lo = (k_min_local <= 0) ? 0 : (int)(k_min_local / 64);
    int bc_hi = (k_max_local < 0) ? -1 : (int)(min(k_max_local, (long long)(Sk - 1)) / 64);

    for (int bc = bc_lo; bc <= bc_hi; ++bc) {
        int k_base = bc * 64;
        {
            const int4* K4 = (const int4*)(K8 + ((size_t)bh_kv * Sk_pad + k_base) * 64);
            const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 64 * 64);
            int r = tid >> 2;
            int c16 = tid & 3;
            *(int4*)(sm_K + r * 80 + c16 * 16) = (k_base + r < Sk) ? K4[r * 4 + c16] : make_int4(0, 0, 0, 0);
            *(int4*)(sm_V + r * 80 + c16 * 16) = V4[tid];
            if (tid < 64) {
                sm_kscale[tid] = (k_base + tid < Sk) ? Ks[(size_t)bh_kv * Sk + k_base + tid] : 0.0f;
                sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 64 + tid];
            }
        }
        __syncthreads();

        int s_acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) s_acc[r][c] = 0;
        }
        #pragma unroll 4
        for (int k16 = 0; k16 < 4; ++k16) {
            int4 qv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                qv[r] = *(const int4*)(sm_Q + (warp * 8 + ty + r * 2) * 80 + k16 * 16);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int kc = tx + c * 16;
                int4 kv = *(const int4*)(sm_K + kc * 80 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    s_acc[r][c] = fa_dp4a_s8(qv[r].x, kv.x, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].y, kv.y, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].z, kv.z, s_acc[r][c]);
                    s_acc[r][c] = fa_dp4a_s8(qv[r].w, kv.w, s_acc[r][c]);
                }
            }
        }

        float alphas[4];
        const bool fast_unmasked = (!causal) && (window < 0) && (k_base + 63 < Sk);
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm_row = warp * 8 + ty + r * 2;
            int qr = q_base + sm_row;
            float sc_r = q_sc[r];
            float sv[4];
            float rm = NEG_INF;
            unsigned int vmask = 0u;
            bool local_any = false;
            if (fast_unmasked) {
                bool qv_ok = (qr < Sq);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float val = qv_ok ? ((float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16]) : NEG_INF;
                    sv[c] = val;
                    if (qv_ok) {
                        vmask |= (1u << c);
                        local_any = true;
                        if (val > rm) rm = val;
                    }
                }
            } else {
                long long qi = q_g_lo + (long long)qr;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int kc = k_base + tx + c * 16;
                    long long kj = k_g_lo + (long long)kc;
                    bool vis = (qr < Sq) && (kc < Sk)
                        && !(causal && kj > qi + causal_shift)
                        && !(window >= 0 && (kj + window < qi || kj > qi + window));
                    float val = vis ? ((float)s_acc[r][c] * sc_r * sm_kscale[tx + c * 16]) : NEG_INF;
                    sv[c] = val;
                    if (vis) {
                        vmask |= (1u << c);
                        local_any = true;
                        if (val > rm) rm = val;
                    }
                }
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 8));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 4));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 2));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffff, rm, 1));
            unsigned int any_i = local_any ? 1u : 0u;
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 8);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 4);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 2);
            any_i |= __shfl_xor_sync(0xffffffff, any_i, 1);
            bool had_tile = (any_i != 0u);

            float m_old = m_run[r];
            float m_new = had_tile ? ((m_old == NEG_INF || rm > m_old) ? rm : m_old) : m_old;
            float alpha = (!had_tile || m_old == NEG_INF) ? (had_tile ? 0.0f : 1.0f) : fa_ex2_approx(m_old - m_new);
            alphas[r] = alpha;
            m_run[r] = m_new;

            float p_max = had_tile ? fa_ex2_approx(rm - m_new) : 0.0f;
            float p_sc = fmaxf(p_max * (1.0f / 127.0f), 1e-30f);
            float p_inv = (p_max > 0.0f) ? (127.0f / p_max) : 0.0f;
            if (tx == 0) sm_pscale[sm_row] = had_tile ? p_sc : 0.0f;

            float lp = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int kc_local = tx + c * 16;
                float pv = (vmask & (1u << c)) ? fa_ex2_approx(sv[c] - m_new) : 0.0f;
                lp += pv;
                int q = max(0, min(127, __float2int_rn(pv * p_inv)));
                sm_P[sm_row * 80 + kc_local] = (signed char)q;
            }
            lp += __shfl_xor_sync(0xffffffff, lp, 8);
            lp += __shfl_xor_sync(0xffffffff, lp, 4);
            lp += __shfl_xor_sync(0xffffffff, lp, 2);
            lp += __shfl_xor_sync(0xffffffff, lp, 1);
            l_run[r] = l_run[r] * alpha + lp;
        }
        __syncthreads();

        int pv_acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int di = 0; di < 4; ++di) pv_acc[r][di] = 0;
        }
        #pragma unroll 4
        for (int k16 = 0; k16 < 4; ++k16) {
            int4 pv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                pv[r] = *(const int4*)(sm_P + (warp * 8 + ty + r * 2) * 80 + k16 * 16);
            }
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                int d_idx = tx + di * 16;
                int4 vv = *(const int4*)(sm_V + d_idx * 80 + k16 * 16);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].x, vv.x, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].y, vv.y, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].z, vv.z, pv_acc[r][di]);
                    pv_acc[r][di] = fa_dp4a_s8(pv[r].w, vv.w, pv_acc[r][di]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int sm_row = warp * 8 + ty + r * 2;
            float psc = sm_pscale[sm_row];
            float al = alphas[r];
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                int d_idx = tx + di * 16;
                o_acc[r][di] = o_acc[r][di] * al + (float)pv_acc[r][di] * (psc * sm_vscale[d_idx]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base + warp * 8 + ty + r * 2;
        if (qr < Sq) {
            float inv_l = (l_run[r] > 1e-38f) ? (1.0f / l_run[r]) : 0.0f;
            float* orow = O + (((size_t)b * Sq + qr) * Hq + hq) * 64;
            #pragma unroll
            for (int di = 0; di < 4; ++di) orow[tx + di * 16] = o_acc[r][di] * inv_l;
            if (LSE && tx == 0) {
                float qb = Qbias ? Qbias[(size_t)bh * Sq + qr] : 0.0f;
                LSE[(size_t)bh * Sq + qr] = (l_run[r] > 1e-38f)
                    ? (m_run[r] * 0.69314718056f + logf(l_run[r]) + qb)
                    : NEG_INF;
            }
        }
    }
}

// ==================== Zero-Spill DP4A Q4_K / Q6_K GEMM (sm_61+) ====================
__device__ __forceinline__ int mmq_dp4a_s8(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ int mmq_dp4a_u8s8(u32 a, int b, int c) {
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

__device__ __forceinline__ u32 mmq_load_u32_u2(const u8* p) {
    const u16* p16 = (const u16*)p;
    return (u32)p16[0] | ((u32)p16[1] << 16);
}

__device__ __forceinline__ int mmq_u6_to_s8x4(u32 u) {
    return (int)(((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

extern "C" __global__ void quantize_q8_1_any(
    const void* __restrict__ X,
    int x_kind,
    int* __restrict__ Xq,
    float2* __restrict__ Xds,
    int total_blocks
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int bidx = (blockIdx.x << 3) + warp;
    if (bidx >= total_blocks) return;

    __shared__ signed char sm_q[8][32];
    float v = ldf(X, x_kind, (size_t)bidx * 32 + lane);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));

    float d = amax * (1.0f / 127.0f);
    float inv = (d > 1e-30f) ? (1.0f / d) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    sm_q[warp][lane] = (signed char)q;

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        sum_q += __shfl_xor_sync(0xffffffff, sum_q, off);
    __syncwarp();

    if (lane < 8) {
        Xq[(size_t)bidx * 8 + lane] = ((const int*)sm_q[warp])[lane];
    }
    if (lane == 0) {
        Xds[bidx] = make_float2(d, d * (float)sum_q);
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
gemm_q4_k_dp4a_bn64(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, void* __restrict__ Y, int y_kind,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    __shared__ __align__(16) int sm_X[64][12];
    __shared__ __align__(16) int sm_W[64][12];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Xs[64];
    __shared__ float sm_Wd[64];
    __shared__ float sm_Wm[64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const block_q4_K* W = (const block_q4_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 2;
    const int wc4 = tid & 3;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q4_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;
        float dmin = blk ? h2f(blk->dmin) : 0.0f;

        for (int j = 0; j < 8; ++j) {
            int k_sub = sb * 8 + j;
            if (tid < 128) {
                int xr = tid >> 1;
                int xc4 = tid & 1;
                int gm = m0 + xr;
                *(int4*)(&sm_X[xr][xc4 * 4]) = (gm < M)
                    ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                    : make_int4(0, 0, 0, 0);
            } else if (tid < 192) {
                int xr = tid - 128;
                int gm = m0 + xr;
                float2 ds = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub] : make_float2(0.0f, 0.0f);
                sm_Xd[xr] = ds.x;
                sm_Xs[xr] = ds.y;
            }
            if (blk) {
                int il = j >> 1;
                int high = j & 1;
                const u32* q32 = (const u32*)(blk->qs + 32 * il + wc4 * 8);
                u32 v0 = q32[0], v1 = q32[1];
                sm_W[wr][wc4 * 2 + 0] = (int)(high ? ((v0 >> 4) & 0x0F0F0F0Fu) : (v0 & 0x0F0F0F0Fu));
                sm_W[wr][wc4 * 2 + 1] = (int)(high ? ((v1 >> 4) & 0x0F0F0F0Fu) : (v1 & 0x0F0F0F0Fu));
                if (wc4 == 0) {
                    u8 sc, m;
                    get_scale_min_k4(j, blk->scales, sc, m);
                    sm_Wd[wr] = dall * (float)sc;
                    sm_Wm[wr] = dmin * (float)m;
                }
            } else {
                sm_W[wr][wc4 * 2 + 0] = 0;
                sm_W[wr][wc4 * 2 + 1] = 0;
                if (wc4 == 0) { sm_Wd[wr] = 0.0f; sm_Wm[wr] = 0.0f; }
            }
            __syncthreads();

            int dot[4][4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) dot[r][c] = 0;

            #pragma unroll
            for (int k4 = 0; k4 < 2; ++k4) {
                int4 xv[4], wv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) xv[r] = *(const int4*)(&sm_X[ty + r * 16][k4 * 4]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) wv[c] = *(const int4*)(&sm_W[tx + c * 16][k4 * 4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dot[r][c] = mmq_dp4a_s8(wv[c].x, xv[r].x, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].y, xv[r].y, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].z, xv[r].z, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].w, xv[r].w, dot[r][c]);
                    }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float xd = sm_Xd[ty + r * 16];
                float xs = sm_Xs[ty + r * 16];
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    acc[r][c] += xd * sm_Wd[tx + c * 16] * (float)dot[r][c] - sm_Wm[tx + c * 16] * xs;
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) stf(Y, y_kind, (size_t)gm * N + gn, acc[r][c]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q4_k_dp4a_bn128(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, void* __restrict__ Y, int y_kind,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    __shared__ int   sm_X[2][8][64 + 4];
    __shared__ u32   sm_W[2][8][128 + 4];
    __shared__ float sm_Xd[2][64], sm_Xs[2][64];
    __shared__ float sm_Wd[2][128], sm_Wm[2][128];

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const block_q4_K* W = (const block_q4_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 1;
    const int wc2 = tid & 1;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q4_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;
        float dmin = blk ? h2f(blk->dmin) : 0.0f;

        for (int il = 0; il < 4; ++il) {
            uint4 q16 = blk ? *(const uint4*)(blk->qs + 32 * il + wc2 * 16) : make_uint4(0, 0, 0, 0);
            for (int h = 0; h < 2; ++h) {
                int j = il * 2 + h;
                int buf = j & 1;
                int k_sub = sb * 8 + j;

                if (tid < 128) {
                    int xr = tid >> 1;
                    int xc4 = tid & 1;
                    int gm = m0 + xr;
                    int4 xv = (gm < M)
                        ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                        : make_int4(0, 0, 0, 0);
                    sm_X[buf][xc4 * 4 + 0][xr] = xv.x;
                    sm_X[buf][xc4 * 4 + 1][xr] = xv.y;
                    sm_X[buf][xc4 * 4 + 2][xr] = xv.z;
                    sm_X[buf][xc4 * 4 + 3][xr] = xv.w;
                } else if (tid < 192) {
                    int xr = tid - 128;
                    int gm = m0 + xr;
                    float2 ds = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub] : make_float2(0.0f, 0.0f);
                    sm_Xd[buf][xr] = ds.x;
                    sm_Xs[buf][xr] = ds.y;
                }

                u32 mask = h ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
                sm_W[buf][wc2 * 4 + 0][wr] = q16.x & mask;
                sm_W[buf][wc2 * 4 + 1][wr] = q16.y & mask;
                sm_W[buf][wc2 * 4 + 2][wr] = q16.z & mask;
                sm_W[buf][wc2 * 4 + 3][wr] = q16.w & mask;

                if (wc2 == 0) {
                    if (blk) {
                        u8 sc, m;
                        get_scale_min_k4(j, blk->scales, sc, m);
                        sm_Wd[buf][wr] = dall * (float)sc * (h ? 0.0625f : 1.0f);
                        sm_Wm[buf][wr] = dmin * (float)m;
                    } else {
                        sm_Wd[buf][wr] = 0.0f;
                        sm_Wm[buf][wr] = 0.0f;
                    }
                }
                __syncthreads();

                int dot[4][8];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) dot[r][c] = 0x4B400000;

                #pragma unroll
                for (int kk = 0; kk < 8; ++kk) {
                    int xv[4];
                    u32 wv[8];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) xv[r] = sm_X[buf][kk][ty + r * 16];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) wv[c] = sm_W[buf][kk][tx + c * 16];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                            dot[r][c] = mmq_dp4a_u8s8(wv[c], xv[r], dot[r][c]);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float xd = sm_Xd[buf][ty + r * 16];
                    float xs = sm_Xs[buf][ty + r * 16];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        float df = __fsub_rn(__int_as_float(dot[r][c]), 12582912.0f);
                        acc[r][c] = fmaf(xd * sm_Wd[buf][tx + c * 16], df, fmaf(-sm_Wm[buf][tx + c * 16], xs, acc[r][c]));
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) stf(Y, y_kind, (size_t)gm * N + gn, acc[r][c]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 4)
gemm_q6_k_dp4a_bn64(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, void* __restrict__ Y, int y_kind,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;

    __shared__ __align__(16) int sm_X[64][12];
    __shared__ __align__(16) int sm_W[64][12];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Wd0[64];
    __shared__ float sm_Wd1[64];

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    const block_q6_K* W = (const block_q6_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 2;
    const int wc4 = tid & 3;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q6_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dall = blk ? h2f(blk->d) : 0.0f;

        for (int j = 0; j < 8; ++j) {
            int k_sub = sb * 8 + j;
            if (tid < 128) {
                int xr = tid >> 1;
                int xc4 = tid & 1;
                int gm = m0 + xr;
                *(int4*)(&sm_X[xr][xc4 * 4]) = (gm < M)
                    ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + xc4 * 4)
                    : make_int4(0, 0, 0, 0);
            } else if (tid < 192) {
                int xr = tid - 128;
                int gm = m0 + xr;
                sm_Xd[xr] = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub].x : 0.0f;
            }

            if (blk) {
                int ip = j >> 2;
                int s4 = j & 3;
                const u8* ql = blk->ql + 64 * ip + ((s4 & 1) ? 32 : 0) + wc4 * 8;
                const u8* qh = blk->qh + 32 * ip + wc4 * 8;
                int qh_shift = s4 * 2;
                int ql_high = (s4 >= 2);
                int p0 = 0, p1 = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    u8 l0 = ql[l], h0 = qh[l];
                    int w0 = ((ql_high ? (l0 >> 4) : (l0 & 0xF)) | (((h0 >> qh_shift) & 3) << 4)) - 32;
                    p0 |= (w0 & 0xFF) << (l * 8);
                    u8 l1 = ql[4 + l], h1 = qh[4 + l];
                    int w1 = ((ql_high ? (l1 >> 4) : (l1 & 0xF)) | (((h1 >> qh_shift) & 3) << 4)) - 32;
                    p1 |= (w1 & 0xFF) << (l * 8);
                }
                sm_W[wr][wc4 * 2 + 0] = p0;
                sm_W[wr][wc4 * 2 + 1] = p1;
                if (wc4 == 0) {
                    const signed char* sc = blk->scales + 8 * ip + 2 * s4;
                    sm_Wd0[wr] = dall * (float)sc[0];
                    sm_Wd1[wr] = dall * (float)sc[1];
                }
            } else {
                sm_W[wr][wc4 * 2 + 0] = 0;
                sm_W[wr][wc4 * 2 + 1] = 0;
                if (wc4 == 0) { sm_Wd0[wr] = 0.0f; sm_Wd1[wr] = 0.0f; }
            }
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int dot[4][4];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) dot[r][c] = 0;
                int4 xv[4], wv[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) xv[r] = *(const int4*)(&sm_X[ty + r * 16][sub * 4]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) wv[c] = *(const int4*)(&sm_W[tx + c * 16][sub * 4]);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        dot[r][c] = mmq_dp4a_s8(wv[c].x, xv[r].x, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].y, xv[r].y, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].z, xv[r].z, dot[r][c]);
                        dot[r][c] = mmq_dp4a_s8(wv[c].w, xv[r].w, dot[r][c]);
                    }
                const float* wd = sub ? sm_Wd1 : sm_Wd0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float xd = sm_Xd[ty + r * 16];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c)
                        acc[r][c] += xd * wd[tx + c * 16] * (float)dot[r][c];
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) stf(Y, y_kind, (size_t)gm * N + gn, acc[r][c]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
gemm_q6_k_dp4a_bn128(
    const int* __restrict__ Xq, const float2* __restrict__ Xds,
    const void* __restrict__ W_raw, void* __restrict__ Y, int y_kind,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 128;

    __shared__ int   sm_X[2][4][64 + 4];
    __shared__ int   sm_W[2][4][128 + 4];
    __shared__ float sm_Xd[64];
    __shared__ float sm_Wd[2][128];

    float acc[4][8];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;

    const block_q6_K* W = (const block_q6_K*)W_raw;
    const int num_sb = K / 256;
    const int num_b32 = K / 32;
    const int num_i32 = K / 4;
    const int wr = tid >> 1;
    const int wc2 = tid & 1;
    const int gn_load = n0 + wr;

    for (int sb = 0; sb < num_sb; ++sb) {
        const block_q6_K* blk = (gn_load < N) ? (W + (size_t)gn_load * num_sb + sb) : nullptr;
        float dw = blk ? h2f(blk->d) : 0.0f;

        for (int ih = 0; ih < 2; ++ih) {
            u32 ql0[4] = {0, 0, 0, 0}, ql1[4] = {0, 0, 0, 0}, qh[4] = {0, 0, 0, 0};
            if (blk) {
                const u8* p_ql0 = blk->ql + 64 * ih + 16 * wc2;
                const u8* p_ql1 = p_ql0 + 32;
                const u8* p_qh  = blk->qh + 32 * ih + 16 * wc2;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    ql0[g] = mmq_load_u32_u2(p_ql0 + 4 * g);
                    ql1[g] = mmq_load_u32_u2(p_ql1 + 4 * g);
                    qh[g]  = mmq_load_u32_u2(p_qh  + 4 * g);
                }
            }
            for (int qidx = 0; qidx < 4; ++qidx) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    u32 u = 0;
                    if      (qidx == 0) u = (ql0[g] & 0x0F0F0F0Fu) | ((qh[g] & 0x03030303u) << 4);
                    else if (qidx == 1) u = (ql1[g] & 0x0F0F0F0Fu) | ((qh[g] & 0x0C0C0C0Cu) << 2);
                    else if (qidx == 2) u = ((ql0[g] >> 4) & 0x0F0F0F0Fu) | (qh[g] & 0x30303030u);
                    else                u = ((ql1[g] >> 4) & 0x0F0F0F0Fu) | ((qh[g] & 0xC0C0C0C0u) >> 2);
                    sm_W[wc2][g][wr] = mmq_u6_to_s8x4(u);
                }
                sm_Wd[wc2][wr] = blk ? (dw * (float)blk->scales[8 * ih + 2 * qidx + wc2]) : 0.0f;

                int k_sub = sb * 8 + ih * 4 + qidx;
                if (tid < 64) {
                    int gm = m0 + tid;
                    int4 xv = (gm < M) ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + 0) : make_int4(0, 0, 0, 0);
                    sm_X[0][0][tid] = xv.x; sm_X[0][1][tid] = xv.y; sm_X[0][2][tid] = xv.z; sm_X[0][3][tid] = xv.w;
                    sm_Xd[tid] = (gm < M) ? Xds[(size_t)gm * num_b32 + k_sub].x : 0.0f;
                } else if (tid < 128) {
                    int r2 = tid - 64;
                    int gm = m0 + r2;
                    int4 xv = (gm < M) ? *(const int4*)(Xq + (size_t)gm * num_i32 + k_sub * 8 + 4) : make_int4(0, 0, 0, 0);
                    sm_X[1][0][r2] = xv.x; sm_X[1][1][r2] = xv.y; sm_X[1][2][r2] = xv.z; sm_X[1][3][r2] = xv.w;
                }
                __syncthreads();

                #pragma unroll
                for (int is = 0; is < 2; ++is) {
                    int dot[4][8];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) dot[r][c] = 0x4B400000;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        int xv[4], wv[8];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) xv[r] = sm_X[is][kk][ty + r * 16];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) wv[c] = sm_W[is][kk][tx + c * 16];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 8; ++c)
                                dot[r][c] = mmq_dp4a_s8(wv[c], xv[r], dot[r][c]);
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float xd = sm_Xd[ty + r * 16];
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            float df = __fsub_rn(__int_as_float(dot[r][c]), 12582912.0f);
                            acc[r][c] = fmaf(xd * sm_Wd[is][tx + c * 16], df, acc[r][c]);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int gm = m0 + ty + r * 16;
        if (gm < M) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                int gn = n0 + tx + c * 16;
                if (gn < N) stf(Y, y_kind, (size_t)gm * N + gn, acc[r][c]);
            }
        }
    }
}

// ==================== LTX-2.5 RoPE / NA3D / SnakeBeta Kernels ====================
extern "C" __global__ void rope_ltx25(
    const void* __restrict__ x, int xkind,
    const float* __restrict__ cos_t,
    const float* __restrict__ sin_t,
    void* __restrict__ out, int okind,
    unsigned long long total_pairs, int H, int D, int cos_heads, int split_pe
) {
    int half = D >> 1;
    for (unsigned long long idx = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         idx < total_pairs;
         idx += (unsigned long long)blockDim.x * gridDim.x) {
        int pair = (int)(idx % (unsigned long long)half);
        unsigned long long th = idx / (unsigned long long)half;
        int h = (int)(th % (unsigned long long)H);
        unsigned long long s = th / (unsigned long long)H;
        int ch = (cos_heads == 1) ? 0 : h;
        size_t cs_idx = ((size_t)s * (size_t)cos_heads + (size_t)ch) * (size_t)half + (size_t)pair;
        float c = cos_t[cs_idx];
        float sn = sin_t[cs_idx];
        size_t base = (size_t)th * (size_t)D;
        size_t i0 = split_pe ? (base + (size_t)pair) : (base + (size_t)(2 * pair));
        size_t i1 = split_pe ? (base + (size_t)half + (size_t)pair) : (base + (size_t)(2 * pair + 1));
        float a = ldf(x, xkind, i0);
        float b = ldf(x, xkind, i1);
        stf(out, okind, i0, a * c - b * sn);
        stf(out, okind, i1, a * sn + b * c);
    }
}

__device__ __forceinline__ void na3d_axis_bounds(int pos, int len, int k, int causal, int& s, int& e) {
    if (causal) {
        s = pos - k + 1;
        if (s < 0) s = 0;
        e = pos + 1;
    } else {
        int ke = (k < len) ? k : len;
        int lo = len - ke;
        s = pos - (ke >> 1);
        if (s < 0) s = 0;
        if (s > lo) s = lo;
        e = s + ke;
    }
}

extern "C" __global__ void na3d_fwd(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    int in_kind,
    void* __restrict__ O,
    int out_kind,
    int B, int T, int H, int W, int NH, int D,
    int kt, int kh, int kw, int causal_mask, float scale, int T_q, int q_t_off
) {
    int lane = threadIdx.x & 31;

    // W_pairs = ceil(W/2); a pair at wpair==(W-1)/2 has has_q1==false when W is odd.
    unsigned long long W_pairs      = (unsigned long long)((W + 1) >> 1);
    unsigned long long total_pairs  = (unsigned long long)B * T_q * H * W_pairs * NH;
    unsigned long long pair_id =
        (((unsigned long long)blockIdx.x * blockDim.x) + threadIdx.x) >> 5;
    if (pair_id >= total_pairs) return;

    unsigned long long rem = pair_id;
    int head  = (int)(rem % (unsigned long long)NH); rem /= (unsigned long long)NH;
    int wpair = (int)(rem % W_pairs);               rem /= W_pairs;
    int hq    = (int)(rem % (unsigned long long)H);  rem /= (unsigned long long)H;
    int iq    = (int)(rem % (unsigned long long)T_q); rem /= (unsigned long long)T_q;
    int tq    = iq + q_t_off;
    int b     = (int)rem;

    int wq0 = wpair * 2;
    int wq1 = wq0 + 1;
    bool has_q1 = (wq1 < W);

    int cmask_t = (causal_mask >> 0) & 1;
    int cmask_h = (causal_mask >> 1) & 1;
    int cmask_w = (causal_mask >> 2) & 1;

    int ts, te, hs, he, w0s, w0e, w1s, w1e;
    na3d_axis_bounds(tq,  T, kt, cmask_t, ts,  te);
    na3d_axis_bounds(hq,  H, kh, cmask_h, hs,  he);
    na3d_axis_bounds(wq0, W, kw, cmask_w, w0s, w0e);
    if (has_q1) {
        na3d_axis_bounds(wq1, W, kw, cmask_w, w1s, w1e);
    } else {
        w1s = w0s; w1e = w0e;
    }
    int ws_union = (w0s < w1s) ? w0s : w1s;
    int we_union = (w0e > w1e) ? w0e : w1e;

    size_t q0_base = (((((size_t)b * T_q + iq) * H + hq) * W + wq0) * NH + head) * D;
    size_t q1_base = has_q1
        ? (((((size_t)b * T + tq) * H + hq) * W + wq1) * NH + head) * D
        : q0_base;

    int d0 = lane;
    int d1 = lane + 32;
    int d2 = lane + 64;
    int d3 = lane + 96;

    float q00 = 0.f, q01 = 0.f, q02 = 0.f, q03 = 0.f;
    float q10 = 0.f, q11 = 0.f, q12 = 0.f, q13 = 0.f;

    if (d0 < D) {
        q00 = ldf(Q, in_kind, q0_base + (size_t)d0);
        if (has_q1) q10 = ldf(Q, in_kind, q1_base + (size_t)d0);
    }
    if (d1 < D) {
        q01 = ldf(Q, in_kind, q0_base + (size_t)d1);
        if (has_q1) q11 = ldf(Q, in_kind, q1_base + (size_t)d1);
    }
    if (d2 < D) {
        q02 = ldf(Q, in_kind, q0_base + (size_t)d2);
        if (has_q1) q12 = ldf(Q, in_kind, q1_base + (size_t)d2);
    }
    if (d3 < D) {
        q03 = ldf(Q, in_kind, q0_base + (size_t)d3);
        if (has_q1) q13 = ldf(Q, in_kind, q1_base + (size_t)d3);
    }

    const float NEG_INF = __int_as_float((int)0xff800000);
    float m0 = NEG_INF, m1 = NEG_INF;
    float l0 = 0.0f,    l1 = 0.0f;

    float o00 = 0.f, o01 = 0.f, o02 = 0.f, o03 = 0.f;
    float o10 = 0.f, o11 = 0.f, o12 = 0.f, o13 = 0.f;

    for (int it = ts; it < te; ++it) {
        for (int ih = hs; ih < he; ++ih) {
            for (int iw = ws_union; iw < we_union; ++iw) {
                bool in_q0 = (iw >= w0s) & (iw < w0e);
                bool in_q1 = has_q1 & (iw >= w1s) & (iw < w1e);
                if (!(in_q0 | in_q1)) continue;

                size_t kv_base =
                    (((((size_t)b * T + it) * H + ih) * W + iw) * NH + head) * D;

                float k0 = 0.f, k1 = 0.f, k2 = 0.f, k3 = 0.f;
                if (d0 < D) k0 = ldf(K, in_kind, kv_base + (size_t)d0);
                if (d1 < D) k1 = ldf(K, in_kind, kv_base + (size_t)d1);
                if (d2 < D) k2 = ldf(K, in_kind, kv_base + (size_t)d2);
                if (d3 < D) k3 = ldf(K, in_kind, kv_base + (size_t)d3);

                float p0 = 0.f, a0 = 0.f, p1 = 0.f, a1 = 0.f;

                if (in_q0) {
                    float dot = q00 * k0 + q01 * k1 + q02 * k2 + q03 * k3;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m0 == NEG_INF || score > m0) ? score : m0;
                    a0 = (m0 == NEG_INF) ? 0.0f : expf(m0 - mn);
                    p0 = expf(score - mn);
                    l0 = l0 * a0 + p0;
                    m0 = mn;
                }
                if (in_q1) {
                    float dot = q10 * k0 + q11 * k1 + q12 * k2 + q13 * k3;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m1 == NEG_INF || score > m1) ? score : m1;
                    a1 = (m1 == NEG_INF) ? 0.0f : expf(m1 - mn);
                    p1 = expf(score - mn);
                    l1 = l1 * a1 + p1;
                    m1 = mn;
                }

                if (d0 < D) {
                    float vv = ldf(V, in_kind, kv_base + (size_t)d0);
                    if (in_q0) o00 = o00 * a0 + p0 * vv;
                    if (in_q1) o10 = o10 * a1 + p1 * vv;
                }
                if (d1 < D) {
                    float vv = ldf(V, in_kind, kv_base + (size_t)d1);
                    if (in_q0) o01 = o01 * a0 + p0 * vv;
                    if (in_q1) o11 = o11 * a1 + p1 * vv;
                }
                if (d2 < D) {
                    float vv = ldf(V, in_kind, kv_base + (size_t)d2);
                    if (in_q0) o02 = o02 * a0 + p0 * vv;
                    if (in_q1) o12 = o12 * a1 + p1 * vv;
                }
                if (d3 < D) {
                    float vv = ldf(V, in_kind, kv_base + (size_t)d3);
                    if (in_q0) o03 = o03 * a0 + p0 * vv;
                    if (in_q1) o13 = o13 * a1 + p1 * vv;
                }
            }
        }
    }

    float inv_l0 = (l0 > 1e-38f) ? (1.0f / l0) : 0.0f;
    if (d0 < D) stf(O, out_kind, q0_base + (size_t)d0, o00 * inv_l0);
    if (d1 < D) stf(O, out_kind, q0_base + (size_t)d1, o01 * inv_l0);
    if (d2 < D) stf(O, out_kind, q0_base + (size_t)d2, o02 * inv_l0);
    if (d3 < D) stf(O, out_kind, q0_base + (size_t)d3, o03 * inv_l0);

    if (has_q1) {
        float inv_l1 = (l1 > 1e-38f) ? (1.0f / l1) : 0.0f;
        if (d0 < D) stf(O, out_kind, q1_base + (size_t)d0, o10 * inv_l1);
        if (d1 < D) stf(O, out_kind, q1_base + (size_t)d1, o11 * inv_l1);
        if (d2 < D) stf(O, out_kind, q1_base + (size_t)d2, o12 * inv_l1);
        if (d3 < D) stf(O, out_kind, q1_base + (size_t)d3, o13 * inv_l1);
    }
}


extern "C" __global__ void na3d_fwd_d64_quad2x2(
    const void* __restrict__ Q,
    const void* __restrict__ K,
    const void* __restrict__ V,
    int in_kind,
    void* __restrict__ O,
    int out_kind,
    int B, int T, int H, int W, int NH, int D,
    int kt, int kh, int kw, int causal_mask, float scale, int T_q, int q_t_off
) {
    int lane = threadIdx.x & 31;

    // H_pairs = ceil(H/2), W_pairs = ceil(W/2)
    unsigned long long H_pairs = (unsigned long long)((H + 1) >> 1);
    unsigned long long W_pairs = (unsigned long long)((W + 1) >> 1);
    unsigned long long total_quads =
        (unsigned long long)B * T_q * H_pairs * W_pairs * NH;
    unsigned long long quad_id =
        (((unsigned long long)blockIdx.x * blockDim.x) + threadIdx.x) >> 5;
    if (quad_id >= total_quads) return;

    unsigned long long rem = quad_id;
    int head  = (int)(rem % (unsigned long long)NH); rem /= (unsigned long long)NH;
    int wpair = (int)(rem % W_pairs);                rem /= W_pairs;
    int hpair = (int)(rem % H_pairs);                rem /= H_pairs;
    int iq    = (int)(rem % (unsigned long long)T_q); rem /= (unsigned long long)T_q;
    int tq    = iq + q_t_off;
    int b     = (int)rem;

    int hq0 = hpair * 2;
    int hq1 = hq0 + 1;
    int wq0 = wpair * 2;
    int wq1 = wq0 + 1;
    bool has_h1 = (hq1 < H);
    bool has_w1 = (wq1 < W);

    int cmask_t = (causal_mask >> 0) & 1;
    int cmask_h = (causal_mask >> 1) & 1;
    int cmask_w = (causal_mask >> 2) & 1;

    int ts, te, hs0, he0, hs1, he1, w0s, w0e, w1s, w1e;
    na3d_axis_bounds(tq,  T, kt, cmask_t, ts,  te);
    na3d_axis_bounds(hq0, H, kh, cmask_h, hs0, he0);
    na3d_axis_bounds(wq0, W, kw, cmask_w, w0s, w0e);
    if (has_h1) { na3d_axis_bounds(hq1, H, kh, cmask_h, hs1, he1); }
    else        { hs1 = hs0; he1 = he0; }
    if (has_w1) { na3d_axis_bounds(wq1, W, kw, cmask_w, w1s, w1e); }
    else        { w1s = w0s; w1e = w0e; }

    int hs_union = (hs0 < hs1) ? hs0 : hs1;
    int he_union = (he0 > he1) ? he0 : he1;
    int ws_union = (w0s < w1s) ? w0s : w1s;
    int we_union = (w0e > w1e) ? w0e : w1e;

    // Base for (hq0, wq0). Others by stride.
    size_t base00 = (((((size_t)b * T_q + iq) * H + hq0) * W + wq0) * NH + head) * D;
    size_t NH_D   = (size_t)NH * D;
    size_t W_NH_D = (size_t)W * NH_D;
    size_t base01 = base00 + NH_D;
    size_t base10 = base00 + W_NH_D;
    size_t base11 = base10 + NH_D;

    bool has_q0 = true;
    bool has_q1 = has_w1;
    bool has_q2 = has_h1;
    bool has_q3 = has_h1 && has_w1;

    int d0 = (D == 64) ? (lane * 2) : lane;
    int d1 = (D == 64) ? (lane * 2 + 1) : (lane + 32);

    // ---- Query loads (2 floats per query per lane) --------------------------
    float q0a = 0.f, q0b = 0.f;
    float q1a = 0.f, q1b = 0.f;
    float q2a = 0.f, q2b = 0.f;
    float q3a = 0.f, q3b = 0.f;

    if (d0 < D) {
        q0a = ldf(Q, in_kind, base00 + (size_t)d0);
        if (has_q1) q1a = ldf(Q, in_kind, base01 + (size_t)d0);
        if (has_q2) q2a = ldf(Q, in_kind, base10 + (size_t)d0);
        if (has_q3) q3a = ldf(Q, in_kind, base11 + (size_t)d0);
    }
    if (d1 < D) {
        q0b = ldf(Q, in_kind, base00 + (size_t)d1);
        if (has_q1) q1b = ldf(Q, in_kind, base01 + (size_t)d1);
        if (has_q2) q2b = ldf(Q, in_kind, base10 + (size_t)d1);
        if (has_q3) q3b = ldf(Q, in_kind, base11 + (size_t)d1);
    }

    const float NEG_INF = __int_as_float((int)0xff800000);
    float m0 = NEG_INF, m1 = NEG_INF, m2 = NEG_INF, m3 = NEG_INF;
    float l0 = 0.f,     l1 = 0.f,     l2 = 0.f,     l3 = 0.f;
    float o0a = 0.f, o0b = 0.f;
    float o1a = 0.f, o1b = 0.f;
    float o2a = 0.f, o2b = 0.f;
    float o3a = 0.f, o3b = 0.f;

    // ---- Main KV loop -------------------------------------------------------
    #pragma unroll 1
    for (int it = ts; it < te; ++it) {
        for (int ih = hs_union; ih < he_union; ++ih) {
            bool h_in0 = (ih >= hs0) & (ih < he0);
            bool h_in1 = has_h1 & (ih >= hs1) & (ih < he1);
            if (!(h_in0 | h_in1)) continue;

            for (int iw = ws_union; iw < we_union; ++iw) {
                bool w_in0 = (iw >= w0s) & (iw < w0e);
                bool w_in1 = has_w1 & (iw >= w1s) & (iw < w1e);
                if (!(w_in0 | w_in1)) continue;

                bool in_q0 = h_in0 & w_in0;
                bool in_q1 = h_in0 & w_in1;
                bool in_q2 = h_in1 & w_in0;
                bool in_q3 = h_in1 & w_in1;
                // (h_any & w_any) guarantees at least one in_qk is true.

                size_t kv_base =
                    (((((size_t)b * T + it) * H + ih) * W + iw) * NH + head) * D;

                // K and V issued back-to-back: vectorized 32-bit F16 / 64-bit F32 coalesced loads for D==64.
                float k0 = 0.f, k1 = 0.f, vv0 = 0.f, vv1 = 0.f;
                if (D == 64 && in_kind == 1) {
                    u32 kp = ((const u32*)K)[(kv_base >> 1) + lane];
                    u32 vp = ((const u32*)V)[(kv_base >> 1) + lane];
                    k0  = h2f((u16)(kp & 0xFFFFu));
                    k1  = h2f((u16)(kp >> 16));
                    vv0 = h2f((u16)(vp & 0xFFFFu));
                    vv1 = h2f((u16)(vp >> 16));
                } else if (D == 64 && in_kind == 0) {
                    float2 kf2 = ((const float2*)K)[(kv_base >> 1) + lane];
                    float2 vf2 = ((const float2*)V)[(kv_base >> 1) + lane];
                    k0 = kf2.x; k1 = kf2.y; vv0 = vf2.x; vv1 = vf2.y;
                } else {
                    if (d0 < D) k0  = ldf(K, in_kind, kv_base + (size_t)d0);
                    if (d1 < D) k1  = ldf(K, in_kind, kv_base + (size_t)d1);
                    if (d0 < D) vv0 = ldf(V, in_kind, kv_base + (size_t)d0);
                    if (d1 < D) vv1 = ldf(V, in_kind, kv_base + (size_t)d1);
                }

                if (in_q0) {
                    float dot = q0a * k0 + q0b * k1;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m0 == NEG_INF || score > m0) ? score : m0;
                    float a  = (m0 == NEG_INF) ? 0.0f : __expf(m0 - mn);
                    float p  = __expf(score - mn);
                    l0 = l0 * a + p;
                    m0 = mn;
                    o0a = o0a * a + p * vv0;
                    o0b = o0b * a + p * vv1;
                }
                if (in_q1) {
                    float dot = q1a * k0 + q1b * k1;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m1 == NEG_INF || score > m1) ? score : m1;
                    float a  = (m1 == NEG_INF) ? 0.0f : __expf(m1 - mn);
                    float p  = __expf(score - mn);
                    l1 = l1 * a + p;
                    m1 = mn;
                    o1a = o1a * a + p * vv0;
                    o1b = o1b * a + p * vv1;
                }
                if (in_q2) {
                    float dot = q2a * k0 + q2b * k1;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m2 == NEG_INF || score > m2) ? score : m2;
                    float a  = (m2 == NEG_INF) ? 0.0f : __expf(m2 - mn);
                    float p  = __expf(score - mn);
                    l2 = l2 * a + p;
                    m2 = mn;
                    o2a = o2a * a + p * vv0;
                    o2b = o2b * a + p * vv1;
                }
                if (in_q3) {
                    float dot = q3a * k0 + q3b * k1;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    float score = dot * scale;
                    float mn = (m3 == NEG_INF || score > m3) ? score : m3;
                    float a  = (m3 == NEG_INF) ? 0.0f : __expf(m3 - mn);
                    float p  = __expf(score - mn);
                    l3 = l3 * a + p;
                    m3 = mn;
                    o3a = o3a * a + p * vv0;
                    o3b = o3b * a + p * vv1;
                }
            }
        }
    }

    // ---- Store --------------------------------------------------------------
    float inv_l0 = (l0 > 1e-38f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 1e-38f) ? (1.0f / l1) : 0.0f;
    float inv_l2 = (l2 > 1e-38f) ? (1.0f / l2) : 0.0f;
    float inv_l3 = (l3 > 1e-38f) ? (1.0f / l3) : 0.0f;

    if (d0 < D) {
        stf(O, out_kind, base00 + (size_t)d0, o0a * inv_l0);
        if (has_q1) stf(O, out_kind, base01 + (size_t)d0, o1a * inv_l1);
        if (has_q2) stf(O, out_kind, base10 + (size_t)d0, o2a * inv_l2);
        if (has_q3) stf(O, out_kind, base11 + (size_t)d0, o3a * inv_l3);
    }
    if (d1 < D) {
        stf(O, out_kind, base00 + (size_t)d1, o0b * inv_l0);
        if (has_q1) stf(O, out_kind, base01 + (size_t)d1, o1b * inv_l1);
        if (has_q2) stf(O, out_kind, base10 + (size_t)d1, o2b * inv_l2);
        if (has_q3) stf(O, out_kind, base11 + (size_t)d1, o3b * inv_l3);
    }
}


extern "C" __global__ void snake_beta(
    const void* __restrict__ x, int xkind,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    void* __restrict__ out, int okind,
    int log_params, unsigned long long total, int C, unsigned long long L
) {
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
         i < total;
         i += (unsigned long long)blockDim.x * gridDim.x) {
        int c = (int)((i / L) % (unsigned long long)C);
        float a = log_params ? expf(alpha[c]) : alpha[c];
        float b = log_params ? expf(beta[c]) : beta[c];
        float xv = ldf(x, xkind, i);
        float sn = sinf(xv * a);
        stf(out, okind, i, xv + (1.0f / (b + 1e-9f)) * sn * sn);
    }
}

__device__ __forceinline__ unsigned short sf16_clamp_pack(float x) {
    if (x > 65504.0f) x = 65504.0f;
    else if (x < -65504.0f) x = -65504.0f;
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float sf16_unpack(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float sf16_max_abs(float cur, float v) {
    float a = fabsf(v);
    return (a == a && a > cur) ? a : cur;
}

extern "C" __global__ void scaled_f16_max_abs(
    const float* __restrict__ inp,
    unsigned int* __restrict__ out_max_bits,
    unsigned long long numel
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    float local_max = 0.0f;
    if (((unsigned long long)inp & 15ULL) == 0ULL) {
        unsigned long long vec_n = numel >> 2;
        const float4* inp4 = reinterpret_cast<const float4*>(inp);
        for (unsigned long long i = tid; i < vec_n; i += stride) {
            float4 v = inp4[i];
            local_max = sf16_max_abs(local_max, v.x);
            local_max = sf16_max_abs(local_max, v.y);
            local_max = sf16_max_abs(local_max, v.z);
            local_max = sf16_max_abs(local_max, v.w);
        }
        for (unsigned long long i = (vec_n << 2) + tid; i < numel; i += stride) {
            local_max = sf16_max_abs(local_max, inp[i]);
        }
    } else {
        for (unsigned long long i = tid; i < numel; i += stride) {
            local_max = sf16_max_abs(local_max, inp[i]);
        }
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = local_max;
    __syncthreads();
    for (unsigned int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            float other = smem[threadIdx.x + off];
            if (other > smem[threadIdx.x]) smem[threadIdx.x] = other;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && smem[0] > 0.0f) {
        atomicMax(out_max_bits, __float_as_uint(smem[0]));
    }
}

extern "C" __global__ void scaled_f16_pack(
    const float* __restrict__ inp,
    unsigned short* __restrict__ out,
    float inv_scale,
    unsigned long long numel
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if ((((unsigned long long)inp & 15ULL) == 0ULL) && (((unsigned long long)out & 7ULL) == 0ULL)) {
        unsigned long long vec_n = numel >> 2;
        const float4* inp4 = reinterpret_cast<const float4*>(inp);
        ushort4* out4 = reinterpret_cast<ushort4*>(out);
        for (unsigned long long i = tid; i < vec_n; i += stride) {
            float4 v = inp4[i];
            ushort4 h;
            h.x = sf16_clamp_pack(v.x * inv_scale);
            h.y = sf16_clamp_pack(v.y * inv_scale);
            h.z = sf16_clamp_pack(v.z * inv_scale);
            h.w = sf16_clamp_pack(v.w * inv_scale);
            out4[i] = h;
        }
        for (unsigned long long i = (vec_n << 2) + tid; i < numel; i += stride) {
            out[i] = sf16_clamp_pack(inp[i] * inv_scale);
        }
    } else {
        for (unsigned long long i = tid; i < numel; i += stride) {
            out[i] = sf16_clamp_pack(inp[i] * inv_scale);
        }
    }
}

extern "C" __global__ void scaled_f16_unpack(
    const unsigned short* __restrict__ inp,
    float* __restrict__ out,
    float scale,
    unsigned long long numel
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if ((((unsigned long long)inp & 7ULL) == 0ULL) && (((unsigned long long)out & 15ULL) == 0ULL)) {
        unsigned long long vec_n = numel >> 2;
        const ushort4* inp4 = reinterpret_cast<const ushort4*>(inp);
        float4* out4 = reinterpret_cast<float4*>(out);
        for (unsigned long long i = tid; i < vec_n; i += stride) {
            ushort4 h = inp4[i];
            float4 v;
            v.x = sf16_unpack(h.x) * scale;
            v.y = sf16_unpack(h.y) * scale;
            v.z = sf16_unpack(h.z) * scale;
            v.w = sf16_unpack(h.w) * scale;
            out4[i] = v;
        }
        for (unsigned long long i = (vec_n << 2) + tid; i < numel; i += stride) {
            out[i] = sf16_unpack(inp[i]) * scale;
        }
    } else {
        for (unsigned long long i = tid; i < numel; i += stride) {
            out[i] = sf16_unpack(inp[i]) * scale;
        }
    }
}

extern "C" __global__ void transpose_i8_nk_to_kn(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int n,
    int k
) {
    __shared__ unsigned char tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (x < k && (y + j) < n) {
            tile[threadIdx.y + j][threadIdx.x] = src[(long long)(y + j) * k + x];
        }
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        if (ox < n && (oy + j) < k) {
            dst[(long long)(oy + j) * n + ox] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}
"#;


fn resolve_nvrtc_arch(dev: &candle_core::CudaDevice) -> Result<(String, i32)> {
    if let Ok(ov) = std::env::var("H3_CUDA_ARCH") {
        let v = ov.trim();
        let valid = v.starts_with("compute_") && v[8..].chars().all(|c| c.is_ascii_digit());
        if !valid {
            candle_core::bail!("invalid H3_CUDA_ARCH={v:?}; expected e.g. compute_61 or compute_86");
        }
        let cc: i32 = v[8..].parse().unwrap_or(86);
        return Ok((v.to_string(), cc));
    }
    let (arch, cc) = crate::attn8::arch_of(dev)?;
    // Preserve sm_86 target for Ampere+ so behavior is 100% identical on RTX 3070/4090.
    let target = if cc >= 80 { "compute_86".to_string() } else { arch };
    Ok((target, cc))
}

fn ptx_for(dev: &candle_core::CudaDevice) -> Result<&'static str> {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static PTX_CACHE: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let (arch, _cc) = resolve_nvrtc_arch(dev)?;
    let cache = PTX_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(&cached) = cache.lock().unwrap().get(&arch) {
        return Ok(cached);
    }
    let opts = candle_core::cuda_backend::cudarc::nvrtc::CompileOptions {
        use_fast_math: Some(false),
        options: vec!["--std=c++17".into(), format!("--gpu-architecture={arch}")],
        ..Default::default()
    };
    let p = candle_core::cuda_backend::cudarc::nvrtc::compile_ptx_with_opts(SRC, opts)
        .map_err(|e| candle_core::Error::Msg(format!("nvrtc ({arch}): {e:?}")))?;
    let mut src = p.to_src();
    for v in ["9.4", "9.3", "9.2", "9.1", "9.0", "8.9", "8.8", "8.7", "8.6"] {
        if src.contains(&format!(".version {}", v)) {
            src = src.replace(&format!(".version {}", v), ".version 8.5");
            break;
        }
    }
    let leaked: &'static str = Box::leak(src.into_boxed_str());
    cache.lock().unwrap().insert(arch, leaked);
    Ok(leaked)
}

const MODULE: &str = "h3_kernels";

fn kind_of(dt: DType) -> Result<i32> {
    Ok(match dt {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::U8 => 3,
        d => candle_core::bail!("unsupported kernel dtype {d:?}"),
    })
}

fn grid_for(n: usize) -> LaunchConfig {
    let threads = 256u32;
    let blocks = n.div_ceil(threads as usize).clamp(1, 65535 * 8) as u32;
    LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 }
}

/// Raw device pointer (as u64) of a storage, honoring the layout start offset.
pub(crate) fn dev_ptr(st: &CudaStorage, l: &Layout) -> Result<u64> {
    use candle_core::cuda_backend::CudaStorageSlice as S;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let stream = st.device().cuda_stream();
    let off = l.start_offset();
    macro_rules! p {
        ($s:expr, $t:ty) => {{
            let (ptr, _g) = $s.device_ptr(&stream);
            ptr + (off * std::mem::size_of::<$t>()) as u64
        }};
    }
    Ok(match &st.slice {
        S::U8(s) => p!(s, u8),
        S::U32(s) => p!(s, u32),
        S::I32(s) => p!(s, i32),
        S::I64(s) => p!(s, i64),
        S::BF16(s) => p!(s, half::bf16),
        S::F16(s) => p!(s, half::f16),
        S::F32(s) => p!(s, f32),
        _ => candle_core::bail!("unsupported storage for raw pointer"),
    })
}

fn alloc_out(dev: &candle_core::CudaDevice, dt: DType, n: usize) -> Result<CudaStorage> {
    Ok(match dt {
        DType::F32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<f32>(n)? }, dev.clone()),
        DType::F16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<half::f16>(n)? }, dev.clone()),
        DType::BF16 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<half::bf16>(n)? }, dev.clone()),
        DType::U8 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<u8>(n)? }, dev.clone()),
        DType::U32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<u32>(n)? }, dev.clone()),
        DType::I32 => CudaStorage::wrap_cuda_slice(unsafe { dev.alloc::<i32>(n)? }, dev.clone()),
        d => candle_core::bail!("alloc_out {d:?}"),
    })
}

fn out_ptr(st: &CudaStorage) -> Result<u64> {
    dev_ptr(st, &Layout::contiguous(1))
}

fn need_contig(l: &Layout, what: &str) -> Result<()> {
    if !l.is_contiguous() {
        candle_core::bail!("{what}: expected a contiguous tensor")
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------

struct DequantI8 {
    out: DType,
}
impl CustomOp2 for DequantI8 {
    fn name(&self) -> &'static str {
        "dequant_i8"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dequant_i8: cuda only")
    }
    fn cuda_fwd(&self, q: &CudaStorage, ql: &Layout, s: &CudaStorage, sl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(ql, "dequant_i8 q")?;
        need_contig(sl, "dequant_i8 scale")?;
        let dims = ql.shape().dims2()?;
        let n = dims.0 * dims.1;
        let per_row = (sl.shape().elem_count() == dims.0 && dims.0 > 1) as i32;
        let dev = q.device().clone();
        let func = dev.get_or_load_custom_func("dequant_i8", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, self.out, n)?;
        let (qp, sp, op) = (dev_ptr(q, ql)?, dev_ptr(s, sl)?, out_ptr(&out)?);
        let (r, c, ok) = (dims.0 as u64, dims.1 as u64, kind_of(self.out)?);
        let mut b = func.builder();
        b.arg(&qp).arg(&sp).arg(&op).arg(&r).arg(&c).arg(&per_row).arg(&ok);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, ql.shape().clone()))
    }
}

/// int8 weight stored as U8 bytes `[N, K]` * f32 scale (`[N, 1]` or scalar) -> `[N, K]` of `out`.
pub fn dequant_i8(q: &Tensor, scale: &Tensor, out: DType) -> Result<Tensor> {
    q.apply_op2_no_bwd(&scale.to_dtype(DType::F32)?.contiguous()?, &DequantI8 { out })
}

struct DequantNvfp4 {
    out: DType,
    k: usize,
}
impl CustomOp3 for DequantNvfp4 {
    fn name(&self) -> &'static str {
        "dequant_nvfp4"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dequant_nvfp4: cuda only")
    }
    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        bs: &CudaStorage,
        bl: &Layout,
        g: &CudaStorage,
        gl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        need_contig(ql, "nvfp4 q")?;
        need_contig(bl, "nvfp4 block scale")?;
        let rows = ql.shape().dims()[0];
        let n = rows * self.k;
        let dev = q.device().clone();
        let func = dev.get_or_load_custom_func("dequant_nvfp4", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, self.out, n)?;
        let (qp, bp, gp, op) = (dev_ptr(q, ql)?, dev_ptr(bs, bl)?, dev_ptr(g, gl)?, out_ptr(&out)?);
        let (r, k, ok) = (rows as u64, self.k as u64, kind_of(self.out)?);
        let mut b = func.builder();
        b.arg(&qp).arg(&bp).arg(&gp).arg(&op).arg(&r).arg(&k).arg(&ok);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, Shape::from((rows, self.k))))
    }
}

/// NVFP4 packed weight `[N, K/2]` (U8), swizzled fp8 block scales (U8 bytes), f32 global scale.

struct DequantW4A8ToI8 {
    cb: Tensor,
    k: usize,
}
impl CustomOp2 for DequantW4A8ToI8 {
    fn name(&self) -> &'static str {
        "dequant_w4a8_to_i8"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dequant_w4a8_to_i8: cuda only")
    }
    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        s_rel: &CudaStorage,
        srl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        need_contig(ql, "w4a8 q")?;
        need_contig(srl, "w4a8 s_rel")?;
        let rows = ql.shape().dims()[0];
        let n = rows * self.k;
        let dev = q.device().clone();
        let func = dev.get_or_load_custom_func("dequant_w4a8_to_i8", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, DType::U8, n)?;
        let (cb_storage, cb_layout) = self.cb.storage_and_layout();
        let cbp = match &*cb_storage {
            Storage::Cuda(c) => dev_ptr(c, cb_layout)?,
            _ => candle_core::bail!("w4a8 codebook must be on cuda"),
        };
        let (qp, srp, op) = (dev_ptr(q, ql)?, dev_ptr(s_rel, srl)?, out_ptr(&out)?);
        let (r, k) = (rows as u64, self.k as u64);
        let mut b = func.builder();
        b.arg(&qp).arg(&srp).arg(&cbp).arg(&op).arg(&r).arg(&k);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, Shape::from((rows, self.k))))
    }
}

pub fn dequant_w4a8_to_i8(q: &Tensor, s_rel: &Tensor, cb: &Tensor, k: usize) -> Result<Tensor> {
    q.apply_op2_no_bwd(s_rel, &DequantW4A8ToI8 { cb: cb.clone(), k })
}

struct DequantW4A8 {
    cb: Tensor,
    k: usize,
    out: DType,
}
impl CustomOp3 for DequantW4A8 {
    fn name(&self) -> &'static str {
        "dequant_w4a8"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dequant_w4a8: cuda only")
    }
    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        s_rel: &CudaStorage,
        srl: &Layout,
        s_channel: &CudaStorage,
        scl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        need_contig(ql, "w4a8 q")?;
        need_contig(srl, "w4a8 s_rel")?;
        need_contig(scl, "w4a8 s_channel")?;
        let rows = ql.shape().dims()[0];
        let n = rows * self.k;
        let dev = q.device().clone();
        let func = dev.get_or_load_custom_func("dequant_w4a8", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, self.out, n)?;
        let (cb_storage, cb_layout) = self.cb.storage_and_layout();
        let cbp = match &*cb_storage {
            Storage::Cuda(c) => dev_ptr(c, cb_layout)?,
            _ => candle_core::bail!("w4a8 codebook must be on cuda"),
        };
        let (qp, srp, scp, op) = (dev_ptr(q, ql)?, dev_ptr(s_rel, srl)?, dev_ptr(s_channel, scl)?, out_ptr(&out)?);
        let (r, k, ok) = (rows as u64, self.k as u64, kind_of(self.out)?);
        let mut b = func.builder();
        b.arg(&qp).arg(&srp).arg(&scp).arg(&cbp).arg(&op).arg(&r).arg(&k).arg(&ok);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, Shape::from((rows, self.k))))
    }
}

pub fn dequant_w4a8(q: &Tensor, s_rel: &Tensor, s_channel: &Tensor, cb: &Tensor, k: usize, out: DType) -> Result<Tensor> {
    q.apply_op3_no_bwd(s_rel, s_channel, &DequantW4A8 { cb: cb.clone(), k, out })
}

struct DequantSymW4A4 {
    k: usize,
    out: DType,
}
impl CustomOp2 for DequantSymW4A4 {
    fn name(&self) -> &'static str {
        "dequant_sym_w4a4"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dequant_sym_w4a4: cuda only")
    }
    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        ql: &Layout,
        scale: &CudaStorage,
        sl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        need_contig(ql, "sym_w4a4 q")?;
        need_contig(sl, "sym_w4a4 scale")?;
        let rows = ql.shape().dims()[0];
        let n = rows * self.k;
        let dev = q.device().clone();
        let func = dev.get_or_load_custom_func("dequant_sym_w4a4", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, self.out, n)?;
        let (qp, sp, op) = (dev_ptr(q, ql)?, dev_ptr(scale, sl)?, out_ptr(&out)?);
        let (r, k, ok) = (rows as u64, self.k as u64, kind_of(self.out)?);
        let mut b = func.builder();
        b.arg(&qp).arg(&sp).arg(&op).arg(&r).arg(&k).arg(&ok);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, Shape::from((rows, self.k))))
    }
}



pub struct UnswizzleScratch {
    pub i8_buf: Tensor,
    pub sc_buf: Tensor,
    pub cap_nk: usize,
    pub cap_n: usize,
}

pub fn unswizzle_ampere_w4a4_to_i8_into(
    b_preswizzled: &Tensor,
    s_grp: &Tensor,
    n: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    unswizzle_ampere_w4a4_to_i8_slot(0, b_preswizzled, s_grp, n, k)
}

/// Transpose row-major INT8 (stored as U8) weight `[N, K]` -> `[K, N]` once for sm_61 OP_N,OP_N dp4a GEMM.
pub fn transpose_i8_nk_to_kn(w: &Tensor, n: usize, k: usize) -> Result<Tensor> {
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
    let w = w.contiguous()?;
    if w.dtype() != DType::U8 || w.elem_count() != n * k {
        candle_core::bail!("transpose_i8_nk_to_kn: expected U8 with {n}*{k} elems, got {:?} {}", w.dtype(), w.elem_count());
    }
    let (storage, layout) = w.storage_and_layout();
    let Storage::Cuda(ws) = &*storage else {
        candle_core::bail!("transpose_i8_nk_to_kn requires CUDA tensor");
    };
    let dev = ws.device().clone();
    let stream = dev.cuda_stream();
    let out = unsafe { dev.alloc::<u8>(n * k)? };
    let func = dev.get_or_load_custom_func("transpose_i8_nk_to_kn", MODULE, ptx_for(&dev)?)?;
    let wp = dev_ptr(ws, layout)?;
    let (op, _g) = out.device_ptr(&stream);
    let (ni, ki) = (n as i32, k as i32);
    let mut b = func.builder();
    b.arg(&wp).arg(&op).arg(&ni).arg(&ki);
    let cfg = LaunchConfig {
        grid_dim: (k.div_ceil(32) as u32, n.div_ceil(32) as u32, 1),
        block_dim: (32, 8, 1),
        shared_mem_bytes: 0,
    };
    unsafe { b.launch(cfg) }.w()?;
    drop(_g);
    let s = candle_core::CudaStorage::wrap_cuda_slice(out, dev);
    Ok(Tensor::from((candle_core::Storage::Cuda(s), (k, n))))
}

pub fn w4a4_opnn_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_W4A4_OPNN").map(|v| v != "0" && !v.eq_ignore_ascii_case("false")).unwrap_or(true))
}

pub fn unswizzle_ampere_w4a4_to_i8_slot_kn(
    slot: usize,
    b_preswizzled: &Tensor,
    s_grp: &Tensor,
    n: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use std::sync::{Mutex, OnceLock};
    if n % 32 != 0 || k % 256 != 0 {
        candle_core::bail!("unswizzle_ampere_w4a4_to_i8_slot_kn requires N%32==0 and K%256==0, got N={n}, K={k}");
    }
    let slot = slot.min(1);
    static SCRATCH: OnceLock<Mutex<[Option<UnswizzleScratch>; 2]>> = OnceLock::new();
    let lock = SCRATCH.get_or_init(|| Mutex::new([None, None]));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let need_nk = n * k;
    let realloc = match guard[slot].as_ref() {
        Some(sc) => sc.cap_nk < need_nk || sc.cap_n < n || !sc.i8_buf.device().same_device(b_preswizzled.device()),
        None => true,
    };
    if realloc {
        guard[slot] = Some(UnswizzleScratch {
            i8_buf: Tensor::zeros((need_nk,), DType::U8, b_preswizzled.device())?,
            sc_buf: Tensor::zeros((n,), DType::F32, b_preswizzled.device())?,
            cap_nk: need_nk,
            cap_n: n,
        });
    }
    let sc = guard[slot].as_ref().unwrap();
    let t_kn = sc.i8_buf.narrow(0, 0, need_nk)?.reshape((k, n))?;
    let t_sc = sc.sc_buf.narrow(0, 0, n)?.reshape((n, 1))?;
    let bp = b_preswizzled.contiguous()?;
    let sg = s_grp.to_dtype(DType::F16)?.contiguous()?;
    let dev = match bp.device() {
        candle_core::Device::Cuda(c) => c.clone(),
        _ => candle_core::bail!("unswizzle_ampere_w4a4_to_i8_slot_kn: CUDA only"),
    };
    let func = dev.get_or_load_custom_func("unswizzle_ampere_w4a4_to_i8_kn", MODULE, ptx_for(&dev)?)?;
    {
        let (bs, bl) = bp.storage_and_layout();
        let bptr = match &*bs { Storage::Cuda(c) => dev_ptr(c, bl)?, _ => unreachable!() };
        let (ss, sl) = sg.storage_and_layout();
        let sptr = match &*ss { Storage::Cuda(c) => dev_ptr(c, sl)?, _ => unreachable!() };
        let (os, ol) = t_kn.storage_and_layout();
        let optr = match &*os { Storage::Cuda(c) => dev_ptr(c, ol)?, _ => unreachable!() };
        let (scs, scl) = t_sc.storage_and_layout();
        let scptr = match &*scs { Storage::Cuda(c) => dev_ptr(c, scl)?, _ => unreachable!() };
        let n_i32 = n as i32;
        let k_i32 = k as i32;
        let cfg = LaunchConfig { grid_dim: ((n / 32) as u32, 1, 1), block_dim: (32, 8, 1), shared_mem_bytes: 0 };
        unsafe {
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&func);
            b.arg(&bptr).arg(&sptr).arg(&optr).arg(&scptr).arg(&n_i32).arg(&k_i32);
            b.launch(cfg).map_err(|e| candle_core::Error::Msg(format!("unswizzle_ampere_w4a4_to_i8_slot_kn: {e:?}")))?;
        }
    }
    Ok((t_kn, t_sc))
}

pub fn unswizzle_ampere_w4a4_to_i8_slot(
    slot: usize,
    b_preswizzled: &Tensor,
    s_grp: &Tensor,
    n: usize,
    k: usize,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use std::sync::{Mutex, OnceLock};
    if n % 8 != 0 || k % 256 != 0 {
        candle_core::bail!("unswizzle_ampere_w4a4_to_i8_into requires N%8==0 and K%256==0, got N={n}, K={k}");
    }
    let slot = slot.min(1);
    static SCRATCH: OnceLock<Mutex<[Option<UnswizzleScratch>; 2]>> = OnceLock::new();
    let lock = SCRATCH.get_or_init(|| Mutex::new([None, None]));
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    let need_nk = n * k;
    let need_n = n;
    let realloc = match guard[slot].as_ref() {
        Some(sc) => sc.cap_nk < need_nk || sc.cap_n < need_n || !sc.i8_buf.device().same_device(b_preswizzled.device()),
        None => true,
    };
    if realloc {
        let cap_nk = need_nk; // grow-on-demand to avoid wasting 90+ MiB VRAM on smaller models (e.g. LTX-2.5 1080p)
        let cap_n = need_n;
        guard[slot] = Some(UnswizzleScratch {
            i8_buf: Tensor::zeros((cap_nk,), DType::U8, b_preswizzled.device())?,
            sc_buf: Tensor::zeros((cap_n,), DType::F32, b_preswizzled.device())?,
            cap_nk,
            cap_n,
        });
    }
    let sc = guard[slot].as_ref().unwrap();
    let t_i8 = sc.i8_buf.narrow(0, 0, need_nk)?.reshape((n, k))?;
    let t_sc = sc.sc_buf.narrow(0, 0, need_n)?.reshape((n, 1))?;

    let bp = b_preswizzled.contiguous()?;
    let sg = s_grp.to_dtype(DType::F16)?.contiguous()?;
    let dev = match bp.device() {
        candle_core::Device::Cuda(c) => c.clone(),
        _ => candle_core::bail!("unswizzle_ampere_w4a4_to_i8_into: CUDA only"),
    };
    let func = dev.get_or_load_custom_func("unswizzle_ampere_w4a4_to_i8", MODULE, ptx_for(&dev)?)?;
    {
        let (bs, bl) = bp.storage_and_layout();
        let bptr = match &*bs { Storage::Cuda(c) => dev_ptr(c, bl)?, _ => unreachable!() };
        let (ss, sl) = sg.storage_and_layout();
        let sptr = match &*ss { Storage::Cuda(c) => dev_ptr(c, sl)?, _ => unreachable!() };
        let (os, ol) = t_i8.storage_and_layout();
        let optr = match &*os { Storage::Cuda(c) => dev_ptr(c, ol)?, _ => unreachable!() };
        let (scs, scl) = t_sc.storage_and_layout();
        let scptr = match &*scs { Storage::Cuda(c) => dev_ptr(c, scl)?, _ => unreachable!() };
        let n_i32 = n as i32;
        let k_i32 = k as i32;
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let stream = dev.cuda_stream();
            let mut b = stream.launch_builder(&func);
            b.arg(&bptr);
            b.arg(&sptr);
            b.arg(&optr);
            b.arg(&scptr);
            b.arg(&n_i32);
            b.arg(&k_i32);
            b.launch(cfg).map_err(|e| candle_core::Error::Msg(format!("unswizzle_ampere_w4a4_to_i8_into: {e:?}")))?;
        }
    }
    Ok((t_i8, t_sc))
}

pub fn unswizzle_ampere_w4a4_to_i8(b_preswizzled: &Tensor, s_grp: &Tensor, n: usize, k: usize) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    if n % 8 != 0 || k % 256 != 0 {
        candle_core::bail!("unswizzle_ampere_w4a4_to_i8 requires N%8==0 and K%256==0, got N={n}, K={k}");
    }
    let bp = b_preswizzled.contiguous()?;
    let sg = s_grp.to_dtype(DType::F16)?.contiguous()?;
    let dev = match bp.device() {
        candle_core::Device::Cuda(c) => c.clone(),
        _ => candle_core::bail!("unswizzle_ampere_w4a4_to_i8: CUDA only"),
    };
    let func = dev.get_or_load_custom_func("unswizzle_ampere_w4a4_to_i8", MODULE, ptx_for(&dev)?)?;
    let t_i8 = Tensor::zeros((n, k), DType::U8, bp.device())?;
    let t_sc = Tensor::zeros((n, 1), DType::F32, bp.device())?;
    {
        let (bs, bl) = bp.storage_and_layout();
        let bptr = match &*bs { Storage::Cuda(c) => dev_ptr(c, bl)?, _ => unreachable!() };
        let (ss, sl) = sg.storage_and_layout();
        let sptr = match &*ss { Storage::Cuda(c) => dev_ptr(c, sl)?, _ => unreachable!() };
        let (os, ol) = t_i8.storage_and_layout();
        let optr = match &*os { Storage::Cuda(c) => dev_ptr(c, ol)?, _ => unreachable!() };
        let (scs, scl) = t_sc.storage_and_layout();
        let scptr = match &*scs { Storage::Cuda(c) => dev_ptr(c, scl)?, _ => unreachable!() };
        let n_i32 = n as i32;
        let k_i32 = k as i32;
        let cfg = LaunchConfig { grid_dim: (n as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            let stream = dev.cuda_stream(); let mut b = stream.launch_builder(&func);
            b.arg(&bptr);
            b.arg(&sptr);
            b.arg(&optr);
            b.arg(&scptr);
            b.arg(&n_i32);
            b.arg(&k_i32);
            b.launch(cfg).map_err(|e| candle_core::Error::Msg(format!("unswizzle_ampere_w4a4_to_i8: {e:?}")))?;
        }
    }
    Ok((t_i8, t_sc))
}

pub fn dequant_sym_w4a4(q: &Tensor, scale: &Tensor, out: DType) -> Result<Tensor> {
    let k = q.dim(1)? * 2;
    let s_f16 = scale.to_dtype(DType::F16)?;
    q.apply_op2_no_bwd(&s_f16, &DequantSymW4A4 { k, out })
}

pub fn dequant_nvfp4(q: &Tensor, block_scale: &Tensor, global: &Tensor, out: DType) -> Result<Tensor> {
    let k = q.dim(1)? * 2;
    q.apply_op3_no_bwd(block_scale, &global.to_dtype(DType::F32)?.reshape(1)?, &DequantNvfp4 { out, k })
}

struct QkNormRope {
    heads: usize,
    head_dim: usize,
    row_stride: usize,
    col_off: usize,
    head_stride: usize,
    rot: usize,
    eps: f32,
    do_norm: bool,
    weight: Option<Tensor>,
    out: DType,
}
impl CustomOp2 for QkNormRope {
    fn name(&self) -> &'static str {
        "qk_norm_rope"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qk_norm_rope: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, cs: &CudaStorage, csl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(csl, "rope table")?;
        let s = xl.shape().dims()[0];
        let dev = x.device().clone();
        let func = dev.get_or_load_custom_func("qk_norm_rope", MODULE, ptx_for(&dev)?)?;
        let n = s * self.heads * self.head_dim;
        let out = alloc_out(&dev, self.out, n)?;
        let (wp, wk, has_w) = match &self.weight {
            Some(w) => {
                let (st, wl) = w.storage_and_layout();
                let p = match &*st {
                    Storage::Cuda(c) => dev_ptr(c, wl)?,
                    _ => candle_core::bail!("weight not on cuda"),
                };
                (p, kind_of(w.dtype())?, 1i32)
            }
            None => (0u64, 0i32, 0i32),
        };
        let (xp, cp, op) = (dev_ptr(x, xl)?, dev_ptr(cs, csl)?, out_ptr(&out)?);
        let xk = kind_of(x.dtype())?;
        let (rs, co, hs) = (self.row_stride as u64, self.col_off as u64, self.head_stride as u64);
        let (dn, eps, rot, ok) = (self.do_norm as i32, self.eps, self.rot as i32, kind_of(self.out)?);
        let (si, hi, di) = (s as i32, self.heads as i32, self.head_dim as i32);
        let threads = self.head_dim.next_multiple_of(32) as u32;
        let cfg = LaunchConfig { grid_dim: ((s * self.heads) as u32, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
        let mut b = func.builder();
        b.arg(&xp).arg(&xk).arg(&rs).arg(&co).arg(&hs).arg(&wp).arg(&wk).arg(&has_w).arg(&dn).arg(&eps).arg(&cp).arg(&rot);
        b.arg(&op).arg(&ok).arg(&si).arg(&hi).arg(&di);
        unsafe { b.launch(cfg) }.w()?;
        Ok((out, Shape::from((s, self.heads, self.head_dim))))
    }
}

/// Rope tables for [`qk_norm_rope`]: `angles` is `[S, rot/2]` (f32) -> `[2, S, rot/2]` cos/sin.
pub fn rope_table(angles: &Tensor) -> Result<Tensor> {
    let a = angles.to_dtype(DType::F32)?;
    Tensor::stack(&[a.cos()?, a.sin()?], 0)?.contiguous()
}

/// Per-head RMSNorm + split-half rope reading heads straight out of a fused projection.
///
/// `x` is a 2-D `[S, row_width]` tensor whose rows hold this tensor's `heads * head_dim` values
/// starting at column `col_off` (e.g. the q part of a fused qkv). Returns contiguous `[S, H, D]`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope(
    x: &Tensor,
    col_off: usize,
    heads: usize,
    head_dim: usize,
    norm: Option<(Option<&Tensor>, f32)>,
    table: Option<&Tensor>,
    rot: usize,
    out: DType,
) -> Result<Tensor> {
    qk_norm_rope_strided(x, col_off, head_dim, heads, head_dim, norm, table, rot, out)
}

/// [`qk_norm_rope`] with an explicit per-head column stride (for per-head interleaved qkv).
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_strided(
    x: &Tensor,
    col_off: usize,
    head_stride: usize,
    heads: usize,
    head_dim: usize,
    norm: Option<(Option<&Tensor>, f32)>,
    table: Option<&Tensor>,
    rot: usize,
    out: DType,
) -> Result<Tensor> {
    if !x.device().is_cuda() {
        return cpu_kernels::qk_norm_rope_strided(
            x, col_off, head_stride, heads, head_dim, norm, table, rot, out,
        );
    }
    let (_, width) = x.dims2()?;
    if x.stride()[1] != 1 || x.stride()[0] != width {
        candle_core::bail!("qk_norm_rope expects a row-contiguous 2-D input");
    }
    let dummy;
    let table = match table {
        Some(t) => t,
        None => {
            dummy = Tensor::zeros((2, 1), DType::F32, x.device())?;
            &dummy
        }
    };
    let (do_norm, weight, eps) = match norm {
        Some((w, eps)) => (true, w.cloned(), eps),
        None => (false, None, 0.0),
    };
    let op = QkNormRope {
        heads,
        head_dim,
        row_stride: width,
        col_off,
        head_stride,
        rot: if table.dims()[0] == 2 && table.rank() == 3 { rot } else { 0 },
        eps,
        do_norm,
        weight,
        out,
    };
    x.apply_op2_no_bwd(table, &op)
}

struct Modulate {
    shift: Tensor,
    idx: Tensor,
}
impl CustomOp2 for Modulate {
    fn name(&self) -> &'static str {
        "modulate"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("modulate: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, sc: &CudaStorage, scl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "modulate x")?;
        need_contig(scl, "modulate scale")?;
        let (s, c) = xl.shape().dims2()?;
        let dev = x.device().clone();
        let func = dev.get_or_load_custom_func("modulate", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), s * c)?;
        let shp = cuda_ptr_of(&self.shift)?;
        let ip = cuda_ptr_of(&self.idx)?;
        let (xp, sp, op) = (dev_ptr(x, xl)?, dev_ptr(sc, scl)?, out_ptr(&out)?);
        let k = kind_of(x.dtype())?;
        let (su, cu) = (s as u64, c as u64);
        let mut b = func.builder();
        b.arg(&xp).arg(&k).arg(&sp).arg(&shp).arg(&ip).arg(&op).arg(&su).arg(&cu);
        unsafe { b.launch(grid_for(s * c)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

pub fn cuda_ptr_of(t: &Tensor) -> Result<u64> {
    let (st, l) = t.storage_and_layout();
    match &*st {
        Storage::Cuda(c) => {
            need_contig(l, "table")?;
            dev_ptr(c, l)
        }
        _ => candle_core::bail!("expected a cuda tensor"),
    }
}

/// `x * (1 + scale[idx]) + shift[idx]` with f32 tables `[R, C]` and u32 per-token `idx` `[S]`.
pub fn modulate(x: &Tensor, scale: &Tensor, shift: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let op = Modulate { shift: shift.contiguous()?, idx: idx.contiguous()? };
    x.contiguous()?.apply_op2_no_bwd(&scale.contiguous()?, &op)
}

struct GateAdd {
    gate: Tensor,
    idx: Tensor,
}
impl CustomOp2 for GateAdd {
    fn name(&self) -> &'static str {
        "gate_add"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("gate_add: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, y: &CudaStorage, yl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "gate_add x")?;
        need_contig(yl, "gate_add y")?;
        let (s, c) = xl.shape().dims2()?;
        let dev = x.device().clone();
        let func = dev.get_or_load_custom_func("gate_add", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), s * c)?;
        let gp = cuda_ptr_of(&self.gate)?;
        let ip = cuda_ptr_of(&self.idx)?;
        let (xp, yp, op) = (dev_ptr(x, xl)?, dev_ptr(y, yl)?, out_ptr(&out)?);
        let k = kind_of(x.dtype())?;
        let (su, cu) = (s as u64, c as u64);
        let mut b = func.builder();
        b.arg(&xp).arg(&yp).arg(&k).arg(&gp).arg(&ip).arg(&op).arg(&su).arg(&cu);
        unsafe { b.launch(grid_for(s * c)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

/// `x + y * gate[idx]` (gated residual accumulate).
pub fn gate_add(x: &Tensor, y: &Tensor, gate: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let op = GateAdd { gate: gate.contiguous()?, idx: idx.contiguous()? };
    x.contiguous()?.apply_op2_no_bwd(&y.to_dtype(x.dtype())?.contiguous()?, &op)
}

/// In-place gated residual accumulate: `x += y * gate[idx]`.
/// `x` can be a narrow contiguous row slice of a larger tensor.
pub fn gate_add_inplace(x: &Tensor, y: &Tensor, gate: &Tensor, idx: &Tensor) -> Result<()> {
    let (s, c) = x.dims2()?;
    let y_cast = y.to_dtype(x.dtype())?.contiguous()?;
    let (st_x, lx) = x.storage_and_layout();
    let (st_y, ly) = y_cast.storage_and_layout();
    need_contig(lx, "gate_add_inplace x")?;
    need_contig(ly, "gate_add_inplace y")?;
    match (&*st_x, &*st_y) {
        (Storage::Cuda(cx), Storage::Cuda(cy)) => {
            let dev = cx.device().clone();
            let func = dev.get_or_load_custom_func("gate_add", MODULE, ptx_for(&dev)?)?;
            let gp = cuda_ptr_of(gate)?;
            let ip = cuda_ptr_of(idx)?;
            let xp = dev_ptr(cx, lx)?;
            let yp = dev_ptr(cy, ly)?;
            let k = kind_of(x.dtype())?;
            let (su, cu) = (s as u64, c as u64);
            let mut b = func.builder();
            b.arg(&xp).arg(&yp).arg(&k).arg(&gp).arg(&ip).arg(&xp).arg(&su).arg(&cu);
            unsafe { b.launch(grid_for(s * c)) }.w()?;
            Ok(())
        }
        _ => candle_core::bail!("gate_add_inplace: cuda only"),
    }
}

struct Act1d {
    fu: Tensor,
    fd: Tensor,
    la: Tensor,
    lb: Tensor,
}
impl CustomOp1 for Act1d {
    fn name(&self) -> &'static str {
        "act1d"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("act1d: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "act1d x")?;
        let (b, c, l) = xl.shape().dims3()?;
        let dev = x.device().clone();
        let func = dev.get_or_load_custom_func("act1d", MODULE, ptx_for(&dev)?)?;
        let n = b * c * l;
        let out = alloc_out(&dev, DType::F32, n)?;
        let (xp, op) = (dev_ptr(x, xl)?, out_ptr(&out)?);
        let (fu, fd, la, lb) = (cuda_ptr_of(&self.fu)?, cuda_ptr_of(&self.fd)?, cuda_ptr_of(&self.la)?, cuda_ptr_of(&self.lb)?);
        let (ci, li, ri) = (c as i32, l as i32, (b * c) as i32);
        let mut bld = func.builder();
        bld.arg(&xp).arg(&fu).arg(&fd).arg(&la).arg(&lb).arg(&op).arg(&ci).arg(&li).arg(&ri);
        unsafe { bld.launch(grid_for(n)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

#[path = "portable/kernels.rs"]
mod cpu_kernels;

/// BigVGAN `Activation1d(SnakeBeta)`: `[B, C, L]` f32, filters `[12]`, log alpha/beta `[C]`.
pub fn act1d(x: &Tensor, up_filter: &Tensor, down_filter: &Tensor, log_alpha: &Tensor, log_beta: &Tensor) -> Result<Tensor> {
    if !x.device().is_cuda() {
        return cpu_kernels::act1d(x, up_filter, down_filter, log_alpha, log_beta);
    }
    let f = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.contiguous();
    let op = Act1d { fu: f(up_filter)?, fd: f(down_filter)?, la: f(log_alpha)?, lb: f(log_beta)? };
    x.to_dtype(DType::F32)?.contiguous()?.apply_op1_no_bwd(&op)
}

// ---------------------------------------------------------------------------------------------
// int8 x int8 -> int32 GEMM (cuBLASLt IMMA), dynamic per-row activation quantization

mod lt {
    use candle_core::cuda_backend::cudarc::cublaslt::{result, sys};
    use std::cell::RefCell;

    pub struct Plan {
        pub desc: sys::cublasLtMatmulDesc_t,
        pub la: sys::cublasLtMatrixLayout_t,
        pub lb: sys::cublasLtMatrixLayout_t,
        pub lc: sys::cublasLtMatrixLayout_t,
        pub algo: sys::cublasLtMatmulAlgo_t,
    }

    pub struct Handle {
        pub h: sys::cublasLtHandle_t,
        pub ws: candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>,
        /// (m, n, k) -> descriptors + chosen algorithm (heuristics are slow, shapes repeat)
        pub plans: std::collections::HashMap<(usize, usize, usize), Plan>,
    }

    thread_local!(pub static H: RefCell<Option<Handle>> = const { RefCell::new(None) });

    pub fn sys_err(e: impl std::fmt::Debug) -> candle_core::Error {
        candle_core::Error::Msg(format!("cublasLt: {e:?}"))
    }
    pub use result::*;
    pub use sys::*;
}

pub const LT_WORKSPACE: usize = 32 << 20;

struct Int8Linear {
    ws: Tensor,
    bias: Option<Tensor>,
    out: DType,
    swiglu: bool,
    /// fused ConvRot rotation of the activations (group 256)
    rotate: bool,
    /// true when weight is stored transposed as [K, N] (uses CUBLAS_OP_N, CUBLAS_OP_N)
    w_transposed: bool,
}

impl CustomOp2 for Int8Linear {
    fn name(&self) -> &'static str {
        "int8_linear"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("int8_linear: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, w: &CudaStorage, wl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        need_contig(xl, "int8_linear x")?;
        need_contig(wl, "int8_linear w")?;
        let (m, k) = xl.shape().dims2()?;
        let (n, k2) = if self.w_transposed {
            let (kk, nn) = wl.shape().dims2()?;
            (nn, kk)
        } else {
            wl.shape().dims2()?
        };
        if k != k2 || k % 4 != 0 {
            candle_core::bail!("int8_linear: bad shapes {m}x{k} @ {n}x{k2} (kn={})", self.w_transposed);
        }
        let dev = x.device().clone();
        let stream = dev.cuda_stream();
        // 1. quantize rows
        let q = unsafe { dev.alloc::<u8>(m * k)? };
        let xs = unsafe { dev.alloc::<f32>(m)? };
        let rot2 = self.rotate && k % 256 == 0 && k / 256 <= 56 && std::env::var("H3_ROT2").map(|v| v != "0").unwrap_or(true);
        let rot = self.rotate && k % 256 == 0 && k / 256 <= 64;
        let quant = dev.get_or_load_custom_func(if rot2 { "quant_rows_i8_rot2_any" } else if rot { "quant_rows_i8_rot" } else { "quant_rows_i8" }, MODULE, ptx_for(&dev)?)?;
        let (qp, _g1) = q.device_ptr(&stream);
        let (sp, _g2) = xs.device_ptr(&stream);
        let xp = dev_ptr(x, xl)?;
        let (xk, ki) = (kind_of(x.dtype())?, k as i32);
        let mut b = quant.builder();
        b.arg(&xp).arg(&xk).arg(&qp).arg(&sp).arg(&ki);
        unsafe { b.launch(LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        // 2. GEMM: D[n, m] (col-major) = W^T(op T on [k, n]) * Xq([k, m])
        let acc = unsafe { dev.alloc::<i32>(m * n)? };
        let (ap, _g3) = acc.device_ptr(&stream);
        let wp = dev_ptr(w, wl)?;
        let cc = crate::attn8::arch_of_device(&candle_core::Device::Cuda(dev.clone())).map(|(_, c)| c).unwrap_or(0);
        if use_dp4a_gemm(cc) {
            if n % 4 != 0 {
                candle_core::bail!("int8_linear dp4a: n must be a multiple of 4, got m={m} n={n} k={k}");
            }
            with_cublas_stream(&dev, |handle| -> Result<()> {
                use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
                let (alpha, beta) = (1i32, 0i32);
                unsafe {
                    let (op_a, lda) = if self.w_transposed {
                        (cb_sys::cublasOperation_t::CUBLAS_OP_N, n as i32)
                    } else {
                        (cb_sys::cublasOperation_t::CUBLAS_OP_T, k as i32)
                    };
                    cb_res::gemm_ex(
                        handle,
                        op_a,
                        cb_sys::cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const i32 as *const std::ffi::c_void,
                        wp as *const std::ffi::c_void,
                        cb_sys::cudaDataType::CUDA_R_8I,
                        lda,
                        qp as *const std::ffi::c_void,
                        cb_sys::cudaDataType::CUDA_R_8I,
                        k as i32,
                        &beta as *const i32 as *const std::ffi::c_void,
                        ap as *mut std::ffi::c_void,
                        cb_sys::cudaDataType::CUDA_R_32I,
                        n as i32,
                        cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                        cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                    .map_err(|e| candle_core::Error::Msg(format!("cublasGemmEx int8 dp4a (m={m}, n={n}, k={k}): {e:?}")))?;
                }
                Ok(())
            })?;
        } else {
        lt::H.with(|cell| -> Result<()> {
            let mut c = cell.borrow_mut();
            if c.is_none() {
                let h = lt::create_handle().map_err(lt::sys_err)?;
                let ws = unsafe { dev.alloc::<u8>(LT_WORKSPACE)? };
                *c = Some(lt::Handle { h, ws, plans: Default::default() });
            }
            let hd = c.as_mut().unwrap();
            unsafe {
                use lt::*;
                if !hd.plans.contains_key(&(m, n, k)) {
                let desc = create_matmul_desc(cublasComputeType_t::CUBLAS_COMPUTE_32I, cudaDataType::CUDA_R_32I).map_err(sys_err)?;
                let opt = candle_core::cuda_backend::cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T;
                set_matmul_desc_attribute(desc, cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA, &opt as *const _ as *const _, std::mem::size_of_val(&opt)).map_err(sys_err)?;
                let la = create_matrix_layout(cudaDataType::CUDA_R_8I, k as u64, n as u64, k as i64).map_err(sys_err)?;
                let lb = create_matrix_layout(cudaDataType::CUDA_R_8I, k as u64, m as u64, k as i64).map_err(sys_err)?;
                let lc = create_matrix_layout(cudaDataType::CUDA_R_32I, n as u64, m as u64, n as i64).map_err(sys_err)?;
                let pref = create_matmul_pref().map_err(sys_err)?;
                let wsz = LT_WORKSPACE as u64;
                set_matmul_pref_attribute(pref, cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz as *const _ as *const _, 8).map_err(sys_err)?;
                let heur = get_matmul_algo_heuristic(hd.h, desc, la, lb, lc, lc, pref).map_err(sys_err)?;
                let _ = destroy_matmul_pref(pref);
                hd.plans.insert((m, n, k), Plan { desc, la, lb, lc, algo: heur.algo });
                }
                let Plan { desc, la, lb, lc, algo } = &hd.plans[&(m, n, k)];
                let (desc, la, lb, lc) = (*desc, *la, *lb, *lc);
                let (alpha, beta) = (1i32, 0i32);
                let (wsp, _g4) = hd.ws.device_ptr(&stream);
                let r = matmul(
                    hd.h,
                    desc,
                    &alpha as *const _ as *const _,
                    &beta as *const _ as *const _,
                    wp as *const _,
                    la,
                    qp as *const _,
                    lb,
                    ap as *const _,
                    lc,
                    ap as *mut _,
                    lc,
                    algo,
                    wsp as *mut _,
                    LT_WORKSPACE,
                    stream.cu_stream() as _,
                );
                r.map_err(sys_err)?;
            }
            Ok(())
        })?;
        }
        // 3. scale + bias (+ swiglu) -> out
        let n_out = if self.swiglu { n / 2 } else { n };
        let out = alloc_out(&dev, self.out, m * n_out)?;
        let op = out_ptr(&out)?;
        let ep = dev.get_or_load_custom_func(if self.swiglu { "int8_epilogue_swiglu" } else { "int8_epilogue" }, MODULE, ptx_for(&dev)?)?;
        let wsp = cuda_ptr_of(&self.ws)?;
        let per_row = (self.ws.elem_count() == n && n > 1) as i32;
        let (bp, hb) = match &self.bias {
            Some(t) => (cuda_ptr_of(t)?, 1i32),
            None => (0u64, 0i32),
        };
        let (mu, nu, ok) = (m as u64, n_out as u64, kind_of(self.out)?);
        let mut b = ep.builder();
        b.arg(&ap).arg(&sp).arg(&wsp).arg(&per_row).arg(&bp).arg(&hb).arg(&op).arg(&ok).arg(&mu).arg(&nu);
        if n_out % 4 != 0 {
            candle_core::bail!("int8_linear: output width must be a multiple of 4");
        }
        let cfg = LaunchConfig { grid_dim: ((n_out / 4).div_ceil(256) as u32, m as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.w()?;
        drop((_g1, _g2, _g3));
        Ok((out, Shape::from((m, n_out))))
    }
}

/// `x @ dequant(w)^T + bias` on int8 tensor cores: x `[M, K]` is quantized per row on the fly,
/// `w` is the stored int8 weight `[N, K]` (U8 bytes) with f32 `scale` (`[N, 1]` or scalar).
pub fn int8_linear(x: &Tensor, w: &Tensor, scale: &Tensor, bias: Option<&Tensor>, out: DType) -> Result<Tensor> {
    int8_linear_ex(x, w, scale, bias, out, false, false)
}

/// Whether [`int8_linear_ex`] can fuse the ConvRot rotation for an input width.
/// Off by default: the block-per-row butterfly is slower than the separate rotation GEMM on
/// RTX 4090 (`H3_FUSED_ROT=1` to try it).
#[inline]
fn fuse_rotation_shape_ok(k: usize, group: usize) -> bool {
    group == 256 && k % 256 == 0 && k / 256 <= 64
}

fn fused_rot_override() -> Option<bool> {
    static OV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *OV.get_or_init(|| match std::env::var("H3_FUSED_ROT").ok().as_deref().map(str::trim) {
        Some("1") | Some("true") | Some("on") => Some(true),
        Some("0") | Some("false") | Some("off") => Some(false),
        _ => None,
    })
}

pub(crate) fn fused_rot_policy(is_cuda: bool, cc: Option<i32>, ov: Option<bool>) -> bool {
    match ov {
        Some(v) => v && is_cuda,
        None => is_cuda && cc.map_or(false, |c| c < 75 && use_dp4a_gemm(c)),
    }
}

pub fn can_fuse_rotation(k: usize, group: usize) -> bool {
    fuse_rotation_shape_ok(k, group) && fused_rot_override().unwrap_or(false)
}

/// Device-aware ConvRot fusion with optional per-model override (DEF-415).
pub fn can_fuse_rotation_dev_opt(dev: &candle_core::Device, k: usize, group: usize, ov: Option<bool>) -> bool {
    if !fuse_rotation_shape_ok(k, group) {
        return false;
    }
    let is_cuda = dev.is_cuda();
    let cc = if is_cuda { crate::attn8::arch_of_device(dev).map(|(_, c)| c) } else { None };
    fused_rot_policy(is_cuda, cc, ov.or_else(fused_rot_override))
}

/// Device-aware ConvRot fusion: auto-enabled on Pascal/Turing cc < 75 (sm_61), off by default on sm_75+.
/// FlashAttention requires sm_80+; reject Pascal/Turing (cc < 80) so candle-flash-attn never corrupts output.
pub fn supports_flash_attn(dev: &candle_core::Device) -> bool {
    dev.is_cuda() && crate::attn8::arch_of_device(dev).map_or(false, |(_, c)| c >= 80)
}

pub fn can_fuse_rotation_dev(dev: &candle_core::Device, k: usize, group: usize) -> bool {
    can_fuse_rotation_dev_opt(dev, k, group, None)
}

/// [`int8_linear`], optionally rotating activations (ConvRot, group 256) inside the quantizer and
/// following with a fused `silu(first half) * second half`.
pub fn int8_linear_ex(x: &Tensor, w: &Tensor, scale: &Tensor, bias: Option<&Tensor>, out: DType, swiglu: bool, rotate: bool) -> Result<Tensor> {
    int8_linear_ex_opt(x, w, scale, bias, out, swiglu, rotate, false)
}

pub fn int8_linear_ex_opt(x: &Tensor, w: &Tensor, scale: &Tensor, bias: Option<&Tensor>, out: DType, swiglu: bool, rotate: bool, w_transposed: bool) -> Result<Tensor> {
    let op = Int8Linear {
        rotate,
        swiglu,
        w_transposed,
        ws: scale.to_dtype(DType::F32)?.flatten_all()?.contiguous()?,
        bias: bias.map(|b| b.to_dtype(DType::F32).and_then(|b| b.contiguous())).transpose()?,
        out,
    };
    x.contiguous()?.apply_op2_no_bwd(&w.contiguous()?, &op)
}

/// Pre-quantized INT8 activation cache (strictly scoped to cc < 75 __dp4a reuse).
pub struct PrequantI8 {
    pub(crate) q: candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>,
    pub(crate) xs: candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>,
    pub m: usize,
    pub k: usize,
    pub rotate: bool,
    dev: candle_core::CudaDevice,
}

/// Enable pre-quantized INT8 reuse only on Pascal/Turing cc < 75 (__dp4a), leaving sm_80+ untouched.
pub fn can_use_prequant_i8(dev: &candle_core::Device) -> bool {
    crate::attn8::arch_of_device(dev).map(|(_, cc)| cc < 75 && use_dp4a_gemm(cc)).unwrap_or(false)
}

/// Quantize a 2D CUDA tensor `[M, K]` once (optionally with fused ConvRot) for reuse across projections.
pub fn quantize_i8_for_linear(x: &Tensor, rotate: bool) -> Result<PrequantI8> {
    let x = x.contiguous()?;
    let (m, k) = x.dims2()?;
    if k % 4 != 0 {
        candle_core::bail!("quantize_i8_for_linear requires k % 4 == 0, got k={k}");
    }
    let (storage, layout) = x.storage_and_layout();
    let Storage::Cuda(cs) = &*storage else {
        candle_core::bail!("quantize_i8_for_linear requires CUDA tensor");
    };
    let dev = cs.device().clone();
    let cc = crate::attn8::arch_of_device(x.device()).map(|(_, c)| c).unwrap_or(0);
    if !(cc < 75 && use_dp4a_gemm(cc)) {
        candle_core::bail!("quantize_i8_for_linear restricted to cc < 75 (__dp4a), got cc={cc}");
    }
    let x_ptr = dev_ptr(cs, layout)?;
    let xk = kind_of(x.dtype())?;
    let (q, xs) = quant_rows_raw(&dev, x_ptr, xk, m, k, rotate)?;
    Ok(PrequantI8 { q, xs, m, k, rotate, dev })
}

struct Int8LinearPrequant<'a> {
    pq: &'a PrequantI8,
    ws: Tensor,
    bias: Option<Tensor>,
    out: DType,
    w_transposed: bool,
}

impl<'a> CustomOp1 for Int8LinearPrequant<'a> {
    fn name(&self) -> &'static str { "int8_linear_prequant" }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("int8_linear_prequant: cuda only")
    }
    fn cuda_fwd(&self, w: &CudaStorage, wl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        need_contig(wl, "int8_linear_prequant w")?;
        let (n, k2) = if self.w_transposed {
            let (kk, nn) = wl.shape().dims2()?;
            (nn, kk)
        } else {
            wl.shape().dims2()?
        };
        let (m, k) = (self.pq.m, self.pq.k);
        if k != k2 || k % 4 != 0 || n % 4 != 0 {
            candle_core::bail!("int8_linear_prequant: bad shapes {m}x{k} @ {n}x{k2} (kn={})", self.w_transposed);
        }
        let dev = &self.pq.dev;
        let stream = dev.cuda_stream();
        let acc = unsafe { dev.alloc::<i32>(m * n)? };
        let (qp, _g1) = self.pq.q.device_ptr(&stream);
        let (sp, _g2) = self.pq.xs.device_ptr(&stream);
        let (ap, _g3) = acc.device_ptr(&stream);
        let wp = dev_ptr(w, wl)?;
        with_cublas_stream(dev, |handle| -> Result<()> {
            use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
            let (alpha, beta) = (1i32, 0i32);
            unsafe {
                let (op_a, lda) = if self.w_transposed {
                    (cb_sys::cublasOperation_t::CUBLAS_OP_N, n as i32)
                } else {
                    (cb_sys::cublasOperation_t::CUBLAS_OP_T, k as i32)
                };
                cb_res::gemm_ex(
                    handle,
                    op_a,
                    cb_sys::cublasOperation_t::CUBLAS_OP_N,
                    n as i32, m as i32, k as i32,
                    &alpha as *const i32 as *const std::ffi::c_void,
                    wp as *const std::ffi::c_void, cb_sys::cudaDataType::CUDA_R_8I, lda,
                    qp as *const std::ffi::c_void, cb_sys::cudaDataType::CUDA_R_8I, k as i32,
                    &beta as *const i32 as *const std::ffi::c_void,
                    ap as *mut std::ffi::c_void, cb_sys::cudaDataType::CUDA_R_32I, n as i32,
                    cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                    cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                ).map_err(|e| candle_core::Error::Msg(format!("cublasGemmEx int8 prequant: {e:?}")))?;
            }
            Ok(())
        })?;
        let out = alloc_out(dev, self.out, m * n)?;
        let op = out_ptr(&out)?;
        let ep = dev.get_or_load_custom_func("int8_epilogue", MODULE, ptx_for(dev)?)?;
        let wsp = cuda_ptr_of(&self.ws)?;
        let per_row = (self.ws.elem_count() == n && n > 1) as i32;
        let (bp, hb) = match &self.bias {
            Some(t) => (cuda_ptr_of(t)?, 1i32),
            None => (0u64, 0i32),
        };
        let (mu, nu, ok) = (m as u64, n as u64, kind_of(self.out)?);
        let mut b = ep.builder();
        b.arg(&ap).arg(&sp).arg(&wsp).arg(&per_row).arg(&bp).arg(&hb).arg(&op).arg(&ok).arg(&mu).arg(&nu);
        let cfg = LaunchConfig { grid_dim: ((n / 4).div_ceil(256) as u32, m as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { b.launch(cfg) }.w()?;
        drop((_g1, _g2, _g3));
        Ok((out, Shape::from((m, n))))
    }
}

/// Scaled-F16 resident tensor (`half(x / scale)` + scalar `scale`), zero-NaN for cc < 75.
pub struct ScaledF16 {
    pub data: Tensor,
    pub scale: f32,
}

struct ScaledF16PackOp { inv_scale: f32 }
impl CustomOp1 for ScaledF16PackOp {
    fn name(&self) -> &'static str { "scaled_f16_pack" }
    fn cpu_fwd(&self, st: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let s = st.as_slice::<f32>()?;
        let st_i = l.start_offset();
        let n = l.shape().elem_count();
        let inv = self.inv_scale;
        let out: Vec<half::f16> = s[st_i..st_i + n].iter().map(|&v| half::f16::from_f32((v * inv).clamp(-65504.0, 65504.0))).collect();
        Ok((CpuStorage::F16(out), l.shape().clone()))
    }
    fn cuda_fwd(&self, st: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        let dev = st.device();
        let n = l.shape().elem_count();
        let inp_ptr = dev_ptr(st, l)?;
        let out = alloc_out(dev, DType::F16, n)?;
        let out_ptr = out_ptr(&out)?;
        let func = dev.get_or_load_custom_func("scaled_f16_pack", MODULE, ptx_for(dev)?)?;
        let blocks = (n.div_ceil(4).div_ceil(256)).clamp(1, 4096) as u32;
        let nu = n as u64;
        let mut b = func.builder();
        b.arg(&inp_ptr).arg(&out_ptr).arg(&self.inv_scale).arg(&nu);
        unsafe { b.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        Ok((out, l.shape().clone()))
    }
}

struct ScaledF16UnpackOp { scale: f32 }
impl CustomOp1 for ScaledF16UnpackOp {
    fn name(&self) -> &'static str { "scaled_f16_unpack" }
    fn cpu_fwd(&self, st: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let s = st.as_slice::<half::f16>()?;
        let st_i = l.start_offset();
        let n = l.shape().elem_count();
        let sc = self.scale;
        let out: Vec<f32> = s[st_i..st_i + n].iter().map(|&h| h.to_f32() * sc).collect();
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }
    fn cuda_fwd(&self, st: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
        let dev = st.device();
        let n = l.shape().elem_count();
        let inp_ptr = dev_ptr(st, l)?;
        let out = alloc_out(dev, DType::F32, n)?;
        let out_ptr = out_ptr(&out)?;
        let func = dev.get_or_load_custom_func("scaled_f16_unpack", MODULE, ptx_for(dev)?)?;
        let blocks = (n.div_ceil(4).div_ceil(256)).clamp(1, 4096) as u32;
        let nu = n as u64;
        let mut b = func.builder();
        b.arg(&inp_ptr).arg(&out_ptr).arg(&self.scale).arg(&nu);
        unsafe { b.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        Ok((out, l.shape().clone()))
    }
}

/// Compress F32 tensor to ScaledF16 (`s = (max_abs / 32768.0).max(1e-6)`), halving VRAM without NaN.
pub fn to_scaled_f16(t: &Tensor) -> Result<ScaledF16> {
    if t.dtype() != DType::F32 {
        candle_core::bail!("to_scaled_f16 requires F32 tensor, got {:?}", t.dtype());
    }
    let t = t.contiguous()?;
    let n = t.elem_count();
    if n == 0 {
        return Ok(ScaledF16 { data: t.to_dtype(DType::F16)?, scale: 1.0 });
    }
    let max_abs: f32 = {
        use candle_core::cuda_backend::cudarc::driver::DevicePtrMut;
        let (storage, layout) = t.storage_and_layout();
        match &*storage {
            Storage::Cuda(cs) => {
                let dev = cs.device();
                let inp_ptr = dev_ptr(cs, layout)?;
                let mut max_bits = dev.alloc_zeros::<u32>(1)?;
                let func = dev.get_or_load_custom_func("scaled_f16_max_abs", MODULE, ptx_for(dev)?)?;
                let blocks = (n.div_ceil(4).div_ceil(256)).clamp(1, 1024) as u32;
                let nu = n as u64;
                let stream = dev.cuda_stream();
                {
                    let (mp, _g) = max_bits.device_ptr_mut(&stream);
                    let mut b = func.builder();
                    b.arg(&inp_ptr).arg(&mp).arg(&nu);
                    unsafe { b.launch(LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
                }
                let bits = dev.clone_dtoh(&max_bits)?[0];
                f32::from_bits(bits)
            }
            Storage::Cpu(cpu) => {
                let s = cpu.as_slice::<f32>()?;
                let st_i = layout.start_offset();
                s[st_i..st_i + n].iter().fold(0.0f32, |acc, &v| { let a = v.abs(); if a.is_finite() && a > acc { a } else { acc } })
            }
            _ => candle_core::bail!("to_scaled_f16 unsupported backend"),
        }
    };
    let scale = if max_abs.is_finite() { (max_abs / 32768.0f32).max(1e-6f32) } else { 1.0f32 };
    let data = t.apply_op1_no_bwd(&ScaledF16PackOp { inv_scale: 1.0f32 / scale })?;
    Ok(ScaledF16 { data, scale })
}

/// Unpack ScaledF16 tensor back to full F32.
pub fn from_scaled_f16(sf: &ScaledF16) -> Result<Tensor> {
    if sf.data.dtype() != DType::F16 {
        candle_core::bail!("from_scaled_f16 requires F16, got {:?}", sf.data.dtype());
    }
    let data = sf.data.contiguous()?;
    if data.elem_count() == 0 {
        return data.to_dtype(DType::F32);
    }
    data.apply_op1_no_bwd(&ScaledF16UnpackOp { scale: sf.scale })
}

/// Execute INT8 linear projection reusing pre-quantized activation `pq` (cc < 75 only).
pub fn int8_linear_prequant(pq: &PrequantI8, w: &Tensor, scale: &Tensor, bias: Option<&Tensor>, out: DType) -> Result<Tensor> {
    int8_linear_prequant_opt(pq, w, scale, bias, out, false)
}

pub fn int8_linear_prequant_opt(pq: &PrequantI8, w: &Tensor, scale: &Tensor, bias: Option<&Tensor>, out: DType, w_transposed: bool) -> Result<Tensor> {
    let op = Int8LinearPrequant {
        pq,
        w_transposed,
        ws: scale.to_dtype(DType::F32)?.flatten_all()?.contiguous()?,
        bias: bias.map(|b| b.to_dtype(DType::F32).and_then(|b| b.contiguous())).transpose()?,
        out,
    };
    w.contiguous()?.apply_op1_no_bwd(&op)
}

/// Keep freed device memory in the stream-ordered pool instead of returning it to the driver on
/// every synchronization (the default threshold of 0 makes large per-layer buffers re-allocate).
pub fn keep_pool_memory(dev: &candle_core::Device) {
    use candle_core::cuda_backend::cudarc::driver::sys;
    if let candle_core::Device::Cuda(c) = dev {
        let ctx = c.cuda_stream().context().clone();
        unsafe {
            let mut pool = std::mem::MaybeUninit::uninit();
            if sys::cuDeviceGetDefaultMemPool(pool.as_mut_ptr(), ctx.cu_device()) == sys::CUresult::CUDA_SUCCESS {
                let mut thr: u64 = u64::MAX;
                let _ = sys::cuMemPoolSetAttribute(pool.assume_init(), sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD, &mut thr as *mut u64 as *mut _);
            }
        }
    }
}

/// Return pooled-but-free device memory to the driver (before measuring free VRAM).
pub fn trim_pool() {
    use candle_core::cuda_backend::cudarc::driver::sys;
    unsafe {
        let mut dev = 0;
        if sys::cuCtxGetDevice(&mut dev) != sys::CUresult::CUDA_SUCCESS {
            return;
        }
        let _ = sys::cuCtxSynchronize();
        let mut pool = std::mem::MaybeUninit::uninit();
        if sys::cuDeviceGetDefaultMemPool(pool.as_mut_ptr(), dev) == sys::CUresult::CUDA_SUCCESS {
            let _ = sys::cuMemPoolTrimTo(pool.assume_init(), 0);
        }
    }
}

/// Quantize a row-major `[m, k]` activation (raw device pointer, dtype `kind`) to int8 rows + f32
/// per-row scales, optionally with the fused ConvRot rotation.
pub(crate) fn quant_rows_raw(
    dev: &candle_core::CudaDevice,
    x_ptr: u64,
    kind_code: i32,
    m: usize,
    k: usize,
    rotate: bool,
) -> Result<(candle_core::cuda_backend::cudarc::driver::CudaSlice<u8>, candle_core::cuda_backend::cudarc::driver::CudaSlice<f32>)> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let stream = dev.cuda_stream();
    let q = unsafe { dev.alloc::<u8>(m * k)? };
    let xs = unsafe { dev.alloc::<f32>(m)? };
    let rot2 = rotate && k % 256 == 0 && k / 256 <= 56;
    let name = if rot2 { "quant_rows_i8_rot2_any" } else if rotate { "quant_rows_i8_rot" } else { "quant_rows_i8" };
    let f = dev.get_or_load_custom_func(name, MODULE, ptx_for(&dev)?)?;
    {
        let (qp, _a) = q.device_ptr(&stream);
        let (sp, _b) = xs.device_ptr(&stream);
        let ki = k as i32;
        let mut b = f.builder();
        b.arg(&x_ptr).arg(&kind_code).arg(&qp).arg(&sp).arg(&ki);
        unsafe { b.launch(LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }
    Ok((q, xs))
}

pub(crate) fn raw_ptr(st: &CudaStorage, l: &Layout) -> Result<u64> {
    dev_ptr(st, l)
}

pub(crate) fn kind_code(dt: DType) -> Result<i32> {
    kind_of(dt)
}

struct RmsModulate {
    w: Tensor,
    eps: f32,
    shift: Tensor,
    idx: Tensor,
}
impl CustomOp2 for RmsModulate {
    fn name(&self) -> &'static str {
        "rms_modulate"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("rms_modulate: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, sc: &CudaStorage, scl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "rms_modulate x")?;
        let (s, c) = xl.shape().dims2()?;
        let dev = x.device().clone();
        let f = dev.get_or_load_custom_func("rms_modulate", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), s * c)?;
        let (xp, sp, op) = (dev_ptr(x, xl)?, dev_ptr(sc, scl)?, out_ptr(&out)?);
        let (wp, shp, ip) = (cuda_ptr_of(&self.w)?, cuda_ptr_of(&self.shift)?, cuda_ptr_of(&self.idx)?);
        let (k, ci, eps) = (kind_of(x.dtype())?, c as i32, self.eps);
        let mut b = f.builder();
        b.arg(&xp).arg(&k).arg(&wp).arg(&eps).arg(&sp).arg(&shp).arg(&ip).arg(&op).arg(&ci);
        unsafe { b.launch(LaunchConfig { grid_dim: (s as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

/// `modulate(rms_norm(x, w, eps), scale, shift, idx)` in one pass.
pub fn rms_modulate(x: &Tensor, w: &Tensor, eps: f32, scale: &Tensor, shift: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let op = RmsModulate { w: w.to_dtype(x.dtype())?.contiguous()?, eps, shift: shift.contiguous()?, idx: idx.contiguous()? };
    x.contiguous()?.apply_op2_no_bwd(&scale.contiguous()?, &op)
}

/// In-place RMSNorm + Modulate: .
pub fn rms_modulate_inplace(x: &Tensor, w: &Tensor, eps: f32, scale: &Tensor, shift: &Tensor, idx: &Tensor) -> Result<()> {
    let (s, c) = x.dims2()?;
    let (st_x, lx) = x.storage_and_layout();
    need_contig(lx, "rms_modulate_inplace x")?;
    match &*st_x {
        Storage::Cuda(cx) => {
            let dev = cx.device().clone();
            let f = dev.get_or_load_custom_func("rms_modulate", MODULE, ptx_for(&dev)?)?;
            let xp = dev_ptr(cx, lx)?;
            let wp = cuda_ptr_of(&w.to_dtype(x.dtype())?.contiguous()?)?;
            let sp = cuda_ptr_of(&scale.contiguous()?)?;
            let shp = cuda_ptr_of(&shift.contiguous()?)?;
            let ip = cuda_ptr_of(&idx.contiguous()?)?;
            let (k, ci) = (kind_of(x.dtype())?, c as i32);
            let mut b = f.builder();
            b.arg(&xp).arg(&k).arg(&wp).arg(&eps).arg(&sp).arg(&shp).arg(&ip).arg(&xp).arg(&ci);
            unsafe { b.launch(LaunchConfig { grid_dim: (s as u32, 1, 1), block_dim: (512, 1, 1), shared_mem_bytes: 0 }) }.w()?;
            Ok(())
        }
        _ => candle_core::bail!("rms_modulate_inplace: cuda only"),
    }
}

// ---------------------------------------------------------------------------------------------
// latent upscaler kernels (see `upscaler.rs`); tensors are frames-first `[T, C, H, W]`.

const GN_SPLIT: usize = 64;

struct GroupNormSilu {
    groups: usize,
    eps: f32,
}
impl CustomOp3 for GroupNormSilu {
    fn name(&self) -> &'static str {
        "group_norm_silu"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("group_norm_silu: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, g: &CudaStorage, gl: &Layout, b: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
        use candle_core::cuda_backend::cudarc::driver::DevicePtr;
        need_contig(xl, "group_norm x")?;
        need_contig(gl, "group_norm gamma")?;
        need_contig(bl, "group_norm beta")?;
        let (t, c, h, w) = xl.shape().dims4()?;
        let s = h * w;
        if c % self.groups != 0 {
            candle_core::bail!("group_norm: {c} channels not divisible by {} groups", self.groups);
        }
        let dev = x.device().clone();
        let n = t * c * s;
        let part = unsafe { dev.alloc::<f64>(2 * self.groups * GN_SPLIT)? };
        let mr = unsafe { dev.alloc::<f32>(2 * self.groups)? };
        let out = alloc_out(&dev, x.dtype(), n)?;
        let stream = dev.cuda_stream();
        let (pp, mp) = (part.device_ptr(&stream).0, mr.device_ptr(&stream).0);
        let (xp, gp, bp, op) = (dev_ptr(x, xl)?, dev_ptr(g, gl)?, dev_ptr(b, bl)?, out_ptr(&out)?);
        let (tu, cu, su, grp, split, k) = (t as u64, c as u64, s as u64, self.groups as i32, GN_SPLIT as i32, kind_of(x.dtype())?);
        let f_part = dev.get_or_load_custom_func("gn_partial", MODULE, ptx_for(&dev)?)?;
        let mut bd = f_part.builder();
        bd.arg(&xp).arg(&k).arg(&tu).arg(&cu).arg(&su).arg(&grp).arg(&split).arg(&pp);
        let cfg = LaunchConfig { grid_dim: ((self.groups * GN_SPLIT) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        unsafe { bd.launch(cfg) }.w()?;
        let f_fin = dev.get_or_load_custom_func("gn_final", MODULE, ptx_for(&dev)?)?;
        let per = (t * (c / self.groups) * s) as f64;
        let mut bd = f_fin.builder();
        bd.arg(&pp).arg(&grp).arg(&split).arg(&per).arg(&self.eps).arg(&mp);
        unsafe { bd.launch(grid_for(self.groups)) }.w()?;
        let f_app = dev.get_or_load_custom_func("gn_silu", MODULE, ptx_for(&dev)?)?;
        let mut bd = f_app.builder();
        bd.arg(&xp).arg(&k).arg(&tu).arg(&cu).arg(&su).arg(&grp).arg(&mp).arg(&gp).arg(&bp).arg(&op);
        unsafe { bd.launch(grid_for(n)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

/// `silu(group_norm(x) * gamma + beta)` on frames-first `x [T, C, H, W]`: `groups` groups of
/// contiguous channels, statistics over all frames and pixels of a group (3D GroupNorm, as in the
/// reference's `nn.GroupNorm` on `[1, C, T, H, W]`). `gamma`/`beta` are f32 `[C]`.
pub fn group_norm_silu(x: &Tensor, gamma: &Tensor, beta: &Tensor, groups: usize, eps: f32) -> Result<Tensor> {
    x.contiguous()?.apply_op3_no_bwd(&gamma.contiguous()?, &beta.contiguous()?, &GroupNormSilu { groups, eps })
}

struct DwTime;
impl CustomOp3 for DwTime {
    fn name(&self) -> &'static str {
        "dw_time"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("dw_time: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, w: &CudaStorage, wl: &Layout, b: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "dw_time x")?;
        need_contig(wl, "dw_time w")?;
        need_contig(bl, "dw_time b")?;
        let (t, c, h, wd) = xl.shape().dims4()?;
        let k = wl.shape().dims2()?.1;
        let dev = x.device().clone();
        let n = t * c * h * wd;
        let func = dev.get_or_load_custom_func("dw_time", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), n)?;
        let (xp, wp, bp, op) = (dev_ptr(x, xl)?, dev_ptr(w, wl)?, dev_ptr(b, bl)?, out_ptr(&out)?);
        let (kind, tu, cu, su, ki) = (kind_of(x.dtype())?, t as u64, c as u64, (h * wd) as u64, k as i32);
        let mut bd = func.builder();
        bd.arg(&xp).arg(&kind).arg(&wp).arg(&bp).arg(&op).arg(&tu).arg(&cu).arg(&su).arg(&ki);
        unsafe { bd.launch(grid_for(n)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

/// Depthwise conv over the frame axis of `x [T, C, H, W]`: `w` f32 `[C, K]`, `b` f32 `[C]`, zero padded.
pub fn dw_time(x: &Tensor, w: &Tensor, b: &Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op3_no_bwd(&w.contiguous()?, &b.contiguous()?, &DwTime)
}

struct BilinearHw {
    ho: usize,
    wo: usize,
}
impl CustomOp1 for BilinearHw {
    fn name(&self) -> &'static str {
        "bilinear_hw"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("bilinear_hw: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "bilinear x")?;
        let (t, c, h, w) = xl.shape().dims4()?;
        let dev = x.device().clone();
        let n = t * c * self.ho * self.wo;
        let func = dev.get_or_load_custom_func("bilinear_hw", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), n)?;
        let (xp, op) = (dev_ptr(x, xl)?, out_ptr(&out)?);
        let (kind, planes, hi, wi, ho, wo) = (kind_of(x.dtype())?, (t * c) as u64, h as i32, w as i32, self.ho as i32, self.wo as i32);
        let mut bd = func.builder();
        bd.arg(&xp).arg(&kind).arg(&op).arg(&planes).arg(&hi).arg(&wi).arg(&ho).arg(&wo);
        unsafe { bd.launch(grid_for(n)) }.w()?;
        Ok((out, Shape::from((t, c, self.ho, self.wo))))
    }
}

/// Bilinear resize (PyTorch `align_corners=False`) of the last two dims of `x [T, C, H, W]`.
pub fn bilinear_hw(x: &Tensor, ho: usize, wo: usize) -> Result<Tensor> {
    x.contiguous()?.apply_op1_no_bwd(&BilinearHw { ho, wo })
}


struct W4A4Scratch {
    a_packed: candle_core::cuda_backend::cudarc::driver::CudaSlice<u32>,
    s_x: candle_core::cuda_backend::cudarc::driver::CudaSlice<half::f16>,
    cap_u32: usize,
    cap_f16: usize,
}

thread_local! {
    static W4A4_SCRATCH: std::cell::RefCell<Option<W4A4Scratch>> = const { std::cell::RefCell::new(None) };
}

fn with_w4a4_scratch<F, R>(
    dev: &candle_core::CudaDevice,
    need_u32: usize,
    need_f16: usize,
    f: F,
) -> Result<R>
where
    F: FnOnce(u64, u64) -> Result<R>,
{
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    W4A4_SCRATCH.with(|cell| {
        let mut borrow = cell.borrow_mut();
        let realloc = borrow
            .as_ref()
            .map(|s| s.cap_u32 < need_u32 || s.cap_f16 < need_f16)
            .unwrap_or(true);
        if realloc {
            let cap_u32 = need_u32.max(8192 * (14336 / 8));
            let cap_f16 = need_f16.max(8192 * (14336 / 256));
            let a_packed = unsafe { dev.alloc::<u32>(cap_u32)? };
            let s_x = unsafe { dev.alloc::<half::f16>(cap_f16)? };
            *borrow = Some(W4A4Scratch {
                a_packed,
                s_x,
                cap_u32,
                cap_f16,
            });
        }
        let s = borrow.as_ref().unwrap();
        let stream = dev.cuda_stream();
        let (ap, _ga) = s.a_packed.device_ptr(&stream);
        let (sxp, _gs) = s.s_x.device_ptr(&stream);
        f(ap, sxp)
    })
}

struct GemmW4A4Preswizzled {
    out_features: usize,
    fused_convrot: bool,
}
impl CustomOp3 for GemmW4A4Preswizzled {
    fn name(&self) -> &'static str {
        "gemm_w4a4_preswizzled"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("gemm_w4a4_preswizzled: cuda only")
    }
    fn cuda_fwd(
        &self,
        x: &CudaStorage,
        xl: &Layout,
        w: &CudaStorage,
        wl: &Layout,
        ws: &CudaStorage,
        wsl: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "w4a4 x")?;
        need_contig(wl, "w4a4 w")?;
        need_contig(wsl, "w4a4 ws")?;
        let (m, k) = xl.shape().dims2()?;
        let n = self.out_features;
        if n % 8 != 0 || k % 256 != 0 {
            candle_core::bail!("gemm_w4a4_preswizzled requires N to be a multiple of 8 and K to be a multiple of 256 (got N={n}, K={k})");
        }
        let dev = x.device().clone();
        let (_, cc) = crate::attn8::arch_of(&dev)?;
        if cc < 80 {
            candle_core::bail!("gemm_w4a4_preswizzled requires sm_80+ (detected cc={cc}); use GGUF (Q2_K/Q3_K_M) on Pascal");
        }

        let ptx_code = ptx_for(&dev)?;
        let quant_func = if self.fused_convrot {
            "quant_act_w4a4_group256_fused_convrot"
        } else {
            "quant_act_w4a4_group256"
        };
        let f_quant = dev.get_or_load_custom_func(quant_func, MODULE, ptx_code)?;
        let f_gemm = dev.get_or_load_custom_func("ampere_w4a4_group256_gemm_sm86", MODULE, ptx_code)?;

        let y_out = alloc_out(&dev, DType::BF16, m * n)?;

        let xp = dev_ptr(x, xl)?;
        let wp = dev_ptr(w, wl)?;
        let swp = dev_ptr(ws, wsl)?;
        let yp = out_ptr(&y_out)?;

        with_w4a4_scratch(&dev, m * (k / 8), m * (k / 256), |ap, sxp| {
            let num_groups = (k / 256) as u32;
            let total_groups = (m as u32) * num_groups;
            let threads = 256u32;
            let blocks = (total_groups * 32).div_ceil(threads);
            let mut bld_quant = f_quant.builder();
            let (mi, ki) = (m as i32, k as i32);
            bld_quant.arg(&xp).arg(&ap).arg(&sxp).arg(&mi).arg(&ki);
            let cfg_quant = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (threads, 1, 1), shared_mem_bytes: 0 };
            unsafe { bld_quant.launch(cfg_quant) }.w()?;

            let grid_x = ((n + 63) / 64) as u32;
            let grid_y = ((m + 63) / 64) as u32;
            let ni = n as i32;
            let mut bld_gemm = f_gemm.builder();
            bld_gemm.arg(&ap).arg(&wp).arg(&sxp).arg(&swp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);
            let cfg_gemm = LaunchConfig { grid_dim: (grid_x, grid_y, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { bld_gemm.launch(cfg_gemm) }.w()?;
            Ok(())
        })?;

        Ok((y_out, Shape::from((m, n))))
    }
}

pub fn gemm_w4a4_preswizzled(
    x: &Tensor,
    w: &Tensor,
    ws: &Tensor,
    bias: Option<&Tensor>,
    out_features: usize,
    fused_convrot: bool,
) -> Result<Tensor> {
    let ws_f16 = ws.to_dtype(DType::F16)?;
    let y = x.apply_op3_no_bwd(&w.contiguous()?, &ws_f16.contiguous()?, &GemmW4A4Preswizzled { out_features, fused_convrot })?;
    if let Some(b) = bias {
        y.broadcast_add(&b.to_dtype(x.dtype())?)
    } else {
        Ok(y)
    }
}


pub fn copy_slice_col_inplace(dst: &Tensor, src: &Tensor, col_offset: usize) -> Result<()> {
    let (s, src_c) = src.dims2()?;
    let (dst_s, dst_c) = dst.dims2()?;
    if s != dst_s {
        candle_core::bail!("copy_slice_col_inplace: row mismatch: {} vs {}", s, dst_s);
    }
    let src_cast = src.to_dtype(dst.dtype())?.contiguous()?;
    let (st_dst, l_dst) = dst.storage_and_layout();
    let (st_src, l_src) = src_cast.storage_and_layout();
    need_contig(l_dst, "copy_slice_col dst")?;
    need_contig(l_src, "copy_slice_col src")?;
    match (&*st_dst, &*st_src) {
        (Storage::Cuda(cdst), Storage::Cuda(csrc)) => {
            let dev = cdst.device().clone();
            let func = dev.get_or_load_custom_func("copy_slice_col", MODULE, ptx_for(&dev)?)?;
            let dst_p = dev_ptr(cdst, l_dst)?;
            let src_p = dev_ptr(csrc, l_src)?;
            let k = kind_of(dst.dtype())?;
            let (su, dcu, scu, offu) = (s as u64, dst_c as u64, src_c as u64, col_offset as u64);
            let mut b = func.builder();
            b.arg(&dst_p).arg(&src_p).arg(&su).arg(&dcu).arg(&scu).arg(&offu).arg(&k);
            let n = s * src_c;
            unsafe { b.launch(grid_for(n)) }.w()?;
            Ok(())
        }
        _ => candle_core::bail!("copy_slice_col: cuda only"),
    }
}


pub fn gather_groups_to_rows_inplace(dst: &Tensor, src: &Tensor, g: usize, w: usize) -> Result<()> {
    let (src_g, n, src_w) = src.dims3()?;
    if src_g != g || src_w != w {
        candle_core::bail!("gather_groups_to_rows: shape mismatch: src {:?} vs expected G={}, W={}", src.dims3()?, g, w);
    }
    let (dst_n, dst_total_w) = dst.dims2()?;
    if dst_n != n || dst_total_w != g * w {
        candle_core::bail!("gather_groups_to_rows: dst shape mismatch: dst {:?} vs expected [{}, {}]", dst.dims2()?, n, g * w);
    }
    let (st_dst, l_dst) = dst.storage_and_layout();
    let (st_src, l_src) = src.storage_and_layout();
    need_contig(l_dst, "gather dst")?;
    need_contig(l_src, "gather src")?;
    match (&*st_dst, &*st_src) {
        (Storage::Cuda(cdst), Storage::Cuda(csrc)) => {
            let dev = cdst.device().clone();
            let func = dev.get_or_load_custom_func("gather_groups_to_rows", MODULE, ptx_for(&dev)?)?;
            let dst_p = dev_ptr(cdst, l_dst)?;
            let src_p = dev_ptr(csrc, l_src)?;
            let k = kind_of(dst.dtype())?;
            let mut b = func.builder();
            let (nu, gu, wu) = (n as u64, g as u64, w as u64);
            b.arg(&dst_p).arg(&src_p).arg(&nu).arg(&gu).arg(&wu).arg(&k);
            let cfg = LaunchConfig {
                grid_dim: (((n + 63) / 64) as u32, g as u32, 1),
                block_dim: (64, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe { b.launch(cfg) }.w()?;
            Ok(())
        }
        _ => candle_core::bail!("gather_groups_to_rows: cuda only"),
    }
}

pub fn copy_tensor_to_host_pinned_async(t: &Tensor, dst_host: *mut u8) -> Result<()> {
    let (st, _) = t.storage_and_layout();
    match &*st {
        Storage::Cuda(c) => {
            let stream = c.device.cuda_stream().cu_stream();
            copy_tensor_to_host_pinned_async_stream(t, dst_host, stream)
        }
        _ => candle_core::bail!("needs cuda tensor"),
    }
}

pub fn copy_tensor_to_host_pinned_async_stream(t: &Tensor, dst_host: *mut u8, stream: candle_core::cuda_backend::cudarc::driver::sys::CUstream) -> Result<()> {
    let (st, l) = t.storage_and_layout();
    match &*st {
        Storage::Cuda(c) => {
            let p = dev_ptr(c, l)?;
            let bytes = t.elem_count() * t.dtype().size_in_bytes();
            unsafe {
                use candle_core::cuda_backend::cudarc::driver::sys;
                let res = sys::cuMemcpyDtoHAsync_v2(dst_host as *mut std::ffi::c_void, p, bytes, stream);
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    candle_core::bail!("cuMemcpyDtoHAsync_v2 failed: {:?}", res);
                }
            }
            Ok(())
        }
        _ => candle_core::bail!("needs cuda tensor"),
    }
}

pub fn copy_host_pinned_to_tensor_offset_async(src_host: *const u8, t: &Tensor, dst_byte_offset: usize, bytes: usize) -> Result<()> {
    let (st, _) = t.storage_and_layout();
    match &*st {
        Storage::Cuda(c) => {
            let stream = c.device.cuda_stream().cu_stream();
            copy_host_pinned_to_tensor_offset_async_stream(src_host, t, dst_byte_offset, bytes, stream)
        }
        _ => candle_core::bail!("needs cuda tensor"),
    }
}

pub fn copy_host_pinned_to_tensor_offset_async_stream(src_host: *const u8, t: &Tensor, dst_byte_offset: usize, bytes: usize, stream: candle_core::cuda_backend::cudarc::driver::sys::CUstream) -> Result<()> {
    let (st, l) = t.storage_and_layout();
    match &*st {
        Storage::Cuda(c) => {
            let p = dev_ptr(c, l)? + dst_byte_offset as u64;
            unsafe {
                use candle_core::cuda_backend::cudarc::driver::sys;
                let res = sys::cuMemcpyHtoDAsync_v2(p, src_host as *const std::ffi::c_void, bytes, stream);
                if res != sys::cudaError_enum::CUDA_SUCCESS {
                    candle_core::bail!("cuMemcpyHtoDAsync_v2 failed: {:?}", res);
                }
            }
            Ok(())
        }
        _ => candle_core::bail!("needs cuda tensor"),
    }
}

fn tensor_dev_ptr(t: &Tensor) -> Result<u64> {
    let (st, l) = t.storage_and_layout();
    match &*st {
        candle_core::Storage::Cuda(cs) => dev_ptr(cs, l),
        _ => candle_core::bail!("tensor must be on CUDA device"),
    }
}

pub fn dequant_gguf(raw_u8: &Tensor, gtype: crate::weights::GgmlType, out_features: usize, in_features: usize, out_dtype: DType) -> Result<Tensor> {
    use crate::weights::GgmlType;

    let blk_elems = gtype.block_elements();
    let blk_bytes = gtype.block_bytes();

    if in_features % blk_elems != 0 {
        candle_core::bail!("dequant_gguf: in_features {in_features} not divisible by block_elements {blk_elems}");
    }

    let num_elements = (out_features as u64)
        .checked_mul(in_features as u64)
        .ok_or_else(|| candle_core::Error::Msg("dequant_gguf: num_elements u64 overflow".into()))?;
    let num_blocks = num_elements / (blk_elems as u64);
    if num_blocks > i32::MAX as u64 {
        candle_core::bail!("dequant_gguf: num_blocks {num_blocks} exceeds i32::MAX (grid_dim.x limit)");
    }
    let expected_src_bytes = (num_blocks as usize) * blk_bytes;

    if raw_u8.elem_count() != expected_src_bytes {
        candle_core::bail!(
            "dequant_gguf {:?} byte count mismatch: tensor has {}B, expected {}B for shape [{out_features}, {in_features}]",
            gtype,
            raw_u8.elem_count(),
            expected_src_bytes
        );
    }

    let dev = raw_u8.device();
    // 1. Checkout from PingPongArena (zero dynamic alloc_out)
    let out = crate::weights::checkout_dequant_arena(dev, out_dtype, out_features, in_features)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;

    let (kname, block_x) = match gtype {
        GgmlType::Q4_0 => ("dequant_gguf_q4_0", 32u32),
        GgmlType::Q8_0 => ("dequant_gguf_q8_0", 32u32),
        GgmlType::Q2K  => ("dequant_gguf_q2_k",  64u32),
        GgmlType::Q3K  => ("dequant_gguf_q3_k",  64u32),
        GgmlType::Q4K  => ("dequant_gguf_q4_k",  32u32),
        GgmlType::Q5K  => ("dequant_gguf_q5_k",  64u32),
        GgmlType::Q6K  => ("dequant_gguf_q6_k",  64u32),
        GgmlType::IQ4XS => ("dequant_gguf_iq4_xs", 128u32),
        _ => candle_core::bail!("dequant_gguf: unsupported or guarded type {:?}", gtype),
    };

    let kind = kind_of(out_dtype)?;

    let qp = tensor_dev_ptr(raw_u8)?;
    let op = tensor_dev_ptr(&out)?;

    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("raw tensor must be on CUDA device"),
    };
    let func = cuda_dev.get_or_load_custom_func(kname, MODULE, ptx_for(cuda_dev)?)?;
    let cfg = LaunchConfig {
        grid_dim: (num_blocks as u32, 1, 1),
        block_dim: (block_x, 1, 1),
        shared_mem_bytes: 0,
    };
    let mut b = func.builder();
    b.arg(&qp).arg(&op).arg(&kind);
    unsafe { b.launch(cfg) }.w()?;

    Ok(out)
}

pub fn mmq_q3_k(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q3_k: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q3_k: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_q3_k_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}

pub fn mmq_q5_k(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q5_k: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q5_k: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_q5_k_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}

pub fn mmq_q4_k_with_dtype(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize, out_dtype: DType) -> Result<Tensor> {
    mmq_q4k_q6k_dp4a(x, raw_w, crate::weights::GgmlType::Q4K, out_features, in_features, out_dtype)
}

pub fn mmq_q4_k(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    mmq_q4k_q6k_dp4a(x, raw_w, crate::weights::GgmlType::Q4K, out_features, in_features, DType::BF16)
}

pub fn mmq_q8_0(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q8_0: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q8_0: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_q8_0_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}




pub fn mmq_q6_k_with_dtype(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize, out_dtype: DType) -> Result<Tensor> {
    mmq_q4k_q6k_dp4a(x, raw_w, crate::weights::GgmlType::Q6K, out_features, in_features, out_dtype)
}

pub fn mmq_q6_k(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    mmq_q4k_q6k_dp4a(x, raw_w, crate::weights::GgmlType::Q6K, out_features, in_features, DType::BF16)
}

pub fn mmq_q4_0(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q4_0: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q4_0: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_q4_0_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}

pub fn mmq_q2_k(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q2_k: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q2_k: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_q2_k_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}

pub fn mmq_iq4_xs(x: &Tensor, raw_w: &Tensor, out_features: usize, in_features: usize) -> Result<Tensor> {
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_iq4_xs: raw tensor must be on CUDA device"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_iq4_xs: in_features mismatch: expected {}, got {}", in_features, k);
    }
    let y = Tensor::zeros((m, out_features), DType::BF16, dev)?;

    let xp = tensor_dev_ptr(x)?;
    let wp = tensor_dev_ptr(raw_w)?;
    let yp = tensor_dev_ptr(&y)?;

    let func = cuda_dev.get_or_load_custom_func("mmq_iq4_xs_direct", MODULE, ptx_for(cuda_dev)?)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bld = func.builder();
    bld.arg(&xp).arg(&wp).arg(&yp).arg(&mi).arg(&ni).arg(&ki);

    let block_dim = 128u32;
    let grid_x = (out_features as u32).div_ceil(block_dim);
    let grid_y = m as u32;

    unsafe {
        bld.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (block_dim, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    Ok(y)
}

pub fn apply_score_mask_inplace(
    s: &Tensor,
    q_g_lo: usize,
    k_g_lo: usize,
    causal: bool,
    causal_shift: isize,
    window: Option<usize>,
) -> Result<()> {
    if s.dtype() != DType::F32 { candle_core::bail!("apply_score_mask_inplace expects F32, got {:?}", s.dtype()); }
    let (b, h, nq, nk) = s.dims4()?;
    let bh = (b * h) as u64;
    let total = (b * h * nq * nk) as usize;
    let (st, l) = s.storage_and_layout();
    need_contig(l, "apply_score_mask")?;
    match &*st {
        Storage::Cuda(c) => {
            let dev = c.device().clone();
            let func = dev.get_or_load_custom_func("apply_score_mask", MODULE, ptx_for(&dev)?)?;
            let sp = dev_ptr(c, l)?;
            let (nq_i, nk_i, q_i, k_i) = (nq as i32, nk as i32, q_g_lo as i32, k_g_lo as i32);
            let (c_i, cs_i, w_i) = (if causal { 1i32 } else { 0i32 }, causal_shift as i32, window.map(|w| w as i32).unwrap_or(-1i32));
            let mut bld = func.builder();
            bld.arg(&sp).arg(&bh).arg(&nq_i).arg(&nk_i).arg(&q_i).arg(&k_i).arg(&c_i).arg(&cs_i).arg(&w_i);
            unsafe { bld.launch(grid_for(total)) }.w()?;
            Ok(())
        }
        _ => candle_core::bail!("apply_score_mask_inplace: cuda only"),
    }
}




pub fn online_softmax_update_f32_stats(dev: &candle_core::CudaDevice) -> Result<(i32, i32)> {
    let func = dev.get_or_load_custom_func("online_softmax_update_f32", MODULE, ptx_for(dev)?)?;
    let regs = func.num_regs().w()?;
    let local_bytes = func.local_size_bytes().w()?;
    Ok((regs, local_bytes))
}

pub fn online_softmax_update_f32(
    s: &Tensor,
    m: &Tensor,
    l: &Tensor,
    acc: &Tensor,
    scale: f32,
    q_g_lo: usize,
    k_g_lo: usize,
    causal: bool,
    causal_shift: isize,
    window: Option<usize>,
) -> Result<()> {
    let (b, h, nq, nk) = s.dims4()?;
    if nk > 1024 {
        candle_core::bail!("online_softmax_update_f32 requires nk <= 1024, got {nk}");
    }
    let d = acc.dim(3)?;
    let total_rows = b * h * nq;
    if total_rows == 0 || nk == 0 {
        return Ok(());
    }
    let (st_s, l_s) = s.storage_and_layout();
    let (st_m, l_m) = m.storage_and_layout();
    let (st_l, l_l) = l.storage_and_layout();
    let (st_a, l_a) = acc.storage_and_layout();
    need_contig(l_s, "online_softmax s")?;
    need_contig(l_m, "online_softmax m")?;
    need_contig(l_l, "online_softmax l")?;
    need_contig(l_a, "online_softmax acc")?;
    match (&*st_s, &*st_m, &*st_l, &*st_a) {
        (Storage::Cuda(cs), Storage::Cuda(cm), Storage::Cuda(cl), Storage::Cuda(ca)) => {
            let dev = cs.device().clone();
            let func = dev.get_or_load_custom_func("online_softmax_update_f32", MODULE, ptx_for(&dev)?)?;
            let (sp, mp, lp, ap) = (dev_ptr(cs, l_s)?, dev_ptr(cm, l_m)?, dev_ptr(cl, l_l)?, dev_ptr(ca, l_a)?);
            let total_rows_l = total_rows as i64;
            let (nq_i, nk_i, d_i) = (nq as i32, nk as i32, d as i32);
            let (qg_l, kg_l) = (q_g_lo as i64, k_g_lo as i64);
            let causal_i = if causal { 1i32 } else { 0i32 };
            let cs_l = causal_shift as i64;
            let win_l = window.map(|w| w as i64).unwrap_or(-1i64);
            let cfg = LaunchConfig {
                grid_dim: (total_rows.min(65535) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut bld = func.builder();
            bld.arg(&sp).arg(&mp).arg(&lp).arg(&ap)
               .arg(&total_rows_l).arg(&nq_i).arg(&nk_i).arg(&d_i).arg(&scale)
               .arg(&qg_l).arg(&kg_l).arg(&causal_i).arg(&cs_l).arg(&win_l);
            unsafe { bld.launch(cfg) }.w()?;
        }
        _ => candle_core::bail!("online_softmax_update_f32: cuda only"),
    }
    Ok(())
}


/// In-place C += A @ B (`beta = 1.0`) for contiguous F32 4-D batched tensors `[B, H, M, K]` @ `[B, H, K, N]` -> `[B, H, M, N]`.
/// Eliminates intermediate PV allocation and elementwise `+` traffic in chunked online-LSE attention.
#[inline]
fn use_dp4a_gemm(cc: i32) -> bool {
    (61..80).contains(&cc)
}

/// Bind a thread-local cuBLAS handle to `dev`'s active CUDA stream without recreating handles per GEMM.
fn with_cublas_stream(
    dev: &candle_core::CudaDevice,
    f: impl FnOnce(candle_core::cuda_backend::cudarc::cublas::sys::cublasHandle_t) -> Result<()>,
) -> Result<()> {
    use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
    use std::cell::RefCell;
    thread_local! {
        static H: RefCell<Option<(cb_sys::cublasHandle_t, *mut std::ffi::c_void)>> = const { RefCell::new(None) };
    }
    let stream_raw = dev.cuda_stream().cu_stream() as *mut std::ffi::c_void;
    H.with(|cell| -> Result<()> {
        let mut guard = cell.borrow_mut();
        let (handle, last_stream) = match *guard {
            Some(v) => v,
            None => {
                let _ = dev.cuda_stream().context().bind_to_thread();
                let h = cb_res::create_handle().map_err(|e| candle_core::Error::Msg(format!("cublasCreate: {e:?}")))?;
                *guard = Some((h, std::ptr::null_mut()));
                (h, std::ptr::null_mut())
            }
        };
        if last_stream != stream_raw {
            unsafe {
                let st = cb_sys::cublasSetStream_v2(handle, stream_raw as cb_sys::cudaStream_t);
                if st != cb_sys::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
                    candle_core::bail!("cublasSetStream_v2 failed: {st:?}");
                }
            }
            *guard = Some((handle, stream_raw));
        }
        f(handle)
    })
}

pub fn sgemm_strided_batched_add_f32(a: &Tensor, b: &Tensor, c_inout: &Tensor) -> Result<()> {
    use candle_core::cuda_backend::cudarc::cublas::result as cb_res;

    let (ab, ah, m, k) = a.dims4()?;
    let (bb, bh, k2, n) = b.dims4()?;
    let (cb, ch, m2, n2) = c_inout.dims4()?;
    if ab != bb || ab != cb || ah != bh || ah != ch || k != k2 || m != m2 || n != n2 {
        candle_core::bail!("sgemm_strided_batched_add_f32 shape mismatch: a={:?}, b={:?}, c={:?}", a.dims(), b.dims(), c_inout.dims());
    }
    if a.dtype() != DType::F32 || b.dtype() != DType::F32 || c_inout.dtype() != DType::F32 {
        candle_core::bail!("sgemm_strided_batched_add_f32 expects F32 tensors");
    }
    let batch = (ab * ah) as i32;
    if batch == 0 || m == 0 || n == 0 || k == 0 {
        return Ok(());
    }

    let (st_a, l_a) = a.storage_and_layout();
    let (st_b, l_b) = b.storage_and_layout();
    let (st_c, l_c) = c_inout.storage_and_layout();
    need_contig(l_a, "sgemm_add a")?;
    need_contig(l_b, "sgemm_add b")?;
    need_contig(l_c, "sgemm_add c")?;

    match (&*st_a, &*st_b, &*st_c) {
        (Storage::Cuda(ca), Storage::Cuda(cb_), Storage::Cuda(cc)) => {
            let dev = ca.device().clone();
            let pa = dev_ptr(ca, l_a)? as *const f32;
            let pb = dev_ptr(cb_, l_b)? as *const f32;
            let pc = dev_ptr(cc, l_c)? as *mut f32;

            with_cublas_stream(&dev, |handle| -> Result<()> {
                use candle_core::cuda_backend::cudarc::cublas::sys as cb_sys;
                let alpha = 1.0f32;
                let beta = 1.0f32;
                unsafe {
                    cb_res::sgemm_strided_batched(
                        handle,
                        cb_sys::cublasOperation_t::CUBLAS_OP_N,
                        cb_sys::cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha,
                        pb,
                        n as i32,
                        (k * n) as i64,
                        pa,
                        k as i32,
                        (m * k) as i64,
                        &beta,
                        pc,
                        n as i32,
                        (m * n) as i64,
                        batch,
                    ).map_err(|e| candle_core::Error::Msg(format!("sgemm_strided_batched: {e:?}")))?;
                }
                Ok(())
            })
        }
        _ => candle_core::bail!("sgemm_strided_batched_add_f32: cuda only"),
    }
}

/// Returns true when the CUDA device supports fast Pascal/Turing __dp4a attention (cc 61..74).
pub fn dp4a_attn_supported(dev: &candle_core::Device) -> bool {
    let candle_core::Device::Cuda(_) = dev else { return false; };
    crate::attn8::arch_of_device(dev).map(|(_, cc)| use_dp4a_gemm(cc)).unwrap_or(false)
}

/// Fused register-tiled Pascal `__dp4a` FlashAttention for `head_dim == 128` (`sm_61..74`).
/// Zero intermediate `S`/`P` global DRAM round-trips; returns `(out_f32 [B, Sq, Hq, 128], lse_f32 [B, Hq, Sq, 1])`.
#[allow(clippy::too_many_arguments)]

struct NanToNumOp { maxv: f32 }
impl CustomOp1 for NanToNumOp {
    fn name(&self) -> &'static str { "nan_to_num" }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("nan_to_num: cuda only")
    }
    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout) -> Result<(CudaStorage, Shape)> {
        need_contig(xl, "nan_to_num x")?;
        let n = xl.shape().elem_count();
        let dev = x.device().clone();
        let func = dev.get_or_load_custom_func("nan_to_num_k", MODULE, ptx_for(&dev)?)?;
        let out = alloc_out(&dev, x.dtype(), n)?;
        let (ip, op) = (dev_ptr(x, xl)?, out_ptr(&out)?);
        let (kind, nu, mv) = (kind_of(x.dtype())?, n as u64, self.maxv);
        let mut b = func.builder();
        b.arg(&ip).arg(&op).arg(&kind).arg(&nu).arg(&mv);
        unsafe { b.launch(grid_for(n)) }.w()?;
        Ok((out, xl.shape().clone()))
    }
}

pub fn nan_to_num(x: &Tensor) -> Result<Tensor> {
    let maxv = match x.dtype() {
        DType::F16 => 65504.0f32,
        DType::BF16 => 3.38e38f32,
        _ => 3.4e38f32,
    };
    if x.device().is_cuda() {
        return x.contiguous()?.apply_op1_no_bwd(&NanToNumOp { maxv });
    }
    let clean = x.eq(x)?.where_cond(x, &x.zeros_like()?)?;
    clean.clamp(-(maxv as f64), maxv as f64)
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attn_dp4a_d64_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    window: Option<usize>,
    q_global_offset: usize,
    k_global_offset: usize,
    full_sq: usize,
    full_sk: usize,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

    let (b, sq, hq, d) = q.dims4()?;
    let (bk_d, sk, hkv, dk) = k.dims4()?;
    let (bv_d, sv, hv, dv) = v.dims4()?;
    if d != 64 || dk != 64 || dv != 64 || b != bk_d || b != bv_d || sk != sv || hkv != hv || hkv == 0 || hq % hkv != 0 {
        candle_core::bail!("flash_attn_dp4a_d64 expects d=64 matching shapes: q={:?}, k={:?}, v={:?}", q.dims(), k.dims(), v.dims());
    }
    let dev_wrap = q.device();
    if sq == 0 || sk == 0 {
        let out = Tensor::zeros((b, sq, hq, d), DType::F32, dev_wrap)?;
        let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, sq, 1), dev_wrap)?;
        return Ok((out, lse));
    }

    let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
    let v_f32 = v.to_dtype(DType::F32)?.contiguous()?;

    let candle_core::Device::Cuda(cdev) = dev_wrap.clone() else {
        candle_core::bail!("flash_attn_dp4a_d64 requires CUDA");
    };
    let stream = cdev.cuda_stream();
    let ptx = ptx_for(&cdev)?;

    let sq_pad = (sq + 63) & !63;
    let sk_pad = (sk + 63) & !63;
    let num_bc = sk.div_ceil(64);
    let bh_q = b * hq;
    let bh_kv = b * hkv;
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let causal_shift = full_sk as isize - full_sq as isize;

    let mut k_mean = unsafe { cdev.alloc::<f32>(bh_kv * 64)? };
    let mut q_i8 = unsafe { cdev.alloc::<u8>(bh_q * sq_pad * 64)? };
    let mut q_sc = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut q_bias = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut k_i8 = unsafe { cdev.alloc::<u8>(bh_kv * sk_pad * 64)? };
    let mut k_sc = unsafe { cdev.alloc::<f32>(bh_kv * sk)? };
    let mut v_i8 = unsafe { cdev.alloc::<u8>(bh_kv * num_bc * 64 * 64)? };
    let mut v_sc = unsafe { cdev.alloc::<f32>(bh_kv * num_bc * 64)? };

    let out = Tensor::zeros((b, sq, hq, 64), DType::F32, dev_wrap)?;
    let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, sq, 1), dev_wrap)?;

    let (bi, sqi, ski, hqi, hkvi, di, sqpi, skpi, nbci) = (
        b as i32, sq as i32, sk as i32, hq as i32, hkv as i32, 64i32,
        sq_pad as i32, sk_pad as i32, num_bc as i32,
    );

    {
        let (st_k, lk) = k_f32.storage_and_layout();
        let (st_q, lq) = q_f32.storage_and_layout();
        let (Storage::Cuda(ck), Storage::Cuda(cq)) = (&*st_k, &*st_q) else { unreachable!() };
        let kp_in = dev_ptr(ck, lk)?;
        let qp_in = dev_ptr(cq, lq)?;
        {
            let f_km = cdev.get_or_load_custom_func("fa_k_mean_bshd", MODULE, ptx)?;
            let (kmp, _) = k_mean.device_ptr_mut(&stream);
            let mut b1 = f_km.builder();
            b1.arg(&kp_in).arg(&kmp).arg(&bi).arg(&ski).arg(&hkvi).arg(&di);
            unsafe { b1.launch(LaunchConfig { grid_dim: (bh_kv.max(1) as u32, 1, 1), block_dim: (128, 8, 1), shared_mem_bytes: 0 }) }.w()?;
        }
        {
            let f_qk = cdev.get_or_load_custom_func("fa_quant_qk_bshd_d64", MODULE, ptx)?;
            let (kmp, _) = k_mean.device_ptr(&stream);
            let (ki8p, _) = k_i8.device_ptr_mut(&stream);
            let (kscp, _) = k_sc.device_ptr_mut(&stream);
            let null_bias: u64 = 0;
            let (sub1, cmp0, z0) = (1i32, 0i32, 0.0f32);
            let mut bk = f_qk.builder();
            bk.arg(&kp_in).arg(&kmp).arg(&ki8p).arg(&kscp).arg(&null_bias)
              .arg(&bi).arg(&ski).arg(&hkvi).arg(&hkvi).arg(&skpi)
              .arg(&sub1).arg(&cmp0).arg(&z0);
            unsafe { bk.launch(LaunchConfig { grid_dim: ((bh_kv * sk).div_ceil(8).max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;

            let (qi8p, _) = q_i8.device_ptr_mut(&stream);
            let (qscp, _) = q_sc.device_ptr_mut(&stream);
            let (qbp, _) = q_bias.device_ptr_mut(&stream);
            let (sub0, cmp1) = (0i32, 1i32);
            let mut bq = f_qk.builder();
            bq.arg(&qp_in).arg(&kmp).arg(&qi8p).arg(&qscp).arg(&qbp)
              .arg(&bi).arg(&sqi).arg(&hqi).arg(&hkvi).arg(&sqpi)
              .arg(&sub0).arg(&cmp1).arg(&scale);
            unsafe { bq.launch(LaunchConfig { grid_dim: ((bh_q * sq).div_ceil(8).max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        }
    }
    drop(q_f32);
    drop(k_f32);
    drop(k_mean);

    {
        let (st_v, lv) = v_f32.storage_and_layout();
        let Storage::Cuda(cv) = &*st_v else { unreachable!() };
        let vp_in = dev_ptr(cv, lv)?;
        let f_qv = cdev.get_or_load_custom_func("fa_quant_v_tiles64_d64", MODULE, ptx)?;
        let (vi8p, _) = v_i8.device_ptr_mut(&stream);
        let (vscp, _) = v_sc.device_ptr_mut(&stream);
        let mut bv = f_qv.builder();
        bv.arg(&vp_in).arg(&vi8p).arg(&vscp).arg(&bi).arg(&ski).arg(&hkvi).arg(&nbci);
        unsafe { bv.launch(LaunchConfig { grid_dim: ((bh_kv * num_bc).max(1) as u32, 1, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }
    drop(v_f32);

    {
        let f_fa = cdev.get_or_load_custom_func("flash_attn_dp4a_d64", MODULE, ptx)?;
        let (qi8p, _) = q_i8.device_ptr(&stream);
        let (qscp, _) = q_sc.device_ptr(&stream);
        let (qbp, _) = q_bias.device_ptr(&stream);
        let (ki8p, _) = k_i8.device_ptr(&stream);
        let (kscp, _) = k_sc.device_ptr(&stream);
        let (vi8p, _) = v_i8.device_ptr(&stream);
        let (vscp, _) = v_sc.device_ptr(&stream);
        let (st_o, lo) = out.storage_and_layout();
        let (st_l, ll) = lse.storage_and_layout();
        let (Storage::Cuda(co), Storage::Cuda(cl)) = (&*st_o, &*st_l) else { unreachable!() };
        let op = dev_ptr(co, lo)?;
        let lp = dev_ptr(cl, ll)?;
        let causal_i = if causal { 1i32 } else { 0i32 };
        let cs_l = causal_shift as i64;
        let win_l = window.map(|w| w as i64).unwrap_or(-1i64);
        let (qg_l, kg_l) = (q_global_offset as i64, k_global_offset as i64);

        let mut bf = f_fa.builder();
        bf.arg(&qi8p).arg(&qscp).arg(&qbp)
          .arg(&ki8p).arg(&kscp).arg(&vi8p).arg(&vscp)
          .arg(&op).arg(&lp)
          .arg(&bi).arg(&hqi).arg(&hkvi).arg(&sqi).arg(&ski).arg(&sqpi).arg(&skpi).arg(&nbci)
          .arg(&scale_log2).arg(&causal_i).arg(&cs_l).arg(&win_l).arg(&qg_l).arg(&kg_l);
        unsafe { bf.launch(LaunchConfig { grid_dim: (sq.div_ceil(64).max(1) as u32, bh_q as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }

    Ok((out, lse))
}

#[allow(clippy::too_many_arguments)]
pub fn flash_attn_dp4a_d128_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    window: Option<usize>,
    q_global_offset: usize,
    k_global_offset: usize,
    full_sq: usize,
    full_sk: usize,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

    let (b, sq, hq, d) = q.dims4()?;
    let (bk_d, sk, hkv, dk) = k.dims4()?;
    let (bv_d, sv, hv, dv) = v.dims4()?;
    if d != 128 || dk != 128 || dv != 128 || b != bk_d || b != bv_d || sk != sv || hkv != hv || hkv == 0 || hq % hkv != 0 {
        candle_core::bail!("flash_attn_dp4a_d128 expects d=128 matching shapes: q={:?}, k={:?}, v={:?}", q.dims(), k.dims(), v.dims());
    }
    let dev_wrap = q.device();
    if sq == 0 || sk == 0 {
        let out = Tensor::zeros((b, sq, hq, d), DType::F32, dev_wrap)?;
        let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, sq, 1), dev_wrap)?;
        return Ok((out, lse));
    }

    let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
    let v_f32 = v.to_dtype(DType::F32)?.contiguous()?;

    let candle_core::Device::Cuda(cdev) = dev_wrap.clone() else {
        candle_core::bail!("flash_attn_dp4a_d128 requires CUDA");
    };
    let stream = cdev.cuda_stream();
    let ptx = ptx_for(&cdev)?;

    let sq_pad = (sq + 63) & !63;
    let sk_pad = (sk + 63) & !63;
    let num_bc = sk.div_ceil(64);
    let bh_q = b * hq;
    let bh_kv = b * hkv;
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    let causal_shift = full_sk as isize - full_sq as isize;

    let mut k_mean = unsafe { cdev.alloc::<f32>(bh_kv * 128)? };
    let mut q_i8 = unsafe { cdev.alloc::<u8>(bh_q * sq_pad * 128)? };
    let mut q_sc = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut q_bias = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut k_i8 = unsafe { cdev.alloc::<u8>(bh_kv * sk_pad * 128)? };
    let mut k_sc = unsafe { cdev.alloc::<f32>(bh_kv * sk)? };
    let mut v_i8 = unsafe { cdev.alloc::<u8>(bh_kv * num_bc * 128 * 64)? };
    let mut v_sc = unsafe { cdev.alloc::<f32>(bh_kv * num_bc * 128)? };

    let out = Tensor::zeros((b, sq, hq, 128), DType::F32, dev_wrap)?;
    let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, sq, 1), dev_wrap)?;

    let (bi, sqi, ski, hqi, hkvi, di, sqpi, skpi, nbci) = (
        b as i32, sq as i32, sk as i32, hq as i32, hkv as i32, 128i32,
        sq_pad as i32, sk_pad as i32, num_bc as i32,
    );

    {
        let (st_k, lk) = k_f32.storage_and_layout();
        let (st_q, lq) = q_f32.storage_and_layout();
        let (Storage::Cuda(ck), Storage::Cuda(cq)) = (&*st_k, &*st_q) else { unreachable!() };
        let kp_in = dev_ptr(ck, lk)?;
        let qp_in = dev_ptr(cq, lq)?;
        {
            let f_km = cdev.get_or_load_custom_func("fa_k_mean_bshd", MODULE, ptx)?;
            let (kmp, _) = k_mean.device_ptr_mut(&stream);
            let mut b1 = f_km.builder();
            b1.arg(&kp_in).arg(&kmp).arg(&bi).arg(&ski).arg(&hkvi).arg(&di);
            unsafe { b1.launch(LaunchConfig { grid_dim: (bh_kv.max(1) as u32, 1, 1), block_dim: (128, 8, 1), shared_mem_bytes: 0 }) }.w()?;
        }
        {
            let f_qk = cdev.get_or_load_custom_func("fa_quant_qk_bshd", MODULE, ptx)?;
            let (kmp, _) = k_mean.device_ptr(&stream);
            let (ki8p, _) = k_i8.device_ptr_mut(&stream);
            let (kscp, _) = k_sc.device_ptr_mut(&stream);
            let null_bias: u64 = 0;
            let (sub1, cmp0, z0) = (1i32, 0i32, 0.0f32);
            let mut bk = f_qk.builder();
            bk.arg(&kp_in).arg(&kmp).arg(&ki8p).arg(&kscp).arg(&null_bias)
              .arg(&bi).arg(&ski).arg(&hkvi).arg(&hkvi).arg(&di).arg(&skpi)
              .arg(&sub1).arg(&cmp0).arg(&z0);
            unsafe { bk.launch(LaunchConfig { grid_dim: ((bh_kv * sk).div_ceil(8).max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;

            let (qi8p, _) = q_i8.device_ptr_mut(&stream);
            let (qscp, _) = q_sc.device_ptr_mut(&stream);
            let (qbp, _) = q_bias.device_ptr_mut(&stream);
            let (sub0, cmp1) = (0i32, 1i32);
            let mut bq = f_qk.builder();
            bq.arg(&qp_in).arg(&kmp).arg(&qi8p).arg(&qscp).arg(&qbp)
              .arg(&bi).arg(&sqi).arg(&hqi).arg(&hkvi).arg(&di).arg(&sqpi)
              .arg(&sub0).arg(&cmp1).arg(&scale);
            unsafe { bq.launch(LaunchConfig { grid_dim: ((bh_q * sq).div_ceil(8).max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        }
    }
    drop(q_f32);
    drop(k_f32);
    drop(k_mean);

    {
        let (st_v, lv) = v_f32.storage_and_layout();
        let Storage::Cuda(cv) = &*st_v else { unreachable!() };
        let vp_in = dev_ptr(cv, lv)?;
        let f_qv = cdev.get_or_load_custom_func("fa_quant_v_tiles64", MODULE, ptx)?;
        let (vi8p, _) = v_i8.device_ptr_mut(&stream);
        let (vscp, _) = v_sc.device_ptr_mut(&stream);
        let mut bv = f_qv.builder();
        bv.arg(&vp_in).arg(&vi8p).arg(&vscp).arg(&bi).arg(&ski).arg(&hkvi).arg(&nbci);
        unsafe { bv.launch(LaunchConfig { grid_dim: ((bh_kv * num_bc).max(1) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }
    drop(v_f32);

    {
        let f_fa = cdev.get_or_load_custom_func("flash_attn_dp4a_d128", MODULE, ptx)?;
        let (qi8p, _) = q_i8.device_ptr(&stream);
        let (qscp, _) = q_sc.device_ptr(&stream);
        let (qbp, _) = q_bias.device_ptr(&stream);
        let (ki8p, _) = k_i8.device_ptr(&stream);
        let (kscp, _) = k_sc.device_ptr(&stream);
        let (vi8p, _) = v_i8.device_ptr(&stream);
        let (vscp, _) = v_sc.device_ptr(&stream);
        let (st_o, lo) = out.storage_and_layout();
        let (st_l, ll) = lse.storage_and_layout();
        let (Storage::Cuda(co), Storage::Cuda(cl)) = (&*st_o, &*st_l) else { unreachable!() };
        let op = dev_ptr(co, lo)?;
        let lp = dev_ptr(cl, ll)?;
        let causal_i = if causal { 1i32 } else { 0i32 };
        let cs_l = causal_shift as i64;
        let win_l = window.map(|w| w as i64).unwrap_or(-1i64);
        let (qg_l, kg_l) = (q_global_offset as i64, k_global_offset as i64);

        let pv_skip_log2: f32 = std::env::var("H3_FA_PV_SKIP").ok().and_then(|v| {
            match v.trim() {
                "0" | "false" | "off" | "" => Some(-100.0f32),
                "1" | "true" | "on" => Some(-8.0f32),
                x => x.parse::<f32>().ok(),
            }
        }).unwrap_or(-100.0f32);
        let mut bf = f_fa.builder();
        bf.arg(&qi8p).arg(&qscp).arg(&qbp)
          .arg(&ki8p).arg(&kscp).arg(&vi8p).arg(&vscp)
          .arg(&op).arg(&lp)
          .arg(&bi).arg(&hqi).arg(&hkvi).arg(&sqi).arg(&ski).arg(&sqpi).arg(&skpi).arg(&nbci)
          .arg(&scale_log2).arg(&causal_i).arg(&cs_l).arg(&win_l).arg(&qg_l).arg(&kg_l)
          .arg(&pv_skip_log2);
        unsafe { bf.launch(LaunchConfig { grid_dim: (sq.div_ceil(64).max(1) as u32, bh_q as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }

    Ok((out, lse))
}

/// Complete 2D online-softmax attention using cuBLAS `__dp4a` (`CUDA_R_8I -> CUDA_R_32I`) on `sm_61..74`.
/// `quant_pv`: `false` = INT8 Q@K^T + F32 P@V; `true` = dual INT8 (Q@K^T and P@V both `__dp4a`).
/// Inputs: `q` `[B, Sq, Hq, D]`, `k` `[B, Sk, Hkv, D]`, `v` `[B, Sk, Hkv, D]` (all F32 contiguous or convertible).
#[allow(clippy::too_many_arguments)]
pub fn attention_2d_online_dp4a_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    window: Option<usize>,
    q_global_offset: usize,
    k_global_offset: usize,
    full_sq: usize,
    full_sk: usize,
    bq: usize,
    bk: usize,
    quant_pv: bool,
) -> Result<(Tensor, Tensor)> {
    use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

    let (b, sq, hq, d) = q.dims4()?;
    let (bk_dim, sk, hkv, dk) = k.dims4()?;
    let (bv_dim, sv, hv, dv) = v.dims4()?;
    if b != bk_dim || b != bv_dim || sk != sv || d != dk || d != dv || hkv != hv || hkv == 0 || hq % hkv != 0 {
        candle_core::bail!("dp4a_attn shape mismatch: q={:?}, k={:?}, v={:?}", q.dims(), k.dims(), v.dims());
    }
    if d % 4 != 0 {
        candle_core::bail!("dp4a_attn requires head_dim divisible by 4, got {d}");
    }
    let dev_wrap = q.device();
    if sq == 0 || sk == 0 {
        let out = Tensor::zeros((b, sq, hq, d), DType::F32, dev_wrap)?;
        let lse = Tensor::full(f32::NEG_INFINITY, (b, hq, sq, 1), dev_wrap)?;
        return Ok((out, lse));
    }

    let q_f32 = q.to_dtype(DType::F32)?.contiguous()?;
    let k_f32 = k.to_dtype(DType::F32)?.contiguous()?;
    let v_f32 = v.to_dtype(DType::F32)?.contiguous()?;

    let candle_core::Device::Cuda(cdev) = dev_wrap.clone() else {
        candle_core::bail!("dp4a_attn requires CUDA device");
    };
    let stream = cdev.cuda_stream();
    let ptx = ptx_for(&cdev)?;

    let sq_pad = (sq + 3) & !3;
    let sk_pad = (sk + 3) & !3;
    let rep = hq / hkv;
    let causal_shift = full_sk as isize - full_sq as isize;
    let bh_q = b * hq;
    let bh_kv = b * hkv;

    // 1. Compute k_mean [B*Hkv, D] and quantize Q -> [B*Hq, Sq_pad, D] + K -> [B*Hkv, Sk_pad, D]
    let mut k_mean = unsafe { cdev.alloc::<f32>(bh_kv * d)? };
    let mut q_i8 = unsafe { cdev.alloc::<u8>(bh_q * sq_pad * d)? };
    let mut q_scale = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut q_bias = unsafe { cdev.alloc::<f32>(bh_q * sq)? };
    let mut k_i8 = unsafe { cdev.alloc::<u8>(bh_kv * sk_pad * d)? };
    let mut k_scale = unsafe { cdev.alloc::<f32>(bh_kv * sk)? };

    {
        let (st_k, lk) = k_f32.storage_and_layout();
        let (st_q, lq) = q_f32.storage_and_layout();
        let (Storage::Cuda(ck), Storage::Cuda(cq)) = (&*st_k, &*st_q) else { unreachable!() };
        let kp_in = dev_ptr(ck, lk)?;
        let qp_in = dev_ptr(cq, lq)?;

        let (bi, ski, hkvi, di) = (b as i32, sk as i32, hkv as i32, d as i32);
        {
            let f_mean = cdev.get_or_load_custom_func("k_mean_bshd_f32", MODULE, ptx)?;
            let (kmp, _gkm) = k_mean.device_ptr_mut(&stream);
            let mut bld = f_mean.builder();
            bld.arg(&kp_in).arg(&kmp).arg(&bi).arg(&ski).arg(&hkvi).arg(&di);
            unsafe { bld.launch(LaunchConfig { grid_dim: ((bh_kv * d).min(65535) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        }

        let f_quant = cdev.get_or_load_custom_func("quant_bshd_to_bhsd_i8", MODULE, ptx)?;
        let (kmp_r, _gkm2) = k_mean.device_ptr(&stream);

        // Quantize K (smoothed by k_mean)
        {
            let (ki8p, _gk1) = k_i8.device_ptr_mut(&stream);
            let (kscp, _gk2) = k_scale.device_ptr_mut(&stream);
            let null_bias: u64 = 0;
            let sk_pad_i = sk_pad as i32;
            let (sub_m, cmp_b, zero_sc) = (1i32, 0i32, 0.0f32);
            let blocks = (bh_kv * sk).div_ceil(8) as u32;
            let mut bq_k = f_quant.builder();
            bq_k.arg(&kp_in).arg(&kmp_r).arg(&ki8p).arg(&kscp).arg(&null_bias)
                .arg(&bi).arg(&ski).arg(&hkvi).arg(&hkvi).arg(&di).arg(&sk_pad_i)
                .arg(&sub_m).arg(&cmp_b).arg(&zero_sc);
            unsafe { bq_k.launch(LaunchConfig { grid_dim: (blocks.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        }

        // Quantize Q + compute q_bias = dot(q, k_mean) * scale
        {
            let (qi8p, _gq1) = q_i8.device_ptr_mut(&stream);
            let (qscp, _gq2) = q_scale.device_ptr_mut(&stream);
            let (qbp, _gq3) = q_bias.device_ptr_mut(&stream);
            let (sqi, hqi, sq_pad_i) = (sq as i32, hq as i32, sq_pad as i32);
            let (sub_m, cmp_b) = (0i32, 1i32);
            let blocks = (bh_q * sq).div_ceil(8) as u32;
            let mut bq_q = f_quant.builder();
            bq_q.arg(&qp_in).arg(&kmp_r).arg(&qi8p).arg(&qscp).arg(&qbp)
                .arg(&bi).arg(&sqi).arg(&hqi).arg(&hkvi).arg(&di).arg(&sq_pad_i)
                .arg(&sub_m).arg(&cmp_b).arg(&scale);
            unsafe { bq_q.launch(LaunchConfig { grid_dim: (blocks.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
        }
    }

    // Drop F32 Q/K immediately — only V remains!
    drop(q_f32);
    drop(k_f32);
    drop(k_mean);

    // Prepare V for F32 PV fallback mode if !quant_pv
    let vt_f32 = if !quant_pv {
        let vt_base = v_f32.transpose(1, 2)?.contiguous()?; // [B, Hkv, Sk, D]
        if rep == 1 {
            Some(vt_base)
        } else {
            Some(vt_base.unsqueeze(2)?.expand((b, hkv, rep, sk, d))?.reshape((b, hq, sk, d))?.contiguous()?)
        }
    } else {
        None
    };

    struct QStateDp4a {
        q0: usize,
        nq: usize,
        nq_pad: usize,
        m: Tensor,
        l: Tensor,
        acc: Tensor,
    }
    let mut q_states = Vec::with_capacity(sq.div_ceil(bq));
    for q0 in (0..sq).step_by(bq) {
        let nq = bq.min(sq - q0);
        q_states.push(QStateDp4a {
            q0,
            nq,
            nq_pad: (nq + 3) & !3,
            m: Tensor::full(f32::NEG_INFINITY, (b, hq, nq, 1), dev_wrap)?,
            l: Tensor::zeros((b, hq, nq, 1), DType::F32, dev_wrap)?,
            acc: Tensor::zeros((b, hq, nq, d), DType::F32, dev_wrap)?,
        });
    }

    let max_nq = bq.min(sq);
    let max_nq_pad = (max_nq + 3) & !3;
    let max_nk = bk.min(sk);
    let max_nk_pad = (max_nk + 3) & !3;

    // Reusable scratch buffers (zero per-tile allocation overhead!)
    let mut s_i32_buf = unsafe { cdev.alloc::<i32>(bh_q * max_nq_pad * max_nk_pad)? };
    let p_f32_buf = if !quant_pv { Some(Tensor::zeros((b, hq, max_nq, max_nk), DType::F32, dev_wrap)?) } else { None };
    let mut p_i8_buf = if quant_pv { Some(unsafe { cdev.alloc::<u8>(bh_q * max_nq_pad * max_nk_pad)? }) } else { None };
    let mut p_scale_buf = if quant_pv { Some(unsafe { cdev.alloc::<f32>(bh_q * max_nq)? }) } else { None };
    let mut v_i8_buf = if quant_pv { Some(unsafe { cdev.alloc::<u8>(bh_kv * d * max_nk_pad)? }) } else { None };
    let mut v_scale_buf = if quant_pv { Some(unsafe { cdev.alloc::<f32>(bh_kv * d)? }) } else { None };
    let mut c_i32_buf = if quant_pv { Some(unsafe { cdev.alloc::<i32>(bh_q * max_nq_pad * d)? }) } else { None };

    let f_softmax = cdev.get_or_load_custom_func("online_softmax_i32_update", MODULE, ptx)?;
    let f_qv = if quant_pv { Some(cdev.get_or_load_custom_func("quant_v_tile_bhsd_i8", MODULE, ptx)?) } else { None };
    let f_acc = if quant_pv { Some(cdev.get_or_load_custom_func("acc_add_i32_scaled", MODULE, ptx)?) } else { None };

    for k0 in (0..sk).step_by(bk) {
        let nk = bk.min(sk - k0);
        let nk_pad = (nk + 3) & !3;
        let k_g_lo = k_global_offset + k0;
        let k_g_hi = k_g_lo + nk - 1;

        let any_q_visible = q_states.iter().any(|qs| {
            let q_g_lo = q_global_offset + qs.q0;
            let q_g_hi = q_g_lo + qs.nq - 1;
            if causal && (k_g_lo as isize) > (q_g_hi as isize) + causal_shift {
                return false;
            }
            if let Some(w) = window {
                if k_g_hi + w < q_g_lo || k_g_lo > q_g_hi + w {
                    return false;
                }
            }
            true
        });
        if !any_q_visible {
            continue;
        }

        let vc_f32 = if !quant_pv {
            Some(vt_f32.as_ref().unwrap().narrow(2, k0, nk)?.contiguous()?)
        } else {
            // Quantize V tile [k0..k0+nk] into v_i8_buf [B*Hkv, D, nk_pad] & v_scale_buf [B*Hkv, D]
            let (st_v, lv) = v_f32.storage_and_layout();
            let Storage::Cuda(cv) = &*st_v else { unreachable!() };
            let vp = dev_ptr(cv, lv)?;
            let (vi8p, _gv1) = v_i8_buf.as_mut().unwrap().device_ptr_mut(&stream);
            let (vscp, _gv2) = v_scale_buf.as_mut().unwrap().device_ptr_mut(&stream);
            let (bi, ski, hkvi, di, k0i, nki, nkpi) = (b as i32, sk as i32, hkv as i32, d as i32, k0 as i32, nk as i32, nk_pad as i32);
            let mut bqv = f_qv.as_ref().unwrap().builder();
            bqv.arg(&vp).arg(&vi8p).arg(&vscp).arg(&bi).arg(&ski).arg(&hkvi).arg(&di).arg(&k0i).arg(&nki).arg(&nkpi);
            unsafe { bqv.launch(LaunchConfig { grid_dim: ((bh_kv * d).min(65535) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
            None
        };

        for qs in &mut q_states {
            let nq = qs.nq;
            let nq_pad = qs.nq_pad;
            let q_g_lo = q_global_offset + qs.q0;
            let q_g_hi = q_g_lo + nq - 1;
            if causal && (k_g_lo as isize) > (q_g_hi as isize) + causal_shift {
                continue;
            }
            if let Some(w) = window {
                if k_g_hi + w < q_g_lo || k_g_lo > q_g_hi + w {
                    continue;
                }
            }

            // 2a. Q @ K^T via cublasGemmStridedBatchedEx (CUDA_R_8I -> CUDA_R_32I)
            {
                let (kp, _gk) = k_i8.device_ptr(&stream);
                let (qp, _gq) = q_i8.device_ptr(&stream);
                let (sp, _gs) = s_i32_buf.device_ptr_mut(&stream);
                let alpha = 1i32;
                let beta = 0i32;
                let stride_k = (sk_pad * d) as i64;
                let stride_q = (sq_pad * d) as i64;
                let stride_s = (nq_pad * nk_pad) as i64;
                with_cublas_stream(&cdev, |handle| -> Result<()> {
                    if false && rep == 1 {
                        unsafe {
                            cb_res::gemm_strided_batched_ex(
                                handle,
                                cb_sys::cublasOperation_t::CUBLAS_OP_T,
                                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                nk_pad as i32,
                                nq_pad as i32,
                                d as i32,
                                &alpha as *const i32 as *const std::ffi::c_void,
                                (kp + (k0 * d) as u64) as *const std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_8I,
                                d as i32,
                                stride_k,
                                (qp + (qs.q0 * d) as u64) as *const std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_8I,
                                d as i32,
                                stride_q,
                                &beta as *const i32 as *const std::ffi::c_void,
                                sp as *mut std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_32I,
                                nk_pad as i32,
                                stride_s,
                                bh_q as i32,
                                cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                                cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                            ).map_err(|e| candle_core::Error::Msg(format!("dp4a QK batchedEx: {e:?}")))?;
                        }
                    } else {
                        for b_idx in 0..b {
                            for hkv_idx in 0..hkv {
                                let kv_head = b_idx * hkv + hkv_idx;
                                for r_idx in 0..rep {
                                    let q_head = b_idx * hq + hkv_idx * rep + r_idx;
                                    unsafe {
                                        cb_res::gemm_ex(
                                            handle,
                                            cb_sys::cublasOperation_t::CUBLAS_OP_T,
                                            cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                            nk_pad as i32,
                                            nq_pad as i32,
                                            d as i32,
                                            &alpha as *const i32 as *const std::ffi::c_void,
                                            (kp + (kv_head * sk_pad * d + k0 * d) as u64) as *const std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_8I,
                                            d as i32,
                                            (qp + (q_head * sq_pad * d + qs.q0 * d) as u64) as *const std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_8I,
                                            d as i32,
                                            &beta as *const i32 as *const std::ffi::c_void,
                                            (sp as *mut i32).add(q_head * nq_pad * nk_pad) as *mut std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_32I,
                                            nk_pad as i32,
                                            cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                                            cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                                        ).map_err(|e| candle_core::Error::Msg(format!("dp4a QK GQA gemm_ex (m={nk_pad} n={nq_pad} k={d}): {e:?}")))?;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            }

            // Prepare P_f32 sub-view when !quant_pv
            let p_f32_tile = if !quant_pv {
                let pf = p_f32_buf.as_ref().unwrap();
                Some(pf.reshape((b * hq * max_nq * max_nk,))?.narrow(0, 0, bh_q * nq * nk)?.reshape((b, hq, nq, nk))?)
            } else {
                None
            };

            // 2b. Online Softmax update
            {
                let (sp_r, _gs) = s_i32_buf.device_ptr(&stream);
                let (qscp, _gq1) = q_scale.device_ptr(&stream);
                let (kscp, _gk1) = k_scale.device_ptr(&stream);
                let (qbp, _gqb) = q_bias.device_ptr(&stream);
                let (st_m, lm) = qs.m.storage_and_layout();
                let (st_l, ll) = qs.l.storage_and_layout();
                let (st_a, la) = qs.acc.storage_and_layout();
                let (Storage::Cuda(cm), Storage::Cuda(cl), Storage::Cuda(ca)) = (&*st_m, &*st_l, &*st_a) else { unreachable!() };
                let (mp, lp, ap) = (dev_ptr(cm, lm)?, dev_ptr(cl, ll)?, dev_ptr(ca, la)?);

                let (pf_ptr, pi8_ptr, psc_ptr): (u64, u64, u64) = if !quant_pv {
                    let (st_p, lp2) = p_f32_tile.as_ref().unwrap().storage_and_layout();
                    let Storage::Cuda(cp) = &*st_p else { unreachable!() };
                    (dev_ptr(cp, lp2)?, 0u64, 0u64)
                } else {
                    (0u64, p_i8_buf.as_mut().unwrap().device_ptr_mut(&stream).0, p_scale_buf.as_mut().unwrap().device_ptr_mut(&stream).0)
                };
                let total_rows = (bh_q * nq) as i64;
                let (hi, hkvi, nqi, nqpi, nki, nkpi, sqi, ski, di) = (
                    hq as i32, hkv as i32, nq as i32, nq_pad as i32, nk as i32, nk_pad as i32,
                    sq as i32, sk as i32, d as i32,
                );
                let (qg_l, kg_l, q0i, k0i) = (q_g_lo as i64, k_g_lo as i64, qs.q0 as i32, k0 as i32);
                let causal_i = if causal { 1i32 } else { 0i32 };
                let cs_l = causal_shift as i64;
                let win_l = window.map(|w| w as i64).unwrap_or(-1i64);
                let quant_p_i = if quant_pv { 1i32 } else { 0i32 };
                let mut bs = f_softmax.builder();
                bs.arg(&sp_r).arg(&qscp).arg(&kscp).arg(&qbp)
                  .arg(&mp).arg(&lp).arg(&ap)
                  .arg(&pf_ptr).arg(&pi8_ptr).arg(&psc_ptr)
                  .arg(&total_rows).arg(&hi).arg(&hkvi)
                  .arg(&nqi).arg(&nqpi).arg(&nki).arg(&nkpi)
                  .arg(&sqi).arg(&ski).arg(&di).arg(&scale)
                  .arg(&qg_l).arg(&kg_l).arg(&q0i).arg(&k0i)
                  .arg(&causal_i).arg(&cs_l).arg(&win_l).arg(&quant_p_i);
                unsafe { bs.launch(LaunchConfig { grid_dim: ((total_rows as usize).min(65535) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
            }

            // 2c. P @ V accumulation
            if !quant_pv {
                sgemm_strided_batched_add_f32(p_f32_tile.as_ref().unwrap(), vc_f32.as_ref().unwrap(), &qs.acc)?;
            } else {
                let stride_v = (d * nk_pad) as i64;
                let stride_p = (nq_pad * nk_pad) as i64;
                let stride_c = (nq_pad * d) as i64;
                {
                let (vi8p, _gv) = v_i8_buf.as_ref().unwrap().device_ptr(&stream);
                let (pi8p, _gp) = p_i8_buf.as_ref().unwrap().device_ptr(&stream);
                let (cip, _gc) = c_i32_buf.as_mut().unwrap().device_ptr_mut(&stream);
                let alpha = 1i32;
                let beta = 0i32;
                with_cublas_stream(&cdev, |handle| -> Result<()> {
                    if false && rep == 1 {
                        unsafe {
                            cb_res::gemm_strided_batched_ex(
                                handle,
                                cb_sys::cublasOperation_t::CUBLAS_OP_T,
                                cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                d as i32,
                                nq_pad as i32,
                                nk_pad as i32,
                                &alpha as *const i32 as *const std::ffi::c_void,
                                vi8p as *const std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_8I,
                                nk_pad as i32,
                                stride_v,
                                pi8p as *const std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_8I,
                                nk_pad as i32,
                                stride_p,
                                &beta as *const i32 as *const std::ffi::c_void,
                                cip as *mut std::ffi::c_void,
                                cb_sys::cudaDataType::CUDA_R_32I,
                                d as i32,
                                stride_c,
                                bh_q as i32,
                                cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                                cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                            ).map_err(|e| candle_core::Error::Msg(format!("dp4a PV batchedEx: {e:?}")))?;
                        }
                    } else {
                        for b_idx in 0..b {
                            for hkv_idx in 0..hkv {
                                let kv_head = b_idx * hkv + hkv_idx;
                                for r_idx in 0..rep {
                                    let q_head = b_idx * hq + hkv_idx * rep + r_idx;
                                    unsafe {
                                        cb_res::gemm_ex(
                                            handle,
                                            cb_sys::cublasOperation_t::CUBLAS_OP_T,
                                            cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                            d as i32,
                                            nq_pad as i32,
                                            nk_pad as i32,
                                            &alpha as *const i32 as *const std::ffi::c_void,
                                            (vi8p + (kv_head * d * nk_pad) as u64) as *const std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_8I,
                                            nk_pad as i32,
                                            (pi8p + (q_head * nq_pad * nk_pad) as u64) as *const std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_8I,
                                            nk_pad as i32,
                                            &beta as *const i32 as *const std::ffi::c_void,
                                            (cip as *mut i32).add(q_head * nq_pad * d) as *mut std::ffi::c_void,
                                            cb_sys::cudaDataType::CUDA_R_32I,
                                            d as i32,
                                            cb_sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                                            cb_sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                                        ).map_err(|e| candle_core::Error::Msg(format!("dp4a PV GQA gemm_ex (m={d} n={nq_pad} k={nk_pad}): {e:?}")))?;
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
                }

                let (st_a, la) = qs.acc.storage_and_layout();
                let Storage::Cuda(ca) = &*st_a else { unreachable!() };
                let ap = dev_ptr(ca, la)?;
                let (cip_r, _gc2) = c_i32_buf.as_ref().unwrap().device_ptr(&stream);
                let (pscp_r, _gp2) = p_scale_buf.as_ref().unwrap().device_ptr(&stream);
                let (vscp_r, _gv2) = v_scale_buf.as_ref().unwrap().device_ptr(&stream);
                let (bh_tot_i, hi, hkvi, nqi, nqpi, di) = (bh_q as i32, hq as i32, hkv as i32, nq as i32, nq_pad as i32, d as i32);
                let total_elems = bh_q * nq * d;
                let blocks = total_elems.div_ceil(256).min(65535) as u32;
                let mut ba = f_acc.as_ref().unwrap().builder();
                ba.arg(&ap).arg(&cip_r).arg(&pscp_r).arg(&vscp_r)
                  .arg(&bh_tot_i).arg(&hi).arg(&hkvi).arg(&nqi).arg(&nqpi).arg(&di);
                unsafe { ba.launch(LaunchConfig { grid_dim: (blocks.max(1), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
            }
        }
    }

    let mut out_chunks = Vec::with_capacity(q_states.len());
    let mut lse_chunks = Vec::with_capacity(q_states.len());
    for qs in q_states {
        let eps = Tensor::full(1e-38f32, (b, hq, qs.nq, 1), dev_wrap)?;
        let l_safe = qs.l.maximum(&eps)?;
        out_chunks.push(qs.acc.broadcast_div(&l_safe)?);
        lse_chunks.push((qs.m + l_safe.log()?)?);
    }
    let o = if out_chunks.len() == 1 { out_chunks.pop().unwrap() } else { Tensor::cat(&out_chunks, 2)? };
    let lse = if lse_chunks.len() == 1 { lse_chunks.pop().unwrap() } else { Tensor::cat(&lse_chunks, 2)? };
    Ok((o.transpose(1, 2)?.contiguous()?, lse))
}

struct MmqGgufF32 {
    gtype: crate::weights::GgmlType,
    out_features: usize,
    in_features: usize,
}

impl CustomOp2 for MmqGgufF32 {
    fn name(&self) -> &'static str {
        "mmq_gguf_f32"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("mmq_gguf_f32: cuda only")
    }

    fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, w: &CudaStorage, wl: &Layout) -> Result<(CudaStorage, Shape)> {
        use crate::weights::GgmlType;
        use candle_core::cuda_backend::cudarc::driver::{sys::CUdevice_attribute as A, DevicePtr};
        use std::ffi::c_void;

        need_contig(xl, "mmq_gguf_f32 x")?;
        need_contig(wl, "mmq_gguf_f32 raw_w")?;
        if x.dtype() != DType::F32 {
            candle_core::bail!("mmq_gguf_f32: x must be F32, got {:?}", x.dtype());
        }
        if w.dtype() != DType::U8 {
            candle_core::bail!("mmq_gguf_f32: raw_w must be U8, got {:?}", w.dtype());
        }

        let (m, k) = xl.shape().dims2()?;
        if k != self.in_features {
            candle_core::bail!("mmq_gguf_f32: in_features mismatch: expected {}, got {}", self.in_features, k);
        }
        let blk_elems = self.gtype.block_elements();
        let blk_bytes = self.gtype.block_bytes();
        if self.in_features % blk_elems != 0 {
            candle_core::bail!("mmq_gguf_f32: in_features {} not divisible by block_elements {}", self.in_features, blk_elems);
        }
        let expected_w_bytes = (self.out_features * self.in_features / blk_elems) * blk_bytes;
        if wl.shape().elem_count() != expected_w_bytes {
            candle_core::bail!("mmq_gguf_f32: raw_w size {} != expected {}", wl.shape().elem_count(), expected_w_bytes);
        }

        let cuda_dev = x.device().clone();
        let out = alloc_out(&cuda_dev, DType::F32, m * self.out_features)?;
        if m == 0 || self.out_features == 0 {
            return Ok((out, Shape::from((m, self.out_features))));
        }

        let ctx = cuda_dev.cuda_stream().context().clone();
        let major = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).w()?;
        let minor = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).w()?;
        let cc = major * 100 + minor * 10;
        if cc >= 700 {
            candle_core::bail!("mmq_gguf_f32: cc={cc} (>= 700) stream-K path is unverified; use F32/BF16 cuBLAS");
        }
        let nsm = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).w()?;
        let smpbo_optin = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .unwrap_or(0);
        let smpbo_base = ctx
            .attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .w()?;
        let smpbo = (smpbo_optin.max(smpbo_base)) as i64;

        let xp_orig = dev_ptr(x, xl)?;
        let wp = dev_ptr(w, wl)?;
        let op = out_ptr(&out)?;

        let needs_fp16_row_scale = matches!(
            self.gtype,
            GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_0
        );
        let ptx = ptx_for(&cuda_dev)?;
        let scaled_bufs = if needs_fp16_row_scale {
            let xs = unsafe { cuda_dev.alloc::<f32>(m * self.in_features)? };
            let rs = unsafe { cuda_dev.alloc::<f32>(m)? };
            let f_norm = cuda_dev.get_or_load_custom_func("row_scale_norm_f32", MODULE, ptx)?;
            let stream_tmp = cuda_dev.cuda_stream();
            let (xs_p, _g_xs) = xs.device_ptr(&stream_tmp);
            let (rs_p, _g_rs) = rs.device_ptr(&stream_tmp);
            let (mi, ki) = (m as i32, self.in_features as i32);
            let mut bld = f_norm.builder();
            bld.arg(&xp_orig).arg(&xs_p).arg(&rs_p).arg(&mi).arg(&ki);
            unsafe {
                bld.launch(LaunchConfig {
                    grid_dim: (m as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }.w()?;
            drop(_g_xs);
            drop(_g_rs);
            Some((xs, rs))
        } else {
            None
        };

        let ne0 = self.in_features.div_ceil(512) * 512;
        let vy_bytes = (ne0 / 128) * m * 144;
        let vy = unsafe { cuda_dev.alloc::<u8>(vy_bytes)? };
        let stream = cuda_dev.cuda_stream();
        let (vy_ptr, _g_vy) = vy.device_ptr(&stream);
        let scaled_guard = scaled_bufs.as_ref().map(|(xs, _)| xs.device_ptr(&stream));
        let xp_quant = scaled_guard.as_ref().map(|(p, _)| *p).unwrap_or(xp_orig);
        let stream_ptr = stream.cu_stream() as *mut c_void;

        let (k_i64, m_i64, n_i64) = (self.in_features as i64, m as i64, self.out_features as i64);
        let stride_row_x = (self.in_features / blk_elems) as i64;
        let ne0_i64 = ne0 as i64;

        unsafe {
            match self.gtype {
                GgmlType::Q2K => candle_kernels::ffi::launch_mmq_quantize_q8_1_D2S6(
                    xp_quant as *const c_void, std::ptr::null(), vy_ptr as *mut c_void, 0,
                    k_i64, k_i64, m_i64 * k_i64, m_i64 * k_i64,
                    ne0_i64, m_i64, 1, 1, stream_ptr,
                ),
                GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_0 => candle_kernels::ffi::launch_mmq_quantize_q8_1_DS4(
                    xp_quant as *const c_void, std::ptr::null(), vy_ptr as *mut c_void, 0,
                    k_i64, k_i64, m_i64 * k_i64, m_i64 * k_i64,
                    ne0_i64, m_i64, 1, 1, stream_ptr,
                ),
                GgmlType::Q3K | GgmlType::Q6K | GgmlType::Q8_0 => candle_kernels::ffi::launch_mmq_quantize_q8_1_D4(
                    xp_quant as *const c_void, std::ptr::null(), vy_ptr as *mut c_void, 0,
                    k_i64, k_i64, m_i64 * k_i64, m_i64 * k_i64,
                    ne0_i64, m_i64, 1, 1, stream_ptr,
                ),
                other => candle_core::bail!("mmq_gguf_f32: unsupported GgmlType {:?}", other),
            }

            match self.gtype {
                GgmlType::Q4_0 => candle_kernels::ffi::launch_mmq_gguf_q4_0(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q8_0 => candle_kernels::ffi::launch_mmq_gguf_q8_0(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q2K => candle_kernels::ffi::launch_mmq_gguf_q2_k(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q3K => candle_kernels::ffi::launch_mmq_gguf_q3_k(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q4K => candle_kernels::ffi::launch_mmq_gguf_q4_k(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q5K => candle_kernels::ffi::launch_mmq_gguf_q5_k(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                GgmlType::Q6K => candle_kernels::ffi::launch_mmq_gguf_q6_k(
                    std::ptr::null_mut(), wp as *const c_void, vy_ptr as *const c_void, op as *mut c_void,
                    k_i64, n_i64, m_i64, stride_row_x, n_i64, cc, nsm, smpbo, 32, stream_ptr,
                ),
                other => candle_core::bail!("mmq_gguf_f32: unsupported GgmlType {:?}", other),
            }
        }
        drop(scaled_guard);
        drop(_g_vy);

        if let Some((_, ref rs)) = scaled_bufs {
            let f_un = cuda_dev.get_or_load_custom_func("row_unscale_inplace_f32", MODULE, ptx)?;
            let (rs_p, _g_rs) = rs.device_ptr(&stream);
            let (mi, ni) = (m as i32, self.out_features as i32);
            let total = (m * self.out_features) as u32;
            let mut bld = f_un.builder();
            bld.arg(&op).arg(&rs_p).arg(&mi).arg(&ni);
            unsafe {
                bld.launch(LaunchConfig {
                    grid_dim: (total.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
            }.w()?;
        }

        Ok((out, Shape::from((m, self.out_features))))
    }
}

/// Fused __dp4a native MMQ matmul (`x [M, K] F32` @ `raw_w [N, K]` quantized GGUF) -> `[M, N] F32`.
/// Supported on sm_61+ (Pascal __dp4a) through Ampere without intermediate F32 weight dequantization.
pub fn mmq_q4k_q6k_dp4a(
    x: &Tensor,
    raw_w: &Tensor,
    gtype: crate::weights::GgmlType,
    out_features: usize,
    in_features: usize,
    out_dtype: DType,
) -> Result<Tensor> {
    use crate::weights::GgmlType;
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    if !matches!(gtype, GgmlType::Q4K | GgmlType::Q6K) {
        candle_core::bail!("mmq_q4k_q6k_dp4a: only Q4K and Q6K supported, got {:?}", gtype);
    }
    let dev = x.device();
    let cuda_dev = match dev {
        candle_core::Device::Cuda(c) => c,
        _ => candle_core::bail!("mmq_q4k_q6k_dp4a: CUDA required"),
    };
    let (m, k) = x.dims2()?;
    if k != in_features {
        candle_core::bail!("mmq_q4k_q6k_dp4a: K mismatch expected {in_features}, got {k}");
    }
    if in_features % 256 != 0 {
        candle_core::bail!("mmq_q4k_q6k_dp4a: K={in_features} must be divisible by 256");
    }
    let expected_bytes = (out_features * (in_features / 256)) * gtype.block_bytes();
    if raw_w.elem_count() != expected_bytes {
        candle_core::bail!("mmq_q4k_q6k_dp4a: raw_w size {} != expected {}", raw_w.elem_count(), expected_bytes);
    }
    let y = Tensor::zeros((m, out_features), out_dtype, dev)?;
    if m == 0 || out_features == 0 {
        return Ok(y);
    }
    let xc = x.contiguous()?;
    let rw = raw_w.contiguous()?;
    let x_kind = kind_of(xc.dtype())?;
    let y_kind = kind_of(out_dtype)?;
    let ptx = ptx_for(cuda_dev)?;

    let total_blocks = m * (k / 32);
    let xq = unsafe { cuda_dev.alloc::<u8>(total_blocks * 32)? };
    let xds = unsafe { cuda_dev.alloc::<f32>(total_blocks * 2)? };
    let stream = cuda_dev.cuda_stream();
    let xp = tensor_dev_ptr(&xc)?;
    let wp = tensor_dev_ptr(&rw)?;
    let yp = tensor_dev_ptr(&y)?;
    let (xq_p, _g_xq) = xq.device_ptr(&stream);
    let (xds_p, _g_xds) = xds.device_ptr(&stream);

    let f_q = cuda_dev.get_or_load_custom_func("quantize_q8_1_any", MODULE, ptx)?;
    let tb_i = total_blocks as i32;
    let mut bq = f_q.builder();
    bq.arg(&xp).arg(&x_kind).arg(&xq_p).arg(&xds_p).arg(&tb_i);
    unsafe {
        bq.launch(LaunchConfig {
            grid_dim: ((total_blocks as u32).div_ceil(8), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;

    let use_bn128 = m > 64 && out_features >= 2048;
    let kname = match (gtype, use_bn128) {
        (GgmlType::Q4K, true)  => "gemm_q4_k_dp4a_bn128",
        (GgmlType::Q4K, false) => "gemm_q4_k_dp4a_bn64",
        (GgmlType::Q6K, true)  => "gemm_q6_k_dp4a_bn128",
        (GgmlType::Q6K, false) => "gemm_q6_k_dp4a_bn64",
        _ => unreachable!(),
    };
    let bn = if use_bn128 { 128u32 } else { 64u32 };
    let f_g = cuda_dev.get_or_load_custom_func(kname, MODULE, ptx)?;
    let (mi, ni, ki) = (m as i32, out_features as i32, in_features as i32);
    let mut bg = f_g.builder();
    bg.arg(&xq_p).arg(&xds_p).arg(&wp).arg(&yp).arg(&y_kind).arg(&mi).arg(&ni).arg(&ki);
    unsafe {
        bg.launch(LaunchConfig {
            grid_dim: ((out_features as u32).div_ceil(bn), (m as u32).div_ceil(64), 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        })
    }.w()?;
    drop(_g_xq);
    drop(_g_xds);
    Ok(y)
}

pub fn rope_ltx25(x: &Tensor, cos_t: &Tensor, sin_t: &Tensor, split_pe: bool) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    if dims.len() < 3 {
        candle_core::bail!("rope_ltx25 expects >=3D [..., S, H, D], got {:?}", dims);
    }
    let d = dims[dims.len() - 1];
    let h = dims[dims.len() - 2];
    let half = d / 2;
    let total_rows = x.elem_count() / (h * d);
    let xc = x.contiguous()?;
    let cc = cos_t.to_dtype(DType::F32)?.contiguous()?;
    let sc = sin_t.to_dtype(DType::F32)?.contiguous()?;
    let c_dims = cc.dims();
    if c_dims.len() < 3 || c_dims[c_dims.len() - 1] != half {
        candle_core::bail!("rope_ltx25 cos shape {:?} mismatch with D/2={half}", c_dims);
    }
    let cos_heads = c_dims[c_dims.len() - 2];
    if cos_heads != 1 && cos_heads != h {
        candle_core::bail!("rope_ltx25 cos_heads={cos_heads} expected 1 or {h}");
    }
    if xc.device().is_cuda() {
        let cuda_dev = match xc.device() {
            candle_core::Device::Cuda(c) => c,
            _ => unreachable!(),
        };
        let out = Tensor::zeros(dims.as_slice(), xc.dtype(), xc.device())?;
        let total_pairs = (total_rows * h * half) as u64;
        if total_pairs == 0 { return Ok(out); }
        let func = cuda_dev.get_or_load_custom_func("rope_ltx25", MODULE, ptx_for(cuda_dev)?)?;
        let xp = tensor_dev_ptr(&xc)?;
        let cp = tensor_dev_ptr(&cc)?;
        let sp = tensor_dev_ptr(&sc)?;
        let op = tensor_dev_ptr(&out)?;
        let xkind = kind_of(xc.dtype())?;
        let okind = xkind;
        let (hi, di, chi, spi) = (h as i32, d as i32, cos_heads as i32, if split_pe { 1i32 } else { 0i32 });
        let mut bld = func.builder();
        bld.arg(&xp).arg(&xkind).arg(&cp).arg(&sp).arg(&op).arg(&okind)
           .arg(&total_pairs).arg(&hi).arg(&di).arg(&chi).arg(&spi);
        unsafe { bld.launch(grid_for(total_pairs as usize)) }.w()?;
        return Ok(out);
    }
    let orig_dt = xc.dtype();
    let xf = xc.to_dtype(DType::F32)?.reshape((total_rows, h, d))?;
    let cf = cc.reshape((total_rows, cos_heads, half))?.broadcast_as((total_rows, h, half))?;
    let sf = sc.reshape((total_rows, cos_heads, half))?.broadcast_as((total_rows, h, half))?;
    let out = if split_pe {
        let x0 = xf.narrow(2, 0, half)?;
        let x1 = xf.narrow(2, half, half)?;
        let y0 = ((&x0 * &cf)? - (&x1 * &sf)?)?;
        let y1 = ((&x0 * &sf)? + (&x1 * &cf)?)?;
        Tensor::cat(&[y0, y1], 2)?
    } else {
        let xr = xf.reshape((total_rows, h, half, 2))?;
        let x0 = xr.narrow(3, 0, 1)?.squeeze(3)?;
        let x1 = xr.narrow(3, 1, 1)?.squeeze(3)?;
        let y0 = ((&x0 * &cf)? - (&x1 * &sf)?)?.unsqueeze(3)?;
        let y1 = ((&x0 * &sf)? + (&x1 * &cf)?)?.unsqueeze(3)?;
        Tensor::cat(&[y0, y1], 3)?.reshape((total_rows, h, d))?
    };
    out.reshape(dims)?.to_dtype(orig_dt)
}

pub fn na3d_fwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kernel: (usize, usize, usize),
    causal: (bool, bool, bool),
    scale: f32,
) -> Result<Tensor> {
    na3d_fwd_q_slice(q, k, v, kernel, causal, scale, 0)
}

/// 3D Neighborhood Attention for Q temporal slice  over full KV .
pub fn na3d_fwd_q_slice(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kernel: (usize, usize, usize),
    causal: (bool, bool, bool),
    scale: f32,
    q_t_off: usize,
) -> Result<Tensor> {
    let qd = q.dims();
    let kd = k.dims();
    if qd.len() != 6 || kd.len() != 6 || v.dims() != kd
        || qd[0] != kd[0] || qd[2] != kd[2] || qd[3] != kd[3] || qd[4] != kd[4] || qd[5] != kd[5]
        || q_t_off + qd[1] > kd[1]
    {
        candle_core::bail!("na3d_fwd_q_slice shape mismatch: q={:?} k={:?} v={:?} q_t_off={}", qd, kd, v.dims(), q_t_off);
    }
    let (b, t_q, h, w, nh, d) = (qd[0], qd[1], qd[2], qd[3], qd[4], qd[5]);
    let t = kd[1];
    if q.device().is_cuda() && d <= 128 {
        let cuda_dev = match q.device() {
            candle_core::Device::Cuda(c) => c,
            _ => unreachable!(),
        };
        let qc = q.contiguous()?;
        let kc = k.contiguous()?;
        let vc = v.contiguous()?;
        let dt = qc.dtype();
        let kind = kind_of(dt)?;
        let out = Tensor::zeros((b, t_q, h, w, nh, d), dt, qc.device())?;
        let total_q = b * t_q * h * w * nh;
        if total_q == 0 { return Ok(out); }
        let use_quad = d <= 64;
        let kname = if use_quad { "na3d_fwd_d64_quad2x2" } else { "na3d_fwd" };
        let func = cuda_dev.get_or_load_custom_func(kname, MODULE, ptx_for(cuda_dev)?)?;
        let (qp, kp_d, vp, op) = (tensor_dev_ptr(&qc)?, tensor_dev_ptr(&kc)?, tensor_dev_ptr(&vc)?, tensor_dev_ptr(&out)?);
        let cm = (if causal.0 { 1i32 } else { 0 }) | (if causal.1 { 2 } else { 0 }) | (if causal.2 { 4 } else { 0 });
        let (bi, ti, hi, wi, nhi, di) = (b as i32, t as i32, h as i32, w as i32, nh as i32, d as i32);
        let (kti, khi, kwi) = (kernel.0 as i32, kernel.1 as i32, kernel.2 as i32);
        let (tqi, qoffi) = (t_q as i32, q_t_off as i32);
        let mut bld = func.builder();
        bld.arg(&qp).arg(&kp_d).arg(&vp).arg(&kind).arg(&op).arg(&kind)
           .arg(&bi).arg(&ti).arg(&hi).arg(&wi).arg(&nhi).arg(&di)
           .arg(&kti).arg(&khi).arg(&kwi).arg(&cm).arg(&scale)
           .arg(&tqi).arg(&qoffi);
        let w_pairs = w.div_ceil(2);
        let total_warps = if use_quad { b * t_q * h.div_ceil(2) * w_pairs * nh } else { b * t_q * h * w_pairs * nh };
        let grid_x = total_warps.div_ceil(8) as u32;
        unsafe {
            bld.launch(LaunchConfig { grid_dim: (grid_x, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 })
        }.w()?;
        return Ok(out);
    }
    let orig_dt = q.dtype();
    let qv = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let kv = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let vv = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let mut ov = vec![0.0f32; qv.len()];
    let axis_bounds = |pos: usize, len: usize, kw: usize, c: bool| -> (usize, usize) {
        if c {
            (pos.saturating_add(1).saturating_sub(kw), pos + 1)
        } else {
            let ke = kw.min(len);
            let lo = len - ke;
            let s = pos.saturating_sub(ke / 2).min(lo);
            (s, s + ke)
        }
    };
    let stride_w = nh * d;
    let stride_h = w * stride_w;
    let stride_t = h * stride_h;
    let stride_b = t * stride_t;
    let stride_qb = t_q * stride_t;
    let max_win = kernel.0 * kernel.1 * kernel.2;
    let mut scores = Vec::with_capacity(max_win);
    let mut coords = Vec::with_capacity(max_win);
    for bi in 0..b {
        for iq in 0..t_q {
            let tq = iq + q_t_off;
            let (ts, te) = axis_bounds(tq, t, kernel.0, causal.0);
            for hq in 0..h {
                let (hs, he) = axis_bounds(hq, h, kernel.1, causal.1);
                for wq in 0..w {
                    let (ws, we) = axis_bounds(wq, w, kernel.2, causal.2);
                    for head in 0..nh {
                        let qoff = bi * stride_qb + iq * stride_t + hq * stride_h + wq * stride_w + head * d;
                        let qsl = &qv[qoff..qoff + d];
                        scores.clear();
                        coords.clear();
                        let mut mx = f32::NEG_INFINITY;
                        for it in ts..te {
                            for ih in hs..he {
                                for iw in ws..we {
                                    let koff = bi * stride_b + it * stride_t + ih * stride_h + iw * stride_w + head * d;
                                    let ksl = &kv[koff..koff + d];
                                    let mut dot = 0.0f32;
                                    for i in 0..d { dot += qsl[i] * ksl[i]; }
                                    let s = dot * scale;
                                    if s > mx { mx = s; }
                                    scores.push(s);
                                    coords.push(koff);
                                }
                            }
                        }
                        let mut sum = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - mx).exp();
                            sum += *s;
                        }
                        let inv = 1.0f32 / sum.max(1e-38f32);
                        let osl = &mut ov[qoff..qoff + d];
                        for (&p, &koff) in scores.iter().zip(coords.iter()) {
                            let w_p = p * inv;
                            let vsl = &vv[koff..koff + d];
                            for i in 0..d { osl[i] += w_p * vsl[i]; }
                        }
                    }
                }
            }
        }
    }
    Tensor::from_vec(ov, (b, t, h, w, nh, d), q.device())?.to_dtype(orig_dt)
}

pub fn snake_beta(x: &Tensor, alpha: &Tensor, beta: &Tensor, log_params: bool) -> Result<Tensor> {
    let (b, c, l) = x.dims3()?;
    let xc = x.contiguous()?;
    let ac = alpha.to_dtype(DType::F32)?.reshape((c,))?.contiguous()?;
    let bc = beta.to_dtype(DType::F32)?.reshape((c,))?.contiguous()?;
    if xc.device().is_cuda() {
        let cuda_dev = match xc.device() {
            candle_core::Device::Cuda(cdev) => cdev,
            _ => unreachable!(),
        };
        let dt = xc.dtype();
        let out = Tensor::zeros((b, c, l), dt, xc.device())?;
        let total = (b * c * l) as u64;
        if total == 0 { return Ok(out); }
        let func = cuda_dev.get_or_load_custom_func("snake_beta", MODULE, ptx_for(cuda_dev)?)?;
        let (xp, ap, bp, op) = (tensor_dev_ptr(&xc)?, tensor_dev_ptr(&ac)?, tensor_dev_ptr(&bc)?, tensor_dev_ptr(&out)?);
        let xkind = kind_of(dt)?;
        let (ci, l_u64, log_i) = (c as i32, l as u64, if log_params { 1i32 } else { 0 });
        let mut bld = func.builder();
        bld.arg(&xp).arg(&xkind).arg(&ap).arg(&bp).arg(&op).arg(&xkind)
           .arg(&log_i).arg(&total).arg(&ci).arg(&l_u64);
        unsafe { bld.launch(grid_for(total as usize)) }.w()?;
        return Ok(out);
    }
    let dt = xc.dtype();
    let xf = xc.to_dtype(DType::F32)?;
    let a = if log_params { ac.exp()? } else { ac }.reshape((1, c, 1))?;
    let bt = if log_params { bc.exp()? } else { bc }.reshape((1, c, 1))?;
    let inv_b = (bt + 1e-9f64)?.recip()?;
    let s = xf.broadcast_mul(&a)?.sin()?;
    let s2 = (&s * &s)?;
    (&xf + &s2.broadcast_mul(&inv_b)?)?.to_dtype(dt)
}

pub fn mmq_dp4a_q4k_q6k_stats(dev: &candle_core::CudaDevice) -> Result<Vec<(&'static str, i32, i32)>> {
    let ptx = ptx_for(dev)?;
    let mut out = Vec::new();
    for name in [
        "quantize_q8_1_any",
        "gemm_q4_k_dp4a_bn64",
        "gemm_q4_k_dp4a_bn128",
        "gemm_q6_k_dp4a_bn64",
        "gemm_q6_k_dp4a_bn128",
        "rope_ltx25",
        "na3d_fwd",
        "na3d_fwd_d64_quad2x2",
        "snake_beta",
    ] {
        let f = dev.get_or_load_custom_func(name, MODULE, ptx)?;
        out.push((name, f.num_regs().w()?, f.local_size_bytes().w()?));
    }
    Ok(out)
}

pub fn mmq_gguf_f32(
    x: &Tensor,
    raw_w: &Tensor,
    gtype: crate::weights::GgmlType,
    out_features: usize,
    in_features: usize,
) -> Result<Tensor> {
    if matches!(gtype, crate::weights::GgmlType::Q4K | crate::weights::GgmlType::Q6K) && in_features % 256 == 0 {
        return mmq_q4k_q6k_dp4a(x, raw_w, gtype, out_features, in_features, DType::F32);
    }
    let x_f32 = if x.dtype() == DType::F32 {
        x.contiguous()?
    } else {
        x.to_dtype(DType::F32)?.contiguous()?
    };
    let rw = raw_w.contiguous()?;
    let y = x_f32.apply_op2_no_bwd(&rw, &MmqGgufF32 { gtype, out_features, in_features })?;
    if { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var("H3_NAN_CHECK").map(|v| v == "1").unwrap_or(false)) } {
        let yv = y.flatten_all()?.to_vec1::<f32>()?;
        let nn = yv.iter().filter(|v| !v.is_finite()).count();
        if nn > 0 {
            let xv = x_f32.flatten_all()?.to_vec1::<f32>()?;
            let x_nn = xv.iter().filter(|v| !v.is_finite()).count();
            let x_max = xv.iter().filter(|v| v.is_finite()).fold(0f32, |a, &b| a.max(b.abs()));
            println!("[MMQ_NAN_CAUGHT {:?} {:?}->{:?}] x_max={x_max:.2} x_nan={x_nn} y_nan={nn}/{}", gtype, x_f32.dims(), y.dims(), yv.len());
            candle_core::bail!("MMQ output NaN ({:?} shape {:?}, x_max={x_max:.2}, x_nan={x_nn}, y_nan={nn})", gtype, y.dims());
        }
    }
    Ok(y)
}

#[cfg(test)]
mod mmq_tests {
    use super::*;
    use crate::weights::GgmlType;

    fn make_raw_quant(gtype: GgmlType, n: usize, k: usize, dev: &candle_core::Device) -> Result<Tensor> {
        let nb = (n * k) / gtype.block_elements();
        let bb = gtype.block_bytes();
        let mut raw = vec![0u8; nb * bb];
        let mut state: u64 = 0x9e3779b97f4a7c15;
        let mut next_u8 = || -> u8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        };
        for b in 0..nb {
            let off = b * bb;
            for i in 0..bb {
                raw[off + i] = next_u8();
            }
            match gtype {
                GgmlType::Q2K => {
                    raw[off + 80] = 0x1e; raw[off + 81] = 0x25;
                    raw[off + 82] = 0xab; raw[off + 83] = 0x21;
                }
                GgmlType::Q3K => {
                    raw[off + 108] = 0x1e; raw[off + 109] = 0x25;
                }
                GgmlType::Q4K => {
                    raw[off] = 0x1e; raw[off + 1] = 0x25;
                    raw[off + 2] = 0xab; raw[off + 3] = 0x21;
                }
                GgmlType::Q6K => {
                    raw[off + 208] = 0x1e; raw[off + 209] = 0x25;
                }
                GgmlType::Q8_0 => {
                    raw[off] = 0x1e; raw[off + 1] = 0x25;
                }
                _ => {}
            }
        }
        Tensor::from_vec(raw, (nb * bb,), dev)
    }

    fn metrics(a: &[f32], b: &[f32]) -> (f64, f64, usize) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut diff2 = 0.0f64;
        let mut nans = 0usize;
        for (&x, &y) in a.iter().zip(b.iter()) {
            if !x.is_finite() { nans += 1; continue; }
            let fx = x as f64;
            let fy = y as f64;
            dot += fx * fy;
            na += fx * fx;
            nb += fy * fy;
            diff2 += (fx - fy) * (fx - fy);
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        let rel_l2 = diff2.sqrt() / (nb.sqrt() + 1e-12);
        (cos, rel_l2, nans)
    }

    #[test]
    fn test_sm61_mmq_dp4a_parity_and_bench() -> Result<()> {
        let dev = candle_core::Device::new_cuda(0)?;
        
        // 0) Stress test dynamic range (x_max=80000 SwiGLU spike, 1e-5 low-energy audio, zero rows) & multi-shapes
        for &(gtype, m, k, n) in &[
            (GgmlType::Q2K, 1usize, 768usize, 5376usize),
            (GgmlType::Q2K, 7usize, 2304usize, 5376usize),
            (GgmlType::Q2K, 122usize, 14336usize, 5376usize),
            (GgmlType::Q2K, 512usize, 5376usize, 5376usize),
            (GgmlType::Q4K, 122usize, 5376usize, 5376usize),
            (GgmlType::Q3K, 512usize, 5376usize, 5376usize),
            (GgmlType::Q8_0, 512usize, 5376usize, 5376usize),
        ] {
            let rw = make_raw_quant(gtype, n, k, &dev)?;
            let mut x_host = vec![0f32; m * k];
            for r in 0..m {
                if m > 20 && (10..20).contains(&r) { continue; } // all-zero rows
                let scale = if r == 0 { 80000.0f32 } else if r % 3 == 1 { 1e-5f32 } else { 0.8f32 };
                for c in 0..k {
                    let v = (((r * 131 + c * 977) % 1009) as f32 / 504.5 - 1.0) * scale;
                    x_host[r * k + c] = v;
                }
            }
            let x = Tensor::from_vec(x_host, (m, k), &dev)?;
            let w_ref = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
            let y_ref = x.matmul(&w_ref.t()?)?;
            let y_mmq = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            dev.synchronize()?;

            let a = y_mmq.flatten_all()?.to_vec1::<f32>()?;
            let b = y_ref.flatten_all()?.to_vec1::<f32>()?;
            let (cos, rel_l2, nans) = metrics(&a, &b);
            println!("[mmq parity {:?} {}x{}x{}] cos={:.8} rel_L2={:.4}% nans={}", gtype, m, k, n, cos, rel_l2 * 100.0, nans);
            assert_eq!(nans, 0, "NaN/Inf in mmq_gguf_f32 for {:?}", gtype);
            assert!(cos >= 0.9995, "cos too low for {:?} {}x{}x{}: {}", gtype, m, k, n, cos);
            assert!(rel_l2 <= 0.005, "rel_L2 too high for {:?} {}x{}x{}: {}", gtype, m, k, n, rel_l2);
        }
        if false {
        for gtype in [GgmlType::Q2K] {
            let (m, k, n) = (512usize, 5376usize, 5376usize);
            let rw = make_raw_quant(gtype, n, k, &dev)?;
            let mut x_host = vec![0f32; m * k];
            for r in 0..m {
                if (10..20).contains(&r) { continue; }
                let scale = if (20..40).contains(&r) { 1e-3f32 } else { 0.8f32 };
                for c in 0..k {
                    let v = (((r * 131 + c * 977) % 1009) as f32 / 504.5 - 1.0) * scale;
                    x_host[r * k + c] = v;
                }
            }
            let x = Tensor::from_vec(x_host, (m, k), &dev)?;
            let w_ref = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
            let y_ref = x.matmul(&w_ref.t()?)?;
            let y_mmq = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            dev.synchronize()?;

            let a = y_mmq.flatten_all()?.to_vec1::<f32>()?;
            let b = y_ref.flatten_all()?.to_vec1::<f32>()?;
            let (cos, rel_l2, nans) = metrics(&a, &b);
            println!("[mmq parity {:?} {}x{}x{}] cos={:.8} rel_L2={:.4}% nans={}", gtype, m, k, n, cos, rel_l2 * 100.0, nans);
            assert_eq!(nans, 0, "NaN/Inf in mmq_gguf_f32 for {:?}", gtype);
            assert!(cos >= 0.9995, "cos too low for {:?}: {}", gtype, cos);
            assert!(rel_l2 <= 0.005, "rel_L2 too high for {:?}: {}", gtype, rel_l2);
        }
        }

        let cases = [
            (GgmlType::Q2K, 2048usize, 5376usize, 5376usize),
            (GgmlType::Q2K, 4096usize, 5376usize, 21504usize),
            (GgmlType::Q2K, 2048usize, 14336usize, 5376usize),
            (GgmlType::Q3K, 2048usize, 5376usize, 21504usize),
        ];
        for (gtype, m, k, n) in cases {
            let rw = make_raw_quant(gtype, n, k, &dev)?;
            let x = Tensor::randn(0f32, 0.8f32, (m, k), &dev)?;

            let w0 = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
            let _ = x.matmul(&w0.t()?)?;
            let _ = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            dev.synchronize()?;

            let iters = 5usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let w = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
                let _y = x.matmul(&w.t()?)?;
            }
            dev.synchronize()?;
            let cublas_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _y = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            }
            dev.synchronize()?;
            let mmq_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            println!(
                "[mmq bench {:?} M={} K={} N={}] dequant+cublas={:.2}ms mmq_dp4a={:.2}ms speedup={:.2}x",
                gtype, m, k, n, cublas_ms, mmq_ms, cublas_ms / mmq_ms
            );
        }

        let cuda_dev = match &dev {
            candle_core::Device::Cuda(c) => c,
            _ => unreachable!(),
        };
        for (kname, regs, local_b) in mmq_dp4a_q4k_q6k_stats(cuda_dev)? {
            println!("[kernel stats {}] regs={} local_bytes={}", kname, regs, local_b);
            if kname != "snake_beta" {
                assert_eq!(local_b, 0, "register spill detected in {} (local_bytes={})", kname, local_b);
            }
        }

        for &(gtype, m, k, n) in &[
            (GgmlType::Q4K, 128usize, 4096usize, 4096usize),
            (GgmlType::Q6K, 128usize, 4096usize, 4096usize),
            (GgmlType::Q4K, 32usize,  4096usize, 2048usize),
            (GgmlType::Q6K, 32usize,  4096usize, 2048usize),
        ] {
            let rw = make_raw_quant(gtype, n, k, &dev)?;
            let x = Tensor::randn(0f32, 0.8f32, (m, k), &dev)?;
            let w_ref = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
            let y_ref = x.matmul(&w_ref.t()?)?;
            let y_mmq = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            let x_bf = x.to_dtype(DType::BF16)?;
            let y_bf = mmq_q4k_q6k_dp4a(&x_bf, &rw, gtype, n, k, DType::BF16)?.to_dtype(DType::F32)?;
            dev.synchronize()?;
            let ref_v = y_ref.flatten_all()?.to_vec1::<f32>()?;
            let (cos_f, l2_f, nan_f) = metrics(&y_mmq.flatten_all()?.to_vec1::<f32>()?, &ref_v);
            let (cos_b, l2_b, nan_b) = metrics(&y_bf.flatten_all()?.to_vec1::<f32>()?, &ref_v);
            println!("[ltx25 dp4a parity {:?} {}x{}x{}] f32: cos={:.8} l2={:.4}% | bf16: cos={:.8} l2={:.4}%",
                gtype, m, k, n, cos_f, l2_f * 100.0, cos_b, l2_b * 100.0);
            assert_eq!(nan_f + nan_b, 0);
            assert!(cos_f >= 0.9997, "cos_f too low for {:?}: {}", gtype, cos_f);
            assert!(cos_b >= 0.9995, "cos_b too low for {:?}: {}", gtype, cos_b);
        }

        for (gtype, m, k, n) in [
            (GgmlType::Q4K, 1024usize, 4096usize, 4096usize),
            (GgmlType::Q4K, 1024usize, 4096usize, 12288usize),
            (GgmlType::Q6K, 1024usize, 4096usize, 4096usize),
        ] {
            let rw = make_raw_quant(gtype, n, k, &dev)?;
            let x = Tensor::randn(0f32, 0.8f32, (m, k), &dev)?;
            let w0 = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
            let _ = x.matmul(&w0.t()?)?;
            let _ = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            dev.synchronize()?;
            let iters = 5usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let w = dequant_gguf(&rw, gtype, n, k, DType::F32)?;
                let _ = x.matmul(&w.t()?)?;
            }
            dev.synchronize()?;
            let cublas_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = mmq_gguf_f32(&x, &rw, gtype, n, k)?;
            }
            dev.synchronize()?;
            let dp4a_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let tops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / (dp4a_ms * 1e9);
            println!("[ltx25 dp4a bench {:?} M={} K={} N={}] dequant+cublas={:.2}ms dp4a={:.2}ms ({:.2} TOPS, speedup={:.2}x)",
                gtype, m, k, n, cublas_ms, dp4a_ms, tops, cublas_ms / dp4a_ms);
        }

        {
            let q = Tensor::randn(0f32, 0.7f32, (1usize, 3usize, 6usize, 8usize, 4usize, 64usize), &dev)?;
            let k = Tensor::randn(0f32, 0.7f32, (1usize, 3usize, 6usize, 8usize, 4usize, 64usize), &dev)?;
            let v = Tensor::randn(0f32, 0.7f32, (1usize, 3usize, 6usize, 8usize, 4usize, 64usize), &dev)?;
            let out_gpu = na3d_fwd(&q, &k, &v, (3, 7, 7), (false, false, false), 1.0f32 / 8.0f32)?;
            let out_cpu = na3d_fwd(&q.to_device(&candle_core::Device::Cpu)?, &k.to_device(&candle_core::Device::Cpu)?, &v.to_device(&candle_core::Device::Cpu)?, (3, 7, 7), (false, false, false), 1.0f32 / 8.0f32)?;
            let (c_na, l2_na, nan_na) = metrics(&out_gpu.flatten_all()?.to_vec1::<f32>()?, &out_cpu.flatten_all()?.to_vec1::<f32>()?);
            println!("[na3d parity] cos={:.8} rel_L2={:.4}% nans={}", c_na, l2_na * 100.0, nan_na);
            assert!(nan_na == 0 && c_na >= 0.99999);

            let rx = Tensor::randn(0f32, 1.0f32, (2usize, 16usize, 32usize, 128usize), &dev)?;
            let rc = Tensor::randn(0f32, 0.5f32, (2usize, 16usize, 32usize, 64usize), &dev)?;
            let rs = Tensor::randn(0f32, 0.5f32, (2usize, 16usize, 32usize, 64usize), &dev)?;
            for split_pe in [true, false] {
                let rg = rope_ltx25(&rx, &rc, &rs, split_pe)?;
                let rcpu = rope_ltx25(&rx.to_device(&candle_core::Device::Cpu)?, &rc.to_device(&candle_core::Device::Cpu)?, &rs.to_device(&candle_core::Device::Cpu)?, split_pe)?;
                let (cr, l2r, nanr) = metrics(&rg.flatten_all()?.to_vec1::<f32>()?, &rcpu.flatten_all()?.to_vec1::<f32>()?);
                println!("[rope_ltx25 split={}] cos={:.8} rel_L2={:.6}%", split_pe, cr, l2r * 100.0);
                assert!(nanr == 0 && cr >= 0.999999);
            }

            let sx = Tensor::randn(0f32, 1.0f32, (1usize, 16usize, 256usize), &dev)?;
            let sa = Tensor::randn(0f32, 0.3f32, (16usize,), &dev)?;
            let sb = Tensor::randn(0f32, 0.3f32, (16usize,), &dev)?;
            let sg = snake_beta(&sx, &sa, &sb, true)?;
            let sc = snake_beta(&sx.to_device(&candle_core::Device::Cpu)?, &sa.to_device(&candle_core::Device::Cpu)?, &sb.to_device(&candle_core::Device::Cpu)?, true)?;
            let (cs_b, l2s, nans_b) = metrics(&sg.flatten_all()?.to_vec1::<f32>()?, &sc.flatten_all()?.to_vec1::<f32>()?);
            println!("[snake_beta parity] cos={:.8} rel_L2={:.6}%", cs_b, l2s * 100.0);
            assert!(nans_b == 0 && cs_b >= 0.999999);
        }
        Ok(())
    }
}


#[cfg(test)]
mod int8_dp4a_tests {
    use super::*;

    #[test]
    fn test_sm61_int8_dp4a_parity_and_bench() -> anyhow::Result<()> {
        use candle_core::Device;
        let dev = candle_core::Device::new_cuda(0)?;
        let cc = crate::attn8::arch_of_device(&dev).map(|(_, c)| c).unwrap_or(0);
        println!("[int8_dp4a test] device cc=sm_{}", cc);

        let shapes = [
            (1usize, 768usize, 5376usize),
            (7usize, 5376usize, 5376usize),
            (122usize, 5376usize, 21504usize),
            (512usize, 14336usize, 5376usize),
            (2048usize, 5376usize, 5376usize),
        ];
        for (m, k, n) in shapes {
            let w_f = Tensor::randn(0f32, 0.5f32, (n, k), &dev)?;
            let scale = (&w_f.abs()?.max_keepdim(1)? / 127.0f64)?.clamp(1e-30, f64::MAX)?.contiguous()?;
            let qf = w_f.broadcast_div(&scale)?.round()?.clamp(-127.0, 127.0)?;
            let w_u8 = qf.ge(0.0)?.where_cond(&qf, &(&qf + 256.0)?)?.to_dtype(DType::U8)?.contiguous()?;
            let bias = Tensor::randn(0f32, 0.05f32, (n,), &dev)?;

            let mut xv = Tensor::randn(0f32, 1.0f32, (m, k), &dev)?.to_vec2::<f32>()?;
            if m >= 3 {
                xv[0].iter_mut().for_each(|v| *v *= 100.0);
                xv[1].fill(0.0);
            }
            let x = Tensor::new(xv, &dev)?;

            let xr = crate::weights::rotate_activation(&x, 256)?;
            let w_deq = dequant_i8(&w_u8, &scale, DType::F32)?;
            let y_ref = xr.matmul(&w_deq.t()?)?.broadcast_add(&bias)?;

            let y_dp4a = int8_linear_ex(&xr, &w_u8, &scale, Some(&bias), DType::F32, false, false)?;
            let y_dp4a_rot = int8_linear_ex(&x, &w_u8, &scale, Some(&bias), DType::F32, false, true)?;
            {
                let drv = y_dp4a_rot.flatten_all()?.to_vec1::<f32>()?;
                let rv2 = y_ref.flatten_all()?.to_vec1::<f32>()?;
                let mut d2 = 0f64; let mut nr2 = 0f64; let mut nd2 = 0f64;
                for (&a, &b) in rv2.iter().zip(&drv) { d2 += (a as f64)*(b as f64); nr2 += (a as f64)*(a as f64); nd2 += (b as f64)*(b as f64); }
                let cos_rot = d2 / (nr2.sqrt() * nd2.sqrt() + 1e-12);
                assert!(cos_rot >= 0.9999, "fused rot2_any cos below 0.9999: {cos_rot}");
            }

            let rv = y_ref.flatten_all()?.to_vec1::<f32>()?;
            let dv = y_dp4a.flatten_all()?.to_vec1::<f32>()?;
            let nans = dv.iter().filter(|v| !v.is_finite()).count();
            let mut dot = 0f64;
            let mut nr = 0f64;
            let mut nd = 0f64;
            let mut err2 = 0f64;
            for (&a, &b) in rv.iter().zip(&dv) {
                let (af, bf) = (a as f64, b as f64);
                dot += af * bf;
                nr += af * af;
                nd += bf * bf;
                err2 += (af - bf) * (af - bf);
            }
            let cos = dot / (nr.sqrt() * nd.sqrt() + 1e-12);
            let rel_l2 = (err2.sqrt()) / (nr.sqrt() + 1e-12);
            println!("[int8_dp4a parity M={} K={} N={}] nan={} cos={:.8} rel_L2={:.4}%", m, k, n, nans, cos, rel_l2 * 100.0);
            assert_eq!(nans, 0);
            assert!(cos >= 0.9999, "cos below 0.9999: {cos}");
            assert!(rel_l2 <= 0.015, "rel_L2 too high: {rel_l2}");
        }

        let w_bad = Tensor::zeros((5, 256), DType::U8, &dev)?;
        let s_bad = Tensor::ones((5, 1), DType::F32, &dev)?;
        let x_bad = Tensor::ones((4, 256), DType::F32, &dev)?;
        assert!(int8_linear_ex(&x_bad, &w_bad, &s_bad, None, DType::F32, false, false).is_err());

        for (m, k, n) in [(2048usize, 5376usize, 14336usize), (2048usize, 14336usize, 5376usize)] {
            let w_u8 = Tensor::zeros((n, k), DType::U8, &dev)?;
            let scale = Tensor::ones((n, 1), DType::F32, &dev)?;
            let x = Tensor::randn(0f32, 0.8f32, (m, k), &dev)?;

            let w0 = dequant_i8(&w_u8, &scale, DType::F32)?;
            let _ = x.matmul(&w0.t()?)?;
            let _ = int8_linear_ex(&x, &w_u8, &scale, None, DType::F32, false, false)?;
            dev.synchronize()?;

            let iters = 5usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let w = dequant_i8(&w_u8, &scale, DType::F32)?;
                let _ = x.matmul(&w.t()?)?;
            }
            dev.synchronize()?;
            let f32_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = int8_linear_ex(&x, &w_u8, &scale, None, DType::F32, false, false)?;
            }
            dev.synchronize()?;
            let dp4a_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let _ = int8_linear_ex(&x, &w_u8, &scale, None, DType::F32, false, true)?;
            dev.synchronize()?;
            let t2 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = int8_linear_ex(&x, &w_u8, &scale, None, DType::F32, false, true)?;
            }
            dev.synchronize()?;
            let dp4a_rot_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            println!("[int8_dp4a bench M={} K={} N={}] f32_cublas={:.2}ms int8_dp4a={:.2}ms int8_dp4a_rot={:.2}ms speedup={:.2}x", m, k, n, f32_ms, dp4a_ms, dp4a_rot_ms, f32_ms / dp4a_ms);
        }
        // DEF-418: Golden swiglu + fused rotation parity (nan=0, cos >= 0.9999)
        {
            let (m, k, f) = (64usize, 512usize, 256usize);
            let w_f = Tensor::randn(0f32, 0.4f32, (2 * f, k), &dev)?;
            let scale = (&w_f.abs()?.max_keepdim(1)? / 127.0f64)?.clamp(1e-30, f64::MAX)?.contiguous()?;
            let qf = w_f.broadcast_div(&scale)?.round()?.clamp(-127.0, 127.0)?;
            let w_u8 = qf.ge(0.0)?.where_cond(&qf, &(&qf + 256.0)?)?.to_dtype(DType::U8)?.contiguous()?;
            let bias = Tensor::randn(0f32, 0.05f32, (2 * f,), &dev)?;
            let x = Tensor::randn(0f32, 0.8f32, (m, k), &dev)?;

            let xr = crate::weights::rotate_activation(&x, 256)?;
            let w_deq = dequant_i8(&w_u8, &scale, DType::F32)?;
            let lin_ref = xr.matmul(&w_deq.t()?)?.broadcast_add(&bias)?;
            let y_ref = crate::ops::swiglu(&lin_ref)?;

            let y_fused = int8_linear_ex(&x, &w_u8, &scale, Some(&bias), DType::F32, true, true)?;
            let rv = y_ref.flatten_all()?.to_vec1::<f32>()?;
            let fv = y_fused.flatten_all()?.to_vec1::<f32>()?;
            let nans = fv.iter().filter(|v| !v.is_finite()).count();
            let mut dot = 0f64; let mut nr = 0f64; let mut nf = 0f64;
            for (&a, &b) in rv.iter().zip(&fv) {
                dot += (a as f64) * (b as f64); nr += (a as f64) * (a as f64); nf += (b as f64) * (b as f64);
            }
            let cos = dot / (nr.sqrt() * nf.sqrt() + 1e-12);
            println!("[DEF-418 swiglu+rot golden M={} K={} F={}] nan={} cos={:.8}", m, k, f, nans, cos);
            assert_eq!(nans, 0);
            assert!(cos >= 0.9999, "swiglu+rot golden cos below 0.9999: {cos}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod fused_rot_policy_tests {
    use super::fused_rot_policy as p;
    #[test]
    fn matrix() {
        assert!(p(true, Some(61), None));
        assert!(!p(true, Some(75), None));
        assert!(!p(true, Some(86), None));
        assert!(!p(true, Some(61), Some(false)));
        assert!(p(true, Some(86), Some(true)));
        assert!(!p(false, None, None));
        assert!(!p(false, None, Some(true)));
        assert!(!p(true, None, None));
    }
}

/// Rowwise quantization health telemetry (DEF-418).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct QuantTelemetry {
    pub nan_inf_rows: u32,
    pub zero_rows: u32,
    pub high_crest_rows: u32,
}

pub fn inspect_quant_telemetry(x: &Tensor) -> Result<QuantTelemetry> {
    use candle_core::cuda_backend::cudarc::driver::DevicePtr;
    let k = x.dim(candle_core::D::Minus1)?;
    let rows = x.elem_count() / k;
    let x2 = x.reshape((rows, k))?.contiguous()?;
    let (st_guard, l) = x2.storage_and_layout();
    let Storage::Cuda(cs) = &*st_guard else {
        candle_core::bail!("inspect_quant_telemetry: cuda only");
    };
    let dev = cs.device();
    let stream = dev.cuda_stream();
    let stats_t = Tensor::zeros((3,), DType::U32, x.device())?;
    let (stats_guard, stats_l) = stats_t.storage_and_layout();
    let Storage::Cuda(stats_cs) = &*stats_guard else { unreachable!() };
    let f = dev.get_or_load_custom_func("quant_telemetry_rows", MODULE, ptx_for(dev)?)?;
    {
        let xp = dev_ptr(cs, l)?;
        let sp = dev_ptr(stats_cs, stats_l)?;
        let kind = kind_of(x2.dtype())?;
        let ki = k as i32;
        let mut b = f.builder();
        b.arg(&xp).arg(&kind).arg(&ki).arg(&sp);
        unsafe { b.launch(LaunchConfig { grid_dim: (rows as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }) }.w()?;
    }
    drop(stats_guard);
    let host = stats_t.to_vec1::<u32>()?;
    Ok(QuantTelemetry { nan_inf_rows: host[0], zero_rows: host[1], high_crest_rows: host[2] })
}

#[cfg(test)]
mod quant_telemetry_tests {
    use super::*;
    #[test]
    fn test_def418_quant_telemetry_guard() -> anyhow::Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else { return Ok(()); };
        // Row 0: normal gaussian (crest ~ 3-4), Row 1: zero row, Row 2: heavy spike (crest > 6.2), Row 3: NaN
        let mut rows = vec![vec![0.0f32; 256]; 4];
        for (i, v) in rows[0].iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin();
        }
        // rows[1] stays all zero
        for (i, v) in rows[2].iter_mut().enumerate() {
            *v = if i == 0 { 15.0 } else { 0.1 };
        }
        rows[3][10] = f32::NAN;
        let t = Tensor::new(rows, &dev)?;
        let tel = inspect_quant_telemetry(&t)?;
        assert_eq!(tel.nan_inf_rows, 1, "expected 1 NaN row: {tel:?}");
        assert_eq!(tel.zero_rows, 1, "expected 1 zero row: {tel:?}");
        assert_eq!(tel.high_crest_rows, 1, "expected 1 high-crest row: {tel:?}");
        Ok(())
    }

    #[test]
    fn test_def426_49307_isolation() -> anyhow::Result<()> {
        let Ok(dev) = candle_core::Device::new_cuda(0) else { return Ok(()); };
        let s = 49307usize;
        // 1. to_scaled_f16 / from_scaled_f16 on (49307, 6144)
        let x = Tensor::randn(0.0f32, 1.0f32, (s, 6144), &dev)?;
        let sf = to_scaled_f16(&x)?;
        let xr = from_scaled_f16(&sf)?;
        let xv = x.flatten_all()?.to_vec1::<f32>()?;
        let xrv = xr.flatten_all()?.to_vec1::<f32>()?;
        let dot: f64 = xv.iter().zip(&xrv).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na: f64 = xv.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = xrv.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        println!("[DEF-426] scaled_f16(49307,6144) cos={:.8} std_in={:.4} std_out={:.4}", dot / (na * nb), na / (xv.len() as f64).sqrt(), nb / (xrv.len() as f64).sqrt());

        // 2. flash_attn_dp4a_d128_lse full-dense at s=49307, h=1, d=128
        let q = Tensor::randn(0.0f32, 1.0f32, (1, s, 1, 128), &dev)?.to_dtype(DType::F16)?;
        let k = Tensor::randn(0.0f32, 1.0f32, (1, s, 1, 128), &dev)?.to_dtype(DType::F16)?;
        let v = Tensor::randn(0.0f32, 1.0f32, (1, s, 1, 128), &dev)?.to_dtype(DType::F16)?;
        let scale = 1.0f32 / (128.0f32).sqrt();
        let (out, _lse) = flash_attn_dp4a_d128_lse(&q, &k, &v, scale, false, None, 0, 0, s, s)?;
        let q0 = q.narrow(1, 0, 16)?.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [16, 128]
        let kf = k.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [s, 128]
        let vf = v.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?; // [s, 128]
        let scores = (q0.matmul(&kf.t()?)? * (scale as f64))?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let ref0 = probs.matmul(&vf)?;
        let got0 = out.narrow(1, 0, 16)?.squeeze(0)?.squeeze(1)?.to_dtype(DType::F32)?;
        let rv = ref0.flatten_all()?.to_vec1::<f32>()?;
        let gv = got0.flatten_all()?.to_vec1::<f32>()?;
        let dot2: f64 = rv.iter().zip(&gv).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let nr: f64 = rv.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let ng: f64 = gv.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        println!("[DEF-426] flash_attn_dp4a_d128_lse(s=49307,w=None) cos={:.8} std_ref={:.4} std_got={:.4}", dot2 / (nr * ng), nr / (rv.len() as f64).sqrt(), ng / (gv.len() as f64).sqrt());

        // 3. PinnedAttBuffer write_group_async + fetch_chunk_gathered at s=49307, g=4, w=1536
        let pbuf = crate::pinned_att::PinnedAttBuffer::new(s, 4, 1536, 4)?;
        let mut refs = Vec::new();
        for g in 0..4 {
            let og = Tensor::randn(0.0f32, 1.0f32, (s, 1536), &dev)?;
            pbuf.write_group_async(g, &og)?;
            refs.push(og);
        }
        dev.synchronize()?;
        let n = 4096usize;
        let staging = Tensor::zeros((4, n, 1536), DType::F32, &dev)?;
        let dst = Tensor::zeros((n, 6144), DType::F32, &dev)?;
        pbuf.fetch_chunk_gathered(0, n, &staging, &dst)?;
        dev.synchronize()?;
        let ref_cat = Tensor::cat(&refs.iter().map(|r| r.narrow(0, 0, n)).collect::<Result<Vec<_>>>()?, 1)?;
        let diff = (dst - ref_cat)?.abs()?.max_all()?.to_scalar::<f32>()?;
        println!("[DEF-426] PinnedAttBuffer(s=49307,g=4,w=1536) max_abs_diff={:.6}", diff);
        Ok(())
    }


    #[test]
    fn test_flash_attn_dp4a_d64_tails() -> Result<()> {
        let dev = candle_core::Device::new_cuda(0)?;
        if !dp4a_attn_supported(&dev) { return Ok(()); }
        let cases = [(1usize, 1usize), (63, 63), (65, 65), (17, 65), (129, 63)];
        for (sq, sk) in cases {
            let q = Tensor::randn(0f32, 0.5f32, (1, sq, 4, 64), &dev)?;
            let k = Tensor::randn(0f32, 0.5f32, (1, sk, 4, 64), &dev)?;
            let v = Tensor::randn(0f32, 0.5f32, (1, sk, 4, 64), &dev)?;
            let scale = 1.0f32 / 8.0f32;
            let (out, _lse) = flash_attn_dp4a_d64_lse(&q, &k, &v, scale, false, None, 0, 0, sq, sk)?;
            // F32 reference
            let qt = q.transpose(1, 2)?.contiguous()?;
            let kt = k.transpose(1, 2)?.contiguous()?.transpose(2, 3)?.contiguous()?;
            let vt = v.transpose(1, 2)?.contiguous()?;
            let sc = (qt.matmul(&kt)? * (scale as f64))?;
            let pr = candle_nn::ops::softmax_last_dim(&sc)?;
            let rref = pr.matmul(&vt)?.transpose(1, 2)?.contiguous()?;
            let ov = out.flatten_all()?.to_vec1::<f32>()?;
            let rv = rref.flatten_all()?.to_vec1::<f32>()?;
            let (mut dot, mut no, mut nr, mut nans) = (0f64, 0f64, 0f64, 0usize);
            for (&a, &b) in ov.iter().zip(&rv) {
                if !a.is_finite() { nans += 1; }
                dot += a as f64 * b as f64;
                no += a as f64 * a as f64;
                nr += b as f64 * b as f64;
            }
            let cos = dot / (no.sqrt() * nr.sqrt());
            println!("[FA_D64_TAIL sq={sq} sk={sk}] nans={nans} cos={cos:.6}");
            assert_eq!(nans, 0);
            assert!(cos >= 0.999, "d64 cos below 0.999: {cos}");
        }
        Ok(())
    }

    #[test]
    fn test_unswizzle_w4a4_kn_matches_nk() -> Result<()> {
        let dev = candle_core::Device::new_cuda(0)?;
        if !dp4a_attn_supported(&dev) { return Ok(()); }
        let (m, k, n) = (64usize, 512usize, 128usize);
        // Fill non-zero deterministic pattern via CPU
        let pat: Vec<u32> = (0..(n / 8) * (k / 64) * 32 * 2).map(|i| ((i.wrapping_mul(2654435761)) & 0x77777777) as u32).collect();
        let b_pre = Tensor::from_vec(pat, (n / 8, k / 64, 32, 2), &dev)?;
        let sc_v: Vec<half::f16> = (0..n * (k / 256)).map(|i| half::f16::from_f32(0.01f32 + ((i % 13) as f32) * 0.003)).collect();
        let s_grp = Tensor::from_vec(sc_v, (n, k / 256), &dev)?;
        let x = Tensor::randn(0f32, 0.5f32, (m, k), &dev)?;
        let (w_nk, sc_nk) = unswizzle_ampere_w4a4_to_i8_slot(0, &b_pre, &s_grp, n, k)?;
        let (w_kn, sc_kn) = unswizzle_ampere_w4a4_to_i8_slot_kn(1, &b_pre, &s_grp, n, k)?;
        let y_tn = int8_linear_ex_opt(&x, &w_nk, &sc_nk, None, DType::F32, false, false, false)?;
        let y_nn = int8_linear_ex_opt(&x, &w_kn, &sc_kn, None, DType::F32, false, false, true)?;
        let v1 = y_tn.flatten_all()?.to_vec1::<f32>()?;
        let v2 = y_nn.flatten_all()?.to_vec1::<f32>()?;
        let max_abs = v1.iter().zip(&v2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[W4A4_KN_PARITY] max_abs={max_abs:.6e}");
        assert!(max_abs == 0.0, "TN vs NN must be bit-exact, got max_abs={max_abs}");
        // Also test swiglu epilogue parity
        let y_sw_tn = int8_linear_ex_opt(&x, &w_nk, &sc_nk, None, DType::F32, true, false, false)?;
        let y_sw_nn = int8_linear_ex_opt(&x, &w_kn, &sc_kn, None, DType::F32, true, false, true)?;
        let s1 = y_sw_tn.flatten_all()?.to_vec1::<f32>()?;
        let s2 = y_sw_nn.flatten_all()?.to_vec1::<f32>()?;
        let sw_max = s1.iter().zip(&s2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("[W4A4_KN_SWIGLU_PARITY] max_abs={sw_max:.6e}");
        assert!(sw_max == 0.0, "TN vs NN swiglu must be bit-exact, got {sw_max}");
        Ok(())
    }
}

#[test]
fn test_transpose_i8_nk_to_kn_parity() -> Result<()> {
    let dev = candle_core::Device::new_cuda(0)?;
    let (m, n, k) = (17usize, 264usize, 132usize);
    let w_vec: Vec<u8> = (0..(n * k)).map(|i| (((i * 37 + 13) % 121) as i8 - 60) as u8).collect();
    let x_vec: Vec<f32> = (0..(m * k)).map(|i| ((i * 17 + 5) % 97) as f32 * 0.01 - 0.48).collect();
    let s_vec: Vec<f32> = (0..n).map(|i| 0.005 + (i % 13) as f32 * 0.001).collect();
    let w_nk = Tensor::from_vec(w_vec, (n, k), &dev)?;
    let x = Tensor::from_vec(x_vec, (m, k), &dev)?;
    let s = Tensor::from_vec(s_vec, (n,), &dev)?;
    let w_kn = transpose_i8_nk_to_kn(&w_nk, n, k)?;
    assert_eq!(w_kn.dims2()?, (k, n));
    let ref_y = int8_linear_ex_opt(&x, &w_nk, &s, None, DType::F32, false, false, false)?.flatten_all()?.to_vec1::<f32>()?;
    let kn_y = int8_linear_ex_opt(&x, &w_kn, &s, None, DType::F32, false, false, true)?.flatten_all()?.to_vec1::<f32>()?;
    let max_abs = ref_y.iter().zip(&kn_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("TRANSPOSE_I8_KN_PARITY max_abs={max_abs:.6e}");
    assert_eq!(max_abs, 0.0);
    // Also verify fused swiglu split parity
    let ref_sw = int8_linear_ex_opt(&x, &w_nk, &s, None, DType::F32, true, false, false)?.flatten_all()?.to_vec1::<f32>()?;
    let kn_sw = int8_linear_ex_opt(&x, &w_kn, &s, None, DType::F32, true, false, true)?.flatten_all()?.to_vec1::<f32>()?;
    let max_abs_sw = ref_sw.iter().zip(&kn_sw).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("TRANSPOSE_I8_KN_SWIGLU_PARITY max_abs={max_abs_sw:.6e}");
    assert_eq!(max_abs_sw, 0.0);
    Ok(())
}
