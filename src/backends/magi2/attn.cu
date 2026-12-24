// Non-interleaved RoPE matching MAGI-2 `apply_rotary_emb_torch(x, cos_emb, sin_emb, interleaved=False)`
// x: [S, H, D], cos_emb/sin_emb: [S, ro_half] (ro_dim = ro_half * 2 <= D)
// Note: repeat(cos, "... d -> ... 1 (2 d)") duplicates each element across [0..ro_half) -> [0..ro_dim)
// Wait! Let's check exact einops repeat: "(2 d)" means [c0, c1, ..., c_{r-1}, c0, c1, ..., c_{r-1}]!
// And rotate_half(x, interleaved=False): cat([-x[..., r:], x[..., :r]], dim=-1)!
extern "C" __global__ void magi2_rope_f32(
    float* __restrict__ x,
    const float* __restrict__ cos_emb,
    const float* __restrict__ sin_emb,
    int S, int H, int D, int ro_half
) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    if (s >= S || h >= H) return;
    int i = threadIdx.x; // 0 .. ro_half - 1
    if (i >= ro_half) return;
    float* xh = x + ((size_t)s * H + h) * D;
    float c = cos_emb[(size_t)s * ro_half + i];
    float sn = sin_emb[(size_t)s * ro_half + i];
    float x0 = xh[i];
    float x1 = xh[i + ro_half];
    xh[i] = x0 * c - x1 * sn;
    xh[i + ro_half] = x1 * c + x0 * sn;
}

extern "C" __global__ void magi2_attn_init_sink_f32(
    float* __restrict__ m_arr, float* __restrict__ l_arr, float* __restrict__ acc,
    int tq, int d, const float* __restrict__ sink_dev, int h, int has_sink
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tq) {
        m_arr[i] = has_sink ? sink_dev[h] : -1e30f;
        l_arr[i] = has_sink ? 1.0f : 0.0f;
    }
    int tot = tq * d;
    for (int idx = i; idx < tot; idx += gridDim.x * blockDim.x) acc[idx] = 0.0f;
}

extern "C" __global__ void magi2_attn_online_softmax_f32(
    float* __restrict__ scores, float* __restrict__ m_arr, float* __restrict__ l_arr,
    float* __restrict__ acc, int tq, int tk, int d
) {
    int r = blockIdx.x;
    if (r >= tq) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float* srow = scores + (size_t)r * tk;
    float rm = -1e38f;
    for (int j = tid; j < tk; j += blockDim.x) rm = fmaxf(rm, srow[j]);
    for (int off = 16; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, off));
    __shared__ float sm[8];
    __shared__ float sh_m, sh_a;
    if (lane == 0) sm[warp] = rm;
    __syncthreads();
    if (warp == 0) {
        float bm = (tid < 8) ? sm[tid] : -1e38f;
        for (int off = 4; off > 0; off >>= 1) bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        if (tid == 0) {
            float m_old = m_arr[r];
            float m_new = (bm > m_old) ? bm : m_old;
            sh_m = m_new;
            sh_a = expf(m_old - m_new);
            m_arr[r] = m_new;
        }
    }
    __syncthreads();
    float m_new = sh_m, alpha = sh_a, vsum = 0.0f;
    for (int j = tid; j < tk; j += blockDim.x) {
        float e = expf(srow[j] - m_new);
        srow[j] = e;
        vsum += e;
    }
    for (int off = 16; off > 0; off >>= 1) vsum += __shfl_xor_sync(0xffffffffu, vsum, off);
    if (lane == 0) sm[warp] = vsum;
    __syncthreads();
    if (warp == 0) {
        float bs = (tid < 8) ? sm[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor_sync(0xffffffffu, bs, off);
        if (tid == 0) l_arr[r] = l_arr[r] * alpha + bs;
    }
    if (tid < d) acc[(size_t)r * d + tid] *= alpha;
}

extern "C" __global__ void magi2_attn_finalize_f32(
    const float* __restrict__ acc, const float* __restrict__ l_arr,
    float* __restrict__ out_h, int tq, int d
) {
    int r = blockIdx.x, c = threadIdx.x;
    if (r < tq && c < d) {
        out_h[(size_t)r * d + c] = acc[(size_t)r * d + c] / (l_arr[r] + 1e-12f);
    }
}

extern "C" __global__ void fa_k_mean_bshd(
    const float* __restrict__ K, float* __restrict__ k_mean,
    int B, int Sk, int Hkv, int D
) {
    int total = B * Hkv * D;
    __shared__ float ssum[256];
    for (int col = blockIdx.x; col < total; col += gridDim.x) {
        int bh = col / D, d = col - bh * D;
        int b = bh / Hkv, h = bh - b * Hkv;
        const float* base = K + ((size_t)b * Sk * Hkv + h) * D + d;
        size_t stride = (size_t)Hkv * D;
        float acc = 0.0f;
        for (int s = threadIdx.x; s < Sk; s += blockDim.x) acc += base[(size_t)s * stride];
        ssum[threadIdx.x] = acc;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) k_mean[col] = (Sk > 0) ? (ssum[0] / (float)Sk) : 0.0f;
        __syncthreads();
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
    int causal, long long causal_shift, long long window, long long q_g_lo, long long k_g_lo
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

    for (int bc = bc_lo; bc <= bc_hi; ++bc) {
        int k_base = bc * 64;
        {
            const int4* K4 = (const int4*)(K8 + ((size_t)bh_kv * Sk_pad + k_base) * 128);
            const int4* V4 = (const int4*)(V8 + ((size_t)bh_kv * num_bc + bc) * 128 * 64);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int idx = tid + p * 256;
                int r = idx >> 3;
                int c16 = idx & 7;
                *(int4*)(sm_K + r * 144 + c16 * 16) = (k_base + r < Sk) ? K4[r * 8 + c16] : make_int4(0, 0, 0, 0);
                int vd = idx >> 2;
                int vk16 = idx & 3;
                *(int4*)(sm_V + vd * 80 + vk16 * 16) = V4[idx];
            }
            if (tid < 64) sm_kscale[tid] = (k_base + tid < Sk) ? Ks[(size_t)bh_kv * Sk + k_base + tid] : 0.0f;
            if (tid < 128) sm_vscale[tid] = Vs[((size_t)bh_kv * num_bc + bc) * 128 + tid];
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


// Exact attention sink fusion using base-e LSE returned by flash_attn_dp4a_d128:
// out_with_sink = out_no_sink * exp(LSE) / (exp(LSE) + exp(sink[h])) = out_no_sink * sigmoid(LSE - sink[h])
extern "C" __global__ void magi2_apply_sink_lse_f32(
    float* __restrict__ O,
    const float* __restrict__ LSE,
    const float* __restrict__ sink,
    int S, int H
) {
    int sh = blockIdx.x;
    if (sh >= S * H) return;
    int s = sh / H;
    int h = sh - s * H;
    float lse = LSE[(size_t)h * S + s];
    float g = 1.0f / (1.0f + expf(sink[h] - lse));
    int d = threadIdx.x;
    if (d < 128) O[(size_t)sh * 128 + d] *= g;
}
