typedef int int32_t;

// Fused 1-pass MultiModalityRMSNorm + [S, 12288] @ phi_T[24, 12288]^T (inv_rms factored out!)
extern "C" __global__ void magi2_mhc_s1_norm_phi_v4(
    const float* __restrict__ s,
    const float* __restrict__ norm_w,
    const float* __restrict__ phi_T,
    const int32_t* __restrict__ cu_sizes,
    int num_mod,
    float* __restrict__ h_fused,
    int S, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= S) return;
    int tid = threadIdx.x;
    int m = 0;
    if (num_mod > 1) {
        for (int i = 0; i < num_mod; ++i) {
            if (t >= cu_sizes[i] && t < cu_sizes[i + 1]) { m = i; break; }
        }
    }
    const float4* s4 = (const float4*)(s + (size_t)t * D);
    const float4* w4 = (const float4*)(norm_w + (size_t)m * D);
    int D4 = D >> 2;
    float sum_sq = 0.0f;
    float acc[24];
    #pragma unroll
    for (int o = 0; o < 24; ++o) acc[o] = 0.0f;
    for (int c4 = tid; c4 < D4; c4 += blockDim.x) {
        float4 x = s4[c4];
        float4 w = w4[c4];
        sum_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, sum_sq))));
        float xwx = x.x * (w.x + 1.0f);
        float xwy = x.y * (w.y + 1.0f);
        float xwz = x.z * (w.z + 1.0f);
        float xww = x.w * (w.w + 1.0f);
        #pragma unroll
        for (int o = 0; o < 24; ++o) {
            float4 p = ((const float4*)(phi_T + (size_t)o * D))[c4];
            acc[o] = fmaf(xwx, p.x, fmaf(xwy, p.y, fmaf(xwz, p.z, fmaf(xww, p.w, acc[o]))));
        }
    }
    __shared__ float smem[25][8];
    int wid = tid >> 5, lane = tid & 31;
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    if (lane == 0) smem[24][wid] = sum_sq;
    #pragma unroll
    for (int o = 0; o < 24; ++o) {
        float v = acc[o];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) smem[o][wid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_sq += smem[24][w];
        float inv_rms = rsqrtf(tot_sq / (float)D + eps);
        float* out_row = h_fused + (size_t)t * 24;
        #pragma unroll
        for (int o = 0; o < 24; ++o) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += smem[o][w];
            out_row[o] = tot * inv_rms;
        }
    }
}

extern "C" __global__ void magi2_mhc_s2_apply_hpre(
    const float* __restrict__ s,
    const float* __restrict__ h_fused,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ bias_pre,
    float* __restrict__ out,
    int S, int C, float matmul_scale
) {
    int t = blockIdx.x;
    if (t >= S) return;
    __shared__ float hp[4];
    if (threadIdx.x < 4) {
        int i = threadIdx.x;
        float z = alpha_pre[0] * matmul_scale * h_fused[(size_t)t * 24 + i] + bias_pre[i];
        hp[i] = 1.0f / (1.0f + expf(-z));
    }
    __syncthreads();
    const float4* s4 = (const float4*)(s + (size_t)t * 4 * C);
    float4* o4 = (float4*)(out + (size_t)t * C);
    int C4 = C >> 2;
    float p0 = hp[0], p1 = hp[1], p2 = hp[2], p3 = hp[3];
    for (int c = threadIdx.x; c < C4; c += blockDim.x) {
        float4 a = s4[c];
        float4 b = s4[C4 + c];
        float4 d = s4[2 * C4 + c];
        float4 e = s4[3 * C4 + c];
        float4 r;
        r.x = p0 * a.x + p1 * b.x + p2 * d.x + p3 * e.x;
        r.y = p0 * a.y + p1 * b.y + p2 * d.y + p3 * e.y;
        r.z = p0 * a.z + p1 * b.z + p2 * d.z + p3 * e.z;
        r.w = p0 * a.w + p1 * b.w + p2 * d.w + p3 * e.w;
        o4[c] = r;
    }
}

extern "C" __global__ void magi2_mhc_s3_sk_hyper_inplace(
    float* __restrict__ res,
    const float* __restrict__ branch_out,
    const float* __restrict__ h_fused,
    const float* __restrict__ alpha_post,
    const float* __restrict__ bias_post,
    const float* __restrict__ alpha_res,
    const float* __restrict__ bias_res,
    int S, int C, float matmul_scale, int num_iters, float sk_eps
) {
    int t = blockIdx.x;
    if (t >= S) return;
    __shared__ float hp[4];
    __shared__ float hr[4][4];
    if (threadIdx.x == 0) {
        const float* hf = h_fused + (size_t)t * 24;
        float ap = alpha_post[0] * matmul_scale;
        for (int i = 0; i < 4; ++i) {
            float z = ap * hf[4 + i] + bias_post[i];
            hp[i] = 2.0f / (1.0f + expf(-z));
        }
        float ar = alpha_res[0] * matmul_scale;
        float hmax = -1e38f;
        float m[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                float v = ar * hf[8 + i * 4 + j] + bias_res[i * 4 + j];
                m[i][j] = v;
                if (v > hmax) hmax = v;
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                m[i][j] = expf(m[i][j] - hmax);
        for (int it = 0; it < num_iters; ++it) {
            for (int j = 0; j < 4; ++j) {
                float cs = m[0][j] + m[1][j] + m[2][j] + m[3][j] + sk_eps;
                float inv = 1.0f / cs;
                for (int i = 0; i < 4; ++i) m[i][j] *= inv;
            }
            for (int i = 0; i < 4; ++i) {
                float rs = m[i][0] + m[i][1] + m[i][2] + m[i][3] + sk_eps;
                float inv = 1.0f / rs;
                for (int j = 0; j < 4; ++j) m[i][j] *= inv;
            }
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                hr[i][j] = m[i][j];
    }
    __syncthreads();
    float4* r4 = (float4*)(res + (size_t)t * 4 * C);
    const float4* bo4 = (const float4*)(branch_out + (size_t)t * C);
    int C4 = C >> 2;
    for (int c = threadIdx.x; c < C4; c += blockDim.x) {
        float4 x0 = r4[c];
        float4 x1 = r4[C4 + c];
        float4 x2 = r4[2 * C4 + c];
        float4 x3 = r4[3 * C4 + c];
        float4 o = bo4[c];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float w0 = hr[i][0], w1 = hr[i][1], w2 = hr[i][2], w3 = hr[i][3], wp = hp[i];
            float4 y;
            y.x = w0 * x0.x + w1 * x1.x + w2 * x2.x + w3 * x3.x + wp * o.x;
            y.y = w0 * x0.y + w1 * x1.y + w2 * x2.y + w3 * x3.y + wp * o.y;
            y.z = w0 * x0.z + w1 * x1.z + w2 * x2.z + w3 * x3.z + wp * o.z;
            y.w = w0 * x0.w + w1 * x1.w + w2 * x2.w + w3 * x3.w + wp * o.w;
            r4[i * C4 + c] = y;
        }
    }
}
