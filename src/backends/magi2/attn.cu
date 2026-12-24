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
