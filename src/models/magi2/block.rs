//! GPU-resident MAGI-2 Transformer block ops: mHC, Attention (online+sink), Dense MM MLP, Shared MLP.
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::cuda_backend::cudarc::driver::{CudaContext, CudaFunction};

use crate::backends::magi2_sm61_ffi::{
    launch_on_stream, load_nvrtc_module, CudaStreamHandle, DevBuf, Sm61Blas,
    MAGI2_ATTN_CU, MAGI2_COMMON_CU, MAGI2_MHC_CU,
};
use crate::models::magi2::config::{
    HEAD_DIM, HIDDEN_SIZE, MHC_SK_EPS, MHC_SK_ITERS, NUM_HEADS_KV, NUM_HEADS_Q, NUM_STREAMS,
    RMS_EPS, STREAM_DIM,
};
use crate::models::magi2::weights::{LayerGpuWeights, W4Gpu};

pub struct BlockKernels {
    // common.cu
    pub dequant_w4_f32: CudaFunction,
    pub rmsnorm_mod: CudaFunction,
    pub swiglu7_f32: CudaFunction,
    pub add_inplace_f32: CudaFunction,
    pub sigmoid_mul_gate_f32: CudaFunction,
    pub permute_rows_f32: CudaFunction,
    pub shd_to_hsd_f32: CudaFunction,
    pub hsd_to_shd_f32: CudaFunction,
    pub split_qkv_f32: CudaFunction,
    pub scatter_rows_f32: CudaFunction,
    pub add_bias_f32: CudaFunction,
    pub extract_head_f32: CudaFunction,
    pub insert_head_f32: CudaFunction,
    pub compute_w_row_scale: CudaFunction,
    pub dequant_w4_i8_opnn_fold: CudaFunction,
    pub quant_act_i8_row: CudaFunction,
    pub deq_i32_to_f32: CudaFunction,
    // mhc.cu
    pub mhc_s1: CudaFunction,
    pub mhc_s2: CudaFunction,
    pub mhc_s3: CudaFunction,
    // attn.cu
    pub rope_f32: CudaFunction,
    pub attn_init_sink: CudaFunction,
    pub attn_online_softmax: CudaFunction,
    pub attn_finalize: CudaFunction,
    pub fa_k_mean_bshd: CudaFunction,
    pub fa_quant_qk_bshd: CudaFunction,
    pub fa_quant_v_tiles64: CudaFunction,
    pub fa_dp4a_d128: CudaFunction,
    pub apply_sink_lse_f32: CudaFunction,
}

impl BlockKernels {
    pub fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let mut fc = load_nvrtc_module(
            ctx,
            MAGI2_COMMON_CU,
            "magi2_common",
            &[
                "magi2_dequant_w4_f32",
                "magi2_rmsnorm_mod",
                "magi2_swiglu7_f32",
                "magi2_add_inplace_f32",
                "magi2_sigmoid_mul_gate_f32",
                "magi2_permute_rows_f32",
                "magi2_shd_to_hsd_f32",
                "magi2_hsd_to_shd_f32",
                "magi2_split_qkv_f32",
                "magi2_scatter_rows_f32",
                "magi2_add_bias_f32",
                "magi2_extract_head_f32",
                "magi2_insert_head_f32",
                "magi2_compute_w_row_scale",
                "magi2_dequant_w4_i8_opnn_fold",
                "magi2_quant_act_i8_row",
                "magi2_deq_i32_to_f32",
            ],
        )?;
        let mut fm = load_nvrtc_module(
            ctx,
            MAGI2_MHC_CU,
            "magi2_mhc",
            &[
                "magi2_mhc_s1_norm_phi_v4",
                "magi2_mhc_s2_apply_hpre",
                "magi2_mhc_s3_sk_hyper_inplace",
            ],
        )?;
        let mut fa = load_nvrtc_module(
            ctx,
            MAGI2_ATTN_CU,
            "magi2_attn",
            &[
                "magi2_rope_f32",
                "magi2_attn_init_sink_f32",
                "magi2_attn_online_softmax_f32",
                "magi2_attn_finalize_f32",
                "fa_k_mean_bshd",
                "fa_quant_qk_bshd",
                "fa_quant_v_tiles64",
                "flash_attn_dp4a_d128",
                "magi2_apply_sink_lse_f32",
            ],
        )?;
        Ok(Self {
            deq_i32_to_f32: fc.pop().unwrap(),
            quant_act_i8_row: fc.pop().unwrap(),
            dequant_w4_i8_opnn_fold: fc.pop().unwrap(),
            compute_w_row_scale: fc.pop().unwrap(),
            insert_head_f32: fc.pop().unwrap(),
            extract_head_f32: fc.pop().unwrap(),
            add_bias_f32: fc.pop().unwrap(),
            scatter_rows_f32: fc.pop().unwrap(),
            split_qkv_f32: fc.pop().unwrap(),
            hsd_to_shd_f32: fc.pop().unwrap(),
            shd_to_hsd_f32: fc.pop().unwrap(),
            permute_rows_f32: fc.pop().unwrap(),
            sigmoid_mul_gate_f32: fc.pop().unwrap(),
            add_inplace_f32: fc.pop().unwrap(),
            swiglu7_f32: fc.pop().unwrap(),
            rmsnorm_mod: fc.pop().unwrap(),
            dequant_w4_f32: fc.pop().unwrap(),
            mhc_s3: fm.pop().unwrap(),
            mhc_s2: fm.pop().unwrap(),
            mhc_s1: fm.pop().unwrap(),
            apply_sink_lse_f32: fa.pop().unwrap(),
            fa_dp4a_d128: fa.pop().unwrap(),
            fa_quant_v_tiles64: fa.pop().unwrap(),
            fa_quant_qk_bshd: fa.pop().unwrap(),
            fa_k_mean_bshd: fa.pop().unwrap(),
            attn_finalize: fa.pop().unwrap(),
            attn_online_softmax: fa.pop().unwrap(),
            attn_init_sink: fa.pop().unwrap(),
            rope_f32: fa.pop().unwrap(),
        })
    }
}

/// GPU metadata describing token modality ordering (`group_sizes = [n_v, n_a, n_t]`).
pub struct ModalityMeta {
    pub s_len: usize,
    pub group_sizes: [usize; 3],
    pub d_cu_sizes: DevBuf, // [4] i32
    pub d_perm: DevBuf,     // [S] i32
    pub d_inv_perm: DevBuf, // [S] i32
}

impl ModalityMeta {
    pub fn upload(group_sizes: [usize; 3], perm: &[i32], inv_perm: &[i32], s_len: usize, stream: &CudaStreamHandle) -> Result<Self> {
        let cu = [
            0i32,
            group_sizes[0] as i32,
            (group_sizes[0] + group_sizes[1]) as i32,
            s_len as i32,
        ];
        let d_cu_sizes = DevBuf::alloc(16)?;
        let d_perm = DevBuf::alloc(s_len * 4)?;
        let d_inv_perm = DevBuf::alloc(s_len * 4)?;
        d_cu_sizes.h2d_async(0, cu.as_ptr() as *const u8, 16, stream.0)?;
        d_perm.h2d_async(0, perm.as_ptr() as *const u8, s_len * 4, stream.0)?;
        d_inv_perm.h2d_async(0, inv_perm.as_ptr() as *const u8, s_len * 4, stream.0)?;
        Ok(Self { s_len, group_sizes, d_cu_sizes, d_perm, d_inv_perm })
    }
}

/// Reusable scratch buffers sized once for `max_s` (zero hot-loop `cuMemAlloc`!).
pub struct BlockWorkspace {
    pub k: BlockKernels,
    pub d_w_deq: DevBuf,     // max single-modality W4 -> FP32 = 16384 * 3072 * 4 = 201.3 MB
    pub d_hf: DevBuf,        // [max_s, 24] f32
    pub d_x: DevBuf,         // [max_s, 3072] f32
    pub d_norm: DevBuf,      // [max_s, 3072] f32
    pub d_branch: DevBuf,    // [max_s, 3072] f32
    pub d_g: DevBuf,         // [max_s, 24] f32
    pub d_qkv: DevBuf,       // [max_s, 9216] f32
    pub d_q: DevBuf,         // [max_s, 3072] f32
    pub d_k: DevBuf,         // [max_s, 3072] f32
    pub d_v: DevBuf,         // [max_s, 3072] f32
    pub d_tmp_shd: DevBuf,   // [max_s, 3072] f32 (for permute/inv_permute)
    pub d_qh: DevBuf,        // [24, max_s, 128] f32
    pub d_kh: DevBuf,        // [24, max_s, 128] f32
    pub d_vh: DevBuf,        // [24, max_s, 128] f32
    pub d_oh: DevBuf,        // [24, max_s, 128] f32
    pub d_scores: DevBuf,    // [tile_q, tile_k] f32 = 32 MB
    pub d_m_arr: DevBuf,     // [tile_q] f32
    pub d_l_arr: DevBuf,     // [tile_q] f32
    pub d_acc: DevBuf,       // [tile_q, 128] f32
    pub d_mlp_up: DevBuf,    // chunked [chunk_m, 16384] f32 (or full [max_s, 2560])
    pub d_mlp_act: DevBuf,   // chunked [chunk_m, 8192] f32
    pub d_shared_out: DevBuf,// [max_s, 3072] f32
    pub tile_q: usize,
    pub tile_k: usize,
    pub mlp_chunk: usize,
}

impl BlockWorkspace {
    pub fn new(ctx: &Arc<CudaContext>, max_s: usize, tile_q: usize, tile_k: usize) -> Result<Self> {
        let k = BlockKernels::compile(ctx)?;
        let mlp_chunk = max_s.min(2048);
        Ok(Self {
            k,
            d_w_deq: DevBuf::alloc(16384 * 3072 * 4)?,
            d_hf: DevBuf::alloc(max_s * 24 * 4)?,
            d_x: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_norm: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_branch: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_g: DevBuf::alloc(max_s * NUM_HEADS_Q * 4)?,
            d_qkv: DevBuf::alloc(max_s * (HIDDEN_SIZE * 3) * 4)?,
            d_q: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_k: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_v: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_tmp_shd: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_qh: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_kh: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_vh: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_oh: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            d_scores: DevBuf::alloc(tile_q * tile_k * 4)?,
            d_m_arr: DevBuf::alloc(tile_q * 4)?,
            d_l_arr: DevBuf::alloc(tile_q * 4)?,
            d_acc: DevBuf::alloc(tile_q * HEAD_DIM * 4)?,
            d_mlp_up: DevBuf::alloc(mlp_chunk * 16384 * 4)?,
            d_mlp_act: DevBuf::alloc(mlp_chunk * 8192 * 4)?,
            d_shared_out: DevBuf::alloc(max_s * HIDDEN_SIZE * 4)?,
            tile_q,
            tile_k,
            mlp_chunk,
        })
    }

    pub fn dequant_slice(&self, w: &W4Gpu, expert_idx: usize, stream: &CudaStreamHandle) -> Result<(usize, usize)> {
        let n_e = w.n_raw / w.num_experts;
        let k_e = w.k_raw;
        if n_e * k_e * 4 > self.d_w_deq.bytes {
            bail!("d_w_deq too small for n_e={n_e} k_e={k_e}");
        }
        let qw_e_bytes = w.qw.bytes / w.num_experts;
        let sc_e_bytes = w.sc.bytes / w.num_experts;
        let mut p_dst = self.d_w_deq.ptr;
        let mut p_qw = w.qw.ptr + (expert_idx * qw_e_bytes) as u64;
        let mut p_sc = w.sc.ptr + (expert_idx * sc_e_bytes) as u64;
        let mut n_i32 = n_e as i32;
        let mut k_i32 = k_e as i32;
        let tot_u32 = n_e * (k_e / 8);
        let mut params: [*mut c_void; 5] = [
            &mut p_dst as *mut _ as *mut c_void,
            &mut p_qw as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut n_i32 as *mut _ as *mut c_void,
            &mut k_i32 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(&self.k.dequant_w4_f32, (tot_u32.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut params)?;
        }
        Ok((n_e, k_e))
    }

    /// Run single-modality or 3-modality grouped W4 linear in FP32 (`x[S, K] -> out[S, N/num_experts]`).
    pub fn linear_w4_f32(
        &self,
        blas: &Sm61Blas,
        w: &W4Gpu,
        d_x: u64,
        d_out: u64,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        blas.set_stream(stream.0)?;
        let n_e = w.n_raw / w.num_experts;
        let k_e = w.k_raw;
        if w.num_experts == 1 {
            self.dequant_slice(w, 0, stream)?;
            blas.gemm_f32_optn(self.d_w_deq.ptr, d_x, d_out, mod_meta.s_len as i32, n_e as i32, k_e as i32)?;
        } else {
            let mut row_off = 0usize;
            for (e, &m) in mod_meta.group_sizes.iter().enumerate() {
                if m > 0 {
                    self.dequant_slice(w, e, stream)?;
                    blas.gemm_f32_optn(
                        self.d_w_deq.ptr,
                        d_x + (row_off * k_e * 4) as u64,
                        d_out + (row_off * n_e * 4) as u64,
                        m as i32,
                        n_e as i32,
                        k_e as i32,
                    )?;
                }
                row_off += m;
            }
        }
        Ok(())
    }

    pub fn rmsnorm_mod(
        &self,
        d_x: u64,
        d_w: u64,
        d_out: u64,
        s_len: usize,
        num_heads: usize,
        dim: usize,
        num_mod: usize,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        let mut px = d_x;
        let mut pw = d_w;
        let mut pc = mod_meta.d_cu_sizes.ptr;
        let mut po = d_out;
        let mut si = s_len as i32;
        let mut hi = num_heads as i32;
        let mut di = dim as i32;
        let mut nm = num_mod as i32;
        let mut eps = RMS_EPS;
        let mut wb = 1.0f32;
        let mut params: [*mut c_void; 10] = [
            &mut px as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut hi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut nm as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(&self.k.rmsnorm_mod, ((s_len * num_heads) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut params)?;
        }
        Ok(())
    }

    pub fn mhc_pre(&self, d_s: u64, l: &LayerGpuWeights, is_attn: bool, mod_meta: &ModalityMeta, stream: &CudaStreamHandle) -> Result<()> {
        let nm = l.attn_num_mod as i32;
        let scale = 1.0f32 / ((NUM_STREAMS * HIDDEN_SIZE) as f32).sqrt();
        let mut ps = d_s;
        let mut nw = l.mhc_norm_w.ptr;
        let mut pt = if is_attn { l.mhc_phi_attn_t.ptr } else { l.mhc_phi_mlp_t.ptr };
        let mut pc = mod_meta.d_cu_sizes.ptr;
        let mut nm_v = nm;
        let mut ph = self.d_hf.ptr;
        let mut si = mod_meta.s_len as i32;
        let mut di = STREAM_DIM as i32;
        let mut eps = RMS_EPS;
        let mut p1: [*mut c_void; 9] = [
            &mut ps as *mut _ as *mut c_void,
            &mut nw as *mut _ as *mut c_void,
            &mut pt as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut nm_v as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.k.mhc_s1, (mod_meta.s_len as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p1)?; }
        let mut ap = if is_attn { l.mhc_alpha_pre_attn.ptr } else { l.mhc_alpha_pre_mlp.ptr };
        let mut bp = if is_attn { l.mhc_bias_pre_attn.ptr } else { l.mhc_bias_pre_mlp.ptr };
        let mut po = self.d_x.ptr;
        let mut ci = HIDDEN_SIZE as i32;
        let mut sc = scale;
        let mut p2: [*mut c_void; 8] = [
            &mut ps as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.k.mhc_s2, (mod_meta.s_len as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p2)?; }
        Ok(())
    }

    pub fn mhc_post_inplace(&self, d_s: u64, d_branch: u64, l: &LayerGpuWeights, is_attn: bool, s_len: usize, stream: &CudaStreamHandle) -> Result<()> {
        let scale = 1.0f32 / ((NUM_STREAMS * HIDDEN_SIZE) as f32).sqrt();
        let mut ps = d_s;
        let mut pb = d_branch;
        let mut ph = self.d_hf.ptr;
        let mut apo = if is_attn { l.mhc_alpha_post_attn.ptr } else { l.mhc_alpha_post_mlp.ptr };
        let mut bpo = if is_attn { l.mhc_bias_post_attn.ptr } else { l.mhc_bias_post_mlp.ptr };
        let mut ar = if is_attn { l.mhc_alpha_res_attn.ptr } else { l.mhc_alpha_res_mlp.ptr };
        let mut br = if is_attn { l.mhc_bias_res_attn.ptr } else { l.mhc_bias_res_mlp.ptr };
        let mut si = s_len as i32;
        let mut ci = HIDDEN_SIZE as i32;
        let mut sc = scale;
        let mut it = MHC_SK_ITERS as i32;
        let mut eps = MHC_SK_EPS;
        let mut params: [*mut c_void; 12] = [
            &mut ps as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut ph as *mut _ as *mut c_void,
            &mut apo as *mut _ as *mut c_void,
            &mut bpo as *mut _ as *mut c_void,
            &mut ar as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void,
            &mut it as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.k.mhc_s3, (s_len as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut params)?; }
        Ok(())
    }

    /// Full Attention forward matching MAGI-2 (`pre_norm -> g,qkv -> q/k_norm -> inv_permute -> RoPE -> online+sink -> permute -> *sigmoid(g) -> proj`).
    pub fn forward_attention(
        &self,
        blas: &Sm61Blas,
        l: &LayerGpuWeights,
        d_in: u64,
        d_out: u64,
        d_cos: u64,
        d_sin: u64,
        ro_half: usize,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        let s = mod_meta.s_len;
        let nm = l.attn_num_mod;
        self.rmsnorm_mod(d_in, l.attn_pre_norm.ptr, self.d_norm.ptr, s, 1, HIDDEN_SIZE, nm, mod_meta, stream)?;
        self.linear_w4_f32(blas, &l.linear_g, self.d_norm.ptr, self.d_g.ptr, mod_meta, stream)?;
        self.linear_w4_f32(blas, &l.linear_qkv, self.d_norm.ptr, self.d_qkv.ptr, mod_meta, stream)?;

        // Split qkv -> q, k, v
        {
            let mut pqkv = self.d_qkv.ptr;
            let mut pq = self.d_q.ptr;
            let mut pk = self.d_k.ptr;
            let mut pv = self.d_v.ptr;
            let mut si = s as i32;
            let mut qd = (NUM_HEADS_Q * HEAD_DIM) as i32;
            let mut kvd = (NUM_HEADS_KV * HEAD_DIM) as i32;
            let mut p: [*mut c_void; 7] = [
                &mut pqkv as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void, &mut pv as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void, &mut qd as *mut _ as *mut c_void,
                &mut kvd as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.split_qkv_f32, (s as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
        }
        // q_norm, k_norm (per-head D=128)
        self.rmsnorm_mod(self.d_q.ptr, l.q_norm.ptr, self.d_q.ptr, s, NUM_HEADS_Q, HEAD_DIM, nm, mod_meta, stream)?;
        self.rmsnorm_mod(self.d_k.ptr, l.k_norm.ptr, self.d_k.ptr, s, NUM_HEADS_KV, HEAD_DIM, nm, mod_meta, stream)?;

        // inv_permute q, k, v into natural order
        let perm_row = |src: u64, map: u64, dst: u64| -> Result<()> {
            let mut ps = src; let mut pm = map; let mut pd = dst;
            let mut si = s as i32; let mut wi = HIDDEN_SIZE as i32;
            let mut p: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.permute_rows_f32, (s as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p) }
        };
        perm_row(self.d_q.ptr, mod_meta.d_inv_perm.ptr, self.d_tmp_shd.ptr)?;
        // Apply RoPE on d_tmp_shd -> transpose to d_qh
        let apply_rope = |x: u64, h_cnt: usize| -> Result<()> {
            let mut px = x; let mut pc = d_cos; let mut psn = d_sin;
            let mut si = s as i32; let mut hi = h_cnt as i32; let mut di = HEAD_DIM as i32; let mut rh = ro_half as i32;
            let mut p: [*mut c_void; 7] = [
                &mut px as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut psn as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void, &mut rh as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.rope_f32, (s as u32, h_cnt as u32, 1), (ro_half.max(32) as u32, 1, 1), 0, stream.0, &mut p) }
        };
        let shd_to_hsd = |src: u64, dst: u64| -> Result<()> {
            let tot = s * HIDDEN_SIZE;
            let mut ps = src; let mut pd = dst; let mut si = s as i32; let mut hi = NUM_HEADS_Q as i32; let mut di = HEAD_DIM as i32;
            let mut p: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.shd_to_hsd_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p) }
        };
        apply_rope(self.d_tmp_shd.ptr, NUM_HEADS_Q)?;
        shd_to_hsd(self.d_tmp_shd.ptr, self.d_qh.ptr)?;

        perm_row(self.d_k.ptr, mod_meta.d_inv_perm.ptr, self.d_tmp_shd.ptr)?;
        apply_rope(self.d_tmp_shd.ptr, NUM_HEADS_KV)?;
        shd_to_hsd(self.d_tmp_shd.ptr, self.d_kh.ptr)?;

        perm_row(self.d_v.ptr, mod_meta.d_inv_perm.ptr, self.d_tmp_shd.ptr)?;
        shd_to_hsd(self.d_tmp_shd.ptr, self.d_vh.ptr)?;

        // Tiled cuBLAS FP32 Online Softmax + Sink (contig [H, S, D], exact expf)
        blas.set_stream(stream.0)?;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for h in 0..NUM_HEADS_Q {
            let qh = self.d_qh.ptr + (h * s * HEAD_DIM * 4) as u64;
            let kh = self.d_kh.ptr + (h * s * HEAD_DIM * 4) as u64;
            let vh = self.d_vh.ptr + (h * s * HEAD_DIM * 4) as u64;
            let oh = self.d_oh.ptr + (h * s * HEAD_DIM * 4) as u64;
            let mut q0 = 0usize;
            while q0 < s {
                let tq = (s - q0).min(self.tile_q);
                {
                    let mut pm = self.d_m_arr.ptr; let mut pl = self.d_l_arr.ptr; let mut pa = self.d_acc.ptr;
                    let mut tqi = tq as i32; let mut di = HEAD_DIM as i32; let mut psk = l.sinks.ptr;
                    let mut hi = h as i32; let mut hs = 1i32;
                    let mut p: [*mut c_void; 8] = [
                        &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void,
                        &mut tqi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                        &mut psk as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void,
                    ];
                    unsafe { launch_on_stream(&self.k.attn_init_sink, (tq.div_ceil(256).max(1) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
                }
                let qt = qh + (q0 * HEAD_DIM * 4) as u64;
                let mut k0 = 0usize;
                while k0 < s {
                    let tk = (s - k0).min(self.tile_k);
                    let kt = kh + (k0 * HEAD_DIM * 4) as u64;
                    let vt = vh + (k0 * HEAD_DIM * 4) as u64;
                    // scores[tq, tk] = scale * qt[tq, d] * kt[tk, d]^T
                    unsafe {
                        use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
                        let zero = 0.0f32;
                        let one = 1.0f32;
                        cb_res::sgemm(
                            blas_handle(blas),
                            cb_sys::cublasOperation_t::CUBLAS_OP_T,
                            cb_sys::cublasOperation_t::CUBLAS_OP_N,
                            tk as i32, tq as i32, HEAD_DIM as i32,
                            &scale, kt as *const f32, HEAD_DIM as i32,
                            qt as *const f32, HEAD_DIM as i32,
                            &zero, self.d_scores.ptr as *mut f32, tk as i32,
                        ).map_err(|e| anyhow::anyhow!("attn QK failed: {e:?}"))?;
                        let mut psc = self.d_scores.ptr; let mut pm = self.d_m_arr.ptr; let mut pl = self.d_l_arr.ptr;
                        let mut pa = self.d_acc.ptr; let mut tqi = tq as i32; let mut tki = tk as i32; let mut di = HEAD_DIM as i32;
                        let mut pp: [*mut c_void; 7] = [
                            &mut psc as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                            &mut pa as *mut _ as *mut c_void, &mut tqi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                        ];
                        launch_on_stream(&self.k.attn_online_softmax, (tq as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut pp)?;
                        cb_res::sgemm(
                            blas_handle(blas),
                            cb_sys::cublasOperation_t::CUBLAS_OP_N,
                            cb_sys::cublasOperation_t::CUBLAS_OP_N,
                            HEAD_DIM as i32, tq as i32, tk as i32,
                            &one, vt as *const f32, HEAD_DIM as i32,
                            self.d_scores.ptr as *const f32, tk as i32,
                            &one, self.d_acc.ptr as *mut f32, HEAD_DIM as i32,
                        ).map_err(|e| anyhow::anyhow!("attn PV failed: {e:?}"))?;
                    }
                    k0 += tk;
                }
                {
                    let mut pa = self.d_acc.ptr; let mut pl = self.d_l_arr.ptr;
                    let mut po = oh + (q0 * HEAD_DIM * 4) as u64;
                    let mut tqi = tq as i32; let mut di = HEAD_DIM as i32;
                    let mut p: [*mut c_void; 5] = [
                        &mut pa as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void, &mut tqi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                    ];
                    unsafe { launch_on_stream(&self.k.attn_finalize, (tq as u32, 1, 1), (HEAD_DIM as u32, 1, 1), 0, stream.0, &mut p)?; }
                }
                q0 += tq;
            }
        }

        // [H, S, D] -> [S, H, D] -> permute -> *sigmoid(g) -> linear_proj
        {
            let tot = s * HIDDEN_SIZE;
            let mut ps = self.d_oh.ptr; let mut pd = self.d_tmp_shd.ptr;
            let mut si = s as i32; let mut hi = NUM_HEADS_Q as i32; let mut di = HEAD_DIM as i32;
            let mut p: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.hsd_to_shd_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
        }
        perm_row(self.d_tmp_shd.ptr, mod_meta.d_perm.ptr, self.d_q.ptr)?;
        {
            let tot = s * HIDDEN_SIZE;
            let mut po = self.d_q.ptr; let mut pg = self.d_g.ptr;
            let mut si = s as i32; let mut hi = NUM_HEADS_Q as i32; let mut di = HEAD_DIM as i32;
            let mut p: [*mut c_void; 5] = [
                &mut po as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void,
                &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.k.sigmoid_mul_gate_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
        }
        self.linear_w4_f32(blas, &l.linear_proj, self.d_q.ptr, d_out, mod_meta, stream)?;
        Ok(())
    }

    /// Dense MM MLP (`layers 0,1,38,39`: 3-mod `pre_norm -> up_gate_proj -> interleaved SwiGLU7 -> down_proj`).
    pub fn forward_dense_mm_mlp(
        &self,
        blas: &Sm61Blas,
        l: &LayerGpuWeights,
        d_in: u64,
        d_out: u64,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        let up_w = l.up_gate_proj.as_ref().unwrap();
        let dn_w = l.down_proj.as_ref().unwrap();
        let s = mod_meta.s_len;
        self.rmsnorm_mod(d_in, l.mlp_pre_norm.ptr, self.d_norm.ptr, s, 1, HIDDEN_SIZE, 3, mod_meta, stream)?;
        blas.set_stream(stream.0)?;
        let mut row_off = 0usize;
        for (e, &m_tot) in mod_meta.group_sizes.iter().enumerate() {
            if m_tot == 0 { continue; }
            // Process modality e in chunks <= mlp_chunk so d_mlp_up stays bounded!
            self.dequant_slice(up_w, e, stream)?;
            let mut c0 = 0usize;
            while c0 < m_tot {
                let mc = (m_tot - c0).min(self.mlp_chunk);
                let x_c = self.d_norm.ptr + ((row_off + c0) * HIDDEN_SIZE * 4) as u64;
                blas.gemm_f32_optn(self.d_w_deq.ptr, x_c, self.d_mlp_up.ptr, mc as i32, 16384, HIDDEN_SIZE as i32)?;
                let tot_act = mc * 8192;
                let mut px = self.d_mlp_up.ptr; let mut po = self.d_mlp_act.ptr; let mut tn = tot_act as u64;
                let mut p: [*mut c_void; 3] = [&mut px as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut tn as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.k.swiglu7_f32, (tot_act.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
                self.dequant_slice(dn_w, e, stream)?;
                let out_c = d_out + ((row_off + c0) * HIDDEN_SIZE * 4) as u64;
                blas.gemm_f32_optn(self.d_w_deq.ptr, self.d_mlp_act.ptr, out_c, mc as i32, HIDDEN_SIZE as i32, 8192)?;
                // Reload up_w if another chunk remains for modality e!
                c0 += mc;
                if c0 < m_tot {
                    self.dequant_slice(up_w, e, stream)?;
                }
            }
            row_off += m_tot;
        }
        Ok(())
    }

    /// MoE layer non-routed MLP parts: writes `d_split_out` (`[S, 3072]`) and `d_shared_out` (`[S, 3072]`).
    pub fn forward_moe_pre_and_shared(
        &self,
        blas: &Sm61Blas,
        l: &LayerGpuWeights,
        d_in: u64,
        d_split_out: u64,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        let s = mod_meta.s_len;
        self.rmsnorm_mod(d_in, l.mlp_pre_norm.ptr, self.d_norm.ptr, s, 1, HIDDEN_SIZE, 3, mod_meta, stream)?;
        // split_linear -> moe input
        self.linear_w4_f32(blas, l.split_linear.as_ref().unwrap(), self.d_norm.ptr, d_split_out, mod_meta, stream)?;
        // Shared expert (1-mod, inter=1280)
        self.run_swiglu7_mlp_chunked(blas, l.shared_fc1.as_ref().unwrap(), l.shared_fc2.as_ref().unwrap(), self.d_norm.ptr, self.d_shared_out.ptr, 1280, mod_meta, stream)?;
        // Modality-specific shared expert (3-mod, inter=1280) -> accumulate into d_shared_out!
        self.run_swiglu7_mlp_chunked(blas, l.mod_shared_fc1.as_ref().unwrap(), l.mod_shared_fc2.as_ref().unwrap(), self.d_norm.ptr, self.d_q.ptr, 1280, mod_meta, stream)?;
        let tot = s * HIDDEN_SIZE;
        let mut pa = self.d_shared_out.ptr; let mut pb = self.d_q.ptr; let mut n = tot as u64;
        let mut p: [*mut c_void; 3] = [&mut pa as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
        unsafe { launch_on_stream(&self.k.add_inplace_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
        Ok(())
    }

    fn run_swiglu7_mlp_chunked(
        &self,
        blas: &Sm61Blas,
        fc1: &W4Gpu,
        fc2: &W4Gpu,
        d_in: u64,
        d_out: u64,
        inter: usize,
        mod_meta: &ModalityMeta,
        stream: &CudaStreamHandle,
    ) -> Result<()> {
        blas.set_stream(stream.0)?;
        let mut row_off = 0usize;
        let sizes: Vec<usize> = if fc1.num_experts == 1 { vec![mod_meta.s_len] } else { mod_meta.group_sizes.to_vec() };
        for (e, m_tot) in sizes.into_iter().enumerate() {
            if m_tot == 0 { continue; }
            self.dequant_slice(fc1, e, stream)?;
            let mut c0 = 0usize;
            while c0 < m_tot {
                let mc = (m_tot - c0).min(self.mlp_chunk);
                let x_c = d_in + ((row_off + c0) * HIDDEN_SIZE * 4) as u64;
                blas.gemm_f32_optn(self.d_w_deq.ptr, x_c, self.d_mlp_up.ptr, mc as i32, (inter * 2) as i32, HIDDEN_SIZE as i32)?;
                let tot_act = mc * inter;
                let mut px = self.d_mlp_up.ptr; let mut po = self.d_mlp_act.ptr; let mut tn = tot_act as u64;
                let mut p: [*mut c_void; 3] = [&mut px as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut tn as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.k.swiglu7_f32, (tot_act.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p)?; }
                self.dequant_slice(fc2, e, stream)?;
                let out_c = d_out + ((row_off + c0) * HIDDEN_SIZE * 4) as u64;
                blas.gemm_f32_optn(self.d_w_deq.ptr, self.d_mlp_act.ptr, out_c, mc as i32, HIDDEN_SIZE as i32, inter as i32)?;
                c0 += mc;
                if c0 < m_tot {
                    self.dequant_slice(fc1, e, stream)?;
                }
            }
            row_off += m_tot;
        }
        Ok(())
    }

    pub fn add_inplace(&self, d_a: u64, d_b: u64, n: usize, stream: &CudaStreamHandle) -> Result<()> {
        let mut pa = d_a; let mut pb = d_b; let mut nv = n as u64;
        let mut p: [*mut c_void; 3] = [&mut pa as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void, &mut nv as *mut _ as *mut c_void];
        unsafe { launch_on_stream(&self.k.add_inplace_f32, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream.0, &mut p) }
    }
}

fn blas_handle(blas: &Sm61Blas) -> candle_core::cuda_backend::cudarc::cublas::sys::cublasHandle_t {
    blas.raw_handle()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::magi2::loader::read_tensor_bytes;
    use crate::models::magi2::manifest::Magi2Manifest;
    use std::path::Path;

    /// PR-3 Gate: Teacher-forced parity of mHC (L0 3-mod & L2 1-mod), Attention+sink+RoPE+inv_permute (L0 & L2),
    /// Dense MM MLP (L0), and Shared+Split+Merge (L2) vs exact Python FP32 oracle!
    #[test]
    fn magi2_layer_parity() -> Result<()> {
        let dir = Path::new("/mnt/4tbs/models/MAGI-2-preview-W4A4");
        if !dir.is_dir() { return Ok(()); }
        let manifest = Magi2Manifest::scan(dir)?;
        let ctx = CudaContext::new(0)?;
        let stream = CudaStreamHandle::new_non_blocking()?;
        let blas = Sm61Blas::new(stream.0)?;
        let s = 256usize;
        let group_sizes = [160usize, 64, 32]; // video=160, audio=64, text=32
        // Shuffle perm/inv_perm so permute/inv_permute is genuinely tested!
        let mut inv_perm: Vec<i32> = (0..s as i32).collect();
        for i in 0..s {
            let j = (i * 37 + 13) % s;
            inv_perm.swap(i, j);
        }
        let mut perm = vec![0i32; s];
        for (nat, &orig) in inv_perm.iter().enumerate() {
            perm[orig as usize] = nat as i32;
        }
        let mod_meta = ModalityMeta::upload(group_sizes, &perm, &inv_perm, s, &stream)?;
        let ws = BlockWorkspace::new(&ctx, s, 128, 128)?;

        // Deterministic inputs
        let gen = |seed: u64, n: usize, scale: f32| -> Vec<f32> {
            let mut v = vec![0.0f32; n];
            let mut st = seed.wrapping_mul(0x9e3779b97f4a7c15);
            for x in &mut v {
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                let u = ((st.wrapping_mul(2685821657736338717) >> 40) as f32) / ((1u64 << 24) as f32);
                *x = (u - 0.5) * 2.0 * scale;
            }
            v
        };
        let h_in = gen(1, s * STREAM_DIM, 0.3);
        let cos_e = gen(2, s * 64, 0.8);
        let sin_e = gen(3, s * 64, 0.8);
        let d_s = DevBuf::alloc(h_in.len() * 4)?;
        let d_cos = DevBuf::alloc(cos_e.len() * 4)?;
        let d_sin = DevBuf::alloc(sin_e.len() * 4)?;
        d_s.h2d_async(0, h_in.as_ptr() as *const u8, h_in.len() * 4, stream.0)?;
        d_cos.h2d_async(0, cos_e.as_ptr() as *const u8, cos_e.len() * 4, stream.0)?;
        d_sin.h2d_async(0, sin_e.as_ptr() as *const u8, sin_e.len() * 4, stream.0)?;
        stream.sync()?;

        // Save inputs to /mnt/1thdd/build_workspace/magi2_poc/lpar_in.bin for Python oracle
        std::fs::create_dir_all("/mnt/1thdd/build_workspace/magi2_poc")?;
        let dump = |path: &str, v: &[f32]| -> Result<()> {
            let b: &[u8] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
            std::fs::write(path, b)?;
            Ok(())
        };
        let read_d = |d: &DevBuf, n: usize| -> Result<Vec<f32>> {
            let mut v = vec![0.0f32; n];
            d.d2h_async(v.as_mut_ptr() as *mut u8, 0, n * 4, stream.0)?;
            stream.sync()?;
            Ok(v)
        };
        dump("/mnt/1thdd/build_workspace/magi2_poc/h_in.bin", &h_in)?;
        dump("/mnt/1thdd/build_workspace/magi2_poc/cos.bin", &cos_e)?;
        dump("/mnt/1thdd/build_workspace/magi2_poc/sin.bin", &sin_e)?;
        let pi_b: &[u8] = unsafe { std::slice::from_raw_parts(perm.as_ptr() as *const u8, perm.len() * 4) };
        let ip_b: &[u8] = unsafe { std::slice::from_raw_parts(inv_perm.as_ptr() as *const u8, inv_perm.len() * 4) };
        std::fs::write("/mnt/1thdd/build_workspace/magi2_poc/perm.bin", pi_b)?;
        std::fs::write("/mnt/1thdd/build_workspace/magi2_poc/inv_perm.bin", ip_b)?;

        let layers: Vec<usize> = if std::env::var("MAGI2_PARITY_ALL40").is_ok() {
            (0..40).collect()
        } else {
            vec![0, 2, 39]
        };
        for layer in layers {
            let lw = crate::models::magi2::weights::Magi2GpuWeights::load_layer(&manifest, layer, stream.0)?;
            stream.sync()?;
            // 1. mHC pre
            d_s.h2d_async(0, h_in.as_ptr() as *const u8, h_in.len() * 4, stream.0)?;
            ws.mhc_pre(d_s.ptr, &lw, true, &mod_meta, &stream)?;
            let attn_in = read_d(&ws.d_x, s * HIDDEN_SIZE)?;
            // 2. Attention
            ws.forward_attention(&blas, &lw, ws.d_x.ptr, ws.d_branch.ptr, d_cos.ptr, d_sin.ptr, 64, &mod_meta, &stream)?;
            let attn_out = read_d(&ws.d_branch, s * HIDDEN_SIZE)?;
            // 3. mHC post + attn_to_mlp
            ws.mhc_post_inplace(d_s.ptr, ws.d_branch.ptr, &lw, true, s, &stream)?;
            let s_mid = read_d(&d_s, s * STREAM_DIM)?;
            ws.mhc_pre(d_s.ptr, &lw, false, &mod_meta, &stream)?;
            let mlp_in = read_d(&ws.d_x, s * HIDDEN_SIZE)?;
            // 4. MLP (dense mm or MoE shared+split)
            let mlp_out = if lw.is_mm {
                ws.forward_dense_mm_mlp(&blas, &lw, ws.d_x.ptr, ws.d_branch.ptr, &mod_meta, &stream)?;
                read_d(&ws.d_branch, s * HIDDEN_SIZE)?
            } else {
                ws.forward_moe_pre_and_shared(&blas, &lw, ws.d_x.ptr, ws.d_branch.ptr, &mod_meta, &stream)?;
                let mut sh = read_d(&ws.d_shared_out, s * HIDDEN_SIZE)?;
                let sp = read_d(&ws.d_branch, s * HIDDEN_SIZE)?;
                dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_split.bin"), &sp)?;
                sh
            };
            dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_attn_in.bin"), &attn_in)?;
            dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_attn_out.bin"), &attn_out)?;
            dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_s_mid.bin"), &s_mid)?;
            dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_mlp_in.bin"), &mlp_in)?;
            dump(&format!("/mnt/1thdd/build_workspace/magi2_poc/l{layer}_mlp_out.bin"), &mlp_out)?;
            let _ = read_tensor_bytes; // silence
        }

        // Python oracle verifies L0, L2, L39 bit-exact formulas!
        let py = r#"
import glob, json, struct, os, sys, math, torch, torch.nn.functional as F
import numpy as np
sys.path.insert(0, '/mnt/1thdd/.posix_pool/magi2_service')
from safetensors import safe_open
from w4a4_dequant import dequantize_preswizzled_group256

D = '/mnt/1thdd/build_workspace/magi2_poc'
M = '/mnt/4tbs/models/MAGI-2-preview-W4A4/preview'
S = 256; gs = [160, 64, 32]
idx = {}
for p in sorted(glob.glob(M + '/*.safetensors')):
    with open(p, 'rb') as f: hdr = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
    for k in hdr: idx[k] = p
def load(k):
    with safe_open(idx[k], framework='pt', device='cpu') as sf: return sf.get_tensor(k)
def deq(pref):
    return dequantize_preswizzled_group256(load(pref+'.qweight_preswizzled'), load(pref+'.scales_group256'), out_dtype=torch.float32)
def rbin(name, shape, dt=np.float32):
    return torch.from_numpy(np.fromfile(f'{D}/{name}', dtype=dt).reshape(shape).copy())
def rmsnorm_mod(x, w, nm, nh=1, D_=None):
    # x: [S, nh, D] or [S, D]
    xf = x.float()
    if nh == 1:
        t = xf * torch.rsqrt((xf**2).mean(-1, keepdim=True) + 1e-6)
        wc = w.float().chunk(nm, -1)
        ps = list(torch.split(t, gs, 0)) if nm > 1 else [t]
        for i in range(nm): ps[i] = ps[i] * (wc[i] + 1.0)
        return torch.cat(ps, 0)
    t = xf * torch.rsqrt((xf**2).mean(-1, keepdim=True) + 1e-6)
    wc = w.float().chunk(nm, -1)
    ps = list(torch.split(t, gs, 0)) if nm > 1 else [t]
    for i in range(nm): ps[i] = ps[i] * (wc[i].view(1, D_) + 1.0)
    return torch.cat(ps, 0)
def glin(x, pref, ne):
    w = deq(pref)
    if ne == 1: return F.linear(x, w)
    we = w.view(ne, w.shape[0]//ne, w.shape[1])
    xs = torch.split(x, gs, 0)
    return torch.cat([F.linear(xs[e], we[e]) for e in range(ne) if xs[e].shape[0] > 0], 0)
def swiglu7(x):
    g, u = x[..., ::2].clamp(max=7.0), x[..., 1::2].clamp(-7.0, 7.0)
    return (g * torch.sigmoid(1.702 * g)) * (u + 1.0)
def sk(h):
    m = torch.exp(h - h.amax((-2, -1), keepdim=True))
    for _ in range(20):
        m = m / (m.sum(-2, keepdim=True) + 1e-12)
        m = m / (m.sum(-1, keepdim=True) + 1e-12)
    return m
def chk(name, g, r, thr):
    gf, rf = g.flatten().double(), r.flatten().double()
    rel = float((gf - rf).norm() / (rf.norm() + 1e-30))
    cos = float((gf @ rf) / (gf.norm() * rf.norm() + 1e-30))
    kind = name.split(' ', 1)[1]
    stats.setdefault(kind, []).append((rel, cos))
    if not os.environ.get('MAGI2_PARITY_ALL40') or name.startswith(('L00 ', 'L01 ', 'L02 ', 'L19 ', 'L37 ', 'L38 ', 'L39 ')):
        print(f'[magi2_layer_parity] {name:18s}: rel_L2={rel:.3e} cos={cos:.8f} (gate <= {thr:.0e})')
    assert rel <= thr, f'{name} rel_L2 {rel} > {thr}'
    assert cos >= 0.99999, f'{name} cos {cos} < 0.99999'

h_in = rbin('h_in.bin', (S, 4, 3072))
cos_e = rbin('cos.bin', (S, 64))
sin_e = rbin('sin.bin', (S, 64))
perm = rbin('perm.bin', (S,), np.int32).long()
inv_perm = rbin('inv_perm.bin', (S,), np.int32).long()
ms = 1.0 / math.sqrt(4.0 * 3072.0)

layers = range(40) if os.environ.get('MAGI2_PARITY_ALL40') else (0, 2, 39)
stats = {}
for l in layers:
    nm = 3 if l in (0, 1, 38, 39) else 1
    p = f'block.layers.{l}'
    hf = rmsnorm_mod(h_in.view(S, 12288), load(f'{p}.mhc_norm.weight'), nm) @ load(f'{p}.mhc_phi_fused_attn').float()
    hp_, hpo_, hr_ = torch.split(hf, [4, 4, 16], -1)
    hp = torch.sigmoid(load(f'{p}.mhc_alpha_pre_attn').float() * ms * hp_ + load(f'{p}.mhc_bias_pre_attn').float())
    attn_in = torch.einsum('tn,tnc->tc', hp, h_in)
    chk(f'L{l:02d} mhc_attn_in', rbin(f'l{l}_attn_in.bin', (S, 3072)), attn_in, 1e-6)

    xn = rmsnorm_mod(attn_in, load(f'{p}.attention.pre_norm.weight'), nm)
    g = glin(xn, f'{p}.attention.linear_g', nm).view(S, 24, 1)
    qkv = glin(xn, f'{p}.attention.linear_qkv', nm)
    q, k, v = torch.split(qkv, [3072, 3072, 3072], -1)
    q = rmsnorm_mod(q.view(S, 24, 128), load(f'{p}.attention.q_norm.weight'), nm, 24, 128)
    k = rmsnorm_mod(k.view(S, 24, 128), load(f'{p}.attention.k_norm.weight'), nm, 24, 128)
    v = v.view(S, 24, 128)
    # inv_permute (NOTE: MAGI-2 does inv_permute(q) -> q[inv_perm])
    q = q.index_select(0, inv_perm); k = k.index_select(0, inv_perm); v = v.index_select(0, inv_perm)
    c = torch.cat([cos_e, cos_e], -1).unsqueeze(1); sn = torch.cat([sin_e, sin_e], -1).unsqueeze(1)
    def rhalf(t): a, b = t.chunk(2, -1); return torch.cat([-b, a], -1)
    q = q * c + rhalf(q) * sn
    k = k * c + rhalf(k) * sn
    # Attention with sink
    sink = load(f'{p}.attention.sinks').float().view(24)
    out = torch.empty_like(q)
    sc = 1.0 / math.sqrt(128.0)
    for h in range(24):
        smat = (q[:, h] @ k[:, h].t()) * sc
        sv = sink[h].expand(S, 1)
        p_all = torch.softmax(torch.cat([smat, sv], dim=-1), dim=-1)[:, :S]
        out[:, h] = p_all @ v[:, h]
    out = out.index_select(0, perm) * torch.sigmoid(g)
    attn_out = glin(out.reshape(S, 3072), f'{p}.attention.linear_proj', nm)
    chk(f'L{l:02d} attn_out', rbin(f'l{l}_attn_out.bin', (S, 3072)), attn_out, 1e-5)

    hpo = 2.0 * torch.sigmoid(load(f'{p}.mhc_alpha_post_attn').float() * ms * hpo_ + load(f'{p}.mhc_bias_post_attn').float())
    hr = sk(load(f'{p}.mhc_alpha_res_attn').float() * ms * hr_.view(S, 4, 4) + load(f'{p}.mhc_bias_res_attn').float())
    s_mid = torch.einsum('tij,tjc->tic', hr, h_in) + torch.einsum('tn,tc->tnc', hpo, rbin(f'l{l}_attn_out.bin', (S, 3072)))
    chk(f'L{l:02d} mhc_s_mid', rbin(f'l{l}_s_mid.bin', (S, 4, 3072)), s_mid, 1e-6)

    hfm = rmsnorm_mod(s_mid.view(S, 12288), load(f'{p}.mhc_norm.weight'), nm) @ load(f'{p}.mhc_phi_fused_mlp').float()
    hpm_, _, _ = torch.split(hfm, [4, 4, 16], -1)
    hpm = torch.sigmoid(load(f'{p}.mhc_alpha_pre_mlp').float() * ms * hpm_ + load(f'{p}.mhc_bias_pre_mlp').float())
    mlp_in = torch.einsum('tn,tnc->tc', hpm, s_mid)
    chk(f'L{l:02d} mhc_mlp_in', rbin(f'l{l}_mlp_in.bin', (S, 3072)), mlp_in, 1e-6)

    mn = rmsnorm_mod(mlp_in, load(f'{p}.mlp.pre_norm.weight'), 3)
    if nm == 3:
        mo = glin(swiglu7(glin(mn, f'{p}.mlp.up_gate_proj', 3)), f'{p}.mlp.down_proj', 3)
        chk(f'L{l:02d} dense_mm_mlp', rbin(f'l{l}_mlp_out.bin', (S, 3072)), mo, 1e-5)
    else:
        sp = glin(mn, f'{p}.mlp.split_linear', 1)
        chk(f'L{l:02d} split_linear', rbin(f'l{l}_split.bin', (S, 3072)), sp, 1e-5)
        sh1 = glin(swiglu7(glin(mn, f'{p}.mlp.shared_expert_fc1', 1)), f'{p}.mlp.shared_expert_fc2', 1)
        sh2 = glin(swiglu7(glin(mn, f'{p}.mlp.modality_specific_shared_expert_fc1', 3)), f'{p}.mlp.modality_specific_shared_expert_fc2', 3)
        chk(f'L{l:02d} shared_mlp', rbin(f'l{l}_mlp_out.bin', (S, 3072)), sh1 + sh2, 1e-5)
for kind, vals in sorted(stats.items()):
    rels = [v[0] for v in vals]; coss = [v[1] for v in vals]
    print(f'[SUMMARY] {kind:14s} (n={len(vals):2d}): rel_L2=[{min(rels):.3e}, {max(rels):.3e}] min_cos={min(coss):.8f}')
print(f'ALL_LAYER_PARITY_OK (checks={sum(len(v) for v in stats.values())})')
"#;
        let out = std::process::Command::new("python3").arg("-c").arg(py).output()?;
        print!("{}", String::from_utf8_lossy(&out.stdout));
        if !out.status.success() {
            bail!("python layer oracle failed:\n{}", String::from_utf8_lossy(&out.stderr));
        }
        Ok(())
    }
}
