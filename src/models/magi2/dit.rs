//! Full 40-layer GPU-resident MAGI-2-preview DiT forward (`cond`+`uncond` merged in MoE).
//! Attention processes varlen segments (`cond`, `uncond`) one at a time and aliases non-overlapping
//! scratch regions (`d_norm`, `d_shared_out`, `moe_ws.d_wdf32`) to stay safely ~6.3 GiB on GTX 1070 8GB.
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Result};
use candle_core::cuda_backend::cudarc::driver::{sys, CudaContext};

use crate::backends::magi2_sm61_ffi::{
    check_cu, launch_on_stream, CudaStreamHandle, DevBuf, Sm61Blas,
};
use crate::models::magi2::block::{BlockKernels, ModalityMeta};
use crate::models::magi2::config::{
    is_moe_layer, AttnMode, LinearMode, Magi2Config, EXPERT_DIM, HEAD_DIM, HIDDEN_SIZE, NUM_HEADS_Q, NUM_LAYERS,
    NUM_MOE_HEADS, STREAM_DIM,
};
use crate::models::magi2::loader::{read_mem_snapshot, MoePinnedStore};
use crate::models::magi2::manifest::Magi2Manifest;
use crate::models::magi2::moe::{build_routing_plan, MoeWorkspace};
use crate::models::magi2::weights::{LayerGpuWeights, Magi2GpuWeights};

#[derive(serde::Deserialize)]
pub struct StepPackMeta {
    pub s_tot: usize,
    pub cu_seqlens: Vec<usize>,
    pub rope_dim: usize,
    pub time_dim: usize,
}

pub struct StepPack {
    pub meta: StepPackMeta,
    pub x_raw: Vec<f32>,      // [s_tot, 5120]
    pub mod_map: Vec<i32>,    // [s_tot] (raw 0=V, 1=A, 2=T, 3=TIME->2)
    pub time_tok: Vec<f32>,   // [s_tot, time_dim]
    pub rope: Vec<f32>,       // [s_tot, rope_dim] (sin | cos)
}

fn read_f32_file(path: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    if b.len() % 4 != 0 { bail!("bad f32 len in {}", path.display()); }
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn read_i32_file(path: &Path) -> Result<Vec<i32>> {
    let b = std::fs::read(path)?;
    if b.len() % 4 != 0 { bail!("bad i32 len in {}", path.display()); }
    Ok(b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
}

impl StepPack {
    pub fn load(dir: &Path) -> Result<Self> {
        let meta: StepPackMeta = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
        let x_raw = read_f32_file(&dir.join("x_raw.f32"))?;
        let mut mod_map = read_i32_file(&dir.join("mod_map.i32"))?;
        for m in &mut mod_map {
            if *m == 3 { *m = 2; } // TIME -> TEXT
        }
        let time_tok = read_f32_file(&dir.join("time_tok.f32"))?;
        let rope = read_f32_file(&dir.join("rope.f32"))?;
        if x_raw.len() != meta.s_tot * 5120 || mod_map.len() != meta.s_tot || rope.len() != meta.s_tot * meta.rope_dim {
            bail!("StepPack dimension mismatch");
        }
        Ok(Self { meta, x_raw, mod_map, time_tok, rope })
    }
}

/// Per-segment routing tables allowing varlen Attention to stay sized at `max_seg` instead of `s_tot`!
pub struct SegMeta {
    pub start: usize,
    pub s_seg: usize,
    pub mod_meta: ModalityMeta,
    pub d_seg_to_gperm: DevBuf, // [s_seg] i32: index in global-permuted array [0..s_tot)
    pub d_cos: DevBuf,          // [s_seg, ro_half]
    pub d_sin: DevBuf,          // [s_seg, ro_half]
}

pub struct GlobalLayout {
    pub s_tot: usize,
    pub ro_half: usize,
    pub mod_meta: ModalityMeta,
    pub video_idx: Vec<usize>,
    pub audio_idx: Vec<usize>,
    pub text_idx: Vec<usize>,
    pub segs: Vec<SegMeta>,
    pub max_seg: usize,
    pub perm: Vec<i32>,
    pub inv_perm: Vec<i32>,
}

impl GlobalLayout {
    pub fn build(pack: &StepPack, stream: &CudaStreamHandle) -> Result<Self> {
        let s_tot = pack.meta.s_tot;
        let ro_half = pack.meta.rope_dim / 2;
        let mut perm: Vec<i32> = (0..s_tot as i32).collect();
        perm.sort_by_key(|&i| pack.mod_map[i as usize]);
        let mut inv_perm = vec![0i32; s_tot];
        let mut gs = [0usize; 3];
        let mut video_idx = Vec::new();
        let mut audio_idx = Vec::new();
        let mut text_idx = Vec::new();
        for i in 0..s_tot {
            match pack.mod_map[i] {
                0 => { gs[0] += 1; video_idx.push(i); }
                1 => { gs[1] += 1; audio_idx.push(i); }
                _ => { gs[2] += 1; text_idx.push(i); }
            }
        }
        for (p_idx, &nat) in perm.iter().enumerate() {
            inv_perm[nat as usize] = p_idx as i32;
        }
        let mod_meta = ModalityMeta::upload(gs, &perm, &inv_perm, s_tot, stream)?;

        let mut segs = Vec::new();
        let mut max_seg = 0usize;
        for w in pack.meta.cu_seqlens.windows(2) {
            let (st, en) = (w[0], w[1]);
            let s_seg = en - st;
            if s_seg > max_seg { max_seg = s_seg; }
            let mut seg_perm: Vec<i32> = (0..s_seg as i32).collect();
            seg_perm.sort_by_key(|&i| pack.mod_map[st + i as usize]);
            let mut seg_inv = vec![0i32; s_seg];
            let mut seg_gs = [0usize; 3];
            let mut seg_to_gperm = vec![0i32; s_seg];
            for (sp, &snat) in seg_perm.iter().enumerate() {
                seg_inv[snat as usize] = sp as i32;
                let gnat = st + snat as usize;
                seg_to_gperm[sp] = inv_perm[gnat];
                seg_gs[pack.mod_map[gnat] as usize] += 1;
            }
            let seg_mm = ModalityMeta::upload(seg_gs, &seg_perm, &seg_inv, s_seg, stream)?;
            let d_seg_to_gperm = DevBuf::alloc(s_seg * 4)?;
            d_seg_to_gperm.h2d_async(0, seg_to_gperm.as_ptr() as *const u8, s_seg * 4, stream.0)?;
            let mut h_sin = vec![0.0f32; s_seg * ro_half];
            let mut h_cos = vec![0.0f32; s_seg * ro_half];
            for i in 0..s_seg {
                let row = &pack.rope[(st + i) * pack.meta.rope_dim..(st + i + 1) * pack.meta.rope_dim];
                h_sin[i * ro_half..(i + 1) * ro_half].copy_from_slice(&row[..ro_half]);
                h_cos[i * ro_half..(i + 1) * ro_half].copy_from_slice(&row[ro_half..]);
            }
            let d_sin = DevBuf::alloc(h_sin.len() * 4)?;
            let d_cos = DevBuf::alloc(h_cos.len() * 4)?;
            d_sin.h2d_async(0, h_sin.as_ptr() as *const u8, h_sin.len() * 4, stream.0)?;
            d_cos.h2d_async(0, h_cos.as_ptr() as *const u8, h_cos.len() * 4, stream.0)?;
            segs.push(SegMeta { start: st, s_seg, mod_meta: seg_mm, d_seg_to_gperm, d_cos, d_sin });
        }
        stream.sync()?;
        Ok(Self { s_tot, ro_half, mod_meta, video_idx, audio_idx, text_idx, segs, max_seg, perm, inv_perm })
    }
}

pub fn query_vram_mib() -> Result<(f64, f64)> {
    let (mut free, mut total) = (0usize, 0usize);
    check_cu(unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) }, "cuMemGetInfo_v2")?;
    Ok(((total - free) as f64 / (1u64 << 20) as f64, total as f64 / (1u64 << 20) as f64))
}

pub struct StepTiming {
    pub total_s: f64,
    pub mhc_s: f64,
    pub attn_s: f64,
    pub dense_mlp_s: f64,
    pub moe_pre_shared_s: f64,
    pub moe_routed_s: f64,
    pub moe_merge_s: f64,
    pub peak_vram_mib: f64,
}

/// Memory-lean 40L engine sized strictly for GTX 1070 8GB (~6.3 GiB peak VRAM at S=18301, max_seg=9321):
/// Zero duplicate segment buffers — Attention aliases non-overlapping regions inside:
/// - `d_norm` (`>= 2 * seg_bytes`): `s0`, `s1`
/// - `d_shared_out` (`>= 2 * seg_bytes`): `s2`, `s3`
/// - `moe_ws.d_wdf32` (`>= 3 * seg_bytes`): `s4`, `s5`, `s6` (contiguous `d_qkv`!)
pub struct Magi2DitEngine {
    pub cfg: Magi2Config,
    pub ctx: Arc<CudaContext>,
    pub weights: Magi2GpuWeights,
    pub moe_store: MoePinnedStore,
    pub stream: CudaStreamHandle,
    pub blas: Sm61Blas,
    pub bk: BlockKernels,
    pub moe_ws: MoeWorkspace,
    pub d_s: DevBuf,
    pub d_hf: DevBuf,
    pub d_x: DevBuf,
    pub d_norm: DevBuf,
    pub d_branch: DevBuf,
    pub d_shared_out: DevBuf,
    pub d_g: DevBuf,
    pub d_scores: DevBuf,
    pub d_m_arr: DevBuf,
    pub d_l_arr: DevBuf,
    pub d_acc: DevBuf,
    pub d_w_deq: DevBuf,
    pub d_mlp_up: DevBuf,
    pub d_mlp_act: DevBuf,
    pub mlp_chunk: usize,
    pub seg_bytes: usize,
    pub s_tot: usize,
    pub max_seg: usize,
}

impl Magi2DitEngine {
    pub fn load(model_dir: &Path, cfg: Magi2Config, s_tot: usize, max_seg: usize) -> Result<Self> {
        let t0 = Instant::now();
        let manifest = Magi2Manifest::scan(model_dir)?;
        let ctx = CudaContext::new(0)?;
        let _ = crate::backends::magi2_sm61_ffi::check_sm61_device(&ctx, &ctx.default_stream())?;
        let moe_store = MoePinnedStore::load(&manifest, cfg.min_avail_gib, cfg.min_avail_after_slab_gib)?;
        let stream = CudaStreamHandle::new_non_blocking()?;
        let blas = Sm61Blas::new(stream.0)?;
        let weights = Magi2GpuWeights::load_all(&manifest, stream.0)?;
        let bk = BlockKernels::compile(&ctx)?;
        let need_fp32_wdown = (2..=37).any(|l| cfg.layer_wdown_is_fp32(l));
        let need_i8_wdown = (2..=37).any(|l| !cfg.layer_wdown_is_fp32(l));
        let seg_bytes = (max_seg * HIDDEN_SIZE * 4 + 255) & !255;
        let moe_ws = MoeWorkspace::new_with_min_buf(
            &ctx,
            &moe_store.offsets[0],
            s_tot,
            need_fp32_wdown,
            need_i8_wdown,
            seg_bytes * 3,
        )?;
        let mlp_chunk = 1024usize.min(s_tot);
        let single_seg = s_tot == max_seg;
        let pair_bytes = if cfg.attn_mode == AttnMode::Dp4a && single_seg {
            (s_tot * HIDDEN_SIZE * 4).max(seg_bytes)
        } else {
            (s_tot * HIDDEN_SIZE * 4).max(seg_bytes * 2)
        };

        let eng = Self {
            d_s: DevBuf::alloc(s_tot * STREAM_DIM * 4)?,
            d_hf: DevBuf::alloc(s_tot * 24 * 4)?,
            d_x: DevBuf::alloc(s_tot * HIDDEN_SIZE * 4)?,
            d_norm: DevBuf::alloc(pair_bytes)?,
            d_branch: DevBuf::alloc(s_tot * HIDDEN_SIZE * 4)?,
            d_shared_out: DevBuf::alloc(pair_bytes)?,
            d_g: DevBuf::alloc(max_seg * NUM_HEADS_Q * 4)?,
            d_scores: DevBuf::alloc(if cfg.attn_mode == AttnMode::Dp4a { 16 } else { cfg.attn_tile_q * cfg.attn_tile_k * 4 })?,
            d_m_arr: DevBuf::alloc(cfg.attn_tile_q * 4)?,
            d_l_arr: DevBuf::alloc(cfg.attn_tile_q * 4)?,
            d_acc: DevBuf::alloc(cfg.attn_tile_q * HEAD_DIM * 4)?,
            d_w_deq: DevBuf::alloc({
                let base = 16384usize * 3072 * 4;
                if cfg.attn_mode == AttnMode::Dp4a {
                    let al = |x: usize| (x + 255) & !255;
                    let s_pad = (max_seg + 63) & !63;
                    let nbc = max_seg.div_ceil(64);
                    let dp = al(NUM_HEADS_Q * s_pad * HEAD_DIM) * 2
                        + al(NUM_HEADS_Q * nbc * HEAD_DIM * 64)
                        + al(NUM_HEADS_Q * max_seg * 4) * 4
                        + al(NUM_HEADS_Q * nbc * HEAD_DIM * 4)
                        + al(NUM_HEADS_Q * HEAD_DIM * 4) + 1024;
                    base.max(dp)
                } else { base }
            })?,
            d_mlp_up: DevBuf::alloc(mlp_chunk * 16384 * 4)?,
            d_mlp_act: DevBuf::alloc(mlp_chunk * 8192 * 4)?,
            mlp_chunk,
            seg_bytes,
            cfg,
            ctx,
            weights,
            moe_store,
            stream,
            blas,
            bk,
            moe_ws,
            s_tot,
            max_seg,
        };
        let (used, tot) = query_vram_mib()?;
        let snap = read_mem_snapshot()?;
        println!(
            "[magi2-dit] Engine loaded in {:.1}s | attn={:?} lin={:?} wdown={:?} | VRAM={used:.0}/{tot:.0} MiB | MemAvail={:.2} GiB Shmem={:.2} GiB Swap={}",
            t0.elapsed().as_secs_f64(),
            eng.cfg.attn_mode,
            eng.cfg.linear_mode,
            eng.cfg.wdown_mode,
            snap.mem_available_bytes as f64 / (1u64 << 30) as f64,
            snap.shmem_bytes as f64 / (1u64 << 30) as f64,
            snap.swap_total_bytes,
        );
        Ok(eng)
    }

    fn dequant_at(&self, w: &crate::models::magi2::weights::W4Gpu, e: usize, dst_ptr: u64) -> Result<(usize, usize)> {
        let n_e = w.n_raw / w.num_experts;
        let k_e = w.k_raw;
        let mut pd = dst_ptr;
        let mut pq = w.qw.ptr + (e * (w.qw.bytes / w.num_experts)) as u64;
        let mut ps = w.sc.ptr + (e * (w.sc.bytes / w.num_experts)) as u64;
        let mut ni = n_e as i32;
        let mut ki = k_e as i32;
        let mut p: [*mut c_void; 5] = [
            &mut pd as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
            &mut ki as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.dequant_w4_f32, ((n_e * (k_e / 8)).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
        Ok((n_e, k_e))
    }

    fn dequant(&self, w: &crate::models::magi2::weights::W4Gpu, e: usize) -> Result<(usize, usize)> {
        self.dequant_at(w, e, self.d_w_deq.ptr)
    }

    /// Unpack preswizzled W4 (group-256) -> W_i8[K, N] (OP_N) + w_sc[N] f32 at caller-supplied scratch pointers.
    fn dequant_w4_i8_fold_at(
        &self,
        w: &crate::models::magi2::weights::W4Gpu,
        e: usize,
        dst_w8: u64,
        dst_ws: u64,
    ) -> Result<(usize, usize)> {
        let n_e = w.n_raw / w.num_experts;
        let k_e = w.k_raw;
        let g_cnt = k_e / 256;
        let mut pq = w.qw.ptr + (e * (w.qw.bytes / w.num_experts)) as u64;
        let mut ps = w.sc.ptr + (e * (w.sc.bytes / w.num_experts)) as u64;
        let mut pws = dst_ws;
        let mut pw8 = dst_w8;
        let (mut ni, mut ki, mut gi) = (n_e as i32, k_e as i32, g_cnt as i32);
        let mut p1: [*mut c_void; 4] = [
            &mut ps as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut gi as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.compute_w_row_scale, (n_e as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p1)?; }
        let mut p2: [*mut c_void; 6] = [
            &mut pw8 as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void,
            &mut ps as *mut _ as *mut c_void, &mut pws as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
        ];
        let gx = n_e.div_ceil(32) as u32;
        let gy = (k_e / 64) as u32;
        unsafe { launch_on_stream(&self.bk.dequant_w4_i8_opnn_fold, (gx, gy, 1), (256, 1, 1), 0, self.stream.0, &mut p2)?; }
        Ok((n_e, k_e))
    }

    /// Run `Y[M, N] = X[M, K] * W_i8[K, N]^T` using `cublasGemmEx(OP_N, OP_N)` DP4A, chunking M inside `scratch_ptr..+scratch_bytes`.
    fn run_gemm_i8_chunked(
        &self,
        d_w8: u64,
        d_ws: u64,
        dx: u64,
        do_: u64,
        m: usize,
        n: usize,
        k: usize,
        scratch_ptr: u64,
        scratch_bytes: usize,
    ) -> Result<()> {
        let align256 = |x: usize| (x + 255) & !255;
        let m_pad_full = (m + 3) & !3;
        // Try fitting all X_i8 + xs + chunked C_i32 inside scratch_bytes
        // Reserve x_sc for max chunk <= m_pad_full; pick largest mc divisible by 4 fitting X_i8[mc,K]+xs[mc]+C_i32[mc,N]
        let per_row = k + 4 + n * 4;
        let max_mc = ((scratch_bytes.saturating_sub(1024)) / per_row) & !3;
        if max_mc < 4 {
            bail!("i8 scratch too small: {} bytes for N={n} K={k}", scratch_bytes);
        }
        let mc_cap = max_mc.min(m_pad_full);
        let mut off = 0usize;
        let bump = |off: &mut usize, nb: usize| -> u64 {
            let cur = *off;
            *off += align256(nb);
            scratch_ptr + cur as u64
        };
        let d_x8 = bump(&mut off, mc_cap * k);
        let d_xs = bump(&mut off, mc_cap * 4);
        let d_c32 = bump(&mut off, mc_cap * n * 4);
        if off > scratch_bytes {
            bail!("i8 scratch overflow: {off} > {scratch_bytes}");
        }
        let mut r0 = 0usize;
        while r0 < m {
            let mc = (m - r0).min(mc_cap);
            let mc_pad = (mc + 3) & !3;
            let mut px = dx + (r0 * k * 4) as u64;
            let mut px8 = d_x8;
            let mut pxs = d_xs;
            let (mut mi, mut mpi, mut ki, mut ni) = (mc as i32, mc_pad as i32, k as i32, n as i32);
            let mut pq: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void, &mut px8 as *mut _ as *mut c_void,
                &mut pxs as *mut _ as *mut c_void, &mut mi as *mut _ as *mut c_void,
                &mut mpi as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.bk.quant_act_i8_row, (mc_pad as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pq)?; }
            self.blas.gemm_i8_opnn(d_w8, d_x8, d_c32, mc_pad as i32, n as i32, k as i32)?;
            let mut pc = d_c32;
            let mut pws = d_ws;
            let mut py = do_ + (r0 * n * 4) as u64;
            let mut pd: [*mut c_void; 6] = [
                &mut pc as *mut _ as *mut c_void, &mut pxs as *mut _ as *mut c_void,
                &mut pws as *mut _ as *mut c_void, &mut py as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void,
            ];
            let tot4 = (mc * (n / 4)) as usize;
            unsafe { launch_on_stream(&self.bk.deq_i32_to_f32, (tot4.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pd)?; }
            r0 += mc;
        }
        Ok(())
    }

    fn lin_i8_fold(&self, w: &crate::models::magi2::weights::W4Gpu, dx: u64, do_: u64, mm: &ModalityMeta) -> Result<()> {
        if w.num_experts != 1 || w.k_raw % 256 != 0 || w.n_raw % 4 != 0 {
            return self.lin_f32(w, dx, do_, mm);
        }
        self.blas.set_stream(self.stream.0)?;
        let align256 = |x: usize| (x + 255) & !255;
        let w8_bytes = align256(w.k_raw * w.n_raw);
        let ws_bytes = align256(w.n_raw * 4);
        let d_w8 = self.d_w_deq.ptr;
        let d_ws = self.d_w_deq.ptr + w8_bytes as u64;
        let (n_e, k_e) = self.dequant_w4_i8_fold_at(w, 0, d_w8, d_ws)?;
        let used = w8_bytes + ws_bytes;
        self.run_gemm_i8_chunked(
            d_w8, d_ws, dx, do_, mm.s_len, n_e, k_e,
            self.d_w_deq.ptr + used as u64,
            self.d_w_deq.bytes - used,
        )
    }

    fn lin_opt(&self, l_idx: usize, w: &crate::models::magi2::weights::W4Gpu, dx: u64, do_: u64, mm: &ModalityMeta) -> Result<()> {
        if self.cfg.linear_mode == LinearMode::Int8 && is_moe_layer(l_idx) && w.num_experts == 1 {
            self.lin_i8_fold(w, dx, do_, mm)
        } else {
            self.lin_f32(w, dx, do_, mm)
        }
    }

    fn lin_f32(&self, w: &crate::models::magi2::weights::W4Gpu, dx: u64, do_: u64, mm: &ModalityMeta) -> Result<()> {
        self.blas.set_stream(self.stream.0)?;
        let n_e = w.n_raw / w.num_experts;
        let k_e = w.k_raw;
        if w.num_experts == 1 {
            self.dequant(w, 0)?;
            self.blas.gemm_f32_optn(self.d_w_deq.ptr, dx, do_, mm.s_len as i32, n_e as i32, k_e as i32)?;
        } else {
            let mut off = 0usize;
            for (e, &m) in mm.group_sizes.iter().enumerate() {
                if m > 0 {
                    self.dequant(w, e)?;
                    self.blas.gemm_f32_optn(self.d_w_deq.ptr, dx + (off * k_e * 4) as u64, do_ + (off * n_e * 4) as u64, m as i32, n_e as i32, k_e as i32)?;
                }
                off += m;
            }
        }
        Ok(())
    }

    fn rmsnorm(&self, dx: u64, dw: u64, do_: u64, s: usize, nh: usize, d: usize, nm: usize, mm: &ModalityMeta) -> Result<()> {
        let mut px = dx; let mut pw = dw; let mut pc = mm.d_cu_sizes.ptr; let mut po = do_;
        let mut si = s as i32; let mut hi = nh as i32; let mut di = d as i32; let mut nmi = nm as i32;
        let mut eps = 1e-6f32; let mut wb = 1.0f32;
        let mut p: [*mut c_void; 10] = [
            &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
            &mut po as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void, &mut nmi as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
            &mut wb as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.rmsnorm_mod, ((s * nh) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p) }
    }

    fn mhc_pre(&self, l: &LayerGpuWeights, is_attn: bool, layout: &GlobalLayout) -> Result<()> {
        let s = layout.s_tot;
        let scale = 1.0f32 / (STREAM_DIM as f32).sqrt();
        let mut ps = self.d_s.ptr; let mut nw = l.mhc_norm_w.ptr;
        let mut pt = if is_attn { l.mhc_phi_attn_t.ptr } else { l.mhc_phi_mlp_t.ptr };
        let mut pc = layout.mod_meta.d_cu_sizes.ptr; let mut nm = l.attn_num_mod as i32;
        let mut ph = self.d_hf.ptr; let mut si = s as i32; let mut di = STREAM_DIM as i32; let mut eps = 1e-6f32;
        let mut p1: [*mut c_void; 9] = [
            &mut ps as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void, &mut pt as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut nm as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void,
            &mut si as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.mhc_s1, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p1)?; }
        let mut ap = if is_attn { l.mhc_alpha_pre_attn.ptr } else { l.mhc_alpha_pre_mlp.ptr };
        let mut bp = if is_attn { l.mhc_bias_pre_attn.ptr } else { l.mhc_bias_pre_mlp.ptr };
        let mut po = self.d_x.ptr; let mut ci = HIDDEN_SIZE as i32; let mut sc = scale;
        let mut p2: [*mut c_void; 8] = [
            &mut ps as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void, &mut ap as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void, &mut sc as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.mhc_s2, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p2) }
    }

    fn mhc_post(&self, l: &LayerGpuWeights, is_attn: bool, s: usize) -> Result<()> {
        let scale = 1.0f32 / (STREAM_DIM as f32).sqrt();
        let mut ps = self.d_s.ptr; let mut pb = self.d_branch.ptr; let mut ph = self.d_hf.ptr;
        let mut apo = if is_attn { l.mhc_alpha_post_attn.ptr } else { l.mhc_alpha_post_mlp.ptr };
        let mut bpo = if is_attn { l.mhc_bias_post_attn.ptr } else { l.mhc_bias_post_mlp.ptr };
        let mut ar = if is_attn { l.mhc_alpha_res_attn.ptr } else { l.mhc_alpha_res_mlp.ptr };
        let mut br = if is_attn { l.mhc_bias_res_attn.ptr } else { l.mhc_bias_res_mlp.ptr };
        let mut si = s as i32; let mut ci = HIDDEN_SIZE as i32; let mut sc = scale; let mut it = 20i32; let mut eps = 1e-12f32;
        let mut p: [*mut c_void; 12] = [
            &mut ps as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void, &mut ph as *mut _ as *mut c_void,
            &mut apo as *mut _ as *mut c_void, &mut bpo as *mut _ as *mut c_void, &mut ar as *mut _ as *mut c_void,
            &mut br as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
            &mut sc as *mut _ as *mut c_void, &mut it as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { launch_on_stream(&self.bk.mhc_s3, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p) }
    }

    fn attention_varlen(&self, l_idx: usize, l: &LayerGpuWeights, layout: &GlobalLayout) -> Result<()> {
        // Non-overlapping aliased scratch slots (each seg_bytes):
        let sb = self.seg_bytes as u64;
        let dp4a = self.cfg.attn_mode == AttnMode::Dp4a && layout.segs.len() == 1;
        let s0 = self.d_norm.ptr;                                             // seg_in / q / gated
        let s1 = if dp4a { self.d_shared_out.ptr } else { self.d_norm.ptr + sb }; // seg_norm / k
        let s2 = if dp4a { self.d_branch.ptr } else { self.d_shared_out.ptr };    // v (safe: d_branch overwritten at end)
        let s3 = if dp4a { self.moe_ws.d_wdf32.ptr } else { self.d_shared_out.ptr + sb }; // tmp / O (safe: after split_qkv)
        let s4 = self.moe_ws.d_wdf32.ptr;                                     // qkv[0] / qh
        let s5 = self.moe_ws.d_wdf32.ptr + sb;                                // qkv[1] / kh
        let s6 = self.moe_ws.d_wdf32.ptr + sb * 2;                            // qkv[2] / vh

        let nm = l.attn_num_mod;
        let ro_half = layout.ro_half;
        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        for seg in &layout.segs {
            let s = seg.s_seg;
            let mut ps = self.d_x.ptr; let mut pm = seg.d_seg_to_gperm.ptr; let mut pd = s0;
            let mut si = s as i32; let mut wi = HIDDEN_SIZE as i32;
            let mut pg_row: [*mut c_void; 5] = [
                &mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                &mut pd as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
            ];
            unsafe { launch_on_stream(&self.bk.permute_rows_f32, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pg_row)?; }

            self.rmsnorm(s0, l.attn_pre_norm.ptr, s1, s, 1, HIDDEN_SIZE, nm, &seg.mod_meta)?;
            self.lin_f32(&l.linear_g, s1, self.d_g.ptr, &seg.mod_meta)?;
            self.lin_opt(l_idx, &l.linear_qkv, s1, s4, &seg.mod_meta)?; // s4..s6 hold qkv!
            {
                let mut pqkv = s4; let mut pq = s0; let mut pk = s1; let mut pv = s2;
                let mut qd = HIDDEN_SIZE as i32; let mut kvd = HIDDEN_SIZE as i32;
                let mut p: [*mut c_void; 7] = [
                    &mut pqkv as *mut _ as *mut c_void, &mut pq as *mut _ as *mut c_void, &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut qd as *mut _ as *mut c_void, &mut kvd as *mut _ as *mut c_void,
                ];
                unsafe { launch_on_stream(&self.bk.split_qkv_f32, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
            }
            self.rmsnorm(s0, l.q_norm.ptr, s0, s, NUM_HEADS_Q, HEAD_DIM, nm, &seg.mod_meta)?;
            self.rmsnorm(s1, l.k_norm.ptr, s1, s, NUM_HEADS_Q, HEAD_DIM, nm, &seg.mod_meta)?;

            let perm = |src: u64, map: u64, dst: u64| -> Result<()> {
                let mut a = src; let mut b = map; let mut c = dst; let mut w = HIDDEN_SIZE as i32; let mut sn = s as i32;
                let mut p: [*mut c_void; 5] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut c as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void, &mut w as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.permute_rows_f32, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p) }
            };
            let rope = |x: u64| -> Result<()> {
                let mut px = x; let mut pc = seg.d_cos.ptr; let mut psn = seg.d_sin.ptr;
                let mut sn = s as i32; let mut hn = NUM_HEADS_Q as i32; let mut dn = HEAD_DIM as i32; let mut rh = ro_half as i32;
                let mut p: [*mut c_void; 7] = [&mut px as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void, &mut psn as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void, &mut hn as *mut _ as *mut c_void, &mut dn as *mut _ as *mut c_void, &mut rh as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.rope_f32, (s as u32, NUM_HEADS_Q as u32, 1), (ro_half.max(32) as u32, 1, 1), 0, self.stream.0, &mut p) }
            };
            let shd_hsd = |src: u64, dst: u64| -> Result<()> {
                let tot = s * HIDDEN_SIZE;
                let mut a = src; let mut b = dst; let mut sn = s as i32; let mut hn = NUM_HEADS_Q as i32; let mut dn = HEAD_DIM as i32;
                let mut p: [*mut c_void; 5] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void, &mut hn as *mut _ as *mut c_void, &mut dn as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.shd_to_hsd_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p) }
            };
            if self.cfg.attn_mode == AttnMode::Dp4a {
                // Zero extra VRAM: alias DP4A scratch inside idle d_w_deq (192 MiB >> 91.6 MiB needed).
                // Safe: linear_qkv already finished before split_qkv_f32; linear_proj runs after perm(s3 -> s0).
                let h = NUM_HEADS_Q;
                let d = HEAD_DIM;
                let s_pad = (s + 63) & !63;
                let num_bc = s.div_ceil(64);
                let align256 = |x: usize| (x + 255) & !255;
                let mut off = 0usize;
                let bump = |off: &mut usize, n: usize| -> u64 {
                    let cur = *off;
                    *off += align256(n);
                    self.d_w_deq.ptr + cur as u64
                };
                let d_q8 = bump(&mut off, h * s_pad * d);
                let d_k8 = bump(&mut off, h * s_pad * d);
                let d_v8 = bump(&mut off, h * num_bc * d * 64);
                let d_qs = bump(&mut off, h * s * 4);
                let d_ks = bump(&mut off, h * s * 4);
                let d_qbias = bump(&mut off, h * s * 4);
                let d_lse = bump(&mut off, h * s * 4);
                let d_vs = bump(&mut off, h * num_bc * d * 4);
                let d_kmean = bump(&mut off, h * d * 4);
                if off > self.d_w_deq.bytes {
                    bail!("d_w_deq too small for dp4a attn scratch: {} > {}", off, self.d_w_deq.bytes);
                }
                let qk_blocks = (h * s).div_ceil(8) as u32;
                let scale_log2 = scale * std::f32::consts::LOG2_E;
                let (mut b1, mut si, mut hi, mut di, mut sp_i, mut nbc_i) = (1i32, s as i32, h as i32, d as i32, s_pad as i32, num_bc as i32);
                let (mut sc_v, mut scl2) = (scale, scale_log2);
                let (mut z_i, mut o_i, mut neg1_ll, mut z_ll) = (0i32, 1i32, -1i64, 0i64);
                let null_p: u64 = 0;

                // 1. K: inv_perm -> RoPE -> k_mean -> quant_qk(subtract_mean=1, compute_bias=0)
                perm(s1, seg.mod_meta.d_inv_perm.ptr, s3)?;
                rope(s3)?;
                unsafe {
                    let mut pk = s3; let mut pkm = d_kmean;
                    let mut p: [*mut c_void; 6] = [&mut pk as *mut _ as *mut c_void, &mut pkm as *mut _ as *mut c_void, &mut b1 as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void];
                    launch_on_stream(&self.bk.fa_k_mean_bshd, ((h * d) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?;
                    let mut pk8 = d_k8; let mut pks = d_ks; let mut pqb = null_p;
                    let mut pq: [*mut c_void; 14] = [
                        &mut pk as *mut _ as *mut c_void, &mut pkm as *mut _ as *mut c_void,
                        &mut pk8 as *mut _ as *mut c_void, &mut pks as *mut _ as *mut c_void, &mut pqb as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void, &mut sp_i as *mut _ as *mut c_void,
                        &mut o_i as *mut _ as *mut c_void, &mut z_i as *mut _ as *mut c_void, &mut sc_v as *mut _ as *mut c_void,
                    ];
                    launch_on_stream(&self.bk.fa_quant_qk_bshd, (qk_blocks, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pq)?;
                }
                // 2. Q: inv_perm -> RoPE -> quant_qk(subtract_mean=0, compute_bias=1)
                perm(s0, seg.mod_meta.d_inv_perm.ptr, s3)?;
                rope(s3)?;
                unsafe {
                    let mut pq_in = s3; let mut pkm = d_kmean; let mut pq8 = d_q8; let mut pqs = d_qs; let mut pqb = d_qbias;
                    let mut pq: [*mut c_void; 14] = [
                        &mut pq_in as *mut _ as *mut c_void, &mut pkm as *mut _ as *mut c_void,
                        &mut pq8 as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void, &mut pqb as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
                        &mut di as *mut _ as *mut c_void, &mut sp_i as *mut _ as *mut c_void,
                        &mut z_i as *mut _ as *mut c_void, &mut o_i as *mut _ as *mut c_void, &mut sc_v as *mut _ as *mut c_void,
                    ];
                    launch_on_stream(&self.bk.fa_quant_qk_bshd, (qk_blocks, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pq)?;
                }
                // 3. V: inv_perm -> quant_v_tiles64
                perm(s2, seg.mod_meta.d_inv_perm.ptr, s3)?;
                unsafe {
                    let mut pv_in = s3; let mut pv8 = d_v8; let mut pvs = d_vs;
                    let mut pv: [*mut c_void; 7] = [
                        &mut pv_in as *mut _ as *mut c_void, &mut pv8 as *mut _ as *mut c_void, &mut pvs as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut nbc_i as *mut _ as *mut c_void,
                    ];
                    launch_on_stream(&self.bk.fa_quant_v_tiles64, ((h * num_bc) as u32, 1, 1), (128, 1, 1), 0, self.stream.0, &mut pv)?;
                }
                // 4. flash_attn_dp4a_d128 (writes O directly to [S, H, 128] in s3!) + exact LSE sink scaling
                unsafe {
                    let mut pq8 = d_q8; let mut pqs = d_qs; let mut pqb = d_qbias;
                    let mut pk8 = d_k8; let mut pks = d_ks;
                    let mut pv8 = d_v8; let mut pvs = d_vs;
                    let mut po = s3; let mut plse = d_lse;
                    let mut pf: [*mut c_void; 23] = [
                        &mut pq8 as *mut _ as *mut c_void, &mut pqs as *mut _ as *mut c_void, &mut pqb as *mut _ as *mut c_void,
                        &mut pk8 as *mut _ as *mut c_void, &mut pks as *mut _ as *mut c_void,
                        &mut pv8 as *mut _ as *mut c_void, &mut pvs as *mut _ as *mut c_void,
                        &mut po as *mut _ as *mut c_void, &mut plse as *mut _ as *mut c_void,
                        &mut b1 as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
                        &mut sp_i as *mut _ as *mut c_void, &mut sp_i as *mut _ as *mut c_void,
                        &mut nbc_i as *mut _ as *mut c_void, &mut scl2 as *mut _ as *mut c_void,
                        &mut z_i as *mut _ as *mut c_void, &mut z_ll as *mut _ as *mut c_void, &mut neg1_ll as *mut _ as *mut c_void,
                        &mut z_ll as *mut _ as *mut c_void, &mut z_ll as *mut _ as *mut c_void,
                    ];
                    launch_on_stream(&self.bk.fa_dp4a_d128, (num_bc as u32, h as u32, 1), (256, 1, 1), 0, self.stream.0, &mut pf)?;
                    let mut psk = l.sinks.ptr;
                    let mut psink: [*mut c_void; 5] = [
                        &mut po as *mut _ as *mut c_void, &mut plse as *mut _ as *mut c_void, &mut psk as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
                    ];
                    launch_on_stream(&self.bk.apply_sink_lse_f32, ((s * h) as u32, 1, 1), (128, 1, 1), 0, self.stream.0, &mut psink)?;
                }
            } else {
            perm(s0, seg.mod_meta.d_inv_perm.ptr, s3)?; rope(s3)?; shd_hsd(s3, s4)?;
            perm(s1, seg.mod_meta.d_inv_perm.ptr, s3)?; rope(s3)?; shd_hsd(s3, s5)?;
            perm(s2, seg.mod_meta.d_inv_perm.ptr, s3)?; shd_hsd(s3, s6)?;

            self.blas.set_stream(self.stream.0)?;
            for h in 0..NUM_HEADS_Q {
                let qh = s4 + (h * s * HEAD_DIM * 4) as u64;
                let kh = s5 + (h * s * HEAD_DIM * 4) as u64;
                let vh = s6 + (h * s * HEAD_DIM * 4) as u64;
                let oh = s0 + (h * s * HEAD_DIM * 4) as u64;
                let mut q0 = 0usize;
                while q0 < s {
                    let tq = (s - q0).min(self.cfg.attn_tile_q);
                    {
                        let mut pm = self.d_m_arr.ptr; let mut pl = self.d_l_arr.ptr; let mut pa = self.d_acc.ptr;
                        let mut tqi = tq as i32; let mut di = HEAD_DIM as i32; let mut psk = l.sinks.ptr; let mut hi = h as i32; let mut hs = 1i32;
                        let mut p: [*mut c_void; 8] = [&mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut tqi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void, &mut psk as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void, &mut hs as *mut _ as *mut c_void];
                        unsafe { launch_on_stream(&self.bk.attn_init_sink, (tq.div_ceil(256).max(1) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                    }
                    let qt = qh + (q0 * HEAD_DIM * 4) as u64;
                    let mut k0 = 0usize;
                    while k0 < s {
                        let tk = (s - k0).min(self.cfg.attn_tile_k);
                        let kt = kh + (k0 * HEAD_DIM * 4) as u64;
                        let vt = vh + (k0 * HEAD_DIM * 4) as u64;
                        unsafe {
                            use candle_core::cuda_backend::cudarc::cublas::{result as cb_res, sys as cb_sys};
                            let (zero, one) = (0.0f32, 1.0f32);
                            cb_res::sgemm(self.blas.raw_handle(), cb_sys::cublasOperation_t::CUBLAS_OP_T, cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                tk as i32, tq as i32, HEAD_DIM as i32, &scale, kt as *const f32, HEAD_DIM as i32, qt as *const f32, HEAD_DIM as i32,
                                &zero, self.d_scores.ptr as *mut f32, tk as i32).map_err(|e| anyhow::anyhow!("QK: {e:?}"))?;
                            let mut psc = self.d_scores.ptr; let mut pm = self.d_m_arr.ptr; let mut pl = self.d_l_arr.ptr; let mut pa = self.d_acc.ptr;
                            let mut tqi = tq as i32; let mut tki = tk as i32; let mut di = HEAD_DIM as i32;
                            let mut pp: [*mut c_void; 7] = [&mut psc as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut pa as *mut _ as *mut c_void, &mut tqi as *mut _ as *mut c_void, &mut tki as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void];
                            launch_on_stream(&self.bk.attn_online_softmax, (tq as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut pp)?;
                            cb_res::sgemm(self.blas.raw_handle(), cb_sys::cublasOperation_t::CUBLAS_OP_N, cb_sys::cublasOperation_t::CUBLAS_OP_N,
                                HEAD_DIM as i32, tq as i32, tk as i32, &one, vt as *const f32, HEAD_DIM as i32, self.d_scores.ptr as *const f32, tk as i32,
                                &one, self.d_acc.ptr as *mut f32, HEAD_DIM as i32).map_err(|e| anyhow::anyhow!("PV: {e:?}"))?;
                        }
                        k0 += tk;
                    }
                    {
                        let mut pa = self.d_acc.ptr; let mut pl = self.d_l_arr.ptr; let mut po = oh + (q0 * HEAD_DIM * 4) as u64;
                        let mut tqi = tq as i32; let mut di = HEAD_DIM as i32;
                        let mut p: [*mut c_void; 5] = [&mut pa as *mut _ as *mut c_void, &mut pl as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut tqi as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void];
                        unsafe { launch_on_stream(&self.bk.attn_finalize, (tq as u32, 1, 1), (HEAD_DIM as u32, 1, 1), 0, self.stream.0, &mut p)?; }
                    }
                    q0 += tq;
                }
            }
            {
                let tot = s * HIDDEN_SIZE;
                let mut a = s0; let mut b = s3; let mut sn = s as i32; let mut hn = NUM_HEADS_Q as i32; let mut dn = HEAD_DIM as i32;
                let mut p: [*mut c_void; 5] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void, &mut hn as *mut _ as *mut c_void, &mut dn as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.hsd_to_shd_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
            }
            }
            perm(s3, seg.mod_meta.d_perm.ptr, s0)?;
            {
                let tot = s * HIDDEN_SIZE;
                let mut po = s0; let mut pg = self.d_g.ptr; let mut sn = s as i32; let mut hn = NUM_HEADS_Q as i32; let mut dn = HEAD_DIM as i32;
                let mut p: [*mut c_void; 5] = [&mut po as *mut _ as *mut c_void, &mut pg as *mut _ as *mut c_void, &mut sn as *mut _ as *mut c_void, &mut hn as *mut _ as *mut c_void, &mut dn as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.sigmoid_mul_gate_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
            }
            let s_out = if dp4a { s3 } else { s2 };
            self.lin_opt(l_idx, &l.linear_proj, s0, s_out, &seg.mod_meta)?;
            let mut ps = s_out; let mut pm = seg.d_seg_to_gperm.ptr; let mut pd = self.d_branch.ptr;
            let mut si = s as i32; let mut wi = HIDDEN_SIZE as i32;
            let mut psc: [*mut c_void; 5] = [&mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void];
            unsafe { launch_on_stream(&self.bk.scatter_rows_f32, (s as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut psc)?; }
        }
        Ok(())
    }

    fn run_swiglu7_mlp(&self, l_idx: usize, fc1: &crate::models::magi2::weights::W4Gpu, fc2: &crate::models::magi2::weights::W4Gpu, dx: u64, do_: u64, inter: usize, mm: &ModalityMeta) -> Result<()> {
        self.blas.set_stream(self.stream.0)?;
        let sizes: Vec<usize> = if fc1.num_experts == 1 { vec![mm.s_len] } else { mm.group_sizes.to_vec() };
        let use_i8 = self.cfg.linear_mode == LinearMode::Int8
            && is_moe_layer(l_idx)
            && fc1.k_raw % 256 == 0
            && fc2.k_raw % 256 == 0
            && (inter * 2) % 4 == 0
            && HIDDEN_SIZE % 4 == 0;
        let align256 = |x: usize| (x + 255) & !255;
        let fc1_n = fc1.n_raw / fc1.num_experts;
        let fc2_n = fc2.n_raw / fc2.num_experts;
        let fc1_f32_b = align256(fc1_n * fc1.k_raw * 4);
        let fc2_f32_b = align256(fc2_n * fc2.k_raw * 4);
        let both_f32 = fc1_f32_b + fc2_f32_b <= self.d_w_deq.bytes;
        let mut off = 0usize;
        for (e, m_tot) in sizes.into_iter().enumerate() {
            if m_tot == 0 { continue; }
            if use_i8 {
                let w1_b = align256(fc1.k_raw * fc1_n);
                let ws1_b = align256(fc1_n * 4);
                let w2_b = align256(fc2.k_raw * fc2_n);
                let ws2_b = align256(fc2_n * 4);
                let d_w1 = self.d_w_deq.ptr;
                let d_ws1 = d_w1 + w1_b as u64;
                let d_w2 = d_ws1 + ws1_b as u64;
                let d_ws2 = d_w2 + w2_b as u64;
                let used = w1_b + ws1_b + w2_b + ws2_b;
                let scr_ptr = self.d_w_deq.ptr + used as u64;
                let scr_b = self.d_w_deq.bytes - used;
                self.dequant_w4_i8_fold_at(fc1, e, d_w1, d_ws1)?;
                self.dequant_w4_i8_fold_at(fc2, e, d_w2, d_ws2)?;
                let mc_cap = ((self.mlp_chunk * 16384) / (inter * 2)).max(1);
                let mut c0 = 0usize;
                while c0 < m_tot {
                    let mc = (m_tot - c0).min(mc_cap);
                    self.run_gemm_i8_chunked(d_w1, d_ws1, dx + ((off + c0) * HIDDEN_SIZE * 4) as u64, self.d_mlp_up.ptr, mc, inter * 2, HIDDEN_SIZE, scr_ptr, scr_b)?;
                    let tot = mc * inter;
                    let mut px = self.d_mlp_up.ptr; let mut po = self.d_mlp_act.ptr; let mut n = tot as u64;
                    let mut p: [*mut c_void; 3] = [&mut px as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
                    unsafe { launch_on_stream(&self.bk.swiglu7_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                    self.run_gemm_i8_chunked(d_w2, d_ws2, self.d_mlp_act.ptr, do_ + ((off + c0) * HIDDEN_SIZE * 4) as u64, mc, HIDDEN_SIZE, inter, scr_ptr, scr_b)?;
                    c0 += mc;
                }
            } else if both_f32 {
                // Zero redundant dequantization: unpack fc1 & fc2 ONCE into d_w_deq!
                let d_w1 = self.d_w_deq.ptr;
                let d_w2 = self.d_w_deq.ptr + fc1_f32_b as u64;
                self.dequant_at(fc1, e, d_w1)?;
                self.dequant_at(fc2, e, d_w2)?;
                let mc_cap = ((self.mlp_chunk * 16384) / (inter * 2)).max(1);
                let mut c0 = 0usize;
                while c0 < m_tot {
                    let mc = (m_tot - c0).min(mc_cap);
                    self.blas.gemm_f32_optn(d_w1, dx + ((off + c0) * HIDDEN_SIZE * 4) as u64, self.d_mlp_up.ptr, mc as i32, (inter * 2) as i32, HIDDEN_SIZE as i32)?;
                    let tot = mc * inter;
                    let mut px = self.d_mlp_up.ptr; let mut po = self.d_mlp_act.ptr; let mut n = tot as u64;
                    let mut p: [*mut c_void; 3] = [&mut px as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
                    unsafe { launch_on_stream(&self.bk.swiglu7_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                    self.blas.gemm_f32_optn(d_w2, self.d_mlp_act.ptr, do_ + ((off + c0) * HIDDEN_SIZE * 4) as u64, mc as i32, HIDDEN_SIZE as i32, inter as i32)?;
                    c0 += mc;
                }
            } else {
                self.dequant(fc1, e)?;
                let mut c0 = 0usize;
                while c0 < m_tot {
                    let mc_cap = ((self.mlp_chunk * 16384) / (inter * 2)).max(1);
                    let mc = (m_tot - c0).min(mc_cap);
                    self.blas.gemm_f32_optn(self.d_w_deq.ptr, dx + ((off + c0) * HIDDEN_SIZE * 4) as u64, self.d_mlp_up.ptr, mc as i32, (inter * 2) as i32, HIDDEN_SIZE as i32)?;
                    let tot = mc * inter;
                    let mut px = self.d_mlp_up.ptr; let mut po = self.d_mlp_act.ptr; let mut n = tot as u64;
                    let mut p: [*mut c_void; 3] = [&mut px as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
                    unsafe { launch_on_stream(&self.bk.swiglu7_f32, (tot.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                    self.dequant(fc2, e)?;
                    self.blas.gemm_f32_optn(self.d_w_deq.ptr, self.d_mlp_act.ptr, do_ + ((off + c0) * HIDDEN_SIZE * 4) as u64, mc as i32, HIDDEN_SIZE as i32, inter as i32)?;
                    c0 += mc;
                    if c0 < m_tot { self.dequant(fc1, e)?; }
                }
            }
            off += m_tot;
        }
        Ok(())
    }

    fn add_inplace(&self, da: u64, db: u64, n: usize) -> Result<()> {
        let mut a = da; let mut b = db; let mut nv = n as u64;
        let mut p: [*mut c_void; 3] = [&mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut nv as *mut _ as *mut c_void];
        unsafe { launch_on_stream(&self.bk.add_inplace_f32, (n.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p) }
    }

    /// PreAdapter chunked in-place using `d_norm` / `d_shared_out` (ZERO extra VRAM allocations!).
    fn run_pre_adapter(&self, pack: &StepPack, layout: &GlobalLayout) -> Result<()> {
        let s_tot = layout.s_tot;
        self.d_s.zero_bytes_async(s_tot * STREAM_DIM * 4, self.stream.0)?;
        self.blas.set_stream(self.stream.0)?;
        let chunk = 512usize;
        let d_in = self.d_norm.ptr;           // >= 512 * 5120 * 4 = 10 MiB
        let d_out = self.d_shared_out.ptr;    // >= 512 * 12288 * 4 = 24 MiB
        let d_map = self.d_branch.ptr;        // >= 512 * 4 = 2 KiB
        let embed = |idxs: &[usize], in_ch: usize, dw: &DevBuf, db: &DevBuf| -> Result<()> {
            for sub in idxs.chunks(chunk) {
                let m = sub.len();
                let mut h_in = vec![0.0f32; m * in_ch];
                for (i, &g) in sub.iter().enumerate() {
                    h_in[i * in_ch..(i + 1) * in_ch].copy_from_slice(&pack.x_raw[g * 5120..g * 5120 + in_ch]);
                }
                let dst_map: Vec<i32> = sub.iter().map(|&g| layout.inv_perm[g]).collect();
                unsafe {
                    check_cu(sys::cuMemcpyHtoDAsync_v2(d_in, h_in.as_ptr() as *const c_void, h_in.len() * 4, self.stream.0), "pre_h2d_in")?;
                    check_cu(sys::cuMemcpyHtoDAsync_v2(d_map, dst_map.as_ptr() as *const c_void, m * 4, self.stream.0), "pre_h2d_map")?;
                }
                self.blas.gemm_f32_optn(dw.ptr, d_in, d_out, m as i32, STREAM_DIM as i32, in_ch as i32)?;
                {
                    let mut px = d_out; let mut pb = db.ptr; let mut si = m as i32; let mut di = STREAM_DIM as i32;
                    let mut p: [*mut c_void; 4] = [&mut px as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void];
                    unsafe { launch_on_stream(&self.bk.add_bias_f32, ((m * STREAM_DIM).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                }
                let mut ps = d_out; let mut pm = d_map; let mut pd = self.d_s.ptr; let mut ni = m as i32; let mut wi = STREAM_DIM as i32;
                let mut p: [*mut c_void; 5] = [&mut ps as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void, &mut pd as *mut _ as *mut c_void, &mut ni as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void];
                unsafe { launch_on_stream(&self.bk.scatter_rows_f32, (m as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                self.stream.sync()?;
            }
            Ok(())
        };
        let a = &self.weights.adapters;
        embed(&layout.video_idx, 48, &a.video_emb_w, &a.video_emb_b)?;
        embed(&layout.audio_idx, 64, &a.audio_emb_w, &a.audio_emb_b)?;
        embed(&layout.text_idx, 5120, &a.text_emb_w, &a.text_emb_b)?;
        if pack.meta.time_dim > 0 {
            let td = pack.meta.time_dim;
            let mut h_s = vec![0.0f32; s_tot * STREAM_DIM];
            self.d_s.d2h_async(h_s.as_mut_ptr() as *mut u8, 0, h_s.len() * 4, self.stream.0)?;
            self.stream.sync()?;
            for (p_idx, &nat) in layout.perm.iter().enumerate() {
                let src = &pack.time_tok[nat as usize * td..(nat as usize + 1) * td];
                h_s[p_idx * STREAM_DIM..p_idx * STREAM_DIM + td].copy_from_slice(src);
            }
            self.d_s.h2d_async(0, h_s.as_ptr() as *const u8, h_s.len() * 4, self.stream.0)?;
            self.stream.sync()?;
        }
        Ok(())
    }

    /// PostAdapter chunked in-place (ZERO extra VRAM allocations!) -> `[s_tot, 64]` natural order.
    fn run_post_adapter(&self, layout: &GlobalLayout) -> Result<Vec<f32>> {
        let s_tot = layout.s_tot;
        let mut h_s = vec![0.0f32; s_tot * STREAM_DIM];
        self.d_s.d2h_async(h_s.as_mut_ptr() as *mut u8, 0, h_s.len() * 4, self.stream.0)?;
        self.stream.sync()?;
        let mut out = vec![0.0f32; s_tot * 64];
        let chunk = 512usize;
        let d_in = self.d_norm.ptr;           // >= 24 MiB
        let d_out = self.d_shared_out.ptr;    // >= 128 KiB
        let dummy_cu = self.d_branch.ptr;     // zeroed 16 bytes
        unsafe { check_cu(sys::cuMemsetD8Async(dummy_cu, 0, 16, self.stream.0), "post_zero")?; }
        let a = &self.weights.adapters;
        let proj_mod = |idxs: &[usize], out_ch: usize, norm_w: &DevBuf, lin_w: &DevBuf, dst: &mut [f32]| -> Result<()> {
            for sub in idxs.chunks(chunk) {
                let m = sub.len();
                let mut h_in = vec![0.0f32; m * STREAM_DIM];
                for (i, &nat) in sub.iter().enumerate() {
                    let p_idx = layout.inv_perm[nat] as usize;
                    h_in[i * STREAM_DIM..(i + 1) * STREAM_DIM].copy_from_slice(&h_s[p_idx * STREAM_DIM..(p_idx + 1) * STREAM_DIM]);
                }
                unsafe { check_cu(sys::cuMemcpyHtoDAsync_v2(d_in, h_in.as_ptr() as *const c_void, h_in.len() * 4, self.stream.0), "post_h2d")?; }
                let mut px = d_in; let mut pw = norm_w.ptr; let mut pc = dummy_cu; let mut po = d_in;
                let mut si = m as i32; let mut hi = 1i32; let mut di = STREAM_DIM as i32; let mut nm = 1i32; let mut eps = 1e-6f32; let mut wb = 1.0f32;
                let mut p: [*mut c_void; 10] = [
                    &mut px as *mut _ as *mut c_void, &mut pw as *mut _ as *mut c_void, &mut pc as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void,
                    &mut di as *mut _ as *mut c_void, &mut nm as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void, &mut wb as *mut _ as *mut c_void,
                ];
                unsafe { launch_on_stream(&self.bk.rmsnorm_mod, (m as u32, 1, 1), (256, 1, 1), 0, self.stream.0, &mut p)?; }
                self.blas.set_stream(self.stream.0)?;
                self.blas.gemm_f32_optn(lin_w.ptr, d_in, d_out, m as i32, out_ch as i32, STREAM_DIM as i32)?;
                let mut h_o = vec![0.0f32; m * out_ch];
                unsafe { check_cu(sys::cuMemcpyDtoHAsync_v2(h_o.as_mut_ptr() as *mut c_void, d_out, h_o.len() * 4, self.stream.0), "post_d2h")?; }
                self.stream.sync()?;
                for (i, &nat) in sub.iter().enumerate() {
                    dst[nat * 64..nat * 64 + out_ch].copy_from_slice(&h_o[i * out_ch..(i + 1) * out_ch]);
                }
            }
            Ok(())
        };
        proj_mod(&layout.video_idx, 48, &a.final_norm_video, &a.final_linear_video, &mut out)?;
        proj_mod(&layout.audio_idx, 64, &a.final_norm_audio, &a.final_linear_audio, &mut out)?;
        Ok(out)
    }

    pub fn forward_full(&mut self, pack: &StepPack, layout: &GlobalLayout) -> Result<(Vec<f32>, StepTiming)> {
        let t_all = Instant::now();
        let (mut mhc_s, mut attn_s, mut dense_mlp_s, mut moe_pre_s, mut moe_r_s, mut moe_m_s) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut peak_vram = query_vram_mib()?.0;

        self.run_pre_adapter(pack, layout)?;
        let s = layout.s_tot;

        // `d_mlp_up` (64 MiB) is free during `moe_routed`: holds `d_xh` (18.7 MB) and `d_yh` (18.7 MB)!
        let head_bytes = (s * EXPERT_DIM * 4 + 255) & !255;
        if head_bytes * 2 > self.mlp_chunk * 16384 * 4 {
            bail!("d_mlp_up too small for dual MoE head buffers: {} > {}", head_bytes * 2, self.mlp_chunk * 16384 * 4);
        }
        let d_xh = self.d_mlp_up.ptr;
        let d_yh = self.d_mlp_up.ptr + head_bytes as u64;

        let mut prefetched_next = false;

        for l_idx in 0..NUM_LAYERS {
            let l = &self.weights.layers[l_idx];
            if l_idx == 2 && !prefetched_next {
                self.moe_ws.slots[0].enqueue_head_h2d(&self.moe_store, 2, 0, &self.moe_ws.s_h2d)?;
                prefetched_next = true;
            }
            let t0 = Instant::now();
            self.mhc_pre(l, true, layout)?;
            self.stream.sync()?;
            mhc_s += t0.elapsed().as_secs_f64();

            let t0 = Instant::now();
            self.attention_varlen(l_idx, l, layout)?;
            self.stream.sync()?;
            attn_s += t0.elapsed().as_secs_f64();

            let t0 = Instant::now();
            self.mhc_post(l, true, s)?;
            self.mhc_pre(l, false, layout)?;
            self.stream.sync()?;
            mhc_s += t0.elapsed().as_secs_f64();

            if !is_moe_layer(l_idx) {
                let t0 = Instant::now();
                self.rmsnorm(self.d_x.ptr, l.mlp_pre_norm.ptr, self.d_norm.ptr, s, 1, HIDDEN_SIZE, 3, &layout.mod_meta)?;
                self.run_swiglu7_mlp(l_idx, l.up_gate_proj.as_ref().unwrap(), l.down_proj.as_ref().unwrap(), self.d_norm.ptr, self.d_branch.ptr, 8192, &layout.mod_meta)?;
                self.stream.sync()?;
                dense_mlp_s += t0.elapsed().as_secs_f64();
            } else {
                let t0 = Instant::now();
                self.rmsnorm(self.d_x.ptr, l.mlp_pre_norm.ptr, self.d_norm.ptr, s, 1, HIDDEN_SIZE, 3, &layout.mod_meta)?;
                self.lin_opt(l_idx, l.split_linear.as_ref().unwrap(), self.d_norm.ptr, self.d_branch.ptr, &layout.mod_meta)?;
                self.run_swiglu7_mlp(l_idx, l.shared_fc1.as_ref().unwrap(), l.shared_fc2.as_ref().unwrap(), self.d_norm.ptr, self.d_shared_out.ptr, 1280, &layout.mod_meta)?;
                self.run_swiglu7_mlp(l_idx, l.mod_shared_fc1.as_ref().unwrap(), l.mod_shared_fc2.as_ref().unwrap(), self.d_norm.ptr, self.d_norm.ptr, 1280, &layout.mod_meta)?;
                self.add_inplace(self.d_shared_out.ptr, self.d_norm.ptr, s * HIDDEN_SIZE)?;
                let rg = l.router_gate.as_ref().unwrap();
                self.dequant(rg, 0)?;
                self.stream.sync()?;
                moe_pre_s += t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                let use_fp32 = self.cfg.layer_wdown_is_fp32(l_idx);
                let rb_base = l.router_bias.as_ref().unwrap().ptr;
                // 3a (lossless): queue ALL 12 heads' routers on s_comp with ONE sync per layer (432 -> 36 syncs)!
                let mut all_tidx: Vec<Vec<i32>> = (0..NUM_MOE_HEADS).map(|_| vec![0i32; s * 6]).collect();
                let mut all_tw: Vec<Vec<f32>> = (0..NUM_MOE_HEADS).map(|_| vec![0.0f32; s * 6]).collect();
                self.moe_ws.blas.set_stream(self.moe_ws.s_comp.0)?;
                for h in 0..NUM_MOE_HEADS {
                    let mut psrc = self.d_branch.ptr;
                    let mut pdst = d_xh;
                    let mut si = s as i32;
                    let mut di = HIDDEN_SIZE as i32;
                    let mut hoff = (h * EXPERT_DIM) as i32;
                    let mut dh = EXPERT_DIM as i32;
                    let mut pe: [*mut c_void; 6] = [
                        &mut psrc as *mut _ as *mut c_void, &mut pdst as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                        &mut hoff as *mut _ as *mut c_void, &mut dh as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_on_stream(&self.bk.extract_head_f32, ((s * EXPERT_DIM).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.moe_ws.s_comp.0, &mut pe)?;
                    }
                    let d_gate_h = self.d_w_deq.ptr + (h * EXPERT_DIM * EXPERT_DIM * 4) as u64;
                    let d_bias_h = rb_base + (h * EXPERT_DIM * 4) as u64;
                    self.moe_ws.blas.gemm_f32_optn(d_gate_h, d_xh, self.moe_ws.d_logits.ptr, s as i32, 256, EXPERT_DIM as i32)?;
                    let mut e_i32 = 256i32;
                    let mut rs = crate::models::magi2::config::ROUTE_SCALE;
                    let mut p_log = self.moe_ws.d_logits.ptr;
                    let mut p_bias = d_bias_h;
                    let mut p_idx = self.moe_ws.d_topk_idx.ptr;
                    let mut p_w = self.moe_ws.d_topk_w.ptr;
                    let mut rp: [*mut c_void; 7] = [
                        &mut p_log as *mut _ as *mut c_void, &mut p_bias as *mut _ as *mut c_void,
                        &mut p_idx as *mut _ as *mut c_void, &mut p_w as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut e_i32 as *mut _ as *mut c_void,
                        &mut rs as *mut _ as *mut c_void,
                    ];
                    unsafe { launch_on_stream(&self.moe_ws.kernels.router_topk, (s as u32, 1, 1), (256, 1, 1), 0, self.moe_ws.s_comp.0, &mut rp)?; }
                    self.moe_ws.d_topk_idx.d2h_async(all_tidx[h].as_mut_ptr() as *mut u8, 0, all_tidx[h].len() * 4, self.moe_ws.s_comp.0)?;
                    self.moe_ws.d_topk_w.d2h_async(all_tw[h].as_mut_ptr() as *mut u8, 0, all_tw[h].len() * 4, self.moe_ws.s_comp.0)?;
                }
                self.moe_ws.s_comp.sync()?;
                let plans: Vec<_> = (0..NUM_MOE_HEADS).map(|h| build_routing_plan(&all_tidx[h], &all_tw[h], s)).collect();
                for h in 0..NUM_MOE_HEADS {
                    let cur_slot = h & 1;
                    if h + 1 < NUM_MOE_HEADS {
                        self.moe_ws.slots[cur_slot ^ 1].enqueue_head_h2d(&self.moe_store, l_idx, h + 1, &self.moe_ws.s_h2d)?;
                    } else if l_idx + 1 <= 37 {
                        self.moe_ws.slots[cur_slot ^ 1].enqueue_head_h2d(&self.moe_store, l_idx + 1, 0, &self.moe_ws.s_h2d)?;
                    }
                    let mut psrc = self.d_branch.ptr;
                    let mut pdst = d_xh;
                    let mut si = s as i32;
                    let mut di = HIDDEN_SIZE as i32;
                    let mut hoff = (h * EXPERT_DIM) as i32;
                    let mut dh = EXPERT_DIM as i32;
                    let mut pe: [*mut c_void; 6] = [
                        &mut psrc as *mut _ as *mut c_void, &mut pdst as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                        &mut hoff as *mut _ as *mut c_void, &mut dh as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        launch_on_stream(&self.bk.extract_head_f32, ((s * EXPERT_DIM).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.moe_ws.s_comp.0, &mut pe)?;
                    }
                    self.moe_ws.compute_head_slot(cur_slot, &plans[h], d_xh, d_yh, s, use_fp32)?;
                    {
                        let mut psrc = d_yh;
                        let mut pdst = self.d_norm.ptr;
                        let mut pi: [*mut c_void; 6] = [
                            &mut psrc as *mut _ as *mut c_void, &mut pdst as *mut _ as *mut c_void,
                            &mut si as *mut _ as *mut c_void, &mut di as *mut _ as *mut c_void,
                            &mut hoff as *mut _ as *mut c_void, &mut dh as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            launch_on_stream(&self.bk.insert_head_f32, ((s * EXPERT_DIM).div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, self.moe_ws.s_comp.0, &mut pi)?;
                        }
                    }
                }
                self.moe_ws.s_comp.sync()?;
                moe_r_s += t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                self.lin_opt(l_idx, l.merge_linear.as_ref().unwrap(), self.d_norm.ptr, self.d_branch.ptr, &layout.mod_meta)?;
                self.add_inplace(self.d_branch.ptr, self.d_shared_out.ptr, s * HIDDEN_SIZE)?;
                self.stream.sync()?;
                moe_m_s += t0.elapsed().as_secs_f64();
            }

            let t0 = Instant::now();
            self.mhc_post(l, false, s)?;
            self.stream.sync()?;
            mhc_s += t0.elapsed().as_secs_f64();

            let u = query_vram_mib()?.0;
            if u > peak_vram { peak_vram = u; }
            if self.cfg.profile && matches!(l_idx, 0 | 2 | 10 | 20 | 30 | 37 | 39) {
                let mut sample = vec![0.0f32; 1024];
                self.d_s.d2h_async(sample.as_mut_ptr() as *mut u8, 0, sample.len() * 4, self.stream.0)?;
                self.stream.sync()?;
                let nans = sample.iter().filter(|v| v.is_nan() || v.is_infinite()).count();
                let rms = (sample.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / sample.len() as f64).sqrt();
                eprintln!("[H3_PROFILE] L{l_idx:02} | elapsed={:.2}s | VRAM={u:.0} MiB | sample_rms={rms:.4} nan={nans}", t_all.elapsed().as_secs_f64());
            }
        }
        let out = self.run_post_adapter(layout)?;
        let nans = out.iter().filter(|v| v.is_nan() || v.is_infinite()).count();
        if nans > 0 { bail!("NaN/Inf detected in MAGI-2 DiT output: {nans}"); }
        let timing = StepTiming {
            total_s: t_all.elapsed().as_secs_f64(),
            mhc_s,
            attn_s,
            dense_mlp_s,
            moe_pre_shared_s: moe_pre_s,
            moe_routed_s: moe_r_s,
            moe_merge_s: moe_m_s,
            peak_vram_mib: peak_vram,
        };
        Ok((out, timing))
    }
}
