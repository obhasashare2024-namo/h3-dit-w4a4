//! Double-buffered head-by-head MoE execution engine for MAGI-2 (`OP_N, OP_N` W[K][N]).
use std::ffi::c_void;
use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::cuda_backend::cudarc::driver::{CudaContext, CudaFunction};

use crate::backends::magi2_sm61_ffi::{
    launch_on_stream, load_nvrtc_module, CudaEventHandle, CudaStreamHandle, DevBuf, Sm61Blas,
    MAGI2_MOE_CU,
};
use crate::models::magi2::config::{
    EXPERTS_PER_HEAD, EXPERT_DIM, EXPERT_INTER, ROUTE_SCALE, TOP_K,
};
use crate::models::magi2::loader::{MoeLayerOffsets, MoePinnedStore};

pub struct MoeKernels {
    pub router_topk: CudaFunction,
    pub compute_srow_gu: CudaFunction,
    pub compute_sw_down_i8: CudaFunction,
    pub unpack_fold_gu_opnn_i8: CudaFunction,
    pub unpack_down_opnn_f32: CudaFunction,
    pub unpack_down_opnn_i8: CudaFunction,
    pub gather_quant_i8: CudaFunction,
    pub swiglu7_f32: CudaFunction,
    pub swiglu7_i8: CudaFunction,
    pub scatter_add_f32: CudaFunction,
    pub scatter_add_i32: CudaFunction,
}

impl MoeKernels {
    pub fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let names = [
            "magi2_router_topk_f32",
            "magi2_compute_srow_gu",
            "magi2_compute_sw_down_i8",
            "magi2_unpack_fold_gu_opnn_i8",
            "magi2_unpack_down_opnn_f32",
            "magi2_unpack_down_opnn_i8",
            "magi2_moe_gather_quant_i8",
            "magi2_swiglu7_i32_to_f32",
            "magi2_swiglu7_i32_to_i8",
            "magi2_moe_scatter_add_f32",
            "magi2_moe_scatter_add_i32",
        ];
        let mut fns = load_nvrtc_module(ctx, MAGI2_MOE_CU, "magi2_moe", &names)?;
        Ok(Self {
            scatter_add_i32: fns.pop().unwrap(),
            scatter_add_f32: fns.pop().unwrap(),
            swiglu7_i8: fns.pop().unwrap(),
            swiglu7_f32: fns.pop().unwrap(),
            gather_quant_i8: fns.pop().unwrap(),
            unpack_down_opnn_i8: fns.pop().unwrap(),
            unpack_down_opnn_f32: fns.pop().unwrap(),
            unpack_fold_gu_opnn_i8: fns.pop().unwrap(),
            compute_sw_down_i8: fns.pop().unwrap(),
            compute_srow_gu: fns.pop().unwrap(),
            router_topk: fns.pop().unwrap(),
        })
    }
}

/// Static VRAM staging slot for 1 head (256 experts raw W4 + scales ≈ 127 MiB).
pub struct HeadBufSlot {
    pub wg_qw: DevBuf,
    pub wg_sc: DevBuf,
    pub wu_qw: DevBuf,
    pub wu_sc: DevBuf,
    pub wd_qw: DevBuf,
    pub wd_sc: DevBuf,
    pub ev_h2d_done: CudaEventHandle,
    pub ev_comp_done: CudaEventHandle,
}

impl HeadBufSlot {
    pub fn alloc(o: &MoeLayerOffsets, s_comp: &CudaStreamHandle) -> Result<Self> {
        let ev_h2d_done = CudaEventHandle::new()?;
        let ev_comp_done = CudaEventHandle::new()?;
        // Pre-record comp_done so first H2D does not deadlock
        ev_comp_done.record(s_comp.0)?;
        Ok(Self {
            wg_qw: DevBuf::alloc(o.wg_qw_head)?,
            wg_sc: DevBuf::alloc(o.wg_sc_head)?,
            wu_qw: DevBuf::alloc(o.wu_qw_head)?,
            wu_sc: DevBuf::alloc(o.wu_sc_head)?,
            wd_qw: DevBuf::alloc(o.wd_qw_head)?,
            wd_sc: DevBuf::alloc(o.wd_sc_head)?,
            ev_h2d_done,
            ev_comp_done,
        })
    }

    pub fn enqueue_head_h2d(
        &self,
        store: &MoePinnedStore,
        layer: usize,
        head: usize,
        s_h2d: &CudaStreamHandle,
    ) -> Result<()> {
        let o = &store.offsets[layer - 2];
        // Wait until previous compute using this slot finishes!
        s_h2d.wait_event(self.ev_comp_done.0)?;
        let wg_qw_s = store.slice(layer, o.wg_qw_off + head * o.wg_qw_head, o.wg_qw_head);
        let wg_sc_s = store.slice(layer, o.wg_sc_off + head * o.wg_sc_head, o.wg_sc_head);
        let wu_qw_s = store.slice(layer, o.wu_qw_off + head * o.wu_qw_head, o.wu_qw_head);
        let wu_sc_s = store.slice(layer, o.wu_sc_off + head * o.wu_sc_head, o.wu_sc_head);
        let wd_qw_s = store.slice(layer, o.wd_qw_off + head * o.wd_qw_head, o.wd_qw_head);
        let wd_sc_s = store.slice(layer, o.wd_sc_off + head * o.wd_sc_head, o.wd_sc_head);
        self.wg_qw.h2d_async(0, wg_qw_s.as_ptr(), wg_qw_s.len(), s_h2d.0)?;
        self.wg_sc.h2d_async(0, wg_sc_s.as_ptr(), wg_sc_s.len(), s_h2d.0)?;
        self.wu_qw.h2d_async(0, wu_qw_s.as_ptr(), wu_qw_s.len(), s_h2d.0)?;
        self.wu_sc.h2d_async(0, wu_sc_s.as_ptr(), wu_sc_s.len(), s_h2d.0)?;
        self.wd_qw.h2d_async(0, wd_qw_s.as_ptr(), wd_qw_s.len(), s_h2d.0)?;
        self.wd_sc.h2d_async(0, wd_sc_s.as_ptr(), wd_sc_s.len(), s_h2d.0)?;
        self.ev_h2d_done.record(s_h2d.0)?;
        Ok(())
    }
}

pub struct RoutingPlan {
    pub total_pad: usize,
    pub max_mp: usize,
    pub offsets: Vec<usize>,
    pub m_real: Vec<usize>,
    pub m_pad: Vec<usize>,
    pub tok_idx: Vec<i32>,
    pub exp_idx: Vec<i32>,
    pub w_route: Vec<f32>,
}

/// Bucket-sort `(topk_idx [S, 6], topk_w [S, 6])` into expert-contiguous 4-aligned segments.
pub fn build_routing_plan(topk_idx: &[i32], topk_w: &[f32], s_len: usize) -> RoutingPlan {
    let mut counts = vec![0usize; EXPERTS_PER_HEAD];
    for &e in &topk_idx[..s_len * TOP_K] {
        counts[e as usize] += 1;
    }
    let mut offsets = vec![0usize; EXPERTS_PER_HEAD];
    let mut m_pad = vec![0usize; EXPERTS_PER_HEAD];
    let mut cur = 0usize;
    let mut max_mp = 0usize;
    for e in 0..EXPERTS_PER_HEAD {
        offsets[e] = cur;
        let mp = if counts[e] > 0 { (counts[e] + 3) & !3 } else { 0 };
        m_pad[e] = mp;
        if mp > max_mp { max_mp = mp; }
        cur += mp;
    }
    let mut tok_idx = vec![-1i32; cur];
    let mut exp_idx = vec![0i32; cur];
    let mut w_route = vec![0.0f32; cur];
    let mut cursors = offsets.clone();
    for e in 0..EXPERTS_PER_HEAD {
        for p in offsets[e]..offsets[e] + m_pad[e] {
            exp_idx[p] = e as i32;
        }
    }
    for s in 0..s_len {
        let base = s * TOP_K;
        for k in 0..TOP_K {
            let e = topk_idx[base + k] as usize;
            let p = cursors[e];
            cursors[e] += 1;
            tok_idx[p] = s as i32;
            w_route[p] = topk_w[base + k];
        }
    }
    RoutingPlan {
        total_pad: cur,
        max_mp,
        offsets,
        m_real: counts,
        m_pad,
        tok_idx,
        exp_idx,
        w_route,
    }
}

pub struct MoeWorkspace {
    pub kernels: MoeKernels,
    pub s_h2d: CudaStreamHandle,
    pub s_comp: CudaStreamHandle,
    pub blas: Sm61Blas,
    pub slots: [HeadBufSlot; 2],
    // Per-head unfolded weights on GPU (reused across heads)
    pub d_srow_gu: DevBuf,
    pub d_sw_all: DevBuf,
    pub d_wgu8: DevBuf,     // [256, 256, 2560] i8 = 167.8 MB
    pub d_wd8: DevBuf,      // [256, 1280, 256] i8 = 83.9 MB
    pub d_wdf32: DevBuf,    // [256, 1280, 256] f32 = 335.5 MB
    // Scratch buffers sized to max_s (merged cond+uncond) and max_mp
    pub d_tok_idx: DevBuf,
    pub d_exp_idx: DevBuf,
    pub d_w_route: DevBuf,
    pub d_x8_all: DevBuf,
    pub d_xsc_all: DevBuf,
    pub d_cgu32: DevBuf,
    pub d_a8: DevBuf,
    pub d_asc: DevBuf,
    pub d_af32: DevBuf,
    pub d_cd32: DevBuf,
    pub d_yef32: DevBuf,
    // Router buffers (single head)
    pub d_logits: DevBuf,
    pub d_topk_idx: DevBuf,
    pub d_topk_w: DevBuf,
    pub max_s: usize,
    pub max_total_pad: usize,
    pub max_mp: usize,
}

impl MoeWorkspace {

    pub fn new(ctx: &Arc<CudaContext>, sample_off: &MoeLayerOffsets, max_s: usize, need_fp32_wdown: bool) -> Result<Self> {
        Self::new_with_min_buf(ctx, sample_off, max_s, need_fp32_wdown, true, 0)
    }
    pub fn new_with_min_buf(ctx: &Arc<CudaContext>, sample_off: &MoeLayerOffsets, max_s: usize, need_fp32_wdown: bool, need_i8_wdown: bool, min_wdf32_bytes: usize) -> Result<Self> {
        let kernels = MoeKernels::compile(ctx)?;
        let s_h2d = CudaStreamHandle::new_non_blocking()?;
        let s_comp = CudaStreamHandle::new_non_blocking()?;
        let blas = Sm61Blas::new(s_comp.0)?;
        let slots = [
            HeadBufSlot::alloc(sample_off, &s_comp)?,
            HeadBufSlot::alloc(sample_off, &s_comp)?,
        ];
        // Worst-case padded total: S*6 + 256*3
        let max_total_pad = max_s * TOP_K + EXPERTS_PER_HEAD * 4;
        let max_mp = max_s.min(4096).max(2048);
        Ok(Self {
            kernels,
            s_h2d,
            s_comp,
            blas,
            slots,
            d_srow_gu: DevBuf::alloc(EXPERTS_PER_HEAD * EXPERT_DIM * 4)?,
            d_sw_all: DevBuf::alloc(EXPERTS_PER_HEAD * 4)?,
            d_wgu8: DevBuf::alloc(EXPERTS_PER_HEAD * EXPERT_DIM * (EXPERT_INTER * 2))?,
            d_wd8: DevBuf::alloc(if need_i8_wdown { EXPERTS_PER_HEAD * EXPERT_INTER * EXPERT_DIM } else { 16 })?,
            d_wdf32: DevBuf::alloc(if need_fp32_wdown {
                (EXPERTS_PER_HEAD * EXPERT_INTER * EXPERT_DIM * 4).max(min_wdf32_bytes)
            } else {
                min_wdf32_bytes.max(16)
            })?,
            d_tok_idx: DevBuf::alloc(max_total_pad * 4)?,
            d_exp_idx: DevBuf::alloc(max_total_pad * 4)?,
            d_w_route: DevBuf::alloc(max_total_pad * 4)?,
            d_x8_all: DevBuf::alloc(max_total_pad * EXPERT_DIM)?,
            d_xsc_all: DevBuf::alloc(max_total_pad * 4)?,
            d_cgu32: DevBuf::alloc(max_mp * (EXPERT_INTER * 2) * 4)?,
            d_a8: DevBuf::alloc(max_mp * EXPERT_INTER)?,
            d_asc: DevBuf::alloc(max_mp * 4)?,
            d_af32: DevBuf::alloc(if need_fp32_wdown { max_mp * EXPERT_INTER * 4 } else { 16 })?,
            d_cd32: DevBuf::alloc(max_mp * EXPERT_DIM * 4)?,
            d_yef32: DevBuf::alloc(if need_fp32_wdown { max_mp * EXPERT_DIM * 4 } else { 16 })?,
            d_logits: DevBuf::alloc(max_s * EXPERTS_PER_HEAD * 4)?,
            d_topk_idx: DevBuf::alloc(max_s * TOP_K * 4)?,
            d_topk_w: DevBuf::alloc(max_s * TOP_K * 4)?,
            max_s,
            max_total_pad,
            max_mp,
        })
    }

    pub fn ensure_mp_cap(&mut self, need_mp: usize, need_fp32_wdown: bool) -> Result<()> {
        if need_mp <= self.max_mp {
            return Ok(());
        }
        let mp = ((need_mp + 255) & !255).max(self.max_mp * 2);
        self.d_cgu32 = DevBuf::alloc(mp * (EXPERT_INTER * 2) * 4)?;
        self.d_a8 = DevBuf::alloc(mp * EXPERT_INTER)?;
        self.d_asc = DevBuf::alloc(mp * 4)?;
        self.d_cd32 = DevBuf::alloc(mp * EXPERT_DIM * 4)?;
        if need_fp32_wdown {
            self.d_af32 = DevBuf::alloc(mp * EXPERT_INTER * 4)?;
            self.d_yef32 = DevBuf::alloc(mp * EXPERT_DIM * 4)?;
        }
        self.max_mp = mp;
        Ok(())
    }

    /// Run router top-k for one head (`d_xh`: `[S, 256]` f32, `d_gate_f32`: `[256, 256]` f32, `d_bias`: `[256]` f32).
    pub fn route_head(
        &self,
        d_xh: u64,
        d_gate_f32: u64,
        d_bias: u64,
        s_len: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.blas.set_stream(self.s_comp.0)?;
        self.blas.gemm_f32_optn(
            d_gate_f32,
            d_xh,
            self.d_logits.ptr,
            s_len as i32,
            EXPERTS_PER_HEAD as i32,
            EXPERT_DIM as i32,
        )?;
        let mut s_i32 = s_len as i32;
        let mut e_i32 = EXPERTS_PER_HEAD as i32;
        let mut rs = ROUTE_SCALE;
        let mut p_log = self.d_logits.ptr;
        let mut p_bias = d_bias;
        let mut p_idx = self.d_topk_idx.ptr;
        let mut p_w = self.d_topk_w.ptr;
        let mut params: [*mut c_void; 7] = [
            &mut p_log as *mut _ as *mut c_void,
            &mut p_bias as *mut _ as *mut c_void,
            &mut p_idx as *mut _ as *mut c_void,
            &mut p_w as *mut _ as *mut c_void,
            &mut s_i32 as *mut _ as *mut c_void,
            &mut e_i32 as *mut _ as *mut c_void,
            &mut rs as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(
                &self.kernels.router_topk,
                (s_len as u32, 1, 1),
                (256, 1, 1),
                0,
                self.s_comp.0,
                &mut params,
            )?;
        }
        let mut h_idx = vec![0i32; s_len * TOP_K];
        let mut h_w = vec![0.0f32; s_len * TOP_K];
        self.d_topk_idx.d2h_async(h_idx.as_mut_ptr() as *mut u8, 0, h_idx.len() * 4, self.s_comp.0)?;
        self.d_topk_w.d2h_async(h_w.as_mut_ptr() as *mut u8, 0, h_w.len() * 4, self.s_comp.0)?;
        self.s_comp.sync()?;
        Ok((h_idx, h_w))
    }

    /// Execute one already-staged head slot using `OP_N, OP_N` (`W[K][N]`).
    /// Caller must ensure `slot.ev_h2d_done` has been recorded!
    pub fn compute_head_slot(
        &mut self,
        slot_idx: usize,
        plan: &RoutingPlan,
        d_xh: u64,
        d_yh: u64,
        s_len: usize,
        use_fp32_wdown: bool,
    ) -> Result<()> {
        if plan.total_pad > self.max_total_pad {
            bail!("routing total_pad {} > max {}", plan.total_pad, self.max_total_pad);
        }
        self.ensure_mp_cap(plan.max_mp, use_fp32_wdown)?;
        let slot = &self.slots[slot_idx];
        let stream = self.s_comp.0;
        self.s_comp.wait_event(slot.ev_h2d_done.0)?;
        self.blas.set_stream(stream)?;

        // Upload routing buffers (tiny, <1.5 MB)
        self.d_tok_idx.h2d_async(0, plan.tok_idx.as_ptr() as *const u8, plan.total_pad * 4, stream)?;
        self.d_exp_idx.h2d_async(0, plan.exp_idx.as_ptr() as *const u8, plan.total_pad * 4, stream)?;
        self.d_w_route.h2d_async(0, plan.w_route.as_ptr() as *const u8, plan.total_pad * 4, stream)?;
        // Zero output yh[s_len, 256]
        unsafe {
            crate::backends::magi2_sm61_ffi::check_cu(
                candle_core::cuda_backend::cudarc::driver::sys::cuMemsetD8Async(
                    d_yh,
                    0,
                    s_len * EXPERT_DIM * 4,
                    stream,
                ),
                "cuMemsetD8Async(yh)",
            )?;
        }

        // 1. Compute per-expert srow_gu & unpack+fold W_gate||W_up -> W_gu[E, 256, 2560] INT8
        let mut e_i32 = EXPERTS_PER_HEAD as i32;
        let mut p_wgsc = slot.wg_sc.ptr;
        let mut p_wusc = slot.wu_sc.ptr;
        let mut p_srow = self.d_srow_gu.ptr;
        let mut p1: [*mut c_void; 4] = [
            &mut p_wgsc as *mut _ as *mut c_void,
            &mut p_wusc as *mut _ as *mut c_void,
            &mut p_srow as *mut _ as *mut c_void,
            &mut e_i32 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(&self.kernels.compute_srow_gu, (EXPERTS_PER_HEAD as u32, 1, 1), (256, 1, 1), 0, stream, &mut p1)?;
        }
        let tot_gu_u32 = EXPERTS_PER_HEAD * 32 * 20 * 32 * 2;
        let mut p_wgqw = slot.wg_qw.ptr;
        let mut p_wuqw = slot.wu_qw.ptr;
        let mut p_wgu8 = self.d_wgu8.ptr;
        let mut p2: [*mut c_void; 7] = [
            &mut p_wgqw as *mut _ as *mut c_void,
            &mut p_wuqw as *mut _ as *mut c_void,
            &mut p_wgsc as *mut _ as *mut c_void,
            &mut p_wusc as *mut _ as *mut c_void,
            &mut p_srow as *mut _ as *mut c_void,
            &mut p_wgu8 as *mut _ as *mut c_void,
            &mut e_i32 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(&self.kernels.unpack_fold_gu_opnn_i8, (tot_gu_u32.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut p2)?;
        }

        // 2. Unpack W_down -> FP32 (default) or INT8 (100% wd_sc folded per expert)
        let tot_d_u32 = EXPERTS_PER_HEAD * 160 * 4 * 32 * 2;
        let mut p_wdqw = slot.wd_qw.ptr;
        let mut p_wdsc = slot.wd_sc.ptr;
        if use_fp32_wdown {
            let mut p_wdf32 = self.d_wdf32.ptr;
            let mut pd: [*mut c_void; 4] = [
                &mut p_wdqw as *mut _ as *mut c_void,
                &mut p_wdsc as *mut _ as *mut c_void,
                &mut p_wdf32 as *mut _ as *mut c_void,
                &mut e_i32 as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_on_stream(&self.kernels.unpack_down_opnn_f32, (tot_d_u32.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut pd)?;
            }
        } else {
            let mut p_swa = self.d_sw_all.ptr;
            let mut ps: [*mut c_void; 3] = [
                &mut p_wdsc as *mut _ as *mut c_void,
                &mut p_swa as *mut _ as *mut c_void,
                &mut e_i32 as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_on_stream(&self.kernels.compute_sw_down_i8, (EXPERTS_PER_HEAD as u32, 1, 1), (256, 1, 1), 0, stream, &mut ps)?;
            }
            let mut p_wd8 = self.d_wd8.ptr;
            let mut pd: [*mut c_void; 5] = [
                &mut p_wdqw as *mut _ as *mut c_void,
                &mut p_wdsc as *mut _ as *mut c_void,
                &mut p_swa as *mut _ as *mut c_void,
                &mut p_wd8 as *mut _ as *mut c_void,
                &mut e_i32 as *mut _ as *mut c_void,
            ];
            unsafe {
                launch_on_stream(&self.kernels.unpack_down_opnn_i8, (tot_d_u32.div_ceil(256) as u32, 1, 1), (256, 1, 1), 0, stream, &mut pd)?;
            }
        }

        // 3. Single-launch gather + srow + dynamic INT8 quantize across all padded tokens
        let mut p_xh = d_xh;
        let mut p_tok = self.d_tok_idx.ptr;
        let mut p_exp = self.d_exp_idx.ptr;
        let mut p_x8 = self.d_x8_all.ptr;
        let mut p_xsc = self.d_xsc_all.ptr;
        let mut tp_i32 = plan.total_pad as i32;
        let mut pg: [*mut c_void; 7] = [
            &mut p_xh as *mut _ as *mut c_void,
            &mut p_tok as *mut _ as *mut c_void,
            &mut p_exp as *mut _ as *mut c_void,
            &mut p_srow as *mut _ as *mut c_void,
            &mut p_x8 as *mut _ as *mut c_void,
            &mut p_xsc as *mut _ as *mut c_void,
            &mut tp_i32 as *mut _ as *mut c_void,
        ];
        unsafe {
            launch_on_stream(&self.kernels.gather_quant_i8, (plan.total_pad as u32, 1, 1), (256, 1, 1), 0, stream, &mut pg)?;
        }

        // 4. Per-expert loop (OP_N, OP_N, 512 calls/head max)
        for e in 0..EXPERTS_PER_HEAD {
            let mr = plan.m_real[e];
            if mr == 0 {
                continue;
            }
            let mp = plan.m_pad[e];
            let off = plan.offsets[e];
            let wgu_e = self.d_wgu8.ptr + (e * EXPERT_DIM * (EXPERT_INTER * 2)) as u64;
            let x8_e = self.d_x8_all.ptr + (off * EXPERT_DIM) as u64;
            self.blas.gemm_i8_opnn(
                wgu_e,
                x8_e,
                self.d_cgu32.ptr,
                mp as i32,
                (EXPERT_INTER * 2) as i32,
                EXPERT_DIM as i32,
            )?;

            let mut mr_i32 = mr as i32;
            let mut mp_i32 = mp as i32;
            let mut p_cgu = self.d_cgu32.ptr;
            let mut p_xsc_e = self.d_xsc_all.ptr + (off * 4) as u64;
            let mut p_tok_e = self.d_tok_idx.ptr + (off * 4) as u64;
            let mut p_wr_e = self.d_w_route.ptr + (off * 4) as u64;
            let mut p_yh = d_yh;

            if use_fp32_wdown {
                let mut p_af32 = self.d_af32.ptr;
                let mut ps: [*mut c_void; 5] = [
                    &mut p_cgu as *mut _ as *mut c_void,
                    &mut p_xsc_e as *mut _ as *mut c_void,
                    &mut p_af32 as *mut _ as *mut c_void,
                    &mut mr_i32 as *mut _ as *mut c_void,
                    &mut mp_i32 as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_on_stream(&self.kernels.swiglu7_f32, (mp as u32, 1, 1), (256, 1, 1), 0, stream, &mut ps)?;
                }
                let wd_e = self.d_wdf32.ptr + (e * EXPERT_INTER * EXPERT_DIM * 4) as u64;
                self.blas.gemm_f32_opnn(
                    wd_e,
                    self.d_af32.ptr,
                    self.d_yef32.ptr,
                    mp as i32,
                    EXPERT_DIM as i32,
                    EXPERT_INTER as i32,
                )?;
                let mut p_ye = self.d_yef32.ptr;
                let mut psc: [*mut c_void; 5] = [
                    &mut p_ye as *mut _ as *mut c_void,
                    &mut p_tok_e as *mut _ as *mut c_void,
                    &mut p_wr_e as *mut _ as *mut c_void,
                    &mut p_yh as *mut _ as *mut c_void,
                    &mut mr_i32 as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_on_stream(&self.kernels.scatter_add_f32, (mr as u32, 1, 1), (256, 1, 1), 0, stream, &mut psc)?;
                }
            } else {
                let mut p_a8 = self.d_a8.ptr;
                let mut p_asc = self.d_asc.ptr;
                let mut ps: [*mut c_void; 6] = [
                    &mut p_cgu as *mut _ as *mut c_void,
                    &mut p_xsc_e as *mut _ as *mut c_void,
                    &mut p_a8 as *mut _ as *mut c_void,
                    &mut p_asc as *mut _ as *mut c_void,
                    &mut mr_i32 as *mut _ as *mut c_void,
                    &mut mp_i32 as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_on_stream(&self.kernels.swiglu7_i8, (mp as u32, 1, 1), (256, 1, 1), 0, stream, &mut ps)?;
                }
                let wd_e = self.d_wd8.ptr + (e * EXPERT_INTER * EXPERT_DIM) as u64;
                self.blas.gemm_i8_opnn(
                    wd_e,
                    self.d_a8.ptr,
                    self.d_cd32.ptr,
                    mp as i32,
                    EXPERT_DIM as i32,
                    EXPERT_INTER as i32,
                )?;
                let mut p_cd = self.d_cd32.ptr;
                let mut p_swa = self.d_sw_all.ptr;
                let mut e_idx = e as i32;
                let mut psc: [*mut c_void; 8] = [
                    &mut p_cd as *mut _ as *mut c_void,
                    &mut p_asc as *mut _ as *mut c_void,
                    &mut p_swa as *mut _ as *mut c_void,
                    &mut e_idx as *mut _ as *mut c_void,
                    &mut p_tok_e as *mut _ as *mut c_void,
                    &mut p_wr_e as *mut _ as *mut c_void,
                    &mut p_yh as *mut _ as *mut c_void,
                    &mut mr_i32 as *mut _ as *mut c_void,
                ];
                unsafe {
                    launch_on_stream(&self.kernels.scatter_add_i32, (mr as u32, 1, 1), (256, 1, 1), 0, stream, &mut psc)?;
                }
            }
        }
        // Release slot for next H2D prefetch
        slot.ev_comp_done.record(stream)?;
        Ok(())
    }
}

pub fn f64_metrics(got: &[f32], ref_v: &[f32]) -> (f64, f64, f64) {
    let (mut dot, mut ng, mut nr, mut diff2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(ref_v.iter()) {
        let (af, bf) = (a as f64, b as f64);
        dot += af * bf;
        ng += af * af;
        nr += bf * bf;
        let d = af - bf;
        diff2 += d * d;
    }
    let alpha = dot / (nr + 1e-30) - 1.0;
    let rel = diff2.sqrt() / (nr.sqrt() + 1e-30);
    let cos = dot / ((ng.sqrt() * nr.sqrt()) + 1e-30);
    (alpha, rel, cos)
}

#[cfg(test)]
mod tests {
    use std::time::Instant;
    use crate::models::magi2::config::NUM_MOE_HEADS;
    use super::*;
    use crate::models::magi2::loader::{dequant_preswizzled_cpu_f32, read_tensor_bytes};
    use crate::models::magi2::manifest::Magi2Manifest;
    use std::fs::File;
    use std::os::unix::fs::FileExt;
    use std::path::Path;

    /// PR-2 Gate (`rc001` Round 5): sample multiple heads across L2, L19, L37 (9 real heads = 2,304 experts!)
    /// Verify router top-6 match, |alpha| < 0.1%, fp32 rel_L2 <= 0.012, i8 rel_L2 <= 0.02, 0 NaN, speed <= 0.85s/L!
    #[test]
    fn magi2_moe_parity() -> Result<()> {
        let dir = Path::new("/mnt/4tbs/models/MAGI-2-preview-W4A4");
        if !dir.is_dir() {
            eprintln!("skip magi2_moe_parity: model dir missing");
            return Ok(());
        }
        let manifest = Magi2Manifest::scan(dir)?;
        let ctx = CudaContext::new(0)?;
        let o2 = crate::models::magi2::loader::moe_layer_offsets(&manifest, 2)?;
        let s_len = 1024usize; // fast CPU oracle size for parity (9 real heads!)
        let mut ws = MoeWorkspace::new(&ctx, &o2, s_len, true)?;

        // Also time realistic full merged cond+uncond head (S=18140, ~108,840 assign!) at the end
        for &layer in &[2usize, 19, 37] {
            let o = crate::models::magi2::loader::moe_layer_offsets(&manifest, layer)?;
            // Load router gate + bias
            let g_qw = read_tensor_bytes(&manifest, &format!("block.layers.{layer}.mlp.moe_mlp.gate.qweight_preswizzled"))?;
            let g_sc = read_tensor_bytes(&manifest, &format!("block.layers.{layer}.mlp.moe_mlp.gate.scales_group256"))?;
            let g_f32 = dequant_preswizzled_cpu_f32(&g_qw, &g_sc, 3072, 256)?;
            let bias_b = read_tensor_bytes(&manifest, &format!("block.layers.{layer}.mlp.moe_mlp.router.expert_bias"))?;
            let bias_f32: Vec<f32> = bias_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();

            for &head in &[0usize, 5, 11] {
                // Deterministic pseudo-random input xh [S, 256]
                let mut xh = vec![0.0f32; s_len * EXPERT_DIM];
                let mut st = (layer as u64 * 131 + head as u64 * 17 + 42).wrapping_mul(0x9e3779b97f4a7c15);
                for v in &mut xh {
                    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                    let u = ((st.wrapping_mul(2685821657736338717) >> 40) as f32) / ((1u64 << 24) as f32);
                    *v = (u - 0.5) * 2.0;
                }
                let d_xh = DevBuf::alloc(xh.len() * 4)?;
                let d_yh = DevBuf::alloc(xh.len() * 4)?;
                d_xh.h2d_async(0, xh.as_ptr() as *const u8, xh.len() * 4, ws.s_comp.0)?;
                let g_h = &g_f32[head * 256 * 256..(head + 1) * 256 * 256];
                let b_h = &bias_f32[head * 256..(head + 1) * 256];
                let d_g = DevBuf::alloc(g_h.len() * 4)?;
                let d_b = DevBuf::alloc(b_h.len() * 4)?;
                d_g.h2d_async(0, g_h.as_ptr() as *const u8, g_h.len() * 4, ws.s_comp.0)?;
                d_b.h2d_async(0, b_h.as_ptr() as *const u8, b_h.len() * 4, ws.s_comp.0)?;

                let (topk_idx, topk_w) = ws.route_head(d_xh.ptr, d_g.ptr, d_b.ptr, s_len)?;
                // Verify GPU router top-6 matches exact CPU oracle on first 64 tokens
                let mut idx_mismatch = 0usize;
                for s in 0..64 {
                    let mut scores = vec![(0.0f32, 0usize, 0.0f32); 256];
                    for e in 0..256 {
                        let mut acc = 0.0f32;
                        for d in 0..256 {
                            acc += xh[s * 256 + d] * g_h[e * 256 + d];
                        }
                        let p = 1.0 / (1.0 + (-acc).exp());
                        scores[e] = (p + b_h[e], e, p);
                    }
                    scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for k in 0..6 {
                        if scores[k].1 as i32 != topk_idx[s * 6 + k] {
                            idx_mismatch += 1;
                        }
                    }
                }
                assert_eq!(idx_mismatch, 0, "L{layer} H{head} router top-6 mismatch: {idx_mismatch}");

                // Read real head weights directly from shards into slot 0
                let read_head = |key: &str, hlen: usize| -> Result<Vec<u8>> {
                    let loc = manifest.get(key)?;
                    let mut buf = vec![0u8; hlen];
                    File::open(&manifest.shards[loc.shard_idx].path)?
                        .read_exact_at(&mut buf, loc.file_offset + (head * hlen) as u64)?;
                    Ok(buf)
                };
                let wg_qw = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_gate.qweight_preswizzled"), o.wg_qw_head)?;
                let wg_sc = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_gate.scales_group256"), o.wg_sc_head)?;
                let wu_qw = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_up.qweight_preswizzled"), o.wu_qw_head)?;
                let wu_sc = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_up.scales_group256"), o.wu_sc_head)?;
                let wd_qw = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_down.qweight_preswizzled"), o.wd_qw_head)?;
                let wd_sc = read_head(&format!("block.layers.{layer}.mlp.moe_mlp.W_down.scales_group256"), o.wd_sc_head)?;

                ws.slots[0].wg_qw.h2d_async(0, wg_qw.as_ptr(), wg_qw.len(), ws.s_h2d.0)?;
                ws.slots[0].wg_sc.h2d_async(0, wg_sc.as_ptr(), wg_sc.len(), ws.s_h2d.0)?;
                ws.slots[0].wu_qw.h2d_async(0, wu_qw.as_ptr(), wu_qw.len(), ws.s_h2d.0)?;
                ws.slots[0].wu_sc.h2d_async(0, wu_sc.as_ptr(), wu_sc.len(), ws.s_h2d.0)?;
                ws.slots[0].wd_qw.h2d_async(0, wd_qw.as_ptr(), wd_qw.len(), ws.s_h2d.0)?;
                ws.slots[0].wd_sc.h2d_async(0, wd_sc.as_ptr(), wd_sc.len(), ws.s_h2d.0)?;
                ws.slots[0].ev_h2d_done.record(ws.s_h2d.0)?;

                let plan = build_routing_plan(&topk_idx, &topk_w, s_len);
                // Run FP32 W_down
                ws.compute_head_slot(0, &plan, d_xh.ptr, d_yh.ptr, s_len, true)?;
                let mut yh_fp32 = vec![0.0f32; xh.len()];
                d_yh.d2h_async(yh_fp32.as_mut_ptr() as *mut u8, 0, yh_fp32.len() * 4, ws.s_comp.0)?;
                ws.s_comp.sync()?;
                // Re-record ev_h2d_done for reusing slot 0 with i8 W_down
                ws.slots[0].ev_h2d_done.record(ws.s_h2d.0)?;
                ws.compute_head_slot(0, &plan, d_xh.ptr, d_yh.ptr, s_len, false)?;
                let mut yh_i8 = vec![0.0f32; xh.len()];
                d_yh.d2h_async(yh_i8.as_mut_ptr() as *mut u8, 0, yh_i8.len() * 4, ws.s_comp.0)?;
                ws.s_comp.sync()?;

                assert!(!yh_fp32.iter().any(|v| v.is_nan() || v.is_infinite()), "NaN in L{layer} H{head} fp32");
                assert!(!yh_i8.iter().any(|v| v.is_nan() || v.is_infinite()), "NaN in L{layer} H{head} i8");

                // Exact CPU FP32 oracle for first 64 tokens (all their active experts)
                let mut ref_out = vec![0.0f32; 64 * EXPERT_DIM];
                let mut cache = std::collections::HashMap::<usize, (Vec<f32>, Vec<f32>, Vec<f32>)>::new();
                let qw_g_e = o.wg_qw_head / 256; let sc_g_e = o.wg_sc_head / 256;
                let qw_d_e = o.wd_qw_head / 256; let sc_d_e = o.wd_sc_head / 256;
                for s in 0..64 {
                    for k in 0..TOP_K {
                        let e = topk_idx[s * TOP_K + k] as usize;
                        let w = topk_w[s * TOP_K + k];
                        let (wg, wu, wd) = cache.entry(e).or_insert_with(|| {
                            (
                                dequant_preswizzled_cpu_f32(&wg_qw[e*qw_g_e..(e+1)*qw_g_e], &wg_sc[e*sc_g_e..(e+1)*sc_g_e], 256, 1280).unwrap(),
                                dequant_preswizzled_cpu_f32(&wu_qw[e*qw_g_e..(e+1)*qw_g_e], &wu_sc[e*sc_g_e..(e+1)*sc_g_e], 256, 1280).unwrap(),
                                dequant_preswizzled_cpu_f32(&wd_qw[e*qw_d_e..(e+1)*qw_d_e], &wd_sc[e*sc_d_e..(e+1)*sc_d_e], 1280, 256).unwrap(),
                            )
                        });
                        let xs = &xh[s * 256..(s + 1) * 256];
                        let mut a = [0.0f32; 1280];
                        for j in 0..1280 {
                            let (mut gv, mut uv) = (0.0f32, 0.0f32);
                            for d in 0..256 {
                                let xv = xs[d];
                                gv += xv * wg[d * 1280 + j];
                                uv += xv * wu[d * 1280 + j];
                            }
                            let gc = gv.min(7.0);
                            let uc = uv.clamp(-7.0, 7.0);
                            a[j] = (gc / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0);
                        }
                        for d in 0..256 {
                            let mut acc = 0.0f32;
                            for j in 0..1280 { acc += a[j] * wd[j * 256 + d]; }
                            ref_out[s * 256 + d] += acc * w;
                        }
                    }
                }
                let (af, rf, cf) = f64_metrics(&yh_fp32[..64 * 256], &ref_out);
                let (ai, ri, ci) = f64_metrics(&yh_i8[..64 * 256], &ref_out);
                println!(
                    "[magi2_moe_parity] L{layer:02} H{head:02} | fp32: alpha={:+.4}% rel={rf:.5} cos={cf:.7} | i8: alpha={:+.4}% rel={ri:.5} cos={ci:.7}",
                    af * 100.0, ai * 100.0
                );
                assert!(af.abs() < 0.001, "L{layer} H{head} fp32 |alpha|={af} >= 0.001");
                assert!(rf <= 0.012, "L{layer} H{head} fp32 rel={rf} > 0.012");
                assert!(ai.abs() < 0.001, "L{layer} H{head} i8 |alpha|={ai} >= 0.001");
                assert!(ri <= 0.020, "L{layer} H{head} i8 rel={ri} > 0.020");
            }
        }

        // Speed benchmark at real merged cond+uncond S=18140 (uniform ~425 tok/exp)
        drop(ws);
        let s_real = 18140usize;
        let mut ws_b = MoeWorkspace::new(&ctx, &o2, s_real, true)?;
        let idx_b: Vec<i32> = (0..s_real * TOP_K).map(|i| (i % 256) as i32).collect();
        let w_b = vec![1.0f32 / 6.0; s_real * TOP_K];
        let plan_b = build_routing_plan(&idx_b, &w_b, s_real);
        let d_xh = DevBuf::alloc(s_real * 256 * 4)?;
        let d_yh = DevBuf::alloc(s_real * 256 * 4)?;
        for use_fp32 in [true, false] {
            ws_b.slots[0].ev_h2d_done.record(ws_b.s_h2d.0)?;
            ws_b.compute_head_slot(0, &plan_b, d_xh.ptr, d_yh.ptr, s_real, use_fp32)?;
            ws_b.s_comp.sync()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                ws_b.slots[0].ev_h2d_done.record(ws_b.s_h2d.0)?;
                ws_b.compute_head_slot(0, &plan_b, d_xh.ptr, d_yh.ptr, s_real, use_fp32)?;
            }
            ws_b.s_comp.sync()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let s_layer = ms * NUM_MOE_HEADS as f64 / 1000.0;
            println!(
                "[magi2_moe_parity] SPEED S={s_real} OP_N,OP_N wdown={}: {ms:.2} ms/head | {s_layer:.3} s/layer | {:.2} s/step (36L)",
                if use_fp32 { "fp32" } else { "i8" },
                s_layer * 36.0
            );
            assert!(s_layer <= 0.85, "MoE s/layer {s_layer:.3} > 0.85s gate!");
        }
        Ok(())
    }
}
