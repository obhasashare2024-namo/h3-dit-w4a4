
#[cfg(feature = "flash-attn")]
extern "C" {
    pub fn run_mha(
        q_ptr: *const core::ffi::c_void,
        k_ptr: *const core::ffi::c_void,
        v_ptr: *const core::ffi::c_void,
        o_ptr: *const core::ffi::c_void,
        softmax_lse_ptr: *const core::ffi::c_void,
        alibi_slopes_ptr: *const core::ffi::c_void,
        cu_seqlens_q_ptr: *const i32,
        cu_seqlens_k_ptr: *const i32,
        q_batch_stride: u32,
        k_batch_stride: u32,
        v_batch_stride: u32,
        o_batch_stride: u32,
        alibi_slopes_batch_stride: u32,
        q_row_stride: u32,
        k_row_stride: u32,
        v_row_stride: u32,
        o_row_stride: u32,
        q_head_stride: u32,
        k_head_stride: u32,
        v_head_stride: u32,
        o_head_stride: u32,
        b: u32,
        h: u32,
        h_k: u32,
        d: u32,
        d_rounded: u32,
        softmax_scale: f32,
        seqlen_q: u32,
        seqlen_k: u32,
        seqlen_q_rounded: u32,
        seqlen_k_rounded: u32,
        total_q: u32,
        is_bf16: core::ffi::c_int,
        is_causal: core::ffi::c_int,
        unpadded_lse: core::ffi::c_int,
        window_size_left: core::ffi::c_int,
        window_size_right: core::ffi::c_int,
        softcap: f32,
        block_table_ptr: *const i32,
        block_table_batch_stride: u32,
        page_block_size: core::ffi::c_int,
        mm_prefix_ranges_ptr: *const i32,
        mm_prefix_range_batch_stride: u32,
        max_mm_prefix_ranges: core::ffi::c_int,
        stream_ptr: *mut core::ffi::c_void,
    );
}

#[cfg(feature = "flash-attn")]
fn round_multiple(x: usize, m: usize) -> usize {
    ((x + m - 1) / m) * m
}

#[cfg(feature = "flash-attn")]
struct FlashAttnWithLseOp {
    softmax_scale: f32,
    window_size_left: Option<usize>,
    window_size_right: Option<usize>,
    lse_tensor: Tensor,
}

#[cfg(feature = "flash-attn")]
use candle_core::backend::BackendStorage;

#[cfg(feature = "flash-attn")]
impl FlashAttnWithLseOp {
    fn cuda_fwd_t<
        T: candle_core::cuda_backend::CudaDType + candle_core::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        &self,
        q: &candle_core::CudaStorage,
        q_l: &candle_core::Layout,
        k: &candle_core::CudaStorage,
        k_l: &candle_core::Layout,
        v: &candle_core::CudaStorage,
        v_l: &candle_core::Layout,
        is_bf16: bool,
    ) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let dev = q.device();
        let (b_sz, seqlen_q, num_heads, head_size) = q_l.shape().dims4()?;
        let (_, seqlen_k, num_heads_k, _) = k_l.shape().dims4()?;
        let head_size_rounded = round_multiple(head_size, 32);
        let seqlen_q_rounded = round_multiple(seqlen_q, 128);
        let seqlen_k_rounded = round_multiple(seqlen_k, 128);

        let out_shape = candle_core::Shape::from((b_sz, seqlen_q, num_heads, head_size));
        let mut dst = unsafe { dev.alloc::<T>(out_shape.elem_count())? };

        let q_stride = q_l.stride();
        let k_stride = k_l.stride();
        let v_stride = v_l.stride();
        let o_stride = [seqlen_q * num_heads * head_size, num_heads * head_size, head_size, 1];

        let w_left = self.window_size_left.map(|v| v as i32).unwrap_or(-1);
        let w_right = self.window_size_right.map(|v| v as i32).unwrap_or(-1);

        let stream = dev.cuda_stream();
        let q_slice = q.as_cuda_slice::<T>()?.slice(q_l.start_offset()..);
        let k_slice = k.as_cuda_slice::<T>()?.slice(k_l.start_offset()..);
        let v_slice = v.as_cuda_slice::<T>()?.slice(v_l.start_offset()..);

        let (lse_storage, lse_layout) = self.lse_tensor.storage_and_layout();
        let lse_cuda = match &*lse_storage {
            candle_core::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => candle_core::bail!("lse must be cuda"),
        };
        let lse_slice = lse_cuda.slice(lse_layout.start_offset()..);

        unsafe {
            let (q_ptr, _gq) = q_slice.device_ptr(&stream);
            let (k_ptr, _gk) = k_slice.device_ptr(&stream);
            let (v_ptr, _gv) = v_slice.device_ptr(&stream);
            let (dst_ptr, _gd) = dst.device_ptr_mut(&stream);
            let (lse_ptr, _gl) = lse_slice.device_ptr(&stream);

            run_mha(
                q_ptr as *const core::ffi::c_void,
                k_ptr as *const core::ffi::c_void,
                v_ptr as *const core::ffi::c_void,
                dst_ptr as *const core::ffi::c_void,
                lse_ptr as *const core::ffi::c_void,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                q_stride[0] as u32,
                k_stride[0] as u32,
                v_stride[0] as u32,
                o_stride[0] as u32,
                0,
                q_stride[1] as u32,
                k_stride[1] as u32,
                v_stride[1] as u32,
                o_stride[1] as u32,
                q_stride[2] as u32,
                k_stride[2] as u32,
                v_stride[2] as u32,
                o_stride[2] as u32,
                b_sz as u32,
                num_heads as u32,
                num_heads_k as u32,
                head_size as u32,
                head_size_rounded as u32,
                self.softmax_scale,
                seqlen_q as u32,
                seqlen_k as u32,
                seqlen_q_rounded as u32,
                seqlen_k_rounded as u32,
                (b_sz * seqlen_q) as u32,
                if is_bf16 { 1 } else { 0 },
                0, // is_causal
                0, // unpadded_lse
                w_left,
                w_right,
                0.0, // softcap
                std::ptr::null(),
                0,
                -1,
                std::ptr::null(),
                0,
                0,
                stream.cu_stream() as *mut core::ffi::c_void,
            );
        }

        let dst = candle_core::CudaStorage::wrap_cuda_slice(dst, dev.clone());
        Ok((dst, out_shape))
    }
}

#[cfg(feature = "flash-attn")]
impl candle_core::CustomOp3 for FlashAttnWithLseOp {
    fn name(&self) -> &'static str { "flash-attn-lse" }
    fn cpu_fwd(&self, _: &candle_core::CpuStorage, _: &candle_core::Layout, _: &candle_core::CpuStorage, _: &candle_core::Layout, _: &candle_core::CpuStorage, _: &candle_core::Layout) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("cpu not supported")
    }
    fn cuda_fwd(&self, q: &candle_core::CudaStorage, q_l: &candle_core::Layout, k: &candle_core::CudaStorage, k_l: &candle_core::Layout, v: &candle_core::CudaStorage, v_l: &candle_core::Layout) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        match q.dtype() {
            candle_core::DType::F16 => self.cuda_fwd_t::<half::f16>(q, q_l, k, k_l, v, v_l, false),
            candle_core::DType::BF16 => self.cuda_fwd_t::<half::bf16>(q, q_l, k, k_l, v, v_l, true),
            dt => candle_core::bail!("flash-attn-lse is only supported for f16/bf16 ({dt:?})"),
        }
    }
}

#[cfg(feature = "flash-attn")]
pub fn flash_attn_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    w_left: Option<usize>,
    w_right: Option<usize>,
) -> Result<(Tensor, Tensor)> {
    let (b, sq, h, _) = q.dims4()?;
    let lse = Tensor::zeros((b, h, sq), DType::F32, q.device())?;
    let op = FlashAttnWithLseOp {
        softmax_scale: scale,
        window_size_left: w_left,
        window_size_right: w_right,
        lse_tensor: lse.clone(),
    };
    let out = q.apply_op3(k, v, op)?;
    Ok((out, lse))
}

#[cfg(feature = "flash-attn")]
pub fn attention_def107(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    p_global: usize,
    window: usize,
) -> Result<Tensor> {
    let s = q.dim(1)?;
    if s <= p_global {
        return Ok(candle_flash_attn::flash_attn(q, k, v, scale, false)?);
    }

    // 1. Anchor Q attends to ALL K, V densely
    let q_anchor = q.narrow(1, 0, p_global)?.contiguous()?;
    let out_anchor = candle_flash_attn::flash_attn(&q_anchor, k, v, scale, false)?;

    // 2. Video Q attends to Global Anchor (Pass 1) + Local Window (Pass 2)
    let q_video = q.narrow(1, p_global, s - p_global)?.contiguous()?;
    let k_anchor = k.narrow(1, 0, p_global)?.contiguous()?;
    let v_anchor = v.narrow(1, 0, p_global)?.contiguous()?;

    let k_video = k.narrow(1, p_global, s - p_global)?.contiguous()?;
    let v_video = v.narrow(1, p_global, s - p_global)?.contiguous()?;

    // Pass 1: Global Anchor Cross-Attention
    let (out_g, lse_g) = flash_attn_lse(&q_video, &k_anchor, &v_anchor, scale, None, None)?;

    // Pass 2: Local Window Self-Attention
    let (out_w, lse_w) = flash_attn_lse(&q_video, &k_video, &v_video, scale, Some(window), Some(window))?;

    // Online softmax fusion in FP32/F16
    let lse_g = lse_g.transpose(1, 2)?.unsqueeze(3)?;
    let lse_w = lse_w.transpose(1, 2)?.unsqueeze(3)?;

    let m = lse_g.maximum(&lse_w)?;
    let w_g = (&lse_g - &m)?.exp()?.to_dtype(q.dtype())?;
    let w_w = (&lse_w - &m)?.exp()?.to_dtype(q.dtype())?;
    let w_sum = (&w_g + &w_w)?;

    let num_g = out_g.broadcast_mul(&w_g)?;
    let num_w = out_w.broadcast_mul(&w_w)?;
    let num = (&num_g + &num_w)?;
    let out_video = num.broadcast_div(&w_sum)?;

    Ok(Tensor::cat(&[&out_anchor, &out_video], 1)?)
}

/// Shared tensor ops: norms, attention, activations.

use anyhow::Result;
use candle_core::{DType, Tensor, D};

/// RMSNorm over the last dim, weight cast to the input dtype (fused candle kernel).
pub fn rms_norm(x: &Tensor, w: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    let x = x.contiguous()?;
    let dim = x.dim(D::Minus1)?;
    let w = match w {
        Some(w) => w.to_dtype(x.dtype())?,
        None => Tensor::ones(dim, x.dtype(), x.device())?,
    };
    Ok(candle_nn::ops::rms_norm(&x, &w, eps)?)
}

/// LayerNorm over the last dim (computed in f32, returned in the input dtype).
pub fn layer_norm(x: &Tensor, w: Option<&Tensor>, b: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    let dt = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let xc = x.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let mut y = xc.broadcast_div(&(var + eps as f64)?.sqrt()?)?;
    if let Some(w) = w {
        y = y.broadcast_mul(&w.to_dtype(DType::F32)?)?;
    }
    if let Some(b) = b {
        y = y.broadcast_add(&b.to_dtype(DType::F32)?)?;
    }
    Ok(y.to_dtype(dt)?)
}

pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::silu(x)?)
}

/// `silu(first half) * second half` of the last dim.
pub fn swiglu(x: &Tensor) -> Result<Tensor> {
    let n = x.dim(D::Minus1)? / 2;
    let a = x.narrow(D::Minus1, 0, n)?;
    let b = x.narrow(D::Minus1, n, n)?;
    Ok((candle_nn::ops::silu(&a.contiguous()?)? * b)?)
}

pub fn gelu_tanh(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu()?)
}

pub fn gelu_erf(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu_erf()?)
}

/// Scaled dot-product attention on `[B, S, H, D]` tensors (k/v may have fewer heads: GQA).
/// Returns `[B, S, H, D]`.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool) -> Result<Tensor> {
    attention_with_anchor(q, k, v, causal, None)
}

pub fn attention_with_anchor(q: &Tensor, k: &Tensor, v: &Tensor, causal: bool, default_anchor: Option<usize>) -> Result<Tensor> {
    #[cfg(feature = "mlx")]
    if q.device().is_metal() { return crate::apple::attention(q, k, v, causal); }
    let d = q.dim(D::Minus1)?;
    let scale = 1.0 / (d as f32).sqrt();

    if let Ok(def107_val) = std::env::var("H3_DEF107_ANCHOR") {
        let fallback_anchor = default_anchor.unwrap_or(6801);
        let (p_global, window) = if let Some((p_str, w_str)) = def107_val.split_once(',') {
            let p = if p_str.trim().eq_ignore_ascii_case("auto") {
                fallback_anchor
            } else {
                p_str.trim().parse::<usize>().unwrap_or(fallback_anchor)
            };
            (p, w_str.trim().parse::<usize>().unwrap_or(8192))
        } else {
            (fallback_anchor, def107_val.trim().parse::<usize>().unwrap_or(8192))
        };
        #[cfg(feature = "flash-attn")]
        if crate::kernels::supports_flash_attn(q.device()) && matches!(q.dtype(), DType::F16 | DType::BF16) && d <= 256 {
            let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
            return attention_def107(&q, &k, &v, scale, p_global, window);
        }
        return attention_def107_fallback(q, k, v, scale, causal, p_global, window);
    }

    #[cfg(feature = "flash-attn")]
    {
        if crate::kernels::supports_flash_attn(q.device()) && matches!(q.dtype(), DType::F16 | DType::BF16) && d <= 256 {
            let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
            if let Ok(w_str) = std::env::var("H3_ATTN_WINDOW") {
                let allow_unsafe = std::env::var("H3_ALLOW_UNSAFE_WINDOW").map(|v| v == "1").unwrap_or(false);
                if !allow_unsafe {
                    anyhow::bail!(
                        "RC001 VETO: Unanchored window attention (H3_ATTN_WINDOW={}) zeroes out text prompt and Frame-0 anchor!                          To run accelerated attention, use DEF-107 Dual-Loop Global Anchor Attention (H3_DEF107_ANCHOR=6801,8192),                          or use Full Dense mode (default), or set H3_ALLOW_UNSAFE_WINDOW=1 to explicitly bypass.",
                        w_str
                    );
                }
                if let Ok(w) = w_str.parse::<usize>() {
                    if w > 0 && q.dim(1)? > w {
                        return Ok(candle_flash_attn::flash_attn_windowed(&q, &k, &v, scale, Some(w), Some(w))?);
                    }
                }
            }
            return Ok(candle_flash_attn::flash_attn(&q, &k, &v, scale, causal)?);
        }
    }

    if let Ok(w_str) = std::env::var("H3_ATTN_WINDOW") {
        let allow_unsafe = std::env::var("H3_ALLOW_UNSAFE_WINDOW").map(|v| v == "1").unwrap_or(false);
        if !allow_unsafe {
            anyhow::bail!(
                "RC001 VETO: Unanchored window attention (H3_ATTN_WINDOW={}) zeroes out text prompt and Frame-0 anchor!",
                w_str
            );
        }
        if let Ok(w) = w_str.parse::<usize>() {
            if w > 0 && q.dim(1)? > w {
                let (out_f32, _) = attention_2d_online_lse(q, k, v, scale, causal, Some(w), 0, 0, q.dim(1)?, k.dim(1)?)?;
                return Ok(out_f32.to_dtype(q.dtype())?);
            }
        }
    }

    let out = attention_fallback(q, k, v, scale, causal)?;
    crate::p3_shadow::p3_shadow_hook(q, k, v);
    Ok(out)
}

fn expand_kv_f32(t: &Tensor, rep: usize) -> Result<Tensor> {
    let t = t.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?; // [B, Hk, S, D]
    if rep == 1 {
        return Ok(t);
    }
    let (b, hk, s, d) = t.dims4()?;
    Ok(t.unsqueeze(2)?.expand((b, hk, rep, s, d))?.reshape((b, hk * rep, s, d))?)
}

/// 2D Q/KV tiled online softmax in F32 returning `(out_f32 [B, S, H, D], lse_f32 [B, H, S, 1])`.
/// Bounds temporary score matrix memory strictly within ~24 MB even for N >= 121k tokens.
fn attention_2d_online_lse(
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
    let (b, sq, h, d) = q.dims4()?;
    let hk = k.dim(2)?;
    let sk = k.dim(1)?;
    let rep = h / hk;
    let dev = q.device();

    if sq == 0 || sk == 0 {
        let out = Tensor::zeros((b, sq, h, d), DType::F32, dev)?;
        let lse = Tensor::full(f32::NEG_INFINITY, (b, h, sq, 1), dev)?;
        return Ok((out, lse));
    }

    let bq_env = std::env::var("H3_ATTN_BQ").ok().and_then(|v| v.parse::<usize>().ok());
    let bk_env = std::env::var("H3_ATTN_BK").ok().and_then(|v| v.parse::<usize>().ok());
    let bq = bq_env.unwrap_or_else(|| if dev.is_cuda() { 512usize } else { 256usize }).min(sq);
    let bk = bk_env.unwrap_or(1024usize).min(1024usize).min(sk);

    let dp4a_mode = std::env::var("H3_ATTN_DP4A").unwrap_or_else(|_| "auto".to_string());
    let mode_tr = dp4a_mode.trim();
    if !matches!(mode_tr, "0" | "false" | "off")
        && d % 4 == 0
        && crate::kernels::dp4a_attn_supported(dev)
    {
        if (mode_tr.is_empty() || mode_tr == "flash" || mode_tr == "1" || mode_tr == "auto") && d == 128 {
            return Ok(crate::kernels::flash_attn_dp4a_d128_lse(
                q, k, v, scale, causal, window, q_global_offset, k_global_offset, full_sq, full_sk,
            )?);
        }
        let quant_pv = mode_tr == "2";
        return Ok(crate::kernels::attention_2d_online_dp4a_lse(
            q, k, v, scale, causal, window, q_global_offset, k_global_offset, full_sq, full_sk,
            bq, bk, quant_pv,
        )?);
    }
    let causal_shift = full_sk as isize - full_sq as isize;

    let want_fused_softmax = match std::env::var("H3_FUSED_SOFTMAX") {
        Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => true,
    };
    static LOG_PATH_ONCE: std::sync::Once = std::sync::Once::new();
    static FUSED_SOFTMAX_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if dev.is_cuda() {
        LOG_PATH_ONCE.call_once(|| {
            println!("[ops] F32 CUDA online_softmax_update_f32 enabled={} (override via H3_FUSED_SOFTMAX=0|false|off)", want_fused_softmax);
        });
    }

    // Pre-slice Q chunks once so we drop full qt immediately and never re-copy Q/K/V inside nested loops.
    struct QState {
        q0: usize,
        nq: usize,
        qc: Tensor,
        m: Tensor,
        l: Tensor,
        acc: Tensor,
        floor: Tensor,
    }
    let mut q_states = {
        let qt = q.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?; // [B, H, Sq, D]
        let mut qs = Vec::with_capacity(sq.div_ceil(bq));
        for q0 in (0..sq).step_by(bq) {
            let nq = bq.min(sq - q0);
            let qc = qt.narrow(2, q0, nq)?.contiguous()?;
            qs.push(QState {
                q0,
                nq,
                qc,
                m: Tensor::full(f32::NEG_INFINITY, (b, h, nq, 1), dev)?,
                l: Tensor::zeros((b, h, nq, 1), DType::F32, dev)?,
                acc: Tensor::zeros((b, h, nq, d), DType::F32, dev)?,
                floor: Tensor::full(-1e30f32, (b, h, nq, 1), dev)?,
            });
        }
        qs
    }; // qt dropped here

    let kt = expand_kv_f32(k, rep)?; // [B, H, Sk, D]
    let vt = expand_kv_f32(v, rep)?; // [B, H, Sk, D]

    for k0 in (0..sk).step_by(bk) {
        let nk = bk.min(sk - k0);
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

        let kct = kt.narrow(2, k0, nk)?.t()?.contiguous()?; // [B, H, D, nk] pre-transposed once
        let vc = vt.narrow(2, k0, nk)?.contiguous()?;       // [B, H, nk, D] copied once

        for qs in &mut q_states {
            let q_g_lo = q_global_offset + qs.q0;
            let q_g_hi = q_g_lo + qs.nq - 1;
            if causal && (k_g_lo as isize) > (q_g_hi as isize) + causal_shift {
                continue;
            }
            if let Some(w) = window {
                if k_g_hi + w < q_g_lo || k_g_lo > q_g_hi + w {
                    continue;
                }
            }

            let mut fused_ok = false;
            if dev.is_cuda() && want_fused_softmax && nk <= 1024 && !FUSED_SOFTMAX_FAILED.load(std::sync::atomic::Ordering::Relaxed) {
                let s_tile = qs.qc.matmul(&kct)?; // [B, H, nq, nk]
                match crate::kernels::online_softmax_update_f32(
                    &s_tile, &qs.m, &qs.l, &qs.acc, scale, q_g_lo, k_g_lo, causal, causal_shift, window,
                ) {
                    Ok(()) => {
                        crate::kernels::sgemm_strided_batched_add_f32(&s_tile, &vc, &qs.acc)?;
                        fused_ok = true;
                    }
                    Err(e) => {
                        if !FUSED_SOFTMAX_FAILED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            eprintln!("[WARN] online_softmax_update_f32 failed ({e}); auto-falling back to baseline 2D path");
                        }
                    }
                }
            }
            if !fused_ok {
                let mut s_tile = (qs.qc.matmul(&kct)? * scale as f64)?; // [B, H, nq, nk]
                let nq = qs.nq;

                let need_causal_mask = causal && (k_g_hi as isize) > (q_g_lo as isize) + causal_shift;
                let need_win_mask = window.is_some_and(|w| k_g_lo + w < q_g_hi || k_g_hi > q_g_lo + w);
                if need_causal_mask || need_win_mask {
                    if dev.is_cuda() {
                        crate::kernels::apply_score_mask_inplace(&s_tile, q_g_lo, k_g_lo, causal, causal_shift, window)?;
                    } else {
                        let mut mask_vec = vec![0.0f32; nq * nk];
                        for i in 0..nq {
                            let qi = q_g_lo + i;
                            for j in 0..nk {
                                let kj = k_g_lo + j;
                                let mut masked = false;
                                if causal && (kj as isize) > (qi as isize) + causal_shift {
                                    masked = true;
                                }
                                if let Some(w) = window {
                                    if kj + w < qi || kj > qi + w {
                                        masked = true;
                                    }
                                }
                                if masked {
                                    mask_vec[i * nk + j] = f32::NEG_INFINITY;
                                }
                            }
                        }
                        let mask_t = Tensor::from_vec(mask_vec, (1, 1, nq, nk), dev)?;
                        s_tile = s_tile.broadcast_add(&mask_t)?;
                    }
                }

                let row_max = s_tile.max_keepdim(D::Minus1)?;
                let m_new = qs.m.maximum(&row_max)?;
                let m_eff = m_new.maximum(&qs.floor)?;

                let p = s_tile.broadcast_sub(&m_eff)?.exp()?;
                let alpha = qs.m.broadcast_sub(&m_eff)?.exp()?;
                qs.l = (qs.l.broadcast_mul(&alpha)? + p.sum_keepdim(D::Minus1)?)?;
                qs.acc = (qs.acc.broadcast_mul(&alpha)? + p.matmul(&vc)?)?;
                qs.m = m_new;
            }
        }
    }

    let mut out_chunks = Vec::with_capacity(q_states.len());
    let mut lse_chunks = Vec::with_capacity(q_states.len());
    for qs in q_states {
        let eps = Tensor::full(1e-38f32, (b, h, qs.nq, 1), dev)?;
        let l_safe = qs.l.maximum(&eps)?;
        let out_q = qs.acc.broadcast_div(&l_safe)?;
        let lse_q = (qs.m + l_safe.log()?)?;
        out_chunks.push(out_q);
        lse_chunks.push(lse_q);
    }

    let o = if out_chunks.len() == 1 {
        out_chunks.pop().unwrap()
    } else {
        Tensor::cat(&out_chunks, 2)?
    };
    let lse = if lse_chunks.len() == 1 {
        lse_chunks.pop().unwrap()
    } else {
        Tensor::cat(&lse_chunks, 2)?
    };
    Ok((o.transpose(1, 2)?.contiguous()?, lse))
}

/// 2D chunked online softmax attention in F32 (no flash kernel).
pub fn attention_fallback(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool) -> Result<Tensor> {
    let (b, sq, h, d) = q.dims4()?;
    let (_bk, sk, hk, _dk) = k.dims4()?;
    if !causal && d <= 64 && sq > 0 && sk > 0 && (sq <= 128 || sk <= 128) && q.device().is_cuda() && h % hk == 0 {
        let rep = h / hk;
        let qt = q.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
        let kt = expand_kv_f32(k, rep)?.transpose(2, 3)?.contiguous()?;
        let vt = expand_kv_f32(v, rep)?;
        let scores = (qt.matmul(&kt)? * (scale as f64))?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out_f32 = probs.matmul(&vt)?.transpose(1, 2)?.contiguous()?;
        return Ok(out_f32.to_dtype(q.dtype())?);
    }
    let (out_f32, _) = attention_2d_online_lse(q, k, v, scale, causal, None, 0, 0, sq, sk)?;
    Ok(out_f32.to_dtype(q.dtype())?)
}

/// Pure-F32 equivalent of DEF-107 Dual-Loop Global Anchor Attention (2D online softmax + LSE merge).
pub fn attention_def107_fallback(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    causal: bool,
    p_global: usize,
    window: usize,
) -> Result<Tensor> {
    let sq = q.dim(1)?;
    let sk = k.dim(1)?;
    let p_q = p_global.min(sq);
    let p_k = p_global.min(sk);

    if sq <= p_q || sk <= p_k {
        return attention_fallback(q, k, v, scale, causal);
    }

    // 1. Anchor queries attend densely to all K, V
    let q_anchor = q.narrow(1, 0, p_q)?.contiguous()?;
    let (out_anchor, _) = attention_2d_online_lse(&q_anchor, k, v, scale, causal, None, 0, 0, sq, sk)?;

    // 2. Video queries attend to disjoint anchor K,V (Pass 1) and local-window video K,V (Pass 2)
    let sv = sq - p_q;
    let q_video = q.narrow(1, p_q, sv)?.contiguous()?;
    let k_anchor = k.narrow(1, 0, p_k)?.contiguous()?;
    let v_anchor = v.narrow(1, 0, p_k)?.contiguous()?;
    let k_video = k.narrow(1, p_k, sk - p_k)?.contiguous()?;
    let v_video = v.narrow(1, p_k, sk - p_k)?.contiguous()?;

    let (out_g, lse_g) = attention_2d_online_lse(&q_video, &k_anchor, &v_anchor, scale, causal, None, p_q, 0, sq, sk)?;
    let (out_w, lse_w) = attention_2d_online_lse(&q_video, &k_video, &v_video, scale, causal, Some(window), p_q, p_k, sq, sk)?;

    // Online LSE merge in F32: [B, H, sv, 1] -> [B, sv, H, 1]
    let lse_g_t = lse_g.transpose(1, 2)?;
    let lse_w_t = lse_w.transpose(1, 2)?;
    let dev = q.device();
    let floor = Tensor::full(-1e30f32, lse_g_t.shape(), dev)?;
    let eps = Tensor::full(1e-38f32, lse_g_t.shape(), dev)?;

    let m_raw = lse_g_t.maximum(&lse_w_t)?;
    let m_eff = m_raw.maximum(&floor)?;
    let wg = (lse_g_t - &m_eff)?.exp()?;
    let ww = (lse_w_t - &m_eff)?.exp()?;
    let wsum = (&wg + &ww)?.maximum(&eps)?;
    let out_video = (out_g.broadcast_mul(&wg)? + out_w.broadcast_mul(&ww)?)?.broadcast_div(&wsum)?;

    Ok(Tensor::cat(&[&out_anchor, &out_video], 1)?.to_dtype(q.dtype())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn naive_attention_f64(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool, window: Option<usize>) -> Result<Tensor> {
        let (b, sq, h, d) = q.dims4()?;
        let hk = k.dim(2)?;
        let sk = k.dim(1)?;
        let rep = h / hk;
        let qv = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let kv = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vv = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0.0f32; b * sq * h * d];
        let causal_shift = sk as isize - sq as isize;
        let scale64 = scale as f64;
        for bi in 0..b {
            for hi in 0..h {
                let hki = hi / rep;
                for i in 0..sq {
                    let mut scores = vec![f64::NEG_INFINITY; sk];
                    let mut mmax = f64::NEG_INFINITY;
                    for j in 0..sk {
                        if causal && (j as isize) > (i as isize) + causal_shift {
                            continue;
                        }
                        if let Some(w) = window {
                            if j + w < i || j > i + w {
                                continue;
                            }
                        }
                        let mut dot = 0.0f64;
                        for di in 0..d {
                            dot += (qv[((bi * sq + i) * h + hi) * d + di] as f64)
                                * (kv[((bi * sk + j) * hk + hki) * d + di] as f64);
                        }
                        let sc = dot * scale64;
                        scores[j] = sc;
                        if sc > mmax { mmax = sc; }
                    }
                    if mmax == f64::NEG_INFINITY { continue; }
                    let mut sum = 0.0f64;
                    for j in 0..sk {
                        if scores[j] > f64::NEG_INFINITY {
                            scores[j] = (scores[j] - mmax).exp();
                            sum += scores[j];
                        } else {
                            scores[j] = 0.0;
                        }
                    }
                    for di in 0..d {
                        let mut acc = 0.0f64;
                        for j in 0..sk {
                            acc += (scores[j] / sum) * (vv[((bi * sk + j) * hk + hki) * d + di] as f64);
                        }
                        out[((bi * sq + i) * h + hi) * d + di] = acc as f32;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(out, (b, sq, h, d), q.device())?)
    }

    fn naive_def107_f64(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, causal: bool, p_global: usize, window: usize) -> Result<Tensor> {
        let (b, sq, h, d) = q.dims4()?;
        let hk = k.dim(2)?;
        let sk = k.dim(1)?;
        let rep = h / hk;
        let p_q = p_global.min(sq);
        let p_k = p_global.min(sk);
        if sq <= p_q || sk <= p_k {
            return naive_attention_f64(q, k, v, scale, causal, None);
        }
        let qv = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let kv = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let vv = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0.0f32; b * sq * h * d];
        let causal_shift = sk as isize - sq as isize;
        let scale64 = scale as f64;
        for bi in 0..b {
            for hi in 0..h {
                let hki = hi / rep;
                for i in 0..sq {
                    let mut scores = vec![f64::NEG_INFINITY; sk];
                    let mut mmax = f64::NEG_INFINITY;
                    for j in 0..sk {
                        if causal && (j as isize) > (i as isize) + causal_shift {
                            continue;
                        }
                        if i >= p_q && j >= p_k && (j + window < i || j > i + window) {
                            continue;
                        }
                        let mut dot = 0.0f64;
                        for di in 0..d {
                            dot += (qv[((bi * sq + i) * h + hi) * d + di] as f64)
                                * (kv[((bi * sk + j) * hk + hki) * d + di] as f64);
                        }
                        let sc = dot * scale64;
                        scores[j] = sc;
                        if sc > mmax { mmax = sc; }
                    }
                    if mmax == f64::NEG_INFINITY { continue; }
                    let mut sum = 0.0f64;
                    for j in 0..sk {
                        if scores[j] > f64::NEG_INFINITY {
                            scores[j] = (scores[j] - mmax).exp();
                            sum += scores[j];
                        } else {
                            scores[j] = 0.0;
                        }
                    }
                    for di in 0..d {
                        let mut acc = 0.0f64;
                        for j in 0..sk {
                            acc += (scores[j] / sum) * (vv[((bi * sk + j) * hk + hki) * d + di] as f64);
                        }
                        out[((bi * sq + i) * h + hi) * d + di] = acc as f32;
                    }
                }
            }
        }
        Ok(Tensor::from_vec(out, (b, sq, h, d), q.device())?)
    }

    fn err_stats(a: &Tensor, b: &Tensor) -> Result<(f32, f64)> {
        let av = a.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.flatten_all()?.to_vec1::<f32>()?;
        let mut mx = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in av.iter().zip(bv.iter()) {
            assert!(!x.is_nan() && !x.is_infinite(), "NaN/Inf in output: {x}");
            mx = mx.max((x - y).abs());
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = if na == 0.0 && nb == 0.0 {
            1.0
        } else if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        };
        Ok((mx, cos))
    }

    fn test_devices() -> Vec<(&'static str, Device)> {
        let mut devs = vec![("cpu", Device::Cpu)];
        #[cfg(feature = "cuda")]
        if let Ok(c) = Device::new_cuda(0) {
            devs.push(("cuda0", c));
        }
        devs
    }

    #[test]
    fn test_g5_2d_online_softmax_parity() -> Result<()> {
        #[cfg(feature = "cuda")]
        let _guard = CUDA_ENV_LOCK.lock().unwrap();
        let prev_dp4a = std::env::var("H3_ATTN_DP4A").ok();
        std::env::set_var("H3_ATTN_DP4A", "0");
        let scale = 1.0 / (16.0f32).sqrt();
        for (tag, dev) in test_devices() {
            for &(sq, sk, causal) in &[(300usize, 1100usize, false), (270, 270, true), (128, 300, true), (320, 200, true)] {
                let q = Tensor::randn(0.0f32, 1.0, (1, sq, 4, 16), &dev)?;
                let k = Tensor::randn(0.0f32, 1.0, (1, sk, 2, 16), &dev)?;
                let v = Tensor::randn(0.0f32, 1.0, (1, sk, 2, 16), &dev)?;
                let got = attention_fallback(&q, &k, &v, scale, causal)?;
                let ref_out = naive_attention_f64(&q, &k, &v, scale, causal, None)?;
                let (err, cos) = err_stats(&got, &ref_out)?;
                assert!(err < 1e-4 && cos > 0.999999, "[{tag}] 2D online mismatch (sq={sq}, sk={sk}, causal={causal}): err={err}, cos={cos}");
            }
            let q = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 16), &dev)?;
            let k = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 16), &dev)?;
            let v = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 16), &dev)?;
            let (out_empty, lse_empty) = attention_2d_online_lse(&q, &k, &v, scale, false, Some(32), 200, 0, 300, 300)?;
            let zeros = Tensor::zeros((1, 64, 2, 16), DType::F32, &dev)?;
            let (err0, _) = err_stats(&out_empty, &zeros)?;
            assert!(err0 == 0.0, "[{tag}] fully-masked window expected exact 0.0, got err={err0}");
            let lsev = lse_empty.flatten_all()?.to_vec1::<f32>()?;
            assert!(lsev.iter().all(|&x| x == f32::NEG_INFINITY), "[{tag}] fully-masked window expected -inf LSE");
        }
        match prev_dp4a { Some(v) => std::env::set_var("H3_ATTN_DP4A", v), None => std::env::remove_var("H3_ATTN_DP4A") }
        Ok(())
    }

    #[test]
    fn test_g7_def107_anchor_boundaries() -> Result<()> {
        #[cfg(feature = "cuda")]
        let _guard = CUDA_ENV_LOCK.lock().unwrap();
        let prev_dp4a = std::env::var("H3_ATTN_DP4A").ok();
        std::env::set_var("H3_ATTN_DP4A", "0");
        let scale = 1.0 / (16.0f32).sqrt();
        for (tag, dev) in test_devices() {
            for &(sq, sk, p_global, window, causal) in &[
                (200usize, 200usize, 256usize, 64usize, false),
                (600, 600, 260, 80, false),
                (550, 700, 260, 80, true),
                (600, 500, 260, 80, true),
            ] {
                let q = Tensor::randn(0.0f32, 1.0, (1, sq, 4, 16), &dev)?;
                let k = Tensor::randn(0.0f32, 1.0, (1, sk, 4, 16), &dev)?;
                let v = Tensor::randn(0.0f32, 1.0, (1, sk, 4, 16), &dev)?;
                let got = attention_def107_fallback(&q, &k, &v, scale, causal, p_global, window)?;
                let ref_out = naive_def107_f64(&q, &k, &v, scale, causal, p_global, window)?;
                let (err, cos) = err_stats(&got, &ref_out)?;
                assert!(err < 1e-4 && cos > 0.999999, "[{tag}] DEF-107 mismatch (sq={sq}, sk={sk}, p={p_global}, causal={causal}): err={err}, cos={cos}");
            }
        }
        // Verify DEF-416 dynamic anchor_len wiring when H3_DEF107_ANCHOR=auto,64
        let prev_def107 = std::env::var("H3_DEF107_ANCHOR").ok();
        std::env::set_var("H3_DEF107_ANCHOR", "auto,64");
        let dev = Device::Cpu;
        let q = Tensor::randn(0.0f32, 1.0, (1, 300, 4, 16), &dev)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 300, 4, 16), &dev)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 300, 4, 16), &dev)?;
        let got = attention_with_anchor(&q, &k, &v, false, Some(128))?;
        let ref_out = attention_def107_fallback(&q, &k, &v, scale, false, 128, 64)?;
        let (err, cos) = err_stats(&got, &ref_out)?;
        assert!(err < 1e-6 && cos > 0.999999, "auto anchor mismatch: err={err}, cos={cos}");
        match prev_def107 { Some(v) => std::env::set_var("H3_DEF107_ANCHOR", v), None => std::env::remove_var("H3_DEF107_ANCHOR") }
        match prev_dp4a { Some(v) => std::env::set_var("H3_ATTN_DP4A", v), None => std::env::remove_var("H3_ATTN_DP4A") }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    static CUDA_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(feature = "cuda")]
    #[test]
    fn test_k6_fused_softmax_parity_and_bench() -> Result<()> {
        let _guard = CUDA_ENV_LOCK.lock().unwrap();
        std::env::set_var("H3_ATTN_DP4A", "0");
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()); };
        if let Device::Cuda(c) = &dev {
            let (regs, local_bytes) = crate::kernels::online_softmax_update_f32_stats(c)?;
            println!("[test_k6] online_softmax_update_f32 regs={regs} local_bytes={local_bytes}");
            assert_eq!(local_bytes, 0, "online_softmax_update_f32 spilled {local_bytes} bytes");
        }
        let scale = 1.0 / (128.0f32).sqrt();
        // 1. Parity vs f64 & 2D Candle path across all edge cases
        for &(sq, sk, causal, win, qg, kg, fsq, fsk) in &[
            (1usize, 1usize, false, None, 0usize, 0usize, 1usize, 1usize),
            (67, 135, false, None, 0, 0, 67, 135),
            (300, 1100, false, None, 0, 0, 300, 1100),
            (300, 2300, true, Some(400), 10, 5, 310, 2305),
            (130, 70, true, None, 0, 0, 130, 70),
            (80, 90, true, Some(12), 20, 15, 120, 130),
            (64, 64, false, Some(32), 200, 0, 300, 300),
        ] {
            let q = Tensor::randn(0.0f32, 1.0, (1, sq, 4, 128), &dev)?;
            let k = Tensor::randn(0.0f32, 1.0, (1, sk, 2, 128), &dev)?;
            let v = Tensor::randn(0.0f32, 1.0, (1, sk, 2, 128), &dev)?;
            std::env::set_var("H3_FUSED_SOFTMAX", "0");
            let (o_base, l_base) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            std::env::set_var("H3_FUSED_SOFTMAX", "1");
            let (o_fs, l_fs) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            std::env::remove_var("H3_FUSED_SOFTMAX");
            let (err, cos) = err_stats(&o_fs, &o_base)?;
            assert!(err < 1e-4 && cos > 0.999999, "Fused softmax mismatch (sq={sq}, sk={sk}): err={err} cos={cos}");
            let lf = l_fs.flatten_all()?.to_vec1::<f32>()?;
            let lb = l_base.flatten_all()?.to_vec1::<f32>()?;
            let (o_fs2, _) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            assert_eq!(o_fs.flatten_all()?.to_vec1::<f32>()?, o_fs2.flatten_all()?.to_vec1::<f32>()?, "K3 determinism failed");
            for (x, y) in lf.iter().zip(lb.iter()) {
                if x.is_infinite() || y.is_infinite() { assert_eq!(*x, *y); }
                else { assert!((x - y).abs() < 1e-4, "LSE diff {x} vs {y}"); }
            }
        }
        // 2. Microbenchmark on real 1-group DiT shape: [1, 8439, 7, 128] (4 repeats)
        let q = Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)?;
        let k = Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)?;
        let sync = || -> Result<()> {
            dev.synchronize()?;
            Ok(())
        };
        // Warmup
        std::env::set_var("H3_FUSED_SOFTMAX", "0");
        let _ = attention_fallback(&q, &k, &v, scale, false)?;
        std::env::set_var("H3_FUSED_SOFTMAX", "1");
        let _ = attention_fallback(&q, &k, &v, scale, false)?;
        sync()?;
        let t0 = std::time::Instant::now();
        std::env::set_var("H3_FUSED_SOFTMAX", "0");
        for _ in 0..3 { let _ = attention_fallback(&q, &k, &v, scale, false)?; }
        sync()?;
        let dt_base = t0.elapsed().as_secs_f64() / 3.0;
        let t1 = std::time::Instant::now();
        std::env::set_var("H3_FUSED_SOFTMAX", "1");
        for _ in 0..3 { let _ = attention_fallback(&q, &k, &v, scale, false)?; }
        sync()?;
        let dt_fs = t1.elapsed().as_secs_f64() / 3.0;
        std::env::remove_var("H3_FUSED_SOFTMAX");
        std::env::remove_var("H3_ATTN_DP4A");
        println!("[bench 1x8439x7x128] baseline_2d={dt_base:.4}s fused_softmax={dt_fs:.4}s speedup={:.2}x", dt_base / dt_fs);


        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_k7_dp4a_attn_parity_and_bench() -> Result<()> {
        let _guard = CUDA_ENV_LOCK.lock().unwrap();
        let Ok(dev) = Device::new_cuda(0) else { return Ok(()); };
        if !crate::kernels::dp4a_attn_supported(&dev) {
            println!("[test_k7] skipped: not cc 61..74");
            return Ok(());
        }
        let scale = 1.0 / (128.0f32).sqrt();
        // 1. Accuracy parity across GQA/MHA, odd sizes (not mult of 4), causal, window, heavy K channel outliers
        for &(sq, sk, hq, hkv, causal, win, qg, kg, fsq, fsk) in &[
            (67usize, 135usize, 4usize, 2usize, false, None, 0usize, 0usize, 67usize, 135usize),
            (300, 1100, 7, 7, false, None, 0, 0, 300, 1100),
            (300, 2300, 4, 2, true, Some(400), 10, 5, 310, 2305),
        ] {
            let off = Tensor::randn(0.0f32, 3.0, (1, 1, hkv, 128), &dev)?.broadcast_as((1, sk, hkv, 128))?;
            let q = Tensor::randn(0.0f32, 1.0, (1, sq, hq, 128), &dev)?;
            let k = (Tensor::randn(0.0f32, 1.0, (1, sk, hkv, 128), &dev)? + off)?;
            let v = Tensor::randn(0.0f32, 1.0, (1, sk, hkv, 128), &dev)?;

            std::env::set_var("H3_ATTN_DP4A", "0");
            let (o0, l0) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            std::env::set_var("H3_ATTN_DP4A", "flash");
            let (of, lf) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            std::env::set_var("H3_ATTN_DP4A", "qk");
            let (o1, _) = attention_2d_online_lse(&q, &k, &v, scale, causal, win, qg, kg, fsq, fsk)?;
            std::env::remove_var("H3_ATTN_DP4A");

            let (ef, cf) = err_stats(&of, &o0)?;
            let (e1, c1) = err_stats(&o1, &o0)?;
            let (el, _) = err_stats(&lf, &l0)?;
            println!("[test_k7 sq={sq} sk={sk} h={hq}/{hkv} causal={causal}] flash_dp4a: cos={cf:.6} rel={ef:.4} lse_rel={el:.4} | qk_i8: cos={c1:.6} rel={e1:.4}");
            assert!(cf > 0.998, "flash_dp4a cos too low: {cf}");
            assert!(c1 > 0.998, "qk_i8 cos too low: {c1}");
        }

        // 1b. Fully-masked window guard (must return exact 0.0 and -inf LSE, zero NaNs)
        {
            let qm = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 128), &dev)?;
            let km = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 128), &dev)?;
            let vm = Tensor::randn(0.0f32, 1.0, (1, 64, 2, 128), &dev)?;
            std::env::set_var("H3_ATTN_DP4A", "flash");
            let (om, lm) = attention_2d_online_lse(&qm, &km, &vm, scale, false, Some(32), 200, 0, 300, 300)?;
            std::env::remove_var("H3_ATTN_DP4A");
            let zeros = Tensor::zeros((1, 64, 2, 128), DType::F32, &dev)?;
            let (err0, _) = err_stats(&om, &zeros)?;
            assert!(err0 == 0.0, "flash_dp4a masked empty expected 0.0, got {err0}");
            let lv = lm.flatten_all()?.to_vec1::<f32>()?;
            assert!(lv.iter().all(|&x| x == f32::NEG_INFINITY), "flash_dp4a masked empty expected -inf LSE");
        }

        // 2. Microbenchmark on DiT 1-group shape [1, 8439, 7, 128] with realistic K outliers
        let off = Tensor::randn(0.0f32, 3.0, (1, 1, 42, 128), &dev)?.broadcast_as((1, 8439, 42, 128))?;
        let q = Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)?;
        let k = (Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)? + off)?;
        let v = Tensor::randn(0.0f32, 1.0, (1, 8439, 42, 128), &dev)?;

        let mut refs = None;
        for m in ["0", "qk", "flash"] {
            std::env::set_var("H3_ATTN_DP4A", m);
            let o = attention_fallback(&q, &k, &v, scale, false)?;
            dev.synchronize()?;
            let t0 = std::time::Instant::now();
            for _ in 0..3 { let _ = attention_fallback(&q, &k, &v, scale, false)?; }
            dev.synchronize()?;
            let dt = t0.elapsed().as_secs_f64() / 3.0;
            if let Some(ref r) = refs {
                let (e, c) = err_stats(&o, r)?;
                println!("[bench 1x8439x42x128 mode={m}] {dt:.4}s (cos={c:.6} rel={e:.4})");
            } else {
                println!("[bench 1x8439x42x128 mode={m}] {dt:.4}s (baseline)");
                refs = Some(o);
            }
        }
        std::env::remove_var("H3_ATTN_DP4A");
        Ok(())
    }
}
