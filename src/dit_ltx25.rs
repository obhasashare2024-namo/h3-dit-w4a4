//! Pure-Rust LTX-2.5 AV-DiT (Audio-Video Diffusion Transformer + 1D Text Connectors).
//! Shares the h3-rs `SafeFile`, `QLinear` (GGUF Q4_K/Q6_K dp4a), `ops::attention`,
//! `kernels::rope_ltx25`, and 3-tier `Placement` streaming engine.

use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};

use crate::config::MemoryConfig;
use crate::kernels;
use crate::ops;
use crate::weights::{Placement, QLinear, SafeFile};

/// Read one little-endian `H3LT` (`0x48334C54`) tensor written by Python/server bridges.
pub fn read_h3lt_tensor<R: Read>(r: &mut R, dev: &Device) -> Result<Tensor> {
    let mut hdr = [0u8; 80];
    r.read_exact(&mut hdr)?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into()?);
    if magic != 0x48334C54 {
        bail!("Invalid H3LT tensor magic: {:#x}", magic);
    }
    let dims = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
    if dims > 8 {
        bail!("Invalid H3LT tensor dims: {dims}");
    }
    let mut shape = Vec::with_capacity(dims);
    for i in 0..dims {
        let d = i64::from_le_bytes(hdr[8 + i * 8..16 + i * 8].try_into()?) as usize;
        shape.push(d);
    }
    let numel = u64::from_le_bytes(hdr[72..80].try_into()?) as usize;
    let expected_numel: usize = shape.iter().product();
    if numel != expected_numel {
        bail!("H3LT numel mismatch: header={numel}, shape product={expected_numel}");
    }
    let mut data = vec![0f32; numel];
    let slice_u8 = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, numel * 4)
    };
    r.read_exact(slice_u8)?;
    shape.reverse();
    Ok(Tensor::from_vec(data, shape, dev)?)
}

/// Write one `H3LT` (`0x48334C54`) F32 tensor in disk/bridge format.
pub fn write_h3lt_tensor<W: Write>(t: &Tensor, out_w: &mut W) -> Result<()> {
    let shape = t.dims();
    if shape.len() > 8 {
        bail!("write_h3lt_tensor supports up to 8 dims, got {}", shape.len());
    }
    let dims: Vec<i64> = shape.iter().map(|&x| x as i64).rev().collect();
    let numel = t.elem_count() as u64;
    let mut shape8 = [0i64; 8];
    for (i, &s) in dims.iter().enumerate() {
        shape8[i] = s;
    }
    let magic = 0x48334C54u32;
    out_w.write_all(&magic.to_le_bytes())?;
    out_w.write_all(&(dims.len() as u32).to_le_bytes())?;
    for &s in &shape8 {
        out_w.write_all(&s.to_le_bytes())?;
    }
    out_w.write_all(&numel.to_le_bytes())?;
    let data = t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    out_w.write_all(bytes)?;
    Ok(())
}

/// Detect whether an opened SafeFile/GGUF holds an LTX-2.5 AV-DiT checkpoint.
pub fn detect_ltx25(file: &SafeFile) -> bool {
    file.has("patchify_proj.weight")
        && file.has("audio_patchify_proj.weight")
        && file.has("transformer_blocks.0.audio_to_video_attn.to_q.weight")
}

#[derive(Clone, Debug)]
pub struct Ltx25Config {
    pub num_layers: usize,
    pub v_dim: usize,
    pub v_heads: usize,
    pub v_head_dim: usize,
    pub a_dim: usize,
    pub a_heads: usize,
    pub a_head_dim: usize,
    pub connector_layers: usize,
    pub connector_max_pos: f64,
    pub num_learnable_registers: usize,
    pub rope_theta: f64,
    pub v_max_pos: [f64; 3],
    pub a_max_pos: [f64; 1],
    pub timestep_scale_multiplier: f32,
    pub av_ca_timestep_scale_multiplier: f32,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
    pub in_channels: usize,
    pub audio_channels: usize,
    pub audio_freq_bins: usize,
    pub audio_hop_length: usize,
    pub audio_downsample: usize,
    pub audio_sample_rate: usize,
    pub flow_shift: f64,
    pub chunk_size: usize,
}

impl Default for Ltx25Config {
    fn default() -> Self {
        Self {
            num_layers: 48,
            v_dim: 4096,
            v_heads: 32,
            v_head_dim: 128,
            a_dim: 2048,
            a_heads: 32,
            a_head_dim: 64,
            connector_layers: 8,
            connector_max_pos: 4096.0,
            num_learnable_registers: 128,
            rope_theta: 10000.0,
            v_max_pos: [20.0, 2048.0, 2048.0],
            a_max_pos: [20.0],
            timestep_scale_multiplier: 1000.0,
            av_ca_timestep_scale_multiplier: 1000.0,
            norm_eps: 1e-6,
            qk_norm_eps: 1e-5,
            in_channels: 128,
            audio_channels: 8,
            audio_freq_bins: 16,
            audio_hop_length: 160,
            audio_downsample: 4,
            audio_sample_rate: 16000,
            flow_shift: 2.37,
            chunk_size: 4096,
        }
    }
}

impl Ltx25Config {
    pub fn from_file(file: &SafeFile) -> Self {
        let mut cfg = Self::default();
        if let Some(raw_json) = file.metadata.get("config") {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(raw_json) {
                let tr = v.get("transformer").unwrap_or(&v);
                if let Some(n) = tr.get("num_layers").and_then(|x| x.as_u64()) {
                    cfg.num_layers = n as usize;
                }
                if let Some(n) = tr.get("num_attention_heads").and_then(|x| x.as_u64()) {
                    cfg.v_heads = n as usize;
                }
                if let Some(n) = tr.get("attention_head_dim").and_then(|x| x.as_u64()) {
                    cfg.v_head_dim = n as usize;
                }
                cfg.v_dim = cfg.v_heads * cfg.v_head_dim;
                if let Some(n) = tr.get("audio_num_attention_heads").and_then(|x| x.as_u64()) {
                    cfg.a_heads = n as usize;
                }
                if let Some(n) = tr.get("audio_attention_head_dim").and_then(|x| x.as_u64()) {
                    cfg.a_head_dim = n as usize;
                }
                cfg.a_dim = cfg.a_heads * cfg.a_head_dim;
                if let Some(n) = tr.get("connector_num_layers").and_then(|x| x.as_u64()) {
                    cfg.connector_layers = n as usize;
                }
                if let Some(n) = tr.get("connector_num_learnable_registers").and_then(|x| x.as_u64()) {
                    cfg.num_learnable_registers = n as usize;
                }
                if let Some(f) = tr.get("positional_embedding_theta").and_then(|x| x.as_f64()) {
                    cfg.rope_theta = f;
                }
                if let Some(f) = tr.get("timestep_scale_multiplier").and_then(|x| x.as_f64()) {
                    cfg.timestep_scale_multiplier = f as f32;
                }
                if let Some(f) = tr.get("av_ca_timestep_scale_multiplier").and_then(|x| x.as_f64()) {
                    cfg.av_ca_timestep_scale_multiplier = f as f32;
                }
                if let Some(f) = tr.get("norm_eps").and_then(|x| x.as_f64()) {
                    cfg.norm_eps = f as f32;
                }
                if let Some(arr) = tr.get("positional_embedding_max_pos").and_then(|x| x.as_array()) {
                    if arr.len() == 3 {
                        for (i, item) in arr.iter().enumerate() {
                            if let Some(f) = item.as_f64() {
                                cfg.v_max_pos[i] = f;
                            }
                        }
                    }
                }
                if let Some(arr) = tr.get("audio_positional_embedding_max_pos").and_then(|x| x.as_array()) {
                    if let Some(f) = arr.first().and_then(|x| x.as_f64()) {
                        cfg.a_max_pos[0] = f;
                    }
                }
                if let Some(arr) = tr.get("connector_positional_embedding_max_pos").and_then(|x| x.as_array()) {
                    if let Some(f) = arr.first().and_then(|x| x.as_f64()) {
                        cfg.connector_max_pos = f;
                    }
                }
            }
        }
        cfg
    }
}

/// ComfyUI `flux_time_shift(mu=2.37, sigma=1.0, t)` == `time_snr_shift(exp(2.37), t)` over linspace(1, 0, steps+1).
pub fn flux_time_shift_sigmas(mu: f64, steps: usize) -> Vec<f64> {
    let emu = mu.exp();
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = 1.0 - (i as f64) / (steps as f64);
        let s = if t <= 0.0 {
            0.0
        } else if t >= 1.0 {
            1.0
        } else {
            emu / (emu + (1.0 / t - 1.0))
        };
        sigmas.push(s);
    }
    sigmas
}

fn sigmoid_t(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::sigmoid(x)?)
}

fn sinusoidal_embedding_256(t_vals: &[f32], dev: &Device, dtype: DType) -> Result<Tensor> {
    let n = t_vals.len();
    let half = 128usize;
    let log_max = 10000.0f64.ln();
    let freqs: Vec<f64> = (0..half)
        .map(|i| (-log_max * (i as f64) / (half as f64)).exp())
        .collect();
    let mut out = vec![0f32; n * 256];
    for (row, &t) in t_vals.iter().enumerate() {
        let tf = t as f64;
        let base = row * 256;
        for j in 0..half {
            let ang = tf * freqs[j];
            out[base + j] = ang.cos() as f32;
            out[base + half + j] = ang.sin() as f32;
        }
    }
    Ok(Tensor::from_vec(out, (n, 256), dev)?.to_dtype(dtype)?)
}

struct AdaLayerNormSingle {
    emb_linear1: QLinear,
    emb_linear2: QLinear,
    linear: QLinear,
}

impl AdaLayerNormSingle {
    fn load(f: &Arc<SafeFile>, prefix: &str, place: Placement, dev: &Device, dt: DType) -> Result<Self> {
        Ok(Self {
            emb_linear1: QLinear::load(f, &format!("{prefix}.emb.timestep_embedder.linear_1"), place, dev, dt)?,
            emb_linear2: QLinear::load(f, &format!("{prefix}.emb.timestep_embedder.linear_2"), place, dev, dt)?,
            linear: QLinear::load(f, &format!("{prefix}.linear"), place, dev, dt)?,
        })
    }

    fn forward_vals(&self, t_vals: &[f32], dev: &Device, dt: DType, chunk: usize) -> Result<(Tensor, Tensor)> {
        let emb_in = sinusoidal_embedding_256(t_vals, dev, dt)?;
        let h1 = ops::silu(&self.emb_linear1.forward_chunked(&emb_in, chunk)?)?;
        let embedded = self.emb_linear2.forward_chunked(&h1, chunk)?;
        let act = ops::silu(&embedded)?;
        let out = self.linear.forward_chunked(&act, chunk)?;
        Ok((out, embedded))
    }
}


fn ltx25_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("H3_LTX25_PROFILE").map(|v| v == "1").unwrap_or(false))
}

#[derive(Default)]
struct Ltx25StepProf {
    attn1_qkv_ms: f64,
    attn1_rope_ms: f64,
    attn1_sdpa_ms: f64,
    attn1_out_ms: f64,
    attn2_ms: f64,
    attn2_sdpa_ms: f64,
    audio_ms: f64,
    av_ca_ms: f64,
    a2v_sdpa_ms: f64,
    v2a_sdpa_ms: f64,
    ff_v_ms: f64,
    ff_a_ms: f64,
}

struct LtxCrossAttention {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    to_gate_logits: Option<QLinear>,
    q_norm: Tensor,
    k_norm: Tensor,
    heads: usize,
    dim_head: usize,
    qk_norm_eps: f32,
}


struct AttnRaws {
    q: crate::weights::Raw,
    k: crate::weights::Raw,
    v: crate::weights::Raw,
    out: crate::weights::Raw,
    gate: Option<crate::weights::Raw>,
}
impl AttnRaws {
    fn fetch(a: &LtxCrossAttention, dev: &Device) -> Result<Self> {
        Ok(Self {
            q: a.to_q.fetch(dev)?,
            k: a.to_k.fetch(dev)?,
            v: a.to_v.fetch(dev)?,
            out: a.to_out.fetch(dev)?,
            gate: a.to_gate_logits.as_ref().map(|g| g.fetch(dev)).transpose()?,
        })
    }
}
struct FfRaws {
    net0: crate::weights::Raw,
    net2: crate::weights::Raw,
}
impl FfRaws {
    fn fetch(ff: &LtxFeedForward, dev: &Device) -> Result<Self> {
        Ok(Self { net0: ff.net0.fetch(dev)?, net2: ff.net2.fetch(dev)? })
    }
}
struct AvBlockRaws {
    attn1: AttnRaws,
    attn2: AttnRaws,
    ff: FfRaws,
    audio_attn1: Option<AttnRaws>,
    audio_attn2: Option<AttnRaws>,
    audio_ff: Option<FfRaws>,
    a2v: Option<AttnRaws>,
    v2a: Option<AttnRaws>,
}
impl AvBlockRaws {
    fn fetch(b: &AvBlock, dev: &Device, run_ax: bool) -> Result<Self> {
        Ok(Self {
            attn1: AttnRaws::fetch(&b.attn1, dev)?,
            attn2: AttnRaws::fetch(&b.attn2, dev)?,
            ff: FfRaws::fetch(&b.ff, dev)?,
            audio_attn1: if run_ax { Some(AttnRaws::fetch(&b.audio_attn1, dev)?) } else { None },
            audio_attn2: if run_ax { Some(AttnRaws::fetch(&b.audio_attn2, dev)?) } else { None },
            audio_ff: if run_ax { Some(FfRaws::fetch(&b.audio_ff, dev)?) } else { None },
            a2v: if run_ax { Some(AttnRaws::fetch(&b.audio_to_video_attn, dev)?) } else { None },
            v2a: if run_ax { Some(AttnRaws::fetch(&b.video_to_audio_attn, dev)?) } else { None },
        })
    }
}
#[inline]
fn fwd_linear_raw(lin: &QLinear, t3d: &Tensor, raw: Option<&crate::weights::Raw>, chunk: usize) -> Result<Tensor> {
    if let Some(r) = raw {
        if t3d.device().is_cuda() && matches!(lin.fmt, crate::weights::QFormat::AmpereW4A4Preswizzled { .. } | crate::weights::QFormat::AmpereW4A8Preswizzled { .. } | crate::weights::QFormat::GgufQuant { .. } | crate::weights::QFormat::Int8 { .. }) {
            return lin.forward_raw(t3d, r, chunk);
        }
        return lin.apply(t3d, &lin.dequant_raw(r, t3d.device(), t3d.dtype())?, chunk);
    }
    lin.forward_chunked(t3d, chunk)
}

impl LtxCrossAttention {
    fn load(
        f: &Arc<SafeFile>,
        prefix: &str,
        heads: usize,
        dim_head: usize,
        qk_norm_eps: f32,
        place: Placement,
        dev: &Device,
        dt: DType,
    ) -> Result<Self> {
        let gate_key = format!("{prefix}.to_gate_logits.weight");
        let to_gate_logits = if f.has(&gate_key) {
            Some(QLinear::load(f, &format!("{prefix}.to_gate_logits"), place, dev, dt)?)
        } else {
            None
        };
        Ok(Self {
            to_q: QLinear::load(f, &format!("{prefix}.to_q"), place, dev, dt)?,
            to_k: QLinear::load(f, &format!("{prefix}.to_k"), place, dev, dt)?,
            to_v: QLinear::load(f, &format!("{prefix}.to_v"), place, dev, dt)?,
            to_out: QLinear::load(f, &format!("{prefix}.to_out.0"), place, dev, dt)?,
            to_gate_logits,
            q_norm: f.load_as(&format!("{prefix}.q_norm.weight"), dev, dt)?,
            k_norm: f.load_as(&format!("{prefix}.k_norm.weight"), dev, dt)?,
            heads,
            dim_head,
            qk_norm_eps,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        q_pe: Option<(&Tensor, &Tensor)>,
        k_pe: Option<(&Tensor, &Tensor)>,
        chunk: usize,
    ) -> Result<Tensor> {
        self.forward_prof(x, context, q_pe, k_pe, chunk, None)
    }

    fn forward_prof(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        q_pe: Option<(&Tensor, &Tensor)>,
        k_pe: Option<(&Tensor, &Tensor)>,
        chunk: usize,
        prof: Option<&mut Ltx25StepProf>,
    ) -> Result<Tensor> {
        self.forward_prof_raws(x, context, q_pe, k_pe, None, chunk, prof)
    }

    fn forward_prof_raws(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        q_pe: Option<(&Tensor, &Tensor)>,
        k_pe: Option<(&Tensor, &Tensor)>,
        raws: Option<&AttnRaws>,
        chunk: usize,
        mut prof: Option<&mut Ltx25StepProf>,
    ) -> Result<Tensor> {
        let (b, sq, _) = x.dims3()?;
        let kv_in = context.unwrap_or(x);
        let sk = kv_in.dim(1)?;

        let t_qkv = if prof.is_some() { let _ = x.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        let x2d = x.reshape((b * sq, x.dim(2)?))?;
        let can_pq = crate::kernels::can_use_prequant_i8(x.device()) && crate::weights::int8_enabled();
        let make_pq = |lin: &QLinear, t2d: &Tensor| -> Option<(crate::kernels::PrequantI8, Option<usize>)> {
            if !can_pq || !lin.loras.is_empty() { return None; }
            let convrot_opt = match lin.fmt {
                crate::weights::QFormat::Int8 { convrot } => Some(convrot),
                crate::weights::QFormat::AmpereW4A4Preswizzled { convrot, .. } if crate::weights::w4a4_sm61_experimental() => Some(convrot),
                _ => None,
            };
            if let Some(convrot) = convrot_opt {
                let k_in = t2d.dim(1).ok()?;
                let fuse = convrot.map(|g| crate::kernels::can_fuse_rotation_dev(t2d.device(), k_in, g)).unwrap_or(false);
                if (convrot.is_none() || fuse) && k_in % 4 == 0 && lin.out_features % 4 == 0 {
                    if let Ok(pq) = crate::kernels::quantize_i8_for_linear(t2d, fuse) {
                        return Some((pq, convrot));
                    }
                }
            }
            None
        };
        let pq_x = make_pq(&self.to_q, &x2d);
        let fwd_maybe_pq = |lin: &QLinear, t3d: &Tensor, t2d: &Tensor, pq_opt: Option<&(crate::kernels::PrequantI8, Option<usize>)>, raw_opt: Option<&crate::weights::Raw>| -> Result<Tensor> {
            if let Some((pq, rot_g)) = pq_opt {
                let fmt_ok = matches!(lin.fmt, crate::weights::QFormat::Int8 { convrot } if convrot == *rot_g)
                    || (crate::weights::w4a4_sm61_experimental() && matches!(lin.fmt, crate::weights::QFormat::AmpereW4A4Preswizzled { convrot, .. } if convrot == *rot_g));
                if lin.loras.is_empty() && fmt_ok
                    && lin.in_features == pq.k && lin.out_features % 4 == 0
                {
                    let owned;
                    let raw = match raw_opt {
                        Some(r) => r,
                        None => { owned = lin.fetch(t2d.device())?; &owned }
                    };
                    let y2d = lin.forward_raw_prequant(t2d, Some(pq), raw, chunk)?;
                    return Ok(y2d.reshape((b, t3d.dim(1)?, lin.out_features))?);
                }
            }
            fwd_linear_raw(lin, t3d, raw_opt, chunk)
        };
        let q = fwd_maybe_pq(&self.to_q, x, &x2d, pq_x.as_ref(), raws.map(|r| &r.q))?;
        let (k, v) = if context.is_none() {
            (
                fwd_maybe_pq(&self.to_k, x, &x2d, pq_x.as_ref(), raws.map(|r| &r.k))?,
                fwd_maybe_pq(&self.to_v, x, &x2d, pq_x.as_ref(), raws.map(|r| &r.v))?,
            )
        } else {
            let kv2d = kv_in.reshape((b * sk, kv_in.dim(2)?))?;
            let pq_kv = make_pq(&self.to_k, &kv2d);
            (
                fwd_maybe_pq(&self.to_k, kv_in, &kv2d, pq_kv.as_ref(), raws.map(|r| &r.k))?,
                fwd_maybe_pq(&self.to_v, kv_in, &kv2d, pq_kv.as_ref(), raws.map(|r| &r.v))?,
            )
        };
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_qkv) {
            let _ = x.device().synchronize();
            p.attn1_qkv_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        let t_rope = if prof.is_some() { Some(std::time::Instant::now()) } else { None };
        let q = ops::rms_norm(&q, Some(&self.q_norm), self.qk_norm_eps)?;
        let k = ops::rms_norm(&k, Some(&self.k_norm), self.qk_norm_eps)?;

        let mut q = q.reshape((b, sq, self.heads, self.dim_head))?;
        let mut k = k.reshape((b, sk, self.heads, self.dim_head))?;
        let v = v.reshape((b, sk, self.heads, self.dim_head))?;

        if let Some((cos_q, sin_q)) = q_pe {
            q = kernels::rope_ltx25(&q, cos_q, sin_q, true)?;
        }
        if let Some((cos_k, sin_k)) = k_pe {
            k = kernels::rope_ltx25(&k, cos_k, sin_k, true)?;
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_rope) {
            let _ = x.device().synchronize();
            p.attn1_rope_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        let t_sdpa = if prof.is_some() { Some(std::time::Instant::now()) } else { None };
        let mut out = ops::attention(&q, &k, &v, false)?; // [B, Sq, H, D]
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_sdpa) {
            let _ = x.device().synchronize();
            p.attn1_sdpa_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        let t_out = if prof.is_some() { Some(std::time::Instant::now()) } else { None };
        if let Some(gate_proj) = &self.to_gate_logits {
            let gates = (sigmoid_t(&fwd_maybe_pq(gate_proj, x, &x2d, pq_x.as_ref(), raws.and_then(|r| r.gate.as_ref()))?)? * 2.0)?;
            let gates = gates.reshape((b, sq, self.heads, 1))?;
            out = out.broadcast_mul(&gates)?;
        }
        let out = out.reshape((b, sq, self.heads * self.dim_head))?;
        drop(pq_x);
        let res = fwd_linear_raw(&self.to_out, &out, raws.map(|r| &r.out), chunk)?;
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_out) {
            let _ = x.device().synchronize();
            p.attn1_out_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        Ok(res)
    }
}

struct LtxFeedForward {
    net0: QLinear,
    net2: QLinear,
}

impl LtxFeedForward {
    fn load(f: &Arc<SafeFile>, prefix: &str, place: Placement, dev: &Device, dt: DType) -> Result<Self> {
        Ok(Self {
            net0: QLinear::load(f, &format!("{prefix}.net.0.proj"), place, dev, dt)?,
            net2: QLinear::load(f, &format!("{prefix}.net.2"), place, dev, dt)?,
        })
    }

    fn forward(&self, x: &Tensor, chunk: usize) -> Result<Tensor> {
        self.forward_raws(x, None, chunk)
    }
    fn forward_raws(&self, x: &Tensor, raws: Option<&FfRaws>, chunk: usize) -> Result<Tensor> {
        let dims = x.dims();
        let t = if dims.len() == 3 { dims[1] } else { 0 };
        let c = if t > 10_000 { chunk.min(2048) } else { chunk };
        if dims.len() == 3 && c > 0 && t > c {
            let mut outs = Vec::with_capacity((t + c - 1) / c);
            let mut start = 0;
            while start < t {
                let n = c.min(t - start);
                let xc = x.narrow(1, start, n)?;
                let h = ops::gelu_tanh(&fwd_linear_raw(&self.net0, &xc, raws.map(|r| &r.net0), n)?)?;
                outs.push(fwd_linear_raw(&self.net2, &h, raws.map(|r| &r.net2), n)?);
                start += n;
            }
            return Ok(Tensor::cat(&outs, 1)?);
        }
        let h = ops::gelu_tanh(&fwd_linear_raw(&self.net0, x, raws.map(|r| &r.net0), chunk)?)?;
        fwd_linear_raw(&self.net2, &h, raws.map(|r| &r.net2), chunk)
    }
}

struct Connector {
    learnable_registers: Option<Tensor>,
    blocks: Vec<(LtxCrossAttention, LtxFeedForward)>,
    heads: usize,
    dim_head: usize,
    theta: f64,
    max_pos: f64,
    norm_eps: f32,
}

impl Connector {
    fn load(
        f: &Arc<SafeFile>,
        prefix: &str,
        layers: usize,
        heads: usize,
        dim_head: usize,
        cfg: &Ltx25Config,
        place: Placement,
        dev: &Device,
        dt: DType,
    ) -> Result<Self> {
        let reg_key = format!("{prefix}.learnable_registers");
        let learnable_registers = if f.has(&reg_key) {
            Some(f.load_as(&reg_key, dev, dt)?)
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let bp = format!("{prefix}.transformer_1d_blocks.{i}");
            let attn1 = LtxCrossAttention::load(
                f,
                &format!("{bp}.attn1"),
                heads,
                dim_head,
                cfg.qk_norm_eps,
                place,
                dev,
                dt,
            )?;
            let ff = LtxFeedForward::load(f, &format!("{bp}.ff"), place, dev, dt)?;
            blocks.push((attn1, ff));
        }
        Ok(Self {
            learnable_registers,
            blocks,
            heads,
            dim_head,
            theta: cfg.rope_theta,
            max_pos: cfg.connector_max_pos,
            norm_eps: cfg.norm_eps,
        })
    }

    fn rope_pe(&self, seq_len: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
        let inner_dim = self.heads * self.dim_head;
        let half = inner_dim / 2;
        let denom = (inner_dim - 2) as f64;
        let indices: Vec<f64> = (0..half)
            .map(|i| self.theta.powf((2 * i) as f64 / denom) * std::f64::consts::FRAC_PI_2)
            .collect();
        let mut cos_v = Vec::with_capacity(seq_len * half);
        let mut sin_v = Vec::with_capacity(seq_len * half);
        for pos in 0..seq_len {
            let frac = (pos as f64) / self.max_pos;
            let scale = frac * 2.0 - 1.0;
            for &idx in &indices {
                let f = idx * scale;
                cos_v.push(f.cos() as f32);
                sin_v.push(f.sin() as f32);
            }
        }
        let shape = (1usize, seq_len, self.heads, self.dim_head / 2);
        let c = Tensor::from_vec(cos_v, shape, dev)?;
        let s = Tensor::from_vec(sin_v, shape, dev)?;
        Ok((c, s))
    }

    fn forward(&self, hidden_states: &Tensor, chunk: usize) -> Result<Tensor> {
        let (b, s, d) = hidden_states.dims3()?;
        let mut x = if let Some(regs) = &self.learnable_registers {
            let n_reg = regs.dim(0)?;
            let target = 1024usize.max(s);
            if target > s {
                let n_dups = target.div_ceil(n_reg);
                let tiled = regs
                    .unsqueeze(0)?
                    .repeat((n_dups, 1))?
                    .reshape((n_dups * n_reg, d))?;
                let pad_regs = tiled.narrow(0, s, target - s)?.unsqueeze(0)?.repeat((b, 1))?;
                Tensor::cat(&[hidden_states, &pad_regs], 1)?
            } else {
                hidden_states.clone()
            }
        } else {
            hidden_states.clone()
        };

        let s_out = x.dim(1)?;
        let (cos_pe, sin_pe) = self.rope_pe(s_out, x.device())?;
        for (attn1, ff) in &self.blocks {
            let h = ops::rms_norm(&x, None, self.norm_eps)?;
            let att = attn1.forward(&h, None, Some((&cos_pe, &sin_pe)), Some((&cos_pe, &sin_pe)), chunk)?;
            x = (x + att)?;
            let h2 = ops::rms_norm(&x, None, self.norm_eps)?;
            let ffo = ff.forward(&h2, chunk)?;
            x = (x + ffo)?;
        }
        ops::rms_norm(&x, None, self.norm_eps)
    }
}

struct AvBlock {
    // Video
    attn1: LtxCrossAttention,
    attn2: LtxCrossAttention,
    ff: LtxFeedForward,
    scale_shift_table: Tensor,        // [9, 4096]
    prompt_scale_shift_table: Tensor, // [2, 4096]
    // Audio
    audio_attn1: LtxCrossAttention,
    audio_attn2: LtxCrossAttention,
    audio_ff: LtxFeedForward,
    audio_scale_shift_table: Tensor,        // [9, 2048]
    audio_prompt_scale_shift_table: Tensor, // [2, 2048]
    // AV Cross
    audio_to_video_attn: LtxCrossAttention,
    video_to_audio_attn: LtxCrossAttention,
    scale_shift_table_a2v_ca_audio: Tensor, // [5, 2048]
    scale_shift_table_a2v_ca_video: Tensor, // [5, 4096]
}

impl AvBlock {
    fn load(f: &Arc<SafeFile>, idx: usize, cfg: &Ltx25Config, place: Placement, dev: &Device, dt: DType) -> Result<Self> {
        let p = format!("transformer_blocks.{idx}");
        Ok(Self {
            attn1: LtxCrossAttention::load(f, &format!("{p}.attn1"), cfg.v_heads, cfg.v_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            attn2: LtxCrossAttention::load(f, &format!("{p}.attn2"), cfg.v_heads, cfg.v_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            ff: LtxFeedForward::load(f, &format!("{p}.ff"), place, dev, dt)?,
            scale_shift_table: f.load_as(&format!("{p}.scale_shift_table"), dev, dt)?,
            prompt_scale_shift_table: f.load_as(&format!("{p}.prompt_scale_shift_table"), dev, dt)?,

            audio_attn1: LtxCrossAttention::load(f, &format!("{p}.audio_attn1"), cfg.a_heads, cfg.a_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            audio_attn2: LtxCrossAttention::load(f, &format!("{p}.audio_attn2"), cfg.a_heads, cfg.a_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            audio_ff: LtxFeedForward::load(f, &format!("{p}.audio_ff"), place, dev, dt)?,
            audio_scale_shift_table: f.load_as(&format!("{p}.audio_scale_shift_table"), dev, dt)?,
            audio_prompt_scale_shift_table: f.load_as(&format!("{p}.audio_prompt_scale_shift_table"), dev, dt)?,

            audio_to_video_attn: LtxCrossAttention::load(f, &format!("{p}.audio_to_video_attn"), cfg.a_heads, cfg.a_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            video_to_audio_attn: LtxCrossAttention::load(f, &format!("{p}.video_to_audio_attn"), cfg.a_heads, cfg.a_head_dim, cfg.qk_norm_eps, place, dev, dt)?,
            scale_shift_table_a2v_ca_audio: f.load_as(&format!("{p}.scale_shift_table_a2v_ca_audio"), dev, dt)?,
            scale_shift_table_a2v_ca_video: f.load_as(&format!("{p}.scale_shift_table_a2v_ca_video"), dev, dt)?,
        })
    }
}

/// Apply `(scale_shift_table[start..end] + ts[:,:,start..end])` over compressed `[B, N_ts, P*C]` or broadcast `[B, 1, P*C]`.
fn get_ada_slice(table: &Tensor, ts: &Tensor, start: usize, count: usize) -> Result<Vec<Tensor>> {
    let dim = table.dim(1)?;
    let n_params = table.dim(0)?;
    let (b, t_len, _) = ts.dims3()?;
    let t_slice = table.narrow(0, start, count)?.reshape((1, 1, count, dim))?;
    let ts_4d = ts.reshape((b, t_len, n_params, dim))?.narrow(2, start, count)?;
    let sum = ts_4d.broadcast_add(&t_slice)?;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(sum.narrow(2, i, 1)?.squeeze(2)?); // [B, t_len, dim]
    }
    Ok(out)
}

/// Expand per-frame Ada parameter `[B, F, D]` or scalar `[B, 1, D]` across `n_tokens = F * tokens_per_frame`.
fn modulate_norm(norm_x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let (b, tok, d) = norm_x.dims3()?;
    let n_ts = scale.dim(1)?;
    if n_ts == 1 || n_ts == tok {
        Ok(norm_x.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?)
    } else if tok % n_ts == 0 {
        let k = tok / n_ts;
        let nx = norm_x.reshape((b, n_ts, k, d))?;
        let sc = (scale + 1.0)?.unsqueeze(2)?;
        let sh = shift.unsqueeze(2)?;
        Ok(nx.broadcast_mul(&sc)?.broadcast_add(&sh)?.reshape((b, tok, d))?)
    } else {
        bail!("Cannot broadcast ada tensor t={n_ts} onto tok={tok}")
    }
}

fn rms_adaln(x: &Tensor, scale: &Tensor, shift: &Tensor, eps: f32) -> Result<Tensor> {
    let n = ops::rms_norm(x, None, eps)?;
    let (b, tok, d) = n.dims3()?;
    let n_ts = scale.dim(1)?;
    if n_ts == 1 || n_ts == tok {
        Ok(n.broadcast_mul(&(scale + 1.0)?)?.broadcast_add(shift)?)
    } else if tok % n_ts == 0 {
        let k = tok / n_ts;
        let nx = n.reshape((b, n_ts, k, d))?;
        let sc = (scale + 1.0)?.unsqueeze(2)?;
        let sh = shift.unsqueeze(2)?;
        Ok(nx.broadcast_mul(&sc)?.broadcast_add(&sh)?.reshape((b, tok, d))?)
    } else {
        bail!("rms_adaln mismatch: n_ts={n_ts}, tok={tok}")
    }
}

fn gate_add(x: &Tensor, y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (b, tok, d) = x.dims3()?;
    let n_ts = gate.dim(1)?;
    let gated = if n_ts == 1 || n_ts == tok {
        y.broadcast_mul(gate)?
    } else if tok % n_ts == 0 {
        let k = tok / n_ts;
        y.reshape((b, n_ts, k, d))?.broadcast_mul(&gate.unsqueeze(2)?)?.reshape((b, tok, d))?
    } else {
        bail!("gate_add mismatch: n_ts={n_ts}, tok={tok}")
    };
    Ok((x + gated)?)
}

#[allow(clippy::too_many_arguments)]
fn apply_text_cross_attention(
    x: &Tensor,
    context: &Tensor,
    attn: &LtxCrossAttention,
    scale_shift_table: &Tensor,
    prompt_scale_shift_table: &Tensor,
    timestep: &Tensor,
    prompt_timestep: &Tensor,
    eps: f32,
    chunk: usize,
    prof_sdpa: Option<&mut f64>,
    raws: Option<&AttnRaws>,
) -> Result<Tensor> {
    let q_ada = get_ada_slice(scale_shift_table, timestep, 6, 3)?;
    let (q_shift, q_scale, q_gate) = (&q_ada[0], &q_ada[1], &q_ada[2]);
    let kv_ada = get_ada_slice(prompt_scale_shift_table, prompt_timestep, 0, 2)?;
    let (kv_shift, kv_scale) = (&kv_ada[0], &kv_ada[1]);

    let attn_in = rms_adaln(x, q_scale, q_shift, eps)?;
    let enc = context.broadcast_mul(&(kv_scale + 1.0)?)?.broadcast_add(kv_shift)?;
    let mut sub = if prof_sdpa.is_some() { Some(Ltx25StepProf::default()) } else { None };
    let att = attn.forward_prof(&attn_in, Some(&enc), None, None, chunk, sub.as_mut())?;
    if let (Some(dst), Some(s)) = (prof_sdpa, sub) {
        *dst += s.attn1_sdpa_ms;
    }

    let (b, tok, d) = att.dims3()?;
    let n_ts = q_gate.dim(1)?;
    if n_ts == 1 || n_ts == tok {
        Ok(att.broadcast_mul(q_gate)?)
    } else if tok % n_ts == 0 {
        let k = tok / n_ts;
        Ok(att.reshape((b, n_ts, k, d))?.broadcast_mul(&q_gate.unsqueeze(2)?)?.reshape((b, tok, d))?)
    } else {
        bail!("cross_attn gate mismatch: n_ts={n_ts}, tok={tok}")
    }
}

impl AvBlock {
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        vx: Tensor,
        ax: Tensor,
        v_context: &Tensor,
        a_context: &Tensor,
        v_timestep: &Tensor,
        a_timestep: &Tensor,
        v_prompt_ts: &Tensor,
        a_prompt_ts: &Tensor,
        v_pe: (&Tensor, &Tensor),
        a_pe: (&Tensor, &Tensor),
        v_cross_pe: (&Tensor, &Tensor),
        a_cross_pe: (&Tensor, &Tensor),
        av_ca_v_ss_ts: &Tensor,
        av_ca_a_ss_ts: &Tensor,
        av_ca_a2v_gate_ts: &Tensor,
        av_ca_v2a_gate_ts: &Tensor,
        norm_eps: f32,
        chunk: usize,
        raws: Option<&AvBlockRaws>,
        mut prof: Option<&mut Ltx25StepProf>,
    ) -> Result<(Tensor, Tensor)> {
        let run_ax = ax.dim(1)? > 0;

        // 1. Video self-attn & text cross-attn
        let v_msa = get_ada_slice(&self.scale_shift_table, v_timestep, 0, 3)?;
        let norm_vx = rms_adaln(&vx, &v_msa[1], &v_msa[0], norm_eps)?;
        let v_a1 = self.attn1.forward_prof_raws(&norm_vx, None, Some(v_pe), Some(v_pe), raws.map(|r| &r.attn1), chunk, prof.as_deref_mut())?;
        drop(norm_vx);
        let mut vx = gate_add(&vx, &v_a1, &v_msa[2])?;
        drop(v_a1);
        drop(v_msa);

        let t_a2 = if prof.is_some() { let _ = vx.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        let v_a2 = apply_text_cross_attention(
            &vx,
            v_context,
            &self.attn2,
            &self.scale_shift_table,
            &self.prompt_scale_shift_table,
            v_timestep,
            v_prompt_ts,
            norm_eps,
            chunk,
            prof.as_deref_mut().map(|p| &mut p.attn2_sdpa_ms),
            raws.map(|r| &r.attn2),
        )?;
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_a2) {
            let _ = vx.device().synchronize();
            p.attn2_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        vx = (vx + v_a2)?;

        // 2. Audio self-attn & text cross-attn
        let t_aud = if prof.is_some() { let _ = vx.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        let mut ax = if run_ax {
            let a_msa = get_ada_slice(&self.audio_scale_shift_table, a_timestep, 0, 3)?;
            let norm_ax = rms_adaln(&ax, &a_msa[1], &a_msa[0], norm_eps)?;
            let a_a1 = self.audio_attn1.forward_prof_raws(&norm_ax, None, Some(a_pe), Some(a_pe), raws.and_then(|r| r.audio_attn1.as_ref()), chunk, None)?;
            drop(norm_ax);
            let ax = gate_add(&ax, &a_a1, &a_msa[2])?;
            drop(a_a1);
            drop(a_msa);
            let a_a2 = apply_text_cross_attention(
                &ax,
                a_context,
                &self.audio_attn2,
                &self.audio_scale_shift_table,
                &self.audio_prompt_scale_shift_table,
                a_timestep,
                a_prompt_ts,
                norm_eps,
                chunk,
                None,
                raws.and_then(|r| r.audio_attn2.as_ref()),
            )?;
            (ax + a_a2)?
        } else {
            ax
        };

        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_aud) {
            let _ = vx.device().synchronize();
            p.audio_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // 3. Audio <-> Video cross-attention
        let t_ca = if prof.is_some() { let _ = vx.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        if run_ax {
            let ax_norm3 = ops::rms_norm(&ax, None, norm_eps)?;
            let a_ss_table = self.scale_shift_table_a2v_ca_audio.narrow(0, 0, 4)?;
            let v_ss_table = self.scale_shift_table_a2v_ca_video.narrow(0, 0, 4)?;
            let a_gate_table = self.scale_shift_table_a2v_ca_audio.narrow(0, 4, 1)?;
            let v_gate_table = self.scale_shift_table_a2v_ca_video.narrow(0, 4, 1)?;

            // audio -> video (Q=video, K/V=audio)
            let a2v_a = get_ada_slice(&a_ss_table, av_ca_a_ss_ts, 0, 2)?;
            let a2v_v = get_ada_slice(&v_ss_table, av_ca_v_ss_ts, 0, 2)?;
            let vx_scaled = rms_adaln(&vx, &a2v_v[0], &a2v_v[1], norm_eps)?;
            let ax_scaled = modulate_norm(&ax_norm3, &a2v_a[0], &a2v_a[1])?;
            let mut sub_a2v = if prof.is_some() { Some(Ltx25StepProf::default()) } else { None };
            let a2v_out = self.audio_to_video_attn.forward_prof_raws(
                &vx_scaled,
                Some(&ax_scaled),
                Some(v_cross_pe),
                Some(a_cross_pe),
                raws.and_then(|r| r.a2v.as_ref()),
                chunk,
                sub_a2v.as_mut(),
            )?;
            if let (Some(p), Some(s)) = (prof.as_deref_mut(), sub_a2v) {
                p.a2v_sdpa_ms += s.attn1_sdpa_ms;
            }
            drop(vx_scaled);
            drop(ax_scaled);
            let g_a2v = get_ada_slice(&v_gate_table, av_ca_a2v_gate_ts, 0, 1)?;
            vx = gate_add(&vx, &a2v_out, &g_a2v[0])?;

            // video -> audio (Q=audio, K/V=video)
            let v2a_a = get_ada_slice(&a_ss_table, av_ca_a_ss_ts, 2, 2)?;
            let v2a_v = get_ada_slice(&v_ss_table, av_ca_v_ss_ts, 2, 2)?;
            let ax_scaled = modulate_norm(&ax_norm3, &v2a_a[0], &v2a_a[1])?;
            let vx_scaled = rms_adaln(&vx, &v2a_v[0], &v2a_v[1], norm_eps)?;
            let mut sub_v2a = if prof.is_some() { Some(Ltx25StepProf::default()) } else { None };
            let v2a_out = self.video_to_audio_attn.forward_prof_raws(
                &ax_scaled,
                Some(&vx_scaled),
                Some(a_cross_pe),
                Some(v_cross_pe),
                raws.and_then(|r| r.v2a.as_ref()),
                chunk,
                sub_v2a.as_mut(),
            )?;
            if let (Some(p), Some(s)) = (prof.as_deref_mut(), sub_v2a) {
                p.v2a_sdpa_ms += s.attn1_sdpa_ms;
            }
            drop(ax_scaled);
            drop(vx_scaled);
            let g_v2a = get_ada_slice(&a_gate_table, av_ca_v2a_gate_ts, 0, 1)?;
            ax = gate_add(&ax, &v2a_out, &g_v2a[0])?;
        }

        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_ca) {
            let _ = vx.device().synchronize();
            p.av_ca_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // 4. Video FF
        let t_ffv = if prof.is_some() { let _ = vx.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        let v_mlp = get_ada_slice(&self.scale_shift_table, v_timestep, 3, 3)?;
        let vx_in = rms_adaln(&vx, &v_mlp[1], &v_mlp[0], norm_eps)?;
        let v_ff = self.ff.forward_raws(&vx_in, raws.map(|r| &r.ff), chunk)?;
        drop(vx_in);
        vx = gate_add(&vx, &v_ff, &v_mlp[2])?;

        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_ffv) {
            let _ = vx.device().synchronize();
            p.ff_v_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // 5. Audio FF
        let t_ffa = if prof.is_some() { let _ = vx.device().synchronize(); Some(std::time::Instant::now()) } else { None };
        if run_ax {
            let a_mlp = get_ada_slice(&self.audio_scale_shift_table, a_timestep, 3, 3)?;
            let ax_in = rms_adaln(&ax, &a_mlp[1], &a_mlp[0], norm_eps)?;
            let a_ff = self.audio_ff.forward_raws(&ax_in, raws.and_then(|r| r.audio_ff.as_ref()), chunk)?;
            drop(ax_in);
            ax = gate_add(&ax, &a_ff, &a_mlp[2])?;
        }

        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_ffa) {
            let _ = vx.device().synchronize();
            p.ff_a_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        Ok((vx, ax))
    }
}

pub struct Ltx25Dit {
    pub cfg: Ltx25Config,
    pub dev: Device,
    pub dtype: DType,
    pub vram_blocks: usize,
    pub ram_blocks: usize,
    pub disk_blocks: usize,

    video_connector: Connector,
    audio_connector: Connector,

    patchify_proj: QLinear,
    audio_patchify_proj: QLinear,
    keyframes_abs_pos_embedding: Option<Tensor>,

    adaln_single: AdaLayerNormSingle,
    prompt_adaln_single: AdaLayerNormSingle,
    audio_adaln_single: AdaLayerNormSingle,
    audio_prompt_adaln_single: AdaLayerNormSingle,
    av_ca_video_scale_shift_adaln_single: AdaLayerNormSingle,
    av_ca_a2v_gate_adaln_single: AdaLayerNormSingle,
    av_ca_audio_scale_shift_adaln_single: AdaLayerNormSingle,
    av_ca_v2a_gate_adaln_single: AdaLayerNormSingle,

    blocks: Vec<AvBlock>,

    scale_shift_table: Tensor,
    proj_out: QLinear,
    audio_scale_shift_table: Tensor,
    audio_proj_out: QLinear,
}

fn generate_freq_grid_f64(theta: f64, n_pos_dims: usize, inner_dim: usize) -> Vec<f64> {
    let n_elem = 2 * n_pos_dims;
    let count = inner_dim / n_elem;
    let end = 1.0f64;
    let start = 0.0f64;
    (0..count)
        .map(|i| {
            let t = if count > 1 {
                start + (end - start) * (i as f64) / ((count - 1) as f64)
            } else {
                start
            };
            theta.powf(t) * std::f64::consts::FRAC_PI_2
        })
        .collect()
}

fn build_rope_3d_video(
    f_lat: usize,
    h_lat: usize,
    w_lat: usize,
    fps: f64,
    cfg: &Ltx25Config,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let indices = generate_freq_grid_f64(cfg.rope_theta, 3, cfg.v_dim);
    let count = indices.len(); // 682
    let half_hd = cfg.v_dim / 2; // 2048
    let pad = half_hd - 3 * count; // 2
    let tokens = f_lat * h_lat * w_lat;
    let mut cos_buf = vec![1.0f32; tokens * half_hd];
    let mut sin_buf = vec![0.0f32; tokens * half_hd];

    for f in 0..f_lat {
        let t_s = (((f as isize) * 8 + 1 - 8).max(0) as f64) / fps;
        let t_e = ((((f + 1) as isize) * 8 + 1 - 8).max(0) as f64) / fps;
        let ft = (t_s + t_e) * 0.5 / cfg.v_max_pos[0];
        let st = ft * 2.0 - 1.0;
        for h in 0..h_lat {
            let fh = ((h as f64 + 0.5) * 32.0) / cfg.v_max_pos[1];
            let sh = fh * 2.0 - 1.0;
            for w in 0..w_lat {
                let fw = ((w as f64 + 0.5) * 32.0) / cfg.v_max_pos[2];
                let sw = fw * 2.0 - 1.0;
                let row = ((f * h_lat + h) * w_lat + w) * half_hd;
                for j in 0..count {
                    let idx = indices[j];
                    let off = row + pad + j * 3;
                    let a0 = idx * st;
                    let a1 = idx * sh;
                    let a2 = idx * sw;
                    cos_buf[off] = a0.cos() as f32;
                    sin_buf[off] = a0.sin() as f32;
                    cos_buf[off + 1] = a1.cos() as f32;
                    sin_buf[off + 1] = a1.sin() as f32;
                    cos_buf[off + 2] = a2.cos() as f32;
                    sin_buf[off + 2] = a2.sin() as f32;
                }
            }
        }
    }
    let shape = (1usize, tokens, cfg.v_heads, cfg.v_head_dim / 2);
    Ok((
        Tensor::from_vec(cos_buf, shape, dev)?,
        Tensor::from_vec(sin_buf, shape, dev)?,
    ))
}

fn build_rope_1d_time(
    coords_sec: &[f64],
    max_pos: f64,
    theta: f64,
    heads: usize,
    dim_head: usize,
    dev: &Device,
) -> Result<(Tensor, Tensor)> {
    let inner_dim = heads * dim_head;
    let indices = generate_freq_grid_f64(theta, 1, inner_dim);
    let half_hd = inner_dim / 2;
    let count = indices.len();
    let pad = half_hd - count;
    let tokens = coords_sec.len();
    let mut cos_buf = vec![1.0f32; tokens * half_hd];
    let mut sin_buf = vec![0.0f32; tokens * half_hd];
    for (ti, &t_mid) in coords_sec.iter().enumerate() {
        let s = (t_mid / max_pos) * 2.0 - 1.0;
        let row = ti * half_hd;
        for j in 0..count {
            let a = indices[j] * s;
            cos_buf[row + pad + j] = a.cos() as f32;
            sin_buf[row + pad + j] = a.sin() as f32;
        }
    }
    let shape = (1usize, tokens, heads, dim_head / 2);
    Ok((
        Tensor::from_vec(cos_buf, shape, dev)?,
        Tensor::from_vec(sin_buf, shape, dev)?,
    ))
}

impl Ltx25Dit {
    pub fn load(path: impl AsRef<std::path::Path>, dev: &Device, mem: &MemoryConfig) -> Result<Self> {
        let t0 = Instant::now();
        let f = SafeFile::open(path.as_ref())?;
        if !detect_ltx25(&f) {
            bail!("{} is not an LTX-2.5 AV-DiT checkpoint", path.as_ref().display());
        }
        let cfg = Ltx25Config::from_file(&f);
        let dt = DType::F32;

        // Allocate block placement tiers: Connectors go to RAM (used once per prompt), small heads go to GPU.
        let approx_blk_bytes: usize = 240 * 1024 * 1024;
        let vram_res: usize = ((mem.reserve_gb.max(1.2) + 1.4) * 1024.0 * 1024.0 * 1024.0) as usize;
        let ram_res: usize = 2 * 1024 * 1024 * 1024;
        let tiers = if dev.is_cuda() {
            crate::config::resolve_tiers(
                cfg.num_layers,
                mem.dit_vram_blocks,
                mem.dit_ram_blocks,
                mem.dit_disk_blocks,
                mem.tier_ratio.as_deref(),
                approx_blk_bytes,
                vram_res,
                ram_res,
            )
        } else {
            crate::config::TierDistribution::new(cfg.num_layers, 0, 0)
        };
        println!(
            "[Ltx25Dit::load] layers={} v_dim={} a_dim={} tiers=vram:{}/ram:{}/disk:{}",
            cfg.num_layers, cfg.v_dim, cfg.a_dim, tiers.vram, tiers.ram, tiers.disk
        );

        let conn_place = if dev.is_cuda() && tiers.vram < cfg.num_layers {
            Placement::Ram
        } else {
            Placement::Gpu
        };
        let head_place = Placement::Gpu;

        let video_connector = Connector::load(
            &f,
            "video_embeddings_connector",
            cfg.connector_layers,
            cfg.v_heads,
            cfg.v_head_dim,
            &cfg,
            conn_place,
            dev,
            dt,
        )?;
        let audio_connector = Connector::load(
            &f,
            "audio_embeddings_connector",
            cfg.connector_layers,
            cfg.a_heads,
            cfg.a_head_dim,
            &cfg,
            conn_place,
            dev,
            dt,
        )?;

        let keyframes_abs_pos_embedding = if f.has("keyframes_abs_pos_embedding") {
            Some(
                f.load_as("keyframes_abs_pos_embedding", dev, dt)?
                    .reshape((1, 1, cfg.v_dim))?,
            )
        } else {
            None
        };

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let place = if i < tiers.vram { Placement::Gpu } else if i < tiers.vram + tiers.ram { Placement::Ram } else { Placement::Disk };
            blocks.push(AvBlock::load(&f, i, &cfg, place, dev, dt)?);
        }

        let dit = Self {
            patchify_proj: QLinear::load(&f, "patchify_proj", head_place, dev, dt)?,
            audio_patchify_proj: QLinear::load(&f, "audio_patchify_proj", head_place, dev, dt)?,
            keyframes_abs_pos_embedding,
            adaln_single: AdaLayerNormSingle::load(&f, "adaln_single", head_place, dev, dt)?,
            prompt_adaln_single: AdaLayerNormSingle::load(&f, "prompt_adaln_single", head_place, dev, dt)?,
            audio_adaln_single: AdaLayerNormSingle::load(&f, "audio_adaln_single", head_place, dev, dt)?,
            audio_prompt_adaln_single: AdaLayerNormSingle::load(&f, "audio_prompt_adaln_single", head_place, dev, dt)?,
            av_ca_video_scale_shift_adaln_single: AdaLayerNormSingle::load(
                &f,
                "av_ca_video_scale_shift_adaln_single",
                head_place,
                dev,
                dt,
            )?,
            av_ca_a2v_gate_adaln_single: AdaLayerNormSingle::load(
                &f,
                "av_ca_a2v_gate_adaln_single",
                head_place,
                dev,
                dt,
            )?,
            av_ca_audio_scale_shift_adaln_single: AdaLayerNormSingle::load(
                &f,
                "av_ca_audio_scale_shift_adaln_single",
                head_place,
                dev,
                dt,
            )?,
            av_ca_v2a_gate_adaln_single: AdaLayerNormSingle::load(
                &f,
                "av_ca_v2a_gate_adaln_single",
                head_place,
                dev,
                dt,
            )?,
            video_connector,
            audio_connector,
            blocks,
            scale_shift_table: f.load_as("scale_shift_table", dev, dt)?,
            proj_out: QLinear::load(&f, "proj_out", head_place, dev, dt)?,
            audio_scale_shift_table: f.load_as("audio_scale_shift_table", dev, dt)?,
            audio_proj_out: QLinear::load(&f, "audio_proj_out", head_place, dev, dt)?,
            vram_blocks: tiers.vram,
            ram_blocks: tiers.ram,
            disk_blocks: tiers.disk,
            cfg,
            dev: dev.clone(),
            dtype: dt,
        };
        println!(
            "[Ltx25Dit::load] ready in {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        Ok(dit)
    }

    /// Run `video_embeddings_connector` + `audio_embeddings_connector` on `[B, S, 6144]` raw context -> `[B, max(1024,S), 6144]`.
    pub fn encode_connectors(&self, raw_ctx: &Tensor) -> Result<Tensor> {
        let raw_ctx = raw_ctx.to_device(&self.dev)?.to_dtype(self.dtype)?;
        let vc_in = raw_ctx.narrow(2, 0, self.cfg.v_dim)?.contiguous()?;
        let ac_in = raw_ctx.narrow(2, self.cfg.v_dim, self.cfg.a_dim)?.contiguous()?;
        let vc_out = self.video_connector.forward(&vc_in, self.cfg.chunk_size)?;
        let ac_out = self.audio_connector.forward(&ac_in, self.cfg.chunk_size)?;
        Ok(Tensor::cat(&[&vc_out, &ac_out], 2)?)
    }

    /// Split `[B, S, 6144]` post-connector context into `(v_context [B, S, 4096], a_context [B, S, 2048])`.
    pub fn split_context(&self, proc_ctx: &Tensor) -> Result<(Tensor, Tensor)> {
        let proc_ctx = proc_ctx.to_device(&self.dev)?.to_dtype(self.dtype)?;
        let vc = proc_ctx.narrow(2, 0, self.cfg.v_dim)?.contiguous()?;
        let ac = proc_ctx.narrow(2, self.cfg.v_dim, self.cfg.a_dim)?.contiguous()?;
        Ok((vc, ac))
    }

    /// Single denoiser forward step: returns predicted velocity `(out_v, out_a)` matching ComfyUI `LTXAVModel.forward`.
    pub fn forward_step(
        &self,
        v_lat: &Tensor,
        a_lat: &Tensor,
        v_frame_sigmas: &[f32],
        a_sigma: f32,
        v_context: &Tensor,
        a_context: &Tensor,
        fps: f64,
    ) -> Result<(Tensor, Tensor)> {
        let (_b, _cv, f_lat, h_lat, w_lat) = v_lat.dims5()?;
        if v_frame_sigmas.len() != f_lat {
            bail!("v_frame_sigmas len {} != f_lat {f_lat}", v_frame_sigmas.len());
        }
        let (_ba, ca, t_a, fa) = a_lat.dims4()?;
        let b = v_lat.dim(0)?;
        if b != 1 {
            bail!("Ltx25Dit currently supports batch size 1 (got {b})");
        }
        let chunk = self.cfg.chunk_size;

        // 1. Patchify video [B, 128, F, H, W] -> [B, F*H*W, 128] -> proj [B, F*H*W, 4096]
        let vx_flat = v_lat
            .to_device(&self.dev)?
            .to_dtype(self.dtype)?
            .permute((0, 2, 3, 4, 1))?
            .reshape((b, f_lat * h_lat * w_lat, self.cfg.in_channels))?
            .contiguous()?;
        let mut vx = self.patchify_proj.forward_chunked(&vx_flat, chunk)?;
        drop(vx_flat);

        if let Some(kf_emb) = &self.keyframes_abs_pos_embedding {
            let tpf = h_lat * w_lat;
            let f0 = (vx.narrow(1, 0, tpf)?).broadcast_add(kf_emb)?;
            if f_lat > 1 {
                let rest = vx.narrow(1, tpf, (f_lat - 1) * tpf)?;
                vx = Tensor::cat(&[&f0, &rest], 1)?;
            } else {
                vx = f0;
            }
        }

        // 2. Patchify audio [B, 8, Ta, 16] -> [B, Ta, 128] -> proj [B, Ta, 2048]
        let mut ax = if t_a > 0 {
            let ax_flat = a_lat
                .to_device(&self.dev)?
                .to_dtype(self.dtype)?
                .permute((0, 2, 1, 3))?
                .reshape((b, t_a, ca * fa))?
                .contiguous()?;
            self.audio_patchify_proj.forward_chunked(&ax_flat, chunk)?
        } else {
            Tensor::zeros((b, 0, self.cfg.a_dim), self.dtype, &self.dev)?
        };

        // 3. Timesteps (per-frame compressed video, scalar audio)
        let ts_mul = self.cfg.timestep_scale_multiplier;
        let av_ca_factor = self.cfg.av_ca_timestep_scale_multiplier / ts_mul;
        let v_ts_scaled: Vec<f32> = v_frame_sigmas.iter().map(|&s| s * ts_mul).collect();
        let v_max_scaled = v_ts_scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let a_ts_scaled = a_sigma * ts_mul;

        let (v_ts_t, v_emb_t) = self.adaln_single.forward_vals(&v_ts_scaled, &self.dev, self.dtype, chunk)?;
        let v_ts = v_ts_t.reshape((b, f_lat, v_ts_t.dim(1)?))?;
        let v_emb = v_emb_t.reshape((b, f_lat, v_emb_t.dim(1)?))?;
        let (v_prompt_ts_t, _) = self.prompt_adaln_single.forward_vals(&[v_max_scaled], &self.dev, self.dtype, chunk)?;
        let v_prompt_ts = v_prompt_ts_t.reshape((b, 1, v_prompt_ts_t.dim(1)?))?;

        let (a_ts, a_emb, a_prompt_ts, av_ca_v_ss, av_ca_a_ss, av_ca_a2v_g, av_ca_v2a_g) = if t_a > 0 {
            let (a_ts_t, a_emb_t) = self.audio_adaln_single.forward_vals(&[a_ts_scaled], &self.dev, self.dtype, chunk)?;
            let (ap_ts_t, _) = self.audio_prompt_adaln_single.forward_vals(&[a_ts_scaled], &self.dev, self.dtype, chunk)?;
            let (av_v_ss_t, _) = self.av_ca_video_scale_shift_adaln_single.forward_vals(&v_ts_scaled, &self.dev, self.dtype, chunk)?;
            let (av_a_ss_t, _) = self.av_ca_audio_scale_shift_adaln_single.forward_vals(&[a_ts_scaled], &self.dev, self.dtype, chunk)?;
            let (av_a2v_g_t, _) = self.av_ca_a2v_gate_adaln_single.forward_vals(&[a_ts_scaled * av_ca_factor], &self.dev, self.dtype, chunk)?;
            let (av_v2a_g_t, _) = self.av_ca_v2a_gate_adaln_single.forward_vals(&[v_max_scaled * av_ca_factor], &self.dev, self.dtype, chunk)?;
            (
                a_ts_t.reshape((b, 1, a_ts_t.dim(1)?))?,
                a_emb_t.reshape((b, 1, a_emb_t.dim(1)?))?,
                ap_ts_t.reshape((b, 1, ap_ts_t.dim(1)?))?,
                av_v_ss_t.reshape((b, f_lat, av_v_ss_t.dim(1)?))?,
                av_a_ss_t.reshape((b, 1, av_a_ss_t.dim(1)?))?,
                av_a2v_g_t.reshape((b, 1, av_a2v_g_t.dim(1)?))?,
                av_v2a_g_t.reshape((b, 1, av_v2a_g_t.dim(1)?))?,
            )
        } else {
            let z1 = Tensor::zeros((b, 1, 1), self.dtype, &self.dev)?;
            (z1.clone(), z1.clone(), z1.clone(), z1.clone(), z1.clone(), z1.clone(), z1)
        };

        // 4. Positional embeddings (Video 3D, Audio 1D, Cross-AV 1D)
        let (v_cos, v_sin) = build_rope_3d_video(f_lat, h_lat, w_lat, fps, &self.cfg, &self.dev)?;
        let tpf = h_lat * w_lat;
        let v_time_mids: Vec<f64> = (0..f_lat)
            .flat_map(|f| {
                let t_s = (((f as isize) * 8 + 1 - 8).max(0) as f64) / fps;
                let t_e = ((((f + 1) as isize) * 8 + 1 - 8).max(0) as f64) / fps;
                std::iter::repeat((t_s + t_e) * 0.5).take(tpf)
            })
            .collect();
        let a_time_mids: Vec<f64> = (0..t_a)
            .map(|i| {
                let ds = self.cfg.audio_downsample as isize;
                let sec_per_hop = (self.cfg.audio_hop_length as f64) / (self.cfg.audio_sample_rate as f64);
                let s = (((i as isize) * ds + 1 - ds).max(0) as f64) * sec_per_hop;
                let e = ((((i + 1) as isize) * ds + 1 - ds).max(0) as f64) * sec_per_hop;
                (s + e) * 0.5
            })
            .collect();

        let (a_cos, a_sin) = build_rope_1d_time(&a_time_mids, self.cfg.a_max_pos[0], self.cfg.rope_theta, self.cfg.a_heads, self.cfg.a_head_dim, &self.dev)?;
        let (vc_cos, vc_sin) = build_rope_1d_time(&v_time_mids, self.cfg.v_max_pos[0], self.cfg.rope_theta, self.cfg.a_heads, self.cfg.a_head_dim, &self.dev)?;

        // 5. 48 AV-Transformer blocks
        let t_step0 = std::time::Instant::now();
        let mut step_prof = if ltx25_profile_enabled() { Some(Ltx25StepProf::default()) } else { None };
        let use_prefetch = vx.dim(1)? <= 10_000;
        let mut cur_raws = if use_prefetch && !self.blocks.is_empty() && self.dev.is_cuda() {
            Some(AvBlockRaws::fetch(&self.blocks[0], &self.dev, t_a > 0)?)
        } else {
            None
        };
        for (bi, blk) in self.blocks.iter().enumerate() {
            let next_raws = if use_prefetch && bi + 1 < self.blocks.len() && self.dev.is_cuda() {
                Some(AvBlockRaws::fetch(&self.blocks[bi + 1], &self.dev, t_a > 0)?)
            } else {
                None
            };
            let blk_raws = if use_prefetch {
                cur_raws.take()
            } else if self.dev.is_cuda() {
                Some(AvBlockRaws::fetch(&self.blocks[bi], &self.dev, t_a > 0)?)
            } else {
                None
            };
            (vx, ax) = blk.forward(
                vx,
                ax,
                v_context,
                a_context,
                &v_ts,
                &a_ts,
                &v_prompt_ts,
                &a_prompt_ts,
                (&v_cos, &v_sin),
                (&a_cos, &a_sin),
                (&vc_cos, &vc_sin),
                (&a_cos, &a_sin),
                &av_ca_v_ss,
                &av_ca_a_ss,
                &av_ca_a2v_g,
                &av_ca_v2a_g,
                self.cfg.norm_eps,
                chunk,
                blk_raws.as_ref(),
                step_prof.as_mut(),
            )?;
            drop(blk_raws);
            cur_raws = next_raws;
        }
        if let Some(p) = &step_prof {
            let _ = self.dev.synchronize();
            let tot = t_step0.elapsed().as_secs_f64();
            let accounted = (p.attn1_qkv_ms + p.attn1_rope_ms + p.attn1_sdpa_ms + p.attn1_out_ms
                + p.attn2_ms + p.audio_ms + p.av_ca_ms + p.ff_v_ms + p.ff_a_ms) * 1e-3;
            crate::weights::log_int8_audit("ltx25_step");
            crate::dit::prof::dump();
            println!(
                "[Ltx25Profile] blocks48={:.2}s | attn1(qkv={:.2}s rope={:.2}s sdpa={:.2}s out={:.2}s) | attn2={:.2}s(sdpa={:.2}s) | audio={:.2}s | av_ca={:.2}s(a2v_sdpa={:.2}s v2a_sdpa={:.2}s) | ff_v={:.2}s | ff_a={:.2}s | other={:.2}s",
                tot,
                p.attn1_qkv_ms * 1e-3, p.attn1_rope_ms * 1e-3, p.attn1_sdpa_ms * 1e-3, p.attn1_out_ms * 1e-3,
                p.attn2_ms * 1e-3, p.attn2_sdpa_ms * 1e-3, p.audio_ms * 1e-3, p.av_ca_ms * 1e-3, p.a2v_sdpa_ms * 1e-3, p.v2a_sdpa_ms * 1e-3, p.ff_v_ms * 1e-3, p.ff_a_ms * 1e-3,
                (tot - accounted).max(0.0)
            );
        }

        // 6. Output normalization, scale/shift, unpatchify (table [2, dim] + emb [B, N, 1, dim])
        let v_ss_2 = self
            .scale_shift_table
            .reshape((1, 1, 2, self.cfg.v_dim))?
            .broadcast_add(&v_emb.unsqueeze(2)?)?;
        let v_shift = v_ss_2.narrow(2, 0, 1)?.squeeze(2)?;
        let v_scale = v_ss_2.narrow(2, 1, 1)?.squeeze(2)?;
        let vx_norm = ops::layer_norm(&vx, None, None, self.cfg.norm_eps)?;
        let vx_mod = modulate_norm(&vx_norm, &v_scale, &v_shift)?;
        let vx_proj = self.proj_out.forward_chunked(&vx_mod, chunk)?;
        let out_v = vx_proj
            .reshape((b, f_lat, h_lat, w_lat, self.cfg.in_channels))?
            .permute((0, 4, 1, 2, 3))?
            .contiguous()?;

        let out_a = if t_a > 0 {
            let a_ss_2 = self
                .audio_scale_shift_table
                .reshape((1, 1, 2, self.cfg.a_dim))?
                .broadcast_add(&a_emb.unsqueeze(2)?)?;
            let a_shift = a_ss_2.narrow(2, 0, 1)?.squeeze(2)?;
            let a_scale = a_ss_2.narrow(2, 1, 1)?.squeeze(2)?;
            let ax_norm = ops::layer_norm(&ax, None, None, self.cfg.norm_eps)?;
            let ax_mod = modulate_norm(&ax_norm, &a_scale, &a_shift)?;
            let ax_proj = self.audio_proj_out.forward_chunked(&ax_mod, chunk)?;
            ax_proj
                .reshape((b, t_a, ca, fa))?
                .permute((0, 2, 1, 3))?
                .contiguous()?
        } else {
            Tensor::zeros((b, ca, 0, fa), self.dtype, &self.dev)?
        };

        Ok((out_v, out_a))
    }

    /// Euler CONST sampler with optional clean first-frame I2V anchor (`ff_lat` pinned on frame 0 with denoise_mask=0).
    pub fn sample_av<F: FnMut(usize, usize) -> Result<()>>(
        &self,
        proc_ctx: &Tensor,
        v_lat: Tensor,
        a_lat: Tensor,
        ff_lat: Option<&Tensor>,
        sigmas: &[f64],
        fps: f64,
        on_step: F,
    ) -> Result<(Tensor, Tensor)> {
        self.sample_av_ex(proc_ctx, v_lat, a_lat, ff_lat, None, sigmas, fps, on_step)
    }

    pub fn sample_av_ex<F: FnMut(usize, usize) -> Result<()>>(
        &self,
        proc_ctx: &Tensor,
        mut v_lat: Tensor,
        mut a_lat: Tensor,
        ff_lat: Option<&Tensor>,
        lf_lat: Option<&Tensor>,
        sigmas: &[f64],
        fps: f64,
        mut on_step: F,
    ) -> Result<(Tensor, Tensor)> {
        let (v_context, a_context) = self.split_context(proc_ctx)?;
        let f_lat = v_lat.dim(2)?;
        let steps = sigmas.len().saturating_sub(1);
        for i in 0..steps {
            let s = sigmas[i] as f32;
            let s_next = sigmas[i + 1] as f32;
            let mut v_sigmas = vec![s; f_lat];
            if let Some(ff) = ff_lat {
                v_sigmas[0] = 0.0;
                // Ensure frame 0 holds clean first frame
                if f_lat > 1 {
                    let rest = v_lat.narrow(2, 1, f_lat - 1)?;
                    v_lat = Tensor::cat(&[ff, &rest], 2)?;
                } else {
                    v_lat = ff.clone();
                }
            }
            if let Some(lf) = lf_lat {
                if f_lat > 1 {
                    v_sigmas[f_lat - 1] = 0.0;
                    let head = v_lat.narrow(2, 0, f_lat - 1)?;
                    v_lat = Tensor::cat(&[&head, lf], 2)?;
                }
            }
            let (out_v, out_a) = self.forward_step(
                &v_lat,
                &a_lat,
                &v_sigmas,
                s,
                &v_context,
                &a_context,
                fps,
            )?;
            let dt = (s_next - s) as f64;
            let next_v = (&v_lat + (&out_v * dt)?)?;
            v_lat = if let Some(ff) = ff_lat {
                if f_lat > 1 {
                    let rest = next_v.narrow(2, 1, f_lat - 1)?;
                    Tensor::cat(&[ff, &rest], 2)?
                } else {
                    ff.clone()
                }
            } else {
                next_v
            };
            if let Some(lf) = lf_lat {
                if f_lat > 1 {
                    let head = v_lat.narrow(2, 0, f_lat - 1)?;
                    v_lat = Tensor::cat(&[&head, lf], 2)?;
                }
            }
            if a_lat.dim(2)? > 0 {
                a_lat = (&a_lat + (&out_a * dt)?)?;
            }
            on_step(i, steps)?;
        }
        Ok((v_lat, a_lat))
    }
}

/// Call LTX-2.5 pure-CPU Gemma4-12B encoder (`POST http://127.0.0.1:<port>/encode`) and load resulting raw_ctx `H3LT`.
pub fn fetch_cond_9101(port: u16, prompt: &str, out_h3lt: &str, dev: &Device) -> Result<Tensor> {
    let url = format!("http://127.0.0.1:{port}/encode");
    let body = serde_json::json!({
        "prompt": prompt,
        "negative": "",
        "out_path": out_h3lt,
        "format": "h3lt",
        "skip_negative": true
    });
    let agent = ureq::AgentBuilder::new()
        .timeout_read(std::time::Duration::from_secs(600))
        .build();
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&serde_json::to_string(&body)?)
        .with_context(|| format!("POST {url} failed"))?;
    let val: serde_json::Value = serde_json::from_reader(resp.into_reader())?;
    if val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        bail!("9101 /encode error: {val}");
    }
    let mut f = std::fs::File::open(out_h3lt)?;
    read_h3lt_tensor(&mut f, dev)
}

/// Call LTX-2.5 first-frame VideoVAE encoder (`POST http://127.0.0.1:<port>/encode_first_frame`) and load `H3LT`.
pub fn fetch_first_frame_9101(
    port: u16,
    image_path: &str,
    height: usize,
    width: usize,
    out_h3lt: &str,
    dev: &Device,
) -> Result<Tensor> {
    let url = format!("http://127.0.0.1:{port}/encode_first_frame");
    let body = serde_json::json!({
        "image_path": image_path,
        "height": height,
        "width": width,
        "out_path": out_h3lt,
        "format": "h3lt"
    });
    let agent = ureq::AgentBuilder::new()
        .timeout_read(std::time::Duration::from_secs(120))
        .build();
    let resp = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .send_string(&serde_json::to_string(&body)?)
        .with_context(|| format!("POST {url} failed"))?;
    let val: serde_json::Value = serde_json::from_reader(resp.into_reader())?;
    if val.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        bail!("9101 /encode_first_frame error: {val}");
    }
    let mut f = std::fs::File::open(out_h3lt)?;
    read_h3lt_tensor(&mut f, dev)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cos_sim(a: &[f32], b: &[f32]) -> (f64, f64, usize) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut err2 = 0.0f64;
        let mut nans = 0usize;
        for (&x, &y) in a.iter().zip(b.iter()) {
            if !x.is_finite() || !y.is_finite() {
                nans += 1;
                continue;
            }
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
            err2 += (xf - yf) * (xf - yf);
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        let rel = err2.sqrt() / (nb.sqrt() + 1e-12);
        (cos, rel, nans)
    }

    #[test]
    fn test_ltx25_oracle_parity() -> Result<()> {
        let oracle_path = "/mnt/4tbs/tmp/ltx25_oracle/ref_all.h3lt";
        let gguf_path = "/mnt/4tbs/models/diffusion_models/ltx25_uncensored_v1.1-Q4_K_M.gguf";
        if !Path::new(oracle_path).is_file() || !Path::new(gguf_path).is_file() {
            println!("[SKIP] oracle or gguf not present on this host");
            return Ok(());
        }
        let dev = Device::new_cuda(0)?;
        let mut f = std::fs::File::open(oracle_path)?;
        let raw_ctx = read_h3lt_tensor(&mut f, &dev)?;
        let ref_proc_ctx = read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let _ff_lat = read_h3lt_tensor(&mut f, &dev)?;
        let ref_sigmas = read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let v_in = read_h3lt_tensor(&mut f, &dev)?;
        let a_in = read_h3lt_tensor(&mut f, &dev)?;
        let ref_out_v = read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let ref_out_a = read_h3lt_tensor(&mut f, &Device::Cpu)?;

        let mut mem = MemoryConfig::default();
        mem.reserve_gb = 1.2;
        let dit = Ltx25Dit::load(gguf_path, &dev, &mem)?;

        // 1. Connector parity
        let proc_ctx = dit.encode_connectors(&raw_ctx)?;
        let (c_conn, l2_conn, n_conn) = cos_sim(
            &proc_ctx.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_proc_ctx.flatten_all()?.to_vec1::<f32>()?,
        );
        println!("[oracle connector] cos={c_conn:.6} rel_L2={:.4}% nans={n_conn}", l2_conn * 100.0);
        assert!(n_conn == 0 && c_conn >= 0.9999, "connector cos={c_conn}");

        // 2. Step 0 AV-DiT parity
        let sig0 = ref_sigmas.to_vec1::<f32>()?[0];
        let v_sigmas = vec![0.0f32, sig0, sig0, sig0];
        let (v_ctx, a_ctx) = dit.split_context(&proc_ctx)?;
        let t0 = Instant::now();
        let (out_v, out_a) = dit.forward_step(&v_in, &a_in, &v_sigmas, sig0, &v_ctx, &a_ctx, 24.0)?;
        println!("[oracle step0] elapsed={:.2}s", t0.elapsed().as_secs_f64());

        let (c_v, l2_v, n_v) = cos_sim(
            &out_v.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_out_v.flatten_all()?.to_vec1::<f32>()?,
        );
        let (c_a, l2_a, n_a) = cos_sim(
            &out_a.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?,
            &ref_out_a.flatten_all()?.to_vec1::<f32>()?,
        );
        println!("[oracle out_v] cos={c_v:.6} rel_L2={:.4}% nans={n_v}", l2_v * 100.0);
        println!("[oracle out_a] cos={c_a:.6} rel_L2={:.4}% nans={n_a}", l2_a * 100.0);
        assert!(n_v == 0 && c_v >= 0.999, "out_v cos={c_v}");
        assert!(n_a == 0 && c_a >= 0.999, "out_a cos={c_a}");
        Ok(())
    }
}
