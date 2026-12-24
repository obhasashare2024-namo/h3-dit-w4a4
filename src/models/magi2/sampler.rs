//! Pure-Rust MAGI-2-preview DataProxy, ElementWiseFourierEmbed, CFG, FlowUniPCMultistepScheduler (bh2, order=2),
//! atomic checkpoint (`tmp -> fsync -> rename`), and `h3-edl-v1` metadata writer.
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::models::magi2::dit::{StepPack, StepPackMeta};

pub const VIDEO_CHANNELS: usize = 48;
pub const AUDIO_CHANNELS: usize = 64;
pub const TEXT_CHANNELS: usize = 5120;
pub const TIME_CHANNEL_DIM: usize = 64;
pub const HEAD_DIM_ROPE: usize = 128; // ElementWiseFourierEmbed(dim=128, in_pixels=False) -> 16 bands/axis -> 96 dims!

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Magi2SampleCfg {
    pub steps: usize,
    pub shift: f32,
    pub video_cfg: f32,
    pub audio_cfg: f32,
    pub use_ref_for_uncond: bool,
    pub num_train_timesteps: usize,
    pub solver_order: usize,
    pub lower_order_final: bool,
    pub predict_x0: bool,
}

impl Default for Magi2SampleCfg {
    fn default() -> Self {
        Self {
            steps: 8,
            shift: 5.0,
            video_cfg: 5.0,
            audio_cfg: 7.0,
            use_ref_for_uncond: true,
            num_train_timesteps: 1000,
            solver_order: 2,
            lower_order_final: true,
            predict_x0: true,
        }
    }
}

/// FlowUniPCMultistepScheduler matching `inference/pipeline/sampler.py` (bh2, order=2, flow_prediction, predict_x0=True).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlowUniPc {
    pub num_train_timesteps: usize,
    pub solver_order: usize,
    pub lower_order_final: bool,
    pub predict_x0: bool,
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<i64>,
    pub step_index: usize,
    pub lower_order_nums: usize,
    pub this_order: usize,
    pub model_outputs: Vec<Option<Vec<f32>>>,
    pub last_sample: Option<Vec<f32>>,
}

impl FlowUniPc {
    pub fn new(steps: usize, shift: f32) -> Self {
        let mut s = Self {
            num_train_timesteps: 1000,
            solver_order: 2,
            lower_order_final: true,
            predict_x0: true,
            sigmas: Vec::new(),
            timesteps: Vec::new(),
            step_index: 0,
            lower_order_nums: 0,
            this_order: 1,
            model_outputs: vec![None; 2],
            last_sample: None,
        };
        s.set_timesteps(steps, shift);
        s
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize, shift: f32) {
        let n_tr = self.num_train_timesteps as f64;
        // __init__: alphas = np.linspace(1, 1/num_train_timesteps, num_train_timesteps)[::-1] -> sigma_min=0, sigma_max=1-1/1000
        let sigma_min = 0.0f64;
        let sigma_max = 1.0f64 - 1.0f64 / n_tr;
        let mut sigmas = Vec::with_capacity(num_inference_steps + 1);
        let mut timesteps = Vec::with_capacity(num_inference_steps);
        for i in 0..num_inference_steps {
            let lin = sigma_max + (sigma_min - sigma_max) * (i as f64 / num_inference_steps as f64);
            let shifted = (shift as f64) * lin / (1.0 + ((shift as f64) - 1.0) * lin);
            let t = (shifted * n_tr) as i64;
            sigmas.push(shifted as f32);
            timesteps.push(t);
        }
        sigmas.push(0.0f32);
        self.sigmas = sigmas;
        self.timesteps = timesteps;
        self.step_index = 0;
        self.lower_order_nums = 0;
        self.this_order = 1;
        self.model_outputs = vec![None; self.solver_order];
        self.last_sample = None;
    }

    fn convert_model_output(&self, model_output: &[f32], sample: &[f32]) -> Vec<f32> {
        let sigma_t = self.sigmas[self.step_index];
        debug_assert!(self.predict_x0);
        model_output.iter().zip(sample.iter()).map(|(&m, &x)| x - sigma_t * m).collect()
    }

    fn uni_c_bh2(&self, model_t: &[f32], last_sample: &[f32], this_sample: &[f32], order: usize) -> Vec<f32> {
        let sigma_t = self.sigmas[self.step_index] as f64;
        let sigma_s0 = self.sigmas[self.step_index - 1] as f64;
        let alpha_t = 1.0 - sigma_t;
        let alpha_s0 = 1.0 - sigma_s0;
        let lam_t = alpha_t.ln() - sigma_t.ln();
        let lam_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lam_t - lam_s0;
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1; // bh2

        let m0 = self.model_outputs.last().unwrap().as_ref().unwrap();
        let n = last_sample.len();
        let mut out = vec![0.0f32; n];

        if order == 1 {
            // rhos_c = [0.5], D1s = None
            let s_ratio = sigma_t / sigma_s0;
            let c0 = alpha_t * h_phi_1;
            let c1 = alpha_t * b_h * 0.5;
            for i in 0..n {
                let m0v = m0[i] as f64;
                let d1t = model_t[i] as f64 - m0v;
                out[i] = (s_ratio * last_sample[i] as f64 - c0 * m0v - c1 * d1t) as f32;
            }
        } else {
            // order == 2 (solver_order == 2)
            assert_eq!(order, 2, "only order 1 or 2 supported");
            let si = self.step_index - 2;
            let mi = self.model_outputs[self.solver_order - 2].as_ref().unwrap();
            let sigma_si = self.sigmas[si] as f64;
            let alpha_si = 1.0 - sigma_si;
            let lam_si = alpha_si.ln() - sigma_si.ln();
            let rk = (lam_si - lam_s0) / h;

            // Solve 2x2 R * rhos_c = b:
            // R = [[1, 1], [rk, 1]], b = [b0, b1]
            let mut h_phi_k = h_phi_1 / hh - 1.0;
            let b0 = h_phi_k * 1.0 / b_h;
            h_phi_k = h_phi_k / hh - 0.5;
            let b1 = h_phi_k * 2.0 / b_h;
            let det = 1.0 - rk;
            let rho0 = (b0 - b1) / det;
            let rho1 = (-rk * b0 + b1) / det;

            let s_ratio = sigma_t / sigma_s0;
            let c0 = alpha_t * h_phi_1;
            let cb = alpha_t * b_h;
            for i in 0..n {
                let m0v = m0[i] as f64;
                let d1_0 = (mi[i] as f64 - m0v) / rk;
                let d1_t = model_t[i] as f64 - m0v;
                let corr = rho0 * d1_0 + rho1 * d1_t;
                out[i] = (s_ratio * last_sample[i] as f64 - c0 * m0v - cb * corr) as f32;
            }
        }
        let _ = this_sample;
        out
    }

    fn uni_p_bh2(&self, sample: &[f32], order: usize) -> Vec<f32> {
        let m0 = self.model_outputs.last().unwrap().as_ref().unwrap();
        let sigma_t = self.sigmas[self.step_index + 1] as f64;
        if sigma_t == 0.0 {
            // Exact limit as sigma_t -> 0+ under predict_x0=True: x_0 = m0!
            return m0.clone();
        }
        let sigma_s0 = self.sigmas[self.step_index] as f64;
        let alpha_t = 1.0 - sigma_t;
        let alpha_s0 = 1.0 - sigma_s0;
        let lam_t = alpha_t.ln() - sigma_t.ln();
        let lam_s0 = alpha_s0.ln() - sigma_s0.ln();
        let h = lam_t - lam_s0;
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let b_h = h_phi_1; // bh2
        let s_ratio = sigma_t / sigma_s0;
        let c0 = alpha_t * h_phi_1;
        let n = sample.len();
        let mut out = vec![0.0f32; n];

        if order == 1 {
            for i in 0..n {
                out[i] = (s_ratio * sample[i] as f64 - c0 * m0[i] as f64) as f32;
            }
        } else {
            assert_eq!(order, 2, "only order 1 or 2 supported");
            let si = self.step_index - 1;
            let mi = self.model_outputs[self.solver_order - 2].as_ref().unwrap();
            let sigma_si = self.sigmas[si] as f64;
            let alpha_si = 1.0 - sigma_si;
            let lam_si = alpha_si.ln() - sigma_si.ln();
            let rk = (lam_si - lam_s0) / h;
            let cb = alpha_t * b_h * 0.5;
            for i in 0..n {
                let m0v = m0[i] as f64;
                let d1 = (mi[i] as f64 - m0v) / rk;
                out[i] = (s_ratio * sample[i] as f64 - c0 * m0v - cb * d1) as f32;
            }
        }
        out
    }

    pub fn step(&mut self, model_output: &[f32], sample: &[f32]) -> Vec<f32> {
        let model_conv = self.convert_model_output(model_output, sample);
        let cur_sample = if self.step_index > 0 {
            if let Some(ref last) = self.last_sample {
                self.uni_c_bh2(&model_conv, last, sample, self.this_order)
            } else {
                sample.to_vec()
            }
        } else {
            sample.to_vec()
        };

        for i in 0..self.solver_order - 1 {
            self.model_outputs[i] = self.model_outputs[i + 1].take();
        }
        self.model_outputs[self.solver_order - 1] = Some(model_conv);

        let order_cap = if self.lower_order_final {
            self.solver_order.min(self.timesteps.len() - self.step_index)
        } else {
            self.solver_order
        };
        self.this_order = order_cap.min(self.lower_order_nums + 1);
        assert!(self.this_order > 0);

        self.last_sample = Some(cur_sample.clone());
        let prev = self.uni_p_bh2(&cur_sample, self.this_order);

        if self.lower_order_nums < self.solver_order {
            self.lower_order_nums += 1;
        }
        self.step_index += 1;
        prev
    }
}

/// ElementWiseFourierEmbed(dim=128, in_pixels=False, temperature=10000.0) -> [L, 96] (`sin[3*16] | cos[3*16]`).
pub fn fourier_embed_coords(coords: &[[f32; 9]]) -> Vec<f32> {
    let num_bands = HEAD_DIM_ROPE / 8; // 16
    let bands: Vec<f64> = (0..num_bands)
        .map(|i| 1.0 / 10000.0f64.powf(i as f64 / num_bands as f64))
        .collect();
    let out_dim = num_bands * 6; // 96
    let mut out = vec![0.0f32; coords.len() * out_dim];
    for (row_i, c) in coords.iter().enumerate() {
        let mut xyz = [c[0] as f64, c[1] as f64, c[2] as f64];
        let sizes = [c[3] as f64, c[4] as f64, c[5] as f64];
        let refs = [c[6] as f64, c[7] as f64, c[8] as f64];
        let mut scales = [0.0f64; 3];
        for ax in 0..3 {
            scales[ax] = if refs[ax] == 1.0 && sizes[ax] == 1.0 {
                1.0
            } else {
                (refs[ax] - 1.0) / (sizes[ax] - 1.0)
            };
            if ax > 0 {
                xyz[ax] -= (sizes[ax] - 1.0) / 2.0; // center h, w only!
            }
        }
        let base = row_i * out_dim;
        for ax in 0..3 {
            for b in 0..num_bands {
                let ang = xyz[ax] * scales[ax] * bands[b];
                let idx_s = base + ax * num_bands + b;
                out[idx_s] = ang.sin() as f32;
                out[idx_s + 3 * num_bands] = ang.cos() as f32;
            }
        }
    }
    out
}

/// sinusoidal_embedding_1d(dim=64, position=t_norm) where position is multiplied by 1000.0.
pub fn sinusoidal_time_emb(raw_t: &[f32]) -> Vec<f32> {
    let half = TIME_CHANNEL_DIM / 2;
    let ln10k = 10000.0f64.ln();
    let freqs: Vec<f64> = (0..half).map(|i| (-ln10k * i as f64 / half as f64).exp()).collect();
    let mut out = vec![0.0f32; raw_t.len() * TIME_CHANNEL_DIM];
    for (i, &rv) in raw_t.iter().enumerate() {
        let pos = (rv as f64) * 1000.0;
        let base = i * TIME_CHANNEL_DIM;
        for j in 0..half {
            let ang = pos * freqs[j];
            out[base + j] = ang.cos() as f32;
            out[base + half + j] = ang.sin() as f32;
        }
    }
    out
}

#[derive(Clone)]
pub struct Magi2Inputs {
    pub vt: usize,
    pub vh: usize,
    pub vw: usize,
    pub audio_len: usize,
    pub txt_feat: Vec<f32>,      // [txt_len, 5120]
    pub txt_len: usize,
    pub null_txt_feat: Vec<f32>, // [null_len, 5120]
    pub null_len: usize,
    pub ref_feat: Option<Vec<f32>>,    // [ref_h * ref_w, 48] (channel-last!)
    pub ref_h: usize,
    pub ref_w: usize,
    pub ref_special: Option<Vec<f32>>, // [5120]
}

pub struct PackedSlices {
    pub cond_vid_start: usize,
    pub cond_aud_start: usize,
    pub uncond_vid_start: usize,
    pub uncond_aud_start: usize,
    pub n_vid: usize,
    pub n_aud: usize,
}

/// Pack `[cond, uncond]` matching `Magi2PreviewSampler.prepare_model_input` + `Magi2DataProxy.process_input`.
pub fn pack_step(
    inp: &Magi2Inputs,
    lat_v: &[f32], // [48, vt, vh, vw] (B=1 C,T,H,W)
    lat_a: &[f32], // [audio_len, 64]
    t_val: i64,
    use_ref_for_uncond: bool,
) -> (StepPack, PackedSlices) {
    let n_vid = inp.vt * inp.vh * inp.vw;
    let n_aud = inp.audio_len;
    let t_norm = (t_val as f32) / 1000.0;

    // Convert latent_video [48, vt, vh, vw] -> [vt*vh*vw, 48]
    let mut vid_tok = vec![0.0f32; n_vid * VIDEO_CHANNELS];
    for c in 0..VIDEO_CHANNELS {
        for idx in 0..n_vid {
            vid_tok[idx * VIDEO_CHANNELS + c] = lat_v[c * n_vid + idx];
        }
    }

    let mut x_raw: Vec<f32> = Vec::new();
    let mut mod_map: Vec<i32> = Vec::new();
    let mut coords: Vec<[f32; 9]> = Vec::new();
    let mut raw_t: Vec<f32> = Vec::new();
    let mut cu_seqlens = vec![0usize];
    let mut vid_starts = [0usize; 2];
    let mut aud_starts = [0usize; 2];

    for branch in 0..2 {
        let start = mod_map.len();
        vid_starts[branch] = start;
        // video tokens
        for i in 0..n_vid {
            let mut row = [0.0f32; TEXT_CHANNELS];
            row[..VIDEO_CHANNELS].copy_from_slice(&vid_tok[i * VIDEO_CHANNELS..(i + 1) * VIDEO_CHANNELS]);
            x_raw.extend_from_slice(&row);
            mod_map.push(0);
            raw_t.push(t_norm);
        }
        for ti in 0..inp.vt {
            for hi in 0..inp.vh {
                for wi in 0..inp.vw {
                    coords.push([ti as f32, hi as f32, wi as f32, inp.vt as f32, inp.vh as f32, inp.vw as f32, inp.vt as f32, inp.vh as f32, inp.vw as f32]);
                }
            }
        }
        // audio tokens
        aud_starts[branch] = mod_map.len();
        let magic_audio_ref_t = (n_aud - 1) / 8 + 1;
        for i in 0..n_aud {
            let mut row = [0.0f32; TEXT_CHANNELS];
            row[..AUDIO_CHANNELS].copy_from_slice(&lat_a[i * AUDIO_CHANNELS..(i + 1) * AUDIO_CHANNELS]);
            x_raw.extend_from_slice(&row);
            mod_map.push(1);
            raw_t.push(t_norm);
            coords.push([i as f32, 0.0, 0.0, n_aud as f32, 1.0, 1.0, magic_audio_ref_t as f32, 1.0, 1.0]);
        }
        // text tokens (cond vs uncond)
        let (tbuf, tlen) = if branch == 0 {
            (&inp.txt_feat, inp.txt_len)
        } else {
            (&inp.null_txt_feat, inp.null_len)
        };
        for i in 0..tlen {
            x_raw.extend_from_slice(&tbuf[i * TEXT_CHANNELS..(i + 1) * TEXT_CHANNELS]);
            mod_map.push(2);
            raw_t.push(0.0);
            coords.push([i as f32 - tlen as f32, 0.0, 0.0, tlen as f32, 1.0, 1.0, 1.0, 1.0, 1.0]);
        }
        // ref image (optional)
        if let (Some(ref rf), Some(ref sp)) = (&inp.ref_feat, &inp.ref_special) {
            let n_ref = inp.ref_h * inp.ref_w;
            let t_off = (inp.vt + 2) as f32;
            // special token -> TEXT(2)
            x_raw.extend_from_slice(sp);
            mod_map.push(2);
            raw_t.push(0.0);
            coords.push([t_off, -1.0, -1.0, 1.0, inp.ref_h as f32, inp.ref_w as f32, 1.0, inp.ref_h as f32, inp.ref_w as f32]);
            // patch tokens -> VIDEO(0)
            for ri in 0..n_ref {
                let mut row = [0.0f32; TEXT_CHANNELS];
                if branch == 0 || use_ref_for_uncond {
                    row[..VIDEO_CHANNELS].copy_from_slice(&rf[ri * VIDEO_CHANNELS..(ri + 1) * VIDEO_CHANNELS]);
                }
                x_raw.extend_from_slice(&row);
                mod_map.push(0);
                raw_t.push(0.0);
            }
            for hi in 0..inp.ref_h {
                for wi in 0..inp.ref_w {
                    coords.push([t_off, hi as f32, wi as f32, 1.0, inp.ref_h as f32, inp.ref_w as f32, 1.0, inp.ref_h as f32, inp.ref_w as f32]);
                }
            }
        }
        cu_seqlens.push(mod_map.len());
    }
    let s_tot = mod_map.len();
    let rope = fourier_embed_coords(&coords);
    let time_tok = sinusoidal_time_emb(&raw_t);
    let meta = StepPackMeta {
        s_tot,
        cu_seqlens,
        rope_dim: (HEAD_DIM_ROPE / 8) * 6,
        time_dim: TIME_CHANNEL_DIM,
    };
    let pack = StepPack { meta, x_raw, mod_map, time_tok, rope };
    let slices = PackedSlices {
        cond_vid_start: vid_starts[0],
        cond_aud_start: aud_starts[0],
        uncond_vid_start: vid_starts[1],
        uncond_aud_start: aud_starts[1],
        n_vid,
        n_aud,
    };
    (pack, slices)
}

/// Depack `[s_tot, 64]` -> CFG-combined video velocity `[48, vt, vh, vw]` and audio velocity `[audio_len, 64]`.
pub fn depack_and_cfg(out: &[f32], sl: &PackedSlices, video_cfg: f32, audio_cfg: f32) -> (Vec<f32>, Vec<f32>) {
    let mut v_vel = vec![0.0f32; VIDEO_CHANNELS * sl.n_vid];
    for i in 0..sl.n_vid {
        let cb = (sl.cond_vid_start + i) * 64;
        let ub = (sl.uncond_vid_start + i) * 64;
        for c in 0..VIDEO_CHANNELS {
            let vc = out[cb + c];
            let vu = out[ub + c];
            v_vel[c * sl.n_vid + i] = vu + video_cfg * (vc - vu);
        }
    }
    let mut a_vel = vec![0.0f32; sl.n_aud * AUDIO_CHANNELS];
    for i in 0..sl.n_aud {
        let cb = (sl.cond_aud_start + i) * 64;
        let ub = (sl.uncond_aud_start + i) * 64;
        for c in 0..AUDIO_CHANNELS {
            let ac = out[cb + c];
            let au = out[ub + c];
            a_vel[i * AUDIO_CHANNELS + c] = au + audio_cfg * (ac - au);
        }
    }
    (v_vel, a_vel)
}

#[derive(Serialize, Deserialize)]
pub struct Magi2Checkpoint {
    pub step_done: usize,
    pub steps: usize,
    pub shift: f32,
    pub seed: u64,
    pub vt: usize,
    pub vh: usize,
    pub vw: usize,
    pub audio_len: usize,
    pub lat_v: Vec<f32>,
    pub lat_a: Vec<f32>,
    pub v_sched: FlowUniPc,
    pub a_sched: FlowUniPc,
}

/// Atomic checkpoint write: `tmp -> fsync -> rename`.
pub fn save_ckpt_atomic(path: &Path, ckpt: &Magi2Checkpoint) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_vec(ckpt)?;
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&data)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn load_ckpt(path: &Path) -> Result<Magi2Checkpoint> {
    let mut buf = Vec::new();
    File::open(path)?.read_to_end(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}

pub fn write_f32_atomic(path: &Path, data: &[f32]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("f32.tmp");
    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub fn read_f32_vec(path: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(path)?;
    if b.len() % 4 != 0 {
        bail!("non-4-aligned f32 file: {}", path.display());
    }
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

/// Write `h3-edl-v1`-compatible intermediate metadata manifest alongside saved latents.
pub fn write_edl_v1(
    dir: &Path,
    steps: usize,
    shift: f32,
    seed: u64,
    vt: usize,
    vh: usize,
    vw: usize,
    audio_len: usize,
    video_cfg: f32,
    audio_cfg: f32,
    wdown_mode: &str,
    elapsed_s: f64,
) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let edl = serde_json::json!({
        "schema": "h3-edl-v1",
        "arch": "magi2-preview-w4a4",
        "steps": steps,
        "shift": shift,
        "seed": seed,
        "video_latent_shape": [1, VIDEO_CHANNELS, vt, vh, vw],
        "audio_latent_shape": [1, audio_len, AUDIO_CHANNELS],
        "video_cfg": video_cfg,
        "audio_cfg": audio_cfg,
        "wdown_mode": wdown_mode,
        "latent_video_f32": dir.join("latent_video.f32").to_string_lossy(),
        "latent_audio_f32": dir.join("latent_audio.f32").to_string_lossy(),
        "elapsed_s": elapsed_s,
    });
    let p = dir.join("magi2.edl.json");
    let tmp = p.with_extension("json.tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(&serde_json::to_vec_pretty(&edl)?)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, &p)?;
    Ok(())
}
