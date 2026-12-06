//! Flow-matching schedule and samplers (ComfyUI `simple` scheduler over `ModelSamplingAV`,
//! `euler` and `res_multistep`).

use anyhow::Result;
use candle_core::Tensor;

use crate::dit::{Dit, DitRun};
use crate::inpaint::Inpaint;

pub fn time_snr_shift(alpha: f64, t: f64) -> f64 {
    if alpha == 1.0 {
        return t;
    }
    alpha * t / (1.0 + (alpha - 1.0) * t)
}

/// ComfyUI `simple` scheduler on the shifted 1000-step flow grid; ends with 0.
pub fn simple_sigmas(shift: f64, steps: usize) -> Vec<f64> {
    let n = 1000usize;
    let table: Vec<f64> = (1..=n).map(|i| time_snr_shift(shift, i as f64 / n as f64)).collect();
    let ss = n as f64 / steps as f64;
    let mut s: Vec<f64> = (0..steps).map(|x| table[n - 1 - (x as f64 * ss) as usize]).collect();
    s.push(0.0);
    s
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Sampler {
    Euler,
    ResMultistep,
}

/// Run the sampler over the packed (video, carried audio) latent. `on_step(i, n)` is called
/// after each step.
pub fn sample(dit: &Dit, run: &DitRun, xv: Tensor, xa: Tensor, sigmas: &[f64], sampler: Sampler, inpaint: Option<&Inpaint>, on_step: impl FnMut(usize, usize) -> Result<()>) -> Result<(Tensor, Tensor)> {
    let s = sample_denoised(dit, run, xv, xa, sigmas, sampler, inpaint, on_step)?;
    Ok((s.xv, s.xa))
}

/// What a sampler run ends with: the final latents and the last denoised (x0) prediction. For a
/// schedule that ends above 0 (the first half of a two-pass run) the prediction is the clean estimate
/// worth carrying on, like ComfyUI's `SamplerCustomAdvanced` `denoised_output`.
pub struct Sampled {
    pub xv: Tensor,
    pub xa: Tensor,
    pub denoised_v: Tensor,
    pub denoised_a: Tensor,
}

/// [`sample`], also returning the last denoised prediction. With `inpaint`, kept regions of a source are injected
/// before each model call and restored in its prediction (ComfyUI's `KSamplerX0Inpaint`).
#[allow(clippy::too_many_arguments)]
pub fn sample_denoised(
    dit: &Dit,
    run: &DitRun,
    mut xv: Tensor,
    mut xa: Tensor,
    sigmas: &[f64],
    sampler: Sampler,
    inpaint: Option<&Inpaint>,
    mut on_step: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Sampled> {
    let mut old: Option<(Tensor, Tensor)> = None;
    let mut old_sigma_down: Option<f64> = None;
    let n = sigmas.len() - 1;
    let mut last: Option<(Tensor, Tensor)> = None;
    for i in 0..n {
        if let Ok(sched) = std::env::var("H3_ATTN_SCHEDULE") {
            if sched == "def107" || sched == "hybrid_def107" || sched == "def107_fusion" {
                if i == 0 {
                    std::env::remove_var("H3_DEF107_ANCHOR");
                    println!("[sampling] Step {}/{}: Full Dense FA-2 (Global Semantic Lock-in)", i + 1, n);
                } else {
                    let dyn_anchor = run.anchor_len();
                    let anchor_len = if let Ok(force) = std::env::var("H3_FORCE_ANCHOR_LEN") {
                        force.parse::<usize>().unwrap_or(dyn_anchor)
                    } else if let Ok(val) = std::env::var("H3_GLOBAL_ANCHOR_LEN") {
                        if val == "auto" {
                            dyn_anchor
                        } else {
                            val.parse::<usize>().unwrap_or(dyn_anchor)
                        }
                    } else {
                        dyn_anchor
                    };
                    let win_size = std::env::var("H3_WINDOW_SIZE").unwrap_or_else(|_| "8192".to_string());
                    let def107_cfg = format!("{},{}", anchor_len, win_size);
                    std::env::set_var("H3_DEF107_ANCHOR", &def107_cfg);
                    println!("[sampling] Step {}/{}: DEF-107/109 Dynamic Fusion FA-2 (Anchor={}, Window={}, dyn_calc={})", i + 1, n, anchor_len, win_size, dyn_anchor);
                }
            }
        }
        let (s, s_next) = (sigmas[i], sigmas[i + 1]);
        let (ov, oa, dv, da);
        let (sv, sa) = (dit.cfg.shift_video, dit.cfg.shift_audio);
        match inpaint {
            None => {
                (ov, oa) = dit.forward_sampler(run, &xv, &xa, s, sampler)?;
                let euler = sampler == Sampler::Euler || s_next == 0.0 || old.is_none();
                if euler {
                    let sigma_a = crate::dit::time_shift_sigma(s, sv, sa);
                    dv = (&xv - (&ov * s)?)?;
                    da = (&xa - (&oa * sigma_a)?)?;
                } else {
                    dv = (&xv - (&ov * s)?)?;
                    da = (&xa - (&oa * s)?)?;
                }
            }
            Some(ip) => {
                let (iv, ia) = ip.inject(&xv, &xa, s)?;
                let (fv, fa) = dit.forward_sampler(run, &iv, &ia, s, sampler)?;
                let (mv, ma) = ip.merge(&(&iv - (&fv * s)?)?, &(&ia - (&fa * s)?)?)?;
                // the update follows the restored prediction: d = (x - denoised) / sigma
                ov = ((&xv - &mv)? / s)?;
                oa = ((&xa - &ma)? / s)?;
                dv = mv;
                da = ma;
            }
        }
        let euler = sampler == Sampler::Euler || s_next == 0.0 || old.is_none();
        if euler {
            let sigma_a = crate::dit::time_shift_sigma(s, sv, sa);
            let sigma_a_next = if s_next == 0.0 { 0.0 } else { crate::dit::time_shift_sigma(s_next, sv, sa) };
            xv = (&xv + (&ov * (s_next - s))?)?;
            xa = (&xa + (&oa * (sigma_a_next - sigma_a))?)?;
        } else {
            let tf = |x: f64| -x.ln();
            let (t, t_old, t_next, t_prev) = (tf(s), tf(old_sigma_down.unwrap()), tf(s_next), tf(sigmas[i - 1]));
            let h = t_next - t;
            let c2 = (t_prev - t_old) / h;
            let phi1 = (-h).exp_m1() / -h;
            let phi2 = (phi1 - 1.0) / -h;
            let nz = |v: f64| if v.is_nan() { 0.0 } else { v };
            let (b1, b2) = (nz(phi1 - phi2 / c2), nz(phi2 / c2));
            let (odv, oda) = old.as_ref().unwrap();
            let e = (-h).exp();
            xv = ((&xv * e)? + ((&dv * (h * b1))? + (odv * (h * b2))?)?)?;
            xa = ((&xa * e)? + ((&da * (h * b1))? + (oda * (h * b2))?)?)?;
        }
        if { static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *ON.get_or_init(|| std::env::var("H3_NAN_CHECK").map(|v| v == "1").unwrap_or(false)) } {
            let stats = |name: &str, t: &Tensor| -> Result<usize> {
                let v = t.to_dtype(candle_core::DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let nans = v.iter().filter(|x| !x.is_finite()).count();
                let rms = (v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / v.len().max(1) as f64).sqrt();
                println!("[NAN_CHECK step={i} s={s:.5} -> {s_next:.5}] {name}: rms={rms:.5} non_finite={nans}/{}", v.len());
                Ok(nans)
            };
            let n1 = stats("ov", &ov)?;
            let n2 = stats("oa", &oa)?;
            let n3 = stats("xv", &xv)?;
            let n4 = stats("xa", &xa)?;
            if n1 + n2 + n3 + n4 > 0 {
                anyhow::bail!("H3_NAN_CHECK aborted at step {i} (s={s:.5})");
            }
        }
        old = Some((dv.clone(), da.clone()));
        last = Some((dv, da));
        old_sigma_down = Some(s_next);
        on_step(i + 1, n)?;
        crate::dit::prof::dump();
        crate::p3_shadow::p3_shadow_log_step(i);
    }
    let (denoised_v, mut denoised_a) = last.ok_or_else(|| anyhow::anyhow!("sigma schedule needs at least 2 values"))?;
    if sampler == Sampler::ResMultistep {
        let scale = dit.audio_scale();
        denoised_a = (denoised_a / scale)?;
        xa = (xa / scale)?;
    }
    Ok(Sampled { xv, xa, denoised_v, denoised_a })
}
