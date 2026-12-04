//! Unified Multi-Model Audio VAE (MiniMax H3 BigVGAN 32 kHz + LTX-2.5 CausalAudioAutoencoder & VocoderWithBWE 48 kHz).
//! Supports per-device execution on both CPU and CUDA via `.to_device(&dev)` or `AudioVae::load(path, &dev)`.

use anyhow::Result;
use candle_core::{DType, Device, Tensor};

use crate::dit::log;
use crate::kernels;
use crate::ops;
use crate::weights::SafeFile;

// ----------------------------------------------------------------------------------------------
// Shared BigVGAN primitives (H3 + LTX-2.5 Vocoder/BWE)

struct Act {
    up: Tensor,
    down: Tensor,
    alpha: Tensor,
    beta: Tensor,
}

impl Act {
    fn load(f: &SafeFile, p: &str, dev: &Device) -> Result<Self> {
        let l = |n: &str| f.load_as(&format!("{p}.{n}"), dev, DType::F32);
        Ok(Self {
            up: l("upsample.filter")?,
            down: l("downsample.lowpass.filter")?,
            alpha: l("act.alpha")?,
            beta: l("act.beta")?,
        })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(kernels::act1d(x, &self.up, &self.down, &self.alpha, &self.beta)?)
    }
    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            up: self.up.to_device(dev)?,
            down: self.down.to_device(dev)?,
            alpha: self.alpha.to_device(dev)?,
            beta: self.beta.to_device(dev)?,
        })
    }
}

struct Conv1 {
    w: Tensor,
    b: Option<Tensor>,
    pad: usize,
    dil: usize,
}

impl Conv1 {
    fn load(f: &SafeFile, p: &str, dev: &Device, dil: usize) -> Result<Self> {
        let w = f.load_as(&format!("{p}.weight"), dev, DType::F32)?;
        let k = w.dim(2)?;
        let b = if f.has(&format!("{p}.bias")) {
            Some(f.load_as(&format!("{p}.bias"), dev, DType::F32)?)
        } else {
            None
        };
        Ok(Self { w, b, pad: (k * dil - dil) / 2, dil })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv1d(&self.w, self.pad, 1, self.dil, 1)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(&b.reshape((1, (), 1))?)?,
            None => y,
        })
    }
    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            w: self.w.to_device(dev)?,
            b: match &self.b {
                Some(b) => Some(b.to_device(dev)?),
                None => None,
            },
            pad: self.pad,
            dil: self.dil,
        })
    }
}

struct AmpBlock {
    convs1: Vec<Conv1>,
    convs2: Vec<Conv1>,
    acts: Vec<Act>,
}

impl AmpBlock {
    fn to_device(&self, dev: &Device) -> Result<Self> {
        let convs1 = self.convs1.iter().map(|c| c.to_device(dev)).collect::<Result<Vec<_>>>()?;
        let convs2 = self.convs2.iter().map(|c| c.to_device(dev)).collect::<Result<Vec<_>>>()?;
        let acts = self.acts.iter().map(|a| a.to_device(dev)).collect::<Result<Vec<_>>>()?;
        Ok(Self { convs1, convs2, acts })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for k in 0..self.convs1.len() {
            let xt = self.acts[2 * k].fwd(&h)?;
            let xt = self.convs1[k].fwd(&xt)?;
            let xt = self.acts[2 * k + 1].fwd(&xt)?;
            let xt = self.convs2[k].fwd(&xt)?;
            h = (xt + h)?;
        }
        Ok(h)
    }
}

// ----------------------------------------------------------------------------------------------
// MiniMax H3 BigVGAN Decoder

pub struct H3AudioVae {
    dev: Device,
    mean: Tensor,
    std: Tensor,
    dec_in: Conv1,
    conv_pre: Conv1,
    ups: Vec<(Tensor, Tensor, usize, usize)>,
    res: Vec<AmpBlock>,
    act_post: Act,
    conv_post: Conv1,
    pub sample_rate: u32,
}

impl H3AudioVae {
    fn load(f: &SafeFile, dev: &Device) -> Result<Self> {
        let l = |n: &str| f.load_as(n, dev, DType::F32);
        let rates = [5usize, 5, 2, 2, 2, 2, 2];
        let kernels_ = [9usize, 9, 4, 4, 4, 4, 4];
        let mut ups = vec![];
        for (i, (&u, &k)) in rates.iter().zip(&kernels_).enumerate() {
            let p = format!("decoder.ups.{i}.0");
            ups.push((l(&format!("{p}.weight"))?, l(&format!("{p}.bias"))?, u, (k - u) / 2));
        }
        let ks = [3usize, 7, 11];
        let mut res = vec![];
        for i in 0..rates.len() * ks.len() {
            let p = format!("decoder.resblocks.{i}");
            let mut b = AmpBlock { convs1: vec![], convs2: vec![], acts: vec![] };
            for (j, d) in [1usize, 3, 5].into_iter().enumerate() {
                b.convs1.push(Conv1::load(f, &format!("{p}.convs1.{j}"), dev, d)?);
                b.convs2.push(Conv1::load(f, &format!("{p}.convs2.{j}"), dev, 1)?);
            }
            for j in 0..6 {
                b.acts.push(Act::load(f, &format!("{p}.activations.{j}"), dev)?);
            }
            res.push(b);
        }
        let sr = f
            .metadata
            .get("minimax_h3_audio_vae")
            .and_then(|m| serde_json::from_str::<serde_json::Value>(m).ok())
            .and_then(|v| v["sample_rate"].as_u64())
            .unwrap_or(32000) as u32;
        log::info(&format!("audio VAE: H3 BigVGAN decoder, {sr} Hz stereo"));
        Ok(Self {
            dev: dev.clone(),
            mean: l("latents_mean")?.reshape((1, 32, 1))?,
            std: l("latents_std")?.reshape((1, 32, 1))?,
            dec_in: Conv1::load(f, "dec_in_proj", dev, 1)?,
            conv_pre: Conv1::load(f, "decoder.conv_pre", dev, 1)?,
            ups,
            res,
            act_post: Act::load(f, "decoder.activation_post", dev)?,
            conv_post: Conv1::load(f, "decoder.conv_post", dev, 1)?,
            sample_rate: sr,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        let mut ups = Vec::with_capacity(self.ups.len());
        for (w, b, stride, pad) in &self.ups {
            ups.push((w.to_device(dev)?, b.to_device(dev)?, *stride, *pad));
        }
        let res = self.res.iter().map(|b| b.to_device(dev)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dev: dev.clone(),
            mean: self.mean.to_device(dev)?,
            std: self.std.to_device(dev)?,
            dec_in: self.dec_in.to_device(dev)?,
            conv_pre: self.conv_pre.to_device(dev)?,
            ups,
            res,
            act_post: self.act_post.to_device(dev)?,
            conv_post: self.conv_post.to_device(dev)?,
            sample_rate: self.sample_rate,
        })
    }

    fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let z = z.to_device(&self.dev)?.to_dtype(DType::F32)?;
        let (_, c, s, t) = z.dims4()?;
        let z = z.permute((0, 2, 1, 3))?.reshape((s, c, t))?.contiguous()?;
        let z = z.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        let mut x = self.conv_pre.fwd(&self.dec_in.fwd(&z)?)?;
        for (i, (w, b, stride, pad)) in self.ups.iter().enumerate() {
            x = x
                .conv_transpose1d(w, *pad, 0, *stride, 1, 1)?
                .broadcast_add(&b.reshape((1, (), 1))?)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..3 {
                let h = self.res[i * 3 + j].fwd(&x)?;
                acc = Some(match acc {
                    None => h,
                    Some(a) => (a + h)?,
                });
            }
            x = (acc.unwrap() / 3.0)?;
        }
        let x = self.conv_post.fwd(&self.act_post.fwd(&x)?)?.clamp(-1.0, 1.0)?;
        Ok(x.reshape((s, ()))?.to_device(&Device::Cpu)?)
    }
}

// ----------------------------------------------------------------------------------------------
// LTX-2.5 CausalAudioAutoencoder Decoder + VocoderWithBWE (48 kHz stereo)

fn pixel_norm_dim1(x: &Tensor, eps: f64) -> Result<Tensor> {
    let denom = (x.sqr()?.mean_keepdim(1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&denom)?)
}

/// Height-causal 2D convolution (axis 2 = time gets `(k_h - 1, 0)` left-only padding; axis 3 = mel gets centered).
struct CausalConv2d {
    w: Tensor,
    b: Option<Tensor>,
    pad: (usize, usize, usize, usize), // (w_left, w_right, h_top, h_bottom)
}

impl CausalConv2d {
    fn load(f: &SafeFile, p: &str, dev: &Device) -> Result<Self> {
        let w = f.load_as(&format!("{p}.conv.weight"), dev, DType::F32)?;
        let (_, _, kh, kw) = w.dims4()?;
        let b = if f.has(&format!("{p}.conv.bias")) {
            Some(f.load_as(&format!("{p}.conv.bias"), dev, DType::F32)?)
        } else {
            None
        };
        let ph = kh - 1;
        let pw = kw - 1;
        Ok(Self {
            w,
            b,
            pad: (pw / 2, pw - pw / 2, ph, 0),
        })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (wl, wr, ht, hb) = self.pad;
        let mut h = x.clone();
        if wl > 0 || wr > 0 {
            h = h.pad_with_zeros(3, wl, wr)?;
        }
        if ht > 0 || hb > 0 {
            h = h.pad_with_zeros(2, ht, hb)?;
        }
        let y = h.conv2d(&self.w, 0, 1, 1, 1)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(&b.reshape((1, (), 1, 1))?)?,
            None => y,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            w: self.w.to_device(dev)?,
            b: match &self.b {
                Some(b) => Some(b.to_device(dev)?),
                None => None,
            },
            pad: self.pad,
        })
    }
}

struct AudioResBlock2d {
    conv1: CausalConv2d,
    conv2: CausalConv2d,
    shortcut: Option<CausalConv2d>,
}

impl AudioResBlock2d {
    fn load(f: &SafeFile, p: &str, dev: &Device) -> Result<Self> {
        let sc = if f.has(&format!("{p}.nin_shortcut.conv.weight")) {
            Some(CausalConv2d::load(f, &format!("{p}.nin_shortcut"), dev)?)
        } else {
            None
        };
        Ok(Self {
            conv1: CausalConv2d::load(f, &format!("{p}.conv1"), dev)?,
            conv2: CausalConv2d::load(f, &format!("{p}.conv2"), dev)?,
            shortcut: sc,
        })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let h = ops::silu(&pixel_norm_dim1(x, 1e-6)?)?;
        let h = self.conv1.fwd(&h)?;
        let h = ops::silu(&pixel_norm_dim1(&h, 1e-6)?)?;
        let h = self.conv2.fwd(&h)?;
        let sc = match &self.shortcut {
            Some(s) => s.fwd(x)?,
            None => x.clone(),
        };
        Ok((sc + h)?)
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(Self {
            conv1: self.conv1.to_device(dev)?,
            conv2: self.conv2.to_device(dev)?,
            shortcut: match &self.shortcut {
                Some(s) => Some(s.to_device(dev)?),
                None => None,
            },
        })
    }
}

struct CausalUpLevel {
    blocks: Vec<AudioResBlock2d>,
    upsample_conv: Option<CausalConv2d>,
}

impl CausalUpLevel {
    fn fwd(&self, mut x: Tensor) -> Result<Tensor> {
        for b in &self.blocks {
            x = b.fwd(&x)?;
        }
        if let Some(conv) = &self.upsample_conv {
            let (b, c, h, w) = x.dims4()?;
            x = x
                .unsqueeze(3)?
                .expand((b, c, h, 2, w))?
                .reshape((b, c, 2 * h, w))?
                .unsqueeze(4)?
                .expand((b, c, 2 * h, w, 2))?
                .reshape((b, c, 2 * h, 2 * w))?;
            x = conv.fwd(&x)?;
            let h2 = x.dim(2)?;
            if h2 > 1 {
                x = x.narrow(2, 1, h2 - 1)?;
            }
        }
        Ok(x)
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        let blocks = self.blocks.iter().map(|b| b.to_device(dev)).collect::<Result<Vec<_>>>()?;
        let upsample_conv = match &self.upsample_conv {
            Some(c) => Some(c.to_device(dev)?),
            None => None,
        };
        Ok(Self { blocks, upsample_conv })
    }
}

struct LtxVocoderStage {
    conv_pre: Conv1,
    ups: Vec<(Tensor, Tensor, usize, usize)>,
    resblocks: Vec<AmpBlock>,
    act_post: Act,
    conv_post: Conv1,
    apply_final_clamp: bool,
}

impl LtxVocoderStage {
    fn load(
        f: &SafeFile,
        prefix: &str,
        rates: &[usize],
        kernels_: &[usize],
        apply_final_clamp: bool,
        dev: &Device,
    ) -> Result<Self> {
        let l = |n: &str| f.load_as(n, dev, DType::F32);
        let mut ups = Vec::with_capacity(rates.len());
        for (i, (&u, &k)) in rates.iter().zip(kernels_).enumerate() {
            let p = format!("{prefix}.ups.{i}");
            ups.push((l(&format!("{p}.weight"))?, l(&format!("{p}.bias"))?, u, (k - u) / 2));
        }
        let mut resblocks = Vec::with_capacity(rates.len() * 3);
        for i in 0..rates.len() * 3 {
            let p = format!("{prefix}.resblocks.{i}");
            let mut convs1 = Vec::with_capacity(3);
            let mut convs2 = Vec::with_capacity(3);
            let mut acts = Vec::with_capacity(6);
            for (j, d) in [1usize, 3, 5].into_iter().enumerate() {
                convs1.push(Conv1::load(f, &format!("{p}.convs1.{j}"), dev, d)?);
                convs2.push(Conv1::load(f, &format!("{p}.convs2.{j}"), dev, 1)?);
                acts.push(Act::load(f, &format!("{p}.acts1.{j}"), dev)?);
                acts.push(Act::load(f, &format!("{p}.acts2.{j}"), dev)?);
            }
            resblocks.push(AmpBlock { convs1, convs2, acts });
        }
        Ok(Self {
            conv_pre: Conv1::load(f, &format!("{prefix}.conv_pre"), dev, 1)?,
            ups,
            resblocks,
            act_post: Act::load(f, &format!("{prefix}.act_post"), dev)?,
            conv_post: Conv1::load(f, &format!("{prefix}.conv_post"), dev, 1)?,
            apply_final_clamp,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        let mut ups = Vec::with_capacity(self.ups.len());
        for (w, b, s, p) in &self.ups {
            ups.push((w.to_device(dev)?, b.to_device(dev)?, *s, *p));
        }
        let resblocks = self.resblocks.iter().map(|b| b.to_device(dev)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            conv_pre: self.conv_pre.to_device(dev)?,
            ups,
            resblocks,
            act_post: self.act_post.to_device(dev)?,
            conv_post: self.conv_post.to_device(dev)?,
            apply_final_clamp: self.apply_final_clamp,
        })
    }

    fn fwd(&self, mel: &Tensor) -> Result<Tensor> {
        let x_in = if mel.rank() == 4 {
            // [B, 2, F, T] -> cat stereo along channels [B, 128, T]
            let b0 = mel.narrow(1, 0, 1)?.squeeze(1)?;
            let b1 = mel.narrow(1, 1, 1)?.squeeze(1)?;
            Tensor::cat(&[&b0, &b1], 1)?
        } else {
            mel.clone()
        };
        let mut x = self.conv_pre.fwd(&x_in)?;
        for (i, (w, b, stride, pad)) in self.ups.iter().enumerate() {
            x = x
                .conv_transpose1d(w, *pad, 0, *stride, 1, 1)?
                .broadcast_add(&b.reshape((1, (), 1))?)?;
            let mut acc: Option<Tensor> = None;
            for j in 0..3 {
                let h = self.resblocks[i * 3 + j].fwd(&x)?;
                acc = Some(match acc {
                    None => h,
                    Some(a) => (a + h)?,
                });
            }
            x = (acc.unwrap() / 3.0)?;
        }
        x = self.conv_post.fwd(&self.act_post.fwd(&x)?)?;
        if self.apply_final_clamp {
            x = x.clamp(-1.0, 1.0)?;
        }
        Ok(x)
    }
}

pub struct Ltx25AudioVae {
    dev: Device,
    mean: Tensor,          // [128]
    std: Tensor,           // [128]
    conv_in: CausalConv2d,
    mid_block1: AudioResBlock2d,
    mid_block2: AudioResBlock2d,
    up_levels: Vec<CausalUpLevel>, // order: level 2, level 1, level 0
    conv_out: CausalConv2d,
    vocoder: LtxVocoderStage,
    bwe_generator: LtxVocoderStage,
    mel_basis: Tensor,     // [64, 257]
    forward_basis: Tensor, // [514, 1, 512]
    hann_filter: Tensor,   // [1, 1, 43]
    pub input_sr: u32,
    pub output_sr: u32,
    pub hop_length: usize,
    pub win_length: usize,
}

fn build_hann_upsample_filter(ratio: usize, dev: &Device) -> Result<Tensor> {
    let rolloff = 0.99f64;
    let lpf_width = 6.0f64;
    let width = 6usize; // ceil(6.0 / 0.99) = 7
    let _ = width;
    let w = (lpf_width / rolloff).ceil() as usize; // 7
    let k_size = 2 * w * ratio + 1; // 43
    let mut vals = Vec::with_capacity(k_size);
    for i in 0..k_size {
        let t = ((i as f64) / (ratio as f64) - (w as f64)) * rolloff;
        let tc = t.clamp(-lpf_width, lpf_width);
        let win = (tc * std::f64::consts::PI / lpf_width / 2.0).cos().powi(2);
        let sinc = if t.abs() < 1e-12 {
            1.0
        } else {
            let pt = std::f64::consts::PI * t;
            pt.sin() / pt
        };
        vals.push((sinc * win * rolloff / (ratio as f64)) as f32);
    }
    Ok(Tensor::from_vec(vals, (1, 1, k_size), dev)?)
}

impl Ltx25AudioVae {
    fn load(f: &SafeFile, dev: &Device) -> Result<Self> {
        let l = |n: &str| f.load_as(n, dev, DType::F32);
        let mut up_levels = Vec::with_capacity(3);
        for &level in &[2usize, 1, 0] {
            let mut blocks = Vec::with_capacity(3);
            for b in 0..3 {
                blocks.push(AudioResBlock2d::load(f, &format!("audio_vae.decoder.up.{level}.block.{b}"), dev)?);
            }
            let upsample_conv = if level != 0 {
                Some(CausalConv2d::load(f, &format!("audio_vae.decoder.up.{level}.upsample.conv"), dev)?)
            } else {
                None
            };
            up_levels.push(CausalUpLevel { blocks, upsample_conv });
        }
        let vocoder = LtxVocoderStage::load(
            f,
            "vocoder.vocoder",
            &[5, 2, 2, 2, 2, 2],
            &[11, 4, 4, 4, 4, 4],
            true,
            dev,
        )?;
        let bwe_generator = LtxVocoderStage::load(
            f,
            "vocoder.bwe_generator",
            &[6, 5, 2, 2, 2],
            &[12, 11, 4, 4, 4],
            false,
            dev,
        )?;
        log::info("audio VAE: LTX-2.5 CausalAudioAutoencoder + VocoderWithBWE (48 kHz stereo)");
        Ok(Self {
            dev: dev.clone(),
            mean: l("audio_vae.per_channel_statistics.mean-of-means")?,
            std: l("audio_vae.per_channel_statistics.std-of-means")?,
            conv_in: CausalConv2d::load(f, "audio_vae.decoder.conv_in", dev)?,
            mid_block1: AudioResBlock2d::load(f, "audio_vae.decoder.mid.block_1", dev)?,
            mid_block2: AudioResBlock2d::load(f, "audio_vae.decoder.mid.block_2", dev)?,
            up_levels,
            conv_out: CausalConv2d::load(f, "audio_vae.decoder.conv_out", dev)?,
            vocoder,
            bwe_generator,
            mel_basis: l("vocoder.mel_stft.mel_basis")?,
            forward_basis: l("vocoder.mel_stft.stft_fn.forward_basis")?,
            hann_filter: build_hann_upsample_filter(3, dev)?,
            input_sr: 16000,
            output_sr: 48000,
            hop_length: 80,
            win_length: 512,
        })
    }

    fn to_device(&self, dev: &Device) -> Result<Self> {
        let up_levels = self.up_levels.iter().map(|u| u.to_device(dev)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            dev: dev.clone(),
            mean: self.mean.to_device(dev)?,
            std: self.std.to_device(dev)?,
            conv_in: self.conv_in.to_device(dev)?,
            mid_block1: self.mid_block1.to_device(dev)?,
            mid_block2: self.mid_block2.to_device(dev)?,
            up_levels,
            conv_out: self.conv_out.to_device(dev)?,
            vocoder: self.vocoder.to_device(dev)?,
            bwe_generator: self.bwe_generator.to_device(dev)?,
            mel_basis: self.mel_basis.to_device(dev)?,
            forward_basis: self.forward_basis.to_device(dev)?,
            hann_filter: self.hann_filter.to_device(dev)?,
            input_sr: self.input_sr,
            output_sr: self.output_sr,
            hop_length: self.hop_length,
            win_length: self.win_length,
        })
    }

    fn resample_hann(&self, x: &Tensor) -> Result<Tensor> {
        // x: [B, C, T], replicate pad (7, 7), ratio=3, k=43, pad_left=42, pad_right=40
        let (_b, c, t) = x.dims3()?;
        let pad = 7usize;
        let head = x.narrow(2, 0, 1)?.repeat((1, 1, pad))?;
        let tail = x.narrow(2, t - 1, 1)?.repeat((1, 1, pad))?;
        let xp = Tensor::cat(&[&head, x, &tail], 2)?;
        let mut chs = Vec::with_capacity(c);
        for ci in 0..c {
            let sub = xp.narrow(1, ci, 1)?;
            let y = (sub.conv_transpose1d(&self.hann_filter, 0, 0, 3, 1, 1)? * 3.0)?;
            chs.push(y);
        }
        let cat = Tensor::cat(&chs, 1)?; // [B, C, L_up]
        let len = cat.dim(2)?;
        let pad_left = 42usize;
        let pad_right = 40usize;
        Ok(cat.narrow(2, pad_left, len - pad_left - pad_right)?)
    }

    fn compute_bwe_mel(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t) = x.dims3()?;
        let left_pad = self.win_length - self.hop_length; // 432
        let flat = x.reshape((b * c, 1, t))?.pad_with_zeros(2, left_pad, 0)?;
        let spec = flat.conv1d(&self.forward_basis, 0, self.hop_length, 1, 1)?; // [B*C, 514, T_fr]
        let n_freqs = spec.dim(1)? / 2;
        let t_fr = spec.dim(2)?;
        let real = spec.narrow(1, 0, n_freqs)?;
        let imag = spec.narrow(1, n_freqs, n_freqs)?;
        let mag = (real.sqr()? + imag.sqr()?)?.sqrt()?;
        let mel = self.mel_basis.broadcast_matmul(&mag)?; // [B*C, 64, T_fr]
        let log_mel = mel.clamp(1e-5f32, f32::MAX)?.log()?;
        Ok(log_mel.reshape((b, c, 64, t_fr))?)
    }

    fn decode(&self, z_in: &Tensor) -> Result<Tensor> {
        let mut z = z_in.to_device(&self.dev)?.to_dtype(DType::F32)?;
        if z.rank() == 3 {
            z = z.unsqueeze(0)?;
        }
        let (b, c, t_a, f) = z.dims4()?;
        // 1. Per-channel denormalize on [B, T_a, 128]
        let patched = z.permute((0, 2, 1, 3))?.reshape((b, t_a, c * f))?;
        let denorm = patched
            .broadcast_mul(&self.std.reshape((1, 1, c * f))?)?
            .broadcast_add(&self.mean.reshape((1, 1, c * f))?)?;
        let lat = denorm.reshape((b, t_a, c, f))?.permute((0, 2, 1, 3))?.contiguous()?;

        // 2. Causal 2D Decoder -> mel spectrogram [B, 2, T_a*4 - 3, 64]
        let mut h = self.conv_in.fwd(&lat)?;
        h = self.mid_block1.fwd(&h)?;
        h = self.mid_block2.fwd(&h)?;
        for up in &self.up_levels {
            h = up.fwd(h)?;
        }
        h = ops::silu(&pixel_norm_dim1(&h, 1e-6)?)?;
        let mut mel = self.conv_out.fwd(&h)?;

        let target_t = t_a * 4 - 3;
        let target_f = 64usize;
        let cur_t = mel.dim(2)?;
        let cur_f = mel.dim(3)?;
        mel = mel.narrow(2, 0, cur_t.min(target_t))?.narrow(3, 0, cur_f.min(target_f))?;
        if mel.dim(2)? < target_t {
            mel = mel.pad_with_zeros(2, 0, target_t - mel.dim(2)?)?;
        }
        if mel.dim(3)? < target_f {
            mel = mel.pad_with_zeros(3, 0, target_f - mel.dim(3)?)?;
        }

        // 3. Base Vocoder (16 kHz)
        let voc_in = mel.transpose(2, 3)?.contiguous()?; // [B, 2, 64, T_mel]
        let mut x_low = self.vocoder.fwd(&voc_in)?; // [B, 2, T_low]
        let t_low = x_low.dim(2)?;
        let t_out = t_low * (self.output_sr as usize) / (self.input_sr as usize);
        let rem = t_low % self.hop_length;
        if rem != 0 {
            x_low = x_low.pad_with_zeros(2, 0, self.hop_length - rem)?;
        }

        // 4. BWE stage (16 kHz -> 48 kHz)
        let bwe_mel = self.compute_bwe_mel(&x_low)?;
        let residual = self.bwe_generator.fwd(&bwe_mel)?;
        let skip = self.resample_hann(&x_low)?;
        let wav = (residual + skip)?.clamp(-1.0, 1.0)?.narrow(2, 0, t_out)?;
        Ok(wav.squeeze(0)?.to_device(&Device::Cpu)?)
    }
}

// ----------------------------------------------------------------------------------------------
// Public Unified Multi-Model AudioVae Wrapper

enum AudioVaeInner {
    H3(H3AudioVae),
    Ltx25(Box<Ltx25AudioVae>),
}

pub struct AudioVae {
    inner: AudioVaeInner,
    pub sample_rate: u32,
}

impl AudioVae {
    pub fn load(path: &str, dev: &Device) -> Result<Self> {
        let f = SafeFile::open(path)?;
        if f.has("audio_vae.decoder.conv_in.conv.weight") && f.has("vocoder.vocoder.conv_pre.weight") {
            let l = Ltx25AudioVae::load(&f, dev)?;
            let sr = l.output_sr;
            Ok(Self { inner: AudioVaeInner::Ltx25(Box::new(l)), sample_rate: sr })
        } else {
            let h = H3AudioVae::load(&f, dev)?;
            let sr = h.sample_rate;
            Ok(Self { inner: AudioVaeInner::H3(h), sample_rate: sr })
        }
    }

    pub fn to_device(&self, dev: &Device) -> Result<Self> {
        Ok(match &self.inner {
            AudioVaeInner::H3(h) => Self { inner: AudioVaeInner::H3(h.to_device(dev)?), sample_rate: self.sample_rate },
            AudioVaeInner::Ltx25(l) => Self { inner: AudioVaeInner::Ltx25(Box::new(l.to_device(dev)?)), sample_rate: self.sample_rate },
        })
    }

    /// Decode normalized latents into `[2, samples]` F32 CPU stereo waveform in [-1, 1].
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        match &self.inner {
            AudioVaeInner::H3(h) => h.decode(z),
            AudioVaeInner::Ltx25(l) => l.decode(z),
        }
    }
}

// ----------------------------------------------------------------------------------------------
// H3 Encoder: DAC waveform encoder + causal attention projection (preserved unchanged).

fn snake(x: &Tensor, alpha: &Tensor) -> Result<Tensor> {
    let s = x.broadcast_mul(alpha)?.sin()?.sqr()?;
    Ok((x + s.broadcast_div(&(alpha + 1e-9)?)?)?)
}

struct StridedConv {
    w: Tensor,
    b: Tensor,
    stride: usize,
    pad: usize,
    dil: usize,
}

impl StridedConv {
    fn load(f: &SafeFile, p: &str, dev: &Device, stride: usize, pad: usize, dil: usize) -> Result<Self> {
        Ok(Self {
            w: f.load_as(&format!("{p}.weight"), dev, DType::F32)?,
            b: f.load_as(&format!("{p}.bias"), dev, DType::F32)?,
            stride,
            pad,
            dil,
        })
    }
    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.conv1d(&self.w, self.pad, self.stride, self.dil, 1)?
            .broadcast_add(&self.b.reshape((1, (), 1))?)?)
    }
}

pub struct AudioEncoder {
    dev: Device,
    conv0: StridedConv,
    blocks: Vec<(Vec<(Tensor, StridedConv, Tensor, StridedConv)>, Tensor, StridedConv)>,
    alpha_out: Tensor,
    conv_out: StridedConv,
    pre: std::collections::HashMap<String, Tensor>,
    mean_proj: StridedConv,
    mean: Tensor,
    std: Tensor,
}

impl AudioEncoder {
    pub fn load(path: &str, dev: &Device) -> Result<Self> {
        let f = SafeFile::open(path)?;
        let l = |n: &str| f.load_as(n, dev, DType::F32);
        let strides = [2usize, 4, 4, 5, 5];
        let mut blocks = vec![];
        for (i, &s) in strides.iter().enumerate() {
            let p = format!("encoder.block.{}", i + 1);
            let mut rus = vec![];
            for (j, d) in [1usize, 3, 9].into_iter().enumerate() {
                let rp = format!("{p}.block.{j}.block");
                rus.push((
                    l(&format!("{rp}.0.alpha"))?,
                    StridedConv::load(&f, &format!("{rp}.1"), dev, 1, 3 * d, d)?,
                    l(&format!("{rp}.2.alpha"))?,
                    StridedConv::load(&f, &format!("{rp}.3"), dev, 1, 0, 1)?,
                ));
            }
            blocks.push((
                rus,
                l(&format!("{p}.block.3.alpha"))?,
                StridedConv::load(&f, &format!("{p}.block.4"), dev, s, s.div_ceil(2), 1)?,
            ));
        }
        let mut pre = std::collections::HashMap::new();
        for k in f.names_with_prefix("pre_block.") {
            pre.insert(k.trim_start_matches("pre_block.").to_string(), l(&k)?);
        }
        Ok(Self {
            dev: dev.clone(),
            conv0: StridedConv::load(&f, "encoder.block.0", dev, 1, 3, 1)?,
            blocks,
            alpha_out: l("encoder.block.6.alpha")?,
            conv_out: StridedConv::load(&f, "encoder.block.7", dev, 1, 1, 1)?,
            pre,
            mean_proj: StridedConv::load(&f, "mean_proj", dev, 1, 0, 1)?,
            mean: l("latents_mean")?.reshape((1, 32, 1))?,
            std: l("latents_std")?.reshape((1, 32, 1))?,
        })
    }

    fn p(&self, k: &str) -> &Tensor {
        &self.pre[k]
    }

    fn lin(&self, x: &Tensor, w: &str, b: Option<&str>) -> Result<Tensor> {
        let y = x.broadcast_matmul(&self.p(w).t()?)?;
        Ok(match b {
            Some(b) => y.broadcast_add(self.p(b))?,
            None => y,
        })
    }

    /// Stereo waveform `[2, L]` at 32 kHz -> normalized latents `[1, 32, 2, T]` (T = ceil(L/800)).
    pub fn encode(&self, wave: &Tensor) -> Result<Tensor> {
        let (s, len) = wave.dims2()?;
        let t = len.div_ceil(800);
        let x = wave
            .to_device(&self.dev)?
            .to_dtype(DType::F32)?
            .pad_with_zeros(1, 0, t * 800 - len)?
            .reshape((s, 1, t * 800))?;
        let mut x = self.conv0.fwd(&x)?;
        for (rus, alpha, conv) in &self.blocks {
            for (a1, c1, a2, c2) in rus {
                let y = c2.fwd(&snake(&c1.fwd(&snake(&x, a1)?)?, a2)?)?;
                x = (y + &x)?;
            }
            x = conv.fwd(&snake(&x, alpha)?)?;
        }
        let x = self.conv_out.fwd(&snake(&x, &self.alpha_out)?)?;
        let x = x.transpose(1, 2)?.contiguous()?;
        let ln = |x: &Tensor, n: &str| {
            crate::ops::layer_norm(
                x,
                Some(self.p(&format!("{n}.weight"))),
                Some(self.p(&format!("{n}.bias"))),
                1e-5,
            )
        };
        let h = ln(&x, "norm1")?;
        let bias = Tensor::cat(&[self.p("attn.q_bias"), self.p("attn.zero_k_bias"), self.p("attn.v_bias")], 0)?;
        let qkv = h.broadcast_matmul(&self.p("attn.qkv.weight").t()?)?.broadcast_add(&bias)?;
        let (heads, hd) = (8usize, 256usize);
        let qkv = qkv.reshape((s, t, 3, heads, hd))?;
        let g = |i: usize| qkv.narrow(2, i, 1).and_then(|z| z.squeeze(2)).and_then(|z| z.contiguous());
        let a = crate::ops::attention_fallback(&g(0)?, &g(1)?, &g(2)?, 1.0 / (hd as f32).sqrt(), true)?;
        let a = a.mean(2)?;
        let a = a.reshape((s, t, 32, hd / 32))?.mean(3)?;
        let a = self.lin(&a, "attn.proj.weight", Some("attn.proj.bias"))?;
        let x2 = (self.lin(&ln(&x, "norm3")?, "proj.weight", Some("proj.bias"))? + a)?;
        let n = ln(&ln(&x2, "norm2")?, "mlp.norm")?;
        let g0 = self.lin(&n, "mlp.w0.weight", Some("mlp.w0.bias"))?.gelu()?;
        let g1 = self.lin(&n, "mlp.w1.weight", Some("mlp.w1.bias"))?;
        let m = self.lin(&(g0 * g1)?, "mlp.w2.weight", Some("mlp.w2.bias"))?;
        let x = (x2 + m)?.transpose(1, 2)?.contiguous()?;
        let z = self.mean_proj.fwd(&x)?;
        let z = z.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?;
        Ok(z.unsqueeze(0)?.permute((0, 2, 1, 3))?.contiguous()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cos_sim(a: &[f32], b: &[f32]) -> (f64, usize) {
        let (mut dot, mut na, mut nb, mut nans) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for (&x, &y) in a.iter().zip(b.iter()) {
            if !x.is_finite() || !y.is_finite() {
                nans += 1;
                continue;
            }
            dot += (x as f64) * (y as f64);
            na += (x as f64).powi(2);
            nb += (y as f64).powi(2);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12), nans)
    }

    #[test]
    fn test_ltx25_audio_vae_oracle_gpu_and_cpu() -> Result<()> {
        let oracle_path = "/mnt/4tbs/tmp/ltx25_oracle/ref_all.h3lt";
        let avae_path = "/mnt/4tbs/models/vae/ltx25_uncensored_audio_vae.safetensors";
        if !Path::new(oracle_path).is_file() || !Path::new(avae_path).is_file() {
            println!("[SKIP] oracle or ltx25 audio_vae missing");
            return Ok(());
        }
        let mut f = std::fs::File::open(oracle_path)?;
        for _ in 0..8 {
            let _ = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?;
        }
        let za_small = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let wav_ref = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let ref_v = wav_ref.flatten_all()?.to_vec1::<f32>()?;

        let cuda = Device::new_cuda(0)?;
        let vae_gpu = AudioVae::load(avae_path, &cuda)?;
        assert_eq!(vae_gpu.sample_rate, 48000);
        let out_gpu = vae_gpu.decode(&za_small)?;
        let (cg, ng) = cos_sim(&out_gpu.flatten_all()?.to_vec1::<f32>()?, &ref_v);
        println!("[oracle audio_vae GPU] shape={:?} cos={cg:.6} nans={ng}", out_gpu.dims());
        assert!(ng == 0 && cg >= 0.999, "GPU audio_vae cos={cg}");

        let vae_cpu = vae_gpu.to_device(&Device::Cpu)?;
        let out_cpu = vae_cpu.decode(&za_small)?;
        let (cc, nc) = cos_sim(&out_cpu.flatten_all()?.to_vec1::<f32>()?, &ref_v);
        println!("[oracle audio_vae CPU] shape={:?} cos={cc:.6} nans={nc}", out_cpu.dims());
        assert!(nc == 0 && cc >= 0.999, "CPU audio_vae cos={cc}");
        Ok(())
    }
}
