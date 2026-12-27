//! MiniMax H3 video VAE (port of `comfy/ldm/minimax/vae.py`): 3D causal CNN encoder (single-frame
//! path, used for image keyframes) and ViT3D decoder with the reference's 256 px spatial tiling and
//! 17-frame temporal chunking. All tiles of a temporal chunk run through the decoder layer by
//! layer, so each decoder block is fetched once per chunk (cheap streaming on small GPUs).

use std::sync::Arc;

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor, D};

use crate::config::MemoryConfig;
use crate::dit::log;
use crate::kernels;
use crate::ops;
use crate::weights::{Placement, QLinear, SafeFile};

pub const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const RATIO: usize = 16;
const RATIO_T: usize = 4;
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const TILE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;
const TOKENS_CHUNK: usize = 5; // ceil(17 / 4)
const TOKEN_OVERLAP: usize = 2; // (-3) % 5
const FRAME_PRE_PADDING: usize = 3; // (-17) % 4
const FRAME_OVERLAP: usize = 5; // 2 * 4 - 3

struct DecBlock {
    norm1: Tensor,
    norm2: Tensor,
    scale1: Tensor,
    scale2: Tensor,
    qkv: QLinear,
    out: QLinear,
    w1: QLinear,
    w2: QLinear,
}

struct Decoder {
    x_embedder: QLinear,
    register_tokens: Tensor,
    blocks: Vec<DecBlock>,
    norm_out: (Tensor, Tensor),
    proj_out: QLinear,
    post_quant: QLinear,
}

struct Conv {
    w: Tensor, // [out, in, kt, k, k]
    b: Tensor,
    k: usize,
    kt: usize,
}

enum ResBlock {
    Full { n1: (Tensor, Tensor), c1: Conv, n2: (Tensor, Tensor), c2: Conv, short: Option<Conv> },
    Shortcut(Option<Conv>),
}

struct Encoder {
    conv_in: Conv,
    levels: Vec<(Vec<ResBlock>, Option<(Conv, usize)>)>,
    norm_out: (Tensor, Tensor),
    conv_out: Conv,
    quant_conv: Conv,
}

pub struct H3VideoVae {
    dev: Device,
    dtype: DType,
    tile_batch: usize,
    dec: Option<Decoder>,
    enc: Option<Encoder>,
    mean: Tensor,
    std: Tensor,
}

impl H3VideoVae {
    pub fn load(path: &str, dev: &Device, mem: &MemoryConfig) -> Result<Self> {
        let f = SafeFile::open(path)?;
        let dtype = mem.vae_dtype()?;
        let place = if mem.vae_resident { Placement::Gpu } else { mem.offload };
        let ld = |n: &str| f.load_as(n, dev, dtype);
        let n_layers = (0..).take_while(|i| f.has(&format!("decoder.transformer_blocks.{i}.scale1"))).count();
        let dec = if n_layers > 0 {
            let mut blocks = vec![];
            for i in 0..n_layers {
                let p = format!("decoder.transformer_blocks.{i}");
                let vae_kn = mem.vae_resident && std::env::var("H3_VAE_INT8_KN").map(|v| v != "0").unwrap_or(true);
                let q = |n: &str| -> Result<QLinear> {
                    let mut ql = QLinear::load(&f, &format!("{p}.{n}"), place, dev, dtype)?;
                    if vae_kn {
                        let _ = ql.maybe_pretranspose_i8_kn(dev, dtype)?;
                    }
                    Ok(ql)
                };
                blocks.push(DecBlock {
                    norm1: ld(&format!("{p}.norm1.weight"))?,
                    norm2: ld(&format!("{p}.norm2.weight"))?,
                    scale1: ld(&format!("{p}.scale1"))?,
                    scale2: ld(&format!("{p}.scale2"))?,
                    qkv: q("attn.to_qkv")?,
                    out: q("attn.to_out")?,
                    w1: q("ff.w1")?,
                    w2: q("ff.w2")?,
                });
            }
            let mut pq = QLinear::load(&f, "post_quant_conv", Placement::Gpu, dev, DType::F32)?;
            let w = f.load_as("post_quant_conv.weight", dev, DType::F32)?;
            pq.weight = crate::weights::Held::from_tensor(w.reshape((24, 24))?); pq.out_features = 24; pq.in_features = 24;
            Some(Decoder {
                x_embedder: QLinear::load(&f, "decoder.x_embedder", Placement::Gpu, dev, dtype)?,
                register_tokens: ld("decoder.register_tokens")?,
                blocks,
                norm_out: (ld("decoder.norm_out.weight")?, ld("decoder.norm_out.bias")?),
                proj_out: QLinear::load(&f, "decoder.proj_out", Placement::Gpu, dev, dtype)?,
                post_quant: pq,
            })
        } else {
            None
        };
        let enc = if f.has("encoder.conv_in.weight") { Some(load_encoder(&f, dev)?) } else { None };
        let stats = |n: &str, def_val: f32| -> Result<Tensor> { if f.has(n) { Ok(f.load_as(n, dev, DType::F32)?.reshape((1, 24, 1, 1, 1))?) } else { Ok(Tensor::full(def_val, (1, 24, 1, 1, 1), dev)?) } };
        let kn_cnt = dec.as_ref().map(|d| d.blocks.iter().filter(|b| b.w1.kn_pretransposed).count()).unwrap_or(0);
        log::info(&format!(
            "video VAE: decoder {n_layers} layers ({:?}, {}, int8_kn={kn_cnt}/{n_layers}, tile={}), encoder {}",
            dtype,
            if mem.vae_resident { "resident" } else { "streamed" },
            tile_px(),
            enc.is_some()
        ));
        Ok(Self { dev: dev.clone(), dtype, tile_batch: mem.vae_tile_batch.max(1), dec, enc, mean: stats("latents_mean", 0.0)?, std: stats("latents_std", 1.0)? })
    }

    // ------------------------------------------------------------------------------------------
    // decode

    /// Normalized latents `[1, 24, T, h, w]` -> pixels `[3, F, H, W]` f32 in [0, 1] on the CPU.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        self.decode_cpuvid(z)?.into_tensor()
    }

    /// Decode to zero-copy CpuVid buffer directly without redundant Tensor permutations
    pub fn decode_cpuvid(&self, z: &Tensor) -> Result<CpuVid> {
        let dec = self.dec.as_ref().ok_or_else(|| anyhow::anyhow!("this VAE file has no decoder"))?;
        let z = z.to_device(&self.dev)?.to_dtype(DType::F32)?;
        let z = z.broadcast_mul(&self.std)?.broadcast_add(&self.mean)?;
        let (_, _, t, lh, lw) = z.dims5()?;
        let (h, w) = (lh * RATIO, lw * RATIO);
        if t == 1 {
            let zz = z.repeat((1, 1, TOKENS_CHUNK, 1, 1))?;
            let px = self.tiled_decode(dec, &zz)?;
            let mut px = slice_frames(&px, FRAME_PRE_PADDING, FRAME_PRE_PADDING + 1);
            finalize_inplace(&mut px);
            return Ok(px);
        }
        let (pad_tokens, num_chunks) = decode_temporal_chunks(t);
        let z = if pad_tokens > 0 { Tensor::cat(&[z.clone(), z.narrow(2, t - 1, 1)?.repeat((1, 1, pad_tokens, 1, 1))?], 2)? } else { z };
        let zl = t + pad_tokens;
        let total = decode_temporal_frame_plan(zl, num_chunks, pad_tokens);
        let mut out = CpuVid::zeros(3, total, h, w);
        let mut write_pos = 0usize;
        let mut dec_overlap: Option<CpuVid> = None;
        let chunk_dec = TOKENS_CHUNK * RATIO_T;
        for i in 0..num_chunks {
            let t0 = i * TOKENS_CHUNK;
            let t1 = (t0 + TOKENS_CHUNK + TOKEN_OVERLAP).min(zl);
            let clip = self.tiled_decode(dec, &z.narrow(2, t0, t1 - t0)?)?;
            log::info(&format!("VAE decode chunk {}/{num_chunks}", i + 1));
            crate::progress::count(crate::progress::Stage::Decoding, i + 1, num_chunks);
            crate::progress::check()?;
            for j in 0..2 {
                let f0 = j * chunk_dec;
                let f1 = (f0 + chunk_dec).min(clip.f);
                if f1 <= f0 + FRAME_PRE_PADDING {
                    if j == 1 {
                        dec_overlap = None;
                    }
                    continue;
                }
                let mut part = slice_frames(&clip, f0 + FRAME_PRE_PADDING, f1);
                if j == 0 {
                    if let Some(prev) = dec_overlap.take() {
                        part = blend_frames(&prev, &part, FRAME_OVERLAP);
                    }
                    write_part(&mut out, &mut write_pos, part);
                } else {
                    dec_overlap = Some(part);
                }
            }
            if i == num_chunks - 1 {
                if let Some(prev) = dec_overlap.take() {
                    write_part(&mut out, &mut write_pos, prev);
                }
            }
        }
        Ok(out)
    }

    /// Spatially tiled decode of one temporal clip: `[1, 24, Tc, lh, lw]` (denormalized) ->
    /// raw decoder pixels `[3, Tc*4, H, W]`.
    fn tiled_decode(&self, dec: &Decoder, z: &Tensor) -> Result<CpuVid> {
        let (_, _, _, lh, lw) = z.dims5()?;
        let (height, width) = (lh * RATIO, lw * RATIO);
        let (yi, yl, yo) = split_tiles(height);
        let (xi, xl, xo) = split_tiles(width);
        let mut lat = vec![];
        for (&ip, &il) in yi.iter().zip(&yl) {
            for (&jp, &jl) in xi.iter().zip(&xl) {
                lat.push(z.narrow(3, ip / RATIO, il / RATIO)?.narrow(4, jp / RATIO, jl / RATIO)?);
            }
        }
        let tiles = self.decode_tiles(dec, &Tensor::cat(&lat, 0)?)?;
        let mut canvas: Option<CpuVid> = None;
        let mut strip: Option<CpuVid> = None;
        let mut out_y = 0;
        let mut k = 0;
        for i in 0..yi.len() {
            let mut new_strip: Option<CpuVid> = None;
            let mut left_tail: Option<CpuVid> = None;
            let mut out_x = 0;
            let mut tile_h = 0;
            for j in 0..xi.len() {
                let mut tile = tiles[k].clone();
                k += 1;
                if i > 0 {
                    let s = strip.as_ref().unwrap().crop(0, usize::MAX, xi[j], xi[j] + xl[j]);
                    tile = blend_h(&s, &tile, yo[i - 1]);
                }
                if j > 0 {
                    tile = blend_w(left_tail.as_ref().unwrap(), &tile, xo[j - 1]);
                }
                let last_x = j == xi.len() - 1;
                left_tail = if !last_x { Some(tile.crop(0, usize::MAX, tile.w - xo[j], tile.w)) } else { None };
                if !last_x {
                    tile = tile.crop(0, usize::MAX, 0, tile.w - xo[j]);
                }
                let c = canvas.get_or_insert_with(|| CpuVid::zeros(tile.c, tile.f, height, width));
                if i < yi.len() - 1 {
                    let ns = new_strip.get_or_insert_with(|| CpuVid::zeros(tile.c, tile.f, yo[i], width));
                    ns.paste(&tile.crop(tile.h - yo[i], tile.h, 0, usize::MAX), 0, out_x);
                    tile = tile.crop(0, tile.h - yo[i], 0, usize::MAX);
                }
                c.paste(&tile, out_y, out_x);
                tile_h = tile.h;
                out_x += tile.w;
            }
            strip = new_strip;
            out_y += tile_h;
        }
        Ok(canvas.unwrap())
    }

    /// Run the ViT3D decoder over a batch of same-size latent tiles `[N, 24, T, h, w]`.
    fn decode_tiles(&self, dec: &Decoder, z: &Tensor) -> Result<Vec<CpuVid>> {
        let (n, c, t, h, w) = z.dims5()?;
        let dt = self.dtype;
        let tokens = z.reshape((n, c, t * h * w))?.transpose(1, 2)?.contiguous()?; // [N, P, 24]
        let tokens = dec.post_quant.forward(&tokens)?.to_dtype(dt)?;
        let x = dec.x_embedder.forward(&tokens)?; // [N, P, 2048]
        let p = t * h * w;
        let dim = x.dim(2)?;
        let reg = dec.register_tokens.to_dtype(dt)?.expand((n, 4, dim))?;
        let zero = Tensor::zeros((n, 1, dim), dt, &self.dev)?;
        let x = Tensor::cat(&[&x, &reg, &zero], 1)?;
        let s = p + 5;
        let rope = decoder_rope(t, h, w, &self.dev, dt)?; // [2, S, 24]

        // layer-major over the whole tile batch, compute in sub-batches
        let sb = self.tile_batch;
        let mut xs: Vec<Tensor> = (0..n.div_ceil(sb)).map(|k| x.narrow(0, k * sb, sb.min(n - k * sb))).collect::<candle_core::Result<_>>()?;
        let tables: Vec<Tensor> = xs.iter().map(|xb| rope.repeat((1, xb.dim(0).unwrap(), 1))).collect::<candle_core::Result<_>>()?;
        let prof = std::env::var("H3_VAE_TILE_PROF").map(|v| v == "1").unwrap_or(false);
        let (mut t_qkv, mut t_rope, mut t_attn, mut t_nan, mut t_out, mut t_w1, t_sw, mut t_w2, mut t_res) = (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
        let sync = |d: &Device| { let _ = d.synchronize(); };
        for (li, blk) in dec.blocks.iter().enumerate() {
            let pqkv = blk.qkv.prepare(blk.qkv.fetch(&self.dev)?, &self.dev, dt)?;
            let pout = blk.out.prepare(blk.out.fetch(&self.dev)?, &self.dev, dt)?;
            let pw1 = blk.w1.prepare(blk.w1.fetch(&self.dev)?, &self.dev, dt)?;
            let pw2 = blk.w2.prepare(blk.w2.fetch(&self.dev)?, &self.dev, dt)?;
            for (xb, tab) in xs.iter_mut().zip(&tables) {
                let b = xb.dim(0)?;
                let flat = xb.reshape((b * s, dim))?;
                let p0 = if prof && li >= 1 && li <= 4 { sync(&self.dev); Some(std::time::Instant::now()) } else { None };
                let qkv = blk.qkv.run(&ops::rms_norm(&flat, Some(&blk.norm1), 1e-5)?, &pqkv, usize::MAX)?;
                let p1 = p0.map(|t| { sync(&self.dev); t_qkv += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let (heads, hd) = (32usize, 64usize);
                let norm = Some((None, 1e-5f32));
                let q = kernels::qk_norm_rope_strided(&qkv, 0, 3 * hd, heads, hd, norm, Some(tab), 48, dt)?;
                let k = kernels::qk_norm_rope_strided(&qkv, hd, 3 * hd, heads, hd, norm, Some(tab), 48, dt)?;
                let v = qkv.reshape((b * s, heads, 3 * hd))?.narrow(2, 2 * hd, hd)?.contiguous()?;
                let r = |t: Tensor| t.reshape((b, s, heads, hd));
                let p2 = p1.map(|t| { sync(&self.dev); t_rope += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let (qq, kk, vv) = (r(q)?, r(k)?, r(v)?);
                let dp4a_mode = std::env::var("H3_ATTN_DP4A").unwrap_or_else(|_| "auto".to_string());
                let use_fa64 = !matches!(dp4a_mode.trim(), "0" | "false" | "off")
                    && matches!(dp4a_mode.trim(), "" | "flash" | "1" | "auto")
                    && kernels::dp4a_attn_supported(&self.dev);
                let o = if use_fa64 {
                    let scale = 1.0 / (hd as f32).sqrt();
                    let (o_f32, _) = kernels::flash_attn_dp4a_d64_lse(&qq, &kk, &vv, scale, false, None, 0, 0, s, s)?;
                    o_f32.to_dtype(dt)?.reshape((b * s, dim))?
                } else {
                    ops::attention(&qq, &kk, &vv, false)?.reshape((b * s, dim))?
                };
                let p3 = p2.map(|t| { sync(&self.dev); t_attn += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let o = kernels::nan_to_num(&o)?;
                let p4 = p3.map(|t| { sync(&self.dev); t_nan += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let o = blk.out.run(&o, &pout, usize::MAX)?;
                let p5 = p4.map(|t| { sync(&self.dev); t_out += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let flat = (flat + o.broadcast_mul(&blk.scale1)?)?;
                let p6 = p5.map(|t| { sync(&self.dev); t_res += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let sw = blk.w1.run_swiglu_split(&ops::rms_norm(&flat, Some(&blk.norm2), 1e-5)?, &pw1, usize::MAX)?;
                let p7 = p6.map(|t| { sync(&self.dev); t_w1 += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                let p8 = p7;
                let ff = blk.w2.run(&sw, &pw2, usize::MAX)?;
                let p9 = p8.map(|t| { sync(&self.dev); t_w2 += t.elapsed().as_secs_f64(); std::time::Instant::now() });
                *xb = (flat + ff.broadcast_mul(&blk.scale2)?)?.reshape((b, s, dim))?;
                if let Some(t) = p9 { sync(&self.dev); t_res += t.elapsed().as_secs_f64(); }
            }
        }
        let t_post = if prof { sync(&self.dev); Some(std::time::Instant::now()) } else { None };
        let mut out = vec![];
        for xb in xs {
            let b = xb.dim(0)?;
            let y = ops::layer_norm(&xb, Some(&dec.norm_out.0), Some(&dec.norm_out.1), 1e-5)?;
            let y = dec.proj_out.forward(&y.narrow(1, 0, p)?.contiguous()?)?; // [b, P, 3*4*16*16]
            let y = y.reshape(&[b, t, h, w, 3, RATIO_T, RATIO, RATIO][..])?;
            let y = y.permute(vec![0, 4, 1, 5, 2, 6, 3, 7])?.contiguous()?;
            let y = y.reshape((b, 3, t * RATIO_T, h * RATIO, w * RATIO))?.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
            for i in 0..b {
                out.push(CpuVid::from_tensor(&y.get(i)?)?);
            }
        }
        if let Some(tp) = t_post {
            let post_s = tp.elapsed().as_secs_f64();
            let scale = dec.blocks.len() as f64 / 4.0;
            eprintln!("[VAE_TILE_PROF] n={n} s={s} dt={dt:?} (extrap 36L): qkv={:.3}s rope={:.3}s attn={:.3}s nan={:.3}s out={:.3}s w1={:.3}s sw={:.3}s w2={:.3}s res={:.3}s post+cpu={:.3}s (4L sum={:.3}s)",
                t_qkv*scale, t_rope*scale, t_attn*scale, t_nan*scale, t_out*scale, t_w1*scale, t_sw*scale, t_w2*scale, t_res*scale, post_s,
                t_qkv+t_rope+t_attn+t_nan+t_out+t_w1+t_sw+t_w2+t_res);
            if std::env::var("H3_VAE_TILE_PROF_EXIT").map(|v| v == "1").unwrap_or(false) {
                std::process::exit(0);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------------------------
    // encode

    /// Encode one image `[H, W, 3]` in [0, 1] -> normalized latent `[1, 24, 1, H/16, W/16]`.
    pub fn encode_image(&self, img: &Tensor) -> Result<Tensor> {
        self.encode_frames(&img.unsqueeze(0)?)
    }

    /// Encode frames `[T, H, W, 3]` in [0, 1] (T = 1 or 17k+5) -> normalized latent
    /// `[1, 24, T_lat, H/16, W/16]` (17-frame causal clips, last 3 tokens dropped).
    pub fn encode_frames(&self, frames: &Tensor) -> Result<Tensor> {
        let enc = self.enc.as_ref().ok_or_else(|| anyhow::anyhow!("this VAE file has no encoder"))?;
        let x = frames.to_device(&self.dev)?.to_dtype(DType::F32)?.permute((3, 0, 1, 2))?.unsqueeze(0)?; // [1,3,T,H,W]
        let mean = Tensor::new(&IMAGENET_MEAN, &self.dev)?.reshape((1, 3, 1, 1, 1))?;
        let std = Tensor::new(&IMAGENET_STD, &self.dev)?.reshape((1, 3, 1, 1, 1))?;
        let x = x.broadcast_sub(&mean)?.broadcast_div(&std)?;
        let (_, _, t, height, width) = x.dims5()?;
        if height % RATIO != 0 || width % RATIO != 0 {
            bail!("frame size must be a multiple of 16");
        }
        let moments = if t == 1 {
            let m = self.tiled_encode(enc, &x)?;
            let n = m.dim(2)?;
            m.narrow(2, n - 1, 1)?
        } else {
            let mut zs = vec![];
            for i in 0..t.div_ceil(CLIP_LENGTH) {
                let n = CLIP_LENGTH.min(t - i * CLIP_LENGTH);
                let mut clip = x.narrow(2, i * CLIP_LENGTH, n)?;
                if n < CLIP_LENGTH {
                    let last = clip.narrow(2, n - 1, 1)?.repeat((1, 1, CLIP_LENGTH - n, 1, 1))?;
                    clip = Tensor::cat(&[&clip, &last], 2)?;
                }
                zs.push(self.tiled_encode(enc, &clip)?);
                log::info(&format!("VAE encode clip {}/{}", i + 1, t.div_ceil(CLIP_LENGTH)));
            }
            let z = Tensor::cat(&zs, 2)?;
            let n = z.dim(2)?;
            z.narrow(2, 0, n - TOKEN_DROP)?
        };
        let mean_z = moments.narrow(1, 0, 24)?;
        Ok(mean_z.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?)
    }

    fn tiled_encode(&self, enc: &Encoder, x: &Tensor) -> Result<Tensor> {
        let (_, _, _, height, width) = x.dims5()?;
        let (yi, yl, yo) = split_tiles(height);
        let (xi, xl, xo) = split_tiles(width);
        let mut rows: Vec<Vec<Tensor>> = vec![];
        for (&ip, &il) in yi.iter().zip(&yl) {
            let mut row = vec![];
            for (&jp, &jl) in xi.iter().zip(&xl) {
                row.push(encode_tile(enc, &x.narrow(3, ip, il)?.narrow(4, jp, jl)?)?);
            }
            rows.push(row);
        }
        let ly: Vec<usize> = yo.iter().map(|o| o / RATIO).collect();
        let lx: Vec<usize> = xo.iter().map(|o| o / RATIO).collect();
        let mut out_rows = vec![];
        for (i, row) in rows.iter().enumerate() {
            let mut res = vec![];
            for (j, tile) in row.iter().enumerate() {
                crate::progress::check()?;
                let mut t = tile.clone();
                if i > 0 {
                    t = blend_t(&rows[i - 1][j], &t, ly[i - 1], 3)?;
                }
                if j > 0 {
                    t = blend_t(&row[j - 1], &t, lx[j - 1], 4)?;
                }
                if i < rows.len() - 1 {
                    t = t.narrow(3, 0, t.dim(3)? - ly[i])?;
                }
                if j < row.len() - 1 {
                    t = t.narrow(4, 0, t.dim(4)? - lx[j])?;
                }
                res.push(t);
            }
            out_rows.push(Tensor::cat(&res, 4)?);
        }
        Ok(Tensor::cat(&out_rows, 3)?)
    }
}


/// ViT3D rope: coords in [-1, 1] per axis, 8 freqs per axis (base 100), angle * 2pi; suffix
/// tokens at 0. Returns `[2, S, 24]` cos/sin rounded to the compute dtype.
fn decoder_rope(t: usize, h: usize, w: usize, dev: &Device, dt: DType) -> Result<Tensor> {
    let inv: Vec<f32> = (0..8).map(|i| 1.0 / 100f32.powf(i as f32 * 0.125)).collect();
    let coord = |i: usize, n: usize| 2.0 * ((i as f32 + 0.5) / n as f32) - 1.0;
    let mut ang = Vec::with_capacity((t * h * w + 5) * 24);
    for a in 0..t {
        for b in 0..h {
            for c in 0..w {
                for (v, _) in [(coord(a, t), 0), (coord(b, h), 1), (coord(c, w), 2)] {
                    let v = half_round(v, dt);
                    ang.extend(inv.iter().map(|f| std::f32::consts::TAU * v * f));
                }
            }
        }
    }
    ang.extend(std::iter::repeat_n(0.0, 5 * 24));
    let tab = kernels::rope_table(&Tensor::from_vec(ang, (t * h * w + 5, 24), dev)?)?;
    Ok(tab.to_dtype(dt)?.to_dtype(DType::F32)?)
}

fn half_round(v: f32, dt: DType) -> f32 {
    match dt {
        DType::F16 => half::f16::from_f32(v).to_f32(),
        DType::BF16 => half::bf16::from_f32(v).to_f32(),
        _ => v,
    }
}

pub fn tile_px() -> usize {
    std::env::var("H3_VAE_TILE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        // Cap at 288: 384 causes severe RoPE extrapolation artifacts on ViT3D (PSNR 27.98dB, flicker +50%).
        .map(|v| v.clamp(128, 288) & !(RATIO - 1))
        .unwrap_or(TILE)
}

pub fn split_tiles(len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let tile = tile_px();
    if tile >= len {
        return (vec![0], vec![len], vec![]);
    }
    let omin = std::env::var("H3_VAE_TILE_OVERLAP_MIN")
        .ok().and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(16, 128) & !15)
        .unwrap_or(TILE_OVERLAP_MIN);
    let mut n = len.div_ceil(tile);
    let (mut overlaps, remaining) = loop {
        let ov = vec![omin; n - 1];
        let r = (tile * n) as i64 - ov.iter().sum::<usize>() as i64 - len as i64;
        if r < 0 {
            n += 1;
        } else {
            break (ov, r as usize);
        }
    };
    for i in 0..remaining / RATIO {
        overlaps[i % (n - 1)] += RATIO;
    }
    let mut idx = vec![0];
    for o in overlaps.iter().take(n - 1) {
        let last = *idx.last().unwrap();
        idx.push(last + tile - o);
    }
    (idx, vec![tile; n], overlaps)
}

fn decode_temporal_chunks(z_len: usize) -> (usize, usize) {
    let mut pseudo = z_len + TOKEN_DROP;
    let mut pad = (TOKENS_CHUNK - pseudo % TOKENS_CHUNK) % TOKENS_CHUNK;
    pseudo += pad;
    let mut chunks = pseudo / TOKENS_CHUNK - 1;
    if chunks < 1 {
        pad += TOKENS_CHUNK;
        chunks += 1;
    }
    (pad, chunks)
}

fn decode_temporal_pad_frames(z_len: usize, pad: usize) -> usize {
    if pad == 0 {
        return 0;
    }
    let before = z_len - pad;
    (0..pad).map(|k| if (before + k) % TOKENS_CHUNK == 0 { CLIP_LENGTH % RATIO_T } else { RATIO_T }).sum()
}

fn decode_temporal_frame_plan(z_len: usize, chunks: usize, pad: usize) -> usize {
    let chunk_dec = TOKENS_CHUNK * RATIO_T;
    let (mut total, mut fin) = (0, 0);
    for i in 0..chunks {
        let t0 = i * TOKENS_CHUNK;
        let t1 = t0 + TOKENS_CHUNK + TOKEN_OVERLAP;
        let clip_frames = (t1.min(z_len).saturating_sub(t0.min(z_len))) * RATIO_T;
        for j in 0..2 {
            let f0 = j * chunk_dec;
            let f1 = (f0 + chunk_dec).min(clip_frames);
            let n = f1.saturating_sub(f0).saturating_sub(FRAME_PRE_PADDING);
            if j == 0 {
                total += n;
            } else {
                fin = n;
            }
        }
    }
    total + fin - decode_temporal_pad_frames(z_len, pad)
}

// ----------------------------------------------------------------------------------------------
// encoder: 3D causal CNN (reflect spatial padding, zero front temporal padding). A single-frame
// input keeps only each conv's last temporal tap, like the reference's causal_zero autopad.

fn conv3(f: &Arc<SafeFile>, p: &str, dev: &Device) -> Result<Conv> {
    let w = f.load_as(&format!("{p}.weight"), dev, DType::F32)?;
    let (k, kt) = (w.dim(3)?, w.dim(2)?);
    Ok(Conv { w, b: f.load_as(&format!("{p}.bias"), dev, DType::F32)?, k, kt })
}

fn load_encoder(f: &Arc<SafeFile>, dev: &Device) -> Result<Encoder> {
    let gn = |p: &str| -> Result<(Tensor, Tensor)> { Ok((f.load_as(&format!("{p}.weight"), dev, DType::F32)?, f.load_as(&format!("{p}.bias"), dev, DType::F32)?)) };
    let mut levels = vec![];
    for l in 0.. {
        let p = format!("encoder.down.{l}");
        if !f.tensors.keys().any(|k| k.starts_with(&format!("{p}."))) {
            break;
        }
        let mut blocks = vec![];
        for b in 0..2 {
            let bp = format!("{p}.block.{b}");
            let short = if f.has(&format!("{bp}.nin_shortcut.weight")) { Some(conv3(f, &format!("{bp}.nin_shortcut"), dev)?) } else { None };
            if f.has(&format!("{bp}.conv1.weight")) {
                blocks.push(ResBlock::Full {
                    n1: gn(&format!("{bp}.norm1"))?,
                    c1: conv3(f, &format!("{bp}.conv1"), dev)?,
                    n2: gn(&format!("{bp}.norm2"))?,
                    c2: conv3(f, &format!("{bp}.conv2"), dev)?,
                    short,
                });
            } else {
                blocks.push(ResBlock::Shortcut(short));
            }
        }
        let tstride = if l == 1 || l == 2 { 2 } else { 1 };
        let ds = if f.has(&format!("{p}.downsample.conv.weight")) { Some((conv3(f, &format!("{p}.downsample.conv"), dev)?, tstride)) } else { None };
        levels.push((blocks, ds));
    }
    Ok(Encoder {
        conv_in: conv3(f, "encoder.conv_in", dev)?,
        levels,
        norm_out: gn("encoder.norm_out")?,
        conv_out: conv3(f, "encoder.conv_out", dev)?,
        quant_conv: conv3(f, "quant_conv", dev)?,
    })
}

/// Reflect-pad the last two dims of a 4D or 5D tensor by 1-px steps.
fn reflect_pad(x: &Tensor, l: usize, r: usize, t: usize, b: usize) -> Result<Tensor> {
    let nd = x.rank();
    let (dh, dw) = (nd - 2, nd - 1);
    let mut x = x.clone();
    let w = x.dim(dw)?;
    if l > 0 || r > 0 {
        let mut parts = vec![];
        for i in (1..=l).rev() {
            parts.push(x.narrow(dw, i, 1)?);
        }
        parts.push(x.clone());
        for i in 0..r {
            parts.push(x.narrow(dw, w - 2 - i, 1)?);
        }
        x = Tensor::cat(&parts, dw)?;
    }
    let h = x.dim(dh)?;
    if t > 0 || b > 0 {
        let mut parts = vec![];
        for i in (1..=t).rev() {
            parts.push(x.narrow(dh, i, 1)?);
        }
        parts.push(x.clone());
        for i in 0..b {
            parts.push(x.narrow(dh, h - 2 - i, 1)?);
        }
        x = Tensor::cat(&parts, dh)?;
    }
    Ok(x)
}

/// conv2d over a batch of frames, chunked so im2col stays around 256 MB.
fn conv2d_chunked(x: &Tensor, w: &Tensor, stride: usize) -> Result<Tensor> {
    let (n, c, h, wd) = x.dims4()?;
    let k = w.dim(2)?;
    let per = (c * k * k * h * wd * 4).max(1);
    let chunk = (256usize << 20).div_ceil(per).max(1).min(n);
    if chunk >= n {
        return Ok(x.conv2d(w, 0, stride, 1, 1)?);
    }
    let mut outs = vec![];
    let mut s = 0;
    while s < n {
        let m = chunk.min(n - s);
        outs.push(x.narrow(0, s, m)?.conv2d(w, 0, stride, 1, 1)?);
        s += m;
    }
    Ok(Tensor::cat(&outs, 0)?)
}

/// Causal conv3d on `[B, C, T, H, W]` with explicit spatial padding (l, r, t, b) applied already
/// or not (`pad_spatial`), temporal stride `ts`, spatial stride `ss`.
fn causal_conv(c: &Conv, x: &Tensor, spatial: (usize, usize, usize, usize), ts: usize, ss: usize) -> Result<Tensor> {
    let (b, ci, t, _, _) = x.dims5()?;
    let x = if spatial != (0, 0, 0, 0) { reflect_pad(x, spatial.0, spatial.1, spatial.2, spatial.3)? } else { x.clone() };
    let (h, w) = (x.dim(3)?, x.dim(4)?);
    let co = c.w.dim(0)?;
    let (x, taps, t_out) = if t == 1 || c.kt == 1 {
        (x, vec![c.kt - 1], t)
    } else {
        let front = c.kt - 1;
        let xp = Tensor::cat(&[&Tensor::zeros((b, ci, front, h, w), x.dtype(), x.device())?, &x], 2)?;
        let t_out = (t + front - c.kt) / ts + 1;
        (xp, (0..c.kt).collect(), t_out)
    };
    let mut acc: Option<Tensor> = None;
    for k in taps {
        let idx: Vec<u32> = (0..t_out).map(|o| (o * ts + if t == 1 || c.kt == 1 { 0 } else { k }) as u32).collect();
        let frames = x.contiguous()?.index_select(&Tensor::from_vec(idx, t_out, x.device())?, 2)?; // [B, C, To, H, W]
        let frames = frames.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t_out, ci, h, w))?;
        let wk = c.w.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
        let y = conv2d_chunked(&frames, &wk, ss)?;
        acc = Some(match acc {
            None => y,
            Some(a) => (a + y)?,
        });
    }
    let y = acc.unwrap();
    let (_, _, ho, wo) = y.dims4()?;
    let y = y.reshape((b, t_out, co, ho, wo))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
    Ok(y.broadcast_add(&c.b.reshape((1, co, 1, 1, 1))?)?)
}

fn conv_same(c: &Conv, x: &Tensor) -> Result<Tensor> {
    let p = c.k / 2;
    causal_conv(c, x, (p, p, p, p), 1, 1)
}

/// Per-frame GroupNorm(32, eps 1e-6) + SiLU on `[B, C, T, H, W]`.
fn group_norm_silu(x: &Tensor, gn: &(Tensor, Tensor)) -> Result<Tensor> {
    let (b, c, t, h, w) = x.dims5()?;
    let g = 32;
    let xf = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, g, c / g * h * w))?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let y = xc.broadcast_div(&(var + 1e-6)?.sqrt()?)?.reshape((b * t, c, h, w))?;
    let y = y.broadcast_mul(&gn.0.reshape((1, c, 1, 1))?)?.broadcast_add(&gn.1.reshape((1, c, 1, 1))?)?;
    let y = ops::silu(&y)?;
    Ok(y.reshape((b, t, c, h, w))?.permute((0, 2, 1, 3, 4))?.contiguous()?)
}

fn encode_tile(e: &Encoder, x: &Tensor) -> Result<Tensor> {
    let mut h = conv_same(&e.conv_in, x)?;
    for (blocks, ds) in &e.levels {
        for b in blocks {
            h = match b {
                ResBlock::Full { n1, c1, n2, c2, short } => {
                    let y = conv_same(c1, &group_norm_silu(&h, n1)?)?;
                    let sc = match short {
                        Some(s) => causal_conv(s, &h, (0, 0, 0, 0), 1, 1)?,
                        None => h.clone(),
                    };
                    (conv_same(c2, &group_norm_silu(&y, n2)?)? + sc)?
                }
                ResBlock::Shortcut(Some(s)) => causal_conv(s, &h, (0, 0, 0, 0), 1, 1)?,
                ResBlock::Shortcut(None) => h,
            };
        }
        if let Some((d, ts)) = ds {
            h = causal_conv(d, &h, (0, 1, 0, 1), *ts, 2)?;
        }
    }
    let h = conv_same(&e.conv_out, &group_norm_silu(&h, &e.norm_out)?)?;
    causal_conv(&e.quant_conv, &h, (0, 0, 0, 0), 1, 1)
}


fn blend_t(a: &Tensor, b: &Tensor, extent: usize, dim: usize) -> Result<Tensor> {
    let e = extent.min(a.dim(dim)?).min(b.dim(dim)?);
    if e == 0 {
        return Ok(b.clone());
    }
    let wb: Vec<f32> = (0..e).map(|p| p as f32 / e as f32).collect();
    let mut shape = vec![1usize; a.rank()];
    shape[dim] = e;
    let wb = Tensor::from_vec(wb, shape, a.device())?;
    let wa = (1.0 - &wb)?;
    let an = a.dim(dim)?;
    let bl = (a.narrow(dim, an - e, e)?.broadcast_mul(&wa)? + b.narrow(dim, 0, e)?.broadcast_mul(&wb)?)?;
    let bn = b.dim(dim)?;
    if e < bn {
        Ok(Tensor::cat(&[&bl, &b.narrow(dim, e, bn - e)?], dim)?)
    } else {
        Ok(bl)
    }
}

// ----------------------------------------------------------------------------------------------
// CPU video buffer [C, F, H, W] for tile / chunk blending

#[derive(Clone)]
pub struct CpuVid {
    pub c: usize,
    pub f: usize,
    pub h: usize,
    pub w: usize,
    pub d: Vec<f32>,
}

impl CpuVid {
    fn zeros(c: usize, f: usize, h: usize, w: usize) -> Self {
        Self { c, f, h, w, d: vec![0.0; c * f * h * w] }
    }
    fn from_tensor(t: &Tensor) -> Result<Self> {
        let (c, f, h, w) = t.dims4()?;
        Ok(Self { c, f, h, w, d: t.flatten_all()?.to_vec1::<f32>()? })
    }
    fn planes(&self) -> usize {
        self.c * self.f
    }
    fn crop(&self, y0: usize, y1: usize, x0: usize, x1: usize) -> Self {
        let (y1, x1) = (y1.min(self.h), x1.min(self.w));
        let (h, w) = (y1 - y0, x1 - x0);
        let mut d = Vec::with_capacity(self.planes() * h * w);
        for p in 0..self.planes() {
            for y in y0..y1 {
                let o = p * self.h * self.w + y * self.w;
                d.extend_from_slice(&self.d[o + x0..o + x1]);
            }
        }
        Self { c: self.c, f: self.f, h, w, d }
    }
    fn paste(&mut self, t: &Self, y0: usize, x0: usize) {
        for p in 0..self.planes() {
            for y in 0..t.h {
                let o = p * self.h * self.w + (y0 + y) * self.w + x0;
                let s = p * t.h * t.w + y * t.w;
                self.d[o..o + t.w].copy_from_slice(&t.d[s..s + t.w]);
            }
        }
    }
    pub fn into_tensor(self) -> Result<Tensor> {
        Ok(Tensor::from_vec(self.d, (self.c, self.f, self.h, self.w), &Device::Cpu)?)
    }
}

fn blend_h(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.h).min(b.h);
    let mut out = b.clone();
    for p in 0..b.planes() {
        for y in 0..e {
            let wb = y as f32 / e as f32;
            let ay = a.h - e + y;
            for x in 0..b.w {
                let o = p * b.h * b.w + y * b.w + x;
                out.d[o] = a.d[p * a.h * a.w + ay * a.w + x] * (1.0 - wb) + b.d[o] * wb;
            }
        }
    }
    out
}

fn blend_w(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.w).min(b.w);
    let mut out = b.clone();
    for p in 0..b.planes() {
        for y in 0..b.h {
            for x in 0..e {
                let wb = x as f32 / e as f32;
                let o = p * b.h * b.w + y * b.w + x;
                out.d[o] = a.d[p * a.h * a.w + y * a.w + a.w - e + x] * (1.0 - wb) + b.d[o] * wb;
            }
        }
    }
    out
}

fn slice_frames(v: &CpuVid, f0: usize, f1: usize) -> CpuVid {
    let f1 = f1.min(v.f);
    let n = f1.saturating_sub(f0);
    let fs = v.h * v.w;
    let mut d = Vec::with_capacity(v.c * n * fs);
    for c in 0..v.c {
        d.extend_from_slice(&v.d[(c * v.f + f0) * fs..(c * v.f + f1) * fs]);
    }
    CpuVid { c: v.c, f: n, h: v.h, w: v.w, d }
}

fn blend_frames(a: &CpuVid, b: &CpuVid, extent: usize) -> CpuVid {
    let e = extent.min(a.f).min(b.f);
    let mut out = b.clone();
    let fs = b.h * b.w;
    for c in 0..b.c {
        for k in 0..e {
            let wb = k as f32 / e as f32;
            let ao = (c * a.f + a.f - e + k) * fs;
            let bo = (c * b.f + k) * fs;
            for i in 0..fs {
                out.d[bo + i] = a.d[ao + i] * (1.0 - wb) + b.d[bo + i] * wb;
            }
        }
    }
    out
}

fn finalize_inplace(v: &mut CpuVid) {
    let fs = v.f * v.h * v.w;
    for c in 0..v.c {
        for x in &mut v.d[c * fs..(c + 1) * fs] {
            *x = (*x * IMAGENET_STD[c] + IMAGENET_MEAN[c]).clamp(0.0, 1.0);
        }
    }
}

fn finalize(mut v: CpuVid) -> Result<Tensor> {
    finalize_inplace(&mut v);
    v.into_tensor()
}

fn write_part(out: &mut CpuVid, pos: &mut usize, mut part: CpuVid) {
    finalize_inplace(&mut part);
    let n = part.f.min(out.f.saturating_sub(*pos));
    let fs = out.h * out.w;
    for c in 0..out.c {
        let dst = (c * out.f + *pos) * fs;
        let src = c * part.f * fs;
        out.d[dst..dst + n * fs].copy_from_slice(&part.d[src..src + n * fs]);
    }
    *pos += n;
}


// ----------------------------------------------------------------------------------------------
// LTX-2.5 Unified CausalDiffusionVAE (NADiffusionDecoder + Causal Encoder)

fn pixel_norm_c(x: &Tensor, eps: f64) -> Result<Tensor> {
    let denom = (x.sqr()?.mean_keepdim(1)? + eps)?.sqrt()?;
    Ok(x.broadcast_div(&denom)?)
}

fn patchify_hw4(x: &Tensor) -> Result<Tensor> {
    // [B, C, F, H*4, W*4] -> [B, C*16, F, H, W] following rearrange "b c f (h q) (w r) -> b (c r q) f h w"
    let (b, c, f, hp, wp) = x.dims5()?;
    let (h, w) = (hp / 4, wp / 4);
    x.reshape(&[b, c, f, h, 4, w, 4][..])?
        .permute(vec![0, 1, 6, 4, 2, 3, 5])?
        .contiguous()?
        .reshape((b, c * 16, f, h, w))
        .map_err(Into::into)
}

fn unpatchify_hw4(x: &Tensor) -> Result<Tensor> {
    // [B, C*16, F, H, W] -> [B, C, F, H*4, W*4] inverse of rearrange "b (c r q) f h w -> b c f (h q) (w r)"
    let (b, cp, f, h, w) = x.dims5()?;
    let c = cp / 16;
    x.reshape(&[b, c, 4, 4, f, h, w][..])?
        .permute(vec![0, 1, 4, 5, 3, 6, 2])?
        .contiguous()?
        .reshape((b, c, f, h * 4, w * 4))
        .map_err(Into::into)
}

fn na_rope_tables(t: usize, h: usize, w: usize, head_dim: usize, base: f64, dev: &Device) -> Result<(Tensor, Tensor)> {
    // default_rope_dim_split(64) -> (16, 24, 24) => (8, 12, 12) pairs
    let mut dt = (head_dim / 4) / 2 * 2;
    let mut dhw = (head_dim - dt) / 2;
    if dhw % 2 != 0 {
        dt -= 2;
        dhw = (head_dim - dt) / 2;
    }
    let inv = |d: usize| -> Vec<f64> {
        (0..d / 2)
            .map(|i| 1.0 / base.powf((2 * i) as f64 / (d as f64)))
            .collect()
    };
    let it = inv(dt);
    let ih = inv(dhw);
    let iw = inv(dhw);
    let half = head_dim / 2;
    let total = t * h * w;
    let mut cos_v = Vec::with_capacity(total * half);
    let mut sin_v = Vec::with_capacity(total * half);
    for ti in 0..t {
        let tf = ti as f64;
        for hi in 0..h {
            let hf = hi as f64;
            for wi in 0..w {
                let wf = wi as f64;
                for &f in &it {
                    let a = tf * f;
                    cos_v.push(a.cos() as f32);
                    sin_v.push(a.sin() as f32);
                }
                for &f in &ih {
                    let a = hf * f;
                    cos_v.push(a.cos() as f32);
                    sin_v.push(a.sin() as f32);
                }
                for &f in &iw {
                    let a = wf * f;
                    cos_v.push(a.cos() as f32);
                    sin_v.push(a.sin() as f32);
                }
            }
        }
    }
    let shape = (1usize, total, 1usize, half);
    Ok((Tensor::from_vec(cos_v, shape, dev)?, Tensor::from_vec(sin_v, shape, dev)?))
}

/// Materialize a (possibly narrowed) CPU tensor view into an exact-size buffer on `dev`,
/// avoiding Candle's `to_device` uploading the entire parent backing storage when `is_contiguous()` is true.
fn to_device_exact(t: &Tensor, dev: &Device) -> Result<Tensor> {
    if t.device().same_device(dev) {
        return Ok(t.clone());
    }
    if dev.is_cpu() || !t.device().is_cpu() {
        return Ok(t.to_device(dev)?);
    }
    let (st, lay) = t.storage_and_layout();
    if let candle_core::Storage::Cpu(cs) = &*st {
        let blen = match t.dtype() {
            DType::F32 => cs.as_slice::<f32>()?.len(),
            DType::F16 => cs.as_slice::<half::f16>()?.len(),
            _ => usize::MAX,
        };
        if lay.start_offset() == 0 && t.elem_count() == blen {
            return Ok(t.to_device(dev)?);
        }
    }
    let dims = t.dims().to_vec();
    match t.dtype() {
        DType::F32 => Ok(Tensor::from_vec(t.flatten_all()?.to_vec1::<f32>()?, dims, dev)?),
        DType::F16 => Ok(Tensor::from_vec(t.flatten_all()?.to_vec1::<half::f16>()?, dims, dev)?),
        _ => Ok(t.force_contiguous()?.to_device(dev)?),
    }
}

struct NaAttn3d {
    dim: usize,
    heads: usize,
    head_dim: usize,
    kernel: (usize, usize, usize),
    qkv: QLinear,
    proj: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
}

impl NaAttn3d {
    fn load(f: &Arc<SafeFile>, p: &str, dim: usize, kernel: (usize, usize, usize), place: Placement, dev: &Device) -> Result<Self> {
        let head_dim = 64usize;
        Ok(Self {
            dim,
            heads: dim / head_dim,
            head_dim,
            kernel,
            qkv: QLinear::load(f, &format!("{p}.qkv"), place, dev, DType::F32)?,
            proj: QLinear::load(f, &format!("{p}.proj"), place, dev, DType::F32)?,
            q_norm: f.load_as(&format!("{p}.q_norm.weight"), dev, DType::F32)?,
            k_norm: f.load_as(&format!("{p}.k_norm.weight"), dev, DType::F32)?,
        })
    }

    fn fwd5d<F: Fn(&Tensor) -> Result<Tensor>>(&self, x: &Tensor, pre_fn: F, rope: (&Tensor, &Tensor), add_residual: bool) -> Result<Tensor> {
        self.fwd5d_q_slice(x.clone(), pre_fn, rope, add_residual, 0, x.dim(1)?)
    }

    fn fwd5d_q_slice<F: Fn(&Tensor) -> Result<Tensor>>(&self, x: Tensor, pre_fn: F, rope: (&Tensor, &Tensor), add_residual: bool, q_t_off: usize, q_t_len: usize) -> Result<Tensor> {
        let (b, t, h, w, _) = x.dims5()?;
        let scale = (self.head_dim as f32).sqrt().recip();
        let q_w = (&self.q_norm * (scale as f64))?;
        let dev = self.q_norm.device().clone();
        let use_f16_kv = dev.is_cuda() && (t * h * w * self.dim * 4 > 512_000_000);
        let frame_chunk = if use_f16_kv { 1 } else { ((2usize << 25) / (h * w * self.dim).max(1)).max(1).min(t) };


        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut t0 = 0usize;
        while t0 < t {
            let tc = frame_chunk.min(t - t0);
            let x_tc = to_device_exact(&x.narrow(1, t0, tc)?, &dev)?;
            let sl = pre_fn(&x_tc)?;
            let qkv = self.qkv.forward(&sl.reshape((b * tc * h * w, self.dim))?)?;
            let qkv = qkv.reshape((b, tc * h * w, 3, self.heads, self.head_dim))?;
            let qc = qkv.narrow(2, 0, 1)?.squeeze(2)?;
            let kc = qkv.narrow(2, 1, 1)?.squeeze(2)?;
            let vc = qkv.narrow(2, 2, 1)?.squeeze(2)?;

            let qc = ops::rms_norm(&qc, Some(&q_w), 1e-6)?;
            let kc = ops::rms_norm(&kc, Some(&self.k_norm), 1e-6)?;

            let s_off = t0 * h * w;
            let s_len = tc * h * w;
            let cos_sl = to_device_exact(&rope.0.narrow(1, s_off, s_len)?, &dev)?;
            let sin_sl = to_device_exact(&rope.1.narrow(1, s_off, s_len)?, &dev)?;
            let qc = kernels::rope_ltx25(&qc, &cos_sl, &sin_sl, false)?;
            let kc = kernels::rope_ltx25(&kc, &cos_sl, &sin_sl, false)?;

            // use_f16_kv hoisted above loop
            let kr = kc.reshape(&[b, tc, h, w, self.heads, self.head_dim][..])?;
            let vr = vc.reshape(&[b, tc, h, w, self.heads, self.head_dim][..])?;
            let qr = qc.reshape(&[b, tc, h, w, self.heads, self.head_dim][..])?;
            let in_q = (t0 + tc) > q_t_off && t0 < (q_t_off + q_t_len);
            if use_f16_kv {
                if in_q { qs.push(qr.to_dtype(DType::F16)?); }
                ks.push(kr.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
                vs.push(vr.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
            } else {
                if in_q { qs.push(qr); }
                ks.push(kr);
                vs.push(vr);
            }
            t0 += tc;
        }
        let x_sl_cpu = if add_residual { Some(if q_t_off == 0 && q_t_len == t { x } else { x.narrow(1, q_t_off, q_t_len)? }) } else { drop(x); None };
        crate::kernels::trim_pool();
        let f32_na = use_f16_kv && std::env::var("H3_LTX25_VAE_F32_NA").map(|v| v == "1").unwrap_or(false);
        let q_all_raw = if qs.len() == 1 { qs.pop().unwrap() } else { Tensor::cat(&qs, 1)? };
        drop(qs);
        let q_start_in_raw = if frame_chunk == 1 { 0 } else { q_t_off % frame_chunk };
        let q_all = if q_all_raw.dim(1)? == q_t_len { q_all_raw } else { q_all_raw.narrow(1, q_start_in_raw, q_t_len)?.contiguous()? };
        let q_all = if f32_na { q_all.to_dtype(DType::F32)? } else { q_all };
        let k_cat = if ks.len() == 1 { ks.pop().unwrap() } else { Tensor::cat(&ks, 1)? };
        drop(ks);
        let k_all = if f32_na { k_cat.to_dtype(DType::F32)?.to_device(&dev)? } else { k_cat.to_device(&dev)? };
        let v_cat = if vs.len() == 1 { vs.pop().unwrap() } else { Tensor::cat(&vs, 1)? };
        drop(vs);
        let v_all = if f32_na { v_cat.to_dtype(DType::F32)?.to_device(&dev)? } else { v_cat.to_device(&dev)? };


        let kernel_t = self.kernel.0;
        let halo = kernel_t / 2;
        let na_chunk_t: usize = std::env::var("H3_LTX25_VAE_CHUNK_T").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let att = if q_t_off == 0 && q_t_len == t && dev.is_cuda() && t > na_chunk_t + 2 * halo {
            let q_cpu = q_all.to_device(&Device::Cpu)?;
            let k_cpu = k_all.to_device(&Device::Cpu)?;
            let v_cpu = v_all.to_device(&Device::Cpu)?;
            drop(q_all);
            drop(k_all);
            drop(v_all);
            crate::kernels::trim_pool();
            let mut att_chunks = Vec::with_capacity(t.div_ceil(na_chunk_t));
            let mut cs = 0usize;
            while cs < t {
                let ce = (cs + na_chunk_t).min(t);
                let mut hs = cs.saturating_sub(halo);
                let mut he = (ce + halo).min(t);
                if hs == 0 { he = he.max(kernel_t.min(t)); }
                if he == t { hs = hs.min(t.saturating_sub(kernel_t)); }
                let hlen = he - hs;
                let a_cpu = {
                    let qc = to_device_exact(&q_cpu.narrow(1, hs, hlen)?, &dev)?;
                    let kc = to_device_exact(&k_cpu.narrow(1, hs, hlen)?, &dev)?;
                    let vc = to_device_exact(&v_cpu.narrow(1, hs, hlen)?, &dev)?;
                    let ac = kernels::na3d_fwd(&qc, &kc, &vc, self.kernel, (false, false, false), 1.0)?;
                    ac.narrow(1, cs - hs, ce - cs)?.contiguous()?.to_device(&Device::Cpu)?
                };
                crate::kernels::trim_pool();
                att_chunks.push(a_cpu);
                cs += na_chunk_t;
            }
            Tensor::cat(&att_chunks, 1)?.to_device(&dev)?.reshape((b, t, h, w, self.dim))?
        } else {
            let q_sl = q_all;
            let att = kernels::na3d_fwd_q_slice(&q_sl, &k_all, &v_all, self.kernel, (false, false, false), 1.0, q_t_off)?.to_dtype(DType::F32)?;
            drop(q_sl);
            drop(k_all);
            drop(v_all);
            att.reshape((b, q_t_len, h, w, self.dim))?
        };

        let mut outs = Vec::new();
        let mut t1 = 0usize;
        while t1 < q_t_len {
            let tc = frame_chunk.min(q_t_len - t1);
            let sl = att.narrow(1, t1, tc)?.reshape((b * tc * h * w, self.dim))?;
            let p = self.proj.forward(&sl)?.reshape((b, tc, h, w, self.dim))?;
            outs.push(p);
            t1 += tc;
        }
        drop(att);
        let y = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 1)? };
        if let Some(x_sl_cpu) = x_sl_cpu {
            let x_sl = to_device_exact(&x_sl_cpu, &dev)?;
            drop(x_sl_cpu);
            Ok((x_sl + y)?)
        } else {
            Ok(y)
        }
    }
}

struct NaSwiGlu {
    dim: usize,
    w_up: QLinear,
    w_gate: QLinear,
    w_down: QLinear,
}

impl NaSwiGlu {
    fn load(f: &Arc<SafeFile>, p: &str, dim: usize, place: Placement, dev: &Device) -> Result<Self> {
        Ok(Self {
            dim,
            w_up: QLinear::load(f, &format!("{p}.w_up"), place, dev, DType::F32)?,
            w_gate: QLinear::load(f, &format!("{p}.w_gate"), place, dev, DType::F32)?,
            w_down: QLinear::load(f, &format!("{p}.w_down"), place, dev, DType::F32)?,
        })
    }

    fn fwd5d<F: Fn(&Tensor) -> Result<Tensor>>(&self, x: &Tensor, pre_fn: F) -> Result<Tensor> {
        let (b, t, h, w, _) = x.dims5()?;
        let frame_chunk = (65536usize / (h * w).max(1)).max(1).min(t);
        let mut outs = Vec::new();
        let mut t0 = 0usize;
        while t0 < t {
            let tc = frame_chunk.min(t - t0);
            let sl = pre_fn(&x.narrow(1, t0, tc)?)?.reshape((b * tc * h * w, self.dim))?;
            let g = ops::silu(&self.w_gate.forward(&sl)?)?;
            let u = self.w_up.forward(&sl)?;
            let y = self.w_down.forward(&(g * u)?)?.reshape((b, tc, h, w, self.dim))?;
            outs.push(y);
            t0 += tc;
        }
        let res = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 1)? };
        Ok((x + res)?)
    }
}

struct NaDetBlock {
    norm1: Tensor,
    attn: NaAttn3d,
    norm2: Tensor,
    mlp: NaSwiGlu,
}

impl NaDetBlock {
    fn load(f: &Arc<SafeFile>, p: &str, dim: usize, kernel: (usize, usize, usize), place: Placement, dev: &Device) -> Result<Self> {
        Ok(Self {
            norm1: f.load_as(&format!("{p}.norm1.weight"), dev, DType::F32)?,
            attn: NaAttn3d::load(f, &format!("{p}.attn"), dim, kernel, place, dev)?,
            norm2: f.load_as(&format!("{p}.norm2.weight"), dev, DType::F32)?,
            mlp: NaSwiGlu::load(f, &format!("{p}.mlp"), dim, place, dev)?,
        })
    }

    fn fwd(&self, x: &Tensor, rope: (&Tensor, &Tensor)) -> Result<Tensor> {
        let h = self.attn.fwd5d(x, |s| ops::rms_norm(s, Some(&self.norm1), 1e-6), rope, true)?;
        self.mlp.fwd5d(&h, |s| ops::rms_norm(s, Some(&self.norm2), 1e-6))
    }
}

struct NaDiffBlock {
    context_proj: QLinear,
    scale_shift_table: Tensor, // [7, 256]
    norm1: Tensor,
    attn: NaAttn3d,
    norm2: Tensor,
    mlp: NaSwiGlu,
    dim: usize,
}

impl NaDiffBlock {
    fn load(f: &Arc<SafeFile>, p: &str, dim: usize, kernel: (usize, usize, usize), place: Placement, dev: &Device) -> Result<Self> {
        Ok(Self {
            context_proj: QLinear::load(f, &format!("{p}.context_proj"), place, dev, DType::F32)?,
            scale_shift_table: f.load_as(&format!("{p}.scale_shift_table"), dev, DType::F32)?,
            norm1: f.load_as(&format!("{p}.norm1.weight"), dev, DType::F32)?,
            attn: NaAttn3d::load(f, &format!("{p}.attn"), dim, kernel, place, dev)?,
            norm2: f.load_as(&format!("{p}.norm2.weight"), dev, DType::F32)?,
            mlp: NaSwiGlu::load(f, &format!("{p}.mlp"), dim, place, dev)?,
            dim,
        })
    }

    fn fwd(&self, x: &Tensor, ctx: &Tensor, modulation: &[Tensor], rope: (&Tensor, &Tensor)) -> Result<Tensor> {
        self.fwd_valid_slice(x.clone(), ctx.clone(), modulation, rope, 0, x.dim(1)?)
    }

    /// DEF-436: Two-pass Stage 5 layer execution for large frames (e.g. 1080p).
    /// Pass A computes pointwise (context_proj + norm1 + qkv + qk_norm + rope) once over all `t5` frames
    /// and caches F16 Q/K/V + updated `x_plus_ctx` in Host RAM.
    /// Pass B runs `na3d_fwd_q_slice` + `proj` + residual + `mlp` over `chunk_t` windows.
    fn fwd_layer_two_pass(
        &self,
        dx_cpu: &Tensor,
        ctx_cpu: &Tensor,
        modulation: &[Tensor],
        rope_cpu: (&Tensor, &Tensor),
        chunk_t: usize,
        kernel_t: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        let (b, t5, h5, w5, c5) = dx_cpu.dims5()?;
        let sc_msa = (&modulation[0] + &self.scale_shift_table.narrow(0, 0, 1)?.reshape((1, 1, 1, 1, c5))?)?;
        let sh_msa = (&modulation[1] + &self.scale_shift_table.narrow(0, 1, 1)?.reshape((1, 1, 1, 1, c5))?)?;
        let sc_mlp = (&modulation[3] + &self.scale_shift_table.narrow(0, 3, 1)?.reshape((1, 1, 1, 1, c5))?)?;
        let sh_mlp = (&modulation[4] + &self.scale_shift_table.narrow(0, 4, 1)?.reshape((1, 1, 1, 1, c5))?)?;
        let scale = (self.attn.head_dim as f32).sqrt().recip();
        let q_w = (&self.attn.q_norm * (scale as f64))?;

        let mut x_plus_ctx_chunks = Vec::with_capacity(t5);
        let mut q_chunks = Vec::with_capacity(t5);
        let mut k_chunks = Vec::with_capacity(t5);
        let mut v_chunks = Vec::with_capacity(t5);

        // Pass A: exact t5=73 frames, batched by pass_a_chunk (default 4 -> ~535MB) for 4x fewer launches
        let pa_t0 = std::time::Instant::now();
        let pa_chunk: usize = std::env::var("H3_LTX25_PASS_A_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .max(1);
        let mut t0 = 0usize;
        while t0 < t5 {
            let tc = pa_chunk.min(t5 - t0);
            let xc = to_device_exact(&dx_cpu.narrow(1, t0, tc)?, dev)?;
            let cc = to_device_exact(&ctx_cpu.narrow(1, t0, tc)?, dev)?;
            let cp = self.context_proj.forward(&cc.reshape((b * tc * h5 * w5, c5))?)?.reshape((b, tc, h5, w5, c5))?;
            drop(cc);
            let x_sum = (&xc + &cp)?;
            drop(xc);
            drop(cp);
            x_plus_ctx_chunks.push(x_sum.to_device(&Device::Cpu)?);

            let n = ops::rms_norm(&x_sum, Some(&self.norm1), 1e-6)?;
            drop(x_sum);
            let sl = n.broadcast_mul(&(&sc_msa + 1.0)?)?.broadcast_add(&sh_msa)?;
            drop(n);

            let qkv = self.attn.qkv.forward(&sl.reshape((b * tc * h5 * w5, c5))?)?
                .reshape((b, tc * h5 * w5, 3, self.attn.heads, self.attn.head_dim))?;
            drop(sl);
            let qc = ops::rms_norm(&qkv.narrow(2, 0, 1)?.squeeze(2)?, Some(&q_w), 1e-6)?;
            let kc = ops::rms_norm(&qkv.narrow(2, 1, 1)?.squeeze(2)?, Some(&self.attn.k_norm), 1e-6)?;
            let vc = qkv.narrow(2, 2, 1)?.squeeze(2)?;
            drop(qkv);

            let s_off = t0 * h5 * w5;
            let s_len = tc * h5 * w5;
            let cos_sl = to_device_exact(&rope_cpu.0.narrow(1, s_off, s_len)?, dev)?;
            let sin_sl = to_device_exact(&rope_cpu.1.narrow(1, s_off, s_len)?, dev)?;
            let qc = kernels::rope_ltx25(&qc, &cos_sl, &sin_sl, false)?;
            let kc = kernels::rope_ltx25(&kc, &cos_sl, &sin_sl, false)?;
            drop(cos_sl);
            drop(sin_sl);

            q_chunks.push(qc.reshape((b, tc, h5, w5, self.attn.heads, self.attn.head_dim))?.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
            k_chunks.push(kc.reshape((b, tc, h5, w5, self.attn.heads, self.attn.head_dim))?.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
            v_chunks.push(vc.reshape((b, tc, h5, w5, self.attn.heads, self.attn.head_dim))?.to_dtype(DType::F16)?.to_device(&Device::Cpu)?);
            t0 += tc;
        }
        crate::kernels::trim_pool();
        let pa_secs = pa_t0.elapsed().as_secs_f64();
        let pb_t0 = std::time::Instant::now();

        let x_plus_ctx_cpu = Tensor::cat(&x_plus_ctx_chunks, 1)?;
        drop(x_plus_ctx_chunks);
        let q_cpu = Tensor::cat(&q_chunks, 1)?;
        drop(q_chunks);
        let k_cpu = Tensor::cat(&k_chunks, 1)?;
        drop(k_chunks);
        let v_cpu = Tensor::cat(&v_chunks, 1)?;
        drop(v_chunks);

        // Pass B: na3d + proj + residual + mlp over chunk_t windows
        let halo = kernel_t / 2;
        let f32_na = std::env::var("H3_LTX25_VAE_F32_NA").map(|v| v == "1").unwrap_or(false);
        let mut next_chunks = Vec::with_capacity(t5.div_ceil(chunk_t));
        let mut c_start = 0usize;
        while c_start < t5 {
            let c_end = (c_start + chunk_t).min(t5);
            let mut h_start = c_start.saturating_sub(halo);
            let mut h_end = (c_end + halo).min(t5);
            if h_start == 0 { h_end = h_end.max(kernel_t.min(t5)); }
            if h_end == t5 { h_start = h_start.min(t5.saturating_sub(kernel_t)); }
            let h_len = h_end - h_start;
            let valid_offset = c_start - h_start;
            let valid_len = c_end - c_start;

            let out_cpu = {
                let mut q_sl = to_device_exact(&q_cpu.narrow(1, c_start, valid_len)?, dev)?;
                let mut k_sl = to_device_exact(&k_cpu.narrow(1, h_start, h_len)?, dev)?;
                let mut v_sl = to_device_exact(&v_cpu.narrow(1, h_start, h_len)?, dev)?;
                if f32_na {
                    q_sl = q_sl.to_dtype(DType::F32)?;
                    k_sl = k_sl.to_dtype(DType::F32)?;
                    v_sl = v_sl.to_dtype(DType::F32)?;
                }
                let att = kernels::na3d_fwd_q_slice(&q_sl, &k_sl, &v_sl, self.attn.kernel, (false, false, false), 1.0, valid_offset)?
                    .to_dtype(DType::F32)?
                    .reshape((b, valid_len, h5, w5, c5))?;
                drop(q_sl);
                drop(k_sl);
                drop(v_sl);

                let frame_chunk = ((2usize << 25) / (h5 * w5 * c5).max(1)).max(1).min(valid_len);
                let mut outs = Vec::new();
                let mut t1 = 0usize;
                while t1 < valid_len {
                    let tc = frame_chunk.min(valid_len - t1);
                    let sl = att.narrow(1, t1, tc)?.reshape((b * tc * h5 * w5, c5))?;
                    let p = self.attn.proj.forward(&sl)?.reshape((b, tc, h5, w5, c5))?;
                    outs.push(p);
                    t1 += tc;
                }
                drop(att);
                let y = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 1)? };
                let x_res = to_device_exact(&x_plus_ctx_cpu.narrow(1, c_start, valid_len)?, dev)?;
                let h1 = (x_res + y)?;
                self.mlp.fwd5d(&h1, |s| {
                    let n = ops::rms_norm(s, Some(&self.norm2), 1e-6)?;
                    Ok(n.broadcast_mul(&(&sc_mlp + 1.0)?)?.broadcast_add(&sh_mlp)?)
                })?.contiguous()?.to_device(&Device::Cpu)?
            };
            crate::kernels::trim_pool();
            next_chunks.push(out_cpu);
            c_start += chunk_t;
        }
        log::info(&format!("  [Stage5 two-pass] PassA={:.2}s PassB={:.2}s (pa_chunk={})", pa_secs, pb_t0.elapsed().as_secs_f64(), pa_chunk));
        Ok(Tensor::cat(&next_chunks, 1)?)
    }

    fn fwd_valid_slice(&self, x: Tensor, ctx: Tensor, modulation: &[Tensor], rope: (&Tensor, &Tensor), valid_offset: usize, valid_len: usize) -> Result<Tensor> {
        let (b, t, h, w, _) = x.dims5()?;
        let frame_chunk = (65536usize / (h * w).max(1)).max(1).min(t);
        let mut ctx_adds = Vec::new();
        let mut t0 = 0usize;
        let x_dev = x.device().clone();
        let c_dev = self.norm1.device().clone();
        while t0 < t {
            let tc = frame_chunk.min(t - t0);
            let sl = to_device_exact(&ctx.narrow(1, t0, tc)?, &c_dev)?.reshape((b * tc * h * w, self.dim))?;
            let p = self.context_proj.forward(&sl)?.reshape((b, tc, h, w, self.dim))?.to_device(&x_dev)?;
            ctx_adds.push(p);
            t0 += tc;
        }
        let ctx_p = if ctx_adds.len() == 1 { ctx_adds.pop().unwrap() } else { Tensor::cat(&ctx_adds, 1)? };
        drop(ctx);
        let x = (&x + &ctx_p)?;
        drop(ctx_p);

        let sc_msa = (&modulation[0] + &self.scale_shift_table.narrow(0, 0, 1)?.reshape((1, 1, 1, 1, self.dim))?)?;
        let sh_msa = (&modulation[1] + &self.scale_shift_table.narrow(0, 1, 1)?.reshape((1, 1, 1, 1, self.dim))?)?;
        let sc_mlp = (&modulation[3] + &self.scale_shift_table.narrow(0, 3, 1)?.reshape((1, 1, 1, 1, self.dim))?)?;
        let sh_mlp = (&modulation[4] + &self.scale_shift_table.narrow(0, 4, 1)?.reshape((1, 1, 1, 1, self.dim))?)?;

        let prof = std::env::var("H3_VAE_PROFILE").map(|v| v == "1").unwrap_or(false);

        let t_attn = std::time::Instant::now();
        let h1 = self.attn.fwd5d_q_slice(
            x,
            |s| {
                let n = ops::rms_norm(s, Some(&self.norm1), 1e-6)?;
                Ok(n.broadcast_mul(&(&sc_msa + 1.0)?)?.broadcast_add(&sh_msa)?)
            },
            rope,
            true,
            valid_offset,
            valid_len,
        )?;
        if prof { let _ = h1.device().synchronize(); println!("[VAE_PROF] diff_blk attn: {:.3}s", t_attn.elapsed().as_secs_f64()); }
        let t_mlp = std::time::Instant::now();
        let out = self.mlp.fwd5d(&h1, |s| {
            let n = ops::rms_norm(s, Some(&self.norm2), 1e-6)?;
            Ok(n.broadcast_mul(&(&sc_mlp + 1.0)?)?.broadcast_add(&sh_mlp)?)
        })?;
        if prof { let _ = out.device().synchronize(); println!("[VAE_PROF] diff_blk mlp: {:.3}s", t_mlp.elapsed().as_secs_f64()); }
        Ok(out)
    }
}

struct LinearPixelShuffleUpsample {
    proj: QLinear,
    stride: (usize, usize, usize),
    out_channels: usize,
}

impl LinearPixelShuffleUpsample {
    fn load(f: &Arc<SafeFile>, p: &str, stride: (usize, usize, usize), reduction: usize, in_c: usize, place: Placement, dev: &Device) -> Result<Self> {
        let prod = stride.0 * stride.1 * stride.2;
        let out_channels = (in_c * prod / reduction) / prod;
        Ok(Self {
            proj: QLinear::load(f, &format!("{p}.proj"), place, dev, DType::F32)?,
            stride,
            out_channels,
        })
    }

    fn fwd(&self, x: &Tensor, drop_leading_frame: bool) -> Result<Tensor> {
        let (b, t, h, w, in_c) = x.dims5()?;
        let (p1, p2, p3) = self.stride;
        let out_elems = b * t * p1 * h * p2 * w * p3 * self.out_channels;
        let offload_cpu = x.device().is_cuda() && out_elems > 256_000_000;
        let chunk = (65536usize / (h * w).max(1)).max(1).min(t);
        let mut outs = Vec::new();
        let mut t0 = 0usize;
        while t0 < t {
            let tc = chunk.min(t - t0);
            let sh = {
                let sl = x.narrow(1, t0, tc)?.reshape((b * tc * h * w, in_c))?;
                let pr = self.proj.forward(&sl)?;
                let sh = pr
                    .reshape(&[b, tc, h, w, self.out_channels, p1, p2, p3][..])?
                    .permute(vec![0, 1, 5, 2, 6, 3, 7, 4])?
                    .contiguous()?
                    .reshape((b, tc * p1, h * p2, w * p3, self.out_channels))?;
                if offload_cpu { sh.to_device(&Device::Cpu)? } else { sh }
            };
            if offload_cpu { crate::kernels::trim_pool(); }
            outs.push(sh);
            t0 += tc;
        }
        let mut out = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 1)? };
        if p1 == 2 && drop_leading_frame {
            let t_full = out.dim(1)?;
            out = out.narrow(1, 1, t_full - 1)?;
        }
        Ok(out)
    }
}

struct CausalConv3dZero {
    w: Tensor,
    b: Tensor,
    kt: usize,
    ks: usize,
}

impl CausalConv3dZero {
    fn load(f: &Arc<SafeFile>, p: &str, dev: &Device) -> Result<Self> {
        let w = f.load_as(&format!("{p}.conv.weight"), dev, DType::F32)?;
        let kt = w.dim(2)?;
        let ks = w.dim(3)?;
        let b = f.load_as(&format!("{p}.conv.bias"), dev, DType::F32)?;
        Ok(Self { w, b, kt, ks })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (b, ci, _t, _, _) = x.dims5()?;
        let p = self.ks / 2;
        let mut xp = x.clone();
        if p > 0 {
            xp = xp.pad_with_zeros(3, p, p)?.pad_with_zeros(4, p, p)?;
        }
        // LTX-2.5 CausalConv3d repeats first frame `(kt - 1)` times at front
        if self.kt > 1 {
            let f0 = xp.narrow(2, 0, 1)?.repeat((1, 1, self.kt - 1, 1, 1))?;
            xp = Tensor::cat(&[&f0, &xp], 2)?;
        }
        let (_, _, t_tot, h, w) = xp.dims5()?;
        let t_out = t_tot - self.kt + 1;
        let co = self.w.dim(0)?;
        let mut acc: Option<Tensor> = None;
        for k in 0..self.kt {
            let frames = xp
                .narrow(2, k, t_out)?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * t_out, ci, h, w))?;
            let wk = self.w.narrow(2, k, 1)?.squeeze(2)?.contiguous()?;
            let y = conv2d_chunked(&frames, &wk, 1)?;
            acc = Some(match acc {
                None => y,
                Some(a) => (a + y)?,
            });
        }
        let y = acc.unwrap();
        let (_, _, ho, wo) = y.dims4()?;
        let y = y.reshape((b, t_out, co, ho, wo))?.permute((0, 2, 1, 3, 4))?.contiguous()?;
        Ok(y.broadcast_add(&self.b.reshape((1, co, 1, 1, 1))?)?)
    }
}

struct Ltx25EncResBlock {
    conv1: CausalConv3dZero,
    conv2: CausalConv3dZero,
}

impl Ltx25EncResBlock {
    fn load(f: &Arc<SafeFile>, p: &str, dev: &Device) -> Result<Self> {
        Ok(Self {
            conv1: CausalConv3dZero::load(f, &format!("{p}.conv1"), dev)?,
            conv2: CausalConv3dZero::load(f, &format!("{p}.conv2"), dev)?,
        })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let h = ops::silu(&pixel_norm_c(x, 1e-8)?)?;
        let h = self.conv1.fwd(&h)?;
        let h = ops::silu(&pixel_norm_c(&h, 1e-8)?)?;
        let h = self.conv2.fwd(&h)?;
        Ok((x + h)?)
    }
}

struct SpaceToDepthDownsample {
    conv: CausalConv3dZero,
    stride: (usize, usize, usize),
    group_size: usize,
    out_c: usize,
}

impl SpaceToDepthDownsample {
    fn load(f: &Arc<SafeFile>, p: &str, in_c: usize, out_c: usize, stride: (usize, usize, usize), dev: &Device) -> Result<Self> {
        let prod = stride.0 * stride.1 * stride.2;
        Ok(Self {
            conv: CausalConv3dZero::load(f, p, dev)?,
            stride,
            group_size: (in_c * prod) / out_c,
            out_c,
        })
    }

    fn fwd(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let (p1, p2, p3) = self.stride;
        let x = if p1 == 2 {
            let f0 = x.narrow(2, 0, 1)?;
            Tensor::cat(&[&f0, x], 2)?
        } else {
            x.clone()
        };
        let t2 = x.dim(2)?;
        let (dt, dh, dw) = (t2 / p1, h / p2, w / p3);
        let skip = x
            .reshape(&[b, c, dt, p1, dh, p2, dw, p3][..])?
            .permute(vec![0, 1, 3, 5, 7, 2, 4, 6])?
            .contiguous()?
            .reshape(&[b, self.out_c, self.group_size, dt, dh, dw][..])?
            .mean(2)?;
        let conv_out = self.conv.fwd(&x)?;
        let cc = conv_out.dim(1)?;
        let c_res = conv_out
            .reshape(&[b, cc, dt, p1, dh, p2, dw, p3][..])?
            .permute(vec![0, 1, 3, 5, 7, 2, 4, 6])?
            .contiguous()?
            .reshape((b, cc * p1 * p2 * p3, dt, dh, dw))?;
        Ok((c_res + skip)?)
    }
}

enum Ltx25EncDownBlock {
    Res(Vec<Ltx25EncResBlock>),
    Down(SpaceToDepthDownsample),
}

struct Ltx25VideoEncoder {
    conv_in: CausalConv3dZero,
    down_blocks: Vec<Ltx25EncDownBlock>,
    conv_out: CausalConv3dZero,
}

impl Ltx25VideoEncoder {
    fn load(f: &Arc<SafeFile>, dev: &Device) -> Result<Self> {
        let conv_in = CausalConv3dZero::load(f, "encoder.conv_in", dev)?;
        let specs: &[(usize, Option<(&str, usize, usize, (usize, usize, usize))>)] = &[
            (4, None),
            (0, Some(("encoder.down_blocks.1.conv", 128, 256, (1, 2, 2)))),
            (6, None),
            (0, Some(("encoder.down_blocks.3.conv", 256, 512, (2, 1, 1)))),
            (4, None),
            (0, Some(("encoder.down_blocks.5.conv", 512, 1024, (2, 2, 2)))),
            (2, None),
            (0, Some(("encoder.down_blocks.7.conv", 1024, 1024, (2, 2, 2)))),
            (2, None),
        ];
        let mut down_blocks = Vec::with_capacity(specs.len());
        for (idx, (n_res, ds_opt)) in specs.iter().enumerate() {
            if let Some((p, ic, oc, st)) = ds_opt {
                down_blocks.push(Ltx25EncDownBlock::Down(SpaceToDepthDownsample::load(f, p, *ic, *oc, *st, dev)?));
            } else {
                let mut res = Vec::with_capacity(*n_res);
                for r in 0..*n_res {
                    res.push(Ltx25EncResBlock::load(f, &format!("encoder.down_blocks.{idx}.res_blocks.{r}"), dev)?);
                }
                down_blocks.push(Ltx25EncDownBlock::Res(res));
            }
        }
        let conv_out = CausalConv3dZero::load(f, "encoder.conv_out", dev)?;
        Ok(Self { conv_in, down_blocks, conv_out })
    }

    fn fwd(&self, frames: &Tensor) -> Result<Tensor> {
        // frames: [T, H, W, 3] in [0, 1] -> mapped [-1, 1]
        let x = ((frames.to_dtype(DType::F32)? * 2.0)? - 1.0)?;
        let x = x.permute((3, 0, 1, 2))?.unsqueeze(0)?.contiguous()?; // [1, 3, T, H, W]
        let x = patchify_hw4(&x)?;
        let mut h = self.conv_in.fwd(&x)?;
        for blk in &self.down_blocks {
            h = match blk {
                Ltx25EncDownBlock::Res(v) => {
                    let mut cur = h;
                    for rb in v {
                        cur = rb.fwd(&cur)?;
                    }
                    cur
                }
                Ltx25EncDownBlock::Down(d) => d.fwd(&h)?,
            };
        }
        h = ops::silu(&pixel_norm_c(&h, 1e-8)?)?;
        let out = self.conv_out.fwd(&h)?; // [1, 129, T_lat, H/32, W/32]
        Ok(out.narrow(1, 0, 128)?.contiguous()?)
    }
}

pub struct Ltx25VideoVae {
    dev: Device,
    mean: Tensor, // [1, 128, 1, 1, 1]
    std: Tensor,  // [1, 128, 1, 1, 1]
    conv_in: QLinear,
    det_stages: Vec<Vec<NaDetBlock>>,
    upsamples: Vec<LinearPixelShuffleUpsample>,
    conv_in_x_t: QLinear,
    t_mlp0: QLinear,
    t_mlp2: QLinear,
    shared_adaln_proj: QLinear,
    diff_blocks: Vec<NaDiffBlock>,
    norm_out: Tensor,
    conv_out: QLinear,
    encoder: Option<Ltx25VideoEncoder>,
}

impl Ltx25VideoVae {
    fn load(f: &Arc<SafeFile>, dev: &Device, mem: &MemoryConfig) -> Result<Self> {
        let place = if !dev.is_cuda() {
            Placement::Gpu
        } else if mem.vae_resident {
            let (free, _) = crate::config::vram_info().unwrap_or((0, 0));
            if free >= (9u64 << 30) as usize { Placement::Gpu } else { Placement::Ram }
        } else {
            mem.offload
        };
        let stage_channels = [2048usize, 1024, 512, 512];
        let stage_depths = [4usize, 6, 4, 2];
        let stage_kernels = [(3usize, 7usize, 7usize), (3, 7, 7), (3, 5, 5), (3, 5, 5)];
        let upsample_cfg = [((1usize, 2usize, 2usize), 2usize), ((2, 1, 1), 2), ((2, 2, 2), 1), ((2, 2, 2), 2)];

        let mut det_stages = Vec::with_capacity(4);
        let mut upsamples = Vec::with_capacity(4);
        for si in 0..4 {
            let mut st = Vec::with_capacity(stage_depths[si]);
            for bi in 0..stage_depths[si] {
                st.push(NaDetBlock::load(f, &format!("decoder.det_stages.{si}.{bi}"), stage_channels[si], stage_kernels[si], place, dev)?);
            }
            det_stages.push(st);
            let (stride, red) = upsample_cfg[si];
            upsamples.push(LinearPixelShuffleUpsample::load(f, &format!("decoder.upsamples.{si}"), stride, red, stage_channels[si], place, dev)?);
        }
        let mut diff_blocks = Vec::with_capacity(8);
        for bi in 0..8 {
            diff_blocks.push(NaDiffBlock::load(f, &format!("decoder.diff_blocks.{bi}"), 256, (11, 11, 11), Placement::Gpu, dev)?);
        }
        let load_enc = std::env::var("H3_LTX25_LOAD_ENC").map(|v| v == "1").unwrap_or(false);
        let encoder = if load_enc && f.has("encoder.conv_in.conv.weight") {
            Some(Ltx25VideoEncoder::load(f, dev)?)
        } else {
            None
        };
        log::info(&format!(
            "video VAE: LTX-2.5 CausalDiffusionVAE (NA stages 1-4 + 8xStage5 diff, device={:?}, place={:?}, enc={})",
            dev,
            place,
            encoder.is_some()
        ));
        Ok(Self {
            dev: dev.clone(),
            mean: f.load_as("per_channel_statistics.mean-of-means", dev, DType::F32)?.reshape((1, 128, 1, 1, 1))?,
            std: f.load_as("per_channel_statistics.std-of-means", dev, DType::F32)?.reshape((1, 128, 1, 1, 1))?,
            conv_in: QLinear::load(f, "decoder.conv_in", Placement::Gpu, dev, DType::F32)?,
            det_stages,
            upsamples,
            conv_in_x_t: QLinear::load(f, "decoder.conv_in_x_t", Placement::Gpu, dev, DType::F32)?,
            t_mlp0: QLinear::load(f, "decoder.t_embedder.mlp.0", Placement::Gpu, dev, DType::F32)?,
            t_mlp2: QLinear::load(f, "decoder.t_embedder.mlp.2", Placement::Gpu, dev, DType::F32)?,
            shared_adaln_proj: QLinear::load(f, "decoder.shared_adaln.proj", Placement::Gpu, dev, DType::F32)?,
            diff_blocks,
            norm_out: f.load_as("decoder.norm_out.weight", dev, DType::F32)?,
            conv_out: QLinear::load(f, "decoder.conv_out", Placement::Gpu, dev, DType::F32)?,
            encoder,
        })
    }

    fn decode_raw(&self, z_norm: &Tensor, x_t_noise: Option<&Tensor>) -> Result<Tensor> {
        let z_un = z_norm
            .to_device(&self.dev)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&self.std)?
            .broadcast_add(&self.mean)?;
        let (b, _, t_z, h_z, w_z) = z_un.dims5()?;

        // pad_trailing=2
        let pad_n = 2usize;
        let last = z_un.narrow(2, t_z - 1, 1)?.repeat((1, 1, pad_n, 1, 1))?;
        let zp = Tensor::cat(&[&z_un, &last], 2)?;
        let mut x = zp.permute((0, 2, 3, 4, 1))?.contiguous()?; // [B, T_z+2, H_z, W_z, 128]
        let t_pad = x.dim(1)?;
        x = self
            .conv_in
            .forward(&x.reshape((b * t_pad * h_z * w_z, 128))?)?
            .reshape((b, t_pad, h_z, w_z, 2048))?;

        let det_chunk_override: Option<usize> = std::env::var("H3_LTX25_VAE_DET_CHUNK_T").ok().and_then(|v| v.parse().ok());
        let base_chunk_t: usize = std::env::var("H3_LTX25_VAE_CHUNK_T").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        for si in 0..4 {
            let stage_t0 = std::time::Instant::now();
            let (_, tc, hc, wc, cc) = x.dims5()?;
            let free_vram = crate::config::vram_info().map(|(f, _)| f as u64).unwrap_or(0);
            let det_chunk_t = if let Some(ov) = det_chunk_override {
                ov.max(1)
            } else if si < 3 {
                // Working-set byte guard (~6 live fp32 tensors) with 1.5 GiB reserve
                let per_t = (hc * wc * cc * 4) as u64 * 6;
                let budget = (2u64 << 30).min(free_vram.saturating_sub(1536u64 << 20));
                let fit = ((budget / per_t.max(1)) as usize).max(base_chunk_t).min(tc);
                if fit >= tc { tc } else { fit }
            } else if free_vram >= (4u64 << 30) {
                base_chunk_t.min(2)
            } else {
                1
            };
            log::info(&format!("LTX-2.5 VideoVAE stage {} start: t={} h={} w={} c={} chunk_t={} free={:.2}GB", si, tc, hc, wc, cc, det_chunk_t, free_vram as f64 / 1e9));
            if self.dev.is_cuda() && tc > det_chunk_t {
                let mut x_cpu = x.to_device(&Device::Cpu)?;
                drop(x);
                crate::kernels::trim_pool();
                let rope_cpu = na_rope_tables(tc, hc, wc, 64, 10000.0, &Device::Cpu)?;
                let kt = 3usize;
                let halo = 1usize;
                for blk in &self.det_stages[si] {
                    let mut next_chunks = Vec::with_capacity(tc.div_ceil(det_chunk_t));
                    let mut cs = 0usize;
                    while cs < tc {
                        let ce = (cs + det_chunk_t).min(tc);
                        let mut hs = cs.saturating_sub(halo);
                        let mut he = (ce + halo).min(tc);
                        if hs == 0 { he = he.max(kt.min(tc)); }
                        if he == tc { hs = hs.min(tc.saturating_sub(kt)); }
                        let hlen = he - hs;
                        let valid_cpu = {
                            let xc = to_device_exact(&x_cpu.narrow(1, hs, hlen)?, &self.dev)?;
                            let r0 = to_device_exact(&rope_cpu.0.narrow(1, hs * hc * wc, hlen * hc * wc)?, &self.dev)?;
                            let r1 = to_device_exact(&rope_cpu.1.narrow(1, hs * hc * wc, hlen * hc * wc)?, &self.dev)?;
                            let out_c = blk.fwd(&xc, (&r0, &r1))?;
                            out_c.narrow(1, cs - hs, ce - cs)?.contiguous()?.to_device(&Device::Cpu)?
                        };
                        crate::kernels::trim_pool();
                        next_chunks.push(valid_cpu);
                        cs += det_chunk_t;
                    }
                    x_cpu = Tensor::cat(&next_chunks, 1)?;
                }
                drop(rope_cpu);
                // Chunked upsample on GPU -> CPU (and back to GPU only if si < 3)
                let mut up_chunks = Vec::with_capacity(tc.div_ceil(det_chunk_t));
                let mut cs = 0usize;
                while cs < tc {
                    let ce = (cs + det_chunk_t).min(tc);
                    let up_c = {
                        let xc = to_device_exact(&x_cpu.narrow(1, cs, ce - cs)?, &self.dev)?;
                        let drop_lead = cs == 0;
                        self.upsamples[si].fwd(&xc, drop_lead)?.to_device(&Device::Cpu)?
                    };
                    crate::kernels::trim_pool();
                    up_chunks.push(up_c);
                    cs += det_chunk_t;
                }
                drop(x_cpu);
                let x_up_cpu = Tensor::cat(&up_chunks, 1)?;
                x = if si < 3 { x_up_cpu.to_device(&self.dev)? } else { x_up_cpu };
            } else {
                let rope = na_rope_tables(tc, hc, wc, 64, 10000.0, &self.dev)?;
                for blk in &self.det_stages[si] {
                    x = blk.fwd(&x, (&rope.0, &rope.1))?;
                }
                x = self.upsamples[si].fwd(&x, true)?;
                if si == 3 && self.dev.is_cuda() {
                    x = x.to_device(&Device::Cpu)?;
                    crate::kernels::trim_pool();
                }
            }

            println!("[Ltx25VideoVAE] stage {} done in {:.2}s (chunk_t={}/{})", si, stage_t0.elapsed().as_secs_f64(), det_chunk_t, tc);
        }
        let ctx_len = x.dim(1)?;
        let context = x.narrow(1, 0, ctx_len - pad_n * 8)?.contiguous()?; // [B, T5, H5, W5, 256]
        let (_, t5, h5, w5, c5) = context.dims5()?;

        // t_embedder(1000.0)
        let log_max = 10000.0f64.ln();
        let mut sin_emb = vec![0f32; 256];
        for i in 0..128 {
            let ang = 1000.0f64 * (-log_max * (i as f64) / 128.0).exp();
            sin_emb[i] = ang.cos() as f32;
            sin_emb[128 + i] = ang.sin() as f32;
        }
        let te = Tensor::from_vec(sin_emb, (1, 256), &self.dev)?;
        let te = self.t_mlp2.forward(&ops::silu(&self.t_mlp0.forward(&te)?)?)?;
        let sh = self.shared_adaln_proj.forward(&ops::silu(&te)?)?; // [1, 7*256]
        let modulation: Vec<Tensor> = (0..7)
            .map(|i| sh.narrow(1, i * c5, c5).and_then(|t| t.reshape((1, 1, 1, 1, c5))))
            .collect::<candle_core::Result<Vec<_>>>()?;

        let chunk_t: usize = std::env::var("H3_LTX25_VAE_CHUNK_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        let use_chunking = self.dev.is_cuda() && t5 > chunk_t;

        if !use_chunking {
            let x_t = match x_t_noise {
                Some(noise) => noise.to_device(&self.dev)?.to_dtype(DType::F32)?,
                None => {
                    let mut gen = crate::rng::TorchGen::new(0);
                    gen.randn_tensor(&[b, 3, t5, h5 * 4, w5 * 4], &self.dev)?
                }
            };
            let x_t_pat = patchify_hw4(&x_t)?.permute((0, 2, 3, 4, 1))?.contiguous()?;
            let mut dx = self
                .conv_in_x_t
                .forward(&x_t_pat.reshape((b * t5 * h5 * w5, 48))?)?
                .reshape((b, t5, h5, w5, c5))?;
            let rope5 = na_rope_tables(t5, h5, w5, 64, 10000.0, &self.dev)?;
            for blk in &self.diff_blocks {
                dx = blk.fwd(&dx, &context, &modulation, (&rope5.0, &rope5.1))?;
            }
            let out_norm = ops::rms_norm(&dx, Some(&self.norm_out), 1e-6)?;
            let out_pat = self
                .conv_out
                .forward(&out_norm.reshape((b * t5 * h5 * w5, c5))?)?
                .reshape((b, t5, h5, w5, 48))?
                .permute((0, 4, 1, 2, 3))?
                .contiguous()?;
            let raw_pix = unpatchify_hw4(&out_pat)?;
            return Ok((((raw_pix + 1.0)? * 0.5)?).clamp(0.0, 1.0)?);
        }

        // DEF-410 (rc001 layer-wise streaming, halo = kernel_t / 2 = 5):
        // Keep context & dx in Host RAM; stream chunks of (chunk_t + 2*halo) per layer on GPU.
        let context_cpu = context.to_device(&Device::Cpu)?;
        drop(context);
        crate::kernels::trim_pool();

        let x_t_cpu = match x_t_noise {
            Some(noise) => noise.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            None => {
                let mut gen = crate::rng::TorchGen::new(0);
                gen.randn_tensor(&[b, 3, t5, h5 * 4, w5 * 4], &Device::Cpu)?
            }
        };
        let mut dx_chunks: Vec<Tensor> = Vec::with_capacity(t5.div_ceil(chunk_t));
        let mut c0 = 0usize;
        while c0 < t5 {
            let clen = chunk_t.min(t5 - c0);
            let xt_c = to_device_exact(&x_t_cpu.narrow(2, c0, clen)?, &self.dev)?;
            let pat_c = patchify_hw4(&xt_c)?.permute((0, 2, 3, 4, 1))?.contiguous()?;
            let dx_c = self
                .conv_in_x_t
                .forward(&pat_c.reshape((b * clen * h5 * w5, 48))?)?
                .reshape((b, clen, h5, w5, c5))?
                .to_device(&Device::Cpu)?;
            dx_chunks.push(dx_c);
            c0 += chunk_t;
        }
        drop(x_t_cpu);
        crate::kernels::trim_pool();
        let mut dx_cpu = Tensor::cat(&dx_chunks, 1)?;
        drop(dx_chunks);

        let rope5_cpu = na_rope_tables(t5, h5, w5, 64, 10000.0, &Device::Cpu)?;
        let kernel_t = 11usize;
        let halo = kernel_t / 2;

        let s5_t0 = std::time::Instant::now();
        {
            let fv = crate::config::vram_info().map(|(f, _)| f as f64 / 1e9).unwrap_or(0.0);
            log::info(&format!("LTX-2.5 VideoVAE Stage5 start: t5={} h5={} w5={} chunk_t={} free={:.2}GB", t5, h5, w5, chunk_t, fv));
        }
        let use_two_pass = (t5 * h5 * w5 * c5 * 4 > 512_000_000)
            && std::env::var("H3_LTX25_VAE_TWO_PASS").map(|v| v != "0").unwrap_or(true);
        for (li, blk) in self.diff_blocks.iter().enumerate() {
            let l_t0 = std::time::Instant::now();
            if use_two_pass {
                dx_cpu = blk.fwd_layer_two_pass(&dx_cpu, &context_cpu, &modulation, (&rope5_cpu.0, &rope5_cpu.1), chunk_t, kernel_t, &self.dev)?;
            } else {
                let mut next_chunks: Vec<Tensor> = Vec::with_capacity(t5.div_ceil(chunk_t));
                let mut c_start = 0usize;
                while c_start < t5 {
                    let c_end = (c_start + chunk_t).min(t5);
                    let mut h_start = c_start.saturating_sub(halo);
                    let mut h_end = (c_end + halo).min(t5);
                    if h_start == 0 {
                        h_end = h_end.max(kernel_t.min(t5));
                    }
                    if h_end == t5 {
                        h_start = h_start.min(t5.saturating_sub(kernel_t));
                    }
                    let h_len = h_end - h_start;
                    let valid_offset = c_start - h_start;
                    let valid_len = c_end - c_start;

                    let valid_cpu = {
                        let big_s5 = h_len * h5 * w5 * c5 * 4 > 512_000_000;
                        let dx_c_raw = dx_cpu.narrow(1, h_start, h_len)?.contiguous()?;
                        let ctx_c_raw = context_cpu.narrow(1, h_start, h_len)?.contiguous()?;
                        let dx_c = if big_s5 { dx_c_raw } else { dx_c_raw.to_device(&self.dev)? };
                        let ctx_c = if big_s5 { ctx_c_raw } else { ctx_c_raw.to_device(&self.dev)? };
                        let r0_raw = rope5_cpu.0.narrow(1, h_start * h5 * w5, h_len * h5 * w5)?.contiguous()?;
                        let r1_raw = rope5_cpu.1.narrow(1, h_start * h5 * w5, h_len * h5 * w5)?.contiguous()?;
                        let r0 = if big_s5 { r0_raw } else { r0_raw.to_device(&self.dev)? };
                        let r1 = if big_s5 { r1_raw } else { r1_raw.to_device(&self.dev)? };
                        let out_c = blk.fwd_valid_slice(dx_c, ctx_c, &modulation, (&r0, &r1), valid_offset, valid_len)?;
                        out_c.contiguous()?.to_device(&Device::Cpu)?
                    };
                    crate::kernels::trim_pool();
                    next_chunks.push(valid_cpu);
                    c_start += chunk_t;
                }
                dx_cpu = Tensor::cat(&next_chunks, 1)?;
            }
            log::info(&format!("LTX-2.5 VideoVAE Stage5 layer {}/{} done in {:.2}s", li + 1, self.diff_blocks.len(), l_t0.elapsed().as_secs_f64()));
        }
        drop(context_cpu);
        drop(rope5_cpu);

        let mut out_chunks: Vec<Tensor> = Vec::with_capacity(t5.div_ceil(chunk_t));
        let mut c0 = 0usize;
        while c0 < t5 {
            let clen = chunk_t.min(t5 - c0);
            let pix_c = {
                let dx_c = to_device_exact(&dx_cpu.narrow(1, c0, clen)?, &self.dev)?;
                let out_norm = ops::rms_norm(&dx_c, Some(&self.norm_out), 1e-6)?;
                let out_pat = self
                    .conv_out
                    .forward(&out_norm.reshape((b * clen * h5 * w5, c5))?)?
                    .reshape((b, clen, h5, w5, 48))?
                    .permute((0, 4, 1, 2, 3))?
                    .contiguous()?;
                let raw_pix = unpatchify_hw4(&out_pat)?;
                ((((raw_pix + 1.0)? * 0.5)?).clamp(0.0, 1.0)?).to_device(&Device::Cpu)?
            };
            crate::kernels::trim_pool();
            out_chunks.push(pix_c);
            c0 += chunk_t;
        }
        drop(dx_cpu);
        Ok(Tensor::cat(&out_chunks, 2)?)
    }

    fn decode_cpuvid(&self, z: &Tensor) -> Result<CpuVid> {
        let px = self.decode_raw(z, None)?.squeeze(0)?.to_device(&Device::Cpu)?;
        CpuVid::from_tensor(&px)
    }

    fn encode_image(&self, img: &Tensor) -> Result<Tensor> {
        self.encode_frames(&img.unsqueeze(0)?)
    }

    fn encode_frames(&self, frames: &Tensor) -> Result<Tensor> {
        let enc = self.encoder.as_ref().ok_or_else(|| anyhow::anyhow!("LTX-2.5 VideoVae has no encoder"))?;
        let f_dev = frames.to_device(&self.dev)?;
        let means = enc.fwd(&f_dev)?;
        Ok(means.broadcast_sub(&self.mean)?.broadcast_div(&self.std)?)
    }
}

enum VideoVaeInner {
    H3(H3VideoVae),
    Ltx25(Box<Ltx25VideoVae>),
}

/// Unified Multi-Model Video VAE (`H3` ViT3D or `LTX-2.5` CausalDiffusionVAE).
pub struct VideoVae {
    inner: VideoVaeInner,
}

impl VideoVae {
    pub fn load(path: &str, dev: &Device, mem: &MemoryConfig) -> Result<Self> {
        let f = SafeFile::open(path)?;
        if f.has("decoder.det_stages.0.0.attn.qkv.weight") && f.has("per_channel_statistics.mean-of-means") {
            Ok(Self {
                inner: VideoVaeInner::Ltx25(Box::new(Ltx25VideoVae::load(&f, dev, mem)?)),
            })
        } else {
            Ok(Self {
                inner: VideoVaeInner::H3(H3VideoVae::load(path, dev, mem)?),
            })
        }
    }

    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        match &self.inner {
            VideoVaeInner::H3(h) => h.decode(z),
            VideoVaeInner::Ltx25(l) => Ok(l.decode_raw(z, None)?.squeeze(0)?.to_device(&Device::Cpu)?),
        }
    }

    pub fn decode_cpuvid(&self, z: &Tensor) -> Result<CpuVid> {
        match &self.inner {
            VideoVaeInner::H3(h) => h.decode_cpuvid(z),
            VideoVaeInner::Ltx25(l) => l.decode_cpuvid(z),
        }
    }

    pub fn encode_image(&self, img: &Tensor) -> Result<Tensor> {
        match &self.inner {
            VideoVaeInner::H3(h) => h.encode_image(img),
            VideoVaeInner::Ltx25(l) => l.encode_image(img),
        }
    }

    pub fn encode_frames(&self, frames: &Tensor) -> Result<Tensor> {
        match &self.inner {
            VideoVaeInner::H3(h) => h.encode_frames(frames),
            VideoVaeInner::Ltx25(l) => l.encode_frames(frames),
        }
    }
}

#[cfg(test)]
mod ltx25_tests {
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
    fn test_ltx25_video_vae_oracle_gpu_and_cpu() -> Result<()> {
        let oracle_path = "/mnt/4tbs/tmp/ltx25_oracle/ref_all.h3lt";
        let vvae_path = "/mnt/4tbs/models/vae/ltx25_uncensored_video_vae.safetensors";
        if !Path::new(oracle_path).is_file() || !Path::new(vvae_path).is_file() {
            println!("[SKIP] oracle or ltx25 video_vae missing");
            return Ok(());
        }
        let mut f = std::fs::File::open(oracle_path)?;
        for _ in 0..10 {
            let _ = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?;
        }
        let zv_small = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?;
        let rgb_ref = crate::dit_ltx25::read_h3lt_tensor(&mut f, &Device::Cpu)?; // [1, 17, 128, 128, 3]
        let ref_chw = rgb_ref.squeeze(0)?.permute((3, 0, 1, 2))?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;

        let mem = MemoryConfig::default();
        let cuda = Device::new_cuda(0)?;
        let vae_gpu = VideoVae::load(vvae_path, &cuda, &mem)?;
        let out_gpu = vae_gpu.decode(&zv_small)?;
        let (cg, ng) = cos_sim(&out_gpu.flatten_all()?.to_vec1::<f32>()?, &ref_chw);
        println!("[oracle video_vae GPU] shape={:?} cos={cg:.6} nans={ng}", out_gpu.dims());
        assert!(ng == 0 && cg >= 0.99, "GPU video_vae cos={cg}");

        let vae_cpu = VideoVae::load(vvae_path, &Device::Cpu, &mem)?;
        let out_cpu = vae_cpu.decode(&zv_small)?;
        let (cc, nc) = cos_sim(&out_cpu.flatten_all()?.to_vec1::<f32>()?, &ref_chw);
        println!("[oracle video_vae CPU] shape={:?} cos={cc:.6} nans={nc}", out_cpu.dims());
        assert!(nc == 0 && cc >= 0.99, "CPU video_vae cos={cc}");
        Ok(())
    }

}
