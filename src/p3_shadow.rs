//! DEF-424 P3_SHADOW_448P — P3 3D block-sparse attention SHADOW mode.
//! Enabled by H3_P3_SHADOW=1. Measures what a block-sparse mask WOULD lose on a
//! sampled head / sampled query blocks; never alters the dense attention output.
//!
//! Env: H3_P3_SHADOW=1 | H3_P3_SHADOW_EVERY=7 | H3_P3_SHADOW_QBLOCKS=4
//!      H3_P3_SHADOW_HEAD=0 | H3_P3_BLOCK=64 | H3_P3_KEEP=0.375 (<=0.40)
//!      H3_P3_ANCHOR=1 | H3_P3_SHADOW_LOG=1 (per-sample line)

use candle_core::{DType, Result, Tensor, D};
use std::cmp::Ordering as Cmp;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const KEEP_RATIO_MAX: f32 = 0.40;
const RECALL_ROWS_CAP: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P3Layout {
    /// [B, H, S, D]
    Bhsd,
    /// [B, S, H, D]
    Bshd,
}

#[derive(Clone, Debug)]
pub struct P3ShadowCfg {
    pub block: usize,
    pub keep_ratio: f32,
    pub anchor_blocks: usize,
    pub every: u64,
    pub qblocks: usize,
    pub head: usize,
    pub log_each: bool,
}

impl Default for P3ShadowCfg {
    fn default() -> Self {
        Self { block: 64, keep_ratio: 0.375, anchor_blocks: 1, every: 7, qblocks: 4, head: 0, log_each: false }
    }
}

fn env_parse<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(d)
}

impl P3ShadowCfg {
    /// None when H3_P3_SHADOW is not 1/true/on.
    pub fn from_env() -> Option<Self> {
        let on = std::env::var("H3_P3_SHADOW").ok();
        if !matches!(on.as_deref().map(str::trim), Some("1") | Some("true") | Some("on")) {
            return None;
        }
        let d = Self::default();
        Some(Self {
            block: env_parse("H3_P3_BLOCK", d.block).max(1),
            keep_ratio: env_parse("H3_P3_KEEP", d.keep_ratio).clamp(0.05, KEEP_RATIO_MAX),
            anchor_blocks: env_parse("H3_P3_ANCHOR", d.anchor_blocks),
            every: env_parse("H3_P3_SHADOW_EVERY", d.every).max(1),
            qblocks: env_parse("H3_P3_SHADOW_QBLOCKS", d.qblocks).max(1),
            head: env_parse("H3_P3_SHADOW_HEAD", d.head),
            log_each: env_parse::<u8>("H3_P3_SHADOW_LOG", 0) != 0,
        })
    }
}

static CFG: OnceLock<Option<P3ShadowCfg>> = OnceLock::new();
static CALLS: AtomicU64 = AtomicU64::new(0);
static WARNED: AtomicBool = AtomicBool::new(false);
static STATS: Mutex<P3ShadowStats> = Mutex::new(P3ShadowStats::new());

#[inline]
fn cfg() -> Option<&'static P3ShadowCfg> {
    CFG.get_or_init(P3ShadowCfg::from_env).as_ref()
}

#[inline]
pub fn p3_shadow_enabled() -> bool {
    cfg().is_some()
}

// ───────────────────────── tensor helpers (candle_core only) ─────────────────────────

/// Fused `candle_nn::ops::softmax_last_dim` can be swapped in if candle_nn is a dependency.
fn softmax_last_f32(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    let s = e.sum_keepdim(D::Minus1)?;
    e.broadcast_div(&s)
}

fn heads_of(t: &Tensor, l: P3Layout) -> Result<usize> {
    match l {
        P3Layout::Bhsd => t.dim(1),
        P3Layout::Bshd => t.dim(2),
    }
}

fn seq_of(t: &Tensor, l: P3Layout) -> Result<usize> {
    match l {
        P3Layout::Bhsd => t.dim(2),
        P3Layout::Bshd => t.dim(1),
    }
}

/// -> [S, D] f32 contiguous (batch 0, head h clamped to the tensor's head count).
fn take_head_f32(t: &Tensor, l: P3Layout, h: usize) -> Result<Tensor> {
    let h = h.min(heads_of(t, l)?.saturating_sub(1));
    let x = match l {
        P3Layout::Bhsd => t.narrow(0, 0, 1)?.narrow(1, h, 1)?.squeeze(0)?.squeeze(0)?,
        P3Layout::Bshd => t.narrow(0, 0, 1)?.narrow(2, h, 1)?.squeeze(0)?.squeeze(1)?,
    };
    x.to_dtype(DType::F32)?.contiguous()
}

/// [S, D] -> [nb, D] block means (last partial block averaged over its valid rows only).
fn block_mean(x: &Tensor, bs: usize) -> Result<Tensor> {
    let (s, d) = x.dims2()?;
    let nb = s.div_ceil(bs);
    let pad = nb * bs - s;
    let xp = if pad > 0 { x.pad_with_zeros(0, 0, pad)? } else { x.clone() };
    let sum = xp.reshape((nb, bs, d))?.sum(1)?;
    let inv: Vec<f32> = (0..nb).map(|i| 1.0 / ((s - i * bs).min(bs) as f32)).collect();
    let inv = Tensor::from_vec(inv, (nb, 1), x.device())?;
    sum.broadcast_mul(&inv)
}

/// Anchors [0..anchors) + top-scoring blocks, total n_keep = floor(keep_ratio * nb)
/// (>= anchors, >= 1). keep_ratio is clamped <= 0.40 by the config.
/// Note: if anchors > 0.40*nb (tiny nb) the anchors win and keep_ratio can exceed 0.40.
fn select_blocks(score: &[f32], anchors: usize, keep_ratio: f32) -> Vec<bool> {
    let nb = score.len();
    let n_keep = (((keep_ratio * nb as f32) + 1e-4).floor() as usize).max(1).max(anchors.min(nb)).min(nb);
    let na = anchors.min(nb).min(n_keep);
    let mut keep = vec![false; nb];
    for k in keep.iter_mut().take(na) {
        *k = true;
    }
    let mut idx: Vec<usize> = (na..nb).collect();
    idx.sort_unstable_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap_or(Cmp::Equal).then(a.cmp(&b)));
    for &i in idx.iter().take(n_keep - na) {
        keep[i] = true;
    }
    keep
}

// ───────────────────────── metrics ─────────────────────────

#[derive(Clone, Debug, Default)]
pub struct P3SampleMetrics {
    /// per-query-row mass recall of the kept blocks (true block-sum weights)
    pub recall_rows: Vec<f32>,
    /// overlap of true top-M blocks (by block-sum) with the kept set, mean over sampled q-blocks
    pub blk_recall: f32,
    /// fraction of rows whose true block-max (top-1 key) block is kept
    pub maxhit: f32,
    pub cos_mean: f32,
    pub cos_min: f32,
    pub keep_ratio: f32,
    pub q_blocks: usize,
    pub shadow_ns: u64,
}

/// Pure evaluation (no globals): q/k/v/o_dense share `layout`; o_dense is the RETURNED dense output.
pub fn p3_shadow_eval(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o_dense: &Tensor,
    scale: f64,
    layout: P3Layout,
    cfg: &P3ShadowCfg,
    sample_idx: u64,
) -> Result<P3SampleMetrics> {
    let (sq, sk) = (seq_of(q, layout)?, seq_of(k, layout)?);
    let bs = cfg.block;
    let (nbq, nbk) = (sq.div_ceil(bs), sk.div_ceil(bs));
    if nbk < 4 || nbq < 1 {
        candle_core::bail!("p3_shadow: too few blocks (nbq={nbq}, nbk={nbk})");
    }
    let dev = q.device();
    let q_s = take_head_f32(q, layout, cfg.head)?;
    let k_s = take_head_f32(k, layout, cfg.head)?;
    let v_s = take_head_f32(v, layout, cfg.head)?;
    let o_s = take_head_f32(o_dense, layout, cfg.head)?;
    let k_t = k_s.t()?.contiguous()?; // [D, Sk]

    // sampled query blocks, rotating with the sample counter
    let nsel = cfg.qblocks.min(nbq);
    let off = (sample_idx / cfg.every) as usize;
    let sel: Vec<usize> = (0..nsel).map(|i| (i * nbq / nsel + off) % nbq).collect();

    // coarse block scores for the sampled query blocks only: [nsel, nbk]
    let k_blk = block_mean(&k_s, bs)?;
    let q_blk = block_mean(&q_s, bs)?;
    let q_sel = Tensor::cat(&sel.iter().map(|&i| q_blk.narrow(0, i, 1)).collect::<Result<Vec<_>>>()?, 0)?;
    let s_blk = q_sel.matmul(&k_blk.t()?.contiguous()?)?.affine(scale, 0.0)?.to_vec2::<f32>()?;

    let padk = nbk * bs - sk;
    let mut recall_rows: Vec<f32> = Vec::with_capacity(nsel * bs);
    let (mut blk_sum, mut hit_sum, mut hit_n) = (0f64, 0f64, 0usize);
    let (mut cos_sum, mut cos_min, mut keep_max) = (0f64, 1f64, 0f32);

    for (si, &qb) in sel.iter().enumerate() {
        let r0 = qb * bs;
        let nr = (sq - r0).min(bs);
        let keep = select_blocks(&s_blk[si], cfg.anchor_blocks, cfg.keep_ratio);
        let n_keep = keep.iter().filter(|&&b| b).count();
        keep_max = keep_max.max(n_keep as f32 / nbk as f32);

        // true attention for these rows: [nr, Sk]
        let qr = q_s.narrow(0, r0, nr)?;
        let s = qr.matmul(&k_t)?.affine(scale, 0.0)?;
        let p = softmax_last_f32(&s)?;
        let pp = if padk > 0 { p.pad_with_zeros(1, 0, padk)? } else { p.clone() };
        let p3d = pp.reshape((nr, nbk, bs))?;
        let bsum = p3d.sum(2)?.to_vec2::<f32>()?; // block-sum weights
        let bmax = p3d.max(2)?.to_vec2::<f32>()?; // block-max weights

        let mut col_mass = vec![0f32; nbk];
        for r in 0..nr {
            let (mut total, mut kept) = (0f32, 0f32);
            let (mut am, mut amv) = (0usize, f32::NEG_INFINITY);
            for c in 0..nbk {
                total += bsum[r][c];
                if keep[c] {
                    kept += bsum[r][c];
                }
                col_mass[c] += bsum[r][c];
                if bmax[r][c] > amv {
                    amv = bmax[r][c];
                    am = c;
                }
            }
            recall_rows.push(kept / total.max(1e-20));
            if keep[am] {
                hit_sum += 1.0;
            }
            hit_n += 1;
        }
        // true top-M blocks (M = kept count) vs kept set
        let mut order: Vec<usize> = (0..nbk).collect();
        order.sort_unstable_by(|&a, &b| col_mass[b].partial_cmp(&col_mass[a]).unwrap_or(Cmp::Equal).then(a.cmp(&b)));
        let ov = order.iter().take(n_keep).filter(|&&c| keep[c]).count();
        blk_sum += ov as f64 / n_keep.max(1) as f64;

        // P3-masked output: non-kept key blocks get -1e30 before softmax
        let bias: Vec<f32> = (0..sk).map(|j| if keep[j / bs] { 0.0 } else { -1.0e30 }).collect();
        let bias = Tensor::from_vec(bias, (1, sk), dev)?;
        let p3 = softmax_last_f32(&s.broadcast_add(&bias)?)?;
        let o3 = p3.matmul(&v_s)?; // [nr, D]
        let od = o_s.narrow(0, r0, nr)?;
        let st = Tensor::stack(
            &[(&od * &o3)?.sum_all()?, od.sqr()?.sum_all()?, o3.sqr()?.sum_all()?],
            0,
        )?
        .to_vec1::<f32>()?;
        let cos = st[0] as f64 / ((st[1] as f64).sqrt() * (st[2] as f64).sqrt()).max(1e-20);
        cos_sum += cos;
        cos_min = cos_min.min(cos);
    }

    Ok(P3SampleMetrics {
        recall_rows,
        blk_recall: (blk_sum / nsel as f64) as f32,
        maxhit: (hit_sum / hit_n.max(1) as f64) as f32,
        cos_mean: (cos_sum / nsel as f64) as f32,
        cos_min: cos_min as f32,
        keep_ratio: keep_max,
        q_blocks: nsel,
        shadow_ns: 0,
    })
}

// ───────────────────────── stats / summary ─────────────────────────

pub struct P3ShadowStats {
    samples: u64,
    rows: u64,
    recall_sum: f64,
    recall_min: f32,
    recall_rows: Vec<f32>,
    blk_recall_sum: f64,
    maxhit_sum: f64,
    cos_sum: f64,
    cos_min: f32,
    keep_max: f32,
    shadow_ns: u64,
}

impl P3ShadowStats {
    pub const fn new() -> Self {
        Self {
            samples: 0, rows: 0, recall_sum: 0.0, recall_min: 1.0, recall_rows: Vec::new(),
            blk_recall_sum: 0.0, maxhit_sum: 0.0, cos_sum: 0.0, cos_min: 1.0, keep_max: 0.0, shadow_ns: 0,
        }
    }

    pub fn record(&mut self, m: &P3SampleMetrics) {
        self.samples += 1;
        for &r in &m.recall_rows {
            self.recall_sum += r as f64;
            self.recall_min = self.recall_min.min(r);
            if self.recall_rows.len() < RECALL_ROWS_CAP {
                self.recall_rows.push(r);
            } else {
                let i = (self.rows as usize) % RECALL_ROWS_CAP;
                self.recall_rows[i] = r;
            }
            self.rows += 1;
        }
        self.blk_recall_sum += m.blk_recall as f64;
        self.maxhit_sum += m.maxhit as f64;
        self.cos_sum += m.cos_mean as f64;
        self.cos_min = self.cos_min.min(m.cos_min);
        self.keep_max = self.keep_max.max(m.keep_ratio);
        self.shadow_ns += m.shadow_ns;
    }

    pub fn summary(&self) -> Option<P3ShadowSummary> {
        if self.samples == 0 || self.rows == 0 {
            return None;
        }
        let mut v = self.recall_rows.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Cmp::Equal));
        let p1 = v[(((v.len() as f64) * 0.01).floor() as usize).min(v.len() - 1)];
        Some(P3ShadowSummary {
            samples: self.samples,
            rows: self.rows,
            recall_mean: (self.recall_sum / self.rows as f64) as f32,
            recall_p1: p1,
            recall_min: self.recall_min,
            blk_recall: (self.blk_recall_sum / self.samples as f64) as f32,
            maxhit: (self.maxhit_sum / self.samples as f64) as f32,
            cos_mean: (self.cos_sum / self.samples as f64) as f32,
            cos_min: self.cos_min,
            keep_ratio: self.keep_max,
            shadow_ms: self.shadow_ns as f64 / 1e6,
        })
    }
}

#[derive(Clone, Debug)]
pub struct P3ShadowSummary {
    pub samples: u64,
    pub rows: u64,
    pub recall_mean: f32,
    pub recall_p1: f32,
    pub recall_min: f32,
    pub blk_recall: f32,
    pub maxhit: f32,
    pub cos_mean: f32,
    pub cos_min: f32,
    pub keep_ratio: f32,
    pub shadow_ms: f64,
}

impl P3ShadowSummary {
    /// DEF-424 gate: mean recall >= 0.99, worst-1% >= 0.95, cos >= 0.9999, keep <= 0.40.
    pub fn pass(&self) -> bool {
        self.recall_mean >= 0.99 && self.recall_p1 >= 0.95 && self.cos_mean >= 0.9999
            && self.keep_ratio <= KEEP_RATIO_MAX + 1e-6
    }
}

impl fmt::Display for P3ShadowSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[P3_SHADOW] samples={} rows={} recall={:.5} recall_p1={:.5} recall_min={:.4} blk_recall={:.4} \
             maxhit={:.4} cos={:.7} cos_min={:.7} keep={:.3} shadow_ms={:.2} gate={}",
            self.samples, self.rows, self.recall_mean, self.recall_p1, self.recall_min, self.blk_recall,
            self.maxhit, self.cos_mean, self.cos_min, self.keep_ratio, self.shadow_ms,
            if self.pass() { "PASS" } else { "FAIL" }
        )
    }
}

/// Drain accumulated stats (e.g. once per denoise step) and reset them.
pub fn take_p3_shadow_summary() -> Option<P3ShadowSummary> {
    let mut g = STATS.lock().ok()?;
    let s = g.summary();
    *g = P3ShadowStats::new();
    s
}

/// Convenience: print the per-step `[P3_SHADOW]` line (no-op when off / no samples).
pub fn p3_shadow_log_step(step: usize) {
    if !p3_shadow_enabled() {
        return;
    }
    if let Some(s) = take_p3_shadow_summary() {
        eprintln!("{s} step={step}");
    }
}

// ───────────────────────── hook ─────────────────────────

/// Call AFTER the dense attention output is computed. Never alters or fails the dense path.
#[inline]
pub fn p3_shadow_hook(q: &Tensor, k: &Tensor, v: &Tensor, o_dense: &Tensor, scale: f64, layout: P3Layout) {
    let Some(cfg) = cfg() else { return };
    p3_shadow_hook_slow(cfg, q, k, v, o_dense, scale, layout);
}

#[inline(never)]
fn p3_shadow_hook_slow(cfg: &P3ShadowCfg, q: &Tensor, k: &Tensor, v: &Tensor, o: &Tensor, scale: f64, l: P3Layout) {
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if n % cfg.every != 0 {
        return;
    }
    let t0 = Instant::now();
    match p3_shadow_eval(q, k, v, o, scale, l, cfg, n) {
        Ok(mut m) => {
            m.shadow_ns = t0.elapsed().as_nanos() as u64;
            if cfg.log_each {
                let mean = m.recall_rows.iter().sum::<f32>() / m.recall_rows.len().max(1) as f32;
                eprintln!(
                    "[P3_SHADOW] call={n} recall={mean:.5} blk_recall={:.4} cos={:.7} keep={:.3} ms={:.2}",
                    m.blk_recall, m.cos_mean, m.keep_ratio, m.shadow_ns as f64 / 1e6
                );
            }
            if let Ok(mut g) = STATS.lock() {
                g.record(&m);
            }
        }
        Err(e) => {
            if !WARNED.swap(true, Ordering::Relaxed) {
                eprintln!("[P3_SHADOW] disabled-sample error (dense path unaffected): {e}");
            }
        }
    }
}

// ───────────────────────── tests ─────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    /// Block-diagonal "peaked" attention: query block b aligns with key block b (score ~12 at scale 1/sqrt(64)).
    fn build(dev: &Device) -> Result<(Tensor, Tensor, Tensor, Tensor, f64)> {
        let (h_n, s, d, bs) = (2usize, 1024usize, 64usize, 64usize);
        let mut rng = Lcg(0x5EED_424);
        let (mut q, mut k, mut v) = (vec![], vec![], vec![]);
        for _h in 0..h_n {
            for i in 0..s {
                let blk = i / bs;
                for c in 0..d {
                    q.push(rng.next() * 0.05 + if c == blk { 96.0 } else { 0.0 });
                    k.push(rng.next() * 0.05 + if c == blk { 1.0 } else { 0.0 });
                    v.push(rng.next());
                }
            }
        }
        let mk = |x: Vec<f32>| Tensor::from_vec(x, (1, h_n, s, d), dev);
        let (q, k, v) = (mk(q)?, mk(k)?, mk(v)?);
        let scale = 1.0 / (d as f64).sqrt();
        let p = softmax_last_f32(&q.matmul(&k.transpose(2, 3)?.contiguous()?)?.affine(scale, 0.0)?)?;
        let o = p.matmul(&v)?;
        Ok((q, k, v, o, scale))
    }

    #[test]
    fn test_def424_p3_shadow_stats() -> Result<()> {
        let dev = Device::Cpu;
        let (q, k, v, o, scale) = build(&dev)?;
        let cfg = P3ShadowCfg { every: 1, ..P3ShadowCfg::default() }; // keep 0.375 -> 6/16 blocks

        // 6 "steps", one sample each (query blocks rotate with the sample index)
        let mut st = P3ShadowStats::new();
        for step in 0..6u64 {
            let m = p3_shadow_eval(&q, &k, &v, &o, scale, P3Layout::Bhsd, &cfg, step)?;
            st.record(&m);
        }
        let s = st.summary().expect("summary");
        eprintln!("{s}");
        assert!(s.recall_mean >= 0.99, "recall_mean {}", s.recall_mean);
        assert!(s.recall_p1 >= 0.95, "recall_p1 {}", s.recall_p1);
        assert!(s.cos_mean >= 0.9999, "cos {}", s.cos_mean);
        assert!(s.keep_ratio <= 0.40, "keep {}", s.keep_ratio);
        assert!(s.pass());

        // BSHD layout must give identical metrics (same head/blocks)
        let t = |x: &Tensor| x.transpose(1, 2).and_then(|y| y.contiguous());
        let m1 = p3_shadow_eval(&q, &k, &v, &o, scale, P3Layout::Bhsd, &cfg, 0)?;
        let m2 = p3_shadow_eval(&t(&q)?, &t(&k)?, &t(&v)?, &t(&o)?, scale, P3Layout::Bshd, &cfg, 0)?;
        assert!((m1.cos_mean - m2.cos_mean).abs() < 1e-6);
        assert_eq!(m1.recall_rows.len(), m2.recall_rows.len());

        // block selection: anchors always kept, count == floor(ratio*nb), never > 40%
        let keep = select_blocks(&[0.0, 5.0, 1.0, 9.0, 2.0, 3.0, 4.0, 8.0, 7.0, 6.0], 1, 0.40);
        assert!(keep[0] && keep[3] && keep[7] && keep[8]); // anchor + top-3
        assert_eq!(keep.iter().filter(|&&b| b).count(), 4);
        Ok(())
    }
}
