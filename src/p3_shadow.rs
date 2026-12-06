// src/p3_shadow.rs  --  DEF-424 / DEF-429 (P3_V2_NEIGHBOR)
//
// P3 3D block-sparse attention SHADOW mode. The dense attention output is never touched;
// we only measure what a block-sparse selection *would* have kept.
//
// v2 selection (per sampled query block `qb`, budget n_keep = floor(keep_ratio * nbk) <= 0.40):
//   1. FORCED set (<= forced_cap * nbk, default 25%), filled in priority order:
//        anchors [0..anchor_blocks) -> the diagonal block -> local window qb +- local_half
//        -> frame-aligned temporal strides (same (h,w) in frames t +- r, plus their +-1 blocks)
//   2. TOP-K fill of the remaining budget with the Cauchy-Schwarz score
//        score[kb] = (q_blk . k_blk[kb]) * scale + alpha_res * (r_q * r_k[kb]) * scale
//      where r_* = RMS (or max) of ||x_i - block_mean|| inside the block. The residual term
//      recovers outlier tokens and RoPE-cancelled (post-RoPE high-frequency) block means.
//
// Metrics per sampled query row (all from ONE dense score pass, so extra cost is tiny):
//   recall  = softmax mass falling in kept blocks
//   cos     = cosine(dense_out, sparse_out) (sparse = softmax renormalised over kept blocks)
//   recall_v1 / oracle = same row under v1 (block_mean top-k) and under the best possible
//                        n_keep blocks (ceiling for any block-level selector)
//
// Env:
//   H3_P3_SHADOW=1          enable (off => zero overhead, hook returns immediately)
//   H3_P3_V2=1|0            v2 selection (default 1); 0 reproduces v1 (anchors + block_mean top-k)
//   H3_P3_BLOCK=64  H3_P3_KEEP=0.40  H3_P3_EVERY=7  H3_P3_QBLOCKS=4  H3_P3_ROWS=<rows/qblock>
//   H3_P3_HEAD=0    H3_P3_LAYOUT=bhsd|bshd
//   H3_P3_ANCHOR_BLOCKS=<n>   H3_P3_LOCAL_BLOCKS=<n>   H3_P3_FORCED_CAP=0.25
//   H3_P3_ALPHA_RES=1.0       H3_P3_RES=rms|max
//   H3_P3_TEMPORAL=2          temporal radius in frames
//   H3_P3_FRAME_TOKENS=<h*w>  or H3_P3_GRID="T,H,W" (or call set_p3_frame_tokens())
//   H3_P3_MIN_BLOCKS=8  H3_P3_THREADS=<n>
//
// Entry points for ops.rs:
//   p3_shadow_enabled(), p3_shadow_eval(q,k,v) -> Result<()>, p3_shadow_hook(q,k,v) (never errors),
//   take_p3_shadow_summary() -> Option<P3ShadowStats>, log_p3_shadow_summary()

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use candle_core::{DType, Device, Tensor};

pub const GATE_RECALL_MEAN: f32 = 0.99;
pub const GATE_RECALL_P1: f32 = 0.95;
pub const GATE_COS: f32 = 0.9999;
pub const GATE_KEEP_RATIO: f32 = 0.40;

// ───────────────────────────── config ─────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResMode {
    Rms,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Bhsd,
    Bshd,
}

#[derive(Clone, Debug)]
pub struct P3Config {
    pub enabled: bool,
    pub v2: bool,
    pub block: usize,
    pub keep_ratio: f32,
    pub every: u64,
    pub qblocks: usize,
    pub rows_per_qblock: usize,
    pub head: usize,
    pub anchor_blocks: Option<usize>,
    pub local_blocks: Option<usize>,
    pub forced_cap: f32,
    pub alpha_res: f32,
    pub res_mode: ResMode,
    pub temporal_radius: usize,
    pub frame_tokens: usize,
    pub min_blocks: usize,
    pub threads: usize,
    pub layout: Layout,
}

impl Default for P3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            v2: true,
            block: 64,
            keep_ratio: GATE_KEEP_RATIO,
            every: 7,
            qblocks: 4,
            rows_per_qblock: usize::MAX,
            head: 0,
            anchor_blocks: None,
            local_blocks: None,
            forced_cap: 0.25,
            alpha_res: 1.0,
            res_mode: ResMode::Rms,
            temporal_radius: 2,
            frame_tokens: 0,
            min_blocks: 8,
            threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8),
            layout: Layout::Bshd,
        }
    }
}

fn env_str(k: &str) -> Option<String> {
    std::env::var(k)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}
fn env_bool(k: &str, def: bool) -> bool {
    match env_str(k) {
        Some(s) => matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
        None => def,
    }
}
fn env_parse<T: FromStr>(k: &str, def: T) -> T {
    env_str(k).and_then(|s| s.parse::<T>().ok()).unwrap_or(def)
}
fn env_opt<T: FromStr>(k: &str) -> Option<T> {
    env_str(k).and_then(|s| s.parse::<T>().ok())
}

impl P3Config {
    pub fn from_env() -> Self {
        let d = Self::default();
        let mut frame_tokens = env_parse("H3_P3_FRAME_TOKENS", d.frame_tokens);
        if frame_tokens == 0 {
            if let Some(g) = env_str("H3_P3_GRID") {
                let p: Vec<usize> = g.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                if p.len() == 3 {
                    frame_tokens = p[1] * p[2];
                }
            }
        }
        Self {
            enabled: env_bool("H3_P3_SHADOW", false),
            v2: env_bool("H3_P3_V2", true),
            block: env_parse("H3_P3_BLOCK", d.block).max(1),
            keep_ratio: env_parse("H3_P3_KEEP", d.keep_ratio).clamp(0.01, 1.0),
            every: env_parse("H3_P3_EVERY", d.every).max(1),
            qblocks: env_parse("H3_P3_QBLOCKS", d.qblocks).max(1),
            rows_per_qblock: env_parse("H3_P3_ROWS", d.rows_per_qblock).max(1),
            head: env_parse("H3_P3_HEAD", d.head),
            anchor_blocks: env_opt("H3_P3_ANCHOR_BLOCKS"),
            local_blocks: env_opt("H3_P3_LOCAL_BLOCKS"),
            forced_cap: env_parse("H3_P3_FORCED_CAP", d.forced_cap).clamp(0.0, 1.0),
            alpha_res: env_parse("H3_P3_ALPHA_RES", d.alpha_res),
            res_mode: match env_str("H3_P3_RES").as_deref() {
                Some("max") | Some("MAX") => ResMode::Max,
                _ => ResMode::Rms,
            },
            temporal_radius: env_parse("H3_P3_TEMPORAL", d.temporal_radius),
            frame_tokens,
            min_blocks: env_parse("H3_P3_MIN_BLOCKS", d.min_blocks),
            threads: env_parse("H3_P3_THREADS", d.threads).max(1),
            layout: match env_str("H3_P3_LAYOUT").as_deref() {
                Some("bshd") | Some("BSHD") => Layout::Bshd,
                _ => Layout::Bshd,
            },
        }
    }
}

static CFG: OnceLock<P3Config> = OnceLock::new();
static CALLS: AtomicU64 = AtomicU64::new(0);
static STEP: AtomicU64 = AtomicU64::new(0);
static FRAME_TOKENS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
static ACC: OnceLock<Mutex<Accum>> = OnceLock::new();

pub fn p3_config() -> &'static P3Config {
    CFG.get_or_init(P3Config::from_env)
}

pub fn p3_shadow_enabled() -> bool {
    p3_config().enabled
}

/// Optional runtime override of tokens-per-latent-frame (= h*w of the token grid).
pub fn set_p3_frame_tokens(n: usize) {
    FRAME_TOKENS_OVERRIDE.store(n, Ordering::Relaxed);
}

fn effective_frame_tokens(cfg: &P3Config) -> usize {
    let o = FRAME_TOKENS_OVERRIDE.load(Ordering::Relaxed);
    if o > 0 {
        o
    } else {
        cfg.frame_tokens
    }
}

fn acc() -> &'static Mutex<Accum> {
    ACC.get_or_init(|| Mutex::new(Accum::new()))
}

// ───────────────────────────── math helpers ─────────────────────────────

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let m = n / 8 * 8;
    let mut acc = [0f32; 8];
    for (ca, cb) in a[..m].chunks_exact(8).zip(b[..m].chunks_exact(8)) {
        for l in 0..8 {
            acc[l] += ca[l] * cb[l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in m..n {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    for (yy, &xx) in y.iter_mut().zip(x.iter()) {
        *yy += a * xx;
    }
}

#[inline]
fn div_ceil(a: usize, b: usize) -> usize {
    (a + b - 1) / b
}

// ───────────────────────────── block statistics ─────────────────────────────

pub struct BlockStats {
    pub n: usize,
    pub d: usize,
    /// n * d block means
    pub mean: Vec<f32>,
    /// n residual norms (RMS or max of ||x_i - mean|| inside the block)
    pub res: Vec<f32>,
}

/// Mean and residual norm of tokens [lo, hi) of `x` ([s, d] row-major).
fn single_block_stat(x: &[f32], d: usize, lo: usize, hi: usize, mode: ResMode) -> (Vec<f32>, f32) {
    let cnt = (hi - lo).max(1);
    let mut mean = vec![0f32; d];
    for t in lo..hi {
        for (m, &xv) in mean.iter_mut().zip(&x[t * d..(t + 1) * d]) {
            *m += xv;
        }
    }
    let inv = 1.0 / cnt as f32;
    for m in mean.iter_mut() {
        *m *= inv;
    }
    let mut sum_sq = 0f64;
    let mut max_sq = 0f32;
    for t in lo..hi {
        let mut s = 0f32;
        for (m, &xv) in mean.iter().zip(&x[t * d..(t + 1) * d]) {
            let dv = xv - m;
            s += dv * dv;
        }
        sum_sq += s as f64;
        if s > max_sq {
            max_sq = s;
        }
    }
    let res = match mode {
        ResMode::Rms => (sum_sq / cnt as f64).sqrt() as f32,
        ResMode::Max => max_sq.sqrt(),
    };
    (mean, res)
}

pub fn block_stats(x: &[f32], s: usize, d: usize, block: usize, mode: ResMode) -> BlockStats {
    let n = div_ceil(s, block);
    let mut mean = Vec::with_capacity(n * d);
    let mut res = Vec::with_capacity(n);
    for b in 0..n {
        let (m, r) = single_block_stat(x, d, b * block, ((b + 1) * block).min(s), mode);
        mean.extend_from_slice(&m);
        res.push(r);
    }
    BlockStats { n, d, mean, res }
}

// ───────────────────────────── selection ─────────────────────────────

#[derive(Clone, Debug)]
pub struct Selection {
    pub keep: Vec<bool>,
    pub n_forced: usize,
    pub n_topk: usize,
    pub n_keep: usize,
}

pub fn n_keep_for(keep_ratio: f32, nbk: usize) -> usize {
    ((keep_ratio as f64 * nbk as f64).floor() as usize).clamp(1, nbk.max(1))
}

fn anchor_count(cfg: &P3Config, nbk: usize) -> usize {
    cfg.anchor_blocks.unwrap_or((nbk / 32).clamp(1, 8)).min(nbk)
}

fn push_block(out: &mut Vec<usize>, seen: &mut [bool], b: i64) {
    if b >= 0 && (b as usize) < seen.len() && !seen[b as usize] {
        seen[b as usize] = true;
        out.push(b as usize);
    }
}

/// Forced blocks for query block `qb`, in priority order (deduplicated).
/// v1 mode (cfg.v2 == false): anchors only.
pub fn forced_candidates(
    cfg: &P3Config,
    qb: usize,
    nbq: usize,
    nbk: usize,
    sk: usize,
    frame_tokens: usize,
) -> Vec<usize> {
    let mut out = Vec::new();
    let mut seen = vec![false; nbk];
    for b in 0..anchor_count(cfg, nbk) {
        push_block(&mut out, &mut seen, b as i64);
    }
    if !cfg.v2 {
        return out;
    }
    let kc = if nbq == nbk {
        qb.min(nbk - 1)
    } else {
        (((qb * 2 + 1) * nbk) / (2 * nbq.max(1))).min(nbk - 1)
    };
    push_block(&mut out, &mut seen, kc as i64);

    // local window (the diagonal in block space)
    let local = cfg.local_blocks.unwrap_or((nbk / 8).clamp(3, 12));
    let half = local / 2;
    for dist in 1..=half {
        push_block(&mut out, &mut seen, kc as i64 - dist as i64);
        push_block(&mut out, &mut seen, kc as i64 + dist as i64);
    }

    // frame-aligned temporal strides: same spatial position in frames t +- r
    if frame_tokens > 0 && nbk >= 16 && sk > 0 {
        let ct = (kc * cfg.block + cfg.block / 2).min(sk - 1) as i64;
        for r in 1..=cfg.temporal_radius as i64 {
            for sign in [-1i64, 1] {
                let tgt = ct + sign * r * frame_tokens as i64;
                if tgt >= 0 && (tgt as usize) < sk {
                    let tb = tgt / cfg.block as i64;
                    push_block(&mut out, &mut seen, tb);
                    push_block(&mut out, &mut seen, tb - 1);
                    push_block(&mut out, &mut seen, tb + 1);
                }
            }
        }
    }
    out
}

/// Forced (anchor + local + temporal) then Cauchy-Schwarz top-k, total <= floor(keep_ratio * nbk).
pub fn select_blocks(
    cfg: &P3Config,
    qb: usize,
    nbq: usize,
    q_mean: &[f32],
    q_res: f32,
    ks: &BlockStats,
    sk: usize,
    frame_tokens: usize,
    scale: f32,
) -> Selection {
    let nbk = ks.n;
    let d = ks.d;
    let n_keep = n_keep_for(cfg.keep_ratio, nbk);
    let forced_limit = if cfg.v2 {
        ((cfg.forced_cap as f64 * nbk as f64).floor() as usize)
            .max(1)
            .min(n_keep)
    } else {
        n_keep
    };
    let mut keep = vec![false; nbk];
    let cands = forced_candidates(cfg, qb, nbq, nbk, sk, frame_tokens);
    let mut n_forced = 0usize;
    for &b in cands.iter().take(forced_limit) {
        keep[b] = true;
        n_forced += 1;
    }

    let remaining = n_keep.saturating_sub(n_forced);
    let alpha = if cfg.v2 { cfg.alpha_res } else { 0.0 };
    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(nbk);
    for kb in 0..nbk {
        if keep[kb] {
            continue;
        }
        let s = (dot(q_mean, &ks.mean[kb * d..(kb + 1) * d]) + alpha * q_res * ks.res[kb]) * scale;
        scored.push((if s.is_nan() { f32::NEG_INFINITY } else { s }, kb));
    }
    // score desc, index asc (deterministic tie-break)
    scored.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut n_topk = 0usize;
    for &(_, kb) in scored.iter().take(remaining) {
        keep[kb] = true;
        n_topk += 1;
    }
    Selection {
        keep,
        n_forced,
        n_topk,
        n_keep,
    }
}

// ───────────────────────────── per-row evaluation ─────────────────────────────

#[derive(Clone, Copy, Debug)]
pub struct RowResult {
    pub recall: f32,
    pub cos: f32,
    pub recall_v1: f32,
    pub oracle: f32,
}

#[derive(Default)]
struct RowBuf {
    scores: Vec<f32>,
    mass: Vec<f32>,
    tmp: Vec<f32>,
    o_k: Vec<f32>,
    o_d: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn eval_row(
    qr: &[f32],
    k: &[f32],
    v: &[f32],
    sk: usize,
    d: usize,
    block: usize,
    nbk: usize,
    scale: f32,
    keep: &[bool],
    keep_v1: &[bool],
    n_keep: usize,
    buf: &mut RowBuf,
) -> Option<RowResult> {
    buf.scores.clear();
    buf.scores.resize(sk, 0.0);
    let mut mx = f32::NEG_INFINITY;
    for j in 0..sk {
        let s = dot(qr, &k[j * d..(j + 1) * d]) * scale;
        buf.scores[j] = s;
        if s > mx {
            mx = s;
        }
    }
    if !mx.is_finite() {
        return None;
    }
    buf.mass.clear();
    buf.mass.resize(nbk, 0.0);
    buf.o_k.clear();
    buf.o_k.resize(d, 0.0);
    buf.o_d.clear();
    buf.o_d.resize(d, 0.0);

    let mut z = 0f64;
    for kb in 0..nbk {
        let lo = kb * block;
        let hi = ((kb + 1) * block).min(sk);
        let dst: &mut [f32] = if keep[kb] { &mut buf.o_k } else { &mut buf.o_d };
        let mut m = 0f32;
        for j in lo..hi {
            let e = (buf.scores[j] - mx).exp();
            m += e;
            axpy(dst, e, &v[j * d..(j + 1) * d]);
        }
        buf.mass[kb] = m;
        z += m as f64;
    }
    if !(z.is_finite() && z > 0.0) {
        return None;
    }
    let mut kept = 0f64;
    let mut kept_v1 = 0f64;
    for kb in 0..nbk {
        if keep[kb] {
            kept += buf.mass[kb] as f64;
        }
        if keep_v1[kb] {
            kept_v1 += buf.mass[kb] as f64;
        }
    }
    buf.tmp.clear();
    buf.tmp.extend_from_slice(&buf.mass);
    buf.tmp.sort_unstable_by(|a, b| b.total_cmp(a));
    let oracle: f64 = buf.tmp.iter().take(n_keep).map(|&m| m as f64).sum();

    // cos(dense, sparse): sparse = o_k / Zk is parallel to o_k, dense = (o_k + o_d) / Z
    let dense: Vec<f32> = buf.o_k.iter().zip(buf.o_d.iter()).map(|(a, b)| a + b).collect();
    let den = (dot(&dense, &dense).sqrt()) * (dot(&buf.o_k, &buf.o_k).sqrt());
    let cos = if den > 0.0 && den.is_finite() {
        (dot(&dense, &buf.o_k) / den).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    Some(RowResult {
        recall: (kept / z) as f32,
        cos,
        recall_v1: (kept_v1 / z) as f32,
        oracle: (oracle / z) as f32,
    })
}

// ───────────────────────────── head evaluation ─────────────────────────────

pub struct EvalOut {
    pub rows: Vec<RowResult>,
    pub forced_blocks: usize,
    pub topk_blocks: usize,
    pub keep_blocks: usize,
    pub total_blocks: usize,
}

/// Evaluate one head. q: [sq, d], k/v: [sk, d] row-major f32.
#[allow(clippy::too_many_arguments)]
pub fn eval_head(
    cfg: &P3Config,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sq: usize,
    sk: usize,
    d: usize,
    call_idx: u64,
    frame_tokens: usize,
) -> Option<EvalOut> {
    if d == 0 || sq == 0 || sk == 0 || q.len() != sq * d || k.len() != sk * d || v.len() != sk * d {
        return None;
    }
    let block = cfg.block.max(1);
    let nbq = div_ceil(sq, block);
    let nbk = div_ceil(sk, block);
    if nbk < cfg.min_blocks.max(2) {
        return None;
    }
    let scale = 1.0 / (d as f32).sqrt();
    let ks = block_stats(k, sk, d, block, cfg.res_mode);
    let mut cfg_v1 = cfg.clone();
    cfg_v1.v2 = false;

    // sample query blocks (shifted by call index so different calls cover different regions)
    let nq = cfg.qblocks.clamp(1, nbq);
    let stride = (nbq / nq).max(1);
    let off = ((call_idx as usize).wrapping_mul(5).wrapping_add(1)) % stride;
    struct QSel {
        lo: usize,
        hi: usize,
        sel: Selection,
        sel_v1: Selection,
    }
    let mut qsels: Vec<QSel> = Vec::new();
    let mut seen_qb: Vec<usize> = Vec::new();
    for i in 0..nq {
        let qb = (i * stride + off).min(nbq - 1);
        if seen_qb.contains(&qb) {
            continue;
        }
        seen_qb.push(qb);
        let lo = qb * block;
        let hi = ((qb + 1) * block).min(sq);
        let (qm, qr) = single_block_stat(q, d, lo, hi, cfg.res_mode);
        let sel = select_blocks(cfg, qb, nbq, &qm, qr, &ks, sk, frame_tokens, scale);
        let sel_v1 = select_blocks(&cfg_v1, qb, nbq, &qm, qr, &ks, sk, frame_tokens, scale);
        qsels.push(QSel { lo, hi, sel, sel_v1 });
    }

    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for (si, qs) in qsels.iter().enumerate() {
        let rows = qs.hi - qs.lo;
        let rpq = cfg.rows_per_qblock.min(rows).max(1);
        for j in 0..rpq {
            jobs.push((si, qs.lo + (j * rows) / rpq));
        }
    }
    if jobs.is_empty() {
        return None;
    }
    let nt = cfg.threads.clamp(1, jobs.len());
    let chunk = div_ceil(jobs.len(), nt);
    let qsels_ref = &qsels;
    let rows: Vec<RowResult> = std::thread::scope(|sc| {
        let handles: Vec<_> = jobs
            .chunks(chunk)
            .map(|ch| {
                sc.spawn(move || {
                    let mut buf = RowBuf::default();
                    let mut out = Vec::with_capacity(ch.len());
                    for &(si, row) in ch {
                        let qs = &qsels_ref[si];
                        if let Some(r) = eval_row(
                            &q[row * d..(row + 1) * d],
                            k,
                            v,
                            sk,
                            d,
                            block,
                            nbk,
                            scale,
                            &qs.sel.keep,
                            &qs.sel_v1.keep,
                            qs.sel.n_keep,
                            &mut buf,
                        ) {
                            out.push(r);
                        }
                    }
                    out
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut forced_blocks = 0;
    let mut topk_blocks = 0;
    for qs in &qsels {
        forced_blocks += qs.sel.n_forced;
        topk_blocks += qs.sel.n_topk;
    }
    Some(EvalOut {
        rows,
        forced_blocks,
        topk_blocks,
        keep_blocks: forced_blocks + topk_blocks,
        total_blocks: nbk * qsels.len(),
    })
}

// ───────────────────────────── stats ─────────────────────────────

struct Accum {
    calls: u64,
    recalls: Vec<f32>,
    cos_sum: f64,
    cos_min: f32,
    v1_sum: f64,
    oracle_sum: f64,
    forced: u64,
    topk: u64,
    keep: u64,
    total: u64,
    overhead_ns: u64,
}

impl Accum {
    fn new() -> Self {
        Self {
            calls: 0,
            recalls: Vec::new(),
            cos_sum: 0.0,
            cos_min: f32::INFINITY,
            v1_sum: 0.0,
            oracle_sum: 0.0,
            forced: 0,
            topk: 0,
            keep: 0,
            total: 0,
            overhead_ns: 0,
        }
    }

    fn add(&mut self, out: &EvalOut) {
        self.calls += 1;
        for r in &out.rows {
            self.recalls.push(r.recall);
            self.cos_sum += r.cos as f64;
            if r.cos < self.cos_min {
                self.cos_min = r.cos;
            }
            self.v1_sum += r.recall_v1 as f64;
            self.oracle_sum += r.oracle as f64;
        }
        self.forced += out.forced_blocks as u64;
        self.topk += out.topk_blocks as u64;
        self.keep += out.keep_blocks as u64;
        self.total += out.total_blocks as u64;
    }

    fn finish(&mut self, step: u64, v2: bool) -> Option<P3ShadowStats> {
        if self.calls == 0 {
            return None;
        }
        let a = std::mem::replace(self, Accum::new());
        let rows = a.recalls.len();
        let mut sorted = a.recalls.clone();
        sorted.sort_unstable_by(|x, y| x.total_cmp(y));
        let nr = rows.max(1) as f64;
        let tot = a.total.max(1) as f64;
        Some(P3ShadowStats {
            step,
            v2,
            calls: a.calls,
            rows: rows as u64,
            keep_ratio: (a.keep as f64 / tot) as f32,
            forced_frac: (a.forced as f64 / tot) as f32,
            topk_frac: (a.topk as f64 / tot) as f32,
            recall_mean: if rows > 0 { (a.recalls.iter().map(|&x| x as f64).sum::<f64>() / nr) as f32 } else { 0.0 },
            recall_p1: if rows > 0 { sorted[(((rows - 1) as f32) * 0.01).floor() as usize] } else { 0.0 },
            recall_min: sorted.first().copied().unwrap_or(0.0),
            cos_mean: if rows > 0 { (a.cos_sum / nr) as f32 } else { 0.0 },
            cos_min: if rows > 0 { a.cos_min } else { 0.0 },
            recall_v1_mean: (a.v1_sum / nr) as f32,
            oracle_recall_mean: (a.oracle_sum / nr) as f32,
            overhead_ms: a.overhead_ns as f64 / 1.0e6,
        })
    }
}

#[derive(Clone, Debug)]
pub struct P3ShadowStats {
    pub step: u64,
    pub v2: bool,
    pub calls: u64,
    pub rows: u64,
    /// mean (forced + topk) / nbk  -- gate: <= 0.40
    pub keep_ratio: f32,
    pub forced_frac: f32,
    pub topk_frac: f32,
    pub recall_mean: f32,
    /// 1st percentile of per-row recall ("worst 1%")
    pub recall_p1: f32,
    pub recall_min: f32,
    pub cos_mean: f32,
    pub cos_min: f32,
    /// same rows under v1 (anchors + block_mean top-k): A/B in a single run
    pub recall_v1_mean: f32,
    /// best achievable recall with n_keep blocks (ceiling for any block-level selector)
    pub oracle_recall_mean: f32,
    /// CPU copy + eval time spent in the shadow hook this step (compare against step wall: gate < 5%)
    pub overhead_ms: f64,
}

impl P3ShadowStats {
    /// Quality gates (recall / p1 / cos / keep). Overhead < 5% is judged against step wall time.
    pub fn gate_pass(&self) -> bool {
        self.recall_mean >= GATE_RECALL_MEAN
            && self.recall_p1 >= GATE_RECALL_P1
            && self.cos_mean >= GATE_COS
            && self.keep_ratio <= GATE_KEEP_RATIO + 1e-6
    }
}

impl fmt::Display for P3ShadowStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[P3_SHADOW] v2={} step={} calls={} rows={} keep={:.3} forced={:.3} topk={:.3} \
             recall={:.4} recall_p1={:.4} recall_min={:.4} cos={:.6} cos_min={:.6} \
             recall_v1={:.4} oracle={:.4} overhead_ms={:.1} gate={}",
            self.v2 as u8,
            self.step,
            self.calls,
            self.rows,
            self.keep_ratio,
            self.forced_frac,
            self.topk_frac,
            self.recall_mean,
            self.recall_p1,
            self.recall_min,
            self.cos_mean,
            self.cos_min,
            self.recall_v1_mean,
            self.oracle_recall_mean,
            self.overhead_ms,
            if self.gate_pass() { "PASS" } else { "FAIL" }
        )
    }
}

/// Drain and reset the per-step accumulator (call once per denoising step).
pub fn take_p3_shadow_summary() -> Option<P3ShadowStats> {
    let cfg = p3_config();
    let mut g = acc().lock().unwrap_or_else(|e| e.into_inner());
    let step = STEP.load(Ordering::Relaxed);
    let s = g.finish(step, cfg.v2);
    if s.is_some() {
        STEP.fetch_add(1, Ordering::Relaxed);
    }
    s
}

/// take_p3_shadow_summary() + eprintln of the `[P3_SHADOW]` line.
pub fn log_p3_shadow_summary() -> Option<P3ShadowStats> {
    let s = take_p3_shadow_summary();
    if let Some(ref st) = s {
        eprintln!("{}", st);
    }
    s
}

// ───────────────────────────── candle glue ─────────────────────────────

/// Extract batch 0 / `head` as (row-major f32 [s, d], s, d) on CPU.
fn head_to_vec(t: &Tensor, layout: Layout, head: usize) -> candle_core::Result<(Vec<f32>, usize, usize)> {
    let (sel, s, d) = match (t.rank(), layout) {
        (4, Layout::Bhsd) => {
            let (_, h, s, d) = t.dims4()?;
            (t.narrow(0, 0, 1)?.narrow(1, head.min(h - 1), 1)?, s, d)
        }
        (4, Layout::Bshd) => {
            let (_, s, h, d) = t.dims4()?;
            (t.narrow(0, 0, 1)?.narrow(2, head.min(h - 1), 1)?, s, d)
        }
        (3, Layout::Bhsd) => {
            let (h, s, d) = t.dims3()?;
            (t.narrow(0, head.min(h - 1), 1)?, s, d)
        }
        (3, Layout::Bshd) => {
            let (s, h, d) = t.dims3()?;
            (t.narrow(1, head.min(h - 1), 1)?, s, d)
        }
        (r, _) => candle_core::bail!("p3_shadow: unsupported tensor rank {r}"),
    };
    let data = sel
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    Ok((data, s, d))
}

/// Shadow evaluation of one attention call (q: queries, k/v: keys/values, same layout).
/// Dense output is never modified. Cheap early-return when disabled or not on the `every` cadence.
pub fn p3_shadow_eval(q: &Tensor, k: &Tensor, v: &Tensor) -> candle_core::Result<()> {
    let cfg = p3_config();
    if !cfg.enabled {
        return Ok(());
    }
    let idx = CALLS.fetch_add(1, Ordering::Relaxed);
    if idx % cfg.every.max(1) != 0 {
        return Ok(());
    }
    let t0 = Instant::now();
    let (qv, sq, d) = head_to_vec(q, cfg.layout, cfg.head)?;
    let (kv, sk, dk) = head_to_vec(k, cfg.layout, cfg.head)?;
    let (vv, sv, dv) = head_to_vec(v, cfg.layout, cfg.head)?;
    if d == dk && dk == dv && sk == sv {
        let ft = if sq == sk { effective_frame_tokens(cfg) } else { 0 };
        if let Some(out) = eval_head(cfg, &qv, &kv, &vv, sq, sk, d, idx, ft) {
            acc().lock().unwrap_or_else(|e| e.into_inner()).add(&out);
        }
    }
    acc().lock().unwrap_or_else(|e| e.into_inner()).overhead_ns += t0.elapsed().as_nanos() as u64;
    Ok(())
}

/// Infallible wrapper: shadow mode must never break the dense path.
pub fn p3_shadow_hook(q: &Tensor, k: &Tensor, v: &Tensor) {
    if let Err(e) = p3_shadow_eval(q, k, v) {
        static WARNED: AtomicU64 = AtomicU64::new(0);
        if WARNED.fetch_add(1, Ordering::Relaxed) == 0 {
            eprintln!("[P3_SHADOW] eval error (ignored): {e}");
        }
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
        }
        fn gauss(&mut self) -> f32 {
            let mut s = 0.0;
            for _ in 0..12 {
                s += self.next_f32();
            }
            s - 6.0
        }
    }

    fn zero_stats(n: usize, d: usize) -> BlockStats {
        BlockStats {
            n,
            d,
            mean: vec![0.0; n * d],
            res: vec![0.0; n],
        }
    }

    #[test]
    fn test_def429_p3_v2_neighbor_and_cs() {
        // (1) forced anchor + local + temporal structure, budget accounting
        let cfg = P3Config {
            block: 8,
            temporal_radius: 1,
            ..P3Config::default()
        };
        let nbk = 60usize;
        let ks = zero_stats(nbk, 4);
        let sel = select_blocks(&cfg, 30, nbk, &[0.0; 4], 0.0, &ks, nbk * 8, 80, 0.5);
        assert!(sel.keep[0], "anchor block kept");
        assert!(sel.keep[30], "diagonal block kept");
        for b in 27..=33 {
            assert!(sel.keep[b], "local window block {b}");
        }
        assert!(sel.keep[20] && sel.keep[40], "frame-aligned temporal neighbours (+-80 tokens = 10 blocks)");
        assert_eq!(sel.n_forced, 14);
        assert_eq!(sel.n_keep, 24);
        assert_eq!(sel.n_topk, 10);
        assert_eq!(sel.keep.iter().filter(|&&x| x).count(), 24);
        assert!(24.0 / nbk as f32 <= GATE_KEEP_RATIO + 1e-6);
        assert!(sel.n_forced as f32 / nbk as f32 <= cfg.forced_cap + 1e-6);

        // v1 mode: anchors only, rest top-k, same total budget
        let cfg1 = P3Config { v2: false, ..cfg.clone() };
        let s1 = select_blocks(&cfg1, 30, nbk, &[0.0; 4], 0.0, &ks, nbk * 8, 80, 0.5);
        assert_eq!(s1.n_forced, 1);
        assert_eq!(s1.n_forced + s1.n_topk, 24);

        // (2) Cauchy-Schwarz residual term: zero-mean / high-residual block gets picked
        let nbk = 40usize;
        let mut ks = zero_stats(nbk, 2);
        ks.res[17] = 10.0;
        for b in 0..nbk {
            if b != 17 {
                ks.res[b] = 1.0;
            }
        }
        let base = P3Config {
            block: 8,
            keep_ratio: 0.25,
            anchor_blocks: Some(1),
            local_blocks: Some(1),
            temporal_radius: 0,
            alpha_res: 1.0,
            ..P3Config::default()
        };
        let with_cs = select_blocks(&base, 0, nbk, &[0.0; 2], 1.0, &ks, nbk * 8, 0, 1.0);
        assert!(with_cs.keep[17], "CS residual score must pull in the outlier block");
        let no_cs = select_blocks(&P3Config { alpha_res: 0.0, ..base.clone() }, 0, nbk, &[0.0; 2], 1.0, &ks, nbk * 8, 0, 1.0);
        assert!(!no_cs.keep[17], "alpha_res=0 (pure block_mean) cannot see it");

        // (3) end-to-end: strongly diagonal attention => v2 recall/cos ~ 1 under keep <= 0.40
        let (s, d) = (640usize, 32usize);
        let mut rng = Lcg(0x5EED_429);
        let q: Vec<f32> = (0..s * d).map(|_| 2.0 * rng.gauss()).collect();
        let k = q.clone();
        let v: Vec<f32> = (0..s * d).map(|_| rng.gauss()).collect();
        let cfg = P3Config {
            block: 16,
            threads: 2,
            rows_per_qblock: 16,
            ..P3Config::default()
        };
        let out = eval_head(&cfg, &q, &k, &v, s, s, d, 0, 0).expect("eval");
        let mut a = Accum::new();
        a.add(&out);
        let st = a.finish(0, true).unwrap();
        assert!(st.keep_ratio <= GATE_KEEP_RATIO + 1e-6, "keep={}", st.keep_ratio);
        assert!(st.recall_mean >= 0.99, "recall={}", st.recall_mean);
        assert!(st.cos_mean >= 0.999, "cos={}", st.cos_mean);
        assert!((st.forced_frac + st.topk_frac - st.keep_ratio).abs() < 1e-5);
        assert!(st.oracle_recall_mean + 1e-4 >= st.recall_mean);
    }

    #[test]
    fn test_def424_p3_shadow_stats() {
        let mut a = Accum::new();
        let rows: Vec<RowResult> = (0..200)
            .map(|i| RowResult {
                recall: if i == 0 { 0.5 } else { 1.0 },
                cos: 1.0,
                recall_v1: 0.8,
                oracle: 1.0,
            })
            .collect();
        a.add(&EvalOut {
            rows,
            forced_blocks: 10,
            topk_blocks: 14,
            keep_blocks: 24,
            total_blocks: 60,
        });
        let st = a.finish(3, true).unwrap();
        assert_eq!(st.step, 3);
        assert_eq!(st.rows, 200);
        assert!((st.keep_ratio - 0.4).abs() < 1e-6);
        assert!((st.forced_frac - 10.0 / 60.0).abs() < 1e-6);
        assert!((st.topk_frac - 14.0 / 60.0).abs() < 1e-6);
        assert!((st.recall_min - 0.5).abs() < 1e-6);
        assert!(st.recall_mean > 0.99);
        // worst 1% of 200 rows is index floor(199*0.01)=1 -> 1.0 (only one bad row)
        assert!((st.recall_p1 - 1.0).abs() < 1e-6);
        assert!(st.gate_pass());
        let line = format!("{st}");
        assert!(line.starts_with("[P3_SHADOW]") && line.contains("gate=PASS"));
        assert!(a.finish(4, true).is_none(), "accumulator was reset");
    }
}

pub fn p3_shadow_log_step(_step: usize) {
    if !p3_shadow_enabled() { return; }
    let _ = log_p3_shadow_summary();
}
