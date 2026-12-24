use anyhow::{bail, Result};

pub const NUM_LAYERS: usize = 40;
pub const NUM_MOE_LAYERS: usize = 36;
pub const MOE_START_LAYER: usize = 2;
pub const MOE_END_LAYER: usize = 37; // inclusive
pub const HIDDEN_SIZE: usize = 3072;
pub const NUM_STREAMS: usize = 4;
pub const STREAM_DIM: usize = NUM_STREAMS * HIDDEN_SIZE; // 12288
pub const HEAD_DIM: usize = 128;
pub const NUM_HEADS_Q: usize = 24;
pub const NUM_HEADS_KV: usize = 24;
pub const NUM_MOE_HEADS: usize = 12;
pub const EXPERTS_PER_HEAD: usize = 256;
pub const TOTAL_EXPERTS: usize = NUM_MOE_HEADS * EXPERTS_PER_HEAD; // 3072
pub const EXPERT_DIM: usize = 256;
pub const EXPERT_INTER: usize = 1280;
pub const TOP_K: usize = 6;
pub const ROUTE_SCALE: f32 = 4.9;
pub const MHC_SK_ITERS: usize = 20;
pub const MHC_SK_EPS: f32 = 1e-12;
pub const RMS_EPS: f32 = 1e-6;
pub const NUM_MODALITIES: usize = 3;

#[inline]
pub fn is_mm_layer(layer: usize) -> bool {
    matches!(layer, 0 | 1 | 38 | 39)
}

#[inline]
pub fn is_moe_layer(layer: usize) -> bool {
    (MOE_START_LAYER..=MOE_END_LAYER).contains(&layer)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WdownMode {
    Fp32,
    Int8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateUpMode {
    Fold,
    FiveGroup,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnMode {
    F32,
    Dp4a,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearMode {
    F32,
    Int8,
}

#[derive(Debug, Clone)]
pub struct Magi2Config {
    pub wdown_mode: WdownMode,
    pub wdown_fp32_layers: Option<(usize, usize)>,
    pub gateup_mode: GateUpMode,
    pub attn_mode: AttnMode,
    pub linear_mode: LinearMode,
    pub attn_tile_q: usize,
    pub attn_tile_k: usize,
    pub profile: bool,
    pub profile_detail: bool,
    pub min_avail_gib: f64,
    pub min_avail_after_slab_gib: f64,
}

impl Magi2Config {
    pub fn from_env() -> Result<Self> {
        let wdown_mode = match std::env::var("H3_MAGI2_WDOWN").as_deref() {
            Ok("i8") | Err(_) => WdownMode::Int8,
            Ok("fp32") => WdownMode::Fp32,
            Ok(other) => bail!("invalid H3_MAGI2_WDOWN=`{other}` (expected fp32|i8)"),
        };
        let wdown_fp32_layers = match std::env::var("H3_MAGI2_WDOWN_FP32_LAYERS") {
            Ok(s) if !s.trim().is_empty() => {
                let (a, b) = s.trim().split_once('-')
                    .ok_or_else(|| anyhow::anyhow!("invalid H3_MAGI2_WDOWN_FP32_LAYERS=`{s}` (expected a-b)"))?;
                let lo: usize = a.parse()?;
                let hi: usize = b.parse()?;
                if lo > hi || hi >= NUM_LAYERS {
                    bail!("H3_MAGI2_WDOWN_FP32_LAYERS range {lo}-{hi} out of bounds");
                }
                Some((lo, hi))
            }
            _ => None,
        };
        let gateup_mode = match std::env::var("H3_MAGI2_GATEUP").as_deref() {
            Ok("fold") | Err(_) => GateUpMode::Fold,
            Ok("5g") => GateUpMode::FiveGroup,
            Ok(other) => bail!("invalid H3_MAGI2_GATEUP=`{other}` (expected fold|5g)"),
        };
        let attn_mode = match std::env::var("H3_MAGI2_ATTN").as_deref() {
            Ok("f32") | Err(_) => AttnMode::F32,
            Ok("dp4a") => AttnMode::Dp4a,
            Ok(other) => bail!("invalid H3_MAGI2_ATTN=`{other}` (expected f32|dp4a)"),
        };
        let linear_mode = match std::env::var("H3_MAGI2_LINEAR").as_deref() {
            Ok("f32") | Err(_) => LinearMode::F32,
            Ok("i8") => LinearMode::Int8,
            Ok(other) => bail!("invalid H3_MAGI2_LINEAR=`{other}` (expected f32|i8)"),
        };
        let profile = matches!(std::env::var("H3_PROFILE").as_deref(), Ok("1" | "true" | "yes"));
        let profile_detail = matches!(std::env::var("H3_MAGI2_PROFILE_DETAIL").as_deref(), Ok("1" | "true" | "yes"));
        Ok(Self {
            wdown_mode,
            wdown_fp32_layers,
            gateup_mode,
            attn_mode,
            linear_mode,
            attn_tile_q: 4096,
            attn_tile_k: 2048,
            profile,
            profile_detail,
            min_avail_gib: 60.0,
            min_avail_after_slab_gib: 8.0,
        })
    }

    pub fn layer_wdown_is_fp32(&self, layer: usize) -> bool {
        match self.wdown_mode {
            WdownMode::Fp32 => true,
            WdownMode::Int8 => self
                .wdown_fp32_layers
                .map_or(false, |(lo, hi)| layer >= lo && layer <= hi),
        }
    }
}
