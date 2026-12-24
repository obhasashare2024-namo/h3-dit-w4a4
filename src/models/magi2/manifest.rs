use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use crate::models::magi2::config::{is_mm_layer, is_moe_layer, NUM_LAYERS};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DTypeTag {
    F32,
    F16,
    BF16,
    U32,
}

impl DTypeTag {
    pub fn from_safetensors(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U32" => Ok(Self::U32),
            other => bail!("unexpected MAGI-2 safetensors dtype `{other}`"),
        }
    }
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::F16 | Self::BF16 => 2,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub shard_idx: usize,
    pub file_offset: u64,
    pub nbytes: usize,
    pub dtype: DTypeTag,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct ShardInfo {
    pub path: PathBuf,
    pub file_len: u64,
}

#[derive(Debug, Clone)]
pub struct Magi2Manifest {
    pub shards: Vec<ShardInfo>,
    pub tensors: BTreeMap<String, TensorLoc>,
    pub moe_total_bytes: u64,
    pub non_moe_total_bytes: u64,
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub fn is_moe_expert_key(k: &str) -> bool {
    k.contains(".mlp.moe_mlp.W_gate.")
        || k.contains(".mlp.moe_mlp.W_up.")
        || k.contains(".mlp.moe_mlp.W_down.")
}

/// Detect whether `dir` is a MAGI-2-preview W4A4 checkpoint directory (56 shards or `preview/` subdir).
pub fn resolve_preview_dir(path: &Path) -> Option<PathBuf> {
    let candidates = [path.to_path_buf(), path.join("preview")];
    for c in candidates {
        if c.is_dir() && c.join("model-00001-of-00056.safetensors").is_file() {
            return Some(c);
        }
    }
    None
}

impl Magi2Manifest {
    pub fn scan(dir: &Path) -> Result<Self> {
        let preview = resolve_preview_dir(dir)
            .with_context(|| format!("MAGI-2 preview shards not found in {}", dir.display()))?;
        let mut paths = Vec::new();
        for ent in std::fs::read_dir(&preview)? {
            let p = ent?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                paths.push(p);
            }
        }
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors shards in {}", preview.display());
        }

        let mut shards = Vec::with_capacity(paths.len());
        let mut tensors = BTreeMap::new();
        let mut moe_total_bytes = 0u64;
        let mut non_moe_total_bytes = 0u64;

        for (shard_idx, path) in paths.into_iter().enumerate() {
            let mut f = File::open(&path)
                .with_context(|| format!("open shard {}", path.display()))?;
            let file_len = f.metadata()?.len();
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf);
            if header_len > 64 * 1024 * 1024 || 8 + header_len > file_len {
                bail!("invalid safetensors header length {header_len} in {}", path.display());
            }
            let mut hdr_buf = vec![0u8; header_len as usize];
            f.read_exact(&mut hdr_buf)?;
            let _ = f.seek(SeekFrom::Start(0))?;
            let data_base = 8u64 + header_len;

            let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
                .with_context(|| format!("parse header JSON in {}", path.display()))?;
            for (k, v) in map {
                if k == "__metadata__" {
                    continue;
                }
                let entry: RawEntry = serde_json::from_value(v)
                    .with_context(|| format!("parse entry `{k}` in {}", path.display()))?;
                let dtype = DTypeTag::from_safetensors(&entry.dtype)?;
                let [o0, o1] = entry.data_offsets;
                if o1 < o0 || data_base + o1 > file_len {
                    bail!("bad offsets [{o0}, {o1}] for `{k}` in {}", path.display());
                }
                let nbytes = (o1 - o0) as usize;
                let expected: usize = entry.shape.iter().copied().product::<usize>() * dtype.elem_bytes();
                if expected != nbytes {
                    bail!("byte mismatch for `{k}`: expected {expected}, got {nbytes}");
                }
                if is_moe_expert_key(&k) {
                    moe_total_bytes += nbytes as u64;
                } else {
                    non_moe_total_bytes += nbytes as u64;
                }
                if tensors.insert(
                    k.clone(),
                    TensorLoc {
                        shard_idx,
                        file_offset: data_base + o0,
                        nbytes,
                        dtype,
                        shape: entry.shape,
                    },
                ).is_some() {
                    bail!("duplicate tensor `{k}` across shards");
                }
            }
            shards.push(ShardInfo { path, file_len });
        }

        let m = Self {
            shards,
            tensors,
            moe_total_bytes,
            non_moe_total_bytes,
        };
        m.validate()?;
        Ok(m)
    }

    pub fn validate(&self) -> Result<()> {
        for req in [
            "pre_adapter.audio_embedder.weight",
            "pre_adapter.text_embedder.weight",
            "pre_adapter.video_embedder.weight",
            "pre_adapter.rope.bands",
            "post_adapter.final_linear_audio.weight",
            "post_adapter.final_linear_video.weight",
            "post_adapter.final_norm_audio.weight",
            "post_adapter.final_norm_video.weight",
        ] {
            if !self.tensors.contains_key(req) {
                bail!("manifest missing global tensor `{req}`");
            }
        }
        for l in 0..NUM_LAYERS {
            let need_attn = [
                format!("block.layers.{l}.attention.linear_qkv.qweight_preswizzled"),
                format!("block.layers.{l}.attention.linear_qkv.scales_group256"),
                format!("block.layers.{l}.attention.linear_proj.qweight_preswizzled"),
                format!("block.layers.{l}.attention.linear_g.qweight_preswizzled"),
                format!("block.layers.{l}.attention.sinks"),
                format!("block.layers.{l}.mhc_norm.weight"),
                format!("block.layers.{l}.mhc_phi_fused_attn"),
                format!("block.layers.{l}.mhc_phi_fused_mlp"),
            ];
            for k in &need_attn {
                if !self.tensors.contains_key(k) {
                    bail!("manifest missing `{k}`");
                }
            }
            let qnorm = self.get(&format!("block.layers.{l}.attention.q_norm.weight"))?;
            let exp_qnorm = if is_mm_layer(l) { vec![384] } else { vec![128] };
            if qnorm.shape != exp_qnorm {
                bail!("layer {l} q_norm shape {:?} != {:?}", qnorm.shape, exp_qnorm);
            }
            if is_moe_layer(l) {
                for suf in [
                    "mlp.moe_mlp.W_gate.qweight_preswizzled",
                    "mlp.moe_mlp.W_gate.scales_group256",
                    "mlp.moe_mlp.W_up.qweight_preswizzled",
                    "mlp.moe_mlp.W_up.scales_group256",
                    "mlp.moe_mlp.W_down.qweight_preswizzled",
                    "mlp.moe_mlp.W_down.scales_group256",
                    "mlp.moe_mlp.gate.qweight_preswizzled",
                    "mlp.moe_mlp.router.expert_bias",
                ] {
                    let k = format!("block.layers.{l}.{suf}");
                    if !self.tensors.contains_key(&k) {
                        bail!("manifest missing MoE tensor `{k}`");
                    }
                }
            } else {
                for suf in [
                    "mlp.up_gate_proj.qweight_preswizzled",
                    "mlp.down_proj.qweight_preswizzled",
                ] {
                    let k = format!("block.layers.{l}.{suf}");
                    if !self.tensors.contains_key(&k) {
                        bail!("manifest missing dense mm tensor `{k}`");
                    }
                }
            }
        }
        Ok(())
    }

    pub fn get(&self, key: &str) -> Result<&TensorLoc> {
        self.tensors
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{key}` in manifest"))
    }
}
