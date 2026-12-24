//! GPU-resident non-MoE weight store for MAGI-2 (2.763 GiB packed W4 + F32 norms/mHC/adapters).
use anyhow::Result;
use candle_core::cuda_backend::cudarc::driver::sys;

use crate::backends::magi2_sm61_ffi::DevBuf;
use crate::models::magi2::config::{is_mm_layer, is_moe_layer, NUM_LAYERS, STREAM_DIM};
use crate::models::magi2::loader::read_tensor_bytes;
use crate::models::magi2::manifest::Magi2Manifest;

pub struct W4Gpu {
    pub qw: DevBuf,
    pub sc: DevBuf,
    pub n_raw: usize,
    pub k_raw: usize,
    pub num_experts: usize,
}

impl W4Gpu {
    pub fn load(manifest: &Magi2Manifest, prefix: &str, num_experts: usize, stream: sys::CUstream) -> Result<Self> {
        let ql = manifest.get(&format!("{prefix}.qweight_preswizzled"))?;
        let n_raw = ql.shape[0] * 8;
        let k_raw = ql.shape[1] * 64;
        let qb = read_tensor_bytes(manifest, &format!("{prefix}.qweight_preswizzled"))?;
        let sb = read_tensor_bytes(manifest, &format!("{prefix}.scales_group256"))?;
        let qw = DevBuf::alloc(qb.len())?;
        let sc = DevBuf::alloc(sb.len())?;
        qw.h2d_async(0, qb.as_ptr(), qb.len(), stream)?;
        sc.h2d_async(0, sb.as_ptr(), sb.len(), stream)?;
        Ok(Self { qw, sc, n_raw, k_raw, num_experts })
    }
}

fn up_f32_bytes(manifest: &Magi2Manifest, key: &str, stream: sys::CUstream) -> Result<DevBuf> {
    let b = read_tensor_bytes(manifest, key)?;
    let d = DevBuf::alloc(b.len())?;
    d.h2d_async(0, b.as_ptr(), b.len(), stream)?;
    Ok(d)
}

/// Upload transposed [12288, 24] -> [24, 12288] for coalesced float4 mHC reads.
fn up_phi_t(manifest: &Magi2Manifest, key: &str, stream: sys::CUstream) -> Result<DevBuf> {
    let b = read_tensor_bytes(manifest, key)?;
    let src: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut dst = vec![0.0f32; 24 * STREAM_DIM];
    for r in 0..STREAM_DIM {
        for o in 0..24 {
            dst[o * STREAM_DIM + r] = src[r * 24 + o];
        }
    }
    let d = DevBuf::alloc(dst.len() * 4)?;
    d.h2d_async(0, dst.as_ptr() as *const u8, dst.len() * 4, stream)?;
    Ok(d)
}

pub struct LayerGpuWeights {
    pub is_mm: bool,
    pub attn_num_mod: usize,
    // mHC
    pub mhc_norm_w: DevBuf,
    pub mhc_phi_attn_t: DevBuf,
    pub mhc_phi_mlp_t: DevBuf,
    pub mhc_alpha_pre_attn: DevBuf,
    pub mhc_bias_pre_attn: DevBuf,
    pub mhc_alpha_post_attn: DevBuf,
    pub mhc_bias_post_attn: DevBuf,
    pub mhc_alpha_res_attn: DevBuf,
    pub mhc_bias_res_attn: DevBuf,
    pub mhc_alpha_pre_mlp: DevBuf,
    pub mhc_bias_pre_mlp: DevBuf,
    pub mhc_alpha_post_mlp: DevBuf,
    pub mhc_bias_post_mlp: DevBuf,
    pub mhc_alpha_res_mlp: DevBuf,
    pub mhc_bias_res_mlp: DevBuf,
    // Attention
    pub attn_pre_norm: DevBuf,
    pub q_norm: DevBuf,
    pub k_norm: DevBuf,
    pub sinks: DevBuf,
    pub linear_qkv: W4Gpu,
    pub linear_proj: W4Gpu,
    pub linear_g: W4Gpu,
    // MLP
    pub mlp_pre_norm: DevBuf,
    // Dense mm layers [0,1,38,39]
    pub up_gate_proj: Option<W4Gpu>,
    pub down_proj: Option<W4Gpu>,
    // MoE layers [2..37] dense parts
    pub split_linear: Option<W4Gpu>,
    pub merge_linear: Option<W4Gpu>,
    pub shared_fc1: Option<W4Gpu>,
    pub shared_fc2: Option<W4Gpu>,
    pub mod_shared_fc1: Option<W4Gpu>,
    pub mod_shared_fc2: Option<W4Gpu>,
    pub router_gate: Option<W4Gpu>,
    pub router_bias: Option<DevBuf>,
}

pub struct GlobalAdaptersGpu {
    pub video_emb_w: DevBuf,
    pub video_emb_b: DevBuf,
    pub audio_emb_w: DevBuf,
    pub audio_emb_b: DevBuf,
    pub text_emb_w: DevBuf,
    pub text_emb_b: DevBuf,
    pub final_norm_video: DevBuf,
    pub final_norm_audio: DevBuf,
    pub final_linear_video: DevBuf,
    pub final_linear_audio: DevBuf,
    pub rope_bands: Vec<f32>,
}

pub struct Magi2GpuWeights {
    pub adapters: GlobalAdaptersGpu,
    pub layers: Vec<LayerGpuWeights>,
}

impl Magi2GpuWeights {
    pub fn load_all(manifest: &Magi2Manifest, stream: sys::CUstream) -> Result<Self> {
        let rope_b = read_tensor_bytes(manifest, "pre_adapter.rope.bands")?;
        let rope_bands: Vec<f32> = rope_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let adapters = GlobalAdaptersGpu {
            video_emb_w: up_f32_bytes(manifest, "pre_adapter.video_embedder.weight", stream)?,
            video_emb_b: up_f32_bytes(manifest, "pre_adapter.video_embedder.bias", stream)?,
            audio_emb_w: up_f32_bytes(manifest, "pre_adapter.audio_embedder.weight", stream)?,
            audio_emb_b: up_f32_bytes(manifest, "pre_adapter.audio_embedder.bias", stream)?,
            text_emb_w: up_f32_bytes(manifest, "pre_adapter.text_embedder.weight", stream)?,
            text_emb_b: up_f32_bytes(manifest, "pre_adapter.text_embedder.bias", stream)?,
            final_norm_video: up_f32_bytes(manifest, "post_adapter.final_norm_video.weight", stream)?,
            final_norm_audio: up_f32_bytes(manifest, "post_adapter.final_norm_audio.weight", stream)?,
            final_linear_video: up_f32_bytes(manifest, "post_adapter.final_linear_video.weight", stream)?,
            final_linear_audio: up_f32_bytes(manifest, "post_adapter.final_linear_audio.weight", stream)?,
            rope_bands,
        };
        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            layers.push(Self::load_layer(manifest, l, stream)?);
        }
        crate::backends::magi2_sm61_ffi::check_cu(
            unsafe { sys::cuStreamSynchronize(stream) },
            "cuStreamSynchronize(weights)",
        )?;
        Ok(Self { adapters, layers })
    }

    pub fn load_layer(manifest: &Magi2Manifest, l: usize, stream: sys::CUstream) -> Result<LayerGpuWeights> {
        let is_mm = is_mm_layer(l);
        let nm = if is_mm { 3 } else { 1 };
        let p = format!("block.layers.{l}");
        let (up_gate_proj, down_proj, split_linear, merge_linear, shared_fc1, shared_fc2, mod_shared_fc1, mod_shared_fc2, router_gate, router_bias) = if is_moe_layer(l) {
            (
                None,
                None,
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.split_linear"), 1, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.merge_linear"), 1, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.shared_expert_fc1"), 1, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.shared_expert_fc2"), 1, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.modality_specific_shared_expert_fc1"), 3, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.modality_specific_shared_expert_fc2"), 3, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.moe_mlp.gate"), 1, stream)?),
                Some(up_f32_bytes(manifest, &format!("{p}.mlp.moe_mlp.router.expert_bias"), stream)?),
            )
        } else {
            (
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.up_gate_proj"), 3, stream)?),
                Some(W4Gpu::load(manifest, &format!("{p}.mlp.down_proj"), 3, stream)?),
                None, None, None, None, None, None, None, None,
            )
        };
        Ok(LayerGpuWeights {
            is_mm,
            attn_num_mod: nm,
            mhc_norm_w: up_f32_bytes(manifest, &format!("{p}.mhc_norm.weight"), stream)?,
            mhc_phi_attn_t: up_phi_t(manifest, &format!("{p}.mhc_phi_fused_attn"), stream)?,
            mhc_phi_mlp_t: up_phi_t(manifest, &format!("{p}.mhc_phi_fused_mlp"), stream)?,
            mhc_alpha_pre_attn: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_pre_attn"), stream)?,
            mhc_bias_pre_attn: up_f32_bytes(manifest, &format!("{p}.mhc_bias_pre_attn"), stream)?,
            mhc_alpha_post_attn: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_post_attn"), stream)?,
            mhc_bias_post_attn: up_f32_bytes(manifest, &format!("{p}.mhc_bias_post_attn"), stream)?,
            mhc_alpha_res_attn: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_res_attn"), stream)?,
            mhc_bias_res_attn: up_f32_bytes(manifest, &format!("{p}.mhc_bias_res_attn"), stream)?,
            mhc_alpha_pre_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_pre_mlp"), stream)?,
            mhc_bias_pre_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_bias_pre_mlp"), stream)?,
            mhc_alpha_post_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_post_mlp"), stream)?,
            mhc_bias_post_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_bias_post_mlp"), stream)?,
            mhc_alpha_res_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_alpha_res_mlp"), stream)?,
            mhc_bias_res_mlp: up_f32_bytes(manifest, &format!("{p}.mhc_bias_res_mlp"), stream)?,
            attn_pre_norm: up_f32_bytes(manifest, &format!("{p}.attention.pre_norm.weight"), stream)?,
            q_norm: up_f32_bytes(manifest, &format!("{p}.attention.q_norm.weight"), stream)?,
            k_norm: up_f32_bytes(manifest, &format!("{p}.attention.k_norm.weight"), stream)?,
            sinks: up_f32_bytes(manifest, &format!("{p}.attention.sinks"), stream)?,
            linear_qkv: W4Gpu::load(manifest, &format!("{p}.attention.linear_qkv"), nm, stream)?,
            linear_proj: W4Gpu::load(manifest, &format!("{p}.attention.linear_proj"), nm, stream)?,
            linear_g: W4Gpu::load(manifest, &format!("{p}.attention.linear_g"), nm, stream)?,
            mlp_pre_norm: up_f32_bytes(manifest, &format!("{p}.mlp.pre_norm.weight"), stream)?,
            up_gate_proj, down_proj,
            split_linear, merge_linear, shared_fc1, shared_fc2, mod_shared_fc1, mod_shared_fc2,
            router_gate, router_bias,
        })
    }
}
