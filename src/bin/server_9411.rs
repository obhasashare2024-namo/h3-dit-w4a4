use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::fs::File;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{mpsc as std_mpsc, Arc, RwLock};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use h3_rs::config::{MemoryConfig, RuntimeOpts};
use h3_rs::preset_ini::{resolve_safe_path, ModelPreset, PresetConfig, PresetResolveError};
use h3_rs::dit::{Dit, DitCond, KeyframeCond};
use h3_rs::sampling::{sample_denoised, simple_sigmas, Sampler};
use ntex::util::Bytes;
use ntex::web::{self, App, HttpResponse, HttpServer};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

#[derive(Parser, Debug)]
#[command(name = "server_9411", about = "Unified Pure-Rust H3 + LTX-2.5 Multi-Module Microservice (DiT or VAE on 900x/9411)")]
struct Args {
    #[arg(long, default_value = "9411")]
    port: u16,

    /// Service module mode: "dit" (/sample -> .edlat) or "vae" (/decode -> .mp4 + .wav)
    #[arg(long, default_value = "dit")]
    mode: String,

    #[arg(long, env = "H3_MODELS_DIR", default_value = "/mnt/4tbs/models")]
    models_dir: PathBuf,

    #[arg(long, default_value = "/mnt/2tbnvS/models/minimax_h3_fl2va_hyperflow_flash_14b_w4a4_preswizzled.safetensors")]
    model: String,

    #[arg(long, default_value = "minimax_h3_video_vae_fp16.safetensors")]
    video_vae: String,

    #[arg(long, default_value = "minimax_h3_audio_vae_fp32.safetensors")]
    audio_vae: String,

    #[arg(long, default_value = "cpu")]
    video_device: String,

    #[arg(long, default_value = "cpu")]
    audio_device: String,

    #[arg(long, default_value_t = -1)]
    blocks: i64,

    #[arg(long, default_value_t = -1)]
    vram_blocks: i64,

    #[arg(long, default_value_t = -1)]
    ram_blocks: i64,

    #[arg(long, default_value_t = -1)]
    disk_blocks: i64,

    #[arg(long)]
    tier_ratio: Option<String>,

    #[arg(long, default_value_t = 1.0)]
    reserve_gb: f64,

    #[arg(long, default_value_t = 4096)]
    token_chunk: usize,

    #[arg(long, default_value_t = 2048)]
    mlp_chunk: usize,

    #[arg(long, default_value = "attn8")]
    attn: String,

    #[arg(long, default_value_t = true)]
    streaming: bool,

    /// Lazy-load DiT on first /sample request instead of preloading at startup
    #[arg(long, default_value_t = false)]
    lazy_load: bool,

    /// DEF-413: path to h3-models.ini whitelist & per-model presets
    #[arg(long = "models-preset")]
    models_preset: Option<PathBuf>,

    /// DEF-413: max simultaneous resident DiT models (single-slot worker supports 1)
    #[arg(long = "models-max", default_value_t = 1)]
    models_max: usize,

    /// DEF-413: disable automatic model loading on /sample (require POST /models/load)
    #[arg(long = "no-models-autoload", default_value_t = false)]
    no_models_autoload: bool,

    /// DEF-420: validate preset directory/file offline and exit (0 = valid, non-zero = invalid)
    #[arg(long = "check-presets")]
    check_presets: Option<PathBuf>,
}

#[derive(Deserialize, Debug)]
struct SampleReq {
    latent_path: String,
    #[serde(default = "default_output_path")]
    output_path: String,
    #[serde(default = "default_steps")]
    steps: usize,
    #[serde(default = "default_seed")]
    seed: u64,
    /// DEF-409: optional DiT model path, filename, or alias (h3/h3-flash/h3-pruned/ltx25)
    #[serde(default)]
    model: Option<String>,
}

fn default_output_path() -> String {
    "/mnt/R2D/tmp/minimax_bridge/stage2_denoised_w4a4_9411.edlat".to_string()
}
fn default_steps() -> usize { 6 }
fn default_seed() -> u64 { 42 }

#[derive(Serialize, Debug)]
struct SampleResp {
    status: String,
    model: String,
    out_path: String,
    file_size: u64,
    steps: usize,
    elapsed_seconds: f64,
    seconds_per_step: f64,
    resident_blocks: String,
    tier_distribution: String,
}

#[derive(Debug, Default, Clone, serde::Serialize)]
struct DitRuntimeState {
    status: String,
    active_model: Option<String>,
    active_path: Option<String>,
    active_arch: Option<String>,
    active_tiers: Option<String>,
    last_error: Option<String>,
    total_swaps: u64,
    total_requests: u64,
}

#[derive(Clone)]
struct DitRouterCtx {
    models_dir: PathBuf,
    default_model: String,
    runtime: Arc<RwLock<DitRuntimeState>>,
    preset: Arc<RwLock<Option<Arc<PresetConfig>>>>,
    preset_source: Option<PathBuf>,
    preset_generation: Arc<AtomicU64>,
    reload_lock: Arc<tokio::sync::Mutex<()>>,
    registry_lock: Arc<tokio::sync::Mutex<()>>,
    inflight_samples: Arc<AtomicUsize>,
    is_vae: bool,
    models_max: usize,
    models_autoload: bool,
    cli_blocks: i64,
}

impl DitRouterCtx {
    fn preset_snapshot(&self) -> Option<Arc<PresetConfig>> {
        self.preset.read().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

struct InflightGuard(Arc<AtomicUsize>);
impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

const DEF409_MODEL_ALIASES: &[(&str, &str)] = &[
    ("h3", "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"),
    ("h3-flash", "minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors"),
    ("h3-pruned", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    ("ltx25", "ltx25_uncensored_v1.1-Q4_K_M.gguf"),
];

fn is_supported_dit_ext(path: &std::path::Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("safetensors" | "gguf")
    )
}

fn resolve_dit_model_path(requested: Option<&str>, default_model: &str, models_dir: &std::path::Path) -> std::result::Result<(String, PathBuf), (u16, String)> {
    let raw = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s,
        None => {
            let p = PathBuf::from(default_model);
            let canon = std::fs::canonicalize(&p).unwrap_or(p);
            return Ok((default_model.to_string(), canon));
        }
    };

    let diffusion_dir = models_dir.join("diffusion_models");
    let lowered = raw.to_ascii_lowercase();
    if let Some((_, preferred_file)) = DEF409_MODEL_ALIASES.iter().find(|(a, _)| *a == lowered.as_str()) {
        let cand = diffusion_dir.join(preferred_file);
        if cand.is_file() {
            let canon = std::fs::canonicalize(&cand).unwrap_or(cand);
            return Ok((preferred_file.to_string(), canon));
        }
        return Err((404, format!("alias {raw} target {} not found", cand.display())));
    }

    let req_path = std::path::Path::new(raw);
    if req_path.is_absolute() {
        if !req_path.is_file() {
            return Err((404, format!("model file does not exist: {}", req_path.display())));
        }
        if !is_supported_dit_ext(req_path) {
            return Err((400, format!("unsupported model extension: {}", req_path.display())));
        }
        let canon = std::fs::canonicalize(req_path).unwrap_or_else(|_| req_path.to_path_buf());
        return Ok((raw.to_string(), canon));
    }

    // Reject path traversal
    if req_path.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
        return Err((400, format!("invalid relative model path: {raw}")));
    }

    let in_diff = diffusion_dir.join(raw);
    if in_diff.is_file() && is_supported_dit_ext(&in_diff) {
        let canon = std::fs::canonicalize(&in_diff).unwrap_or(in_diff);
        return Ok((raw.to_string(), canon));
    }
    let in_root = models_dir.join(raw);
    if in_root.is_file() && is_supported_dit_ext(&in_root) {
        let canon = std::fs::canonicalize(&in_root).unwrap_or(in_root);
        return Ok((raw.to_string(), canon));
    }
    Err((404, format!("unknown model: {raw} (not found in {})", diffusion_dir.display())))
}

#[derive(Clone, Default)]
struct TierOverride {
    blocks: Option<i64>,
    vram_blocks: Option<i64>,
    ram_blocks: Option<i64>,
    disk_blocks: Option<i64>,
    tier_ratio: Option<String>,
    offload: Option<String>,
    reserve_gb: Option<f64>,
    token_chunk: Option<usize>,
    mlp_chunk: Option<usize>,
    runtime_opts: RuntimeOpts,
}

impl TierOverride {
    fn from_preset(p: &ModelPreset, cli_blocks: i64) -> Option<Self> {
        let ov = Self {
            blocks: if cli_blocks < 0 { p.blocks } else { None },
            vram_blocks: p.vram_blocks,
            ram_blocks: p.ram_blocks,
            disk_blocks: p.disk_blocks,
            tier_ratio: p.tier_ratio.clone(),
            offload: p.offload.clone(),
            reserve_gb: p.reserve_gb,
            token_chunk: p.token_chunk,
            mlp_chunk: p.mlp_chunk,
            runtime_opts: p.runtime_opts.clone(),
        };
        if ov.blocks.is_some() || ov.vram_blocks.is_some() || ov.ram_blocks.is_some()
            || ov.disk_blocks.is_some() || ov.tier_ratio.is_some() || ov.offload.is_some()
            || ov.reserve_gb.is_some() || ov.token_chunk.is_some() || ov.mlp_chunk.is_some()
            || ov.runtime_opts != RuntimeOpts::default()
        { Some(ov) } else { None }
    }
}

struct SampleJob {
    req: SampleReq,
    resolved_model_name: String,
    resolved_model_path: PathBuf,
    blocks_override: Option<TierOverride>,
    require_loaded: bool,
    reply: oneshot::Sender<Result<SampleResp>>,
}

#[derive(Serialize)]
struct ModelOpOk {
    model: Option<String>,
    changed: bool,
    elapsed_ms: u128,
}

enum DitCmd {
    Sample(SampleJob),
    Load {
        model_name: String,
        model_path: PathBuf,
        blocks_override: Option<TierOverride>,
        reply: oneshot::Sender<Result<ModelOpOk>>,
    },
    Unload {
        only_if_path: Option<PathBuf>,
        reply: oneshot::Sender<Result<ModelOpOk>>,
    },
}

#[derive(Debug)]
struct ModelNotLoaded(String);
impl std::fmt::Display for ModelNotLoaded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "model '{}' is not loaded and autoload is disabled", self.0)
    }
}
impl std::error::Error for ModelNotLoaded {}

#[derive(Deserialize, Debug)]
struct DecodeReq {
    #[serde(alias = "edlat_path")]
    latent_path: String,
    #[serde(alias = "out_path")]
    output_path: String,
    dit_hint: Option<String>,
    video_vae: Option<String>,
    audio_vae: Option<String>,
    video_device: Option<String>,
    audio_device: Option<String>,
    #[serde(default = "default_crf")]
    crf: u32,
}

fn default_crf() -> u32 { 18 }

#[derive(Serialize, Debug)]
struct DecodeResp {
    status: String,
    architecture: String,
    video_vae: String,
    audio_vae: String,
    video_device: String,
    audio_device: String,
    out_path: String,
    frames: usize,
    file_size: u64,
    elapsed_seconds: f64,
}

struct DecodeJob {
    req: DecodeReq,
    reply: oneshot::Sender<Result<DecodeResp>>,
}

enum VaeCmd {
    Decode(DecodeJob),
    Unload { reply: oneshot::Sender<Result<ModelOpOk>> },
}

fn read_h3lt_tensor<R: Read>(r: &mut R, dev: &Device) -> Result<Tensor> {
    let mut hdr = [0u8; 80];
    r.read_exact(&mut hdr)?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into()?);
    if magic != 0x48334c54 {
        bail!("Invalid H3LT tensor magic: {:#x}", magic);
    }
    let dims = u32::from_le_bytes(hdr[4..8].try_into()?) as usize;
    let mut shape = Vec::with_capacity(dims);
    for i in 0..dims {
        let d = i64::from_le_bytes(hdr[8 + i * 8..16 + i * 8].try_into()?) as usize;
        shape.push(d);
    }
    let numel = u64::from_le_bytes(hdr[72..80].try_into()?) as usize;

    let mut data = vec![0f32; numel];
    let slice_u8 = unsafe {
        std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut u8, numel * 4)
    };
    r.read_exact(slice_u8)?;
    shape.reverse();
    Ok(Tensor::from_vec(data, shape, dev)?)
}

fn write_edlat_tensor(t: &Tensor, out_f: &mut File) -> Result<()> {
    let shape = t.dims();
    let dims: Vec<i64> = shape.iter().map(|&x| x as i64).rev().collect();
    let numel = t.elem_count() as u64;

    let mut shape8 = [0i64; 8];
    for (i, &s) in dims.iter().enumerate().take(8) {
        shape8[i] = s;
    }

    let magic = 0x48334C54u32;
    out_f.write_all(&magic.to_le_bytes())?;
    out_f.write_all(&(dims.len() as u32).to_le_bytes())?;
    for &s in &shape8 {
        out_f.write_all(&s.to_le_bytes())?;
    }
    out_f.write_all(&numel.to_le_bytes())?;
    let data = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    out_f.write_all(bytes)?;
    Ok(())
}

fn update_dit_state(
    ctx: &DitRouterCtx,
    status: &str,
    active_model: Option<String>,
    active_path: Option<String>,
    active_arch: Option<String>,
    active_tiers: Option<String>,
    last_error: Option<String>,
    inc_swap: bool,
    inc_req: bool,
) {
    let mut rt = ctx.runtime.write().unwrap_or_else(|e| e.into_inner());
    rt.status = status.to_string();
    rt.active_model = active_model;
    rt.active_path = active_path;
    rt.active_arch = active_arch;
    rt.active_tiers = active_tiers;
    rt.last_error = last_error;
    if inc_swap { rt.total_swaps += 1; }
    if inc_req { rt.total_requests += 1; }
}

fn worker_loop(
    router_ctx: DitRouterCtx,
    lazy_load: bool,
    blocks: i64,
    vram_blocks: i64,
    ram_blocks: i64,
    disk_blocks: i64,
    tier_ratio: Option<String>,
    reserve_gb: f64,
    token_chunk: usize,
    mlp_chunk: usize,
    rx: std_mpsc::Receiver<DitCmd>,
) {
    println!("[server_9411] Initializing CUDA Device 0 on worker thread...");
    let dev = match Device::new_cuda(0) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[server_9411] Fatal: Failed to initialize CUDA: {e}");
            return;
        }
    };
    h3_rs::kernels::keep_pool_memory(&dev);

    let mut mem = MemoryConfig::default();
    mem.dit_gpu_blocks = blocks;
    mem.dit_vram_blocks = if vram_blocks != -1 { vram_blocks } else { blocks };
    mem.dit_ram_blocks = ram_blocks;
    mem.dit_disk_blocks = disk_blocks;
    mem.tier_ratio = tier_ratio;
    mem.reserve_gb = reserve_gb;
    mem.token_chunk = token_chunk;
    mem.mlp_chunk = mlp_chunk;
    mem.offload = h3_rs::weights::Placement::Disk;

    enum LoadedDit {
        H3(Dit),
        Ltx25(h3_rs::dit_ltx25::Ltx25Dit),
    }
    struct ActiveDit {
        canon_path: PathBuf,
        display_name: String,
        arch_name: String,
        res_info: String,
        dit: LoadedDit,
    }

    let load_dit_into = |target_name: &str, target_path: &PathBuf, tier_ov: Option<TierOverride>| -> Result<ActiveDit> {
        let path_str = target_path.display().to_string();
        let t0 = Instant::now();
        let mut eff_mem = mem.clone();
        if let Some(ov) = tier_ov {
            if let Some(b) = ov.blocks {
                eff_mem.dit_gpu_blocks = b;
                eff_mem.dit_vram_blocks = if vram_blocks != -1 { vram_blocks } else { b };
            }
            if let Some(vb) = ov.vram_blocks { eff_mem.dit_vram_blocks = vb; }
            if let Some(rb) = ov.ram_blocks { eff_mem.dit_ram_blocks = rb; }
            if let Some(db) = ov.disk_blocks { eff_mem.dit_disk_blocks = db; }
            if let Some(tr) = ov.tier_ratio { eff_mem.tier_ratio = Some(tr); }
            if let Some(of) = ov.offload {
                eff_mem.offload = match of.as_str() {
                    "ram" => h3_rs::weights::Placement::Ram,
                    _ => h3_rs::weights::Placement::Disk,
                };
            }
            if let Some(rg) = ov.reserve_gb { eff_mem.reserve_gb = rg; }
            if let Some(tc) = ov.token_chunk { eff_mem.token_chunk = tc; }
            if let Some(mc) = ov.mlp_chunk { eff_mem.mlp_chunk = mc; }
            eff_mem.runtime_opts = ov.runtime_opts;
        }
        let arch = h3_rs::variants::detect_architecture(target_path)
            .unwrap_or(h3_rs::variants::Architecture::H3);
        let (dit, res_info, arch_name) = match arch {
            h3_rs::variants::Architecture::Ltx25Av => {
                let d = h3_rs::dit_ltx25::Ltx25Dit::load(&path_str, &dev, &eff_mem)
                    .map_err(|e| anyhow::anyhow!("Failed to load LTX-2.5 DiT: {e}"))?;
                let info = format!("vram:{}/ram:{}/disk:{}/total:{}", d.vram_blocks, d.ram_blocks, d.disk_blocks, d.cfg.num_layers);
                (LoadedDit::Ltx25(d), info, "Ltx25Av".to_string())
            }
            h3_rs::variants::Architecture::H3 => {
                let d = Dit::load(&path_str, &dev, &eff_mem, None)
                    .map_err(|e| anyhow::anyhow!("Failed to load H3 DiT: {e}"))?;
                let tiers = d.tiers();
                let info = format!("vram:{}/ram:{}/disk:{}/total:{}", tiers.vram, tiers.ram, tiers.disk, d.cfg.layers);
                (LoadedDit::H3(d), info, "H3".to_string())
            }
        };
        println!("[server_9411] DiT loaded ({arch_name}: {path_str}) in {:.2}s, tiers: {res_info}", t0.elapsed().as_secs_f64());
        Ok(ActiveDit {
            canon_path: target_path.clone(),
            display_name: target_name.to_string(),
            arch_name,
            res_info,
            dit,
        })
    };

    let mut cached: Option<ActiveDit> = None;
    if !lazy_load {
        if let Ok((def_name, def_path)) = resolve_dit_model_path(None, &router_ctx.default_model, &router_ctx.models_dir) {
            update_dit_state(&router_ctx, "loading", Some(def_name.clone()), Some(def_path.display().to_string()), None, None, None, false, false);
            match load_dit_into(&def_name, &def_path, None) {
                Ok(act) => {
                    update_dit_state(&router_ctx, "ready", Some(act.display_name.clone()), Some(act.canon_path.display().to_string()), Some(act.arch_name.clone()), Some(act.res_info.clone()), None, false, false);
                    cached = Some(act);
                }
                Err(e) => {
                    eprintln!("[server_9411] Fatal startup DiT load failed: {e}");
                    update_dit_state(&router_ctx, "unloaded", None, None, None, None, Some(format!("{e:#}")), false, false);
                }
            }
        }
    } else {
        println!("[server_9411] --lazy-load enabled: starting with 0 MiB DiT VRAM");
        update_dit_state(&router_ctx, "unloaded", None, None, None, None, None, false, false);
    }

    while let Ok(cmd) = rx.recv() {
        let job = match cmd {
            DitCmd::Sample(job) => job,
            DitCmd::Load { model_name, model_path, blocks_override, reply } => {
                let t0 = Instant::now();
                let same = cached.as_ref().map(|c| c.canon_path == model_path).unwrap_or(false);
                let res = if same {
                    Ok(ModelOpOk { model: Some(model_name), changed: false, elapsed_ms: 0 })
                } else {
                    let is_swap = cached.is_some();
                    if is_swap {
                        let prev = cached.as_ref().map(|c| c.display_name.clone());
                        update_dit_state(&router_ctx, "swapping", prev, None, None, None, None, false, false);
                        drop(cached.take());
                        let _ = dev.synchronize();
                        h3_rs::kernels::trim_pool();
                    } else {
                        update_dit_state(&router_ctx, "loading", Some(model_name.clone()), Some(model_path.display().to_string()), None, None, None, false, false);
                    }
                    match load_dit_into(&model_name, &model_path, blocks_override) {
                        Ok(act) => {
                            update_dit_state(&router_ctx, "ready", Some(act.display_name.clone()), Some(act.canon_path.display().to_string()), Some(act.arch_name.clone()), Some(act.res_info.clone()), None, is_swap, false);
                            cached = Some(act);
                            Ok(ModelOpOk { model: Some(model_name), changed: true, elapsed_ms: t0.elapsed().as_millis() })
                        }
                        Err(e) => {
                            cached = None;
                            let _ = dev.synchronize();
                            h3_rs::kernels::trim_pool();
                            update_dit_state(&router_ctx, "unloaded", None, None, None, None, Some(format!("{e:#}")), false, false);
                            Err(e)
                        }
                    }
                };
                let _ = reply.send(res);
                continue;
            }
            DitCmd::Unload { only_if_path, reply } => {
                let t0 = Instant::now();
                let matches = match (&cached, &only_if_path) {
                    (None, _) => false,
                    (Some(_), None) => true,
                    (Some(c), Some(p)) => &c.canon_path == p,
                };
                let res = if matches {
                    drop(cached.take());
                    let _ = dev.synchronize();
                    h3_rs::kernels::trim_pool();
                    update_dit_state(&router_ctx, "unloaded", None, None, None, None, None, false, false);
                    Ok(ModelOpOk { model: None, changed: true, elapsed_ms: t0.elapsed().as_millis() })
                } else {
                    Ok(ModelOpOk { model: None, changed: false, elapsed_ms: 0 })
                };
                let _ = reply.send(res);
                continue;
            }
        };
        if job.require_loaded && cached.as_ref().map(|c| c.canon_path.as_path()) != Some(job.resolved_model_path.as_path()) {
            let _ = job.reply.send(Err(ModelNotLoaded(job.resolved_model_name.clone()).into()));
            continue;
        }
        let req = job.req;
        let target_name = job.resolved_model_name;
        let target_path = job.resolved_model_path;
        println!("[server_9411] Handling sample request: model={}, latent={}, out={}, steps={}", target_name, req.latent_path, req.output_path, req.steps);

        h3_rs::weights::reset_int8_audit();
        let t_start = Instant::now();
        let res = (|| -> Result<SampleResp> {
            let need_load = cached.as_ref().map(|c| c.canon_path != target_path).unwrap_or(true);
            if need_load {
                let is_swap = cached.is_some();
                if is_swap {
                    let prev = cached.as_ref().map(|c| c.display_name.clone());
                    println!("[server_9411] Hot-swapping DiT -> {} (unload-before-load)", target_path.display());
                    update_dit_state(&router_ctx, "swapping", prev, None, None, None, None, false, false);
                    drop(cached.take());
                    dev.synchronize()?;
                    h3_rs::kernels::trim_pool();
                    if let Ok((free_b, total_b)) = h3_rs::config::vram_info() {
                        println!("[server_9411] Post-unload VRAM: {:.2}/{:.2} GiB free", free_b as f64 / 1073741824.0, total_b as f64 / 1073741824.0);
                    }
                    update_dit_state(&router_ctx, "swapping", None, None, None, None, None, false, false);
                } else {
                    update_dit_state(&router_ctx, "loading", Some(target_name.clone()), Some(target_path.display().to_string()), None, None, None, false, false);
                }
                match load_dit_into(&target_name, &target_path, job.blocks_override) {
                    Ok(act) => {
                        update_dit_state(&router_ctx, "ready", Some(act.display_name.clone()), Some(act.canon_path.display().to_string()), Some(act.arch_name.clone()), Some(act.res_info.clone()), None, is_swap, false);
                        cached = Some(act);
                    }
                    Err(e) => {
                        cached = None;
                        let _ = dev.synchronize();
                        h3_rs::kernels::trim_pool();
                        update_dit_state(&router_ctx, "unloaded", None, None, None, None, Some(format!("{e:#}")), false, false);
                        return Err(e);
                    }
                }
            }
            let active = cached.as_ref().ok_or_else(|| anyhow::anyhow!("No active DiT loaded"))?;
            let model_path = active.canon_path.display().to_string();
            let res_info = active.res_info.clone();
            let loaded = &active.dit;
            let mut f = File::open(&req.latent_path).context("Open latent file")?;
            let mut magic = [0u8; 8];
            f.read_exact(&mut magic)?;
            if &magic != b"H3STG1\x01\x00" && &magic != b"H3STG2\x01\x00" {
                bail!("Invalid H3 bundle magic: {:?}", magic);
            }

            let mut header = [0i32; 4];
            for h in &mut header {
                let mut b = [0u8; 4];
                f.read_exact(&mut b)?;
                *h = i32::from_le_bytes(b);
            }
            let mut shifts = [0f32; 2];
            for s in &mut shifts {
                let mut b = [0u8; 4];
                f.read_exact(&mut b)?;
                *s = f32::from_le_bytes(b);
            }

            let context = read_h3lt_tensor(&mut f, &dev)?;
            let token_tags_t = read_h3lt_tensor(&mut f, &Device::Cpu)?;
            let vid_lat = read_h3lt_tensor(&mut f, &dev)?;
            let aud_lat = read_h3lt_tensor(&mut f, &dev)?;
            let keyframes = if &magic == b"H3STG2\x01\x00" {
                let mut num_kf_bytes = [0u8; 4];
                f.read_exact(&mut num_kf_bytes)?;
                let num_kf = i32::from_le_bytes(num_kf_bytes) as usize;
                println!("[server_9411] H3STG2 Multi-Keyframe mode: reading {} keyframes...", num_kf);
                let mut kfs = Vec::with_capacity(num_kf);
                for i in 0..num_kf {
                    let kf_lat = read_h3lt_tensor(&mut f, &dev)?;
                    let mut kf_idx_bytes = [0u8; 4];
                    f.read_exact(&mut kf_idx_bytes)?;
                    let kf_idx = i32::from_le_bytes(kf_idx_bytes) as usize;
                    println!("[server_9411] Keyframe #{}: frame_index={}, shape={:?}", i, kf_idx, kf_lat.dims());
                    kfs.push(KeyframeCond {
                        frame_index: kf_idx,
                        video: Some(kf_lat),
                        audio: None,
                    });
                }
                kfs
            } else {
                let kf_lat = read_h3lt_tensor(&mut f, &dev)?;
                let mut kf_idx_bytes = [0u8; 4];
                f.read_exact(&mut kf_idx_bytes)?;
                let kf_idx = i32::from_le_bytes(kf_idx_bytes) as usize;
                vec![KeyframeCond {
                    frame_index: kf_idx,
                    video: Some(kf_lat),
                    audio: None,
                }]
            };

            let (out_v, out_a) = match &loaded {
                LoadedDit::Ltx25(ltx) => {
                    let proc_ctx = if context.dim(1)? != 1024 {
                        ltx.encode_connectors(&context)?
                    } else {
                        context
                    };
                    let mu = if shifts[0] > 0.0 && shifts[0] < 6.0 { shifts[0] as f64 } else { ltx.cfg.flow_shift };
                    let sigmas = h3_rs::dit_ltx25::flux_time_shift_sigmas(mu, req.steps);
                    let ff_opt = keyframes.first().and_then(|k| k.video.as_ref());
                    let lf_opt = if keyframes.len() > 1 { keyframes.last().and_then(|k| k.video.as_ref()) } else { None };
                    let vid_data = vid_lat.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    let (xv, xa) = if vid_data.iter().all(|&x| x == 0.0) {
                        let mut gen = h3_rs::rng::TorchGen::new(req.seed);
                        let nv = gen.randn_tensor(vid_lat.dims(), &dev)?;
                        let na = gen.randn_tensor(aud_lat.dims(), &dev)?;
                        ((&nv * sigmas[0])?, (&na * sigmas[0])?)
                    } else {
                        (vid_lat, aud_lat)
                    };
                    let mut last_t = Instant::now();
                    ltx.sample_av_ex(&proc_ctx, xv, xa, ff_opt, lf_opt, &sigmas, 24.0, |step, total| {
                        let step_ms = last_t.elapsed().as_secs_f64() * 1000.0;
                        println!("[server_9411/Ltx25] Step {}/{} done in {:.2}ms", step + 1, total, step_ms);
                        last_t = Instant::now();
                        Ok(())
                    })?
                }
                LoadedDit::H3(dit) => {
                    let token_tags_vec: Vec<u32> = token_tags_t.to_vec1::<f32>()?.iter().map(|&x| {
                        if x > 0.0 && x < 1e-30 {
                            x.to_bits()
                        } else {
                            x as u32
                        }
                    }).collect();
                    println!("[server_9411] Decoded {} token tags (first 10: {:?})", token_tags_vec.len(), &token_tags_vec[..10.min(token_tags_vec.len())]);

                    let cond = DitCond {
                        text: context,
                        tags: Some(token_tags_vec),
                        keyframes,
                        refs: vec![],
                        seed: req.seed,
                        visual_cond_noise_aug: 0.999,
                        audio_cond_noise_aug: 1.0,
                        denoise: None,
                        control: None,
                    };

                    let video_shape = vid_lat.dims().to_vec();
                    let audio_t = aud_lat.dim(3)?;
                    let sigmas = if req.steps == 6 && dit.hyperflow_sigmas.is_some() {
                        dit.hyperflow_sigmas.clone().unwrap()
                    } else {
                        simple_sigmas(shifts[0] as f64, req.steps)
                    };
                    println!("[server_9411] Configured steps={}, active sigmas count={}: {:?}", req.steps, sigmas.len(), sigmas);

                    let (xv, xa) = {
                        let vid_data = vid_lat.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                        let is_empty = vid_data.iter().all(|&x| x == 0.0);
                        if is_empty {
                            println!("[server_9411] Input latent is empty/zero -> Initializing ComfyUI-matching TorchGen noise with seed {}", req.seed);
                            let mut gen = h3_rs::rng::TorchGen::new(req.seed);
                            let nv = gen.randn_tensor(&video_shape, &dev)?;
                            let na = gen.randn_tensor(&[1, 32, 2, audio_t], &dev)?;
                            let xv = (&nv * sigmas[0])?;
                            let xa = (&na * sigmas[0])?;
                            (xv, xa)
                        } else {
                            println!("[server_9411] Input latent contains existing data -> using input latent directly");
                            (vid_lat, aud_lat)
                        }
                    };

                    let run = dit.prepare(&cond, &video_shape, audio_t, sigmas.clone())?;

                    let mut last_t = Instant::now();
                    let sampled = sample_denoised(
                        dit,
                        &run,
                        xv,
                        xa,
                        &sigmas,
                        Sampler::Euler,
                        None,
                        |step, total| {
                            let step_ms = last_t.elapsed().as_secs_f64() * 1000.0;
                            println!("[server_9411] Step {}/{} done in {:.2}ms", step + 1, total, step_ms);
                            last_t = Instant::now();
                            Ok(())
                        },
                    )?;
                    (sampled.denoised_v, sampled.denoised_a)
                }
            };

            let edlat_path = if req.output_path.ends_with(".pt") {
                req.output_path.replace(".pt", ".edlat")
            } else {
                req.output_path.clone()
            };

            let mut out_f = File::create(&edlat_path)?;
            write_edlat_tensor(&out_v, &mut out_f)?;
            write_edlat_tensor(&out_a, &mut out_f)?;
            out_f.flush()?;
            let mut f_size = std::fs::metadata(&edlat_path)?.len();

            if req.output_path.ends_with(".pt") {
                let status = std::process::Command::new("python3")
                    .arg("/mnt/R2D/tmp/minimax_bridge/convert_edlat_to_pt.py")
                    .arg(&edlat_path)
                    .arg(&req.output_path)
                    .status();
                if let Ok(st) = status {
                    if st.success() {
                        f_size = std::fs::metadata(&req.output_path)?.len();
                    }
                }
            }

            h3_rs::weights::log_int8_audit(&model_path);
            let elapsed = t_start.elapsed().as_secs_f64();
            {
                let mut rt = router_ctx.runtime.write().unwrap_or_else(|e| e.into_inner());
                rt.total_requests += 1;
            }
            Ok(SampleResp {
                status: "success".to_string(),
                model: model_path.clone(),
                out_path: req.output_path,
                file_size: f_size,
                steps: req.steps,
                elapsed_seconds: (elapsed * 100.0).round() / 100.0,
                seconds_per_step: ((elapsed / req.steps as f64) * 100.0).round() / 100.0,
                resident_blocks: res_info.clone(),
                tier_distribution: res_info.clone(),
            })
        })();

        if let Err(ref e) = res {
            eprintln!("[server_9411] Request FAILED with error:
{e:?}");
        }
        let _ = job.reply.send(res);
    }
}

#[allow(clippy::too_many_arguments)]
fn vae_worker_loop(
    models_dir: PathBuf,
    default_vvae: String,
    default_avae: String,
    default_vdev: String,
    default_adev: String,
    reserve_gb: f64,
    rx: std_mpsc::Receiver<VaeCmd>,
) {
    println!("[server_9411/vae] VAE worker ready (default video={default_vdev}, audio={default_adev}; 0 MiB VRAM when cpu/cpu)");
    let mut cuda_dev: Option<Device> = None;

    type CacheKey = (bool, bool, String, String, PathBuf, PathBuf);
    let mut cached: Option<(CacheKey, h3_rs::pipeline::Engine)> = None;

    while let Ok(cmd) = rx.recv() {
        let job = match cmd {
            VaeCmd::Decode(j) => j,
            VaeCmd::Unload { reply } => {
                let t0 = Instant::now();
                let changed = cached.take().is_some();
                if changed {
                    if let Some(ref d) = cuda_dev {
                        let _ = d.synchronize();
                    }
                    h3_rs::kernels::trim_pool();
                }
                let _ = reply.send(Ok(ModelOpOk { model: None, changed, elapsed_ms: t0.elapsed().as_millis() }));
                continue;
            }
        };
        let req = job.req;
        println!("[server_9411/vae] Decoding {} -> {}", req.latent_path, req.output_path);
        let t_start = Instant::now();
        let res = (|| -> Result<DecodeResp> {
            let v_dev = req.video_device.as_deref().unwrap_or(&default_vdev).to_string();
            let a_dev = req.audio_device.as_deref().unwrap_or(&default_adev).to_string();
            let need_cuda = !v_dev.eq_ignore_ascii_case("cpu") || !a_dev.eq_ignore_ascii_case("cpu");
            let dev = if need_cuda {
                if cuda_dev.is_none() {
                    let d = Device::new_cuda(0)?;
                    h3_rs::kernels::keep_pool_memory(&d);
                    cuda_dev = Some(d);
                }
                cuda_dev.as_ref().unwrap().clone()
            } else {
                Device::Cpu
            };
            let (zv, za) = h3_rs::pipeline::load_latents(&req.latent_path, &dev)?;
            let v_ltx25 = zv.dim(1)? == 128;
            let a_ltx25 = za.dim(1)? == 8;
            let req_vvae = req.video_vae.as_deref().unwrap_or(&default_vvae);
            let req_avae = req.audio_vae.as_deref().unwrap_or(&default_avae);
            let paths = h3_rs::pipeline::ModelPaths::resolve_vaes(
                &models_dir,
                req.dit_hint.as_deref(),
                v_ltx25,
                a_ltx25,
                req_vvae,
                req_avae,
            )?;
            let key: CacheKey = (v_ltx25, a_ltx25, v_dev.clone(), a_dev.clone(), paths.video_vae.clone(), paths.audio_vae.clone());
            let hit = cached.as_ref().map(|(k, _)| k == &key).unwrap_or(false);
            if !hit {
                if cached.take().is_some() && need_cuda {
                    h3_rs::kernels::trim_pool();
                }
                let mut mem = MemoryConfig::default();
                mem.reserve_gb = reserve_gb;
                mem.video_vae_device = v_dev.clone();
                mem.audio_vae_device = a_dev.clone();
                if need_cuda && !v_dev.eq_ignore_ascii_case("cpu") {
                    if let Ok((free_vram, _)) = h3_rs::config::vram_info() {
                        // H3 VideoVAE resident F16 weights (~4.8 GB) + encoder + batch=4 tiles exceed 8 GB cards;
                        // automatically switch to layer-by-layer RAM->GPU streaming (stays < 2.5 GB VRAM).
                        // Resident H3 VideoVAE + encoder + 1080p 4-tile workspace exceeds 8 GB cards;
                        // force RAM->GPU per-block streaming + tile_batch=1 whenever free VRAM < 9 GiB.
                        let need_resident_vram = if v_ltx25 { 3_500_000_000usize } else { 9_000_000_000usize };
                        if free_vram < need_resident_vram {
                            mem.vae_resident = false;
                            mem.offload = h3_rs::weights::Placement::Ram;
                            mem.vae_tile_batch = 1;
                            eprintln!(
                                "[server_9411/vae] free VRAM {:.2} GiB < threshold: streaming VideoVAE from RAM (vae_resident=false, tile_batch={})",
                                free_vram as f64 / 1073741824.0,
                                mem.vae_tile_batch
                            );
                        }
                    }
                }
                cached = Some((key, h3_rs::pipeline::Engine::new(paths.clone(), None, mem, dev.clone(), true)));
            }
            let frames = if v_ltx25 {
                (zv.dim(2)?.saturating_sub(1)) * 8 + 1
            } else {
                h3_rs::pipeline::frames_for_latent(zv.dim(2)?)
            };
            let (_, eng) = cached.as_mut().unwrap();
            eng.decode_and_write(&zv, &za, frames, &req.output_path, req.crf)?;
            let f_size = std::fs::metadata(&req.output_path).map(|m| m.len()).unwrap_or(0);
            let elapsed = (t_start.elapsed().as_secs_f64() * 100.0).round() / 100.0;
            Ok(DecodeResp {
                status: "success".to_string(),
                architecture: if v_ltx25 { "Ltx25Av".to_string() } else { "H3".to_string() },
                video_vae: paths.video_vae.display().to_string(),
                audio_vae: paths.audio_vae.display().to_string(),
                video_device: v_dev,
                audio_device: a_dev,
                out_path: req.output_path,
                frames,
                file_size: f_size,
                elapsed_seconds: elapsed,
            })
        })();
        if let Err(ref e) = res {
            eprintln!("[server_9411/vae] Decode FAILED: {e:?}");
            h3_rs::kernels::trim_pool();
        }
        let _ = job.reply.send(res);
    }
}

async fn handle_decode(tx: std_mpsc::Sender<VaeCmd>, ctx: DitRouterCtx, body: Bytes) -> HttpResponse {
    let mut req: DecodeReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return HttpResponse::BadRequest().json(&serde_json::json!({"error": format!("Invalid JSON: {e}")})),
    };
    if let Some(cfg) = ctx.preset_snapshot() {
        let root = cfg.models_dir.as_deref().unwrap_or(&ctx.models_dir);
        let hint_opt = req.dit_hint.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let resolved = match hint_opt {
            Some(h) => match cfg.resolve_request("vae", Some(h)) {
                Ok(p) => Some(p),
                Err(PresetResolveError::BadRequest(m)) => return json_err(ntex::http::StatusCode::BAD_REQUEST, m),
                Err(PresetResolveError::Forbidden(m)) | Err(PresetResolveError::NotFound(m)) => {
                    if cfg.strict_whitelist {
                        return json_err(ntex::http::StatusCode::FORBIDDEN, m);
                    }
                    None
                }
            },
            None => cfg.resolve_request("vae", None).ok(),
        };
        if let Some(p) = resolved {
            if req.video_vae.is_none() {
                req.video_vae = p.video_vae.as_deref().map(|rel| resolve_safe_path(root, rel).map(|x| x.display().to_string()).unwrap_or_else(|_| rel.to_string()));
            }
            if req.audio_vae.is_none() {
                req.audio_vae = p.audio_vae.as_deref().map(|rel| resolve_safe_path(root, rel).map(|x| x.display().to_string()).unwrap_or_else(|_| rel.to_string()));
            }
            if req.video_device.is_none() { req.video_device = p.video_device.clone(); }
            if req.audio_device.is_none() { req.audio_device = p.audio_device.clone(); }
        }
    }
    ctx.inflight_samples.fetch_add(1, Ordering::SeqCst);
    let _inflight_guard = InflightGuard(ctx.inflight_samples.clone());
    let (reply, rx) = oneshot::channel();
    if tx.send(VaeCmd::Decode(DecodeJob { req, reply })).is_err() {
        return HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "VAE worker stopped"}));
    }
    match rx.await {
        Ok(Ok(resp)) => HttpResponse::Ok().json(&resp),
        Ok(Err(e)) => HttpResponse::InternalServerError().json(&serde_json::json!({"error": format!("{e:#}")})),
        Err(_) => HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "VAE worker canceled request"})),
    }
}

fn json_err(status: ntex::http::StatusCode, msg: impl Into<String>) -> HttpResponse {
    HttpResponse::builder(status).json(&serde_json::json!({
        "error": { "message": msg.into(), "code": status.as_u16() }
    }))
}

fn resolve_preset_target<'a>(
    ctx: &DitRouterCtx,
    cfg: &'a PresetConfig,
    requested: Option<&str>,
) -> std::result::Result<(&'a ModelPreset, PathBuf), HttpResponse> {
    let p = cfg.resolve_request("dit", requested).map_err(|e| match e {
        PresetResolveError::Forbidden(m) => json_err(ntex::http::StatusCode::FORBIDDEN, m),
        PresetResolveError::NotFound(m) => json_err(ntex::http::StatusCode::NOT_FOUND, m),
        PresetResolveError::BadRequest(m) => json_err(ntex::http::StatusCode::BAD_REQUEST, m),
    })?;
    let rel = p.model.as_deref().ok_or_else(|| {
        json_err(ntex::http::StatusCode::BAD_REQUEST, format!("preset '{}' has no model", p.alias))
    })?;
    let root = cfg.models_dir.as_deref().unwrap_or(&ctx.models_dir);
    let path = resolve_safe_path(root, rel).map_err(|e| {
        eprintln!("[preset] resolve_safe_path('{rel}') failed: {e:#}");
        if root.join(rel).exists() {
            json_err(ntex::http::StatusCode::FORBIDDEN, format!("model path of '{}' rejected by sandbox", p.alias))
        } else {
            json_err(ntex::http::StatusCode::NOT_FOUND, format!("model file of '{}' not found", p.alias))
        }
    })?;
    Ok((p, path))
}

fn blocks_override_for(ctx: &DitRouterCtx, p: &ModelPreset) -> Option<TierOverride> {
    TierOverride::from_preset(p, ctx.cli_blocks)
}

async fn handle_models(ctx: DitRouterCtx) -> HttpResponse {
    let snap = ctx.runtime.read().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(cfg) = ctx.preset_snapshot().as_deref() {
        let root = cfg.models_dir.as_deref().unwrap_or(&ctx.models_dir);
        let data: Vec<_> = cfg.presets.values().map(|p| {
            let is_active = match (snap.active_path.as_deref(), p.model.as_deref()) {
                (Some(a), Some(rel)) => resolve_safe_path(root, rel)
                    .map(|x| x.display().to_string() == a).unwrap_or(false),
                _ => false,
            };
            serde_json::json!({
                "id": p.alias,
                "alias": p.alias,
                "arch": p.arch,
                "modes": p.modes,
                "blocks": p.blocks,
                "default_steps": p.default_steps,
                "load_on_startup": p.load_on_startup,
                "is_active": is_active,
            })
        }).collect();
        return HttpResponse::Ok().json(&serde_json::json!({
            "object": "list",
            "dit_status": snap.status,
            "default_model": ctx.default_model,
            "active_model": snap.active_model,
            "active_arch": snap.active_arch,
            "models_max": ctx.models_max,
            "autoload": ctx.models_autoload,
            "data": data,
        }));
    }
    let diff_dir = ctx.models_dir.join("diffusion_models");
    let mut entries = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&diff_dir) {
        let mut paths: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|x| x.path())).filter(|p| p.is_file() && is_supported_dit_ext(p)).collect();
        paths.sort();
        for p in paths {
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
            let canon = std::fs::canonicalize(&p).unwrap_or_else(|_| p.clone()).display().to_string();
            let arch = h3_rs::variants::detect_architecture(&p).map(|a| format!("{a:?}")).unwrap_or_else(|_| "Unknown".to_string());
            let is_active = snap.active_path.as_deref() == Some(canon.as_str());
            entries.push(serde_json::json!({
                "name": name, "path": canon, "arch": arch, "is_active": is_active,
            }));
        }
    }
    HttpResponse::Ok().json(&serde_json::json!({
        "dit_status": snap.status, "default_model": ctx.default_model,
        "active_model": snap.active_model, "active_path": snap.active_path,
        "active_arch": snap.active_arch, "active_tiers": snap.active_tiers,
        "total_swaps": snap.total_swaps,
        "aliases": ["h3", "h3-flash", "h3-pruned", "ltx25"],
        "models": entries,
    }))
}

async fn handle_sample(tx: std_mpsc::Sender<DitCmd>, ctx: DitRouterCtx, body: Bytes) -> HttpResponse {
    let mut req: SampleReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return HttpResponse::BadRequest().json(&serde_json::json!({"error": format!("Invalid JSON: {e}")})),
    };
    let (resolved_model_name, resolved_model_path, blocks_override, require_loaded) = if let Some(cfg) = ctx.preset_snapshot().as_deref() {
        let (p, target_path) = match resolve_preset_target(&ctx, cfg, req.model.as_deref()) {
            Ok(v) => v,
            Err(r) => return r,
        };
        if req.steps < cfg.min_steps || req.steps > cfg.max_steps {
            return json_err(ntex::http::StatusCode::BAD_REQUEST, format!("steps {} out of range [{}, {}]", req.steps, cfg.min_steps, cfg.max_steps));
        }
        if !ctx.models_autoload {
            let active = ctx.runtime.read().unwrap_or_else(|e| e.into_inner()).active_path.clone();
            if active.as_deref() != Some(target_path.display().to_string().as_str()) {
                return json_err(ntex::http::StatusCode::CONFLICT, format!("model '{}' is not loaded; POST /models/load first", p.alias));
            }
        }
        (p.alias.clone(), target_path, blocks_override_for(&ctx, p), !ctx.models_autoload)
    } else {
        match resolve_dit_model_path(req.model.as_deref(), &ctx.default_model, &ctx.models_dir) {
            Ok((n, p)) => (n, p, None, false),
            Err((400, msg)) => return HttpResponse::BadRequest().json(&serde_json::json!({"error": msg})),
            Err((_, msg)) => return HttpResponse::NotFound().json(&serde_json::json!({"error": msg})),
        }
    };
    ctx.inflight_samples.fetch_add(1, Ordering::SeqCst);
    let _inflight_guard = InflightGuard(ctx.inflight_samples.clone());
    let (reply, rx) = oneshot::channel();
    let job = SampleJob { req, resolved_model_name, resolved_model_path, blocks_override, require_loaded, reply };
    if tx.send(DitCmd::Sample(job)).is_err() {
        return HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "Worker thread stopped"}));
    }
    match rx.await {
        Ok(Ok(resp)) => HttpResponse::Ok().json(&resp),
        Ok(Err(e)) => match e.downcast_ref::<ModelNotLoaded>() {
            Some(m) => json_err(ntex::http::StatusCode::CONFLICT, m.to_string()),
            None => HttpResponse::InternalServerError().json(&serde_json::json!({"error": format!("{e:#}")})),
        },
        Err(_) => HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "Worker canceled request"})),
    }
}

#[derive(Deserialize, Default)]
struct ModelOpBody {
    model: Option<String>,
}

fn parse_model_op(body: &Bytes) -> std::result::Result<ModelOpBody, HttpResponse> {
    if body.iter().all(|b| b.is_ascii_whitespace()) { return Ok(ModelOpBody::default()); }
    serde_json::from_slice(body).map_err(|e| json_err(ntex::http::StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")))
}

async fn handle_model_load(tx: std_mpsc::Sender<DitCmd>, ctx: DitRouterCtx, body: Bytes) -> HttpResponse {
    let Some(cfg_arc) = ctx.preset_snapshot() else {
        return json_err(ntex::http::StatusCode::NOT_FOUND, "model management requires --models-preset");
    };
    let cfg = cfg_arc.as_ref();
    let _reg_guard = ctx.registry_lock.lock().await;
    let op = match parse_model_op(&body) { Ok(v) => v, Err(r) => return r };
    let (p, path) = match resolve_preset_target(&ctx, cfg, op.model.as_deref()) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let (reply, rx) = oneshot::channel();
    if tx.send(DitCmd::Load { model_name: p.alias.clone(), model_path: path, blocks_override: blocks_override_for(&ctx, p), reply }).is_err() {
        return json_err(ntex::http::StatusCode::SERVICE_UNAVAILABLE, "dit worker is not running");
    }
    match rx.await {
        Ok(Ok(ok)) => HttpResponse::Ok().json(&ok),
        Ok(Err(e)) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(_) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, "dit worker dropped command"),
    }
}

async fn handle_model_unload(tx: std_mpsc::Sender<DitCmd>, txv: std_mpsc::Sender<VaeCmd>, ctx: DitRouterCtx, body: Bytes) -> HttpResponse {
    let Some(cfg_arc) = ctx.preset_snapshot() else {
        return json_err(ntex::http::StatusCode::NOT_FOUND, "model management requires --models-preset");
    };
    let cfg = cfg_arc.as_ref();
    let _reg_guard = ctx.registry_lock.lock().await;
    if ctx.inflight_samples.load(Ordering::SeqCst) > 0 {
        return json_err(ntex::http::StatusCode::CONFLICT, "model has inflight requests; retry unload after completion");
    }
    let op = match parse_model_op(&body) { Ok(v) => v, Err(r) => return r };
    if ctx.is_vae {
        let (reply, rx) = oneshot::channel();
        if txv.send(VaeCmd::Unload { reply }).is_err() {
            return json_err(ntex::http::StatusCode::SERVICE_UNAVAILABLE, "vae worker is not running");
        }
        return match rx.await {
            Ok(Ok(ok)) => HttpResponse::Ok().json(&ok),
            Ok(Err(e)) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
            Err(_) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, "vae worker dropped command"),
        };
    }
    let only_if_path = match op.model.as_deref() {
        Some(alias) => match resolve_preset_target(&ctx, cfg, Some(alias)) {
            Ok((_, path)) => Some(path),
            Err(r) => return r,
        },
        None => None,
    };
    let (reply, rx) = oneshot::channel();
    if tx.send(DitCmd::Unload { only_if_path, reply }).is_err() {
        return json_err(ntex::http::StatusCode::SERVICE_UNAVAILABLE, "dit worker is not running");
    }
    match rx.await {
        Ok(Ok(ok)) => HttpResponse::Ok().json(&ok),
        Ok(Err(e)) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        Err(_) => json_err(ntex::http::StatusCode::INTERNAL_SERVER_ERROR, "dit worker dropped command"),
    }
}

fn validate_preset_paths(cfg: &PresetConfig, cli_models_dir: &Path, is_vae: bool) -> Result<()> {
    let root = cfg.models_dir.as_deref().unwrap_or(cli_models_dir);
    for pr in cfg.presets.values() {
        if !is_vae && pr.modes.iter().any(|m| m.eq_ignore_ascii_case("dit")) {
            if let Some(rel) = pr.model.as_deref() {
                resolve_safe_path(root, rel).map_err(|e| anyhow::anyhow!("[{}] model: {e:#}", pr.alias))?;
            }
        }
        if is_vae && pr.modes.iter().any(|m| m.eq_ignore_ascii_case("vae")) {
            if let Some(rel) = pr.video_vae.as_deref() {
                resolve_safe_path(root, rel).map_err(|e| anyhow::anyhow!("[{}] video_vae: {e:#}", pr.alias))?;
            }
            if let Some(rel) = pr.audio_vae.as_deref() {
                resolve_safe_path(root, rel).map_err(|e| anyhow::anyhow!("[{}] audio_vae: {e:#}", pr.alias))?;
            }
        }
    }
    Ok(())
}

async fn handle_reload_presets(ctx: DitRouterCtx, req: ntex::web::HttpRequest) -> HttpResponse {
    let Some(src) = &ctx.preset_source else {
        return json_err(ntex::http::StatusCode::NOT_FOUND, "preset reload requires --models-preset");
    };
    let dry_run = req.query_string().split('&').any(|kv| matches!(kv, "dry_run=1" | "dry_run=true"));
    let _guard = ctx.reload_lock.lock().await;
    let new_cfg = match PresetConfig::from_path(src, Some(&ctx.models_dir))
        .and_then(|c| {
            c.validate_startup_quotas(ctx.models_max, !ctx.models_autoload)?;
            validate_preset_paths(&c, &ctx.models_dir, ctx.is_vae)?;
            Ok(c)
        }) {
        Ok(c) => c,
        Err(e) => {
            return json_err(ntex::http::StatusCode::UNPROCESSABLE_ENTITY, format!("reload-presets rejected (old config preserved): {e:#}"));
        }
    };
    let old_opt = ctx.preset_snapshot();
    let diff = match &old_opt {
        Some(old) => old.diff(&new_cfg),
        None => h3_rs::preset_ini::PresetDiff { added: new_cfg.presets.keys().cloned().collect(), ..Default::default() },
    };
    let changed = old_opt.as_ref().map(|o| o.content_hash != new_cfg.content_hash).unwrap_or(true) || diff.has_changes();
    let stale_loaded = {
        let rt = ctx.runtime.read().unwrap_or_else(|e| e.into_inner());
        match (rt.active_model.as_deref(), rt.active_path.as_deref()) {
            (Some(alias), Some(ap)) => {
                let root = new_cfg.models_dir.as_deref().unwrap_or(&ctx.models_dir);
                match new_cfg.presets.get(alias).and_then(|p| p.model.as_deref()).and_then(|rel| resolve_safe_path(root, rel).ok()) {
                    Some(np) => np.display().to_string() != ap,
                    None => true,
                }
            }
            _ => false,
        }
    };
    let gen = if !dry_run && changed {
        *ctx.preset.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(new_cfg));
        ctx.preset_generation.fetch_add(1, Ordering::SeqCst) + 1
    } else {
        ctx.preset_generation.load(Ordering::SeqCst)
    };
    HttpResponse::Ok().json(&serde_json::json!({
        "status": if dry_run { "dry_run" } else if changed { "reloaded" } else { "unchanged" },
        "dry_run": dry_run,
        "changed": changed,
        "generation": gen,
        "stale_loaded": stale_loaded,
        "diff": { "added": diff.added, "removed": diff.removed, "changed": diff.changed },
    }))
}

#[ntex::main(name = "server_9411", signals = true)]
async fn main() -> std::io::Result<()> {
    let args = Args::parse();
    if std::env::var("H3_ATTN").is_err() {
        std::env::set_var("H3_ATTN", &args.attn);
    }
    if std::env::var("H3_STREAMING").is_err() {
        std::env::set_var("H3_STREAMING", if args.streaming { "1" } else { "0" });
    }
    if let Some(check_path) = &args.check_presets {
        let cfg = PresetConfig::from_path(check_path, Some(&args.models_dir))
            .and_then(|c| {
                c.validate_startup_quotas(args.models_max, args.lazy_load)?;
                validate_preset_paths(&c, &args.models_dir, false)?;
                validate_preset_paths(&c, &args.models_dir, true)?;
                Ok(c)
            })
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("[check-presets] FAILED: {e:#}")))?;
        let aliases: Vec<&str> = cfg.presets.keys().map(|k| k.as_str()).collect();
        println!(
            "[check-presets] OK: {} presets ({}), strict_whitelist={}, hash={:#018x}",
            cfg.presets.len(),
            aliases.join(", "),
            cfg.strict_whitelist,
            cfg.content_hash
        );
        return Ok(());
    }
    let is_vae = args.mode.eq_ignore_ascii_case("vae");
    let mode_tag = if is_vae { "vae" } else { "dit" }.to_string();
    println!("=== Starting Unified H3+LTX25 Microservice (Port {}, Mode {}) ===", args.port, mode_tag);

    let (tx_dit, rx_dit) = std_mpsc::channel();
    let (tx_vae, rx_vae) = std_mpsc::channel();

    let preset: Option<Arc<PresetConfig>> = match &args.models_preset {
        None => None,
        Some(p) => {
            if !is_vae && args.models_max != 1 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("--models-max {} not supported yet (single-slot worker); use 1", args.models_max)));
            }
            let cfg = PresetConfig::from_path(p, Some(&args.models_dir))
                .and_then(|c| { c.validate_startup_quotas(args.models_max, args.lazy_load)?; Ok(c) })
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{e:#}")))?;
            let root = cfg.models_dir.as_deref().unwrap_or(&args.models_dir);
            for pr in cfg.presets.values() {
                if !is_vae && pr.modes.iter().any(|m| m.eq_ignore_ascii_case("dit")) {
                    if let Some(rel) = pr.model.as_deref() {
                        resolve_safe_path(root, rel).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("[{}] model: {e:#}", pr.alias)))?;
                    }
                }
                if is_vae && pr.modes.iter().any(|m| m.eq_ignore_ascii_case("vae")) {
                    if let Some(rel) = pr.video_vae.as_deref() {
                        resolve_safe_path(root, rel).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("[{}] video_vae: {e:#}", pr.alias)))?;
                    }
                    if let Some(rel) = pr.audio_vae.as_deref() {
                        resolve_safe_path(root, rel).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("[{}] audio_vae: {e:#}", pr.alias)))?;
                    }
                }
            }
            Some(Arc::new(cfg))
        }
    };
    let default_model = match &preset {
        Some(cfg) if !is_vae => cfg.resolve_request("dit", None).map(|p| p.alias.clone()).unwrap_or_else(|_| args.model.clone()),
        _ => args.model.clone(),
    };
    let router_ctx = DitRouterCtx {
        models_dir: args.models_dir.clone(),
        default_model,
        runtime: Arc::new(RwLock::new(DitRuntimeState {
            status: if is_vae { "vae".to_string() } else { "unloaded".to_string() },
            ..Default::default()
        })),
        preset: Arc::new(RwLock::new(preset.clone())),
        preset_source: args.models_preset.clone(),
        preset_generation: Arc::new(AtomicU64::new(if preset.is_some() { 1 } else { 0 })),
        reload_lock: Arc::new(tokio::sync::Mutex::new(())),
        registry_lock: Arc::new(tokio::sync::Mutex::new(())),
        inflight_samples: Arc::new(AtomicUsize::new(0)),
        is_vae,
        models_max: args.models_max,
        models_autoload: !args.no_models_autoload,
        cli_blocks: args.blocks,
    };

    if is_vae {
        let models_dir = args.models_dir.clone();
        let vvae = args.video_vae.clone();
        let avae = args.audio_vae.clone();
        let vdev = args.video_device.clone();
        let adev = args.audio_device.clone();
        let reserve_gb = args.reserve_gb;
        std::thread::spawn(move || {
            vae_worker_loop(models_dir, vvae, avae, vdev, adev, reserve_gb, rx_vae);
        });
    } else {
        println!("  Accelerations: H3_ATTN={}, H3_STREAMING={}, lazy_load={}", std::env::var("H3_ATTN").unwrap_or_default(), std::env::var("H3_STREAMING").unwrap_or_default(), args.lazy_load);
        let rctx = router_ctx.clone();
        let lazy_load = args.lazy_load;
        let blocks = args.blocks;
        let vram_blocks = args.vram_blocks;
        let ram_blocks = args.ram_blocks;
        let disk_blocks = args.disk_blocks;
        let tier_ratio = args.tier_ratio.clone();
        let reserve_gb = args.reserve_gb;
        let token_chunk = args.token_chunk;
        let mlp_chunk = args.mlp_chunk;
        std::thread::spawn(move || {
            worker_loop(rctx, lazy_load, blocks, vram_blocks, ram_blocks, disk_blocks, tier_ratio, reserve_gb, token_chunk, mlp_chunk, rx_dit);
        });
    }

    let addr = format!("0.0.0.0:{}", args.port);
    let tx_dit_main = tx_dit.clone();
    let tx_vae_main = tx_vae.clone();
    let router_main = router_ctx.clone();

    HttpServer::new(async move |_| {
        let txd = tx_dit_main.clone();
        let txd_l = tx_dit_main.clone();
        let txd_u = tx_dit_main.clone();
        let txv_u = tx_vae_main.clone();
        let txv = tx_vae_main.clone();
        let m = mode_tag.clone();
        let ctx_h = router_main.clone();
        let ctx_m = router_main.clone();
        let ctx_s = router_main.clone();
        let ctx_l = router_main.clone();
        let ctx_u = router_main.clone();
        let ctx_r = router_main.clone();
        let ctx_d = router_main.clone();
        App::new()
            .service(web::resource("/health").to(move || {
                let m = m.clone();
                let ctx = ctx_h.clone();
                async move {
                    let snap = ctx.runtime.read().unwrap_or_else(|e| e.into_inner()).clone();
                    HttpResponse::Ok().json(&serde_json::json!({
                        "status": "ok",
                        "dit_status": snap.status,
                        "service": "fleet-dit-9411",
                        "mode": m,
                        "backend": "pure-rust-nvrtc-w4a4",
                        "default_model": ctx.default_model,
                        "active_model": snap.active_model,
                        "active_arch": snap.active_arch,
                        "active_tiers": snap.active_tiers,
                        "total_swaps": snap.total_swaps,
                        "inflight_samples": ctx.inflight_samples.load(Ordering::SeqCst),
                        "preset_generation": ctx.preset_generation.load(Ordering::SeqCst),
                        "last_error": snap.last_error,
                    }))
                }
            }))
            .service(web::resource("/models").route(web::get().to(move || handle_models(ctx_m.clone()))))
            .service(web::resource("/models/load").route(web::post().to(move |body: Bytes| handle_model_load(txd_l.clone(), ctx_l.clone(), body))))
            .service(web::resource("/models/unload").route(web::post().to(move |body: Bytes| handle_model_unload(txd_u.clone(), txv_u.clone(), ctx_u.clone(), body))))
            .service(web::resource("/models/reload-presets").route(web::post().to(move |req: ntex::web::HttpRequest| handle_reload_presets(ctx_r.clone(), req))))
            .service(web::resource("/sample").route(web::post().to(move |body: Bytes| handle_sample(txd.clone(), ctx_s.clone(), body))))
            .service(web::resource("/decode").route(web::post().to(move |body: Bytes| handle_decode(txv.clone(), ctx_d.clone(), body))))
    })
    .bind(addr.as_str(), ntex::SharedCfg::new("server_9411"))?
    .workers(1)
    .run()
    .await
}
