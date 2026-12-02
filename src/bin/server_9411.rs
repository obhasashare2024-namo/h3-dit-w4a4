use std::fs::File;
use std::io::{Read, Write};
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use h3_rs::config::MemoryConfig;
use h3_rs::dit::{Dit, DitCond, KeyframeCond};
use h3_rs::sampling::{sample_denoised, simple_sigmas, Sampler};
use ntex::util::Bytes;
use ntex::web::{self, App, HttpResponse, HttpServer};
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

#[derive(Parser, Debug)]
#[command(name = "server_9411", about = "MiniMax H3 W4A4 DiT Dedicated Microservice on Port 9411")]
struct Args {
    #[arg(long, default_value = "9411")]
    port: u16,

    #[arg(long, default_value = "/mnt/2tbnvS/models/minimax_h3_fl2va_hyperflow_flash_14b_w4a4_preswizzled.safetensors")]
    model: String,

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

struct SampleJob {
    req: SampleReq,
    reply: oneshot::Sender<Result<SampleResp>>,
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

fn worker_loop(
    model_path: String,
    blocks: i64,
    vram_blocks: i64,
    ram_blocks: i64,
    disk_blocks: i64,
    tier_ratio: Option<String>,
    reserve_gb: f64,
    token_chunk: usize,
    mlp_chunk: usize,
    rx: std_mpsc::Receiver<SampleJob>,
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

    println!("[server_9411] Loading W4A4 DiT: {model_path}...");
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

    let t0 = Instant::now();
    let dit = match Dit::load(&model_path, &dev, &mem, None) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("[server_9411] Fatal: Failed to load DiT: {e}");
            return;
        }
    };
    let tiers = dit.tiers();
    let res_info = format!("vram:{}/ram:{}/disk:{}/total:{}", tiers.vram, tiers.ram, tiers.disk, dit.cfg.layers);
    println!("[server_9411] DiT loaded in {:.2}s, tiers: {res_info}", t0.elapsed().as_secs_f64());

    while let Ok(job) = rx.recv() {
        let req = job.req;
        println!("[server_9411] Handling sample request: latent={}, out={}, steps={}", req.latent_path, req.output_path, req.steps);

        let t_start = Instant::now();
        let res = (|| -> Result<SampleResp> {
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

            // Step 0 Gaussian Noise Initialization:
            // Standard ComfyUI RandomNoise: If input latent is empty/zero, initialize TorchGen noise scaled by sigma[0]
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
                &dit,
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

            let edlat_path = if req.output_path.ends_with(".pt") {
                req.output_path.replace(".pt", ".edlat")
            } else {
                req.output_path.clone()
            };

            let mut out_f = File::create(&edlat_path)?;
            write_edlat_tensor(&sampled.denoised_v, &mut out_f)?;
            write_edlat_tensor(&sampled.denoised_a, &mut out_f)?;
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

            let elapsed = t_start.elapsed().as_secs_f64();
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

async fn handle_sample(tx: std_mpsc::Sender<SampleJob>, body: Bytes) -> HttpResponse {
    let req: SampleReq = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return HttpResponse::BadRequest().json(&serde_json::json!({"error": format!("Invalid JSON: {e}")})),
    };
    let (reply, rx) = oneshot::channel();
    if tx.send(SampleJob { req, reply }).is_err() {
        return HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "Worker thread stopped"}));
    }
    match rx.await {
        Ok(Ok(resp)) => HttpResponse::Ok().json(&resp),
        Ok(Err(e)) => HttpResponse::InternalServerError().json(&serde_json::json!({"error": format!("{e:#}")})),
        Err(_) => HttpResponse::ServiceUnavailable().json(&serde_json::json!({"error": "Worker canceled request"})),
    }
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
    println!("=== Starting MiniMax H3 W4A4 DiT Microservice (Port {}) ===", args.port);
    println!("  Accelerations: H3_ATTN={}, H3_STREAMING={}", std::env::var("H3_ATTN").unwrap_or_default(), std::env::var("H3_STREAMING").unwrap_or_default());

    let (tx, rx) = std_mpsc::channel();
    let model_path = args.model.clone();
    let blocks = args.blocks;
    let vram_blocks = args.vram_blocks;
    let ram_blocks = args.ram_blocks;
    let disk_blocks = args.disk_blocks;
    let tier_ratio = args.tier_ratio.clone();
    let reserve_gb = args.reserve_gb;
    let token_chunk = args.token_chunk;
    let mlp_chunk = args.mlp_chunk;
    std::thread::spawn(move || {
        worker_loop(model_path, blocks, vram_blocks, ram_blocks, disk_blocks, tier_ratio, reserve_gb, token_chunk, mlp_chunk, rx);
    });

    let addr = format!("0.0.0.0:{}", args.port);
    let tx_main = tx.clone();

    HttpServer::new(async move |_| {
        let tx = tx_main.clone();
        App::new()
            .service(web::resource("/health").to(async || {
                HttpResponse::Ok().json(&serde_json::json!({
                    "status": "ok",
                    "service": "fleet-dit-9411",
                    "backend": "pure-rust-nvrtc-w4a4"
                }))
            }))
            .service(web::resource("/sample").route(web::post().to(move |body: Bytes| handle_sample(tx.clone(), body))))
    })
    .bind(addr.as_str(), ntex::SharedCfg::new("server_9411"))?
    .workers(1)
    .run()
    .await
}
