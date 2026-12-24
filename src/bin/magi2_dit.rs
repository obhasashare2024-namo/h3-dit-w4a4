use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Result};
use clap::Parser;
use h3_rs::models::magi2::config::Magi2Config;
use h3_rs::models::magi2::decode::{decode_to_mp4, DecodeSpec};
use h3_rs::models::magi2::dit::{GlobalLayout, Magi2DitEngine, StepPack};
use h3_rs::models::magi2::loader::read_mem_snapshot;
use h3_rs::models::magi2::manifest::Magi2Manifest;
use h3_rs::models::magi2::sampler::{
    depack_and_cfg, load_ckpt, pack_step, read_f32_vec, save_ckpt_atomic, write_edl_v1,
    write_f32_atomic, FlowUniPc, Magi2Checkpoint, Magi2Inputs, AUDIO_CHANNELS, TEXT_CHANNELS,
    VIDEO_CHANNELS,
};

#[derive(serde::Deserialize)]
struct InputsMeta {
    vt: usize,
    vh: usize,
    vw: usize,
    audio_len: usize,
    txt_len: usize,
    null_len: usize,
    ref_h: usize,
    ref_w: usize,
    has_ref: bool,
    seed: u64,
}

#[derive(Parser)]
#[command(name = "magi2_dit", about = "MAGI-2-preview W4A4 sm_61 DiT runner (h3-rs)")]
struct Cli {
    #[arg(long, default_value = "/mnt/4tbs/models/MAGI-2-preview-W4A4")]
    model_dir: PathBuf,
    #[arg(long)]
    check_manifest: bool,
    #[arg(long)]
    step0_pack: Option<PathBuf>,
    #[arg(long)]
    inputs_dir: Option<PathBuf>,
    #[arg(long)]
    out_dir: Option<PathBuf>,
    #[arg(long)]
    edl_dir: Option<PathBuf>,
    #[arg(long)]
    out_f32: Option<PathBuf>,
    /// Optional Stage 3 CPU VAE decode + ffmpeg mux to final MP4 (runs after DiT engine & VRAM are freed!)
    #[arg(long)]
    out_mp4: Option<PathBuf>,
    #[arg(long, default_value = "/mnt/1thdd/.posix_pool/magi2_cpu_venv/bin/python")]
    vae_python: PathBuf,
    #[arg(long, default_value = "/mnt/1thdd/.posix_pool/magi2_service")]
    vae_service_dir: PathBuf,
    #[arg(long)]
    no_turbo_vae: bool,
    /// Skip DiT sampling and run Stage 3 decode directly on existing --edl-dir/latent_{video,audio}.f32
    #[arg(long)]
    decode_only: bool,
    #[arg(long, default_value_t = 8)]
    steps: usize,
    #[arg(long, default_value_t = 5.0)]
    shift: f32,
    #[arg(long, default_value_t = 5.0)]
    video_cfg: f32,
    #[arg(long, default_value_t = 7.0)]
    audio_cfg: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    use_ref_for_uncond: bool,
    #[arg(long)]
    resume: bool,
    /// Optional test flag: exit immediately with code 99 after saving step N checkpoint (for --resume parity test)
    #[arg(long)]
    stop_after_step: Option<usize>,
    /// Run pure-CPU FlowUniPc + DataProxy oracle dump against --inputs-dir (no GPU / slab load)
    #[arg(long)]
    dump_pack_oracle: Option<PathBuf>,
}

fn load_inputs(dir: &Path) -> Result<(Magi2Inputs, Vec<f32>, Vec<f32>, InputsMeta)> {
    let meta: InputsMeta = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let txt_feat = read_f32_vec(&dir.join("text_emb.f32"))?;
    if txt_feat.len() != meta.txt_len * TEXT_CHANNELS {
        bail!("text_emb len mismatch: {} vs {}", txt_feat.len(), meta.txt_len * TEXT_CHANNELS);
    }
    let null_p = dir.join("null_txt.f32");
    let null_txt_feat = if meta.null_len > 0 && null_p.exists() {
        read_f32_vec(&null_p)?
    } else {
        Vec::new()
    };
    let (ref_feat, ref_special) = if meta.has_ref {
        (
            Some(read_f32_vec(&dir.join("ref_feat.f32"))?),
            Some(read_f32_vec(&dir.join("special_tok.f32"))?),
        )
    } else {
        (None, None)
    };
    let lat_v = read_f32_vec(&dir.join("init_lat_v.f32"))?;
    let lat_a = read_f32_vec(&dir.join("init_lat_a.f32"))?;
    if lat_v.len() != VIDEO_CHANNELS * meta.vt * meta.vh * meta.vw {
        bail!("init_lat_v len mismatch");
    }
    if lat_a.len() != meta.audio_len * AUDIO_CHANNELS {
        bail!("init_lat_a len mismatch");
    }
    let inp = Magi2Inputs {
        vt: meta.vt,
        vh: meta.vh,
        vw: meta.vw,
        audio_len: meta.audio_len,
        txt_feat,
        txt_len: meta.txt_len,
        null_txt_feat,
        null_len: meta.null_len,
        ref_feat,
        ref_h: meta.ref_h,
        ref_w: meta.ref_w,
        ref_special,
    };
    Ok((inp, lat_v, lat_a, meta))
}


fn split_pack_seg(pack: &StepPack, seg_idx: usize) -> StepPack {
    let start = pack.meta.cu_seqlens[seg_idx];
    let end = pack.meta.cu_seqlens[seg_idx + 1];
    let s_seg = end - start;
    let rd = pack.meta.rope_dim;
    let td = pack.meta.time_dim;
    StepPack {
        meta: h3_rs::models::magi2::dit::StepPackMeta {
            s_tot: s_seg,
            cu_seqlens: vec![0, s_seg],
            rope_dim: rd,
            time_dim: td,
        },
        x_raw: pack.x_raw[start * 5120..end * 5120].to_vec(),
        mod_map: pack.mod_map[start..end].to_vec(),
        time_tok: pack.time_tok[start * td..end * td].to_vec(),
        rope: pack.rope[start * rd..end * rd].to_vec(),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Magi2Config::from_env()?;

    // Fast pure-CPU oracle mode for FlowUniPc + DataProxy + Fourier verification
    if let Some(ref oracle_out) = cli.dump_pack_oracle {
        let inp_dir = cli.inputs_dir.as_ref().ok_or_else(|| anyhow::anyhow!("--inputs-dir required"))?;
        let (inp, lat_v, lat_a, _meta) = load_inputs(inp_dir)?;
        let sched = FlowUniPc::new(cli.steps, cli.shift);
        let (pack, sl) = pack_step(&inp, &lat_v, &lat_a, sched.timesteps[0], cli.use_ref_for_uncond || inp.ref_feat.is_some());
        std::fs::create_dir_all(oracle_out)?;
        write_f32_atomic(&oracle_out.join("x_raw.f32"), &pack.x_raw)?;
        write_f32_atomic(&oracle_out.join("rope.f32"), &pack.rope)?;
        write_f32_atomic(&oracle_out.join("time_tok.f32"), &pack.time_tok)?;
        let mm_bytes: &[u8] = unsafe { std::slice::from_raw_parts(pack.mod_map.as_ptr() as *const u8, pack.mod_map.len() * 4) };
        std::fs::write(oracle_out.join("mod_map.i32"), mm_bytes)?;
        // Also run synthetic 8-step FlowUniPc with deterministic fake model_output
        let mut sv = FlowUniPc::new(cli.steps, cli.shift);
        let mut xv: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin()).collect();
        for s in 0..cli.steps {
            let mo: Vec<f32> = xv.iter().enumerate().map(|(i, &v)| 0.7 * v + 0.2 * ((i + s * 7) as f32).cos()).collect();
            xv = sv.step(&mo, &xv);
        }
        write_f32_atomic(&oracle_out.join("unipc_out.f32"), &xv)?;
        std::fs::write(
            oracle_out.join("meta.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "s_tot": pack.meta.s_tot,
                "cu_seqlens": pack.meta.cu_seqlens,
                "sigmas": sv.sigmas,
                "timesteps": sv.timesteps,
                "cond_vid_start": sl.cond_vid_start,
                "cond_aud_start": sl.cond_aud_start,
                "uncond_vid_start": sl.uncond_vid_start,
                "uncond_aud_start": sl.uncond_aud_start,
            }))?,
        )?;
        println!("[magi2_dit] Dumped oracle to {}", oracle_out.display());
        return Ok(());
    }

    let snap = read_mem_snapshot()?;
    let manifest = Magi2Manifest::scan(&cli.model_dir)?;
    println!(
        "[magi2_dit] shards={} tensors={} non_moe={:.3}GiB moe={:.3}GiB | MemAvail={:.2}GiB Swap={} Shmem={:.2}GiB | wdown={:?} gateup={:?}",
        manifest.shards.len(),
        manifest.tensors.len(),
        manifest.non_moe_total_bytes as f64 / (1u64 << 30) as f64,
        manifest.moe_total_bytes as f64 / (1u64 << 30) as f64,
        snap.mem_available_bytes as f64 / (1u64 << 30) as f64,
        snap.swap_total_bytes,
        snap.shmem_bytes as f64 / (1u64 << 30) as f64,
        cfg.wdown_mode,
        cfg.gateup_mode,
    );
    if cli.check_manifest {
        return Ok(());
    }

    if cli.decode_only {
        let inp_dir = cli.inputs_dir.as_ref().ok_or_else(|| anyhow::anyhow!("--inputs-dir required for --decode-only"))?;
        let edl_dir = cli.edl_dir.as_ref().ok_or_else(|| anyhow::anyhow!("--edl-dir required for --decode-only"))?;
        let mp4_path = cli.out_mp4.as_ref().ok_or_else(|| anyhow::anyhow!("--out-mp4 required for --decode-only"))?;
        let meta: InputsMeta = serde_json::from_slice(&std::fs::read(inp_dir.join("meta.json"))?)?;
        let dec = decode_to_mp4(&DecodeSpec {
            python_bin: &cli.vae_python,
            service_dir: &cli.vae_service_dir,
            edl_dir,
            out_mp4: mp4_path,
            vt: meta.vt,
            vh: meta.vh,
            vw: meta.vw,
            audio_len: meta.audio_len,
            use_turbo: !cli.no_turbo_vae,
            fps: 25,
        })?;
        println!("MAGI2_DECODE_ONLY_OK: {} bytes={} wav={} decode_elapsed={:.2}s", mp4_path.display(), dec.mp4_bytes, dec.wav_path, dec.elapsed_s);
        return Ok(());
    }

    // Mode A: single-step-pack benchmark (PR-4)
    if let Some(ref pack_dir) = cli.step0_pack {
        let pack = StepPack::load(pack_dir)?;
        let max_seg = pack.meta.cu_seqlens.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(pack.meta.s_tot);
        let mut eng = Magi2DitEngine::load(&cli.model_dir, cfg, pack.meta.s_tot, max_seg)?;
        let layout = GlobalLayout::build(&pack, &eng.stream)?;
        for step in 0..cli.steps {
            let (out, t) = eng.forward_full(&pack, &layout)?;
            let rms = (out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / out.len() as f64).sqrt();
            println!(
                "[magi2_dit] step {}/{} | total={:.2}s | mhc={:.2}s attn={:.2}s dense_mlp={:.2}s moe_pre={:.2}s moe_routed={:.2}s moe_merge={:.2}s | peak_VRAM={:.0} MiB | out_rms={:.5}",
                step + 1, cli.steps, t.total_s, t.mhc_s, t.attn_s, t.dense_mlp_s,
                t.moe_pre_shared_s, t.moe_routed_s, t.moe_merge_s, t.peak_vram_mib, rms
            );
            if let Some(ref p) = cli.out_f32 {
                write_f32_atomic(p, &out)?;
            }
        }
        return Ok(());
    }

    // Mode B: full multi-step FlowUniPC + CFG + atomic ckpt + h3-edl-v1 sampling (PR-5 / Phase 3)
    let inp_dir = cli.inputs_dir.as_ref().ok_or_else(|| anyhow::anyhow!("pass --step0-pack or --inputs-dir"))?;
    let out_dir = cli.out_dir.clone().unwrap_or_else(|| inp_dir.join("rust_out"));
    let edl_dir = cli.edl_dir.clone().unwrap_or_else(|| out_dir.join("intermediates"));
    std::fs::create_dir_all(&out_dir)?;
    std::fs::create_dir_all(&edl_dir)?;
    let ckpt_path = out_dir.join("ckpt_latest.json");

    let (inp, mut lat_v, mut lat_a, meta) = load_inputs(inp_dir)?;
    let use_ref = cli.use_ref_for_uncond || inp.ref_feat.is_some();
    let mut v_sched = FlowUniPc::new(cli.steps, cli.shift);
    let mut a_sched = FlowUniPc::new(cli.steps, cli.shift);
    let mut start_step = 0usize;

    if cli.resume && ckpt_path.exists() {
        let ck = load_ckpt(&ckpt_path)?;
        if ck.steps == cli.steps && (ck.shift - cli.shift).abs() < 1e-4 && ck.vt == inp.vt && ck.vh == inp.vh && ck.vw == inp.vw && ck.audio_len == inp.audio_len {
            lat_v = ck.lat_v;
            lat_a = ck.lat_a;
            v_sched = ck.v_sched;
            a_sched = ck.a_sched;
            start_step = ck.step_done + 1;
            println!("[magi2_dit] Resumed from {} at step {}/{}", ckpt_path.display(), start_step, cli.steps);
        } else {
            bail!("checkpoint config mismatch in {}", ckpt_path.display());
        }
    }

    let (sample_pack, _) = pack_step(&inp, &lat_v, &lat_a, v_sched.timesteps[0], use_ref);
    let s_tot = sample_pack.meta.s_tot;
    let max_seg = sample_pack.meta.cu_seqlens.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(s_tot);
    let wdown_str = format!("{:?}", cfg.wdown_mode);
    let split_cfg = sample_pack.meta.cu_seqlens.len() == 3 && (s_tot > 25_000 || matches!(std::env::var("H3_MAGI2_SPLIT_CFG").as_deref(), Ok("1")));
    let eng_s_tot = if split_cfg { max_seg } else { s_tot };
    if split_cfg {
        println!("[magi2_dit] split_cfg=ON (s_tot={s_tot} -> per-branch max_seg={max_seg} to stay inside 8GB VRAM)");
    }
    let mut eng = Magi2DitEngine::load(&cli.model_dir, cfg, eng_s_tot, max_seg)?;
    let layout_merged = if !split_cfg { Some(GlobalLayout::build(&sample_pack, &eng.stream)?) } else { None };
    let layout_cond = if split_cfg { Some(GlobalLayout::build(&split_pack_seg(&sample_pack, 0), &eng.stream)?) } else { None };
    let layout_uncond = if split_cfg { Some(GlobalLayout::build(&split_pack_seg(&sample_pack, 1), &eng.stream)?) } else { None };

    let t_run = Instant::now();
    for idx in start_step..cli.steps {
        let t_val = v_sched.timesteps[idx];
        let (pack, sl) = pack_step(&inp, &lat_v, &lat_a, t_val, use_ref);
        let (out, t) = if split_cfg {
            let (oc, tc) = eng.forward_full(&split_pack_seg(&pack, 0), layout_cond.as_ref().unwrap())?;
            let (ou, tu) = eng.forward_full(&split_pack_seg(&pack, 1), layout_uncond.as_ref().unwrap())?;
            let mut merged = Vec::with_capacity(oc.len() + ou.len());
            merged.extend_from_slice(&oc);
            merged.extend_from_slice(&ou);
            let comb = h3_rs::models::magi2::dit::StepTiming {
                total_s: tc.total_s + tu.total_s,
                mhc_s: tc.mhc_s + tu.mhc_s,
                attn_s: tc.attn_s + tu.attn_s,
                dense_mlp_s: tc.dense_mlp_s + tu.dense_mlp_s,
                moe_pre_shared_s: tc.moe_pre_shared_s + tu.moe_pre_shared_s,
                moe_routed_s: tc.moe_routed_s + tu.moe_routed_s,
                moe_merge_s: tc.moe_merge_s + tu.moe_merge_s,
                peak_vram_mib: tc.peak_vram_mib.max(tu.peak_vram_mib),
            };
            (merged, comb)
        } else {
            eng.forward_full(&pack, layout_merged.as_ref().unwrap())?
        };
        let (v_vel, a_vel) = depack_and_cfg(&out, &sl, cli.video_cfg, cli.audio_cfg);
        lat_v = v_sched.step(&v_vel, &lat_v);
        lat_a = a_sched.step(&a_vel, &lat_a);
        let ckpt = Magi2Checkpoint {
            step_done: idx,
            steps: cli.steps,
            shift: cli.shift,
            seed: if cli.seed != 42 { cli.seed } else { meta.seed },
            vt: inp.vt,
            vh: inp.vh,
            vw: inp.vw,
            audio_len: inp.audio_len,
            lat_v: lat_v.clone(),
            lat_a: lat_a.clone(),
            v_sched: v_sched.clone(),
            a_sched: a_sched.clone(),
        };
        save_ckpt_atomic(&ckpt_path, &ckpt)?;
        let v_rms = (lat_v.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / lat_v.len() as f64).sqrt();
        let a_rms = (lat_a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / lat_a.len() as f64).sqrt();
        println!(
            "[magi2_dit] sample {}/{} (t={t_val}) | total={:.2}s | mhc={:.2}s attn={:.2}s dense={:.2}s moe_pre={:.2}s moe_r={:.2}s moe_m={:.2}s | VRAM={:.0} MiB | v_rms={v_rms:.4} a_rms={a_rms:.4}",
            idx + 1, cli.steps, t.total_s, t.mhc_s, t.attn_s, t.dense_mlp_s,
            t.moe_pre_shared_s, t.moe_routed_s, t.moe_merge_s, t.peak_vram_mib
        );
        if cli.stop_after_step == Some(idx + 1) {
            println!("[magi2_dit] --stop-after-step {} triggered cleanly", idx + 1);
            std::process::exit(99);
        }
    }
    let elapsed_s = t_run.elapsed().as_secs_f64();
    write_f32_atomic(&edl_dir.join("latent_video.f32"), &lat_v)?;
    write_f32_atomic(&edl_dir.join("latent_audio.f32"), &lat_a)?;
    write_f32_atomic(&out_dir.join("latent_video.f32"), &lat_v)?;
    write_f32_atomic(&out_dir.join("latent_audio.f32"), &lat_a)?;
    write_edl_v1(
        &edl_dir, cli.steps, cli.shift, meta.seed, inp.vt, inp.vh, inp.vw, inp.audio_len,
        cli.video_cfg, cli.audio_cfg, &wdown_str, elapsed_s,
    )?;
    // Explicitly drop DiT engine (releasing VRAM + 51.4 GiB pinned slabs) before Stage 3 CPU decode!
    drop(layout_merged);
    drop(layout_cond);
    drop(layout_uncond);
    drop(eng);
    println!("MAGI2_DIT_SAMPLE_OK: elapsed={elapsed_s:.2}s out={} edl={}", out_dir.display(), edl_dir.display());
    if let Some(ref mp4_path) = cli.out_mp4 {
        let dec = decode_to_mp4(&DecodeSpec {
            python_bin: &cli.vae_python,
            service_dir: &cli.vae_service_dir,
            edl_dir: &edl_dir,
            out_mp4: mp4_path,
            vt: inp.vt,
            vh: inp.vh,
            vw: inp.vw,
            audio_len: inp.audio_len,
            use_turbo: !cli.no_turbo_vae,
            fps: 25,
        })?;
        println!(
            "MAGI2_E2E_MP4_OK: {} bytes={} wav={} decode_elapsed={:.2}s",
            mp4_path.display(), dec.mp4_bytes, dec.wav_path, dec.elapsed_s
        );
    }
    Ok(())
}
