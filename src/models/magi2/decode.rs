//! Modular Stage 3 decode wrapper for MAGI-2-preview (`TurboVAED` + `Stable Audio Open 1.0` + ffmpeg mux).
//! Invokes CPU-only `magi2_vae_19003` strictly AFTER `Magi2DitEngine` has been dropped (zero VRAM/RAM overlap),
//! writes atomic `audio.wav` + `output.mp4`, and records Stage 3 metadata into `magi2.edl.json`.
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use anyhow::{bail, Context, Result};

pub struct DecodeSpec<'a> {
    pub python_bin: &'a Path,
    pub service_dir: &'a Path,
    pub edl_dir: &'a Path,
    pub out_mp4: &'a Path,
    pub vt: usize,
    pub vh: usize,
    pub vw: usize,
    pub audio_len: usize,
    pub use_turbo: bool,
    pub fps: u32,
}

pub struct DecodeResult {
    pub mp4_bytes: u64,
    pub wav_path: String,
    pub elapsed_s: f64,
}

const PY_DECODE_HELPER: &str = r#"
import json, os, sys, time, wave, subprocess, numpy as np, torch
cfg = json.loads(sys.argv[1])
sys.path.insert(0, cfg["service_dir"])
import magi2_vae_19003 as vae_mod

edl_dir = cfg["edl_dir"]
os.makedirs(edl_dir, exist_ok=True)
out_mp4 = cfg["out_mp4"]
os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)

lv = np.fromfile(os.path.join(edl_dir, "latent_video.f32"), dtype=np.float32).reshape(1, 48, cfg["vt"], cfg["vh"], cfg["vw"])
la = np.fromfile(os.path.join(edl_dir, "latent_audio.f32"), dtype=np.float32).reshape(1, cfg["audio_len"], 64)
lv_pt = os.path.join(edl_dir, "latent_video.pt")
la_pt = os.path.join(edl_dir, "latent_audio.pt")
torch.save(torch.from_numpy(lv.copy()), lv_pt)
torch.save(torch.from_numpy(la.copy()), la_pt)

vid_npy = os.path.join(edl_dir, "out_vid.npy")
aud_npy = os.path.join(edl_dir, "out_aud.npy")
t0 = time.time()
dv = vae_mod.decode_video(vae_mod.DecodeVideoReq(latent_path=lv_pt, output_path=vid_npy, use_turbo=bool(cfg["use_turbo"])))
da = vae_mod.decode_audio(vae_mod.DecodeAudioReq(latent_path=la_pt, output_path=aud_npy))

vid = np.load(vid_npy)
aud = np.load(aud_npy)
raw_vid = os.path.join(edl_dir, "vid.rgb24")
wav_path = os.path.join(edl_dir, "audio.wav")
vid.tofile(raw_vid)
aud_i16 = (np.clip(aud, -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open(wav_path + ".tmp", "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(44100); wf.writeframes(aud_i16.tobytes())
os.replace(wav_path + ".tmp", wav_path)

T, H, W, _ = vid.shape
tmp_mp4 = out_mp4 + ".tmp.mp4"
subprocess.run([
    "ffmpeg", "-y", "-loglevel", "error",
    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(cfg["fps"]),
    "-i", raw_vid, "-i", wav_path,
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", tmp_mp4,
], check=True)
os.replace(tmp_mp4, out_mp4)
print(json.dumps({
    "status": "ok",
    "video_decode_s": dv["elapsed_s"],
    "audio_decode_s": da["elapsed_s"],
    "total_s": round(time.time() - t0, 2),
    "video_shape": list(vid.shape),
    "audio_shape": list(aud.shape),
    "wav_path": wav_path,
    "out_mp4": out_mp4,
    "mp4_bytes": os.path.getsize(out_mp4),
}))
"#;

pub fn decode_to_mp4(spec: &DecodeSpec<'_>) -> Result<DecodeResult> {
    let t0 = Instant::now();
    let payload = serde_json::json!({
        "service_dir": spec.service_dir.to_string_lossy(),
        "edl_dir": spec.edl_dir.to_string_lossy(),
        "out_mp4": spec.out_mp4.to_string_lossy(),
        "vt": spec.vt,
        "vh": spec.vh,
        "vw": spec.vw,
        "audio_len": spec.audio_len,
        "use_turbo": spec.use_turbo,
        "fps": spec.fps,
    });
    let out = Command::new(spec.python_bin)
        .arg("-c")
        .arg(PY_DECODE_HELPER)
        .arg(payload.to_string())
        .output()
        .with_context(|| format!("failed to spawn {}", spec.python_bin.display()))?;
    if !out.status.success() {
        bail!(
            "Stage 3 decode failed (exit={:?}):\nstdout: {}\nstderr: {}",
            out.status.code(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let last_line = stdout.lines().rev().find(|l| l.trim().starts_with('{')).unwrap_or("");
    let info: serde_json::Value = serde_json::from_str(last_line)
        .with_context(|| format!("bad Stage 3 JSON output: {stdout}"))?;
    let mp4_bytes = info["mp4_bytes"].as_u64().unwrap_or(0);
    let wav_path = info["wav_path"].as_str().unwrap_or("").to_string();

    // Merge Stage 3 metadata into magi2.edl.json atomically if present
    let edl_path = spec.edl_dir.join("magi2.edl.json");
    if edl_path.exists() {
        if let Ok(mut edl) = serde_json::from_slice::<serde_json::Value>(&std::fs::read(&edl_path)?) {
            if let Some(obj) = edl.as_object_mut() {
                obj.insert("output_mp4".into(), serde_json::json!(spec.out_mp4.to_string_lossy()));
                obj.insert("audio_wav".into(), serde_json::json!(wav_path));
                obj.insert("mp4_bytes".into(), serde_json::json!(mp4_bytes));
                obj.insert("video_decode_s".into(), info["video_decode_s"].clone());
                obj.insert("audio_decode_s".into(), info["audio_decode_s"].clone());
                obj.insert("use_turbo_vae".into(), serde_json::json!(spec.use_turbo));
            }
            let tmp = edl_path.with_extension("json.tmp");
            {
                let mut f = File::create(&tmp)?;
                f.write_all(&serde_json::to_vec_pretty(&edl)?)?;
                f.sync_all()?;
            }
            std::fs::rename(&tmp, &edl_path)?;
        }
    }
    Ok(DecodeResult {
        mp4_bytes,
        wav_path,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}
