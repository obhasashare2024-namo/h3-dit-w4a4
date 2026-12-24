use std::fs::File;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;

use anyhow::{bail, Context, Result};
use candle_core::cuda_backend::cudarc::driver::sys;

use crate::models::magi2::config::{
    EXPERTS_PER_HEAD, MOE_END_LAYER, MOE_START_LAYER, NUM_MOE_HEADS, NUM_MOE_LAYERS,
};
use crate::models::magi2::manifest::{Magi2Manifest, TensorLoc};

const POSIX_FADV_SEQUENTIAL: i32 = 2;
const POSIX_FADV_DONTNEED: i32 = 4;

extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}

#[derive(Debug, Clone, Copy)]
pub struct MemSnapshot {
    pub mem_available_bytes: u64,
    pub swap_total_bytes: u64,
    pub shmem_bytes: u64,
    pub cgroup_headroom_bytes: Option<u64>,
}

pub fn read_mem_snapshot() -> Result<MemSnapshot> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")?;
    let mut mem_available = 0u64;
    let mut swap_total = 0u64;
    let mut shmem = 0u64;
    for line in meminfo.lines() {
        let mut it = line.split_whitespace();
        let key = it.next().unwrap_or("");
        let val_kb: u64 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        match key {
            "MemAvailable:" => mem_available = val_kb * 1024,
            "SwapTotal:" => swap_total = val_kb * 1024,
            "Shmem:" => shmem = val_kb * 1024,
            _ => {}
        }
    }
    let cgroup_headroom = (|| {
        let max_s = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
        let cur_s = std::fs::read_to_string("/sys/fs/cgroup/memory.current").ok()?;
        let max_v: u64 = max_s.trim().parse().ok()?;
        let cur_v: u64 = cur_s.trim().parse().ok()?;
        Some(max_v.saturating_sub(cur_v))
    })();
    Ok(MemSnapshot {
        mem_available_bytes: mem_available,
        swap_total_bytes: swap_total,
        shmem_bytes: shmem,
        cgroup_headroom_bytes: cgroup_headroom,
    })
}

/// Page-locked host slab allocated strictly with `cuMemHostAlloc` (portable).
pub struct PinnedSlab {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for PinnedSlab {}
unsafe impl Sync for PinnedSlab {}

impl PinnedSlab {
    pub fn alloc(len: usize) -> Result<Self> {
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE;
        let res = unsafe { sys::cuMemHostAlloc(&mut ptr, len, flags) };
        if res != sys::CUresult::CUDA_SUCCESS || ptr.is_null() {
            bail!("cuMemHostAlloc({len} bytes) failed: {res:?}");
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for PinnedSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr as *mut std::ffi::c_void);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MoeLayerOffsets {
    pub wg_qw_off: usize,
    pub wg_sc_off: usize,
    pub wu_qw_off: usize,
    pub wu_sc_off: usize,
    pub wd_qw_off: usize,
    pub wd_sc_off: usize,
    pub total_bytes: usize,
    pub wg_qw_head: usize,
    pub wg_sc_head: usize,
    pub wu_qw_head: usize,
    pub wu_sc_head: usize,
    pub wd_qw_head: usize,
    pub wd_sc_head: usize,
}

#[inline]
fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

pub fn moe_layer_offsets(manifest: &Magi2Manifest, layer: usize) -> Result<MoeLayerOffsets> {
    let wg_qw = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_gate.qweight_preswizzled"))?.nbytes;
    let wg_sc = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_gate.scales_group256"))?.nbytes;
    let wu_qw = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_up.qweight_preswizzled"))?.nbytes;
    let wu_sc = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_up.scales_group256"))?.nbytes;
    let wd_qw = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_down.qweight_preswizzled"))?.nbytes;
    let wd_sc = manifest.get(&format!("block.layers.{layer}.mlp.moe_mlp.W_down.scales_group256"))?.nbytes;

    let mut cur = 0usize;
    let wg_qw_off = cur; cur = align_up(cur + wg_qw, 256);
    let wg_sc_off = cur; cur = align_up(cur + wg_sc, 256);
    let wu_qw_off = cur; cur = align_up(cur + wu_qw, 256);
    let wu_sc_off = cur; cur = align_up(cur + wu_sc, 256);
    let wd_qw_off = cur; cur = align_up(cur + wd_qw, 256);
    let wd_sc_off = cur; cur = align_up(cur + wd_sc, 256);
    debug_assert_eq!(wg_qw % NUM_MOE_HEADS, 0);
    debug_assert_eq!(EXPERTS_PER_HEAD * NUM_MOE_HEADS, 3072);
    Ok(MoeLayerOffsets {
        wg_qw_off, wg_sc_off, wu_qw_off, wu_sc_off, wd_qw_off, wd_sc_off,
        total_bytes: cur,
        wg_qw_head: wg_qw / NUM_MOE_HEADS,
        wg_sc_head: wg_sc / NUM_MOE_HEADS,
        wu_qw_head: wu_qw / NUM_MOE_HEADS,
        wu_sc_head: wu_sc / NUM_MOE_HEADS,
        wd_qw_head: wd_qw / NUM_MOE_HEADS,
        wd_sc_head: wd_sc / NUM_MOE_HEADS,
    })
}

pub struct MoePinnedStore {
    pub slabs: Vec<PinnedSlab>,
    pub offsets: Vec<MoeLayerOffsets>,
    pub shmem_before: u64,
    pub shmem_after: u64,
}

impl MoePinnedStore {
    pub fn load(manifest: &Magi2Manifest, min_avail_gib: f64, min_after_gib: f64) -> Result<Self> {
        let before = read_mem_snapshot()?;
        let min_avail_b = (min_avail_gib * (1u64 << 30) as f64) as u64;
        let min_after_b = (min_after_gib * (1u64 << 30) as f64) as u64;
        if before.swap_total_bytes != 0 {
            eprintln!("[magi2-loader] WARN: SwapTotal={} != 0", before.swap_total_bytes);
        }
        if before.mem_available_bytes < min_avail_b {
            bail!(
                "MemAvailable {:.2} GiB < gate {:.2} GiB (Shmem={:.2} GiB)",
                before.mem_available_bytes as f64 / (1u64 << 30) as f64,
                min_avail_gib,
                before.shmem_bytes as f64 / (1u64 << 30) as f64
            );
        }
        if let Some(hr) = before.cgroup_headroom_bytes {
            if hr < min_avail_b {
                bail!("cgroup headroom {:.2} GiB < gate {:.2} GiB", hr as f64 / (1u64 << 30) as f64, min_avail_gib);
            }
        }

        let mut offsets = Vec::with_capacity(NUM_MOE_LAYERS);
        let mut slabs = Vec::with_capacity(NUM_MOE_LAYERS);
        for l in MOE_START_LAYER..=MOE_END_LAYER {
            let off = moe_layer_offsets(manifest, l)?;
            let slab = PinnedSlab::alloc(off.total_bytes)
                .with_context(|| format!("alloc MoE slab L{l} ({} B)", off.total_bytes))?;
            offsets.push(off);
            slabs.push(slab);
            let snap = read_mem_snapshot()?;
            if snap.mem_available_bytes < min_after_b {
                drop(slabs);
                bail!(
                    "MemAvailable fell to {:.2} GiB (< {:.2} GiB) after pinning L{l}; released all slabs",
                    snap.mem_available_bytes as f64 / (1u64 << 30) as f64,
                    min_after_gib
                );
            }
        }

        let mut by_shard: Vec<Vec<(usize, usize, &TensorLoc)>> = vec![Vec::new(); manifest.shards.len()];
        for l in MOE_START_LAYER..=MOE_END_LAYER {
            let li = l - MOE_START_LAYER;
            let o = offsets[li];
            let items = [
                (o.wg_qw_off, format!("block.layers.{l}.mlp.moe_mlp.W_gate.qweight_preswizzled")),
                (o.wg_sc_off, format!("block.layers.{l}.mlp.moe_mlp.W_gate.scales_group256")),
                (o.wu_qw_off, format!("block.layers.{l}.mlp.moe_mlp.W_up.qweight_preswizzled")),
                (o.wu_sc_off, format!("block.layers.{l}.mlp.moe_mlp.W_up.scales_group256")),
                (o.wd_qw_off, format!("block.layers.{l}.mlp.moe_mlp.W_down.qweight_preswizzled")),
                (o.wd_sc_off, format!("block.layers.{l}.mlp.moe_mlp.W_down.scales_group256")),
            ];
            for (dst_off, key) in items {
                let loc = manifest.get(&key)?;
                by_shard[loc.shard_idx].push((li, dst_off, loc));
            }
        }

        for (si, shard) in manifest.shards.iter().enumerate() {
            let entries = &mut by_shard[si];
            if entries.is_empty() {
                continue;
            }
            entries.sort_by_key(|(_, _, loc)| loc.file_offset);
            let f = File::open(&shard.path)
                .with_context(|| format!("open shard {}", shard.path.display()))?;
            let fd = f.as_raw_fd();
            unsafe {
                let _ = posix_fadvise(fd, 0, shard.file_len as i64, POSIX_FADV_SEQUENTIAL);
            }
            for &(li, dst_off, loc) in entries.iter() {
                let dst = &mut slabs[li].as_mut_slice()[dst_off..dst_off + loc.nbytes];
                f.read_exact_at(dst, loc.file_offset)
                    .with_context(|| format!("pread {} off={} len={}", shard.path.display(), loc.file_offset, loc.nbytes))?;
            }
            unsafe {
                let _ = posix_fadvise(fd, 0, shard.file_len as i64, POSIX_FADV_DONTNEED);
            }
        }

        let after = read_mem_snapshot()?;
        eprintln!(
            "[magi2-loader] Pinned {} MoE slabs ({:.2} GiB) | MemAvail {:.2} -> {:.2} GiB | Shmem {:.2} -> {:.2} GiB",
            slabs.len(),
            slabs.iter().map(|s| s.len() as u64).sum::<u64>() as f64 / (1u64 << 30) as f64,
            before.mem_available_bytes as f64 / (1u64 << 30) as f64,
            after.mem_available_bytes as f64 / (1u64 << 30) as f64,
            before.shmem_bytes as f64 / (1u64 << 30) as f64,
            after.shmem_bytes as f64 / (1u64 << 30) as f64,
        );
        Ok(Self {
            slabs,
            offsets,
            shmem_before: before.shmem_bytes,
            shmem_after: after.shmem_bytes,
        })
    }

    pub fn unload(mut self) {
        self.slabs.clear();
        drop(self);
    }

    pub fn slice(&self, layer: usize, off: usize, len: usize) -> &[u8] {
        let li = layer - MOE_START_LAYER;
        unsafe { std::slice::from_raw_parts(self.slabs[li].as_ptr().add(off), len) }
    }
}

pub fn read_tensor_bytes(manifest: &Magi2Manifest, key: &str) -> Result<Vec<u8>> {
    let loc = manifest.get(key)?;
    let shard = &manifest.shards[loc.shard_idx];
    let f = File::open(&shard.path)?;
    let mut buf = vec![0u8; loc.nbytes];
    f.read_exact_at(&mut buf, loc.file_offset)?;
    unsafe {
        let _ = posix_fadvise(f.as_raw_fd(), loc.file_offset as i64, loc.nbytes as i64, POSIX_FADV_DONTNEED);
    }
    Ok(buf)
}

pub fn dequant_preswizzled_cpu_f32(qw_bytes: &[u8], sc_bytes: &[u8], n_raw: usize, k_raw: usize) -> Result<Vec<f32>> {
    let exp_qw = (n_raw / 8) * (k_raw / 64) * 32 * 2 * 4;
    let exp_sc = n_raw * (k_raw / 256) * 2;
    if qw_bytes.len() != exp_qw || sc_bytes.len() != exp_sc {
        bail!(
            "dequant shape mismatch N={n_raw} K={k_raw}: qw={} (exp {exp_qw}), sc={} (exp {exp_sc})",
            qw_bytes.len(),
            sc_bytes.len()
        );
    }
    let k64_cnt = k_raw / 64;
    let g_cnt = k_raw / 256;
    let mut out = vec![0.0f32; n_raw * k_raw];
    for n8 in 0..(n_raw / 8) {
        for k64 in 0..k64_cnt {
            for r8 in 0..8 {
                let row = n8 * 8 + r8;
                for t4 in 0..4 {
                    for t2 in 0..2 {
                        let qw_idx = ((((n8 * k64_cnt + k64) * 8 + r8) * 4 + t4) * 2 + t2) * 4;
                        let packed = u32::from_le_bytes(qw_bytes[qw_idx..qw_idx + 4].try_into().unwrap());
                        let t_idx = t4 + (t2 << 2);
                        let col_base = k64 * 64 + t_idx * 8;
                        let g = col_base / 256;
                        let sc_off = (row * g_cnt + g) * 2;
                        let sc = half::f16::from_le_bytes([sc_bytes[sc_off], sc_bytes[sc_off + 1]]).to_f32();
                        let base = row * k_raw + col_base;
                        for i in 0..8 {
                            let nib = ((packed >> (i * 4)) & 0xF) as i32;
                            let s4 = if nib >= 8 { nib - 16 } else { nib };
                            out[base + i] = (s4 as f32) * sc;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

pub fn sha256_hex(bytes: &[u8]) -> Result<String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(bytes)?;
    let out = child.wait_with_output()?;
    if !out.status.success() {
        bail!("sha256sum failed");
    }
    Ok(String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("").to_string())
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use super::*;
    use crate::models::magi2::config::{is_mm_layer, is_moe_layer, NUM_LAYERS};

    #[test]
    fn magi2_w4_oracle() -> Result<()> {
        let dir = Path::new("/mnt/4tbs/models/MAGI-2-preview-W4A4");
        if !dir.is_dir() {
            eprintln!("skip magi2_w4_oracle: model dir missing");
            return Ok(());
        }
        let manifest = Magi2Manifest::scan(dir)?;
        assert_eq!(manifest.shards.len(), 56);
        assert_eq!(manifest.tensors.len(), 1859);
        assert_eq!((0..NUM_LAYERS).filter(|&l| is_mm_layer(l)).count(), 4);
        assert_eq!((0..NUM_LAYERS).filter(|&l| is_moe_layer(l)).count(), 36);
        println!(
            "[magi2_w4_oracle] shards={} tensors={} non_moe={:.3} GiB moe={:.3} GiB",
            manifest.shards.len(),
            manifest.tensors.len(),
            manifest.non_moe_total_bytes as f64 / (1u64 << 30) as f64,
            manifest.moe_total_bytes as f64 / (1u64 << 30) as f64
        );

        let checks = [
            "block.layers.0.attention.linear_qkv",
            "block.layers.0.attention.linear_proj",
            "block.layers.0.attention.linear_g",
            "block.layers.0.mlp.up_gate_proj",
            "block.layers.0.mlp.down_proj",
            "block.layers.2.attention.linear_qkv",
            "block.layers.2.attention.linear_proj",
            "block.layers.2.attention.linear_g",
            "block.layers.2.mlp.split_linear",
            "block.layers.2.mlp.merge_linear",
            "block.layers.2.mlp.shared_expert_fc1",
            "block.layers.2.mlp.shared_expert_fc2",
            "block.layers.2.mlp.modality_specific_shared_expert_fc1",
            "block.layers.2.mlp.modality_specific_shared_expert_fc2",
            "block.layers.2.mlp.moe_mlp.gate",
            "block.layers.39.attention.linear_qkv",
            "block.layers.39.mlp.down_proj",
        ];

        let mut rust_hashes = std::collections::BTreeMap::new();
        let mut py_script = String::from("import json, sys, torch, hashlib; sys.path.insert(0, '/mnt/1thdd/.posix_pool/magi2_service'); from safetensors import safe_open; from w4a4_dequant import dequantize_preswizzled_group256\nout = {}\n");
        for prefix in checks {
            let qw_loc = manifest.get(&format!("{prefix}.qweight_preswizzled"))?;
            let sc_loc = manifest.get(&format!("{prefix}.scales_group256"))?;
            assert_eq!(qw_loc.shape.len(), 4, "{prefix} qw rank");
            assert_eq!(sc_loc.shape.len(), 2, "{prefix} sc rank");
            let n_raw = qw_loc.shape[0] * 8;
            let k_raw = qw_loc.shape[1] * 64;
            assert_eq!(sc_loc.shape[0], n_raw, "{prefix} sc N");
            assert_eq!(sc_loc.shape[1], k_raw / 256, "{prefix} sc G");
            let qw_b = read_tensor_bytes(&manifest, &format!("{prefix}.qweight_preswizzled"))?;
            let sc_b = read_tensor_bytes(&manifest, &format!("{prefix}.scales_group256"))?;
            let f32_w = dequant_preswizzled_cpu_f32(&qw_b, &sc_b, n_raw, k_raw)?;
            assert!(!f32_w.iter().any(|x| x.is_nan() || x.is_infinite()), "NaN/Inf in {prefix}");
            let sample_bytes: &[u8] = unsafe { std::slice::from_raw_parts(f32_w.as_ptr() as *const u8, f32_w.len().min(65536) * 4) };
            rust_hashes.insert(prefix.to_string(), sha256_hex(sample_bytes)?);
            let sp = manifest.shards[qw_loc.shard_idx].path.display();
            let sp_sc = manifest.shards[sc_loc.shard_idx].path.display();
            py_script.push_str(&format!(
                "with safe_open('{sp}', framework='pt') as a, safe_open('{sp_sc}', framework='pt') as b: w=dequantize_preswizzled_group256(a.get_tensor('{prefix}.qweight_preswizzled'), b.get_tensor('{prefix}.scales_group256'), out_dtype=torch.float32).contiguous(); out['{prefix}']=hashlib.sha256(w.flatten()[:65536].numpy().tobytes()).hexdigest()\n"
            ));
        }
        py_script.push_str("print(json.dumps(out))\n");
        let py_out = std::process::Command::new("python3").arg("-c").arg(&py_script).output()?;
        if !py_out.status.success() {
            bail!("python oracle failed: {}", String::from_utf8_lossy(&py_out.stderr));
        }
        let py_map: std::collections::BTreeMap<String, String> = serde_json::from_slice(&py_out.stdout)?;
        for (k, rh) in &rust_hashes {
            let ph = py_map.get(k).unwrap();
            assert_eq!(rh, ph, "BIT-EXACT mismatch for {k}: rust={rh} vs py={ph}");
        }
        println!("[magi2_w4_oracle] ALL {} non-MoE W4 classes BIT-EXACT match Python oracle!", rust_hashes.len());

        let mut py_moe = String::from("import json, sys, torch, hashlib; sys.path.insert(0, '/mnt/1thdd/.posix_pool/magi2_service'); from safetensors import safe_open; from w4a4_dequant import dequantize_preswizzled_group256\nout={}\n");
        let mut rust_moe = std::collections::BTreeMap::new();
        for (name, nr, kr) in [("W_gate", 256usize, 1280usize), ("W_up", 256, 1280), ("W_down", 1280, 256)] {
            let p_qw = format!("block.layers.2.mlp.moe_mlp.{name}.qweight_preswizzled");
            let p_sc = format!("block.layers.2.mlp.moe_mlp.{name}.scales_group256");
            let loc_q = manifest.get(&p_qw)?;
            let loc_s = manifest.get(&p_sc)?;
            let mut qb = vec![0u8; loc_q.nbytes / 3072];
            let mut sb = vec![0u8; loc_s.nbytes / 3072];
            File::open(&manifest.shards[loc_q.shard_idx].path)?.read_exact_at(&mut qb, loc_q.file_offset)?;
            File::open(&manifest.shards[loc_s.shard_idx].path)?.read_exact_at(&mut sb, loc_s.file_offset)?;
            let f32_w = dequant_preswizzled_cpu_f32(&qb, &sb, nr, kr)?;
            let sample: &[u8] = unsafe { std::slice::from_raw_parts(f32_w.as_ptr() as *const u8, f32_w.len() * 4) };
            rust_moe.insert(name.to_string(), sha256_hex(sample)?);
            let sp = manifest.shards[loc_q.shard_idx].path.display();
            let sp_sc = manifest.shards[loc_s.shard_idx].path.display();
            py_moe.push_str(&format!(
                "with safe_open('{sp}', framework='pt') as a, safe_open('{sp_sc}', framework='pt') as b: w=dequantize_preswizzled_group256(a.get_tensor('{p_qw}')[0], b.get_tensor('{p_sc}')[0], out_dtype=torch.float32).contiguous(); out['{name}']=hashlib.sha256(w.numpy().tobytes()).hexdigest()\n"
            ));
        }
        py_moe.push_str("print(json.dumps(out))\n");
        let out_m = std::process::Command::new("python3").arg("-c").arg(&py_moe).output()?;
        if !out_m.status.success() {
            bail!("python moe oracle failed: {}", String::from_utf8_lossy(&out_m.stderr));
        }
        let pm: std::collections::BTreeMap<String, String> = serde_json::from_slice(&out_m.stdout)?;
        for (k, rh) in &rust_moe {
            assert_eq!(rh, pm.get(k).unwrap(), "MoE L2 exp0 {k} mismatch!");
        }
        println!("[magi2_w4_oracle] MoE L2 exp0 W_gate/W_up/W_down FULL-TENSOR BIT-EXACT match Python oracle!");
        Ok(())
    }

    #[test]
    #[ignore] // allocates 51.4 GiB pinned RAM; run explicitly with --ignored
    fn magi2_slab_loader_smoke() -> Result<()> {
        let dir = Path::new("/mnt/4tbs/models/MAGI-2-preview-W4A4");
        let _dev = candle_core::Device::new_cuda(0)?;
        let manifest = Magi2Manifest::scan(dir)?;
        let store = MoePinnedStore::load(&manifest, 60.0, 8.0)?;
        assert_eq!(store.slabs.len(), 36);
        let o2 = store.offsets[0];
        let loc_s = manifest.get("block.layers.2.mlp.moe_mlp.W_gate.scales_group256")?;
        let raw_s = store.slice(2, o2.wg_sc_off, 4096);
        let mut f = File::open(&manifest.shards[loc_s.shard_idx].path)?;
        let mut direct = vec![0u8; 4096];
        f.read_exact_at(&mut direct, loc_s.file_offset)?;
        assert_eq!(sha256_hex(raw_s)?, sha256_hex(&direct)?, "slab raw byte mismatch L2 W_gate.scales");
        store.unload();
        let after = read_mem_snapshot()?;
        println!("[magi2_slab_loader_smoke] OK! Post-unload MemAvail={:.2} GiB, Shmem={:.2} GiB",
            after.mem_available_bytes as f64 / (1u64 << 30) as f64,
            after.shmem_bytes as f64 / (1u64 << 30) as f64);
        Ok(())
    }
}
