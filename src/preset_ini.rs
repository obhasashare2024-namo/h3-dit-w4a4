// START_PRESET_INI
//! preset.ini parsing and request resolution (std + anyhow only).
use anyhow::{anyhow, bail, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use crate::config::RuntimeOpts;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PresetResolveError { Forbidden(String), NotFound(String), BadRequest(String) }
impl fmt::Display for PresetResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forbidden(m) => write!(f, "forbidden: {m}"),
            Self::NotFound(m) => write!(f, "not found: {m}"),
            Self::BadRequest(m) => write!(f, "bad request: {m}"),
        }
    }
}
impl std::error::Error for PresetResolveError {}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelPreset {
    pub alias: String, pub arch: Option<String>, pub modes: Vec<String>, pub model: Option<String>,
    pub video_vae: Option<String>, pub audio_vae: Option<String>, pub blocks: Option<i64>,
    pub default_steps: Option<usize>, pub video_device: Option<String>, pub audio_device: Option<String>,
    pub load_on_startup: bool, pub lazy_load: bool, pub ram_required_mb: Option<u64>,
    pub vram_required_mb: Option<u64>, pub env_overrides: BTreeMap<String, String>,
    pub vram_blocks: Option<i64>,
    pub ram_blocks: Option<i64>,
    pub disk_blocks: Option<i64>,
    pub tier_ratio: Option<String>,
    pub offload: Option<String>,
    pub reserve_gb: Option<f64>,
    pub token_chunk: Option<usize>,
    pub mlp_chunk: Option<usize>,
    pub runtime_opts: RuntimeOpts,
}
#[derive(Debug, Clone)]
pub struct PresetConfig {
    pub version: u32, pub schema: Option<String>, pub strict_whitelist: bool, pub models_dir: Option<PathBuf>,
    pub default_model: Option<String>, pub min_steps: usize, pub max_steps: usize,
    pub max_compute_cap: Option<u32>, pub presets: BTreeMap<String, ModelPreset>,
    pub content_hash: u64,
}

type Kv = BTreeMap<String, (usize, String)>;
#[derive(Default, Clone)]
struct Sec { kv: Kv, env: BTreeMap<String, String> }
const ROUTER: [&str; 5] = ["host", "port", "mode", "models-max", "models-autoload"];
const GLOBAL: [&str; 6] = ["models-dir", "strict-whitelist", "default-model", "min-steps", "max-steps", "max-compute-cap"];
const ALIAS: [&str; 3] = ["model", "video-vae", "audio-vae"];
const SHARED: [&str; 18] = ["arch", "modes", "blocks", "default-steps", "video-device", "audio-device",
    "load-on-startup", "lazy-load", "ram-required-mb", "vram-required-mb",
    "vram-blocks", "ram-blocks", "disk-blocks", "tier-ratio",
    "offload", "reserve-gb", "token-chunk", "mlp-chunk"];

fn strip_comment(l: &str) -> &str {
    let mut q = false;
    for (i, c) in l.char_indices() {
        match c { '"' => q = !q, '#' | ';' if !q => return &l[..i], _ => {} }
    }
    l
}
fn unquote(v: &str) -> String { v.strip_prefix('"').and_then(|x| x.strip_suffix('"')).unwrap_or(v).to_string() }
fn opt<T: FromStr>(m: &Kv, k: &str) -> Result<Option<T>> where T::Err: fmt::Display {
    m.get(k).map(|(ln, v)| v.parse::<T>().map_err(|e| anyhow!("line {ln}: invalid {k} '{v}': {e}"))).transpose()
}
fn flag(m: &Kv, k: &str) -> Result<Option<bool>> {
    m.get(k).map(|(ln, v)| match v.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(anyhow!("line {ln}: invalid {k} '{v}' (expected bool)")),
    }).transpose()
}
fn text(m: &Kv, k: &str) -> Option<String> { m.get(k).map(|(_, v)| v.clone()).filter(|v| !v.is_empty()) }

pub fn validate_alias_token(s: &str) -> Result<(), PresetResolveError> {
    let bad = s.is_empty() || s.len() > 64 || s == "." || s.contains("..")
        || !s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if bad { Err(PresetResolveError::BadRequest(format!("invalid alias token {s:?} (<=64 chars of [A-Za-z0-9._-], no '..')"))) } else { Ok(()) }
}

pub fn resolve_safe_path(root: &Path, raw: &str) -> Result<PathBuf> {
    if raw.is_empty() || raw.contains('\0') { bail!("invalid path {raw:?}"); }
    let p = Path::new(raw);
    let joined = if p.is_absolute() { p.to_path_buf() } else { root.join(p) };
    let croot = root.canonicalize().map_err(|e| anyhow!("models root {}: {e}", root.display()))?;
    let c = joined.canonicalize().map_err(|e| anyhow!("path {raw:?}: {e}"))?;
    if !c.starts_with(&croot) { bail!("path {raw:?} escapes models root"); }
    if !c.is_file() { bail!("path {raw:?} is not a file"); }
    Ok(c)
}

pub fn parse_preset_ini(src: &str, cli_models_dir: Option<&Path>) -> Result<PresetConfig> {
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let mut secs: Vec<(String, Sec)> = vec![(String::new(), Sec::default())]; // [0] = top level
    for (i, raw) in src.lines().enumerate() {
        let ln = i + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() { continue; }
        if let Some(inner) = line.strip_prefix('[') {
            let name = inner.strip_suffix(']').ok_or_else(|| anyhow!("line {ln}: malformed section header"))?.trim();
            if name != "*" {
                if name.eq_ignore_ascii_case("default") { bail!("line {ln}: reserved section name 'default'"); }
                validate_alias_token(name).map_err(|e| anyhow!("line {ln}: section [{name}]: {e}"))?;
            }
            if secs.iter().any(|(n, _)| n == name) { bail!("line {ln}: duplicate section [{name}]"); }
            secs.push((name.to_string(), Sec::default()));
            continue;
        }
        let (k, v) = line.split_once('=').ok_or_else(|| anyhow!("line {ln}: expected key=value"))?;
        let (k, v) = (k.trim(), unquote(v.trim()));
        let scope = secs.last().unwrap().0.clone();
        let sec = &mut secs.last_mut().unwrap().1;
        if let Some(name) = k.get(..4).filter(|p| p.eq_ignore_ascii_case("env.")).and(k.get(4..)) {
            if scope.is_empty() || name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                bail!("line {ln}: invalid env override '{k}'");
            }
            if sec.env.insert(name.to_string(), v).is_some() { bail!("line {ln}: duplicate key '{k}'"); }
            continue;
        }
        let key = match k.to_ascii_lowercase().replace('_', "-").as_str() { "models-root" => "models-dir".to_string(), s => s.to_string() };
        if ROUTER.contains(&key.as_str()) { bail!("line {ln}: router key '{key}' is not allowed in preset files"); }
        let (g, a, s) = (GLOBAL.contains(&key.as_str()), ALIAS.contains(&key.as_str()), SHARED.contains(&key.as_str()));
        let ok = match scope.as_str() { "" => key == "version" || key == "schema", "*" => g || s, _ => a || s };
        if !ok {
            let at = if scope.is_empty() { "top level".to_string() } else { format!("[{scope}]") };
            bail!("line {ln}: key '{key}' is unknown or not allowed in {at}");
        }
        if sec.kv.insert(key.clone(), (ln, v)).is_some() { bail!("line {ln}: duplicate key '{key}'"); }
    }
    let top = &secs[0].1;
    let vln = top.kv.get("version").map_or(0, |x| x.0);
    let version = match opt::<u32>(&top.kv, "version")? {
        Some(1) => 1,
        Some(v) => bail!("line {vln}: unsupported version {v} (expected 1)"),
        None => bail!("missing 'version = 1'"),
    };
    let schema = text(&top.kv, "schema");
    if schema.as_deref().is_some_and(|x| x != "h3-rs") { bail!("line {}: schema must be 'h3-rs'", top.kv["schema"].0); }
    let star = secs.iter().find(|(n, _)| n == "*").map(|(_, s)| s.clone()).unwrap_or_default();
    let min_steps = opt::<usize>(&star.kv, "min-steps")?.unwrap_or(1);
    let max_steps = opt::<usize>(&star.kv, "max-steps")?.unwrap_or(100);
    if min_steps == 0 || min_steps > max_steps { bail!("invalid step bounds: min-steps={min_steps}, max-steps={max_steps}"); }
    let mut presets = BTreeMap::new();
    for (name, sec) in secs.iter().skip(1).filter(|(n, _)| n != "*") {
        let (mut m, mut env) = (star.kv.clone(), star.env.clone());
        m.extend(sec.kv.clone());
        env.extend(sec.env.clone());
        let p = ModelPreset {
            alias: name.clone(), arch: text(&m, "arch"), model: text(&m, "model"),
            modes: text(&m, "modes").map(|v| v.split(',').map(|x| x.trim().to_ascii_lowercase())
                .filter(|x| !x.is_empty()).collect::<Vec<_>>()).unwrap_or_default(),
            video_vae: text(&m, "video-vae"), audio_vae: text(&m, "audio-vae"), blocks: opt(&m, "blocks")?,
            default_steps: opt(&m, "default-steps")?, video_device: text(&m, "video-device"),
            audio_device: text(&m, "audio-device"), ram_required_mb: opt(&m, "ram-required-mb")?,
            vram_required_mb: opt(&m, "vram-required-mb")?, env_overrides: env.clone(),
            load_on_startup: flag(&m, "load-on-startup")?.unwrap_or(false),
            lazy_load: flag(&m, "lazy-load")?.unwrap_or(false),
            vram_blocks: None,
            ram_blocks: None,
            disk_blocks: None,
            tier_ratio: None,
            offload: None,
            reserve_gb: None,
            token_chunk: None,
            mlp_chunk: None,
            runtime_opts: parse_runtime_opts(&env)?,
        };
        let mut p = p;
        for k in ["vram-blocks", "ram-blocks", "disk-blocks", "tier-ratio", "offload", "reserve-gb", "token-chunk", "mlp-chunk"] {
            if let Some((ln, v)) = m.get(k) {
                apply_tier_key(&mut p, k, v, *ln)?;
            }
        }
        if let Some(d) = p.default_steps.filter(|d| *d < min_steps || *d > max_steps) {
            bail!("[{name}] default-steps {d} outside {min_steps}..={max_steps}");
        }
        presets.insert(name.clone(), p);
    }
    let default_model = text(&star.kv, "default-model");
    if let Some(d) = &default_model {
        validate_alias_token(d).map_err(|e| anyhow!("default-model: {e}"))?;
        if !presets.contains_key(d) { bail!("default-model '{d}' has no matching [section]"); }
    }
    Ok(PresetConfig {
        version, schema, min_steps, max_steps, default_model, presets,
        strict_whitelist: flag(&star.kv, "strict-whitelist")?.unwrap_or(true),
        models_dir: cli_models_dir.map(Path::to_path_buf).or_else(|| text(&star.kv, "models-dir").map(PathBuf::from)),
        max_compute_cap: opt(&star.kv, "max-compute-cap")?,
        content_hash: fnv1a64(src.as_bytes()),
    })
}

impl PresetConfig {
    pub fn from_file(path: &Path, cli_models_dir: Option<&Path>) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        let src = String::from_utf8(bytes).map_err(|e| anyhow!("{}: not valid UTF-8: {e}", path.display()))?;
        parse_preset_ini(&src, cli_models_dir).map_err(|e| anyhow!("{}: {e}", path.display()))
    }

    pub fn validate_startup_quotas(&self, models_max: usize, lazy_load_cli: bool) -> Result<()> {
        if models_max == 0 { bail!("models-max must be >= 1"); }
        if let Some(p) = self.presets.values().find(|p| p.load_on_startup && p.lazy_load) {
            bail!("[{}] load-on-startup conflicts with lazy-load", p.alias);
        }
        let eager: Vec<&str> = self.presets.values()
            .filter(|p| p.load_on_startup && !lazy_load_cli).map(|p| p.alias.as_str()).collect();
        if eager.len() > models_max {
            bail!("{} load-on-startup presets ({}) exceed models-max {models_max}", eager.len(), eager.join(","));
        }
        Ok(())
    }

    pub fn resolve_request(&self, mode: &str, model_or_hint: Option<&str>) -> Result<&ModelPreset, PresetResolveError> {
        use PresetResolveError::*;
        let mode = mode.trim().to_ascii_lowercase();
        if mode.is_empty() { return Err(BadRequest("mode required".into())); }
        let Some(key) = model_or_hint.map(str::trim).filter(|h| !h.is_empty()).or(self.default_model.as_deref()) else {
            return Err(BadRequest("model required (no default-model configured)".into()));
        };
        validate_alias_token(key)?;
        let p = self.presets.get(key).ok_or_else(|| if self.strict_whitelist {
            Forbidden(format!("model '{key}' is not whitelisted"))
        } else { NotFound(format!("model '{key}' not found")) })?;
        if !p.modes.is_empty() && !p.modes.contains(&mode) {
            return Err(BadRequest(format!("model '{key}' does not support mode '{mode}'")));
        }
        Ok(p)
    }
}


fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn parse_env_bool(k: &str, v: &str) -> Result<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => bail!("invalid bool for env.{k}: '{v}'"),
    }
}

pub fn parse_runtime_opts(env: &BTreeMap<String, String>) -> Result<RuntimeOpts> {
    let mut opts = RuntimeOpts::default();
    for (k, v) in env {
        match k.as_str() {
            "H3_ATTN_GROUPS" => {
                let g: usize = v.trim().parse().map_err(|_| anyhow!("invalid env.{k} '{v}': expected usize"))?;
                if g == 0 { bail!("env.{k} must be >= 1"); }
                opts.attn_groups = Some(g);
            }
            "H3_FUSED_ROT" => {
                let t = v.trim().to_ascii_lowercase();
                if t == "auto" { opts.fused_rot = None; }
                else { opts.fused_rot = Some(parse_env_bool(k, v)?); }
            }
            "H3_STREAMING" => opts.streaming = Some(parse_env_bool(k, v)?),
            "H3_DTYPE" => {
                let t = v.trim().to_ascii_lowercase();
                match t.as_str() {
                    "f32" | "f16" | "bf16" => opts.dtype = Some(t),
                    _ => bail!("invalid env.{k} '{v}': expected f32|f16|bf16"),
                }
            }
            "H3_ATTN" => {
                let t = v.trim().to_ascii_lowercase();
                match t.as_str() {
                    "flash" | "int8" | "attn8" => opts.attn = Some(t),
                    _ => bail!("invalid env.{k} '{v}': expected flash|int8|attn8"),
                }
            }
            "H3_ATTN_BUDGET" => {
                let b: usize = v.trim().parse().map_err(|_| anyhow!("invalid env.{k} '{v}': expected usize"))?;
                if b == 0 { bail!("env.{k} must be > 0"); }
                opts.attn_budget = Some(b);
            }
            "H3_FORCE_GPU_ATT" => opts.force_gpu_att = Some(parse_env_bool(k, v)?),
            "H3_ZERO_OFFLOAD" => opts.zero_offload = Some(parse_env_bool(k, v)?),
            "H3_SCALED_F16_X" => opts.scaled_f16_x = Some(parse_env_bool(k, v)?),
            "H3_PROFILE" => opts.profile = Some(parse_env_bool(k, v)?),
            "H3_DEBUG" => opts.debug = Some(parse_env_bool(k, v)?),
            _ => bail!("forbidden or unknown env override 'env.{k}' (not in RuntimeOpts whitelist)"),
        }
    }
    Ok(opts)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresetDiff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub changed: Vec<String>,
}

impl PresetDiff {
    pub fn has_changes(&self) -> bool {
        !self.added.is_empty() || !self.removed.is_empty() || !self.changed.is_empty()
    }
}

impl PresetConfig {
    pub fn diff(&self, next: &PresetConfig) -> PresetDiff {
        let mut d = PresetDiff::default();
        for k in next.presets.keys() {
            match self.presets.get(k) {
                None => d.added.push(k.clone()),
                Some(old_p) if old_p != &next.presets[k] => d.changed.push(k.clone()),
                _ => {}
            }
        }
        for k in self.presets.keys() {
            if !next.presets.contains_key(k) {
                d.removed.push(k.clone());
            }
        }
        d
    }
}

fn apply_tier_key(p: &mut ModelPreset, key: &str, val: &str, line: usize) -> Result<bool> {
    match key {
        "vram-blocks" => p.vram_blocks = Some(parse_block_count(key, val, line)?),
        "ram-blocks" => p.ram_blocks = Some(parse_block_count(key, val, line)?),
        "disk-blocks" => p.disk_blocks = Some(parse_block_count(key, val, line)?),
        "tier-ratio" => p.tier_ratio = Some(validate_tier_ratio(val, line)?),
        "offload" => match val {
            "ram" | "disk" => p.offload = Some(val.to_string()),
            _ => bail!("line {line}: offload must be exactly \"ram\" or \"disk\" (lowercase), got '{val}'"),
        },
        "reserve-gb" => {
            let g: f64 = val.parse().map_err(|_| anyhow!("line {line}: reserve-gb must be a number, got '{val}'"))?;
            if !g.is_finite() || g < 0.0 { bail!("line {line}: reserve-gb must be finite and >= 0, got '{val}'"); }
            p.reserve_gb = Some(g);
        }
        "token-chunk" => p.token_chunk = Some(parse_pos_usize(key, val, line)?),
        "mlp-chunk" => p.mlp_chunk = Some(parse_pos_usize(key, val, line)?),
        _ => return Ok(false),
    }
    Ok(true)
}

fn parse_block_count(key: &str, val: &str, line: usize) -> Result<i64> {
    let n: i64 = val.parse().map_err(|_| anyhow!("line {line}: {key} must be an integer, got '{val}'"))?;
    if n < -1 { bail!("line {line}: {key} must be >= -1, got {n}"); }
    Ok(n)
}

fn parse_pos_usize(key: &str, val: &str, line: usize) -> Result<usize> {
    let n: usize = val.parse().map_err(|_| anyhow!("line {line}: {key} must be a positive integer, got '{val}'"))?;
    if n == 0 { bail!("line {line}: {key} must be > 0"); }
    Ok(n)
}

fn validate_tier_ratio(val: &str, line: usize) -> Result<String> {
    let parts: Vec<&str> = val.split(':').map(|s| s.trim()).collect();
    if parts.len() != 3 { bail!("line {line}: tier-ratio must be 'vram:ram:disk', got '{val}'"); }
    let mut sum = 0u64;
    for pt in &parts {
        let n: u64 = pt.parse().map_err(|_| anyhow!("line {line}: tier-ratio part '{pt}' is not a non-negative integer"))?;
        sum += n;
    }
    if sum == 0 { bail!("line {line}: tier-ratio must not be all zeros"); }
    Ok(parts.join(":"))
}

// START_PRESET_INI (delta 2/3)
// 需要的 use（缺哪個補哪個）:
// use std::collections::HashMap;
// use std::path::Path;
// use anyhow::{anyhow, bail, Context, Result};

const GLOBAL_INI_NAMES: [&str; 2] = ["_global.ini", "global.ini"];

impl PresetConfig {
    /// 單檔（原行為）或目錄（一模型一檔）。
    pub fn from_path(path: &Path, cli_models_dir: Option<&Path>) -> Result<PresetConfig> {
        if path.is_file() {
            return Self::from_file(path, cli_models_dir); // ADAPT: 若 from_file 簽名不同請對齊
        }
        if path.is_dir() {
            let (text, segs) = combine_dir(path)?;
            // ADAPT: from_text = 既有「文字 -> PresetConfig」核心解析
            return parse_preset_ini(&text, cli_models_dir).map_err(|e| {
                anyhow!(
                    "preset dir '{}': {}",
                    path.display(),
                    remap_line_refs(&format!("{e:#}"), &segs)
                )
            });
        }
        bail!("preset path '{}' does not exist or is neither a file nor a directory", path.display())
    }
}

#[derive(Debug, Clone)]
struct DirSegment {
    file: String,
    first_combined: usize, // 合成文字中此檔第一行（1-based）
    local_at_first: usize, // 該行對應的原檔行號（0 = 注入的 [alias] 標頭）
}

enum LineKind<'a> {
    Skip,
    Header(&'a str),
    KeyVal(&'a str, &'a str),
    Other,
}

fn classify(line: &str) -> LineKind<'_> {
    let t = line.trim();
    if t.is_empty() || t.starts_with('#') || t.starts_with(';') {
        return LineKind::Skip;
    }
    if t.starts_with('[') {
        return match t.find(']') {
            Some(i) => {
                let rest = t[i + 1..].trim();
                if rest.is_empty() || rest.starts_with('#') || rest.starts_with(';') {
                    LineKind::Header(t[1..i].trim())
                } else {
                    LineKind::Other
                }
            }
            None => LineKind::Other,
        };
    }
    match t.split_once('=') {
        Some((k, v)) => LineKind::KeyVal(k.trim(), v.trim()),
        None => LineKind::Other,
    }
}

/// 去引號 / 去行尾註解，僅用於 version、alias 的預檢。
fn clean_value(v: &str) -> String {
    let v = v.trim();
    if let Some(rest) = v.strip_prefix('"') {
        if let Some(end) = rest.find('"') {
            return rest[..end].to_string();
        }
    }
    let mut cut = v.len();
    for (i, c) in v.char_indices() {
        if i > 0 && (c == '#' || c == ';') && v[..i].ends_with(char::is_whitespace) {
            cut = i;
            break;
        }
    }
    v[..cut].trim().to_string()
}

struct DirFile {
    lines: Vec<String>,
    aliases: Vec<String>,
    injected_header: bool,
}

fn normalize_dir_file(fname: &str, stem: &str, raw: &str, is_global: bool) -> Result<DirFile> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let mut lines: Vec<String> = raw.lines().map(|l| l.to_string()).collect();
    let first_hdr = lines.iter().position(|l| matches!(classify(l), LineKind::Header(_)));
    let bare = first_hdr.is_none();
    let top_end = first_hdr.unwrap_or(lines.len());

    // 頂層區（第一個 [section] 之前）：驗 version、取 alias
    let mut alias_override: Option<String> = None;
    let mut meaningful = false;
    for idx in 0..top_end {
        let lineno = idx + 1;
        let (k, v) = match classify(&lines[idx]) {
            LineKind::KeyVal(k, v) => (k.to_string(), v.to_string()),
            LineKind::Skip => continue,
            _ => {
                meaningful = true; // 交給核心解析器報錯（行號會被還原）
                continue;
            }
        };
        meaningful = true;
        if k.eq_ignore_ascii_case("version") {
            let cv = clean_value(&v);
            if cv != "1" {
                bail!("{fname}:{lineno}: version must be exactly 1, got '{cv}'");
            }
            lines[idx].clear(); // 保持行數；合成文字開頭已有 version = 1
        } else if bare && !is_global && k.eq_ignore_ascii_case("alias") {
            if alias_override.is_some() {
                bail!("{fname}:{lineno}: duplicate 'alias' key");
            }
            alias_override = Some(clean_value(&v));
            lines[idx].clear();
        } else if !bare && !is_global {
            bail!("{fname}:{lineno}: top-level key '{k}' is not allowed before [section] in a per-model file");
        }
    }

    // 區段：收集 alias，限制 [*] 只能在 global
    let mut aliases: Vec<String> = Vec::new();
    for idx in top_end..lines.len() {
        if let LineKind::Header(name) = classify(&lines[idx]) {
            let lineno = idx + 1;
            if name == "*" {
                if !is_global {
                    bail!("{fname}:{lineno}: [*] is only allowed in _global.ini / global.ini in directory mode");
                }
            } else if is_global {
                bail!("{fname}:{lineno}: global ini may only contain [*]");
            } else {
                validate_alias_token(name) // ADAPT: 既有 alias 驗證
                    .with_context(|| format!("{fname}:{lineno}: bad alias '[{name}]'"))?;
                aliases.push(name.to_string());
            }
        }
    }

    let mut injected_header = false;
    if bare && !is_global {
        if !meaningful {
            bail!("{fname}: empty .ini file");
        }
        let alias = alias_override.unwrap_or_else(|| stem.to_string());
        validate_alias_token(&alias).with_context(|| format!("{fname}: bad alias '{alias}'"))?;
        lines.insert(0, format!("[{alias}]"));
        aliases.push(alias);
        injected_header = true;
    }
    Ok(DirFile { lines, aliases, injected_header })
}

fn is_ignored_ini_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    name.starts_with('.') || l.ends_with(".bak") || l.ends_with('~')
}

fn is_global_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    GLOBAL_INI_NAMES.contains(&l.as_str())
}

/// 掃描目錄 -> 合成單一 INI 文字 + 行號對照表。
fn combine_dir(dir: &Path) -> Result<(String, Vec<DirSegment>)> {
    let mut names: Vec<String> = Vec::new();
    for ent in std::fs::read_dir(dir).with_context(|| format!("read preset dir '{}'", dir.display()))? {
        let ent = ent?;
        let Ok(name) = ent.file_name().into_string() else { continue };
        if is_ignored_ini_name(&name) || !name.to_ascii_lowercase().ends_with(".ini") {
            continue;
        }
        if !ent.path().is_file() {
            continue;
        }
        names.push(name);
    }
    names.sort();

    let globals: Vec<&String> = names.iter().filter(|n| is_global_name(n)).collect();
    if globals.len() > 1 {
        bail!("both '{}' and '{}' exist; keep only one global ini", globals[0], globals[1]);
    }
    let mut ordered: Vec<(String, bool)> = globals.iter().map(|g| ((*g).clone(), true)).collect();
    ordered.extend(names.iter().filter(|n| !is_global_name(n)).map(|n| (n.clone(), false)));

    let mut combined: Vec<String> = vec!["version = 1".to_string()];
    let mut segs: Vec<DirSegment> = Vec::new();
    let mut seen: HashMap<String, String> = HashMap::new();

    for (name, is_global) in ordered {
        let path = dir.join(&name);
        let raw = std::fs::read_to_string(&path).with_context(|| format!("read '{}'", path.display()))?;
        let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(&name);
        let nf = normalize_dir_file(&name, stem, &raw, is_global)?;

        for a in &nf.aliases {
            if let Some(prev) = seen.insert(a.clone(), name.clone()) {
                if prev != name {
                    bail!("duplicate alias '{a}' across preset files: '{prev}' and '{name}'");
                }
                // 同檔重複交給核心解析器處理
            }
        }
        segs.push(DirSegment {
            file: name.clone(),
            first_combined: combined.len() + 1,
            local_at_first: if nf.injected_header { 0 } else { 1 },
        });
        combined.extend(nf.lines);
    }
    if seen.is_empty() {
        bail!("no model *.ini files found in '{}'", dir.display());
    }
    Ok((combined.join("\n") + "\n", segs))
}

fn locate(segs: &[DirSegment], combined_line: usize) -> Option<(&str, usize)> {
    let s = segs.iter().rev().find(|s| s.first_combined <= combined_line)?;
    Some((&s.file, (combined_line - s.first_combined + s.local_at_first).max(1)))
}

/// 把核心解析器訊息裡的 "line N"（合成行號）換成 "檔名:原行號"。
/// ADAPT: 若既有錯誤格式不是 "line N"，改這裡的前綴字串。
fn remap_line_refs(msg: &str, segs: &[DirSegment]) -> String {
    let lower = msg.to_ascii_lowercase();
    let mut out = String::with_capacity(msg.len());
    let mut i = 0;
    while i < msg.len() {
        if lower[i..].starts_with("line ") {
            let ds = i + 5;
            let digits: String = msg[ds..].chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<usize>() {
                if let Some((file, local)) = locate(segs, n) {
                    out.push_str(&format!("{file}:{local}"));
                    i = ds + digits.len();
                    continue;
                }
            }
        }
        let ch = msg[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}
// END_PRESET_INI (delta 2/3)
#[cfg(test)]
mod tests {
    use super::*;
    fn errs(cases: &[(&str, &str)]) {
        for (src, needle) in cases {
            let e = parse_preset_ini(src, None).unwrap_err().to_string();
            assert!(e.contains(needle), "{src:?} -> {e}");
        }
    }

    #[test]
    fn bom_crlf_and_quoted_comments() {
        let src = "\u{feff}version = 1\r\nschema = h3-rs\r\n; c\r\n[*]\r\nmodels_dir = \"/m;x#y\" # tail\r\n[a]\r\nmodel = a.bin\r\n";
        let c = parse_preset_ini(src, None).unwrap();
        assert_eq!((c.version, c.schema.as_deref()), (1, Some("h3-rs")));
        assert_eq!(c.models_dir.as_deref(), Some(Path::new("/m;x#y")));
        assert_eq!(c.presets["a"].model.as_deref(), Some("a.bin"));
    }

    #[test]
    fn duplicates_report_line_numbers() {
        for (src, needle) in [
            ("version=1\n[a]\n[b]\n[a]\n", "line 4"),
            ("version=1\n[a]\nblocks=1\nBLOCKS=2\n", "line 4"),
            ("version=1\n[a]\nlazy_load=true\nlazy-load=false\n", "line 4"),
            ("version=1\nversion=1\n", "line 2"),
            ("version=1\n[*]\nenv.A=1\nenv.A=2\n", "line 4"),
        ] {
            let e = parse_preset_ini(src, None).unwrap_err().to_string();
            assert!(e.contains(needle) && e.contains("duplicate"), "{src:?} -> {e}");
        }
    }

    #[test]
    fn rejects_unknown_router_and_bad_headers() {
        errs(&[
            ("version=1\n[a]\nn-gpu-layers=1\n", "line 3"), ("version=1\n[a]\nbloks=1\n", "line 3"),
            ("version=1\n[*]\nhost=0.0.0.0\n", "line 3"), ("version=1\n[a]\nmodels_max=2\n", "line 3"),
            ("version=2\n", "version"), ("", "version"), ("version=1\nschema=x\n", "schema"),
            ("version=1\n[default]\n", "line 2"), ("version=1\n[../x]\n", "line 2"), ("version=1\n[/]\n", "line 2"),
        ]);
    }

    #[test]
    fn star_inheritance_and_scope_boundaries() {
        let src = "version=1\n[*]\nmodels-dir=/m\nmin-steps=2\nmax-steps=8\narch=h3\nlazy-load=true\nenv.H3_PROFILE=1\n\
                   [a]\nmodel=a.bin\ndefault-steps=4\nenv.H3_DEBUG=1\n[b]\nmodel=b.bin\narch=ltx\nlazy_load=false\n";
        let c = parse_preset_ini(src, None).unwrap();
        let (a, b) = (&c.presets["a"], &c.presets["b"]);
        assert!(a.lazy_load && !b.lazy_load);
        assert_eq!((a.arch.as_deref(), b.arch.as_deref()), (Some("h3"), Some("ltx")));
        assert_eq!(a.env_overrides.len(), 2);
        assert_eq!(b.env_overrides.len(), 1);
        let c = parse_preset_ini(src, Some(Path::new("/cli"))).unwrap();
        assert_eq!(c.models_dir, Some(PathBuf::from("/cli")));
        for bad in ["[*]\nmodel=x", "[*]\nvideo-vae=x", "[*]\naudio_vae=x", "[a]\nmodels-dir=/x", "[a]\nmodels_root=/x",
                    "[a]\nstrict-whitelist=true", "[a]\ndefault-model=a", "[a]\nmin-steps=1", "[a]\nmax-compute-cap=61"] {
            errs(&[(&format!("version=1\n{bad}\n"), "line 3")]);
        }
        errs(&[("version=1\n[*]\nmax-steps=4\n[a]\ndefault-steps=5\n", "default-steps")]);
    }

    #[test]
    fn alias_token_rules() {
        assert!(validate_alias_token("ltx-2.5_q4").is_ok());
        assert!(validate_alias_token(&"a".repeat(64)).is_ok());
        let long = "a".repeat(65);
        for bad in ["", ".", "a/b", "a\\b", "a..b", "a:b", "~a", "a\0b", "é", long.as_str()] {
            assert!(matches!(validate_alias_token(bad), Err(PresetResolveError::BadRequest(_))), "{bad:?}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn safe_path_blocks_symlink_escape() {
        let base = std::env::temp_dir().join(format!("h3_preset_{}", std::process::id()));
        let (root, out) = (base.join("root"), base.join("out.bin"));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(&out, b"x").unwrap();
        std::fs::write(root.join("ok.bin"), b"x").unwrap();
        std::os::unix::fs::symlink(&out, root.join("link.bin")).unwrap();
        std::os::unix::fs::symlink(root.join("ok.bin"), root.join("inner.bin")).unwrap();
        assert!(resolve_safe_path(&root, "ok.bin").unwrap().starts_with(root.canonicalize().unwrap()));
        assert!(resolve_safe_path(&root, "inner.bin").is_ok());
        let abs = out.to_string_lossy().into_owned();
        for bad in ["link.bin", "../out.bin", "sub", "missing.bin", "", abs.as_str()] {
            assert!(resolve_safe_path(&root, bad).is_err(), "{bad:?}");
        }
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn startup_quotas() {
        let c = parse_preset_ini("version=1\n[a]\nload-on-startup=true\n[b]\nload_on_startup=true\n[c]\nlazy-load=true\n", None).unwrap();
        assert!(c.validate_startup_quotas(2, false).is_ok());
        assert!(c.validate_startup_quotas(1, false).is_err());
        assert!(c.validate_startup_quotas(1, true).is_ok());
        assert!(c.validate_startup_quotas(0, true).is_err());
        let c = parse_preset_ini("version=1\n[a]\nload-on-startup=true\nlazy-load=true\n", None).unwrap();
        assert!(c.validate_startup_quotas(5, false).is_err());
    }

    #[test]
    fn resolve_request_403_404_400() {
        use PresetResolveError::*;
        let mk = |strict: bool| parse_preset_ini(
            &format!("version=1\n[*]\nstrict-whitelist={strict}\ndefault-model=a\n[a]\nmodes=t2v,i2v\n"), None).unwrap();
        let c = mk(true);
        assert_eq!(c.resolve_request("T2V", Some("a")).unwrap().alias, "a");
        assert_eq!(c.resolve_request("i2v", None).unwrap().alias, "a");
        assert!(matches!(c.resolve_request("t2v", Some("zzz")), Err(Forbidden(_))));
        assert!(matches!(c.resolve_request("a2v", Some("a")), Err(BadRequest(_))));
        assert!(matches!(c.resolve_request("t2v", Some("../x")), Err(BadRequest(_))));
        assert!(matches!(c.resolve_request("", Some("a")), Err(BadRequest(_))));
        assert!(matches!(mk(false).resolve_request("t2v", Some("zzz")), Err(NotFound(_))));
    }

// START_PRESET_INI (delta 3/3)  —— 放進 mod tests

// 若 tests 裡已有 temp dir helper，改用既有的並刪掉這個。
struct TmpDir(std::path::PathBuf);
impl TmpDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("h3rs_preset_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TmpDir(p)
    }
    fn write(&self, name: &str, body: &str) {
        std::fs::write(self.0.join(name), body).unwrap();
    }
}
impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir_body(vram: i64, ram: i64, disk: i64, offload: &str, ratio: &str) -> String {
    // ADAPT: 若你的 schema 要求模型路徑鍵（例如 model = ...），在這裡加一行。
    format!(
        "# bare per-model file (directory mode)\n\
         vram-blocks = {vram}\n\
         ram-blocks = {ram}\n\
         disk-blocks = {disk}\n\
         offload = {offload}\n\
         tier-ratio = {ratio}\n\
         video-device = auto\n\
         audio-device = cpu\n"
    )
}

#[test]
fn dir_mode_four_ini_files() {
    let t = TmpDir::new("four");
    t.write("h3-dit.ini", &dir_body(0, 48, 0, "ram", "0:48:0"));
    t.write("ltx25-dit.ini", &dir_body(0, 24, 24, "disk", "0:24:24"));
    t.write("h3-vae.ini", &dir_body(2, 0, 0, "ram", "1:0:0"));
    t.write("ltx25-vae.ini", &dir_body(0, 4, 0, "ram", "0:1:0"));
    // 這兩個必須被忽略（即使內容不是合法 INI）
    t.write(".hidden.ini", "this is not an ini file\n");
    t.write("h3-dit.ini.bak", "garbage = = =\n");

    let cfg = PresetConfig::from_path(&t.0, Some(t.0.as_path())).expect("dir mode load");
    assert_eq!(cfg.presets.len(), 4); // ADAPT: 你的 models 容器

    let a = cfg.resolve_request("dit", Some("h3-dit")).expect("h3-dit");
    assert_eq!(a.alias, "h3-dit"); // alias 取檔名 stem
    assert_eq!(a.vram_blocks, Some(0));
    assert_eq!(a.ram_blocks, Some(48));
    assert_eq!(a.disk_blocks, Some(0));
    assert_eq!(a.offload.as_deref(), Some("ram"));
    assert_eq!(a.tier_ratio.as_deref(), Some("0:48:0"));

    let b = cfg.resolve_request("dit", Some("ltx25-dit")).expect("ltx25-dit");
    assert_eq!(b.offload.as_deref(), Some("disk"));
    assert_eq!(b.disk_blocks, Some(24));

    let c = cfg.resolve_request("vae", Some("ltx25-vae")).expect("ltx25-vae");
    assert_eq!(c.alias, "ltx25-vae");
    assert_eq!(c.ram_blocks, Some(4));
    assert!(cfg.resolve_request("vae", Some("h3-vae")).is_ok());

    // 跨檔重複 alias -> fail-fast，且點名兩個檔
    let d = TmpDir::new("dup");
    d.write("a.ini", "alias = shared\nram-blocks = 1\n");
    d.write("b.ini", "alias = shared\nram-blocks = 2\n");
    let err = PresetConfig::from_path(&d.0, Some(d.0.as_path())).unwrap_err();
    let msg = format!("{err:#}");
    assert!(msg.contains("shared"), "{msg}");
    assert!(msg.contains("a.ini") && msg.contains("b.ini"), "{msg}");
}

#[test]
fn dir_mode_strict_version_and_offload_case() {
    // 有寫 version 就嚴格驗 1
    let v = TmpDir::new("ver");
    v.write("m.ini", "version = 2\nram-blocks = 1\n");
    let msg = format!("{:#}", PresetConfig::from_path(&v.0, Some(v.0.as_path())).unwrap_err());
    assert!(msg.contains("m.ini:1") && msg.contains("version"), "{msg}");

    // offload 只接受小寫 ram|disk
    let o = TmpDir::new("off");
    o.write("m.ini", "offload = RAM\n");
    let msg = format!("{:#}", PresetConfig::from_path(&o.0, Some(o.0.as_path())).unwrap_err());
    assert!(msg.contains("offload"), "{msg}");
}

#[test]
fn env_overrides_parse_into_runtime_opts_and_reject_forbidden() {
    let d = TmpDir::new("envopts");
    d.write("_global.ini", "version = 1\n[*]\nstrict-whitelist = true\n");
    d.write("h3-dit.ini", "arch = H3\nmodes = dit\nmodel = m.safetensors\nenv.H3_ATTN_GROUPS = 14\nenv.H3_FUSED_ROT = 1\nenv.H3_DTYPE = f32\nenv.H3_STREAMING = true\n");
    let cfg = PresetConfig::from_path(&d.0, Some(d.0.as_path())).unwrap();
    let p = cfg.presets.get("h3-dit").unwrap();
    assert_eq!(p.runtime_opts.attn_groups, Some(14));
    assert_eq!(p.runtime_opts.fused_rot, Some(true));
    assert_eq!(p.runtime_opts.dtype.as_deref(), Some("f32"));
    assert_eq!(p.runtime_opts.streaming, Some(true));

    let bad = TmpDir::new("envbad");
    bad.write("m.ini", "env.H3_NAN_CHECK = 0\n");
    let err = format!("{:#}", PresetConfig::from_path(&bad.0, Some(bad.0.as_path())).unwrap_err());
    assert!(err.contains("H3_NAN_CHECK") && err.contains("whitelist"), "{err}");
}

#[test]
fn preset_diff_detects_added_removed_changed() {
    let a = TmpDir::new("diff_a");
    a.write("_global.ini", "version = 1\n");
    a.write("m1.ini", "model = a.safetensors\nram-blocks = 10\n");
    a.write("m2.ini", "model = b.safetensors\nram-blocks = 20\n");
    let cfg_a = PresetConfig::from_path(&a.0, Some(a.0.as_path())).unwrap();

    let b = TmpDir::new("diff_b");
    b.write("_global.ini", "version = 1\n");
    b.write("m1.ini", "model = a.safetensors\nram-blocks = 12\n");
    b.write("m3.ini", "model = c.safetensors\nram-blocks = 30\n");
    let cfg_b = PresetConfig::from_path(&b.0, Some(b.0.as_path())).unwrap();

    let diff = cfg_a.diff(&cfg_b);
    assert_eq!(diff.added, vec!["m3"]);
    assert_eq!(diff.removed, vec!["m2"]);
    assert_eq!(diff.changed, vec!["m1"]);
}
// END_PRESET_INI (delta 3/3)
}
// END_PRESET_INI
