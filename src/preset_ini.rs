// START_PRESET_INI
//! preset.ini parsing and request resolution (std + anyhow only).
use anyhow::{anyhow, bail, Result};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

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

#[derive(Debug, Clone, Default)]
pub struct ModelPreset {
    pub alias: String, pub arch: Option<String>, pub modes: Vec<String>, pub model: Option<String>,
    pub video_vae: Option<String>, pub audio_vae: Option<String>, pub blocks: Option<i64>,
    pub default_steps: Option<usize>, pub video_device: Option<String>, pub audio_device: Option<String>,
    pub load_on_startup: bool, pub lazy_load: bool, pub ram_required_mb: Option<u64>,
    pub vram_required_mb: Option<u64>, pub env_overrides: BTreeMap<String, String>,
}
#[derive(Debug, Clone)]
pub struct PresetConfig {
    pub version: u32, pub schema: Option<String>, pub strict_whitelist: bool, pub models_dir: Option<PathBuf>,
    pub default_model: Option<String>, pub min_steps: usize, pub max_steps: usize,
    pub max_compute_cap: Option<u32>, pub presets: BTreeMap<String, ModelPreset>,
}

type Kv = BTreeMap<String, (usize, String)>;
#[derive(Default, Clone)]
struct Sec { kv: Kv, env: BTreeMap<String, String> }
const ROUTER: [&str; 5] = ["host", "port", "mode", "models-max", "models-autoload"];
const GLOBAL: [&str; 6] = ["models-dir", "strict-whitelist", "default-model", "min-steps", "max-steps", "max-compute-cap"];
const ALIAS: [&str; 3] = ["model", "video-vae", "audio-vae"];
const SHARED: [&str; 10] = ["arch", "modes", "blocks", "default-steps", "video-device", "audio-device",
    "load-on-startup", "lazy-load", "ram-required-mb", "vram-required-mb"];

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
            vram_required_mb: opt(&m, "vram-required-mb")?, env_overrides: env,
            load_on_startup: flag(&m, "load-on-startup")?.unwrap_or(false),
            lazy_load: flag(&m, "lazy-load")?.unwrap_or(false),
        };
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
        let src = "version=1\n[*]\nmodels-dir=/m\nmin-steps=2\nmax-steps=8\narch=h3\nlazy-load=true\nenv.FOO=1\n\
                   [a]\nmodel=a.bin\ndefault-steps=4\nenv.BAR=2\n[b]\nmodel=b.bin\narch=ltx\nlazy_load=false\n";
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
}
// END_PRESET_INI
