#!/usr/bin/env bash
set -euo pipefail

# Unified hardware-adaptive installer for h3-dit-w4a4 (`h3` + `server_9411`).
# Auto-detects Apple Silicon (MLX) vs NVIDIA CUDA compute capability (`sm_61`..`sm_90`),
# detects the installed nvcc CUDA version for CUDARC_CUDA_VERSION, selects compatible
# Cargo features (`cuda,serve` for cc < 80; `cuda,flash-attn,serve` for cc >= 80),
# builds & installs binaries, and optionally links an external ComfyUI model root.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PREFIX="${PREFIX:-}"
if [ -z "$PREFIX" ]; then
  if [ "$(id -u)" -eq 0 ]; then
    PREFIX="/usr/local"
  else
    PREFIX="$HOME/.local"
  fi
fi

PROFILE="release"
COMPUTE_CAP="${CUDA_COMPUTE_CAP:-}"
FLASH_ATTN="auto"   # auto | on | off
MODELS_DIR="${H3_MODELS_DIR:-}"
WITH_UI="auto"      # auto | on | off
JOBS=""
DRY_RUN=0
CHECK_ONLY=0
RUN_TESTS=0
TARGET_DIR="${CARGO_TARGET_DIR:-}"

usage() {
  cat <<'USAGE'
Usage: ./install.sh [OPTIONS]

Options:
  --prefix <DIR>             Install prefix for bin/h3 & bin/server_9411 (default: ~/.local or /usr/local if root)
  --profile <NAME>           Cargo profile: release | dist | dev (default: release)
  --cap <CC>                 Override CUDA compute capability, e.g. 61, 75, 80, 86, 89, 90
  --flash-attn <auto|on|off> Control candle-flash-attn feature (default: auto -> off for cc < 80, on for cc >= 80)
  --models-dir <DIR>         Prepare ComfyUI layout dirs under <DIR> and symlink ~/.cache/h3-rs/models -> <DIR>
  --target-dir <DIR>         Override CARGO_TARGET_DIR
  --with-ui                  Require building ui/dist with pnpm (fails if pnpm missing)
  --skip-ui                  Do not build ui/dist even if pnpm is available
  --jobs <N>                 Cargo parallel build jobs (-j)
  --check                    Run cargo check only (no build/install)
  --test                     Run cargo test --lib after building
  --dry-run                  Print detected hardware, toolchain, features, and exit without building
  -h, --help                 Show this help
USAGE
}

while [ $# -gt 0 ]; do
  case "$1" in
    --prefix)      PREFIX="$2"; shift 2 ;;
    --profile)     PROFILE="$2"; shift 2 ;;
    --cap)         COMPUTE_CAP="$2"; shift 2 ;;
    --flash-attn)  FLASH_ATTN="$2"; shift 2 ;;
    --models-dir)  MODELS_DIR="$2"; shift 2 ;;
    --target-dir)  TARGET_DIR="$2"; shift 2 ;;
    --with-ui)     WITH_UI="on"; shift 1 ;;
    --skip-ui)     WITH_UI="off"; shift 1 ;;
    --jobs)        JOBS="$2"; shift 2 ;;
    --check)       CHECK_ONLY=1; shift 1 ;;
    --test)        RUN_TESTS=1; shift 1 ;;
    --dry-run)     DRY_RUN=1; shift 1 ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "[ERROR] Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

case "$PROFILE" in
  release|dist|dev) ;;
  *) echo "[ERROR] Invalid --profile '$PROFILE' (expected release, dist, or dev)" >&2; exit 1 ;;
esac
case "$FLASH_ATTN" in
  auto|on|off) ;;
  *) echo "[ERROR] Invalid --flash-attn '$FLASH_ATTN' (expected auto, on, or off)" >&2; exit 1 ;;
esac

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

echo "============================================================"
echo "  h3-dit-w4a4 Unified Hardware-Adaptive Installer"
echo "  Host OS / Arch : $OS_NAME / $ARCH_NAME"
echo "  Install Prefix : $PREFIX"
echo "  Cargo Profile  : $PROFILE"
echo "============================================================"

maybe_build_ui() {
  if [ "$WITH_UI" = "off" ]; then
    echo "[UI] Skipping ui/dist build (--skip-ui)."
    return 0
  fi
  if [ -d "$SCRIPT_DIR/ui/dist" ] && [ "$(find "$SCRIPT_DIR/ui/dist" -maxdepth 1 -type f | wc -l)" -gt 0 ]; then
    echo "[UI] Found prebuilt ui/dist."
    return 0
  fi
  if [ -d "$SCRIPT_DIR/ui" ] && command -v pnpm >/dev/null 2>&1; then
    echo "[UI] Building ui/dist via pnpm..."
    if [ "$DRY_RUN" -eq 0 ]; then
      (cd "$SCRIPT_DIR/ui" && pnpm install --frozen-lockfile && pnpm build)
    fi
  elif [ "$WITH_UI" = "on" ]; then
    echo "[ERROR] --with-ui requested, but pnpm was not found or ui/ is missing." >&2
    exit 1
  else
    echo "[UI] pnpm not found and ui/dist absent; embedding fallback placeholder UI."
  fi
}

prepare_models_dir() {
  if [ -n "$MODELS_DIR" ]; then
    echo "[Models] Configuring external model directory: $MODELS_DIR"
    if [ "$DRY_RUN" -eq 0 ]; then
      mkdir -p "$MODELS_DIR"/{diffusion_models,vae,text_encoders,latent_upscale_models,loras}
      mkdir -p "$HOME/.cache/h3-rs"
      local cache_models="$HOME/.cache/h3-rs/models"
      if [ -L "$cache_models" ]; then
        ln -sfn "$MODELS_DIR" "$cache_models"
        echo "[Models] Updated symlink $cache_models -> $MODELS_DIR"
      elif [ ! -e "$cache_models" ]; then
        ln -s "$MODELS_DIR" "$cache_models"
        echo "[Models] Created symlink $cache_models -> $MODELS_DIR"
      elif [ -d "$cache_models" ] && [ -z "$(ls -A "$cache_models")" ]; then
        rmdir "$cache_models"
        ln -s "$MODELS_DIR" "$cache_models"
        echo "[Models] Replaced empty dir with symlink $cache_models -> $MODELS_DIR"
      else
        echo "[WARN] $cache_models already exists and is non-empty; leaving untouched."
        echo "       Pass H3_MODELS_DIR=\"$MODELS_DIR\" at runtime or migrate files manually."
      fi
    fi
  else
    local avail_kb
    avail_kb="$(df -Pk "$HOME" 2>/dev/null | awk 'NR==2 {print $4}' || echo 0)"
    if [ "${avail_kb:-0}" -gt 0 ] && [ "$avail_kb" -lt 31457280 ]; then
      echo "[WARN] Free space under $HOME is < 30 GB ($((avail_kb / 1048576)) GB)."
      echo "       Keep models off / by passing --models-dir /path/to/big_disk/models or setting H3_MODELS_DIR."
    fi
  fi
}

CARGO_ARGS=()
if [ -n "$JOBS" ]; then
  CARGO_ARGS+=("-j" "$JOBS")
fi
if [ -n "$TARGET_DIR" ]; then
  export CARGO_TARGET_DIR="$TARGET_DIR"
fi

MISSING_TOOLS=0

if [ "$OS_NAME" = "Darwin" ]; then
  if [ "$ARCH_NAME" != "arm64" ]; then
    echo "[ERROR] macOS build currently requires Apple Silicon (arm64 + MLX); detected $ARCH_NAME." >&2
    exit 1
  fi
  BACKEND="apple-mlx"
  FEATURE_FLAGS=(--no-default-features --features "mlx,serve")
  BUILD_BINS=(--bin h3)
  export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
  export MLX_RS_METAL_PATH="${MLX_RS_METAL_PATH:-$SCRIPT_DIR/target/mlx-metal}"
  echo "[Detect] Apple Silicon -> backend=MLX, features='mlx,serve'"
else
  BACKEND="cuda"

  if ! command -v nvcc >/dev/null 2>&1; then
    for d in /usr/local/cuda/bin /usr/local/cuda-*/bin /opt/cuda/bin /opt/cuda-*/bin; do
      if [ -x "$d/nvcc" ]; then
        export PATH="$d:$PATH"
        cuda_lib="$(dirname "$d")/lib64"
        if [ -d "$cuda_lib" ]; then
          export LIBRARY_PATH="${cuda_lib}${LIBRARY_PATH:+:$LIBRARY_PATH}"
          export LD_LIBRARY_PATH="${cuda_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        break
      fi
    done
  fi
  if [ -z "${NVCC_PREPEND_FLAGS:-}" ] && command -v g++-11 >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
    gcc_maj="$(g++ -dumpversion | cut -d. -f1)"
    if [ "${gcc_maj:-0}" -ge 13 ]; then
      export NVCC_PREPEND_FLAGS="-ccbin $(command -v g++-11)"
    fi
  fi

  if command -v nvcc >/dev/null 2>&1; then
    NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n1)"
    NVCC_MAJ="${NVCC_VER%%.*}"
    NVCC_MIN="${NVCC_VER#*.}"
    if [ -n "$NVCC_MAJ" ] && [ -n "$NVCC_MIN" ]; then
      export CUDARC_CUDA_VERSION="${CUDARC_CUDA_VERSION:-$((NVCC_MAJ * 1000 + NVCC_MIN * 10))}"
    fi
    echo "[Detect] CUDA Toolkit : $NVCC_VER (CUDARC_CUDA_VERSION=${CUDARC_CUDA_VERSION:-unset})"
  else
    MISSING_TOOLS=1
    echo "[WARN] nvcc not found in PATH, /usr/local/cuda/bin, or /opt/cuda/bin."
  fi

  GPU_SUMMARY="override/headless"
  if [ -z "$COMPUTE_CAP" ]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      SMI_OUT="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null || true)"
      if [ -n "$SMI_OUT" ]; then
        GPU_SUMMARY="$(printf '%s\n' "$SMI_OUT" | sed '/^$/d' | paste -sd '; ' -)"
        CAPS_LIST="$(printf '%s\n' "$SMI_OUT" | awk -F',' '{gsub(/[ .]/, "", $2); print $2}' | sort -nu)"
        NUM_UNIQUE_CAPS="$(printf '%s\n' "$CAPS_LIST" | grep -c . || true)"
        if [ "$NUM_UNIQUE_CAPS" -gt 1 ]; then
          COMPUTE_CAP="$(printf '%s\n' "$CAPS_LIST" | head -n1)"
          echo "[WARN] Mixed GPU compute capabilities detected ($CAPS_LIST); using lowest '$COMPUTE_CAP' (override with --cap)."
        else
          COMPUTE_CAP="$(printf '%s\n' "$CAPS_LIST" | head -n1)"
        fi
      fi
    fi
  fi

  if [ -z "$COMPUTE_CAP" ]; then
    COMPUTE_CAP="80"
    echo "[WARN] No live GPU detected and --cap unset; defaulting to CUDA_COMPUTE_CAP=80 (PTX compatible with Ampere+)."
  fi
  COMPUTE_CAP="${COMPUTE_CAP//./}"
  if ! [[ "$COMPUTE_CAP" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] Invalid compute capability '$COMPUTE_CAP' (expected e.g. 61 or 86)." >&2
    exit 1
  fi
  export CUDA_COMPUTE_CAP="$COMPUTE_CAP"
  echo "[Detect] Target GPU   : $GPU_SUMMARY -> CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP"

  USE_FLASH=0
  if [ "$COMPUTE_CAP" -lt 80 ]; then
    if [ "$FLASH_ATTN" = "on" ]; then
      echo "[ERROR] --flash-attn on requires Ampere or newer (compute_cap >= 80); detected sm_${COMPUTE_CAP}." >&2
      exit 1
    fi
    USE_FLASH=0
  else
    if [ "$FLASH_ATTN" = "off" ]; then
      USE_FLASH=0
    else
      USE_FLASH=1
    fi
  fi

  if [ "$USE_FLASH" -eq 1 ]; then
    FEATURE_FLAGS=(--features "cuda,flash-attn,serve")
    echo "[Plan] Features       : cuda,flash-attn,serve (Ampere+ Tensor Core & FlashAttention-2 enabled)"
  else
    FEATURE_FLAGS=(--no-default-features --features "cuda,serve")
    if [ "$COMPUTE_CAP" -lt 80 ]; then
      echo "[Plan] Features       : cuda,serve (sm_${COMPUTE_CAP}: Pascal/Volta/Turing dp4a INT8 + F32 online-softmax path)"
    else
      echo "[Plan] Features       : cuda,serve (--flash-attn off)"
    fi
  fi
  BUILD_BINS=(--bin h3 --bin server_9411)
fi

maybe_build_ui
prepare_models_dir

if ! command -v cargo >/dev/null 2>&1; then
  MISSING_TOOLS=1
  echo "[WARN] cargo not found in PATH."
fi

PROFILE_FLAG=()
TARGET_SUBDIR="debug"
case "$PROFILE" in
  release) PROFILE_FLAG=(--release); TARGET_SUBDIR="release" ;;
  dist)    PROFILE_FLAG=(--profile dist); TARGET_SUBDIR="dist" ;;
  dev)     PROFILE_FLAG=(); TARGET_SUBDIR="debug" ;;
esac

if [ "$DRY_RUN" -eq 1 ]; then
  echo "[Dry-Run] Would execute:"
  echo "  CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP:-N/A} CUDARC_CUDA_VERSION=${CUDARC_CUDA_VERSION:-N/A}"
  if [ "$CHECK_ONLY" -eq 1 ]; then
    echo "  cargo check ${CARGO_ARGS[@]+${CARGO_ARGS[*]}} ${FEATURE_FLAGS[*]} --lib --bins --tests"
  else
    echo "  cargo build ${CARGO_ARGS[@]+${CARGO_ARGS[*]}} ${PROFILE_FLAG[@]+${PROFILE_FLAG[*]}} ${FEATURE_FLAGS[*]} ${BUILD_BINS[*]}"
    echo "  install -> $PREFIX/bin/{h3,server_9411}"
  fi
  exit 0
fi

if [ "$MISSING_TOOLS" -eq 1 ]; then
  echo "[ERROR] Missing required build tools (nvcc/cargo). Run inside a CUDA+Rust environment or build container." >&2
  exit 1
fi

if [ "$CHECK_ONLY" -eq 1 ]; then
  echo "[Build] Running cargo check..."
  cargo check ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"} "${FEATURE_FLAGS[@]}" --lib --bins --tests
  echo "[OK] cargo check succeeded for sm_${CUDA_COMPUTE_CAP:-mlx}."
  exit 0
fi

echo "[Build] Building binaries (${BUILD_BINS[*]})..."
cargo build ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"} ${PROFILE_FLAG[@]+"${PROFILE_FLAG[@]}"} "${FEATURE_FLAGS[@]}" "${BUILD_BINS[@]}"

if [ "$RUN_TESTS" -eq 1 ]; then
  echo "[Test] Running library tests..."
  cargo test ${CARGO_ARGS[@]+"${CARGO_ARGS[@]}"} ${PROFILE_FLAG[@]+"${PROFILE_FLAG[@]}"} "${FEATURE_FLAGS[@]}" --lib
fi

EFFECTIVE_TARGET_DIR="${CARGO_TARGET_DIR:-$SCRIPT_DIR/target}"
BIN_OUT="$EFFECTIVE_TARGET_DIR/$TARGET_SUBDIR"

mkdir -p "$PREFIX/bin"
install -m 755 "$BIN_OUT/h3" "$PREFIX/bin/h3"
echo "[Install] Installed $PREFIX/bin/h3"
if [ "$BACKEND" = "cuda" ] && [ -f "$BIN_OUT/server_9411" ]; then
  install -m 755 "$BIN_OUT/server_9411" "$PREFIX/bin/server_9411"
  echo "[Install] Installed $PREFIX/bin/server_9411"
fi
if [ "$BACKEND" = "apple-mlx" ] && [ -s "$MLX_RS_METAL_PATH/mlx.metallib" ]; then
  install -m 644 "$MLX_RS_METAL_PATH/mlx.metallib" "$PREFIX/bin/mlx.metallib"
  echo "[Install] Installed $PREFIX/bin/mlx.metallib"
fi

echo "============================================================"
echo "  Install Complete!"
echo "  Run CLI   : $PREFIX/bin/h3 --help"
if [ "$BACKEND" = "cuda" ]; then
  echo "  Run Server: $PREFIX/bin/server_9411 --help"
fi
echo "============================================================"
