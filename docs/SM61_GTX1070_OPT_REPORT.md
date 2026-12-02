# GTX 1070 (`sm_61`) v10 Optimization & Quality Verification Report

## Summary (Node 21 `e5v4x2artixs6`, GTX 1070 8GB, 94GB Quad-Channel RAM, CUDA 12.6)
- **Validated HyperFlow Model**: `minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors` (`15G`, 47 blocks, 6-step native schedule)
- **End-to-End Speedup (3s `768x448`, 73 frames, `steps=6`)**:
  - Original `v9` baseline (`Q2_K`, `dequant + cuBLAS`): `258.45 s/step` DiT + `300.5 s` VideoVAE + `10.0 s` AudioVAE
  - `int8_convrot` F32 golden (`k0-outer`, `H3_ATTN_GROUPS=1`, `/dev/shm` VAE): `145.93 s/step` (`875.6 s`), `139.2 s` VideoVAE, `0.8 s` AudioVAE
  - **`int8_dp4a` v10 (`H3_INT8=auto`, `--vram-blocks 6`, `H3_ATTN_GROUPS=1`)**: **`76.19 s/step` forward (`461.31 s` total = `76.89 s/step`)**, **`1.91x` over F32 golden, `3.39x` over `v9` baseline**, peak VRAM **`6034 MiB / 8192 MiB`** (`0` NaN, audio `clip_frac=0%`).
  - Attention (`online_softmax_update_f32` `k0-outer` + `sgemm_strided_batched_add_f32`): `118.11 s -> 41.03 s/step` (`4.23x` unit micro-bench).
  - Linear GEMMs (`cublasGemmEx CUDA_R_8I -> CUDA_R_32I` `__dp4a`): `96.4 s -> 27.8 s/step` (`5.16x` unit micro-bench `[2048,5376,14336]`).

## Precision & Regression Controls (`rc001` Audit Conditions A & B)
- **Condition A (`sm_80+` Zero-Regression Guard)**: `use_dp4a_gemm(cc)` in `src/kernels.rs` strictly limits `cublasGemmEx` INT8 to `cc 61..74`; `cc >= 75` (`cublasLtMatmul`) and `weights.rs` `cc >= 80` (`is_ampere`) paths are untouched (verified by diff; live `sm_86` E2E regression check tracked on RTX 3070 node before main merge).
- **Condition B (Kernel vs E2E Gate Definition)**: `cos >= 0.9999` (`0.999958..0.999971`, `rel_L2 <= 0.92%`) applies at the kernel level (`int8_dp4a_tests`). End-to-end 6-step dynamic W8A8 (`int8_dp4a`) vs unquantized F32 activations (`int8_convrot` golden) achieves `vs_F32_cos = 0.996892` (video), frame PSNR **`30.55–43.72 dB`** (`f01..f05`), verified sharp portrait/motion (`diff_rms = 11.48..19.21`), and clean audio (`peak=0.94998`).
- **Toggles**:
  - `H3_INT8=auto` (default on `cc 61..79` when `F32`, `K%4==0`, `N%4==0`), `H3_INT8=0` reverts to F32 `dequant_i8 + cuBLAS`, `H3_INT8=1` errors on incompatible shapes/dtypes.
  - `H3_MMQ=0` remains opt-in (`H3_MMQ=1` enables Pascal `__dp4a` GGUF with FP16 row-scale normalization against `65504` overflow; note `fl2va_pruned-Q2_K` is non-HyperFlow and requires `>= 20` steps rather than 6).

## v11 Update: Fused Register-Tiled Pascal `__dp4a` FlashAttention (`flash_attn_dp4a_d128`)
- **Microbenchmark (`[1, 8439, 42, 128]`, heavy K channel outliers)**:
  - F32 `online_softmax_update_f32`: `0.6004 s` (`2.61 TF`)
  - **`flash_attn_dp4a_d128` (`H3_ATTN_DP4A=auto` on `cc 61..74` when `d == 128`)**: **`0.1747 s`** (`~9.22 TF` peak kernel), **`3.44x` speedup**, `cos = 0.999875`, `rel = 0.0036`, zero global `S`/`P` DRAM traffic, `regs = 128`, `local = 0` bytes.
- **6-Step 3s `768x448` E2E DiT (`int8_convrot`, `--vram-blocks 6 --ram-blocks 41`, `H3_FUSED_ROT=0`)**:
  - **`276.57 s` total (`46.10 s/step`, `44.72–45.05 s` forward)** — **`1.67x` over v10 (`76.19 s/step`)**, **`3.17x` over F32 golden (`145.93 s/step`)**, **`5.61x` over `v9` (`258.45 s/step`)**, peak VRAM **`3704 MiB / 8192 MiB`** (leaving >4.2 GB free VRAM).
  - Frame PSNR vs F32 golden (`f01..f05`): `41.83 / 36.97 / 28.65 / 29.89 / 29.38 dB`, sharp facial portrait & smooth motion (`diff_rms = 11.56..19.18`), WAV `rms = 0.18878`, `peak = 0.94998`, `clip = 0.000%`.
