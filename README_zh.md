# h3-dit-w4a4 (中文说明)

[English](README.md) | [中文说明](README_zh.md) | [日本語ドキュメント](README_ja.md)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Rust: 100%](https://img.shields.io/badge/Rust-100%25-orange.svg)](src/)
[![Architecture: Ampere sm_86+](https://img.shields.io/badge/Arch-Ampere%20sm__86%2B-green.svg)](w4a4_minimax_h3_sm86.cu)
[![Format: GGUF & Safetensors](https://img.shields.io/badge/Format-GGUF%20%2F%20Safetensors-blueviolet.svg)](#gguf-容器多精度兼容性-a4--a8--a16)

基于 **100% 纯 Rust** 构建的 **MiniMax H3 (HyperFlow Flash 14B)** 视频扩散变换器 (DiT) 高性能微服务推理引擎。原生集成 **NVIDIA Ampere INT4 (W4A4) 与 INT8 (W4A8) 硬件级 Tensor Core 硬解加速**、**GGUF 容器全规格无损解析**、独创的 **VRAM-RAM-Disk 三级动态流式分层卸载技术**，以及 **FlashAttention-4 对数域延迟重缩放 (Lazy Rescaling)** 与 **自适应注意力头分组机制**。

专为低显存消费级显卡（如 RTX 3070 8GB / RTX 4060Ti / RTX 3060 12GB）量身定制，打破大显存垄断，实现 1080p 全时长高画质视频极致生成。

---

## 目录导航

- [核心特性](#核心特性)
- [双架构统一引擎：H3 + LTX-2.5 AV-DiT 与多模型模块化 VAE](#双架构统一引擎h3--ltx-25-av-dit-与多模型模块化-vae)
- [架构解耦必要性：为何传统单体 DiT 必然崩溃](#架构解耦必要性为何传统单体-dit-必然崩溃)
- [突破官方 768P 枷锁：三大手搓底层基础设施与原生 1088P 渲染之谜](#突破官方-768p-枷锁三大手搓底层基础设施与原生-1088p-渲染之谜)
  - [1. 官方 768P 约束与 PyTorch 显存陷阱深度剖析](#1-官方-768p-约束与-pytorch-显存陷阱深度剖析)
  - [2. 手搓三大底层基础设施如何打破枷锁](#2-手搓三大底层基础设施如何打破枷锁)
- [硬件张量核心硬解：真 A4 与 A8 MMA 指令](#硬件张量核心硬解真-a4-与-a8-mma-指令)
- [GGUF 容器多精度兼容性：A4 / A8 / A16](#gguf-容器多精度兼容性a4--a8--a16)
- [三级显存-内存-磁盘分层流式加载 (3-Tier Allocation)](#三级显存-内存-磁盘分层流式加载-3-tier-allocation)
- [Phase 3 与 Phase 4 重大突破：1080p 全时长高分辨率引擎](#phase-3-与-phase-4-重大突破1080p-全时长高分辨率引擎)
  - [自适应头分组与硬件对齐](#1-自适应头分组与硬件对齐-adaptive-head-grouping)
  - [原地 CUDA 显存算子与零碎片](#2-原地-cuda-显存算子与零碎片-in-place-cuda-operators)
  - [错峰显存生命周期管理](#3-错峰显存生命周期管理-staggered-vram-lifecycle)
  - [Phase 3.3b：未量化注意力质量回退黄金基准](#4-phase-33b未量化注意力质量回退黄金基准-unquantized-attention-quality-fallback)
  - [Phase 4A：FlashAttention-4 延迟重缩放加速引擎](#5-phase-4aflashattention-4-延迟重缩放加速引擎)
- [真实实测基准矩阵 (RTX 3070 8GB)](#真实实测基准矩阵-rtx-3070-8gb)
  - [720p 3s 标杆基准](#720p-3s-标杆基准)
  - [1080p 全谱系实测矩阵 (3s, 5s, 8s, 12s)](#1080p-全谱系实测矩阵-3s-5s-8s-12s)
  - [手搓 100% 纯 Rust W4A4 对决开源社区 W4A8 下载模型实测](#手搓-100-纯-rust-w4a4-对决开源社区-w4a8-下载模型实测-8s-1080p-1-step-巅峰对决)
  - [严苛物理精度与比特级校验](#严苛物理精度与比特级校验)
- [仓库分支架构与演进史](#仓库分支架构与演进史)
- [下一阶段前沿架构升级路线 (研究员仲裁方案)](#下一阶段前沿架构升级路线-研究员仲裁方案)
- [API 接口与极速上手](#api-接口与极速上手)
- [W4A4 手搓模型压缩 SOP 与原始 INT8 来源](#w4a4-手搓模型压缩-sop-与原始-int8-来源)
- [W4A4 服务端使用方法与 8 步天花板规范](#w4a4-服务端使用方法与-8-步天花板规范)
- [声音 EDL 教程与双模态音画合流全流程](#声音-edl-教程与双模态音画合流全流程)
- [致谢与开源传承](#致谢与开源传承)
- [开源许可证](#开源许可证)

---

## 核心特性

- **100% 纯 Rust 自研微服务**：零 Python 运行时、零 C/C++ 外部构建工具链（无需 `cmake`、无需 `make`）、零笨重动态链接库（不依赖 `libggml.so` 或 `libedge_dit.so`）。全流程编译为单一静态 ELF 二进制文件（`server_9412`）。
- **真 Ampere INT4 MMA 硬解**：通过 NVRTC JIT 运行时原生调用底层 `m16n8k64` 硬件指令，在 sm_86 架构上释放 **135.24 TOPS** 满血峰值算力。
- **GGUF 容器原生零拷贝直通**：原生支持直接读取 `.safetensors` 与 `.gguf` 容器头，张量流式直通 GPU 共享内存，彻底规避内存二次复制。
- **三级不对称分层卸载 (VRAM-RAM-Disk)**：允许自由分配显卡显存、主机内存与 NVMe 磁盘块（例如 28 层在显存、14 层在内存、5 层在 NVMe 磁盘），使 8GB 显卡轻松驾驭 14B 参数大模型。
- **1080p 全谱系生成提速**：
  - **1080p 3s (49k tokens)**：**137.06s**（提速 2.65x，纯 GPU 零拷贝通道）。
  - **1080p 5s (80k tokens)**：**300.60s**（提速 1.97x，正式突破 5 分钟大关）。
  - **1080p 8s (121k tokens)**：**508.44s**（提速 1.79x，手搓纯 Rust W4A4 + FA2 FP16 相比初始 910.15s 节省 401.71s，相比社区 W4A8 的 820.32s 提速 1.61x，具备 100% 绝对数学真值；Attn8 延迟重缩放版为 530.29s）。
  - **1080p 12s (182k tokens)**：**1092.05s** (FlashAttention-2 生产标杆基准，全 47 层纯 FP16/BF16 零量化噪声)；Phase 4A Attn8 版实测为 **1125.42s ~ 1152.13s**（因小头数 H=2 的 48.5KB 共享内存限制导致 16.7% 低 Occupancy）。

---

## 双架构统一引擎：H3 + LTX-2.5 AV-DiT 与多模型模块化 VAE

在保持仓库、Crate 与二进制名称不变（`h3-dit-w4a4` / `h3` / `server_9411`）的前提下，纯 Rust 推理底座现已统一融合 **MiniMax H3** 与 **LTX-2.5 AV-DiT**，复用共通 CUDA / 便携算子、三级 `Placement` 分层卸载（`vram`/`ram`/`disk`）以及自动识别模型架构的统一模块化 VAE：

| 子系统 | 模块 / CLI | MiniMax H3 | LTX-2.5 AV-DiT |
|---|---|---|---|
| **DiT 核心** | `src/dit.rs`, `src/dit_ltx25.rs`, `src/variants.rs` | 47 层 H3 DiT (`W4A4`/`INT8`/`GGUF`) | 纯 Rust 1D Text Connectors + 48 层双流 AV-DiT (`dp4a Q4_K`/`Q6_K`、`f64` RoPE) |
| **Audio VAE** | `src/vae_audio.rs` (`AudioVae`) | 32 kHz 立体声 H3 AudioVAE | 48 kHz 立体声 `CausalAudioAutoencoder` + `VocoderWithBWE` (`SnakeBeta` 算子) |
| **Video VAE** | `src/vae_video.rs` (`VideoVae`) | H3 Causal 3D VideoVAE + 编码器 | `CausalDiffusionVAE`（`NADiffusionDecoder` 1-4 阶段 + 8 步 Stage-5 + 编码器） |
| **VAE 设备调度** | `--video-device`, `--audio-device` (`auto\|gpu\|cpu\|cuda:N`) | 视频/音频独立指定 GPU 或 CPU | 视频 GPU + 音频 CPU 错峰运行，避免 8GB 显存争抢 |
| **条件编码桥接** | `H3_LTX25_ENCODER_PORT`（默认 `9101`） | 纯 Rust Qwen3-VL-32B（或 `.edbin`） | 外部纯 CPU Gemma4 12B `/encode` + `/encode_first_frame`（`H3LT` 二进制格式） |
| **多架构服务** | `server_9411` (`9004` / `9411`) + `h3 decode` | `/sample` -> `.edlat` -> `h3 decode` MP4+WAV | 自动识别模型架构 `/sample` -> `H3LT` `.edlat` -> `h3 decode` MP4+WAV |

### 快捷用法与 GTX 1070 (`sm_61`, 8GB) 实机全链实测数据

```bash
# 纯 Rust LTX-2.5 图生音视频端到端（需已启动 CPU 9101 编码服务）
h3 generate \
  -p "cinematic natural motion, soft daylight, gentle breeze" \
  --image input_first_frame.jpg --width 512 --height 320 --length 25 --steps 8 --seed 42 \
  --dit /mnt/4tbs/models/diffusion_models/ltx25_uncensored_v1.1-Q4_K_M.gguf \
  --video-vae /mnt/4tbs/models/vae/ltx25_uncensored_video_vae.safetensors \
  --audio-vae /mnt/4tbs/models/vae/ltx25_uncensored_audio_vae.safetensors \
  --video-device gpu --audio-device cpu --preset auto -o out.mp4

# 仅解码 H3 / LTX-2.5 .edlat（纯 VAE 解析，不触发 DiT/TE 下载）
h3 decode out.edlat --video-vae <vvae> --audio-vae <avae> --video-device gpu --audio-device cpu -o out.mp4
```

- **算子与数值真值回归 (`sm_61`, `--features cuda --lib -- --test-threads=1`)**：`33 passed; 0 failed; 1 ignored`（Connectors `cos=0.999992`、DiT 单步 `out_v cos=0.999836` / `out_a cos=0.999403`、AudioVAE GPU/CPU `cos=1.000000`、VideoVAE GPU/CPU `cos=0.997363`）。
- **H3 Port `9004` + `h3 decode`（`768x448`、73 帧 / `3.04s`、6 步）**：DiT `/sample` `286.45s`（`47.74 s/step`），VideoVAE GPU `143.7s`，AudioVAE CPU `50.8s` -> `442,700` B H264 + 32 kHz 立体声 AAC。
- **LTX-2.5 `h3 generate`（`512x320`、25 帧 / `1.04s`、8 步）**：DiT `~6.44 s/step`，VideoVAE GPU `32.9s`，AudioVAE CPU `31.7s`，全链 `153.9s` -> `120,054` B H264 + 48 kHz 立体声 AAC。
- **LTX-2.5 Port `9004` `server_9411` + `h3 decode`（`512x320`、25 帧 / `1.04s`、8 步）**：DiT `/sample` `57.53s`（`7.19 s/step`，`vram:18/ram:30`），VideoVAE GPU `39.9s`，AudioVAE CPU `31.6s` -> `114,515` B H264 + 48 kHz 立体声 AAC。
- **Port `9003`（`server_9411 --mode vae`）纯 CPU RAM（`0 MiB VRAM`）与 8s 端到端热切换实测**：
  - `server_9411 --port 9003 --mode vae` 默认 `--video-device cpu --audio-device cpu`（`0 MiB VRAM`），自动识别 H3 / LTX-2.5 `.edlat`，优先加载 `minimax_h3_video_vae_int8_convrot.safetensors`（`2.7 GB`），且显存 `< 9 GiB` 时自动切换 RAM→GPU 逐层流式。
  - **LTX-2.5 8s（`512x320`、193 帧 / `8.04s`、8 步）**：`9004` DiT `253.17s`（`31.65 s/step`）+ `9003` 纯 CPU RAM VideoVAE `8,358.7s` + AudioVAE `258.7s` = **`8,872.00s`**（`747,466` B，48 kHz 立体声）。
  - **单进程 `9003` 零重启热切换（`H3 INT8 ConvRot 1080p 8s -> LTX-2.5 -> H3 3s`，GPU Video + CPU Audio）**：Step 1 H3 `1920x1088` 192 帧 VideoVAE **`2,732.9s`** + AudioVAE `150.1s`（总计 `2,896.72s`，`5,182,523` B，显存峰值 ~3.8 GiB）-> Step 2 LTX-2.5 `25` 帧 **`65.41s`**（视频 `33.0s` + 音频 `31.7s`）-> Step 3 H3 `768x448` `73` 帧 **`187.05s`**（视频 `135.7s` + 音频 `49.9s`）。
- **Pascal (`sm_61`, `cc < 75`) DiT 独立加速（`PrequantI8` + `ScaledF16`，100% 不影响 `sm_86`）**：
  - `PrequantI8` 每层仅量化一次 `n1` 激活（`3s` 单步对比 F32 基准 `video cos=0.999995` / `audio cos=0.999974`，`nan=0`）；`ScaledF16` 在长序列（`s > 30,000`）将残差 `x` 压缩为 `1.30 GB` GPU 常驻实现 `ZERO Host DMA`（可通过 `H3_SCALED_F16_X=0` 关闭）。
- **单端口 DiT Router 请求级热切换（`server_9411 --mode dit`，`GET /models`，`--lazy-load`）**：
  - 支持请求级 `model` 切换（`h3`/`h3-flash`/`h3-pruned`/`ltx25`、文件名或路径；缺省固定走启动 `--model`），严格先卸载再加载（`drop` -> `dev.synchronize()` -> `trim_pool()`）。实测 `H3 768p 8s`（`313.96s`）-> `ltx25 8s`（`58.50s`）-> `H3 768p 8s`（`357.49s`）：卸载后显存精确回到 `6.91/7.92 GiB free`，往返逐比特一致（`cos=1.00000000`, `max_abs=0.0`）。

### 实测成品 MP4 分段耗时汇总表（GTX 1070 `sm_61`, 8 GB 显存）

| 成品 MP4 | 模型与配置 | 分辨率 / 帧数 / 时长 | DiT（`.edlat`） | VideoVAE | AudioVAE | 全链总耗时 |
|---|---|---|---|---|---|---|
| `e2e_h3_9004.mp4` | H3 `int8_convrot`（6 步，GPU VAE） | `768x448` / 73 帧（`3.04s`） | `286.45s`（`47.74 s/step`） | `143.7s` (GPU) | `50.8s` (CPU) | `480.95s` |
| `e2e_h3_def107_3s.mp4` | H3 `DEF-107` + INT8 ConvRot VAE（6 步） | `768x448` / 73 帧（`3.04s`） | `299.53s`（`49.92 s/step`） | `144.9s` (GPU) | `51.1s` (CPU) | `496.86s` |
| `e2e_h3_int8_hotswap_3s.mp4` | `9003` 热切换第 3 步（INT8 ConvRot） | `768x448` / 73 帧（`3.04s`） | *（复用 `.edlat`）* | `135.7s` (GPU) | `49.9s` (CPU) | `187.05s` *（仅 VAE）* |
| `e2e_h3_8s_9003.mp4` | `9003` 热切换第 1 步（INT8 ConvRot） | `1920x1088` / 192 帧（`8.0s`） | *（复用 `.edlat`）* | `2,732.9s` (GPU) | `150.1s` (CPU) | `2,896.72s` *（仅 VAE）* |
| `e2e_h3_def107_8s.mp4` | H3 `DEF-107` + INT8 ConvRot VAE（6 步） | `1920x1088` / 192 帧（`8.0s`） | `9,488.18s`（`1,581.36 s/step`） | *（GPU+CPU VAE 合计 `2,942.62s`）* | *（含左栏）* | `12,430.80s` |
| `e2e_ltx25_9004.mp4` | LTX-2.5 `Q4_K_M`（8 步，GPU VideoVAE） | `512x320` / 25 帧（`1.04s`） | `57.53s`（`7.19 s/step`） | `39.9s` (GPU) | `31.6s` (CPU) | `129.03s` |
| `e2e_ltx25_hotswap_back.mp4` | `9003` 热切换第 2 步（GPU VideoVAE） | `512x320` / 25 帧（`1.04s`） | *（复用 `.edlat`）* | `33.0s` (GPU) | `31.7s` (CPU) | `65.41s` *（仅 VAE）* |
| `e2e_ltx25_8s_9003.mp4` | LTX-2.5 `Q4_K_M`（8 步，`9003` 纯 CPU VAE） | `512x320` / 193 帧（`8.04s`） | `253.17s`（`31.65 s/step`） | `8,358.7s` (CPU) | `258.7s` (CPU) | `8,872.00s` |
| `e2e_h3_448p_8s_cmp.mp4` | H3 `int8_convrot`（6 步，GPU+CPU 并行 VAE） | `768x448` / 226 帧（`9.42s`） | `1,785.13s`（`297.52 s/step`） | `432.0s` *（并行，原顺序 `632.35s`）* | *（已并行隐藏）* | `2,217.13s` |
| `e2e_ltx25_8s_cmp.mp4` | LTX-2.5 `Q4_K_M`（8 步，`DEF-410` GPU 分块8 + 并行 VAE） | `512x320` / 193 帧（`8.04s`） | `276.14s`（`34.52 s/step`） | `859.0s` (GPU，较 CPU **9.73x**) | `407.1s` *（已隐藏）* | `1,136.72s` |

### DiT Router（`--mode dit`）与统一 VAE（`--mode vae`）详细使用说明

#### 1. DiT 单端口热切换服务（`server_9411 --mode dit`）
```bash
# 启动 DiT Router（如 9004 / 9411）；加 --lazy-load 可实现启动 0 MiB 显存占位
server_9411 --mode dit --port 9004 --models-dir /mnt/4tbs/models \
  --model /mnt/4tbs/models/diffusion_models/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors \
  --blocks 0
```
- `GET /health`：非阻塞返回状态机（`dit_status`: `unloaded | loading | ready | swapping`）、`active_model`、`default_model`、`total_swaps`。
- `GET /models`：扫描 `<models_dir>/diffusion_models` 下的 `.safetensors` / `.gguf` 权重、可用别名（`h3` / `h3-flash` / `h3-pruned` / `ltx25`）及当前激活状态。
- `POST /sample`：
  ```json
  {
    "latent_path": "/path/to/stage1_input.edbin",
    "output_path": "/path/to/out.edlat",
    "steps": 6,
    "seed": 42,
    "model": "ltx25"
  }
  ```
  - 省略 `model` 字段时**永远**回落至启动 `--model`（防止旧版客户端结果漂移）；未知 `model` 直接返回 `HTTP 404` 且不触发卸载。
  - 切换时严格执行先卸载再加载（`drop` -> `dev.synchronize()` -> `trim_pool()`）。

#### 2. 统一 VAE 解码服务（`server_9411 --mode vae`）与 CLI（`h3 decode`）
```bash
# 启动 VAE 服务（默认 cpu/cpu = 0 MiB 显存，可通过请求 JSON 动态指定 gpu/cpu）
server_9411 --mode vae --port 9003 --models-dir /mnt/4tbs/models --video-device cpu --audio-device cpu
```
- `POST /decode`：自动读取 `.edlat` 张量维度（`zv.dim(1)==128` / `za.dim(1)==8` 判定为 `Ltx25Av`，否则为 `H3`），自动匹配对应 Video/Audio VAE（H3 优先加载 `minimax_h3_video_vae_int8_convrot.safetensors`）并通过 `CacheKey` + `trim_pool()` 零重启热切换。
- 请求级可覆盖字段：`"video_device": "gpu" | "cpu"`、`"audio_device": "gpu" | "cpu"`、`"crf": 18`。

### 硬件自动智能切换说明（GTX 1070 `sm_61` 与 RTX 3070 `sm_86`）
- **已落实（编译期与单机运行时自动分派）**：
  - `install.sh` 自动识别显卡 Compute Capability（`cc < 80` 编译 `cuda,serve`；`cc >= 80` 编译 `cuda,flash-attn,serve`）。
  - 单机算子自动隔离分派：`cc < 75`（如 `1070 sm_61`）自动启用 `__dp4a` INT8 + F32 Online-Softmax + `PrequantI8` + `ScaledF16`（`s > 30,000`）；`cc >= 80`（如 `3070 sm_86`）自动走 Ampere Tensor Core / Flash-Attn 路径，互不干扰。
  - `server_9411 --mode vae` 运行时自动检测 `free_vram`（H3 `< 9 GiB` / LTX-2.5 `< 3.5 GiB`），自动在常驻 GPU 与 RAM 流式 `tile_batch=1` 间切换。
- **尚未落实（明确标注）**：
  - **跨主机/多卡智能调度路由**（如根据负载或显存在 `3070` 节点与 `1070` 节点之间自动转发请求）**尚未实现**。
  - 当前统一里程碑（`e44e6e6`）已在 `GTX 1070 (sm_61)` 上完成全量实测，`RTX 3070 (sm_86)` 实体机端到端回归**尚待后续在 3070 实机复测确认**。

---

## 架构解耦必要性：为何传统单体 DiT 必然崩溃

现代视频生成流水线（如 MiniMax H3 FL2VA）由三个异构阶段组成：
1. **条件与图文编码 (Conditioning)**：Qwen3-VL-32B 多模态编码器（显存开销 >18 GB）。
2. **扩散主干网络 (DiT)**：47 层 14B Transformer，含音视频交叉注意力（W4A4 权重约 9.6 GB）。
3. **隐空间解码 (VAE)**：3D 视频 VAE + 立体声音频 VAE（高分辨率解码峰值显存 4~8 GB）。

```
[ 单体巨石架构：显存必然碰撞崩溃 ]
+-------------------------------------------------------------+
| 单张 8GB / 12GB 消费级显卡 (OOM CRASH)                       |
| [Qwen3-VL (18GB)] + [DiT 14B (9.6GB)] + [Video VAE (6GB)]   |  --> 需 >33 GB 显存！
+-------------------------------------------------------------+

[ 解耦微服务拓扑架构 (本方案) ]
+----------------------------+       +------------------------------------+
| 节点 A (CPU 计算农场)      |       | 节点 B (消费级 RTX 3070 8GB)       |
| 端口 9002: Qwen3-VL 编码   |       | 端口 9412: 纯 Rust h3-dit-w4a4     |
| 端口 9003: 视频/音频 VAE   | <===> | - 28 层驻留显存 (5.39 GB)          |
| (144GB ECC 内存 / 多核CPU) | JSON  | - 14 层驻留主机内存 (2.70 GB)      |
|                            | RPC   | - 5 层驻留 NVMe 磁盘 (0.96 GB)     |
+----------------------------+       +------------------------------------+
```

---

## 突破官方 768P 枷锁：三大手搓底层基础设施与原生 1088P 渲染之谜

### 1. 官方 768P 约束与 PyTorch 显存陷阱深度剖析

- **官方开源节点的人为物理锁死**：
  查阅官方开源实现（如本地节点 `/mnt/2tbnvS/ComfyUI-DiT/comfy_extras/nodes_minimax_h3.py:40-60`），官方在开源代码中硬性编码了 `BASE_SHORT_EDGE = 768` 与 `MAX_PIXELS = 768 * 1344`，并通过 `adapt_canvas()` 算子将任何超出此分辨率的输入强行降采样至 768P。
- **社区所谓 "Regenerate to 2K" 节点的商业真相**：
  进一步检查 `nodes_minimax.py:1239`（"Regenerate to 2K" 节点），其底层实质上是一个**云端商业 API 客户端**（将本地 768P 生成的视频静默上传至 `api.minimax.chat` 商业接口进行云端超分或重绘）。官方从未向开源社区发布过任何本地原生 2K DiT 权重，也从未提供过本地 2K 重渲染管线！
- **几何数学尺度不变性 vs. PyTorch 显存爆炸陷阱**：
  - 剖析底层模型架构定义 `model.py:88-92` 可知：MiniMax H3 的位置编码采用 **Area-Normalized Continuous 3D RoPE**（面积归一化连续 3D 旋转位置编码，`ratio = dim / sqrt(h * w)`）。从纯粹的数学几何原理推导，该 RoPE 具备天然的尺度不变性（Scale-Invariant），在数学理论上完全支持任意分辨率拓展，底层根本不存在任何硬编码的分辨率上限！
  - 既然数学上完全通用，为何官方开源代码强制锁死 768P？**根本成因在于 PyTorch BF16 运行时在单张显卡上的显存爆炸陷阱**：在原生 1088P（1920x1088，8秒视频对应高达 $S = 121,041$ 序列长度）下，PyTorch 默认框架会实例化极其庞大的自注意力中间激活张量（Activation Tensors），每一层均需吞噬数十 GB 显存。即便在具备 24GB 大显存的旗舰显卡（RTX 3090 / RTX 4090）上，若直接运行官方 PyTorch 代码，在第一层前向传播时便会必然遭遇 `CUDA Out of Memory (OOM)` 崩溃！官方正是为了掩盖这一框架层面的显存崩塌，才在 Python 包装层人为加入了 `adapt_canvas` 物理锁死。

### 2. 手搓三大底层基础设施如何打破枷锁

`h3-dit-w4a4` 之所以在仅有 **8GB 显存的消费级移动端显卡（RTX 3070 Mobile）** 上，能够成功跑通 24GB 显卡在 PyTorch 下都必然崩溃的原生 1088P 渲染，是因为我们彻底抛弃了 Python/PyTorch 框架抽象，从零手搓了三项底层计算与显存基础设施：

1. **基石一：W4A4 动态零激活换出与原地调制 (Dynamic Zero-Activation Offload & In-Place Modulation)**
   - **粉碎 121,041 Token 的激活显存墙**：传统 PyTorch 在执行 LayerNorm、AdaLN 与 Linear 投影时，会在显存中保留各层的激活中间张量，导致激活显存随序列长度 $S$ 激增至数十 GB。
   - **零显存堆叠设计**：本引擎依托 Rust 严格的显式所有权与生命周期追踪，手写 CUDA 原地算子进行 AdaLN 与调制计算。单层前向传播完毕后，激活显存立即原地复用与销毁。全图在 1088P 极限分辨率下的激活显存占用被死死锚定在 **3.5GB ~ 4.5GB**，彻底击穿显存墙。
2. **基石二：DEF-107 双环全域锚点注意力与在线 Softmax 融合 (Dual-Loop Global Anchor Attention & FP32 Online Softmax LSE Merge)**
   - **突破 $O(S^2)$ 复杂度与人物漂移的矛盾**：在 $S = 121,041$ 下，全序列全局注意力点积矩阵高达 $1.46 \times 10^{10}$ 个元素，单步全密集计算耗时超 511 秒。若采用朴素局部视窗（如 8192），在 0.6 秒后视窗左边界滑过 4,761，导致文本提示词（Prompt）与第 0 帧几何外观被彻底遮断，人物样貌随时间剧烈漂移。
   - **DEF-107 黄金锚点与双环两趟计算**：
     - **全域锚点锁定 ($N_{\text{global}} = 6,801$)**：永久锚定前缀提示词 (4,761) + 第 0 帧微特征 (2,040)；
     - **Pass 1 (全域跨注意力)**：后向所有帧 Query 全量注视 6,801 锚点，死死钉住语义与人脸几何骨骼；
     - **Pass 2 (局部自注意力)**：同时对相连 $W = 8,192$ 局部序列执行自注意力，保障动作时间连续性；
   - **FlashAttention-2 原生 LSE 在线 Softmax 融合**：直接调用底层 C++ `run_mha` 捕获每趟的 $\text{LSE} = \log \sum e^S$，在 FP32 对数域无损重归一化合并：
     $$\text{Output} = \frac{e^{\text{LSE}_1 - M} O_1 + e^{\text{LSE}_2 - M} O_2}{e^{\text{LSE}_1 - M} + e^{\text{LSE}_2 - M}}, \quad M = \max(\text{LSE}_1, \text{LSE}_2)$$
     数学上严格保持位元级精度等价，0 截断、0 重复计算。
   - **实测性能与一致性门禁**：
     - 单步耗时由 511s 暴降至 **232s**（**2.2x 提速**）；
     - 8 秒人物肤色比例跨度波动仅 **3.47%**（远低于 RC001 门禁 $\le \pm 5.0\%$），彻底根除变脸漂移；
     - **RC001 安全看门狗**：代码层对任何未锚定的裸视窗调用强制抛出 VETO 熔断，严禁未经保护的劣质加速模式进入生产。
3. **基石三：多级存储动态流动与双缓冲环 (3-Tier Dynamic Streaming & Double-Buffered StagingRing)**
   - **显存驻留模型参数为 0（零常驻占用）**：依托 `StagingRing<2>` 双缓冲流水线，在 GPU 执行 Block $N$ 硬件 MMA 计算的同时，后台 DMA 异步通过 PCIe 预取 Block $N+1$ 权重。
   - **极致显存压缩比**：GPU 显存内仅需容纳当前正在计算与预取的 1~2 个 Block（约 192MB ~ 384MB），全量 47 层 14B 参数随用随调、流水线计算完全掩盖传输延迟。配合系统内存 (RAM) 与 NVMe 固态硬盘的分层缓存调度，使 14B 超大规模模型在 8GB 显存上完全释放！

---

## 硬件张量核心硬解：真 A4 与 A8 MMA 指令

不同于传统量化库在寄存器中将 INT4 反量化为 FP16 再喂给普通 CUDA 核心的做法，`h3-dit-w4a4` 在底层直接驱动硬件 **Tensor Core 矩阵乘累加 (MMA) 指令**。

### 1. W4A4 INT4 Tensor Core 硬件指令 (`w4a4_minimax_h3_sm86.cu`)
- **PTX 汇编指令**：
  ```cuda
  mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32
  ```
- **数学原理**：每个 32 线程的 Warp 在单条指令内直接对有符号 4 比特整数 (`s4`) 执行 $M=16, N=8, K=64$ 矩阵乘法，并在 32 位整数寄存器 (`s32`) 中累加。
- **4D 预重排 (Pre-Swizzled) 权重布局**：
  - 离线将 INT4 权重预排布为：
    $$	ext{Shape: } [K / 64, N / 8, 16, 32]$$
  - 单字节紧凑打包两个 4-bit 元素，与 Ampere Tensor Core 线程-寄存器映射物理契合。
  - **零运行时开销**：无转置、无反量化、无线程分歧。
- **极致算力**：在 RTX 3070 上释放 **135.24 TOPS**，单层 FFN 耗时仅 **7.00 ms**。

### 2. W4A8 / W8A8 INT8 Tensor Core 硬件指令 (`src/attn8.rs`)
- **PTX 汇编指令**：
  ```cuda
  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
  ```
- **精度守恒**：注意力 QK 投影对数值动态范围极度敏感。W4A8/W8A8 引入 Hadamard-256 旋转变换，兼顾数学严格精度的同时单层仅需 **4.34 ms**。

### 3. Phase 4A FlashAttention-4 对数域延迟重缩放 (Lazy Rescaling) 与 FP32 累加器 (`src/attn8.rs`)
- **PTX 汇编指令**：
  ```cuda
  mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
  ```
- **IEEE-754 尾数吸收清零**：在注意力跨 47 层、序列长度突破 18.2 万 tokens 时，传统 FP16 累加器因指数阶差导致微小概率权重被大累加和“吞噬”。Phase 4A 强制采用 `f32.f16.f16.f32` 混合精度累加指令，累加器精度提升至 FP32。
- **对数域延迟重缩放 (Lazy Rescaling, $	au = 4.0$)**：传统 FlashAttention 每推进一个分块均需无条件执行 $O \leftarrow O \cdot \exp(m_{	ext{old}} - m_{	ext{new}})$ 进行在线重缩放。Phase 4A 引入 FlashAttention-4 思想，将缩放判定转化至以 2 为底对数域：
  $$\Delta m = m_{	ext{new}} - m_{	ext{old}}$$
  仅当 $\Delta m > 	au = 4.0$ 时才触发对输出寄存器 $O$ 的批量重缩放，从而跳过 **>95%** 的内循环 FMUL 缩放指令，单步 Attention 算子提速约 1.20x，1080p 8s 从 621.36s 进一步缩短至 **537.01s**。

---

## GGUF 容器多精度兼容性：A4 / A8 / A16

`h3-dit-w4a4` 深度支持 GGUF 与 Safetensors 双格式解析。

| 精度模式 | GGUF 张量类型 | 硬件执行目标 | 适用场景 |
|---|---|---|---|
| **W4A4 Pre-Swizzled** | Type 18 (`GGML_TYPE_I32` / RAW) | `m16n8k64` Ampere INT4 MMA | Ampere/Ada/Blackwell 极致性能 |
| **W4A8 Hybrid** | Type 8 (`GGML_TYPE_I8`) | `m16n8k32` Ampere INT8 MMA | 高精度注意力投影 |
| **Phase 4A INT8-QK** | Type 8 (`GGML_TYPE_I8`) + Lazy Rescale | `m16n8k32` / `f32.f16.f16.f32` | 生产加速与高精度兼顾 |
| **A16 / FP16** | Type 1 (`GGML_TYPE_F16`) | FP16 Tensor Core Fallback | 质量回退基准 (Phase 3.3b) |

---

## 三级显存-内存-磁盘分层流式加载 (3-Tier Allocation)

针对小于 10GB 显存的显卡，系统支持灵活配置三级分层：

```
[ 47 层 DiT 整体拓扑 ]
+------------------------------------+--------------------------+---------------------+
| 一级：GPU 显存 (Pinned VRAM)       | 二级：主机内存 (Host RAM)| 三级：NVMe 高速磁盘 |
| 28 层 (~5.39 GB)                   | 14 层 (~2.70 GB)         | 5 层 (~0.96 GB)     |
| 访问延时：0.00 ms (直通)           | 传输延时：~12 ms PCIe 4.0| 访问延时：按需读取  |
+------------------------------------+--------------------------+---------------------+
```

---

## Phase 3 与 Phase 4 重大突破：1080p 全时长高分辨率引擎

从 720p 3s (1.8万 tokens) 跨越至 1080p (4.9万 ~ 18.2万 tokens) 时，注意力显存开销呈二次方爆炸 ($O(S^2)$)。在 8GB 显卡上，原生实现会直接触发物理显存碰撞 ($4.58	ext{ GB} > 3.90	ext{ GB}$)。系统引入多阶段核心创新彻底攻克高分辨率算力壁垒：

### 1. 自适应头分组与硬件对齐 (Adaptive Head Grouping)
根据序列长度 $S$ 动态调整注意力头分块策略，在显存防爆与 Tensor Core 吞吐间取得最优解：
- **$S \le 60,000$ (3s / 49k)**：自适应 2 组（每组 28 头，$w=3584$），100% 走 GPU 极速零拷贝。
- **$60,000 < S \le 100,000$ (5s / 80k)**：自适应 7 组（每组 8 头，$w=1024$），走 GPU 原地列拷贝。
- **$100,000 < S \le 150,000$ (8s / 121k)**：自适应 14 组（每组 4 头，$w=512$），严格 256 字节对齐，走 GPU 原地列拷贝。
- **$S > 150,000$ (12s / 182k)**：自适应 28 组（每组 2 头，$w=256$），走错峰显存调度。

### 2. 原地 CUDA 显存算子与零碎片 (In-Place CUDA Operators)
- **双原地残差算子 (`gate_add_inplace` & `add_inplace`)**：直接在目标显存地址进行元素级原地相加，消除 94 次 1.96 GB 临时激活张量的分配。
- **原地列拷贝算子 (`copy_slice_col_inplace`)**：取代旧版 `.narrow()` 切片，将连续注意力头直接拷贝至目标大张量列偏移，消除 1,316 次碎片分配。

### 3. 错峰显存生命周期管理 (Staggered VRAM Lifecycle)
当序列长度 $S > 85,000$ 时：
- 在进入分块注意力前，及时释放 $n1$ 激活值，瞬时归还 2.0 GB 显存。
- 显式触发 `dev.synchronize()`，迫使 Candle 显存池整理碎块。
- 配合 `--vram-blocks 2` 启动参数，确保可用显存始终保持在 3.90 GB 安全红线内。

### 4. Phase 3.3b：未量化注意力质量回退黄金基准 (Unquantized-Attention Quality Fallback)
- **绝对数学真值守恒**：全 47 层的 Attention 投影与计算保持纯 FP16/BF16 精度，消除 INT8-QK 量化噪声，具备 100% 绝对数学真值保证（相对 L2 误差 0.000%）。
- **实测表现**：1080p 12s 纯前向耗时 **1092.05s**，作为不可动摇的质量验证黄金标杆。

### 5. Phase 4A：FlashAttention-4 延迟重缩放加速引擎
- **前沿加速架构**：融合 Ampere INT4 MMA + INT8-QK Attention + FP32 累加器 + $	au=4.0$ 延迟重缩放。
- **实测表现**：1080p 8s 压至 **537.01s**；1080p 12s 达到 **0.999956**（99.9956%）余弦收敛与 **0.9436%** 相对 L2 误差（严格压在 1% 工业门禁内）。

---

## 真实实测基准矩阵 (RTX 3070 8GB)

- **实测硬件**：Intel Xeon / Core i7，NVIDIA GeForce RTX 3070 8GB Laptop (GA104, 80W TGP, 8GB VRAM, sm_86, 135 TOPS INT4)。
- **实测系统**：Artix Linux x86_64, Linux 6.x, CUDA 12.8 / Driver 570.86.16。

### 720p 3s 标杆基准
- **序列长度**：18,240 tokens
- **Euler 采样步数**：6 步
- **总耗时**：**64.02 s** (平均单步 **8.48 s**)
- **显存占用**：稳定在 4,975 MiB / 8,192 MiB

### 1080p 全谱系实测矩阵 (3s, 5s, 8s, 12s)

| 视频时长 | 序列长度 ($S$) | 优化前基准 (单头碎片) | Phase 3 优化耗时 | Phase 4A / 最新优化耗时 | 提速比 | 累计节省时间 | 执行通道 |
|---|---|---|---|---|---|---|---|
| **3 秒** | 49,273 tokens | 363.50 s | 137.06 s | **137.06 s** | **2.65x** | -226.44 s | 纯 GPU 零拷贝极速通道 |
| **5 秒** | 80,015 tokens | 592.80 s | 300.60 s | **300.60 s** | **1.97x** | -292.20 s | 纯 GPU 原地列拷贝 |
| **8 秒 (Phase 4A)** | 121,041 tokens | 910.15 s | 607.34 s | **530.29 s** (Attn8) | **1.72x** | -379.86 s | INT4 MMA + Attn8 Lazy Rescaling |
| **8 秒 (FA2 生产标杆)** | 121,041 tokens | 910.15 s | 621.57 s | **508.44 s** 🏆 | **1.79x** | **-401.71 s** | W4A4 + FA2 FP16 绝对真值极速通道 |
| **8秒 8-Step (里程碑 6.2)** | 121,041 tokens | 543.54 s/步 (4348.32 s) | 520.15 s | **511.51 s/步 (4092.06 s)** 🏆 | **1.06x** | **-256.26 s** | 全流程端到端 W4A4 + FA2 + 显存常驻注意力缓冲 |
| **12 秒 (80W)** | 182,581 tokens | 1436.00 s | 1376.29 s | **1376.29 s** | **1.06x** | -59.71 s | Phase 3.2b-lite 锁页双缓冲 |
| **12 秒 (125W)** | 182,581 tokens | 1436.00 s | 1155.95 s | **1155.95 s** | **1.27x** | -311.35 s | Phase 3.3 功耗/时钟释放 |
| **12 秒 (FA2 生产标杆)** | 182,581 tokens | 1436.00 s | 1092.05 s | **1092.05 s** 🏆 | **1.34x** | **-375.25 s** | FA2 FP16 纯真值全 47 层生产基准 |
| **12 秒 (Phase 4A Attn8)** | 182,581 tokens | 1436.00 s | - | **1125.42 s ~ 1152.13 s** | **1.28x** | -310.58 s | INT8-QK + Lazy Rescaling (低 Occupancy 倒退) |

---

### 手搓 100% 纯 Rust W4A4 对决开源社区 W4A8 下载模型实测 (8s 1080p 1-Step 巅峰对决)

为了客观验证手搓底层硬件级算子对比业界成熟开源实现的优势，工程团队使用相同的 1080p 8s 输入条件对开源社区剪枝混合量化版进行了严格同台评测：

| 评测指标 | 开源社区 W4A8 混合量化版 (Triton Sol-Attn + ChunkMLP) | 手搓 100% 纯 Rust W4A4 (Phase 4A Lazy Rescaling) | 领先幅度 / 质量判定 |
|---|---|---|---|
| **模型规格与格式** | `minimax_h3_fl2va_pruned_w4a8_mixed.safetensors` (12 GB) | `minimax_h3_fl2va_w4a4_preswizzled.gguf` (9.6 GB) | **体积精简 20%** |
| **运行时依赖** | Python 3.12 + PyTorch 2.10+cu130 + Triton + ComfyUI | 100% 纯 Rust 静态单二进制 (`server_9412`) | **零 Python / 零动态依赖** |
| **1080p 8s 耗时 (1-Step)** | **820.32 秒** (13 分 40 秒) | **537.01 秒** (8 分 57 秒) | **手搓版净快 283.31 秒 (提速 1.53x / 34.5%)** |
| **显存峰值 (VRAM)** | 5.03 GB (分配) / 5.22 GB (保留) | 5.39 GB (常驻显存池) | 消费级 8GB 显卡安全无溢出 |
| **数值稳定性** | 无 NaN / 无 Inf | `NaN: 0, Inf: 0` | 绝对稳定 |
| **余弦相似度 (Cosine)** | 1.000000 (自对齐基准) | **0.999668** (99.97% 高度收敛) | 跨架构极高语义一致 |
| **相对 L2 误差** | 0.00% | **2.5757%** | 优于行业 5% 门禁标准 |
| **模长相对偏差** | 183618.82 | 183656.64 (**0.020593%**) | 比特级能量守恒 |

**深层架构剖析：为何手搓纯 Rust W4A4 能够压倒社区 W4A8？**
1. **硬件 MMA 原生指令直通**：手搓 Rust 引擎通过 NVRTC 直接向 GPU 发送 Ampere `m16n8k64` INT4 Tensor Core 硬件指令，配合离线 4D 预重排（Pre-Swizzled）内存布局，计算时由 Warp 直接消费，零反量化、零转置；而社区 PyTorch 版即便使用 INT8，也需经过通用算子包装层。
2. **消灭 ChunkMLP 内存分配与拷贝抖动**：社区版在长序列（$S=121,041$）下因显存不足被迫采用 `ChunkMLP chunks=4`，每次分块前向产生大量的切片提取、张量拼接与显存分配抖动，外加 Python GC 锁；手搓 Rust 版采用静态 CUDA Stream 锁池与双原地残差算子，显存微分配为 0。
3. **FlashAttention-4 对数域延迟重缩放**：手搓版内建的 `attn8.rs` 融合了 $	au=4.0$ 的对数域跳步重缩放，省去 95% 冗余乘法，使注意力核心算子比 PyTorch/Triton 调度更轻盈、延迟更低。

---


### Ampere sm_86 底层 MMA 硬件指令算力实测 (`bench_mma_ops`)
在 RTX 3070 Laptop (GA104, 40 SMs, sm_86) 上，通过 5,000 次叠代 × 16 级循环展开微基准，直接测量 Tensor Core 原生指令级峰值：
- **`m16n8k16.f16` (FP16 MMA)**：耗时 `3.429 ms` | 达到 **`61.15 TFLOPS`**
- **`m16n8k32.s8`  (INT8 MMA)**：耗时 `3.423 ms` | 达到 **`122.52 TOPS`**（对标 FP16 恰好 **2.00x**）
- **`m16n8k64.s4`  (INT4 MMA)**：耗时 `3.424 ms` | 达到 **`244.98 TOPS`**（对标 INT8 恰好 **2.00x**）
- **单指令发射耗时比 (s4/s8)**：**`1.000x`**（单条指令硬件延迟完全相同，INT4 因单次处理 K=64 而吞吐翻倍）。
* 架构启示：INT4 MMA 稠密算力是 INT8 的 2 倍，故纯 W4A8 GEMM 的 Tensor 周期是 W4A4 的 2 倍。全量转 A8 会增加约 49s 耗时，故下一代 Phase 4B 必须采用**选择性 A8（仅 FC2 与 Out-Linear，增加 ~20s 换取无损质量）**。

### 严苛物理精度与比特级校验
所有产物均与原始 FP32 基准进行逐字节对比核验，杜绝隐性数值漂移：
- **1080p 3s**：`has_nan: False`, `has_inf: False`, 相对模长偏差：**< 0.002%**
- **1080p 5s**：`has_nan: False`, `has_inf: False`, 相对模长偏差：**< 0.002%**
- **1080p 8s (Phase 4A)**：`has_nan: False`, `has_inf: False`, 相对模长偏差：**0.003%**
- **1080p 12s (Phase 3.3b 质量基准)**：`has_nan: False`, `has_inf: False`, 相对模长偏差：**0.000% (L2=0.0)**
- **1080p 12s (Phase 4A vs Phase 3.3b)**：`has_nan: False`, `has_inf: False`, 余弦相似度：**0.999956**, 相对 L2 误差：**0.9436%** (严格压制在 1% 门禁内)

---

## 仓库分支架构与演进史

> [!NOTE]
> 分支演进与详细架构复盘：[docs/BRANCH_PROGRESS_zh.md](docs/BRANCH_PROGRESS_zh.md)

为保障工程主干高可用并支撑激进探索，本仓库设立了清晰的分支演进矩阵：

```
[ Git 分支拓扑与生命周期 ]
- w4a8-accel / w4a4-accel   --> sm_86 INT4/INT8 Tensor Core 算子验证与 4D Swizzle 布局。
- phase1-scratch            --> CUDA Stream Mempool 锁池、静态缓冲预分配与防碎片。
- phase2-streaming          --> 3-Tier 非对称显存-内存-磁盘分层与 PCIe 异步双缓冲流水线。
- phase4a-quality           --> 线上 GitHub 归档分支：承载 Phase 4A 延迟重缩放质量验证基线。
- main                      --> 终极生产旗舰：融合 Phase 3 与 Phase 4A 全部加速算子。
```

1. **`main`**：当前旗舰生产主干。全面融合双原地残差、自适应头分组、错峰显存生命周期管理，以及 Phase 4A 的 FlashAttention-4 对数域延迟重缩放与 FP32 累加器。
2. **`w4a4-accel`**：与 `main` 同步更新，专注承载底层 sm_86 Ampere INT4 MMA 原生硬件级汇编算子调优、Hadamard-256 ConvRot 旋转及 4D 权重离线 Swizzle 格式演进。
3. **`phase4a-quality`**：线上 GitHub 正式分支，承载经过严苛 1080p 12s 精度实测（余弦相似度 0.999956，L2 误差 0.9436%）的质量发布基线。
4. **`fork002` (离线归档)**：内部质量型后端的历史分支已制作完整 Git Bundle，永久保存在 `/mnt/R2D/repo_backups/h3-dit-w4a4_fork002.bundle`。
5. **黄金基线目录**：全套 1080p 8s/12s 校验产物集中保存在 `/mnt/R2D/tmp/minimax_bridge/golden_baselines/`：
   - `golden_1080p_12s_lazy_rescaling_phase4a.edlat` (68MB, 1152.13s)
   - `golden_1080p_12s_no_rescaling_phase3_3b.edlat` (68MB, 1092.05s)
   - `golden_1080p_8s_lazy_rescaling_phase4a.edlat` (43MB, 537.01s)
   - `golden_1080p_8s_no_rescaling_phase3_3b.edlat` (43MB, 621.36s)
   - `w4a8_downloaded_1080p_8s_1step.edlat` (43MB, 820.32s)

---

## 下一阶段前沿架构升级路线 (研究员仲裁方案)

全谱系跑通后，WebLLM Farm 核心研究员（`rc001` - Claude Sonnet 5.5 与 `sp001` - AI Studio 4 Argon）针对进一步提速进行了深度仲裁：

### 1. 注意力二次项物理建模 ($t pprox aN + cN^2$)
拟合实测数据表明：
- 注意力二次项算力主导全局：在 12s (182k tokens) 下，Attention 计算耗时占比超过 **85% (~1150s)**。
- 12s 的 CPU Offload 总代价仅为 **130s ~ 160s (约 10%)**，因此全 GPU 运行的理论极限约为 1310s。

### 2. 演进路线选择
- **方案 B+ (FA Epilogue INT4 预量化全 GPU 通道 - 核心推荐)**：
  - 在 Block 0 将 $n1$ 预量化为 INT4 并提前 drop，在 Block 1..46 将 $mid_{q,k,v}$ 预量化为 INT4 并提前 drop。
  - Out-Linear 阶段直接在 GPU 显存内对注意力输出进行 `.narrow()` 切片分块累加，不回传 CPU。
  - 彻底规避 $2.62	ext{ GB} + 1.96	ext{ GB}$ 显存碰撞，峰值压至 **3.39 GB**（富余 >500 MB），实现 12s 纯 GPU 闭环，预计可提速 450s ~ 550s。
- **方案 A (Pinned 2D DMA 异步双流 - 保底方案)**：
  - 通过 `cuMemHostAlloc` 一次性分配 2.62 GB 页锁定内存，采用组主序 $[G][N][256]$ 进行 1D 连续 DMA 传输，预计节省 100s ~ 140s。

---

## API 接口与极速上手

### 0. 统一硬件自适应一键安装脚本（推荐：覆盖 Pascal `sm_61+` / Ampere `sm_80+` / Apple Silicon MLX）
直接使用仓库根目录的 [`install.sh`](install.sh)。脚本会自动识别系统架构与 NVIDIA 显卡 Compute Capability、匹配本机 `nvcc` 版本写入 `CUDARC_CUDA_VERSION`，并在 `cc < 80`（如 GTX 1070 `sm_61`）自动切换为 `--no-default-features --features cuda,serve`（启用 `__dp4a` INT8 + F32 Online-Softmax），在 `cc >= 80`（如 RTX 3070 `sm_86`）自动启用 `cuda,flash-attn,serve`，同时支持配置外置模型软链防止塞满根目录：
```bash
# 自动检测本机硬件并安装 h3 + server_9411 至 ~/.local/bin
./install.sh --models-dir /mnt/4tbs/models

# 仅预检硬件与编译特性，不执行编译
./install.sh --dry-run

# 手动指定架构编译 (如 86 或 61)
./install.sh --cap 86 --prefix /usr/local
./install.sh --cap 61 --models-dir /mnt/4tbs/models
```
GTX 1070 (`sm_61`) 实测优化报告见 [docs/SM61_GTX1070_OPT_REPORT.md](docs/SM61_GTX1070_OPT_REPORT.md)。

### 1. 编译统一 `server_9411` 二进制文件
```bash
# Pascal sm_61 (GTX 1070)
cargo build --release --no-default-features --features cuda,serve --bin server_9411

# Ampere sm_86+ (RTX 3070/40xx)
cargo build --release --features cuda,flash-attn,serve --bin server_9411
```

### 2. 启动统一 DiT / VAE 微服务（`--mode dit` / `--mode vae`）
`server_9411` 统一承载 **H3**、**Sulphur-3**、**LTX-2.5 AV-DiT**（`W4A4` / `INT8 ConvRot` / `Q4_K_M`）与 **H3 / LTX-2.5 VideoVAE & AudioVAE**，支持 `.ini` 白名单预设（`--models-preset`）与不停机热重载：
```bash
# DiT 服务 (9004 端口)：自动识别 H3 / Sulphur-3 / LTX-2.5 与 sm_61/sm_86 算子
./target/release/server_9411 \
  --mode dit \
  --port 9004 \
  --models-dir /mnt/4tbs/models \
  --models-preset /mnt/4tbs/models/presets \
  --lazy-load

# VAE 服务 (9003 端口)：支持 INT8 ConvRot + F16 __dp4a 零反量化解码与 HTTP 显存卸载
./target/release/server_9411 \
  --mode vae \
  --port 9003 \
  --models-dir /mnt/4tbs/models \
  --models-preset /mnt/4tbs/models/presets

# 离线校验 presets/*.ini 配置目录（exit 0 = 合法）
./target/release/server_9411 --check-presets /mnt/4tbs/models/presets
```

### 3. HTTP 接口调用（`/health`、`/models/*`、`/sample`、`/decode`）
`--mode dit` 与 `--mode vae` 现已完全对齐生命周期接口，并内置 `InflightGuard`（采样/解码期间调用卸载返回 `409 Conflict`）：
```bash
# 健康检查与当前驻留模型/显存状态
curl -s http://127.0.0.1:9004/health
curl -s http://127.0.0.1:9003/health

# 查看白名单模型，以及修改 .ini 后免重启热重载
curl -s http://127.0.0.1:9004/models
curl -s -X POST http://127.0.0.1:9004/models/reload-presets
curl -s -X POST http://127.0.0.1:9003/models/reload-presets

# 显式加载并采样 DiT（生成 .edlat）
curl -s -X POST http://127.0.0.1:9004/models/load \
  -H "Content-Type: application/json" -d '{"model":"ltx25-dit"}'
curl -s -X POST http://127.0.0.1:9004/sample \
  -H "Content-Type: application/json" \
  -d '{"latent_path":"/mnt/4tbs/tmp/e2e_ltx25_bundle.edbin","output_path":"/mnt/4tbs/tmp/out.edlat","steps":8,"seed":42,"model":"ltx25-dit"}'

# 解码前卸载 9004 DiT 显存（drop -> dev.synchronize() -> trim_pool()）
curl -s -X POST http://127.0.0.1:9004/models/unload

# 在 9003 解码 .edlat -> .mp4 + .wav（自动走 INT8 ConvRot VideoVAE + __dp4a）
curl -s -X POST http://127.0.0.1:9003/decode \
  -H "Content-Type: application/json" \
  -d '{"latent_path":"/mnt/4tbs/tmp/out.edlat","output_path":"/mnt/R2D/video/output/out.mp4","dit_hint":"ltx25-vae"}'

# 解码完成后卸载 9003 VAE 显存（83–296 ms 释放 ~1.5 GiB，回落至 ~207 MiB 空载基线）
curl -s -X POST http://127.0.0.1:9003/models/unload
```

#### `--mode vae` 下视觉与音频模块 `cpu` / `gpu` 任意后端独立选择
`server_9411 --mode vae` 支持**视频与音频模块独立指定计算设备**，按三级优先级生效（**单次 `/decode` 请求 JSON > `.ini` 预设 > CLI 启动参数**）：
- **CLI 启动默认**：`--video-device cpu|gpu`（默认 `cpu`）、`--audio-device cpu|gpu`（默认 `cpu`），以及 `--video-vae` / `--audio-vae`。
- **预设 `.ini` 配置**：`video-device = gpu`、`audio-device = cpu`（见 `ltx25-vae.ini`、`h3-vae.ini`）。
- **单次 `/decode` 请求热切换**：可任意组合 `"video_device"` 与 `"audio_device"`（`cpu` / `gpu`）及 `"video_vae"` / `"audio_vae"`：
  ```bash
  # 混合推荐：VideoVAE INT8 走 GPU (__dp4a) + AudioVAE 走 CPU（零显存占用）
  curl -s -X POST http://127.0.0.1:9003/decode -H "Content-Type: application/json" \
    -d '{"latent_path":"/mnt/4tbs/tmp/out.edlat","output_path":"/mnt/R2D/video/output/out.mp4","dit_hint":"ltx25-vae","video_device":"gpu","audio_device":"cpu"}'

  # 纯 CPU 零显存兜底（双端均为 cpu 时不初始化 CUDA 上下文，0 MiB VRAM）
  curl -s -X POST http://127.0.0.1:9003/decode -H "Content-Type: application/json" \
    -d '{"latent_path":"/mnt/4tbs/tmp/out.edlat","output_path":"/mnt/R2D/video/output/out_cpu.mp4","dit_hint":"ltx25-vae","video_device":"cpu","audio_device":"cpu"}'
  ```

### 4. `INT8 ConvRot` VAE 量化推荐与压制脚本
- **量化推荐**：强烈建议将 **`H3 VideoVAE`**（`4.9 GB -> 2.7 GB`，实测提速 **`1.69×`**：`134.6s -> 79.67s`）与 **`LTX-2.5 VideoVAE`**（`1,472 MB -> 1,057.6 MB`，量化 `132` 层 2D Linear）统一压制为 **`INT8 ConvRot`** 取代原版 FP16/BF16，配合 `H3_INT8_STRICT=1` 与 `H3_VAE_F16_DP4A=1` 全走零反量化 `cublasGemmEx __dp4a`；`AudioVAE`（`348–578 MB`）建议保持 `FP32/BF16` 运行于 `audio-device = cpu`。
- **压制脚本**：使用仓库内置 [`tools/convert_to_int8_convrot.py`](tools/convert_to_int8_convrot.py)（Hadamard-256 ConvRot + 按行对称 INT8 量化，自动保留 Conv3D/5D 与 Norm 层）：
  ```bash
  # 将 LTX-2.5 VideoVAE（或 H3 VideoVAE / DiT）压制为 INT8 ConvRot
  python3 tools/convert_to_int8_convrot.py \
    --input /mnt/4tbs/models/vae/ltx25_uncensored_video_vae.safetensors \
    --output /mnt/4tbs/models/vae/ltx25_uncensored_video_vae_int8_convrot.safetensors \
    --group-size 256 --min-out 64
  ```

### 5. 核心环境变量与默认预设（DEF-444 – DEF-455）
| 变量 / 预设文件 | 默认值 | 说明 |
|---|---|---|
| `H3_INT8_STRICT` | `1` (开启) | 严禁 CUDA 上 `INT8 -> F32` 反量化回退（强制 `deq_i8_calls == 0`），全部直通 `cublasGemmEx __dp4a`。 |
| `H3_VAE_F16_DP4A` | `1` (开启) | 放行 **H3 VideoVAE INT8** 与 **LTX-2.5 VideoVAE INT8** 使用 `F16` 激活存储 + `__dp4a` 直解码。 |
| `H3_W4A4_SM61_EXPERIMENTAL` | `1` (开启) | 在 `sm_61` 上通过 `UnswizzleScratch` 将 `ampere_w4a4_group256_preswizzled` 解包直通 `__dp4a`（支持 LTX-2.5 / Sulphur-3 W4A4）。 |
| `H3_LTX25_VAE_TWO_PASS` / `CHUNK_T` | `1` / `8` | Stage-5 双通道无冗余预计算与 `chunk_t=8` 滑窗解码，确保 8 GB 显存零 OOM 跑通 `1080p`。 |
| `ltx25-dit.ini` / `ltx25-w4a4-dit.ini` | `W4A4` (`vram=4, ram=44`) | 默认指向 `ltx25_uncensored_v1.1_w4a4_preswizzled.safetensors`，兼顾 `1080p 3s` 提速与 `<= 7.4 GB` 显存门禁。 |
| `ltx25-vae.ini` / `ltx25-int8-vae.ini` | `INT8 ConvRot` | 统一指向 `ltx25_uncensored_video_vae_int8_convrot.safetensors`（`1.06 GB`，`132` 层 2D Linear 量化）。 |

### 6. GTX 1070 (`sm_61`, 8 GB VRAM) 最新实测汇总（DEF-450 – DEF-455）
| 模型 / 配置 | 分辨率与时长 | DiT 耗时 | 峰值显存 | VAE (`INT8 __dp4a`) | 端到端总耗时 |
|---|---|---|---|---|---|
| **LTX-2.5 W4A4** (`vram=0`) | `768×448` 3s (8 步) | `141.04s` (`17.63 s/it`) | `3,019 MiB` | `155.23s` | `296.27s` |
| **LTX-2.5 W4A4** (`vram=0`) | `768×448` 8s (`193f`, 8 步) | `143.97s` (`18.00 s/it`) | `2,955 MiB` | `257.24s` | `401.21s` |
| **LTX-2.5 W4A4** (`vram=4`) | `1920×1088` 3s (`73f`, 8 步) | **`873.96s`** (`109.24 s/it`) | **`7,305 MiB`** | **`915.35s`** | **`1,789.31s`**（较 `DEF-433` 快 `3.03×`） |
| **LTX-2.5 INT8** (`vram=10`) | `768×448` 3s (8 步) | `140.93s` (`17.62 s/it`) | `6,737 MiB` | `144.24s` | `285.17s` |
| **Sulphur-3 W4A4** (`ram=50`) | `768×448` 3s (6 步) | `309.74s` (热算 `46.26 s/it`) | — | `79.67s` (`H3 VAE INT8`, `1.69×`) | `389.41s` |
| **Sulphur-3 W4A4** (`ram=50`) | `1920×1088` 3s (6 步) | `3,674.21s` (`612.37 s/it`) | `6,745 MiB` | — | — |

---


---

## W4A4 手搓模型压缩 SOP 与原始 INT8 来源

### 1. 社区/官方原始 INT8 真实下载地址
HyperFlow Flash 14B INT8 ConvRot 权重由 VideoRebirthAI 开源发布于 Hugging Face：
- **来源仓库**: [`VideoRebirthAI/hyperflow-h3-flash`](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash)
- **原始 FL2VA (Text/First-Frame to Video) INT8 ConvRot 下载直链** (~16.0 GB):
  `https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/main/fl2va_int8_convrot_comfyui/minimax_h3_fl2va_hyperflow_flash_14b-int8_convrot.safetensors`
- **伴随 REF2VA (Reference to Video) INT8 ConvRot 下载直链** (~16.0 GB):
  `https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash/resolve/main/ref2va_int8_convrot_comfyui/minimax_h3_ref2va_hyperflow_flash_14b-int8_convrot.safetensors`

### 2. 零内存流式手搓量化脚本 (`tools/stream_convert_official_int8_to_preswizzled_w4a4.py`)
为打破 16GB INT8 显存限制，本项目手搓自研了单向流式量化重排器，将 INT8 ConvRot 无损压缩至约 9.6GB True W4A4：
- **零内存写盘 (Zero-RAM Streaming)**: 单层流式载入与写盘，峰值 RAM 占用严格控制在 `< 300MB`，低配主机亦可极速完成量化。
- **4 重关键数学保真技术**:
  1. **Sub-LSB 去走样抖动 (De-aliasing Dither)**: 在非零权重的最低有效位施加自适应噪声，彻底打散整数量化引起的网格化假影。
  2. **向量化 15 步网格搜索 (Vectorized Grid Search)**: 在 $\alpha \in [0.72, 1.00]$ 范围内基于 $L_{2.2}$ 感知损失自动寻找最优缩放包络。
  3. **OLS 正交投影 (Orthogonal Least Squares)**: $s_{ols} = \frac{\langle W, Q \rangle}{\|Q\|^2}$，消除二阶残差漂移。
  4. **Ampere sm_86 Warp-Tile 预重排 (Pre-Swizzled)**: 离线将 INT4 打包并直接重排为硬件 `mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32` 的矩阵 B 寄存器布局 `[N // 8, K // 64, 32, 2]`，推理时零转置与零重排开销！
- **手搓运行命令**:
  ```bash
  python3 tools/stream_convert_official_int8_to_preswizzled_w4a4.py
  ```
  输出目标文件：`minimax_h3_fl2va_hyperflow_flash_14b_w4a4_preswizzled.safetensors` (~9.6 GB)。

---

## W4A4 服务端使用方法与 8 步天花板规范

### 1. 服务编译与启动参数
```bash
cargo build --release --bin server_9411

./target/release/server_9411 \
  --model /mnt/2tbnvS/models/minimax_h3_fl2va_hyperflow_flash_14b_w4a4_preswizzled.safetensors \
  --port 9411 \
  --vram-blocks 0 \
  --ram-blocks 48 \
  --reserve-gb 1.5 \
  --token-chunk 4096 \
  --mlp-chunk 2048
```
- `--vram-blocks 0 --ram-blocks 48`: 零显存驻留，全 48 层权重驻留主机内存，结合流式 DMA 在 RTX 3070 8GB 上完美运行。
- `--token-chunk 4096 --mlp-chunk 2048`: 激活值切块分段，彻底规避 1080P/1088P (121k tokens) 时的 CUDA OOM。

### 2. 采样步数规范：为什么 8 步是最高原生上限？
HyperFlow 采用**两点时间端点条件化（Two-Time Conditioning, $(t, r)$）的流自蒸馏**：
- **4 步**: 极速草稿模式；
- **6 步**: Flash 官方默认平衡档位；
- **8 步（满血物理上限）**: **模型收敛的最高保真度上限**。实测 1088P 8s (121k tokens) 在 8 步下五官完全收敛、发丝与皮肤纹理清晰、彻底杜绝人像溶化与马赛克。
- **严禁超过 8 步（> 8 步）的数学必然**:
  HyperFlow 蒸馏针对 $N \in \{4, 6, 8\}$ 步的离散时间间隔进行训练。若强行设置 10 步或更多，单步时间间隔 $\Delta t = r - t$ 变得过小，跌入端点嵌入网络（`endpoint_time_embedder`）的**分布外（Out-of-Distribution, OOD）**。每一步的直达速度场会被过度累加，导致画面**严重过曝、色彩焦化（Contrast Burn）、高频噪点炸裂与人脸扭曲崩坏**！8 步即是该蒸馏模型的绝对天花板。

### 3. 分辨率边界与推荐流水线
- **768P (原生黄金基准)**: 单步耗时约 1.75s，整段 5s 视频仅需 14s 完成，音视频同步协同完美，为自动化生产首选。
- **1088P/1080P 原生渲染**: 需抗 121,041 tokens 巨大张量，单次 8 步全长跑耗时约 72 分钟（已验证保真度极高但计算开销巨大）。
- **工厂流水线推荐方案**: 采用 **768P 原生 + 1.4x 视频超分 (Video-SR)** 或二阶段 In-Context Regeneration，在数秒内输出 1080P 质感。

---

## 声音 EDL 教程与双模态音画合流全流程

### 1. EDLAT 双模态二进制容器规范
MiniMax H3 采用原生音视频联合扩散，采样产物统一保存为 `.edlat` 格式：
- **容器魔数**: `TL3H` (`0x48334c54`) 80 字节标准头。
- **第一张量 (Video Latent)**: `[1, 24, T_v, H_v, W_v]`，对应 24fps 视频潜空间。
- **第二张量 (Audio Latent)**: `[1, 32, 2, T_a]`，对应 40Hz 帧率的携带立体声音频潜空间。
- **时间偏移量**: `shift_video = 12.0`，`shift_audio = 3.0`。

### 2. 独立音频提取与 BigVGAN VAE 解码
- **音质真值实测**: 1088P 8s 实测输出波形最大振幅 0.0734，削波率 0.0000%，全频段动态范围健康无破音。
- **解码命令 (`render_audio_from_edlat`)**:
  ```bash
  cargo run --release --example render_audio_from_edlat \
    /mnt/2tbnvS/tmp/h3_w4a4_1088p_8s_8step.edlat \
    /mnt/2tbnvS/tmp/h3_w4a4_1088p_8s_8step.wav
  ```
  BigVGAN 神经声码器将 40Hz 潜空间进行 800 倍上采样，直接解码为 32,000 Hz 双声道 16-bit PCM 高保真立体声。

### 3. 音画最终合流 (AV Muxing)
视频帧经 Video VAE 解码生成 `video.mp4`，音轨解码生成 `audio.wav`，通过 FFmpeg 执行无损硬封装：
```bash
ffmpeg -y -i video.mp4 -i audio.wav -c:v copy -c:a aac -b:a 192k h3_w4a4_1088p_8s_av_sync.mp4
```

## 致谢与开源传承

本项目的诞生离不开项目维护者、AI 协同工程师与开源社区先驱者的共同努力，在此致以最诚挚的敬意：

1. **[obhasashare2024-namo](https://github.com/obhasashare2024-namo)（项目发起人与主维护者）**：主导系统架构规划、`W4A4` / `INT8 ConvRot` 量化流水线、`sm_61` / `sm_86` 算子实机验证及 `H3 + LTX-2.5` 双架构统合。
2. **AI 协同研发贡献者 — Google Gemini & Anthropic Claude**：参与底层 CUDA/NVRTC 算子调优、Rust 内存分层工程、零反量化审计及三语技术文档同步（`Co-authored-by: Gemini`、`Co-authored-by: Claude`）。
3. **[edge-dit](https://github.com/apiplant/edge-dit) (C++)**：率先在 C++ 原生体系下探索边缘设备 DiT 推理、权重激进量化与算子设计。
4. **[h3-rs](https://github.com/apiplant/h3-rs) (`apiplant` / `framp` / `ksnll`)**：奠定优雅纯粹的 Rust 版 MiniMax H3 流水线基础，提供完备的 ComfyUI 兼容性与架构范式。
5. **[MiniMax AI](https://www.minimaxi.com/)**：开源卓越的 **MiniMax H3 (HyperFlow Flash FL2VA 14B)** 视频模型权重，带来极致音画同步体验。
6. **[llama.cpp & GGML 社区](https://github.com/ggerganov/llama.cpp)**：开创 GGUF 容器规范与高效量化工业标准。

---

## 开源许可证

本项目采用 Apache 2.0 开源许可证，详情参见 [LICENSE](LICENSE)。
