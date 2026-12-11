# Changelog

All notable changes to this project will be documented in this file.

## [v0.4.55] - 2026-12-11

Unified W4A4 (sm_61 UnswizzleScratch -> dp4a), zero-dequant INT8 ConvRot across H3 & LTX-2.5 VideoVAEs (H3_INT8_STRICT=1, H3_VAE_F16_DP4A=1), --mode vae POST /models/unload + InflightGuard, LTX-2.5 1080p 3s vram=4 (1,789.31s E2E), and convert_to_int8_convrot.py.

- `491cbef` docs+tools: add convert_to_int8_convrot.py & document VAE cpu/gpu backend routing + INT8 VAE quantization
- `f87fcf0` docs: sync trilingual READMEs with server_9411, VAE unload, zero-dequant INT8 dp4a, W4A4 presets & sm_61 benchmarks (DEF-444..455)
- `1a277ea` DEF-455: enforce zero-dequant INT8 dp4a across H3 and LTX-2.5 VideoVAEs
- `db692a8` DEF-454: --mode vae POST /models/unload + InflightGuard + F16 VideoVAE H3_INT8_STRICT exemption
- `5536969` DEF-453: dit.rs n1_pq W4A4 reuse, offload_att 2.4GB gate, step-end trim_pool()
- `d7e6a32` DEF-452: fix run_swiglu non-interleaved guard and dit.rs s<=30000 UnswizzleScratch aliasing
- `d12de77` DEF-451: LTX-2.5 1080p zero-OOM token-chunked FFN + single-buffer gate; dit.rs s>30k W4A4 scratch alias fix
