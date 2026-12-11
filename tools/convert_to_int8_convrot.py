#!/usr/bin/env python3
"""
Convert BF16/FP16/FP32 safetensors weights (DiT or VideoVAE) to INT8 ConvRot (Hadamard-256)
for zero-dequant cublasGemmEx __dp4a inference in h3-rs (`server_9411`).

By default, quantizes 2D Linear weights (`.weight`, ndim == 2) whose input dim K is divisible
by `group_size` (256) and output dim N >= min_out (64), while preserving biases, norms,
embeddings, and 3D/4D/5D conv weights in their original dtype.
"""
import argparse
import json
import os
import time
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def make_hadamard(size: int, device: torch.device) -> torch.Tensor:
    h4 = torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    h = h4
    n = 4
    while n < size:
        h = torch.kron(h, h4)
        n *= 4
    if n != size:
        raise ValueError(f"ConvRot group_size={size} must be a power of 4 (e.g. 256)")
    return h / (size ** 0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize safetensors 2D Linear layers to INT8 ConvRot")
    ap.add_argument("--input", "-i", required=True, help="Input BF16/FP16/FP32 .safetensors file")
    ap.add_argument("--output", "-o", required=True, help="Output INT8 ConvRot .safetensors file")
    ap.add_argument("--group-size", type=int, default=256, help="ConvRot Hadamard group size (default: 256)")
    ap.add_argument("--min-out", type=int, default=64, help="Minimum out_features N to quantize (default: 64)")
    ap.add_argument(
        "--include-prefix",
        action="append",
        default=[],
        help="Optional prefix filter (repeatable), e.g. --include-prefix det_stages. --include-prefix diff_blocks.",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    h = make_hadamard(args.group_size, dev)
    cq_bytes = json.dumps(
        {
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": args.group_size,
        }
    ).encode("utf-8")
    cq_tensor = torch.frombuffer(bytearray(cq_bytes), dtype=torch.uint8).clone()

    out_tensors: dict[str, torch.Tensor] = {}
    q_count = 0
    raw_count = 0

    with safe_open(args.input, framework="pt", device="cpu") as f:
        in_meta = f.metadata() or {}
        for key in f.keys():
            t = f.get_tensor(key)
            should_quant = (
                key.endswith(".weight")
                and t.ndim == 2
                and t.shape[1] % args.group_size == 0
                and t.shape[0] >= args.min_out
                and (not args.include_prefix or any(key.startswith(p) for p in args.include_prefix))
            )
            if should_quant:
                prefix = key[: -len(".weight")]
                w = t.to(device=dev, dtype=torch.float32)
                n, k = w.shape
                # Rotate last dim K in blocks of group_size: W_rot = W @ H
                w_rot = (w.reshape(n * (k // args.group_size), args.group_size) @ h).reshape(n, k)
                max_abs = w_rot.abs().amax(dim=1).clamp(min=1e-8)
                scale = (max_abs / 127.0).to(torch.float32)
                w_q = torch.clamp(torch.round(w_rot / scale.unsqueeze(1)), -127, 127).to(torch.int8)

                out_tensors[key] = w_q.cpu()
                out_tensors[f"{prefix}.weight_scale"] = scale.cpu()
                out_tensors[f"{prefix}.comfy_quant"] = cq_tensor
                q_count += 1
            else:
                out_tensors[key] = t
                raw_count += 1

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_file(out_tensors, args.output, metadata={**in_meta, "h3.quant.format": "int8_tensorwise_convrot"})
    dt = time.time() - t0
    sz_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"Done in {dt:.2f}s -> {args.output} ({sz_mb:.1f} MiB, quantized={q_count}, raw={raw_count})")


if __name__ == "__main__":
    main()
