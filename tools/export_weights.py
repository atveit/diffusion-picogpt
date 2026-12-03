"""Export Diffusion-NanoGPT PyTorch checkpoints to self-contained .npz weights.

Supports fp32, fp16, per-row symmetric int8, and packed group-64 int4 (~145 MB for 278M params).

Usage:
    python3 export_weights.py path/to/checkpoint.pt --quant int4 --out weights/model.npz
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _strip_key_prefix(key: str) -> str:
    """Strip torch.compile (`_orig_mod.`) and DDP (`module.`) prefixes."""
    while True:
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod.") :]
        elif key.startswith("module."):
            key = key[len("module.") :]
        else:
            break
    return key.replace("._orig_mod.", ".")


def _quantize_int8_per_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row symmetric int8 quantization: q in [-127, 127], fp16 scale per row."""
    scale = (np.max(np.abs(w), axis=1, keepdims=True) / 127.0).astype(np.float16)
    scale_f32 = scale.astype(np.float32)
    safe = np.where(scale_f32 == 0.0, 1.0, scale_f32)
    q = np.clip(np.round(w / safe), -127, 127).astype(np.int8)
    recon = q.astype(np.float32) * scale_f32
    return q, scale, recon


def _quantize_int4_group(w: np.ndarray, group_size: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-group symmetric int4 quantization: [-7..7] -> [0..14], packed 2 nibbles/uint8."""
    rows, cols = w.shape
    n_groups = math.ceil(cols / group_size)
    cols_pad = n_groups * group_size
    if cols_pad != cols:
        w_pad = np.pad(w, ((0, 0), (0, cols_pad - cols)), mode="constant")
    else:
        w_pad = w

    w_g = w_pad.reshape(rows, n_groups, group_size)
    scale = (np.max(np.abs(w_g), axis=-1) / 7.0).astype(np.float16)  # (R, n_groups)
    scale_f32 = scale.astype(np.float32)[..., None]
    safe = np.where(scale_f32 == 0.0, 1.0, scale_f32)
    q_signed = np.clip(np.round(w_g / safe), -7, 7).astype(np.int16)
    q_u4 = (q_signed + 7).reshape(rows, cols_pad).astype(np.uint8)
    packed = (q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)).astype(np.uint8)

    recon = (q_signed.astype(np.float32) * scale_f32).reshape(rows, cols_pad)[:, :cols]
    shape = np.array([rows, cols], dtype=np.int32)
    return packed, scale, shape, recon


def export_state_dict(
    state_dict: dict[str, Any],
    config: dict[str, Any],
    out_path: str | Path,
    quant: str = "int4",
    group_size: int = 64,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Quantize and save a state_dict + config into a single self-contained `.npz` file."""
    if quant not in ("fp32", "fp16", "int8", "int4"):
        raise ValueError(f"Unsupported quant mode: {quant}")
    if group_size <= 0 or group_size % 2 != 0:
        raise ValueError(f"group_size must be a positive even integer, got {group_size}")

    meta = dict(config)
    meta["quant"] = quant
    if quant == "int4":
        meta["quant_group_size"] = group_size
    if extra_meta:
        meta.update(extra_meta)

    arrays: dict[str, np.ndarray] = {"__config__": np.array(json.dumps(meta))}
    total_params = 0
    sum_sq_err = 0.0
    max_abs_err = 0.0

    for raw_key, tensor in state_dict.items():
        key = _strip_key_prefix(raw_key)
        w = tensor.detach().cpu().float().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, dtype=np.float32)
        total_params += int(w.size)

        if w.ndim < 2 or quant == "fp32":
            arr = w.astype(np.float32)
            arrays[key] = arr
            recon = arr
        elif quant == "fp16":
            arr = w.astype(np.float16)
            arrays[key] = arr
            recon = arr.astype(np.float32)
        elif quant == "int8":
            q, scale, recon = _quantize_int8_per_row(w)
            arrays[key] = q
            arrays[f"{key}.__scale__"] = scale
        else:  # int4
            packed, scale, shape, recon = _quantize_int4_group(w, group_size=group_size)
            arrays[key] = packed
            arrays[f"{key}.__scale__"] = scale
            if packed.shape[1] * 2 != w.shape[1]:
                arrays[f"{key}.__shape__"] = shape

        diff = w - recon
        sum_sq_err += float(np.sum(diff * diff, dtype=np.float64))
        err_max = float(np.max(np.abs(diff))) if diff.size else 0.0
        if err_max > max_abs_err:
            max_abs_err = err_max

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)

    size_mb = out.stat().st_size / (1024.0 * 1024.0)
    rmse = math.sqrt(sum_sq_err / max(total_params, 1))
    return {
        "total_params": float(total_params),
        "size_mb": size_mb,
        "rmse": rmse,
        "max_abs_err": max_abs_err,
    }


def _pad4(buf: bytearray) -> None:
    rem = len(buf) % 4
    if rem:
        buf.extend(b"\x00" * (4 - rem))


def export_state_dict_bin(
    state_dict: dict[str, Any],
    config: dict[str, Any],
    out_path: str | Path,
    quant: str = "int8",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Export to dead-simple 4-byte-aligned `DPIC` binary format for zero-dep multi-language ports."""
    if quant not in ("fp32", "int8"):
        raise ValueError(f"DPIC .bin format supports quant in ('fp32', 'int8'), got {quant}")

    meta = dict(config)
    meta["quant"] = quant
    if extra_meta:
        meta.update(extra_meta)
    cfg_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    items: list[tuple[str, np.ndarray]] = []
    for raw_key, tensor in state_dict.items():
        key = _strip_key_prefix(raw_key)
        w = tensor.detach().cpu().float().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, dtype=np.float32)
        items.append((key, np.ascontiguousarray(w, dtype=np.float32)))

    buf = bytearray()
    buf.extend(b"DPIC")
    buf.extend(struct.pack("<III", 1, 0 if quant == "fp32" else 1, len(cfg_bytes)))
    buf.extend(cfg_bytes)
    _pad4(buf)
    buf.extend(struct.pack("<I", len(items)))

    total_params = 0
    sum_sq_err = 0.0
    max_abs_err = 0.0

    for name, w in items:
        total_params += int(w.size)
        name_b = name.encode("utf-8")
        buf.extend(struct.pack("<I", len(name_b)))
        buf.extend(name_b)
        _pad4(buf)
        buf.extend(struct.pack("<I", w.ndim))
        for d in w.shape:
            buf.extend(struct.pack("<I", int(d)))
        if w.ndim == 2 and quant == "int8":
            buf.extend(struct.pack("<I", 1))
            scale = (np.max(np.abs(w), axis=1) / 127.0).astype(np.float32)
            safe = np.where(scale == 0.0, 1.0, scale)[:, None]
            q = np.clip(np.round(w / safe), -127, 127).astype(np.int8)
            buf.extend(np.ascontiguousarray(scale, dtype="<f4").tobytes())
            buf.extend(np.ascontiguousarray(q, dtype=np.int8).tobytes())
            _pad4(buf)
            recon = q.astype(np.float32) * scale[:, None]
        else:
            buf.extend(struct.pack("<I", 0))
            buf.extend(np.ascontiguousarray(w, dtype="<f4").tobytes())
            recon = w

        diff = w - recon
        sum_sq_err += float(np.sum(diff * diff, dtype=np.float64))
        err_max = float(np.max(np.abs(diff))) if diff.size else 0.0
        if err_max > max_abs_err:
            max_abs_err = err_max

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(buf)
    return {
        "total_params": float(total_params),
        "size_mb": out.stat().st_size / (1024.0 * 1024.0),
        "rmse": math.sqrt(sum_sq_err / max(total_params, 1)),
        "max_abs_err": max_abs_err,
    }


def export_checkpoint(
    ckpt_path: str | Path,
    out_path: str | Path,
    quant: str = "int4",
    group_size: int = 64,
    fmt: str = "npz",
) -> dict[str, float]:
    """Load a Diffusion-NanoGPT `.pt` checkpoint and export it to `.npz` or `.bin`."""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if not isinstance(ckpt, dict) or "model" not in ckpt or "config" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} must be a dict containing 'config' and 'model'")

    extra = {k: ckpt[k] for k in ("track", "val_nelbo") if k in ckpt}
    if fmt == "bin":
        return export_state_dict_bin(
            state_dict=ckpt["model"],
            config=ckpt["config"],
            out_path=out_path,
            quant=quant,
            extra_meta=extra,
        )
    return export_state_dict(
        state_dict=ckpt["model"],
        config=ckpt["config"],
        out_path=out_path,
        quant=quant,
        group_size=group_size,
        extra_meta=extra,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Diffusion-NanoGPT checkpoint to .npz or DPIC .bin.")
    parser.add_argument("checkpoint", help="Path to PyTorch checkpoint (.pt) from train_diffusion.py.")
    parser.add_argument("--format", choices=("npz", "bin"), default="npz", help="Output format (default: npz).")
    parser.add_argument("--quant", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    parser.add_argument("--group-size", type=int, default=64, help="Group size for int4 quantization (default: 64).")
    parser.add_argument("--out", default="weights/model.npz", help="Output path.")
    args = parser.parse_args()

    stats = export_checkpoint(
        args.checkpoint, args.out, quant=args.quant, group_size=args.group_size, fmt=args.format
    )
    print(
        f"Exported {args.checkpoint} -> {args.out} ({args.format})\n"
        f"  quant       : {args.quant}" + (f" (group_size={args.group_size})" if args.quant == "int4" and args.format == "npz" else "") + "\n"
        f"  parameters  : {int(stats['total_params']):,}\n"
        f"  file size   : {stats['size_mb']:.2f} MB\n"
        f"  weight RMSE : {stats['rmse']:.6e} (max_abs_err={stats['max_abs_err']:.6e})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
