"""diffusion-picogpt: Pure-NumPy inference for Diffusion-NanoGPT (MDLM & Block Diffusion)."""

import argparse, json, math, struct
import numpy as np
from encoder import get_encoder

REAL_VOCAB_SIZE, MASK_ID, EVAL_EPS = 50257, 50257, 1e-3


def rms_norm(x, gains=None):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.finfo(np.float32).eps)
    return y if gains is None else y * gains


def softmax(x, axis=-1):
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def apply_rope(x, positions, base=1024.0):
    """Half-truncated RoPE with explicit 1D positions (supports shared BD3-LM positions)."""
    half_rot = x.shape[-1] // 4
    freq = np.concatenate([(1.0 / base) ** np.linspace(0.0, 1.0, half_rot, dtype=np.float32), np.zeros(half_rot, dtype=np.float32)])
    theta = np.outer(positions.astype(np.float32), freq)[:, None, :]
    cos, sin = np.cos(theta), np.sin(theta)
    x1, x2 = np.split(x, 2, axis=-1)
    return np.concatenate([x1 * cos + x2 * sin, -x1 * sin + x2 * cos], axis=-1)


def build_block_mask(seq_len, block_size):
    """Exact (2L, 2L) vectorized BD3-LM mask for concatenated [x_noisy, x_clean]."""
    b = np.arange(seq_len) // block_size
    bq, bk = b[:, None], b[None, :]
    return np.block([[bq == bk, bk < bq], [np.zeros((seq_len, seq_len), dtype=bool), bk <= bq]])


def attention(x, w_qkv, w_proj, n_head, head_dim, positions, scale, attn_mask=None, ve=None, ve_lamb=None):
    """Fused QKV attention with optional value embeddings, QK-Norm, and half-truncated RoPE."""
    T = x.shape[0]
    q, k, v = np.moveaxis((x @ w_qkv.T).reshape(T, 3, n_head, head_dim), 1, 0)
    if ve is not None and ve_lamb is not None:
        v = (1.0 - ve_lamb) * v + ve_lamb * ve.reshape(T, n_head, head_dim)
    q = apply_rope(rms_norm(q), positions).transpose(1, 0, 2)
    k = apply_rope(rms_norm(k), positions).transpose(1, 0, 2)
    scores = (q @ k.swapaxes(-1, -2)) * scale
    if attn_mask is not None:
        scores = np.where(attn_mask, scores, -np.inf)
    return ((softmax(scores) @ v.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(T, n_head * head_dim)) @ w_proj.T


def mlp(x, w_fc, w_proj):
    """ReLU-squared feed-forward block."""
    h = np.maximum(x @ w_fc.T, 0.0)
    return (h * h) @ w_proj.T


def time_embed(t, w1, b1, w2, b2):
    """Optional sinusoidal continuous-time conditioning MLP."""
    half = w1.shape[1] // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / max(half - 1, 1))
    args = t.astype(np.float32)[:, None] * freqs
    h = np.concatenate([np.sin(args), np.cos(args)], axis=-1) @ w1.T + b1
    return (h / (1.0 + np.exp(-h))) @ w2.T + b2


def diffusion_gpt_forward(token_ids, params, cfg, x_clean=None, block_size=None, t=None):
    """Forward pass for MDLM (x_clean=None) or vectorized BD3-LM Block Diffusion."""
    token_ids = np.asarray(token_ids, dtype=np.int64)
    L = len(token_ids)
    if x_clean is not None:
        ids = np.concatenate([token_ids, np.asarray(x_clean, dtype=np.int64)])
        positions, attn_mask = np.concatenate([np.arange(L), np.arange(L)]), build_block_mask(L, block_size)
    else:
        ids, positions, attn_mask = token_ids, np.arange(L), None

    x = rms_norm(params["embed.weight"][ids], params["norm_in.gains"])
    if cfg.get("use_time_cond") and t is not None and "time_embed.fc1.weight" in params:
        t_vec = (
            np.concatenate([np.repeat(np.asarray(t, dtype=np.float32), block_size), np.zeros(L, dtype=np.float32)])
            if x_clean is not None else np.broadcast_to(np.asarray(t, dtype=np.float32), (L,))
        )
        x = x + time_embed(t_vec, params["time_embed.fc1.weight"], params["time_embed.fc1.bias"],
                           params["time_embed.fc2.weight"], params["time_embed.fc2.bias"])

    n_layers, n_head, head_dim = cfg["num_layers"], cfg["num_heads"], cfg["head_dim"]
    scale = cfg["attn_scale"] if cfg.get("attn_scale") is not None else (0.12 if head_dim == 128 else head_dim**-0.5)
    n_ve = min(3, n_layers // 2) if (cfg.get("use_value_embeds", True) and n_layers >= 2) else 0
    ves = [params[f"value_embeds.{k}.weight"][ids] for k in range(n_ve)]
    n_skips = (n_layers // 2) if (cfg.get("use_unet_skips", True) and n_layers >= 2) else 0
    dec_start, skips = n_layers - n_skips, []

    for i in range(n_layers):
        if n_skips and i >= dec_start:
            x = x + params["skip_weights"][i - dec_start] * skips.pop()
        ve_idx = i if i < n_ve else (n_layers - 1 - i if i >= n_layers - n_ve else None)
        p = f"blocks.{i}"
        x = x + attention(
            rms_norm(x, params[f"{p}.norm1.gains"]), params[f"{p}.attn.qkv.weight"], params[f"{p}.attn.proj.weight"],
            n_head, head_dim, positions, scale, attn_mask,
            ve=ves[ve_idx] if ve_idx is not None else None, ve_lamb=params.get(f"{p}.attn.ve_lamb"),
        )
        x = x + mlp(rms_norm(x, params[f"{p}.norm2.gains"]), params[f"{p}.mlp.fc.weight"], params[f"{p}.mlp.proj.weight"])
        if n_skips and i < n_skips:
            skips.append(x)

    x = rms_norm(x, params["norm_out.gains"])
    logits = (x[:L] if x_clean is not None else x) @ params["lm_head.weight"].T
    cap = float(cfg.get("logit_softcap", 15.0))
    return cap * logits / np.sqrt(logits * logits + cap * cap) if cap > 0 else logits


def _load_weights_bin(bin_path):
    """Load 4-byte-aligned DPIC v1 .bin weights (fp32 or per-row int8)."""
    data = memoryview(open(bin_path, "rb").read())
    assert data[:4].tobytes() == b"DPIC", "Invalid DPIC binary header"
    ver, _, cfg_len = struct.unpack_from("<III", data, 4)
    assert ver == 1, f"Unsupported DPIC version {ver}"
    cfg = json.loads(data[16 : 16 + cfg_len].tobytes().decode("utf-8"))
    off = (16 + cfg_len + 3) & ~3
    (n_tensors,) = struct.unpack_from("<I", data, off); off += 4
    params = {}
    for _ in range(n_tensors):
        (nlen,) = struct.unpack_from("<I", data, off); off += 4
        name = data[off : off + nlen].tobytes().decode("utf-8")
        off = (off + nlen + 3) & ~3
        (ndim,) = struct.unpack_from("<I", data, off); off += 4
        shape = struct.unpack_from(f"<{ndim}I", data, off); off += 4 * ndim
        (dtype,) = struct.unpack_from("<I", data, off); off += 4
        if dtype == 1:
            rows, cols = shape
            scales = np.frombuffer(data, dtype="<f4", count=rows, offset=off); off += 4 * rows
            q = np.frombuffer(data, dtype=np.int8, count=rows * cols, offset=off).reshape(rows, cols)
            off = (off + rows * cols + 3) & ~3
            params[name] = q.astype(np.float32) * scales[:, None]
        else:
            count = math.prod(shape) if shape else 1
            arr = np.frombuffer(data, dtype="<f4", count=count, offset=off).reshape(shape).copy()
            off += 4 * count
            params[name] = arr
    return params, cfg


def load_weights(path):
    """Load self-contained .bin (DPIC v1) or .npz weights (fp32/fp16/int8/int4)."""
    if str(path).endswith(".bin"):
        return _load_weights_bin(path)
    with np.load(path, allow_pickle=False) as data:
        cfg, params = json.loads(str(data["__config__"].item())), {}
        for k in data.files:
            if k == "__config__" or k.endswith((".__scale__", ".__shape__")):
                continue
            arr, scale_key = data[k], f"{k}.__scale__"
            if scale_key in data and arr.dtype == np.int8:
                params[k] = arr.astype(np.float32) * data[scale_key].astype(np.float32)
            elif scale_key in data and arr.dtype == np.uint8:
                scales = data[scale_key].astype(np.float32)
                rows, half_cols = arr.shape
                q = np.empty((rows, half_cols * 2), dtype=np.float32)
                q[:, 0::2], q[:, 1::2] = (arr & 0x0F).astype(np.float32) - 7.0, (arr >> 4).astype(np.float32) - 7.0
                w = (q.reshape(rows, scales.shape[1], -1) * scales[:, :, None]).reshape(rows, -1)
                params[k] = w[:, : int(data[f"{k}.__shape__"][1])] if f"{k}.__shape__" in data else w
            else:
                params[k] = arr.astype(np.float32, copy=False)
    return params, cfg


def sample_tokens(logits, temperature=0.8, top_k=50, rng=None, real_vocab_size=REAL_VOCAB_SIZE):
    real = logits[:, :real_vocab_size]
    if temperature <= 0.0:
        probs = softmax(real)
        toks = np.argmax(probs, axis=-1)
        return toks, probs[np.arange(len(toks)), toks]
    scaled = real / temperature
    if top_k is not None and 0 < top_k < real_vocab_size:
        cutoff = np.partition(scaled, -top_k, axis=-1)[:, -top_k : -top_k + 1]
        scaled = np.where(scaled < cutoff, -np.inf, scaled)
    probs = softmax(scaled)
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    toks = np.argmax(cdf >= (rng or np.random.default_rng()).random((len(probs), 1)), axis=-1)
    return toks, probs[np.arange(len(toks)), toks]


def _unmask_step(x_view, logits, masked, steps_left, temperature, top_k, rng, real_vocab):
    pred, conf = sample_tokens(logits, temperature, top_k, rng, real_vocab)
    k = len(masked) if steps_left == 1 else min(len(masked), max(1, math.ceil(len(masked) / steps_left)))
    chosen = masked[np.argsort(conf[masked])[-k:]]
    x_view[chosen] = pred[chosen]


def generate_mdlm(params, cfg, seq_len=64, steps=32, prompt_ids=None, suffix_ids=None,
                  temperature=0.8, top_k=50, rng=None, on_step=None):
    """Confidence-based parallel unmasking (used for both MDLM and bidirectional infill)."""
    mask_id, real_vocab = cfg.get("mask_id", MASK_ID), cfg.get("real_vocab_size", REAL_VOCAB_SIZE)
    x = np.full(seq_len, mask_id, dtype=np.int64)
    if prompt_ids is not None and len(prompt_ids):
        x[: len(prompt_ids)] = prompt_ids
    if suffix_ids is not None and len(suffix_ids):
        x[seq_len - len(suffix_ids) :] = suffix_ids
    for step in range(steps):
        masked = np.flatnonzero(x == mask_id)
        if len(masked) == 0:
            break
        logits = diffusion_gpt_forward(x, params, cfg, t=float(np.clip(len(masked) / seq_len, EVAL_EPS, 1.0)))
        _unmask_step(x, logits, masked, steps - step, temperature, top_k, rng, real_vocab)
        if on_step is not None:
            on_step(step + 1, steps, x.copy())
    return x


def generate_block(params, cfg, num_blocks=4, block_size=16, steps_per_block=8, prompt_ids=None,
                   temperature=0.8, top_k=50, rng=None, on_block=None):
    """Block-by-block diffusion conditioned on clean earlier blocks."""
    mask_id, real_vocab = cfg.get("mask_id", MASK_ID), cfg.get("real_vocab_size", REAL_VOCAB_SIZE)
    total_len = num_blocks * block_size
    x_clean, x_noisy = np.zeros(total_len, dtype=np.int64), np.full(total_len, mask_id, dtype=np.int64)
    start_blk = 0
    if prompt_ids is not None and len(prompt_ids):
        p = np.asarray(prompt_ids[:total_len], dtype=np.int64)
        full = (len(p) // block_size) * block_size
        x_clean[:full], x_noisy[: len(p)], start_blk = p[:full], p, full // block_size
    for blk in range(start_blk, num_blocks):
        b0, b1 = blk * block_size, (blk + 1) * block_size
        for step in range(steps_per_block):
            masked = np.flatnonzero(x_noisy[b0:b1] == mask_id)
            if len(masked) == 0:
                break
            t_blocks = np.full(blk + 1, EVAL_EPS, dtype=np.float32)
            t_blocks[blk] = float(np.clip(len(masked) / block_size, EVAL_EPS, 1.0))
            logits = diffusion_gpt_forward(x_noisy[:b1], params, cfg, x_clean=x_clean[:b1], block_size=block_size, t=t_blocks)
            _unmask_step(x_noisy[b0:b1], logits[b0:b1], masked, steps_per_block - step, temperature, top_k, rng, real_vocab)
        x_clean[b0:b1] = x_noisy[b0:b1]
        if on_block is not None:
            on_block(blk + 1, num_blocks, x_clean[:b1].copy())
    return x_clean


def main():
    p = argparse.ArgumentParser(description="Pure-NumPy Diffusion-NanoGPT inference (picoGPT-style).")
    p.add_argument("--weights", required=True)
    p.add_argument("--mode", choices=("mdlm", "block", "infill"), default="mdlm")
    p.add_argument("--prompt", default="")
    p.add_argument("--prefix", default="")
    p.add_argument("--suffix", default="")
    p.add_argument("--mask-len", type=int, default=24)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    params, cfg = load_weights(a.weights)
    enc, rng = get_encoder(mask_id=cfg.get("mask_id", MASK_ID)), np.random.default_rng(a.seed)
    if a.mode == "mdlm":
        out = generate_mdlm(params, cfg, a.seq_len, a.steps, enc.encode(a.prompt) if a.prompt else None, None, a.temperature, a.top_k, rng)
        print(enc.decode(out))
    elif a.mode == "block":
        out = generate_block(params, cfg, a.num_blocks, a.block_size, a.steps, enc.encode(a.prompt) if a.prompt else None, a.temperature, a.top_k, rng)
        print(enc.decode(out))
    else:
        pre, suf = enc.encode(a.prefix), enc.encode(a.suffix)
        show = lambda s, n, x: print(f"[step {s:02d}/{n:02d}] {enc.decode(x)}")
        generate_mdlm(params, cfg, len(pre) + a.mask_len + len(suf), a.steps, pre, suf, a.temperature, a.top_k, rng, on_step=show)


if __name__ == "__main__":
    main()
