# `DPIC` Binary Weight Format (v1)

All multi-language ports under `ports/` read the same dead-simple, 4-byte-aligned little-endian `.bin` format produced by `export_weights.py --format bin`:

```text
Offset                 Field        Type / Notes
---------------------------------------------------------------------------
0..4                   magic        ASCII "DPIC"
4..8                   version      uint32 = 1
8..12                  quant_mode   uint32 (0 = fp32, 1 = int8 per-row)
12..16                 config_len   uint32 (UTF-8 JSON byte length)
16..16+config_len      config       UTF-8 JSON config dictionary
pad to 4-byte boundary              0x00 bytes
+0..4                  n_tensors    uint32

Repeated n_tensors times:
  name_len             uint32
  name                 UTF-8 bytes, padded to 4-byte boundary with 0x00
  ndim                 uint32
  shape[0..ndim]       ndim × uint32
  dtype                uint32 (0 = float32, 1 = int8 per-row symmetric)
  if dtype == 0:
    data               prod(shape) × float32 (little-endian)
  if dtype == 1 (always 2D [rows, cols]):
    scales             rows × float32 (little-endian)
    qdata              rows * cols × int8, padded to 4-byte boundary
    dequant:           W[r, c] = float32(qdata[r, c]) * scales[r]
```

## Exact Forward-Pass Math (Identical Across All Ports)

- `rms_norm(x, g)` = `x / sqrt(mean(x^2, axis=-1) + 1e-6) * g` (when `g` is omitted for QK-norm, `g = 1`)
- Half-truncated RoPE (`head_dim = D`, `half_rot = D / 4`):
  - `angular_freq[i] = (1/1024)^(i / (half_rot - 1))` for `0 <= i < half_rot` (or `1.0` if `half_rot == 1`), `0.0` for `half_rot <= i < D/2`.
  - Split `x` into `(x1, x2)` of size `D/2`: `y1 = x1 * cos(pos * freq) + x2 * sin(pos * freq)`, `y2 = -x1 * sin(pos * freq) + x2 * cos(pos * freq)`.
- Attention (`attn_scale = 0.12` if `head_dim == 128` else `1 / sqrt(head_dim)`):
  - Fused `qkv = x @ qkv.weight.T`, split into `q, k, v` of shape `(T, H, D)`.
  - If layer has value embedding (`i < num_ve` or `i >= num_layers - num_ve`): `v = (1 - ve_lamb) * v + ve_lamb * ve`.
  - Apply `rms_norm` to `q` and `k` (no gain), then RoPE with `positions` (`[0..L-1]` for MDLM, `[0..L-1, 0..L-1]` for BD3-LM).
  - MDLM: full bidirectional softmax attention. BD3-LM (`2L`): noisy block `b` attends to noisy block `b` and clean blocks `< b`; clean block `b` attends to clean blocks `<= b`.
- MLP: `relu(x @ fc.weight.T)^2 @ proj.weight.T`.
- Symmetric U-Net skips: save encoder output `x` after layer `i < num_layers // 2`; before decoder layer `i >= num_layers - num_skips`, `x = x + skip_weights[i - decoder_start] * skips.pop()`.
- Output logits: `logits = norm_out(x) @ lm_head.weight.T`, softcap `15 * logits / sqrt(logits^2 + 225)`.
