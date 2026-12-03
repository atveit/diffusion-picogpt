# `diffusion-picogpt` — Lean 4 Port (Formally Verified BD3-LM + Executable Inference)

A zero-dependency **Lean 4.36** (`stdlib` only) implementation of `DiffusionGPT` (MDLM & BD3-LM Block Diffusion) combining:

1. **Part 1 — Machine-Checked Formal Proofs (`0` `sorry`, constructive axioms only):**
   Formalizes the exact vectorized BD3-LM attention predicate `bd3Allows (L B q k : Nat) : Bool` matching `diffusion_nanogpt/attention.py` and `diffusion_picogpt.py`, and proves leak-freedom, reflexivity, transitivity, and arbitrary-depth multi-layer isolation.
2. **Part 2 — Compact Native Executable Inference (`FloatArray`):**
   Self-contained `DPIC` v1 `.bin` weight loader (`fp32` via IEEE-754 `Float.ofBits` decoder and per-row symmetric `int8` dequantization), pure-stdlib JSON parser, exact `DiffusionGPT` forward pass (`rmsNorm`, half-truncated `applyRope`, fused QKV + QK-Norm + symmetric `value_embeds` / `ve_lamb`, ReLU² MLP, symmetric U-Net skips, `lm_head` + softcap `15 * x / sqrt(x^2 + 225)`), and confidence-based parallel unmasking samplers (`sampleMdlm` / `sampleBlock`). Crucially, the runtime attention loop directly invokes the formally verified `bd3Allows` predicate.

## Machine-Checked Theorems (`DiffusionPicoGPT.lean`)

| Theorem | Formal Statement | Guarantee |
| :--- | :--- | :--- |
| `bd3_no_future_clean_leakage` | `q < L → k ≥ L → (k - L) / B ≥ q / B → bd3Allows L B q k = false` | Noisy queries never see same-block or future clean tokens |
| `bd3_no_cross_block_noisy_leakage` | `q < L → k < L → k / B ≠ q / B → bd3Allows L B q k = false` | Noisy queries never cross noisy block boundaries |
| `bd3_clean_never_sees_noisy` | `q ≥ L → k < L → bd3Allows L B q k = false` | Clean stream is completely isolated from noisy tokens |
| `bd3_noisy_block_reflexive` | `q < L → bd3Allows L B q q = true` | Every noisy token attends to itself (non-empty softmax row) |
| `bd3_clean_block_causal` | `q ≥ L → k ≥ L → (k - L) / B > (q - L) / B → bd3Allows L B q k = false` | Clean stream is strictly block-causal |
| `bd3_always_reflexive` | `bd3Allows L B q q = true` | No empty softmax row for any position `q` |
| `bd3_transitive` | `bd3Allows L B q m = true → bd3Allows L B m k = true → bd3Allows L B q k = true` | Attention reachability forms a preorder |
| `bd3_multilayer_isolation` | `Bd3Reaches L B d q k → bd3Allows L B q k = true` | 0.0 leakage across any Transformer depth `d` by induction |

All 8 theorems type-check with **zero `sorry`** and depend only on standard Lean axioms (`propext`, `Quot.sound` — not even `Classical.choice`).

## Build & Run

Requires Lean `4.36.0` / Lake (zero external packages).

```bash
# Type-check all formal proofs and compile native executable
lake build

# Verify exact parity against test_reference.json (fp32 and int8)
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_fp32.bin --verify ../test_reference.json
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_int8.bin --verify ../test_reference.json

# Run single forward passes (MDLM / Block Diffusion)
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_fp32.bin --mdlm
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_fp32.bin --block

# Run parallel unmasking samplers
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_fp32.bin --sample-mdlm
./.lake/build/bin/DiffusionPicoGPT ../test_tiny_fp32.bin --sample-block
```

## Verified Numerical Parity

| Checkpoint | Comparison | MDLM `max_abs_diff` | Block `max_abs_diff` | Argmax Match |
| :--- | :--- | :---: | :---: | :---: |
| `test_tiny_fp32.bin` | vs `test_reference.json` (fp32) | `3.29e-7` | `2.19e-7` | `8/8` (MDLM & Block) |
| `test_tiny_int8.bin` | vs Python `diffusion_picogpt.py` (int8) | `6.00e-7` | `6.41e-7` | `8/8` (MDLM & Block) |
| `test_tiny_int8.bin` | vs `test_reference.json` (fp32 ref) | `1.20e-2` | `1.18e-2` | `8/8` (MDLM & Block) |
