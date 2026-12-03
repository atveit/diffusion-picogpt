# diffusion-picogpt

<p align="center">
  <img src="tools/banner.jpg" width="680" alt="diffusion-picogpt — minimal text diffusion inference in pure NumPy, Lean 4, and 10 languages" />
</p>

A minimal, readable inference implementation of **Diffusion-NanoGPT** (Masked Diffusion + Block Diffusion LM) inspired by Jay Mody's [picoGPT](https://github.com/jaymody/picoGPT) — with **zero PyTorch dependency** in Python/NumPy, a flagship **Lean 4** implementation with **machine-checked non-leakage proofs**, and **9 additional single-file language ports** all reading the exact same `DPIC` `.bin` weight file.

Trained weights (`weights/block_b16_int8.bin`, 267 MB via Git LFS) come directly from our 8×H100 [Diffusion-NanoGPT](https://github.com/atveit/diffusion-nanogpt) Track 1 Block Diffusion ($B=16$) baseline (`278M` params, `4.062` FineWeb val NELBO, trained in `264 s` on 8×H100 SXM5).

---

## Quickstart (Pure NumPy — Runs on CPU in ~4 Seconds)

```bash
git lfs pull
pip install numpy tiktoken  # tiktoken is optional; pure-Python encoder.py fallback is included

# Bidirectional fill-in-the-middle infilling on CPU:
python3 diffusion_picogpt.py \
  --weights weights/block_b16_int8.bin \
  --mode infill \
  --prefix "The new album is interesting, but" \
  --suffix "for anyone looking to listen." \
  --mask-len 12 --steps 6 --temperature 0.7 --seed 42
```

Example live output on Apple Silicon CPU (zero PyTorch, zero GPU):
```text
[step 01/06] The new album is interesting, but it[MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK][MASK]for anyone looking to listen.
[step 03/06] The new album is interesting, but it’s not to[MASK][MASK][MASK][MASK][MASK][MASK]for anyone looking to listen.
[step 05/06] The new album is interesting, but it’s not to be[MASK] a[MASK] album—for anyone looking to listen.
[step 06/06] The new album is interesting, but it’s not to be like a new album—for anyone looking to listen.
```

---

## Flagship Formal Port: Lean 4 (`ports/lean4/`)

[`ports/lean4/DiffusionPicoGPT.lean`](ports/lean4/DiffusionPicoGPT.lean) implements **both** native-compiled `FloatArray` inference (`lake build`) **and** **8 machine-checked Lean 4.36 theorems** (zero `sorry`, purely constructive — not even `Classical.choice`) directly over the `bd3Allows` attention predicate executed at runtime:

```lean
def bd3Allows (L B q k : Nat) : Bool :=
  if q < L then
    if k < L then decide (k / B = q / B)
    else decide ((k - L) / B < q / B)
  else
    if k < L then false
    else decide ((k - L) / B ≤ (q - L) / B)

theorem bd3_no_future_clean_leakage (L B q k : Nat)
    (hq : q < L) (hk : k ≥ L) (h : (k - L) / B ≥ q / B) :
    bd3Allows L B q k = false := by
  simp [bd3Allows, hq, Nat.not_lt.mpr hk]; omega

theorem bd3_transitive (L B q m k : Nat)
    (hqm : bd3Allows L B q m = true) (hmk : bd3Allows L B m k = true) :
    bd3Allows L B q k = true := by
  by_cases hq : q < L <;> by_cases hm : m < L <;> by_cases hk : k < L <;>
    simp [bd3Allows, hq, hm, hk] at hqm hmk ⊢ <;> omega

inductive Bd3Reaches (L B : Nat) : Nat → Nat → Nat → Prop where
  | zero (q : Nat) : Bd3Reaches L B 0 q q
  | step {d q m k : Nat} :
      bd3Allows L B q m = true → Bd3Reaches L B d m k → Bd3Reaches L B (d + 1) q k

/-- Arbitrary-depth multi-layer isolation: rules out indirect multi-hop leakage across d layers. -/
theorem bd3_multilayer_isolation (L B d q k : Nat)
    (hr : Bd3Reaches L B d q k) :
    bd3Allows L B q k = true := by
  induction hr with
  | zero q => exact bd3_always_reflexive L B q
  | step hqm _ ih => exact bd3_transitive L B _ _ _ hqm ih
```

And the identical BD3-LM attention mask in 3 lines of pure NumPy ([`diffusion_picogpt.py`](diffusion_picogpt.py)):

```python
def build_block_mask(seq_len, block_size):
    b = np.arange(seq_len) // block_size
    bq, bk = b[:, None], b[None, :]
    return np.block([[bq == bk, bk < bq], [np.zeros((seq_len, seq_len), dtype=bool), bk <= bq]])
```

---

## Multi-Language Ports (`ports/`)

Every port under [`ports/`](ports/) is a self-contained single file with **zero external dependencies**, loading the exact same 4-byte-aligned [`DPIC` v1 `.bin` format](ports/BINARY_FORMAT.md) (`fp32` and per-row `int8`) and verified numerically against PyTorch `DiffusionGPT`:

| Language | Path | `fp32` MDLM `max_abs_diff` | `fp32` Block `max_abs_diff` | `fp32` & `int8` Argmax | Verified Runtime |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Python (NumPy)** | [`diffusion_picogpt.py`](diffusion_picogpt.py) | `1.79e-06` | `1.67e-06` | **8/8** | Python 3.12 + NumPy (zero PyTorch) |
| **Lean 4** *(+ 8 proofs)* | [`ports/lean4/`](ports/lean4/) | `3.29e-07` | `2.19e-07` | **8/8** | Lean 4.36.0 (`lake build`, 0 `sorry`) |
| **CUDA C++** | [`ports/cuda/`](ports/cuda/) | `3.58e-07` | `3.58e-07` | **8/8** | `nvcc` CUDA 13.0 on **NVIDIA H100 SXM5** |
| **C99** | [`ports/c/`](ports/c/) | `3.62e-07` | `3.56e-07` | **8/8** | Apple Clang 17 (`-O3 -Wall -Wextra`) |
| **Rust** | [`ports/rust/`](ports/rust/) | `3.58e-07` | `3.58e-07` | **8/8** | `rustc 1.86.0 -O` (0 warnings) |
| **Swift 6** | [`ports/swift/`](ports/swift/) | `3.62e-07` | `3.56e-07` | **8/8** | Swift 6.2.1 (`-O`, 0 warnings) |
| **Go** | [`ports/go/`](ports/go/) | `3.62e-07` | `3.56e-07` | **8/8** | `go build` (zero deps) |
| **TypeScript** | [`ports/typescript/`](ports/typescript/) | `3.58e-07` | `2.38e-07` | **8/8** | Node v25.9.0 (native TS) |
| **C# (.NET 9)** | [`ports/csharp/`](ports/csharp/) | `3.58e-07` | `3.58e-07` | **8/8** | `.NET 9.0.107` |
| **Mojo** | [`ports/mojo/`](ports/mojo/) | `3.58e-07` | `4.77e-07` | **8/8** | Mojo `0.25.7` |
| **Kotlin (JVM)** | [`ports/kotlin/`](ports/kotlin/) | — | — | — | Pure JVM single-file source |

---

## Exporting Your Own Checkpoints

```bash
# Export a Diffusion-NanoGPT PyTorch checkpoint to unified DPIC .bin (int8, ~267 MB)
python3 tools/export_weights.py path/to/checkpoint.pt --format bin --quant int8 --out weights/model.bin

# Or export compressed .npz (int4 ~119 MB / int8 ~235 MB)
python3 tools/export_weights.py path/to/checkpoint.pt --format npz --quant int4 --out weights/model.npz
```

## Verification

```bash
python3 tools/test_parity.py
```

## License

MIT — Copyright (c) 2026 Amund Tveit.
