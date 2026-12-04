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

## Multi-Language Ports (`ports/`) — 11 / 11 Verified

Every port under [`ports/`](ports/) is a self-contained single file with **zero external dependencies**, loading the exact same 4-byte-aligned [`DPIC` v1 `.bin` format](ports/BINARY_FORMAT.md) (`fp32` and per-row `int8`). All 11 languages were verified on `test_tiny_*.bin` (tiny parity) **and** executed live on the full **278M-param `weights/block_b16_int8.bin`** (21-token masked infilling on an **Apple M2 Max, 12-core, 32 GB RAM**, and **NVIDIA H100 SXM5** for CUDA):

| Language | Path | `fp32` Parity (`MDLM` / `Block`) | 278M Live Wall Time (Apple M2 Max / H100) | Verified Runtime |
| :--- | :--- | :---: | :---: | :--- |
| **Mojo** *(SIMD + parallel + fused `int8`)* | [`ports/mojo/`](ports/mojo/) | `2.38e-07` / `2.38e-07` | **~0.028 s/step** · **0.39 s** *(1-step)* · **0.56 s** *(8-step total, incl. load!)* | Mojo `0.25.7` (`mojo build`, zero deps) |
| **Python (NumPy)** | [`diffusion_picogpt.py`](diffusion_picogpt.py) | `1.79e-06` / `1.67e-06` | **0.064 s** *(1-pass)* · **0.22 s** *(4-step)* · **0.87 s** *(8-step total, Accelerate BLAS)* | Python 3.12 + NumPy (0 PyTorch) |
| **CUDA C++** | [`ports/cuda/`](ports/cuda/) | `3.58e-07` / `3.58e-07` | **4.04 s** *(2 blocks = 32 tok, load+init on H100)* | `nvcc` CUDA 13.0 (**NVIDIA H100**) |
| **C99** | [`ports/c/`](ports/c/) | `3.62e-07` / `3.56e-07` | **2.95 s** *(1-step)* · **11.60 s** *(4-step, 1 thread)* | Apple Clang 17 (`-O3 -march=native`) |
| **Rust** | [`ports/rust/`](ports/rust/) | `3.58e-07` / `3.58e-07` | **2.98 s** *(1-step)* · **11.60 s** *(4-step, 1 thread)* | `rustc 1.86.0 -O` (0 warnings) |
| **Swift 6** | [`ports/swift/`](ports/swift/) | `3.62e-07` / `3.56e-07` | **3.39 s** *(1-step)* · **13.07 s** *(4-step, 1 thread)* | Swift 6.2.1 (`-O`, 0 warnings) |
| **C# (.NET 9)** | [`ports/csharp/`](ports/csharp/) | `3.58e-07` / `3.58e-07` | **~3.4 s/step** · **27.43 s** *(8-step, 1 thread)* | `.NET 9.0.107` (`Release`) |
| **Kotlin (JVM)** | [`ports/kotlin/`](ports/kotlin/) | `3.58e-07` / `3.58e-07` | **3.95 s** *(1-step)* · **13.36 s** *(4-step, 1 thread)* | `kotlinc 2.5.0` / OpenJDK 27 |
| **Go** | [`ports/go/`](ports/go/) | `3.62e-07` / `3.56e-07` | **4.42 s** *(1-step)* · **17.71 s** *(4-step, 1 thread)* | `go build` (zero deps) |
| **TypeScript** | [`ports/typescript/`](ports/typescript/) | `3.58e-07` / `2.38e-07` | **~4.4 s/step** · **35.15 s** *(8-step, 1 thread)* | Node v25.9.0 (native TS) |
| **Lean 4** *(+ 8 proofs)* | [`ports/lean4/`](ports/lean4/) | `3.29e-07` / `2.19e-07` | **32.07 s** *(1-pass 278M, pure `FloatArray`, `4.4e-6` diff)* | Lean 4.36.0 (`lake build`, 0 `sorry`) |

*(Our Mojo port demonstrates native zero-dependency SIMD + `parallelize` + zero-copy fused `int8` matmul — beating multi-threaded Apple Accelerate BLAS in NumPy at **~28 ms/step** and **0.56 s** for full 8-step 278M infilling including weight load! The other CPU ports intentionally keep simple single-threaded loops for readability; all 11 runtimes achieved **21/21 exact token match** against Python on the 278M checkpoint.)*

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
