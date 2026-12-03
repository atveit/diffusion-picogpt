# `diffusion-picogpt` — C99 Port

Zero-dependency single-file C99 inference engine for Diffusion-NanoGPT (`fp32` and per-row `int8` `DPIC` `.bin` weights, MDLM bidirectional diffusion, BD3-LM Block Diffusion, and confidence-based parallel unmasking).

## Build

```bash
clang -O3 -march=native diffusion_picogpt.c -lm -o diffusion_picogpt
```

## Usage

```bash
# Single forward pass (MDLM)
./diffusion_picogpt --weights ../test_tiny_fp32.bin --mode forward \
  --tokens 5,62,12,62,23,31,62,7

# Single forward pass (BD3-LM Block Diffusion)
./diffusion_picogpt --weights ../test_tiny_fp32.bin --mode forward \
  --tokens 5,62,12,62,23,31,62,7 --clean-tokens 5,9,12,14,23,31,40,7 --block-size 4

# MDLM generation (confidence-based parallel unmasking)
./diffusion_picogpt --weights ../test_tiny_int8.bin --mode mdlm \
  --seq-len 16 --steps 8 --temperature 0.8 --top-k 20 --seed 42

# Block Diffusion generation
./diffusion_picogpt --weights ../test_tiny_int8.bin --mode block \
  --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0
```
