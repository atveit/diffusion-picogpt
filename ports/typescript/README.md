# TypeScript Port (`diffusion-picogpt`)

Zero-dependency single-file TypeScript implementation of Diffusion-NanoGPT (MDLM bidirectional diffusion + BD3-LM Block Diffusion), using only `Float32Array`, `DataView`, and `node:fs`.

Supports both `fp32` and `int8` per-row quantized `DPIC` `.bin` weights.

## Run (Node 22.18+ / Node 25+ native TypeScript)

```bash
# Verify exact numerical parity against test_reference.json
node diffusion_picogpt.ts --weights ../test_tiny_fp32.bin --verify ../test_reference.json
node diffusion_picogpt.ts --weights ../test_tiny_int8.bin --verify ../test_reference.json

# Generate token IDs (MDLM or Block Diffusion)
node diffusion_picogpt.ts --weights ../test_tiny_fp32.bin --mode mdlm --seq-len 16 --steps 8 --temperature 0.0
node diffusion_picogpt.ts --weights ../test_tiny_fp32.bin --mode block --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0
```
