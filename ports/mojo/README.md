# Mojo Port (`diffusion-picogpt`)

Zero-dependency single-file Mojo (`0.25.7`) implementation of Diffusion-NanoGPT (MDLM bidirectional diffusion + BD3-LM Block Diffusion).

Supports both `fp32` and `int8` per-row quantized `DPIC` `.bin` weights.

## Run

```bash
# Verify exact numerical parity against test_reference.json
mojo run diffusion_picogpt.mojo --weights ../test_tiny_fp32.bin --verify ../test_reference.json
mojo run diffusion_picogpt.mojo --weights ../test_tiny_int8.bin --verify ../test_reference.json

# Generate token IDs (MDLM or Block Diffusion)
mojo run diffusion_picogpt.mojo --weights ../test_tiny_fp32.bin --mode mdlm --seq-len 16 --steps 8 --temperature 0.0
mojo run diffusion_picogpt.mojo --weights ../test_tiny_fp32.bin --mode block --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0

# Optional AOT native binary build
mojo build diffusion_picogpt.mojo -o diffusion_picogpt
./diffusion_picogpt --weights ../test_tiny_fp32.bin --verify ../test_reference.json
```
