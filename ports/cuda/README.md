# CUDA C++ Port (`diffusion-picogpt`)

Zero-dependency single-file CUDA C++ implementation of Diffusion-NanoGPT (MDLM bidirectional diffusion + BD3-LM Block Diffusion), with handwritten CUDA kernels (`embed_gather`, `rms_norm`, `matmul_t`, `split_qkv_ve`, `rope`, Flash-style online-softmax `bd3_attention`, `relu_sq`, `softcap`).

Supports both `fp32` and `int8` per-row quantized `DPIC` `.bin` weights.

## Build & Run

```bash
nvcc -O3 diffusion_picogpt.cu -o diffusion_picogpt

# Verify exact numerical parity against test_reference.json
./diffusion_picogpt --weights ../test_tiny_fp32.bin --verify ../test_reference.json
./diffusion_picogpt --weights ../test_tiny_int8.bin --verify ../test_reference.json

# Generate token IDs (MDLM or Block Diffusion)
./diffusion_picogpt --weights ../test_tiny_fp32.bin --mode mdlm --seq-len 16 --steps 8 --temperature 0.0
./diffusion_picogpt --weights ../test_tiny_fp32.bin --mode block --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0
```
