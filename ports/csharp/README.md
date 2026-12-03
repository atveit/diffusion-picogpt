# C# (.NET 9) Port (`diffusion-picogpt`)

Zero-dependency single-file .NET 9 C# implementation of Diffusion-NanoGPT (MDLM bidirectional diffusion + BD3-LM Block Diffusion).

Supports both `fp32` and `int8` per-row quantized `DPIC` `.bin` weights.

## Build & Run

```bash
# Verify exact numerical parity against test_reference.json
dotnet run -c Release -- --weights ../test_tiny_fp32.bin --verify ../test_reference.json
dotnet run -c Release -- --weights ../test_tiny_int8.bin --verify ../test_reference.json

# Generate token IDs (MDLM or Block Diffusion)
dotnet run -c Release -- --weights ../test_tiny_fp32.bin --mode mdlm --seq-len 16 --steps 8 --temperature 0.0
dotnet run -c Release -- --weights ../test_tiny_fp32.bin --mode block --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0
```
