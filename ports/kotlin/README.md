# Kotlin (JVM) Port (`diffusion-picogpt`)

Zero-dependency single-file Kotlin JVM implementation of Diffusion-NanoGPT (MDLM bidirectional diffusion + BD3-LM Block Diffusion), using `ByteBuffer.order(ByteOrder.LITTLE_ENDIAN)` and standard library primitives.

Supports both `fp32` and `int8` per-row quantized `DPIC` `.bin` weights.

## Build & Run

```bash
kotlinc DiffusionPicoGPT.kt -include-runtime -d diffusion_picogpt.jar

# Verify exact numerical parity against test_reference.json
java -jar diffusion_picogpt.jar --weights ../test_tiny_fp32.bin --verify ../test_reference.json
java -jar diffusion_picogpt.jar --weights ../test_tiny_int8.bin --verify ../test_reference.json

# Generate token IDs (MDLM or Block Diffusion)
java -jar diffusion_picogpt.jar --weights ../test_tiny_fp32.bin --mode mdlm --seq-len 16 --steps 8 --temperature 0.0
java -jar diffusion_picogpt.jar --weights ../test_tiny_fp32.bin --mode block --num-blocks 2 --block-size 4 --steps 4 --temperature 0.0
```
