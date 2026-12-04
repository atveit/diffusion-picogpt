# diffusion-picogpt: Zero-dependency Mojo 0.25.7 port for Diffusion-NanoGPT
# Supports MDLM bidirectional diffusion, BD3-LM Block Diffusion, and fp32 / int8 DPIC .bin weights.
# Usage: mojo run diffusion_picogpt.mojo --weights ../test_tiny_fp32.bin --verify ../test_reference.json

from algorithm import parallelize
from collections import Dict, List
from math import cos, exp, log, sin, sqrt
from memory import UnsafePointer, bitcast
from sys import argv
from sys.info import simd_width_of

alias RMS_EPS: Float32 = 1.1920929e-7
alias EVAL_EPS: Float32 = 1e-3
alias NEG_INF: Float32 = -1e30
alias SIMD_W: Int = simd_width_of[DType.float32]()
alias SIMD_W2: Int = SIMD_W * 2


@fieldwise_init
struct ModelConfig(Copyable, Movable):
    var vocab_size: Int
    var real_vocab_size: Int
    var mask_id: Int
    var num_layers: Int
    var model_dim: Int
    var num_heads: Int
    var head_dim: Int
    var logit_softcap: Float32
    var use_unet_skips: Bool
    var use_value_embeds: Bool
    var use_time_cond: Bool
    var has_attn_scale: Bool
    var attn_scale: Float32


@fieldwise_init
struct Tensor(Copyable, Movable):
    var shape: List[Int]
    var is_int8: Bool
    var data: List[Float32]
    var scales_off: Int
    var q_off: Int


@fieldwise_init
struct Model(Copyable, Movable):
    var cfg: ModelConfig
    var buf: List[UInt8]
    var tensors: Dict[String, Tensor]


fn align4(off: Int) -> Int:
    return (off + 3) & ~3


fn read_u32_le(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


fn read_f32_le(buf: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](read_u32_le(buf, off))


fn slice_str(buf: List[UInt8], start: Int, length: Int) -> String:
    var out = List[UInt8](capacity=length)
    for i in range(length):
        out.append(buf[start + i])
    return String(bytes=out)


# --- Minimal zero-dep JSON extractors ---


fn json_find_value(s: String, key: String) -> Int:
    var pat = '"' + key + '"'
    var pos = s.find(pat)
    if pos < 0:
        return -1
    var bytes = s.as_bytes()
    var i = pos + len(pat)
    var n = len(bytes)
    while i < n and bytes[i] != ord(":"):
        i += 1
    i += 1
    while i < n and (bytes[i] == ord(" ") or bytes[i] == ord("\t") or bytes[i] == ord("\n") or bytes[i] == ord("\r")):
        i += 1
    return i


fn json_token_at(s: String, start: Int) -> String:
    var bytes = s.as_bytes()
    var n = len(bytes)
    var i = start
    while i < n:
        var c = bytes[i]
        if c == ord(",") or c == ord("}") or c == ord("]") or c == ord(" ") or c == ord("\n") or c == ord("\r"):
            break
        i += 1
    var tmp = List[UInt8](capacity=i - start)
    for k in range(start, i):
        tmp.append(bytes[k])
    return String(bytes=tmp)


fn json_int(s: String, key: String, default: Int) raises -> Int:
    var idx = json_find_value(s, key)
    if idx < 0:
        return default
    var tok = json_token_at(s, idx)
    if tok == "null" or len(tok) == 0:
        return default
    return Int(tok)


fn json_float(s: String, key: String, default: Float32) raises -> Float32:
    var idx = json_find_value(s, key)
    if idx < 0:
        return default
    var tok = json_token_at(s, idx)
    if tok == "null" or len(tok) == 0:
        return default
    return Float32(Float64(tok))


fn json_has_number(s: String, key: String) -> Bool:
    var idx = json_find_value(s, key)
    if idx < 0:
        return False
    var tok = json_token_at(s, idx)
    return len(tok) > 0 and tok != "null"


fn json_bool(s: String, key: String, default: Bool) -> Bool:
    var idx = json_find_value(s, key)
    if idx < 0:
        return default
    var tok = json_token_at(s, idx)
    if tok == "true":
        return True
    if tok == "false":
        return False
    return default


fn json_int_list(s: String, key: String) raises -> List[Int]:
    var out = List[Int]()
    var idx = json_find_value(s, key)
    if idx < 0:
        return out^
    var bytes = s.as_bytes()
    var n = len(bytes)
    if bytes[idx] != ord("["):
        return out^
    var i = idx + 1
    while i < n and bytes[i] != ord("]"):
        while i < n and (bytes[i] == ord(" ") or bytes[i] == ord(",") or bytes[i] == ord("\n") or bytes[i] == ord("\r")):
            i += 1
        if i >= n or bytes[i] == ord("]"):
            break
        var tok = json_token_at(s, i)
        out.append(Int(tok))
        i += len(tok)
    return out^


fn json_float_list(s: String, key: String) raises -> List[Float32]:
    var out = List[Float32]()
    var idx = json_find_value(s, key)
    if idx < 0:
        return out^
    var bytes = s.as_bytes()
    var n = len(bytes)
    if bytes[idx] != ord("["):
        return out^
    var i = idx + 1
    while i < n and bytes[i] != ord("]"):
        while i < n and (bytes[i] == ord(" ") or bytes[i] == ord(",") or bytes[i] == ord("\n") or bytes[i] == ord("\r")):
            i += 1
        if i >= n or bytes[i] == ord("]"):
            break
        var tok = json_token_at(s, i)
        out.append(Float32(Float64(tok)))
        i += len(tok)
    return out^


# --- DPIC Loader ---


fn load_dpic(path: String) raises -> Model:
    var buf: List[UInt8]
    with open(path, "r") as f:
        buf = f.read_bytes()

    var off = 0
    var magic = slice_str(buf, 0, 4)
    if magic != "DPIC":
        raise Error("Invalid DPIC magic: " + magic)
    off += 4
    var version = Int(read_u32_le(buf, off))
    off += 4
    if version != 1:
        raise Error("Unsupported DPIC version")
    off += 4  # quant_mode
    var cfg_len = Int(read_u32_le(buf, off))
    off += 4
    var cfg_json = slice_str(buf, off, cfg_len)
    off = align4(off + cfg_len)

    var cfg = ModelConfig(
        vocab_size=json_int(cfg_json, "vocab_size", 50304),
        real_vocab_size=json_int(cfg_json, "real_vocab_size", 50257),
        mask_id=json_int(cfg_json, "mask_id", 50257),
        num_layers=json_int(cfg_json, "num_layers", 12),
        model_dim=json_int(cfg_json, "model_dim", 768),
        num_heads=json_int(cfg_json, "num_heads", 6),
        head_dim=json_int(cfg_json, "head_dim", 128),
        logit_softcap=json_float(cfg_json, "logit_softcap", 15.0),
        use_unet_skips=json_bool(cfg_json, "use_unet_skips", True),
        use_value_embeds=json_bool(cfg_json, "use_value_embeds", True),
        use_time_cond=json_bool(cfg_json, "use_time_cond", False),
        has_attn_scale=json_has_number(cfg_json, "attn_scale"),
        attn_scale=json_float(cfg_json, "attn_scale", 0.0),
    )

    var n_tensors = Int(read_u32_le(buf, off))
    off += 4
    var tensors = Dict[String, Tensor]()

    for _ in range(n_tensors):
        var name_len = Int(read_u32_le(buf, off))
        off += 4
        var name = slice_str(buf, off, name_len)
        off = align4(off + name_len)

        var ndim = Int(read_u32_le(buf, off))
        off += 4
        var shape = List[Int](capacity=ndim)
        var numel = 1
        for _ in range(ndim):
            var dim = Int(read_u32_le(buf, off))
            off += 4
            shape.append(dim)
            numel *= dim

        var dtype = Int(read_u32_le(buf, off))
        off += 4
        var b_ptr = buf.unsafe_ptr()

        if dtype == 0:
            var data = List[Float32](unsafe_uninit_length=numel)
            var d_ptr = data.unsafe_ptr()
            var src_f32 = (b_ptr + off).bitcast[Float32]()
            for i in range(numel):
                d_ptr[i] = src_f32[i]
            off += numel * 4
            tensors[name] = Tensor(shape^, False, data^, 0, 0)
        elif dtype == 1:
            # Zero-copy int8 tensor: keep scales + int8 weights inside `buf` for fused int8 SIMD matmul
            var rows = shape[0]
            var scales_off = off
            off += rows * 4
            var q_off = off
            off = align4(off + numel)
            tensors[name] = Tensor(shape^, True, List[Float32](), scales_off, q_off)
        else:
            raise Error("Unsupported tensor dtype for " + name)

    return Model(cfg^, buf^, tensors^)


# --- Tensor Math Ops ---


fn rms_norm(x: List[Float32], rows: Int, dim: Int, gains: List[Float32], has_gains: Bool) -> List[Float32]:
    var out = List[Float32](length=rows * dim, fill=0.0)
    var xp = x.unsafe_ptr()
    var op = out.unsafe_ptr()
    var gp = gains.unsafe_ptr()
    var inv_dim = Float32(1.0) / Float32(dim)
    for r in range(rows):
        var base = r * dim
        var acc = SIMD[DType.float32, SIMD_W2](0.0)
        var i = 0
        while i + SIMD_W2 <= dim:
            var v = xp.load[width=SIMD_W2](base + i)
            acc += v * v
            i += SIMD_W2
        var ss = acc.reduce_add()
        while i < dim:
            var v = xp[base + i]
            ss += v * v
            i += 1
        var inv = Float32(1.0) / sqrt(ss * inv_dim + RMS_EPS)
        var inv_v = SIMD[DType.float32, SIMD_W2](inv)
        i = 0
        if has_gains:
            while i + SIMD_W2 <= dim:
                var v = xp.load[width=SIMD_W2](base + i)
                var g = gp.load[width=SIMD_W2](i)
                op.store[width=SIMD_W2](base + i, v * inv_v * g)
                i += SIMD_W2
            while i < dim:
                op[base + i] = xp[base + i] * inv * gp[i]
                i += 1
        else:
            while i + SIMD_W2 <= dim:
                var v = xp.load[width=SIMD_W2](base + i)
                op.store[width=SIMD_W2](base + i, v * inv_v)
                i += SIMD_W2
            while i < dim:
                op[base + i] = xp[base + i] * inv
                i += 1
    return out^


fn matmul_t(a: List[Float32], a_start: Int, w: List[Float32], m: Int, k: Int, n: Int) -> List[Float32]:
    # Computes A[m, k] @ W[n, k]^T -> Out[m, n] (FP32 weights)
    var out = List[Float32](unsafe_uninit_length=m * n)
    var ap = a.unsafe_ptr() + a_start
    var wp = w.unsafe_ptr()
    var op = out.unsafe_ptr()

    alias COL_TILE: Int = 32
    var n_tiles = (n + COL_TILE - 1) // COL_TILE

    @parameter
    fn compute_tile(tile_idx: Int):
        var j_start = tile_idx * COL_TILE
        var j_end = j_start + COL_TILE
        if j_end > n:
            j_end = n

        # 4 rows of A x 2 rows of W register-blocked SIMD micro-kernel
        var i = 0
        while i + 4 <= m:
            var a0_off = i * k
            var a1_off = (i + 1) * k
            var a2_off = (i + 2) * k
            var a3_off = (i + 3) * k
            var o0_off = i * n
            var o1_off = (i + 1) * n
            var o2_off = (i + 2) * n
            var o3_off = (i + 3) * n

            var j = j_start
            while j + 2 <= j_end:
                var w0_off = j * k
                var w1_off = (j + 1) * k
                var c00 = SIMD[DType.float32, SIMD_W2](0.0)
                var c01 = SIMD[DType.float32, SIMD_W2](0.0)
                var c10 = SIMD[DType.float32, SIMD_W2](0.0)
                var c11 = SIMD[DType.float32, SIMD_W2](0.0)
                var c20 = SIMD[DType.float32, SIMD_W2](0.0)
                var c21 = SIMD[DType.float32, SIMD_W2](0.0)
                var c30 = SIMD[DType.float32, SIMD_W2](0.0)
                var c31 = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    var w0 = wp.load[width=SIMD_W2](w0_off + p)
                    var w1 = wp.load[width=SIMD_W2](w1_off + p)
                    var a0 = ap.load[width=SIMD_W2](a0_off + p)
                    var a1 = ap.load[width=SIMD_W2](a1_off + p)
                    var a2 = ap.load[width=SIMD_W2](a2_off + p)
                    var a3 = ap.load[width=SIMD_W2](a3_off + p)
                    c00 = a0.fma(w0, c00)
                    c01 = a0.fma(w1, c01)
                    c10 = a1.fma(w0, c10)
                    c11 = a1.fma(w1, c11)
                    c20 = a2.fma(w0, c20)
                    c21 = a2.fma(w1, c21)
                    c30 = a3.fma(w0, c30)
                    c31 = a3.fma(w1, c31)
                    p += SIMD_W2
                var s00 = c00.reduce_add()
                var s01 = c01.reduce_add()
                var s10 = c10.reduce_add()
                var s11 = c11.reduce_add()
                var s20 = c20.reduce_add()
                var s21 = c21.reduce_add()
                var s30 = c30.reduce_add()
                var s31 = c31.reduce_add()
                while p < k:
                    var w0s = wp[w0_off + p]
                    var w1s = wp[w1_off + p]
                    s00 += ap[a0_off + p] * w0s
                    s01 += ap[a0_off + p] * w1s
                    s10 += ap[a1_off + p] * w0s
                    s11 += ap[a1_off + p] * w1s
                    s20 += ap[a2_off + p] * w0s
                    s21 += ap[a2_off + p] * w1s
                    s30 += ap[a3_off + p] * w0s
                    s31 += ap[a3_off + p] * w1s
                    p += 1
                op[o0_off + j] = s00
                op[o0_off + j + 1] = s01
                op[o1_off + j] = s10
                op[o1_off + j + 1] = s11
                op[o2_off + j] = s20
                op[o2_off + j + 1] = s21
                op[o3_off + j] = s30
                op[o3_off + j + 1] = s31
                j += 2

            while j < j_end:
                var w0_off = j * k
                var c0 = SIMD[DType.float32, SIMD_W2](0.0)
                var c1 = SIMD[DType.float32, SIMD_W2](0.0)
                var c2 = SIMD[DType.float32, SIMD_W2](0.0)
                var c3 = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    var w0 = wp.load[width=SIMD_W2](w0_off + p)
                    c0 = ap.load[width=SIMD_W2](a0_off + p).fma(w0, c0)
                    c1 = ap.load[width=SIMD_W2](a1_off + p).fma(w0, c1)
                    c2 = ap.load[width=SIMD_W2](a2_off + p).fma(w0, c2)
                    c3 = ap.load[width=SIMD_W2](a3_off + p).fma(w0, c3)
                    p += SIMD_W2
                var s0 = c0.reduce_add()
                var s1 = c1.reduce_add()
                var s2 = c2.reduce_add()
                var s3 = c3.reduce_add()
                while p < k:
                    var w0s = wp[w0_off + p]
                    s0 += ap[a0_off + p] * w0s
                    s1 += ap[a1_off + p] * w0s
                    s2 += ap[a2_off + p] * w0s
                    s3 += ap[a3_off + p] * w0s
                    p += 1
                op[o0_off + j] = s0
                op[o1_off + j] = s1
                op[o2_off + j] = s2
                op[o3_off + j] = s3
                j += 1
            i += 4

        # Remaining 1..3 rows of A
        while i < m:
            var a_off = i * k
            var o_off = i * n
            for j in range(j_start, j_end):
                var w_off = j * k
                var acc = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    acc = ap.load[width=SIMD_W2](a_off + p).fma(wp.load[width=SIMD_W2](w_off + p), acc)
                    p += SIMD_W2
                var s = acc.reduce_add()
                while p < k:
                    s += ap[a_off + p] * wp[w_off + p]
                    p += 1
                op[o_off + j] = s
            i += 1

    if m * n * k >= 65536 and n_tiles > 1:
        parallelize[compute_tile](n_tiles)
    else:
        for t_idx in range(n_tiles):
            compute_tile(t_idx)

    return out^


fn matmul_t_int8(
    a: List[Float32],
    a_start: Int,
    buf: List[UInt8],
    scales_off: Int,
    q_off: Int,
    m: Int,
    k: Int,
    n: Int,
) -> List[Float32]:
    # Fused per-row int8 dequantizing matmul: A[m, k] @ (scale * Q_int8[n, k])^T -> Out[m, n]
    # Reads 4x fewer weight bytes from DRAM and multiplies by row scale once per dot product.
    var out = List[Float32](unsafe_uninit_length=m * n)
    var ap = a.unsafe_ptr() + a_start
    var b_ptr = buf.unsafe_ptr()
    var sp = (b_ptr + scales_off).bitcast[Float32]()
    var qp = (b_ptr + q_off).bitcast[Int8]()
    var op = out.unsafe_ptr()

    alias COL_TILE: Int = 32
    var n_tiles = (n + COL_TILE - 1) // COL_TILE

    @parameter
    fn compute_tile(tile_idx: Int):
        var j_start = tile_idx * COL_TILE
        var j_end = j_start + COL_TILE
        if j_end > n:
            j_end = n

        var i = 0
        while i + 4 <= m:
            var a0_off = i * k
            var a1_off = (i + 1) * k
            var a2_off = (i + 2) * k
            var a3_off = (i + 3) * k
            var o0_off = i * n
            var o1_off = (i + 1) * n
            var o2_off = (i + 2) * n
            var o3_off = (i + 3) * n

            var j = j_start
            while j + 2 <= j_end:
                var w0_off = j * k
                var w1_off = (j + 1) * k
                var c00 = SIMD[DType.float32, SIMD_W2](0.0)
                var c01 = SIMD[DType.float32, SIMD_W2](0.0)
                var c10 = SIMD[DType.float32, SIMD_W2](0.0)
                var c11 = SIMD[DType.float32, SIMD_W2](0.0)
                var c20 = SIMD[DType.float32, SIMD_W2](0.0)
                var c21 = SIMD[DType.float32, SIMD_W2](0.0)
                var c30 = SIMD[DType.float32, SIMD_W2](0.0)
                var c31 = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    var w0 = qp.load[width=SIMD_W2](w0_off + p).cast[DType.float32]()
                    var w1 = qp.load[width=SIMD_W2](w1_off + p).cast[DType.float32]()
                    var a0 = ap.load[width=SIMD_W2](a0_off + p)
                    var a1 = ap.load[width=SIMD_W2](a1_off + p)
                    var a2 = ap.load[width=SIMD_W2](a2_off + p)
                    var a3 = ap.load[width=SIMD_W2](a3_off + p)
                    c00 = a0.fma(w0, c00)
                    c01 = a0.fma(w1, c01)
                    c10 = a1.fma(w0, c10)
                    c11 = a1.fma(w1, c11)
                    c20 = a2.fma(w0, c20)
                    c21 = a2.fma(w1, c21)
                    c30 = a3.fma(w0, c30)
                    c31 = a3.fma(w1, c31)
                    p += SIMD_W2
                var s00 = c00.reduce_add()
                var s01 = c01.reduce_add()
                var s10 = c10.reduce_add()
                var s11 = c11.reduce_add()
                var s20 = c20.reduce_add()
                var s21 = c21.reduce_add()
                var s30 = c30.reduce_add()
                var s31 = c31.reduce_add()
                while p < k:
                    var w0s = Float32(qp[w0_off + p])
                    var w1s = Float32(qp[w1_off + p])
                    s00 += ap[a0_off + p] * w0s
                    s01 += ap[a0_off + p] * w1s
                    s10 += ap[a1_off + p] * w0s
                    s11 += ap[a1_off + p] * w1s
                    s20 += ap[a2_off + p] * w0s
                    s21 += ap[a2_off + p] * w1s
                    s30 += ap[a3_off + p] * w0s
                    s31 += ap[a3_off + p] * w1s
                    p += 1
                var sc0 = sp[j]
                var sc1 = sp[j + 1]
                op[o0_off + j] = s00 * sc0
                op[o0_off + j + 1] = s01 * sc1
                op[o1_off + j] = s10 * sc0
                op[o1_off + j + 1] = s11 * sc1
                op[o2_off + j] = s20 * sc0
                op[o2_off + j + 1] = s21 * sc1
                op[o3_off + j] = s30 * sc0
                op[o3_off + j + 1] = s31 * sc1
                j += 2

            while j < j_end:
                var w0_off = j * k
                var c0 = SIMD[DType.float32, SIMD_W2](0.0)
                var c1 = SIMD[DType.float32, SIMD_W2](0.0)
                var c2 = SIMD[DType.float32, SIMD_W2](0.0)
                var c3 = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    var w0 = qp.load[width=SIMD_W2](w0_off + p).cast[DType.float32]()
                    c0 = ap.load[width=SIMD_W2](a0_off + p).fma(w0, c0)
                    c1 = ap.load[width=SIMD_W2](a1_off + p).fma(w0, c1)
                    c2 = ap.load[width=SIMD_W2](a2_off + p).fma(w0, c2)
                    c3 = ap.load[width=SIMD_W2](a3_off + p).fma(w0, c3)
                    p += SIMD_W2
                var s0 = c0.reduce_add()
                var s1 = c1.reduce_add()
                var s2 = c2.reduce_add()
                var s3 = c3.reduce_add()
                while p < k:
                    var w0s = Float32(qp[w0_off + p])
                    s0 += ap[a0_off + p] * w0s
                    s1 += ap[a1_off + p] * w0s
                    s2 += ap[a2_off + p] * w0s
                    s3 += ap[a3_off + p] * w0s
                    p += 1
                var sc0 = sp[j]
                op[o0_off + j] = s0 * sc0
                op[o1_off + j] = s1 * sc0
                op[o2_off + j] = s2 * sc0
                op[o3_off + j] = s3 * sc0
                j += 1
            i += 4

        while i < m:
            var a_off = i * k
            var o_off = i * n
            for j in range(j_start, j_end):
                var w_off = j * k
                var acc = SIMD[DType.float32, SIMD_W2](0.0)
                var p = 0
                while p + SIMD_W2 <= k:
                    var wv = qp.load[width=SIMD_W2](w_off + p).cast[DType.float32]()
                    acc = ap.load[width=SIMD_W2](a_off + p).fma(wv, acc)
                    p += SIMD_W2
                var s = acc.reduce_add()
                while p < k:
                    s += ap[a_off + p] * Float32(qp[w_off + p])
                    p += 1
                op[o_off + j] = s * sp[j]
            i += 1

    if m * n * k >= 65536 and n_tiles > 1:
        parallelize[compute_tile](n_tiles)
    else:
        for t_idx in range(n_tiles):
            compute_tile(t_idx)

    return out^


fn linear(a: List[Float32], a_start: Int, model: Model, key: String, m: Int, k: Int, n: Int) raises -> List[Float32]:
    if model.tensors[key].is_int8:
        return matmul_t_int8(
            a, a_start, model.buf, model.tensors[key].scales_off, model.tensors[key].q_off, m, k, n
        )
    return matmul_t(a, a_start, model.tensors[key].data, m, k, n)


fn embed_lookup(model: Model, key: String, ids: List[Int], T: Int, D: Int) raises -> List[Float32]:
    var out = List[Float32](unsafe_uninit_length=T * D)
    var op = out.unsafe_ptr()
    if model.tensors[key].is_int8:
        var b_ptr = model.buf.unsafe_ptr()
        var sp = (b_ptr + model.tensors[key].scales_off).bitcast[Float32]()
        var qp = (b_ptr + model.tensors[key].q_off).bitcast[Int8]()
        for t in range(T):
            var row = ids[t]
            var sc = sp[row]
            var sc_v = SIMD[DType.float32, SIMD_W2](sc)
            var src = row * D
            var dst = t * D
            var d = 0
            while d + SIMD_W2 <= D:
                op.store[width=SIMD_W2](dst + d, qp.load[width=SIMD_W2](src + d).cast[DType.float32]() * sc_v)
                d += SIMD_W2
            while d < D:
                op[dst + d] = Float32(qp[src + d]) * sc
                d += 1
    else:
        var ep = model.tensors[key].data.unsafe_ptr()
        for t in range(T):
            var src = ids[t] * D
            var dst = t * D
            for d in range(D):
                op[dst + d] = ep[src + d]
    return out^


fn apply_rope_inplace(mut x: List[Float32], T: Int, n_head: Int, head_dim: Int, positions: List[Int]):
    var half_d = head_dim // 2
    var half_rot = head_dim // 4
    var freqs = List[Float32](length=half_rot, fill=0.0)
    for i in range(half_rot):
        var t = Float32(i) / Float32(half_rot - 1) if half_rot > 1 else Float32(0.0)
        freqs[i] = Float32(1.0 / 1024.0) ** t

    for ti in range(T):
        var pos = Float32(positions[ti])
        for h in range(n_head):
            var base = (ti * n_head + h) * head_dim
            for i in range(half_rot):
                var theta = pos * freqs[i]
                var c = cos(theta)
                var s = sin(theta)
                var x1 = x[base + i]
                var x2 = x[base + half_d + i]
                x[base + i] = x1 * c + x2 * s
                x[base + half_d + i] = -x1 * s + x2 * c


fn time_embed(model: Model, t_vec: List[Float32]) raises -> List[Float32]:
    var w1 = model.tensors["time_embed.fc1.weight"].copy()
    var b1 = model.tensors["time_embed.fc1.bias"].data.copy()
    var w2 = model.tensors["time_embed.fc2.weight"].copy()
    var b2 = model.tensors["time_embed.fc2.bias"].data.copy()
    var T = len(t_vec)
    var in_dim = w1.shape[1]
    var hid_dim = w1.shape[0]
    var out_dim = w2.shape[0]
    var half = in_dim // 2
    var denom = Float32(half - 1) if half > 1 else Float32(1.0)
    var sin_cos = List[Float32](length=T * in_dim, fill=0.0)
    for ti in range(T):
        for i in range(half):
            var freq = exp(-log(Float32(10000.0)) * Float32(i) / denom)
            var arg = t_vec[ti] * freq
            sin_cos[ti * in_dim + i] = sin(arg)
            sin_cos[ti * in_dim + half + i] = cos(arg)
    var h = linear(sin_cos, 0, model, "time_embed.fc1.weight", T, in_dim, hid_dim)
    for ti in range(T):
        for j in range(hid_dim):
            var v = h[ti * hid_dim + j] + b1[j]
            h[ti * hid_dim + j] = v / (Float32(1.0) + exp(-v))
    var out = linear(h, 0, model, "time_embed.fc2.weight", T, hid_dim, out_dim)
    for ti in range(T):
        for j in range(out_dim):
            out[ti * out_dim + j] += b2[j]
    return out^


# --- Forward Pass (MDLM & BD3-LM Block Diffusion) ---


fn forward(
    model: Model,
    token_ids: List[Int],
    x_clean: List[Int],
    is_block: Bool,
    block_size: Int,
    t_cond: List[Float32],
) raises -> List[Float32]:
    var L = len(token_ids)
    var T = 2 * L if is_block else L
    var D = model.cfg.model_dim
    var H = model.cfg.num_heads
    var hd = model.cfg.head_dim
    var n_layers = model.cfg.num_layers
    var scale = (
        model.cfg.attn_scale
        if model.cfg.has_attn_scale
        else (Float32(0.12) if hd == 128 else Float32(1.0) / sqrt(Float32(hd)))
    )

    var ids = List[Int](length=T, fill=0)
    var positions = List[Int](length=T, fill=0)
    for i in range(L):
        ids[i] = token_ids[i]
        positions[i] = i
    if is_block:
        for i in range(L):
            ids[L + i] = x_clean[i]
            positions[L + i] = i

    var x_raw = embed_lookup(model, "embed.weight", ids, T, D)

    var empty_gains = List[Float32]()
    var x = rms_norm(x_raw, T, D, model.tensors["norm_in.gains"].data, True)

    if model.cfg.use_time_cond and len(t_cond) > 0 and "time_embed.fc1.weight" in model.tensors:
        var t_vec = List[Float32](length=T, fill=0.0)
        for i in range(L):
            var idx = (i // block_size) if is_block else i
            if idx >= len(t_cond):
                idx = len(t_cond) - 1
            t_vec[i] = t_cond[idx]
        var te = time_embed(model, t_vec)
        for i in range(len(x)):
            x[i] += te[i]

    var n_ve = 0
    if model.cfg.use_value_embeds and n_layers >= 2:
        n_ve = 3 if (n_layers // 2) > 3 else (n_layers // 2)
    var ves = List[List[Float32]]()
    for k in range(n_ve):
        var ve_key = "value_embeds." + String(k) + ".weight"
        ves.append(embed_lookup(model, ve_key, ids, T, D))

    var n_skips = (n_layers // 2) if (model.cfg.use_unet_skips and n_layers >= 2) else 0
    var dec_start = n_layers - n_skips
    var skips = List[List[Float32]]()

    var q_buf = List[Float32](length=T * D, fill=0.0)
    var k_buf = List[Float32](length=T * D, fill=0.0)
    var v_buf = List[Float32](length=T * D, fill=0.0)
    var attn_out = List[Float32](length=T * D, fill=0.0)
    var scores = List[Float32](length=T, fill=0.0)

    for layer in range(n_layers):
        if n_skips > 0 and layer >= dec_start:
            var sw = model.tensors["skip_weights"].data[layer - dec_start]
            var saved = skips.pop()
            for i in range(len(x)):
                x[i] += sw * saved[i]

        var p = "blocks." + String(layer)
        var x_norm1 = rms_norm(x, T, D, model.tensors[p + ".norm1.gains"].data, True)
        var qkv = linear(x_norm1, 0, model, p + ".attn.qkv.weight", T, D, 3 * D)
        for t in range(T):
            var b = t * 3 * D
            var dst = t * D
            for d in range(D):
                q_buf[dst + d] = qkv[b + d]
                k_buf[dst + d] = qkv[b + D + d]
                v_buf[dst + d] = qkv[b + 2 * D + d]

        var ve_idx = -1
        if layer < n_ve:
            ve_idx = layer
        elif layer >= n_layers - n_ve:
            ve_idx = n_layers - 1 - layer
        var ve_lamb_key = p + ".attn.ve_lamb"
        if ve_idx >= 0 and ve_lamb_key in model.tensors:
            var lamb = model.tensors[ve_lamb_key].data[0]
            var one_minus = Float32(1.0) - lamb
            for i in range(T * D):
                v_buf[i] = one_minus * v_buf[i] + lamb * ves[ve_idx][i]

        var q_norm = rms_norm(q_buf, T * H, hd, empty_gains, False)
        var k_norm = rms_norm(k_buf, T * H, hd, empty_gains, False)
        apply_rope_inplace(q_norm, T, H, hd, positions)
        apply_rope_inplace(k_norm, T, H, hd, positions)

        for i in range(T * D):
            attn_out[i] = 0.0

        for h in range(H):
            for qi in range(T):
                var q_base = (qi * H + h) * hd
                var q_clean = is_block and qi >= L
                var bq = ((qi - L) // block_size if q_clean else qi // block_size) if is_block else 0

                var max_score = NEG_INF
                for ki in range(T):
                    var allowed = True
                    if is_block:
                        var k_clean = ki >= L
                        var bk = (ki - L) // block_size if k_clean else ki // block_size
                        if q_clean:
                            allowed = k_clean and bk <= bq
                        else:
                            allowed = (bk < bq) if k_clean else (bk == bq)
                    if not allowed:
                        scores[ki] = NEG_INF
                        continue
                    var k_base = (ki * H + h) * hd
                    var dot: Float32 = 0.0
                    for d in range(hd):
                        dot += q_norm[q_base + d] * k_norm[k_base + d]
                    var s = dot * scale
                    scores[ki] = s
                    if s > max_score:
                        max_score = s

                var sum_exp: Float32 = 0.0
                for ki in range(T):
                    var e = Float32(0.0) if scores[ki] <= NEG_INF * Float32(0.5) else exp(scores[ki] - max_score)
                    scores[ki] = e
                    sum_exp += e
                var inv_sum = Float32(1.0) / sum_exp
                var o_base = (qi * H + h) * hd
                for ki in range(T):
                    var w = scores[ki] * inv_sum
                    if w == 0.0:
                        continue
                    var v_base = (ki * H + h) * hd
                    for d in range(hd):
                        attn_out[o_base + d] += w * v_buf[v_base + d]

        var attn_proj = linear(attn_out, 0, model, p + ".attn.proj.weight", T, D, D)
        for i in range(len(x)):
            x[i] += attn_proj[i]

        var x_norm2 = rms_norm(x, T, D, model.tensors[p + ".norm2.gains"].data, True)
        var fc_shape0 = model.tensors[p + ".mlp.fc.weight"].shape[0]
        var h_mlp = linear(x_norm2, 0, model, p + ".mlp.fc.weight", T, D, fc_shape0)
        for i in range(len(h_mlp)):
            var r = h_mlp[i] if h_mlp[i] > 0.0 else Float32(0.0)
            h_mlp[i] = r * r
        var mlp_out = linear(h_mlp, 0, model, p + ".mlp.proj.weight", T, fc_shape0, D)
        for i in range(len(x)):
            x[i] += mlp_out[i]

        if n_skips > 0 and layer < n_skips:
            skips.append(x.copy())

    var x_out = rms_norm(x, T, D, model.tensors["norm_out.gains"].data, True)
    var V = model.tensors["lm_head.weight"].shape[0]
    var logits = linear(x_out, 0, model, "lm_head.weight", L, D, V)
    var cap = model.cfg.logit_softcap
    if cap > 0.0:
        var cap2 = cap * cap
        var lp = logits.unsafe_ptr()
        var cap_v = SIMD[DType.float32, SIMD_W2](cap)
        var cap2_v = SIMD[DType.float32, SIMD_W2](cap2)

        @parameter
        fn softcap_row(row: Int):
            var base = row * V
            var c = 0
            while c + SIMD_W2 <= V:
                var v = lp.load[width=SIMD_W2](base + c)
                lp.store[width=SIMD_W2](base + c, (cap_v * v) / sqrt(v * v + cap2_v))
                c += SIMD_W2
            while c < V:
                var v = lp[base + c]
                lp[base + c] = (cap * v) / sqrt(v * v + cap2)
                c += 1

        if L * V >= 65536 and L > 1:
            parallelize[softcap_row](L)
        else:
            for row in range(L):
                softcap_row(row)
    return logits^


# --- Confidence-based Parallel Unmasking Generation ---


struct Rng:
    var state: UInt64

    fn __init__(out self, seed: Int):
        self.state = UInt64(seed) if seed != 0 else UInt64(42)

    fn next_f32(mut self) -> Float32:
        self.state ^= self.state << 13
        self.state ^= self.state >> 7
        self.state ^= self.state << 17
        return Float32(self.state & 0xFFFFFF) / Float32(16777216.0)


fn sample_row(
    logits: List[Float32],
    row_off: Int,
    real_vocab: Int,
    temp: Float32,
    top_k: Int,
    mut rng: Rng,
) -> Tuple[Int, Float32]:
    if temp <= 0.0:
        var max_v = NEG_INF
        var best = 0
        for i in range(real_vocab):
            var v = logits[row_off + i]
            if v > max_v:
                max_v = v
                best = i
        var sum_e: Float32 = 0.0
        for i in range(real_vocab):
            sum_e += exp(logits[row_off + i] - max_v)
        return (best, Float32(1.0) / sum_e)

    var scaled = List[Float32](length=real_vocab, fill=0.0)
    for i in range(real_vocab):
        scaled[i] = logits[row_off + i] / temp

    if top_k > 0 and top_k < real_vocab:
        # Find top-k cutoff via partial selection
        var top_vals = List[Float32](length=top_k, fill=NEG_INF)
        for i in range(real_vocab):
            var v = scaled[i]
            if v > top_vals[top_k - 1]:
                var pos = top_k - 1
                while pos > 0 and v > top_vals[pos - 1]:
                    top_vals[pos] = top_vals[pos - 1]
                    pos -= 1
                top_vals[pos] = v
        var cutoff = top_vals[top_k - 1]
        for i in range(real_vocab):
            if scaled[i] < cutoff:
                scaled[i] = NEG_INF

    var max_v = NEG_INF
    for i in range(real_vocab):
        if scaled[i] > max_v:
            max_v = scaled[i]
    var probs = List[Float32](length=real_vocab, fill=0.0)
    var sum_e: Float32 = 0.0
    for i in range(real_vocab):
        var e = Float32(0.0) if scaled[i] <= NEG_INF * Float32(0.5) else exp(scaled[i] - max_v)
        probs[i] = e
        sum_e += e
    var r = rng.next_f32()
    var cdf: Float32 = 0.0
    for i in range(real_vocab):
        var p = probs[i] / sum_e
        cdf += p
        if r <= cdf or i == real_vocab - 1:
            return (i, p)
    return (real_vocab - 1, probs[real_vocab - 1] / sum_e)


fn unmask_step(
    mut x: List[Int],
    offset: Int,
    logits: List[Float32],
    logit_row_start: Int,
    V: Int,
    masked: List[Int],
    steps_left: Int,
    temp: Float32,
    top_k: Int,
    real_vocab: Int,
    mut rng: Rng,
):
    var m_cnt = len(masked)
    var toks = List[Int](length=m_cnt, fill=0)
    var confs = List[Float32](length=m_cnt, fill=0.0)
    var used = List[Bool](length=m_cnt, fill=False)
    for i in range(m_cnt):
        var res = sample_row(logits, (logit_row_start + masked[i]) * V, real_vocab, temp, top_k, rng)
        toks[i] = res[0]
        confs[i] = res[1]
    var k = m_cnt if steps_left == 1 else (m_cnt + steps_left - 1) // steps_left
    if k < 1:
        k = 1
    if k > m_cnt:
        k = m_cnt
    for _ in range(k):
        var best_idx = -1
        var best_c = NEG_INF
        for i in range(m_cnt):
            if not used[i] and confs[i] > best_c:
                best_c = confs[i]
                best_idx = i
        if best_idx >= 0:
            used[best_idx] = True
            x[offset + masked[best_idx]] = toks[best_idx]


fn generate_mdlm(
    model: Model, seq_len: Int, steps: Int, prompt_ids: List[Int], temp: Float32, top_k: Int, seed: Int
) raises -> List[Int]:
    var mask_id = model.cfg.mask_id
    var real_vocab = model.cfg.real_vocab_size
    var V = model.cfg.vocab_size
    var rng = Rng(seed)
    var x = List[Int](length=seq_len, fill=mask_id)
    var p_len = len(prompt_ids) if len(prompt_ids) < seq_len else seq_len
    for i in range(p_len):
        x[i] = prompt_ids[i]
    var empty_clean = List[Int]()
    for step in range(steps):
        var masked = List[Int]()
        for i in range(seq_len):
            if x[i] == mask_id:
                masked.append(i)
        if len(masked) == 0:
            break
        var t_val = Float32(len(masked)) / Float32(seq_len)
        if t_val < EVAL_EPS:
            t_val = EVAL_EPS
        if t_val > 1.0:
            t_val = 1.0
        var t_cond = List[Float32](t_val)
        var logits = forward(model, x, empty_clean, False, 0, t_cond)
        unmask_step(x, 0, logits, 0, V, masked, steps - step, temp, top_k, real_vocab, rng)
    return x^


fn generate_block(
    model: Model,
    num_blocks: Int,
    block_size: Int,
    steps_per_block: Int,
    prompt_ids: List[Int],
    temp: Float32,
    top_k: Int,
    seed: Int,
) raises -> List[Int]:
    var mask_id = model.cfg.mask_id
    var real_vocab = model.cfg.real_vocab_size
    var V = model.cfg.vocab_size
    var rng = Rng(seed)
    var total_len = num_blocks * block_size
    var x_clean = List[Int](length=total_len, fill=0)
    var x_noisy = List[Int](length=total_len, fill=mask_id)
    var start_blk = 0
    if len(prompt_ids) > 0:
        var p_len = len(prompt_ids) if len(prompt_ids) < total_len else total_len
        var full = (p_len // block_size) * block_size
        for i in range(full):
            x_clean[i] = prompt_ids[i]
        for i in range(p_len):
            x_noisy[i] = prompt_ids[i]
        start_blk = full // block_size

    for blk in range(start_blk, num_blocks):
        var b0 = blk * block_size
        var b1 = (blk + 1) * block_size
        for step in range(steps_per_block):
            var masked = List[Int]()
            for i in range(block_size):
                if x_noisy[b0 + i] == mask_id:
                    masked.append(i)
            if len(masked) == 0:
                break
            var t_blocks = List[Float32](length=blk + 1, fill=EVAL_EPS)
            var t_val = Float32(len(masked)) / Float32(block_size)
            if t_val < EVAL_EPS:
                t_val = EVAL_EPS
            if t_val > 1.0:
                t_val = 1.0
            t_blocks[blk] = t_val
            var xn_sub = List[Int](capacity=b1)
            var xc_sub = List[Int](capacity=b1)
            for i in range(b1):
                xn_sub.append(x_noisy[i])
                xc_sub.append(x_clean[i])
            var logits = forward(model, xn_sub, xc_sub, True, block_size, t_blocks)
            unmask_step(x_noisy, b0, logits, b0, V, masked, steps_per_block - step, temp, top_k, real_vocab, rng)
        for i in range(b0, b1):
            x_clean[i] = x_noisy[i]
    return x_clean^


# --- Verification & CLI ---


fn check_logits(label: String, logits: List[Float32], ref_flat: List[Float32], ref_argmax: List[Int], V: Int) -> Bool:
    var max_diff: Float32 = 0.0
    for i in range(len(ref_flat)):
        var d = logits[i] - ref_flat[i]
        if d < 0.0:
            d = -d
        if d > max_diff:
            max_diff = d
    var matches = 0
    for t in range(len(ref_argmax)):
        var best = 0
        for v in range(1, V):
            if logits[t * V + v] > logits[t * V + best]:
                best = v
        if best == ref_argmax[t]:
            matches += 1
    print(label + ": max_abs_diff=" + String(max_diff) + " argmax=" + String(matches) + "/" + String(len(ref_argmax)))
    return matches == len(ref_argmax)


fn verify(model: Model, ref_path: String) raises:
    var ref_bytes: List[UInt8]
    with open(ref_path, "r") as f:
        ref_bytes = f.read_bytes()
    var ref_json = String(bytes=ref_bytes)
    var block_size = json_int(ref_json, "block_size", 4)
    var x_noisy = json_int_list(ref_json, "x_noisy")
    var x_clean = json_int_list(ref_json, "x_clean")
    var mdlm_argmax = json_int_list(ref_json, "mdlm_argmax")
    var mdlm_ref = json_float_list(ref_json, "mdlm_logits_flat")
    var blk_argmax = json_int_list(ref_json, "block_argmax")
    var blk_ref = json_float_list(ref_json, "block_logits_flat")

    var empty_ids = List[Int]()
    var empty_t = List[Float32]()
    var V = model.cfg.vocab_size
    var ok1 = check_logits("MDLM ", forward(model, x_noisy, empty_ids, False, 0, empty_t), mdlm_ref, mdlm_argmax, V)
    var ok2 = check_logits("Block", forward(model, x_noisy, x_clean, True, block_size, empty_t), blk_ref, blk_argmax, V)
    if not (ok1 and ok2):
        raise Error("Verification failed: argmax mismatch")


fn get_arg(flag: String, default: String) -> String:
    var args = argv()
    for i in range(1, len(args) - 1):
        if String(args[i]) == flag:
            return String(args[i + 1])
    return default


fn main() raises:
    var weights_path = get_arg("--weights", "")
    if len(weights_path) == 0:
        print("Usage: mojo run diffusion_picogpt.mojo --weights <model.bin> [--verify <ref.json> | --mode mdlm|block]")
        return

    var model = load_dpic(weights_path)
    var verify_path = get_arg("--verify", "")
    if len(verify_path) > 0:
        verify(model, verify_path)
        return

    var mode = get_arg("--mode", "mdlm")
    var temp = Float32(Float64(get_arg("--temperature", "0.8")))
    var top_k = Int(get_arg("--top-k", "50"))
    var seed = Int(get_arg("--seed", "42"))
    var prompt_ids = List[Int]()
    var prompt_str = get_arg("--prompt-ids", "")
    if len(prompt_str) > 0:
        var p_bytes = prompt_str.as_bytes()
        var i = 0
        var n = len(p_bytes)
        while i < n:
            while i < n and (p_bytes[i] == ord(",") or p_bytes[i] == ord(" ")):
                i += 1
            if i >= n:
                break
            var tok = json_token_at(prompt_str, i)
            prompt_ids.append(Int(tok))
            i += len(tok)

    var out: List[Int]
    if mode == "block":
        out = generate_block(
            model,
            Int(get_arg("--num-blocks", "4")),
            Int(get_arg("--block-size", "16")),
            Int(get_arg("--steps", "8")),
            prompt_ids,
            temp,
            top_k,
            seed,
        )
    else:
        out = generate_mdlm(
            model,
            Int(get_arg("--seq-len", "32")),
            Int(get_arg("--steps", "16")),
            prompt_ids,
            temp,
            top_k,
            seed,
        )
    var s = String("Generated token IDs:")
    for i in range(len(out)):
        s += " " + String(out[i])
    print(s)
