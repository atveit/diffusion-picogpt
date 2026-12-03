// diffusion-picogpt: Zero-dependency Kotlin (JVM) port for Diffusion-NanoGPT (MDLM & BD3-LM Block Diffusion).
// Compile: kotlinc DiffusionPicoGPT.kt -include-runtime -d diffusion_picogpt.jar
// Run:     java -jar diffusion_picogpt.jar --weights ../test_tiny_fp32.bin --verify ../test_reference.json

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.system.exitProcess

private const val RMS_EPS = 1.1920929e-7f
private const val EVAL_EPS = 1e-3f

class ModelConfig(
    val vocabSize: Int,
    val realVocabSize: Int,
    val maskId: Int,
    val numLayers: Int,
    val modelDim: Int,
    val numHeads: Int,
    val headDim: Int,
    val logitSoftcap: Float,
    val useUnetSkips: Boolean,
    val useValueEmbeds: Boolean,
    val useTimeCond: Boolean,
    val attnScale: Float?,
)

class Tensor(val shape: IntArray, val data: FloatArray)

class Model(val cfg: ModelConfig, val tensors: Map<String, Tensor>)

// --- Minimal zero-dep JSON extractors ---

private fun jsonScalar(json: String, key: String): String? {
    val m = Regex("\"${Regex.escape(key)}\"\\s*:\\s*([^,}\\]\\s]+)").find(json) ?: return null
    val v = m.groupValues[1]
    return if (v == "null") null else v
}

private fun jsonInt(json: String, key: String, default: Int): Int =
    jsonScalar(json, key)?.toInt() ?: default

private fun jsonFloat(json: String, key: String, default: Float): Float =
    jsonScalar(json, key)?.toFloat() ?: default

private fun jsonFloatOrNull(json: String, key: String): Float? =
    jsonScalar(json, key)?.toFloat()

private fun jsonBool(json: String, key: String, default: Boolean): Boolean =
    when (jsonScalar(json, key)) {
        "true" -> true
        "false" -> false
        else -> default
    }

private fun jsonIntArray(json: String, key: String): IntArray {
    val m = Regex("\"${Regex.escape(key)}\"\\s*:\\s*\\[([^\\]]*)\\]").find(json)
        ?: error("Missing JSON int array: $key")
    val body = m.groupValues[1].trim()
    if (body.isEmpty()) return IntArray(0)
    return body.split(',').map { it.trim().toInt() }.toIntArray()
}

private fun jsonFloatArray(json: String, key: String): FloatArray {
    val m = Regex("\"${Regex.escape(key)}\"\\s*:\\s*\\[([^\\]]*)\\]").find(json)
        ?: error("Missing JSON float array: $key")
    val body = m.groupValues[1].trim()
    if (body.isEmpty()) return FloatArray(0)
    return body.split(',').map { it.trim().toFloat() }.toFloatArray()
}

// --- DPIC Binary Loader (fp32 & int8 per-row) ---

private fun align4(bb: ByteBuffer) {
    val rem = bb.position() and 3
    if (rem != 0) bb.position(bb.position() + (4 - rem))
}

fun loadDpic(path: String): Model {
    val bb = ByteBuffer.wrap(File(path).readBytes()).order(ByteOrder.LITTLE_ENDIAN)
    val magicBytes = ByteArray(4)
    bb.get(magicBytes)
    val magic = String(magicBytes, Charsets.US_ASCII)
    require(magic == "DPIC") { "Invalid DPIC magic: $magic" }

    val version = bb.getInt()
    require(version == 1) { "Unsupported DPIC version: $version" }
    bb.getInt() // quant_mode
    val cfgLen = bb.getInt()
    val cfgBytes = ByteArray(cfgLen)
    bb.get(cfgBytes)
    val cfgJson = String(cfgBytes, Charsets.UTF_8)
    align4(bb)

    val cfg = ModelConfig(
        vocabSize = jsonInt(cfgJson, "vocab_size", 50304),
        realVocabSize = jsonInt(cfgJson, "real_vocab_size", 50257),
        maskId = jsonInt(cfgJson, "mask_id", 50257),
        numLayers = jsonInt(cfgJson, "num_layers", 12),
        modelDim = jsonInt(cfgJson, "model_dim", 768),
        numHeads = jsonInt(cfgJson, "num_heads", 6),
        headDim = jsonInt(cfgJson, "head_dim", 128),
        logitSoftcap = jsonFloat(cfgJson, "logit_softcap", 15.0f),
        useUnetSkips = jsonBool(cfgJson, "use_unet_skips", true),
        useValueEmbeds = jsonBool(cfgJson, "use_value_embeds", true),
        useTimeCond = jsonBool(cfgJson, "use_time_cond", false),
        attnScale = jsonFloatOrNull(cfgJson, "attn_scale"),
    )

    val nTensors = bb.getInt()
    val tensors = HashMap<String, Tensor>(nTensors)

    repeat(nTensors) {
        val nameLen = bb.getInt()
        val nameBytes = ByteArray(nameLen)
        bb.get(nameBytes)
        val name = String(nameBytes, Charsets.UTF_8)
        align4(bb)

        val ndim = bb.getInt()
        val shape = IntArray(ndim)
        var numel = 1
        for (d in 0 until ndim) {
            shape[d] = bb.getInt()
            numel *= shape[d]
        }
        val dtype = bb.getInt()
        val data = FloatArray(numel)

        when (dtype) {
            0 -> {
                for (i in 0 until numel) data[i] = bb.getFloat()
            }
            1 -> {
                val rows = shape[0]
                val cols = shape[1]
                val scales = FloatArray(rows) { bb.getFloat() }
                for (r in 0 until rows) {
                    val s = scales[r]
                    val base = r * cols
                    for (c in 0 until cols) {
                        data[base + c] = bb.get().toFloat() * s
                    }
                }
                align4(bb)
            }
            else -> error("Unsupported tensor dtype $dtype for $name")
        }
        tensors[name] = Tensor(shape, data)
    }
    return Model(cfg, tensors)
}

private fun Model.tensor(name: String): Tensor =
    tensors[name] ?: error("Missing tensor: $name")

// --- Tensor Math Ops ---

private fun rmsNorm(x: FloatArray, rows: Int, dim: Int, gains: FloatArray?): FloatArray {
    val out = FloatArray(rows * dim)
    val invDim = 1.0f / dim.toFloat()
    for (r in 0 until rows) {
        val base = r * dim
        var ss = 0.0f
        for (i in 0 until dim) {
            val v = x[base + i]
            ss += v * v
        }
        val inv = 1.0f / sqrt(ss * invDim + RMS_EPS)
        if (gains != null) {
            for (i in 0 until dim) out[base + i] = x[base + i] * inv * gains[i]
        } else {
            for (i in 0 until dim) out[base + i] = x[base + i] * inv
        }
    }
    return out
}

private fun matmulT(a: FloatArray, w: FloatArray, m: Int, k: Int, n: Int): FloatArray {
    // Computes A[m, k] @ W[n, k]^T -> Out[m, n]
    val out = FloatArray(m * n)
    for (i in 0 until m) {
        val aOff = i * k
        val oOff = i * n
        for (j in 0 until n) {
            val wOff = j * k
            var sum = 0.0f
            for (p in 0 until k) sum += a[aOff + p] * w[wOff + p]
            out[oOff + j] = sum
        }
    }
    return out
}

private fun applyRopeInplace(x: FloatArray, T: Int, nHead: Int, headDim: Int, positions: IntArray) {
    val halfD = headDim / 2
    val halfRot = headDim / 4
    val freqs = FloatArray(halfRot) { i ->
        val t = if (halfRot > 1) i.toFloat() / (halfRot - 1).toFloat() else 0.0f
        (1.0f / 1024.0f).pow(t)
    }
    for (ti in 0 until T) {
        val pos = positions[ti].toFloat()
        for (h in 0 until nHead) {
            val base = (ti * nHead + h) * headDim
            for (i in 0 until halfRot) {
                val theta = pos * freqs[i]
                val c = cos(theta)
                val s = sin(theta)
                val x1 = x[base + i]
                val x2 = x[base + halfD + i]
                x[base + i] = x1 * c + x2 * s
                x[base + halfD + i] = -x1 * s + x2 * c
            }
        }
    }
}

private fun timeEmbed(model: Model, tVec: FloatArray): FloatArray {
    val w1 = model.tensor("time_embed.fc1.weight")
    val b1 = model.tensor("time_embed.fc1.bias").data
    val w2 = model.tensor("time_embed.fc2.weight")
    val b2 = model.tensor("time_embed.fc2.bias").data
    val T = tVec.size
    val inDim = w1.shape[1]
    val hidDim = w1.shape[0]
    val outDim = w2.shape[0]
    val half = inDim / 2
    val denom = max(half - 1, 1).toFloat()
    val sinCos = FloatArray(T * inDim)
    for (ti in 0 until T) {
        for (i in 0 until half) {
            val freq = exp(-ln(10000.0f) * i.toFloat() / denom)
            val arg = tVec[ti] * freq
            sinCos[ti * inDim + i] = sin(arg)
            sinCos[ti * inDim + half + i] = cos(arg)
        }
    }
    val h = matmulT(sinCos, w1.data, T, inDim, hidDim)
    for (ti in 0 until T) {
        for (j in 0 until hidDim) {
            val v = h[ti * hidDim + j] + b1[j]
            h[ti * hidDim + j] = v / (1.0f + exp(-v))
        }
    }
    val out = matmulT(h, w2.data, T, hidDim, outDim)
    for (ti in 0 until T) {
        for (j in 0 until outDim) out[ti * outDim + j] += b2[j]
    }
    return out
}

// --- Forward Pass (MDLM & BD3-LM Block Diffusion) ---

fun forward(
    model: Model,
    tokenIds: IntArray,
    xClean: IntArray? = null,
    blockSize: Int = 0,
    tCond: FloatArray? = null,
): FloatArray {
    val cfg = model.cfg
    val L = tokenIds.size
    val isBlock = xClean != null
    val T = if (isBlock) 2 * L else L
    val D = cfg.modelDim
    val H = cfg.numHeads
    val hd = cfg.headDim
    val nLayers = cfg.numLayers
    val scale = cfg.attnScale ?: if (hd == 128) 0.12f else 1.0f / sqrt(hd.toFloat())

    val ids = IntArray(T)
    val positions = IntArray(T)
    for (i in 0 until L) {
        ids[i] = tokenIds[i]
        positions[i] = i
    }
    if (isBlock && xClean != null) {
        for (i in 0 until L) {
            ids[L + i] = xClean[i]
            positions[L + i] = i
        }
    }

    val embedW = model.tensor("embed.weight").data
    val xRaw = FloatArray(T * D)
    for (t in 0 until T) embedW.copyInto(xRaw, destinationOffset = t * D, startIndex = ids[t] * D, endIndex = ids[t] * D + D)
    val x = rmsNorm(xRaw, T, D, model.tensor("norm_in.gains").data)

    if (cfg.useTimeCond && tCond != null && model.tensors.containsKey("time_embed.fc1.weight")) {
        val tVec = FloatArray(T)
        for (i in 0 until L) {
            val idx = min(if (isBlock) i / blockSize else i, tCond.size - 1)
            tVec[i] = tCond[idx]
        }
        val te = timeEmbed(model, tVec)
        for (i in x.indices) x[i] += te[i]
    }

    val nVe = if (cfg.useValueEmbeds && nLayers >= 2) min(3, nLayers / 2) else 0
    val ves = Array(nVe) { k ->
        val veW = model.tensor("value_embeds.$k.weight").data
        FloatArray(T * D).also { ve ->
            for (t in 0 until T) veW.copyInto(ve, destinationOffset = t * D, startIndex = ids[t] * D, endIndex = ids[t] * D + D)
        }
    }

    val nSkips = if (cfg.useUnetSkips && nLayers >= 2) nLayers / 2 else 0
    val decStart = nLayers - nSkips
    val skipWeights = if (nSkips > 0) model.tensor("skip_weights").data else null
    val skips = ArrayDeque<FloatArray>()

    val qBuf = FloatArray(T * D)
    val kBuf = FloatArray(T * D)
    val vBuf = FloatArray(T * D)
    val attnOut = FloatArray(T * D)
    val scores = FloatArray(T)

    for (layer in 0 until nLayers) {
        if (nSkips > 0 && layer >= decStart && skipWeights != null) {
            val sw = skipWeights[layer - decStart]
            val saved = skips.removeLast()
            for (i in x.indices) x[i] += sw * saved[i]
        }

        val p = "blocks.$layer"
        val xNorm1 = rmsNorm(x, T, D, model.tensor("$p.norm1.gains").data)
        val qkv = matmulT(xNorm1, model.tensor("$p.attn.qkv.weight").data, T, D, 3 * D)
        for (t in 0 until T) {
            val b = t * 3 * D
            qkv.copyInto(qBuf, destinationOffset = t * D, startIndex = b, endIndex = b + D)
            qkv.copyInto(kBuf, destinationOffset = t * D, startIndex = b + D, endIndex = b + 2 * D)
            qkv.copyInto(vBuf, destinationOffset = t * D, startIndex = b + 2 * D, endIndex = b + 3 * D)
        }

        val veIdx = when {
            layer < nVe -> layer
            layer >= nLayers - nVe -> nLayers - 1 - layer
            else -> -1
        }
        val veLambT = model.tensors["$p.attn.ve_lamb"]
        if (veIdx >= 0 && veLambT != null) {
            val lamb = veLambT.data[0]
            val oneMinus = 1.0f - lamb
            val ve = ves[veIdx]
            for (i in 0 until T * D) vBuf[i] = oneMinus * vBuf[i] + lamb * ve[i]
        }

        val qNorm = rmsNorm(qBuf, T * H, hd, null)
        val kNorm = rmsNorm(kBuf, T * H, hd, null)
        applyRopeInplace(qNorm, T, H, hd, positions)
        applyRopeInplace(kNorm, T, H, hd, positions)

        attnOut.fill(0.0f)
        for (h in 0 until H) {
            for (qi in 0 until T) {
                val qBase = (qi * H + h) * hd
                val qIsClean = isBlock && qi >= L
                val bq = if (isBlock) (if (qIsClean) qi - L else qi) / blockSize else 0

                var maxScore = Float.NEGATIVE_INFINITY
                for (ki in 0 until T) {
                    val allowed = if (!isBlock) {
                        true
                    } else {
                        val kIsClean = ki >= L
                        val bk = (if (kIsClean) ki - L else ki) / blockSize
                        if (qIsClean) (kIsClean && bk <= bq) else (if (kIsClean) bk < bq else bk == bq)
                    }
                    if (!allowed) {
                        scores[ki] = Float.NEGATIVE_INFINITY
                        continue
                    }
                    val kBase = (ki * H + h) * hd
                    var dot = 0.0f
                    for (d in 0 until hd) dot += qNorm[qBase + d] * kNorm[kBase + d]
                    val s = dot * scale
                    scores[ki] = s
                    if (s > maxScore) maxScore = s
                }

                var sumExp = 0.0f
                for (ki in 0 until T) {
                    val e = if (scores[ki] == Float.NEGATIVE_INFINITY) 0.0f else exp(scores[ki] - maxScore)
                    scores[ki] = e
                    sumExp += e
                }
                val invSum = 1.0f / sumExp
                val oBase = (qi * H + h) * hd
                for (ki in 0 until T) {
                    val w = scores[ki] * invSum
                    if (w == 0.0f) continue
                    val vBase = (ki * H + h) * hd
                    for (d in 0 until hd) attnOut[oBase + d] += w * vBuf[vBase + d]
                }
            }
        }

        val attnProj = matmulT(attnOut, model.tensor("$p.attn.proj.weight").data, T, D, D)
        for (i in x.indices) x[i] += attnProj[i]

        val xNorm2 = rmsNorm(x, T, D, model.tensor("$p.norm2.gains").data)
        val fcT = model.tensor("$p.mlp.fc.weight")
        val mlpDim = fcT.shape[0]
        val hMlp = matmulT(xNorm2, fcT.data, T, D, mlpDim)
        for (i in hMlp.indices) {
            val r = if (hMlp[i] > 0.0f) hMlp[i] else 0.0f
            hMlp[i] = r * r
        }
        val mlpOut = matmulT(hMlp, model.tensor("$p.mlp.proj.weight").data, T, mlpDim, D)
        for (i in x.indices) x[i] += mlpOut[i]

        if (nSkips > 0 && layer < nSkips) skips.addLast(x.copyOf())
    }

    val xOut = rmsNorm(x, T, D, model.tensor("norm_out.gains").data)
    val lmHead = model.tensor("lm_head.weight")
    val V = lmHead.shape[0]
    val logits = matmulT(xOut, lmHead.data, L, D, V)
    if (cfg.logitSoftcap > 0.0f) {
        val cap = cfg.logitSoftcap
        val cap2 = cap * cap
        for (i in logits.indices) {
            val v = logits[i]
            logits[i] = (cap * v) / sqrt(v * v + cap2)
        }
    }
    return logits
}

// --- Confidence-based Parallel Unmasking Generation ---

private class Sampled(val pos: Int, val tok: Int, val conf: Float)

private fun sampleRow(
    logits: FloatArray,
    rowOff: Int,
    realVocab: Int,
    temp: Float,
    topK: Int,
    rng: Random,
): Pair<Int, Float> {
    if (temp <= 0.0f) {
        var maxV = Float.NEGATIVE_INFINITY
        var best = 0
        for (i in 0 until realVocab) {
            val v = logits[rowOff + i]
            if (v > maxV) {
                maxV = v
                best = i
            }
        }
        var sumExp = 0.0f
        for (i in 0 until realVocab) sumExp += exp(logits[rowOff + i] - maxV)
        return best to (1.0f / sumExp)
    }
    val scaled = FloatArray(realVocab) { i -> logits[rowOff + i] / temp }
    if (topK > 0 && topK < realVocab) {
        val sorted = scaled.copyOf().also { it.sort() }
        val cutoff = sorted[realVocab - topK]
        for (i in 0 until realVocab) if (scaled[i] < cutoff) scaled[i] = Float.NEGATIVE_INFINITY
    }
    var maxV = Float.NEGATIVE_INFINITY
    for (i in 0 until realVocab) if (scaled[i] > maxV) maxV = scaled[i]
    val probs = FloatArray(realVocab)
    var sumExp = 0.0f
    for (i in 0 until realVocab) {
        val e = if (scaled[i] == Float.NEGATIVE_INFINITY) 0.0f else exp(scaled[i] - maxV)
        probs[i] = e
        sumExp += e
    }
    val r = rng.nextDouble()
    var cdf = 0.0
    for (i in 0 until realVocab) {
        val p = probs[i] / sumExp
        cdf += p.toDouble()
        if (r <= cdf || i == realVocab - 1) return i to p
    }
    return (realVocab - 1) to (probs[realVocab - 1] / sumExp)
}

private fun unmaskStep(
    x: IntArray,
    offset: Int,
    logits: FloatArray,
    logitRowStart: Int,
    V: Int,
    masked: List<Int>,
    stepsLeft: Int,
    temp: Float,
    topK: Int,
    realVocab: Int,
    rng: Random,
) {
    val cands = masked.map { pos ->
        val (tok, conf) = sampleRow(logits, (logitRowStart + pos) * V, realVocab, temp, topK, rng)
        Sampled(pos, tok, conf)
    }.sortedByDescending { it.conf }
    val k = if (stepsLeft == 1) masked.size else min(masked.size, max(1, ceil(masked.size.toDouble() / stepsLeft).toInt()))
    for (i in 0 until k) x[offset + cands[i].pos] = cands[i].tok
}

fun generateMdlm(
    model: Model,
    seqLen: Int,
    steps: Int,
    promptIds: IntArray,
    temp: Float,
    topK: Int,
    seed: Int,
): IntArray {
    val maskId = model.cfg.maskId
    val realVocab = model.cfg.realVocabSize
    val V = model.cfg.vocabSize
    val rng = Random(seed)
    val x = IntArray(seqLen) { maskId }
    for (i in 0 until min(promptIds.size, seqLen)) x[i] = promptIds[i]

    for (step in 0 until steps) {
        val masked = (0 until seqLen).filter { x[it] == maskId }
        if (masked.isEmpty()) break
        val tVal = (masked.size.toFloat() / seqLen.toFloat()).coerceIn(EVAL_EPS, 1.0f)
        val logits = forward(model, x, null, 0, floatArrayOf(tVal))
        unmaskStep(x, 0, logits, 0, V, masked, steps - step, temp, topK, realVocab, rng)
    }
    return x
}

fun generateBlock(
    model: Model,
    numBlocks: Int,
    blockSize: Int,
    stepsPerBlock: Int,
    promptIds: IntArray,
    temp: Float,
    topK: Int,
    seed: Int,
): IntArray {
    val maskId = model.cfg.maskId
    val realVocab = model.cfg.realVocabSize
    val V = model.cfg.vocabSize
    val rng = Random(seed)
    val totalLen = numBlocks * blockSize
    val xClean = IntArray(totalLen)
    val xNoisy = IntArray(totalLen) { maskId }
    var startBlk = 0
    if (promptIds.isNotEmpty()) {
        val pLen = min(promptIds.size, totalLen)
        val full = (pLen / blockSize) * blockSize
        for (i in 0 until full) xClean[i] = promptIds[i]
        for (i in 0 until pLen) xNoisy[i] = promptIds[i]
        startBlk = full / blockSize
    }
    for (blk in startBlk until numBlocks) {
        val b0 = blk * blockSize
        val b1 = (blk + 1) * blockSize
        for (step in 0 until stepsPerBlock) {
            val masked = (0 until blockSize).filter { xNoisy[b0 + it] == maskId }
            if (masked.isEmpty()) break
            val tBlocks = FloatArray(blk + 1) { EVAL_EPS }
            tBlocks[blk] = (masked.size.toFloat() / blockSize.toFloat()).coerceIn(EVAL_EPS, 1.0f)
            val logits = forward(model, xNoisy.copyOfRange(0, b1), xClean.copyOfRange(0, b1), blockSize, tBlocks)
            unmaskStep(xNoisy, b0, logits, b0, V, masked, stepsPerBlock - step, temp, topK, realVocab, rng)
        }
        xNoisy.copyInto(xClean, destinationOffset = b0, startIndex = b0, endIndex = b1)
    }
    return xClean
}

// --- Verification & CLI ---

private fun verify(model: Model, refPath: String) {
    val refJson = File(refPath).readText()
    val blockSize = jsonInt(refJson, "block_size", 4)
    val xNoisy = jsonIntArray(refJson, "x_noisy")
    val xClean = jsonIntArray(refJson, "x_clean")
    val mdlmArgmax = jsonIntArray(refJson, "mdlm_argmax")
    val mdlmRef = jsonFloatArray(refJson, "mdlm_logits_flat")
    val blkArgmax = jsonIntArray(refJson, "block_argmax")
    val blkRef = jsonFloatArray(refJson, "block_logits_flat")

    val V = model.cfg.vocabSize
    fun check(label: String, logits: FloatArray, refFlat: FloatArray, refArgmax: IntArray): Boolean {
        var maxDiff = 0.0f
        for (i in refFlat.indices) maxDiff = max(maxDiff, abs(logits[i] - refFlat[i]))
        var matches = 0
        for (t in refArgmax.indices) {
            var best = 0
            for (v in 1 until V) if (logits[t * V + v] > logits[t * V + best]) best = v
            if (best == refArgmax[t]) matches++
        }
        println(String.format(Locale.US, "%s: max_abs_diff=%.6e argmax=%d/%d", label, maxDiff, matches, refArgmax.size))
        return matches == refArgmax.size
    }

    val ok1 = check("MDLM ", forward(model, xNoisy), mdlmRef, mdlmArgmax)
    val ok2 = check("Block", forward(model, xNoisy, xClean, blockSize), blkRef, blkArgmax)
    if (!ok1 || !ok2) exitProcess(1)
}

fun main(args: Array<String>) {
    fun getArg(flag: String, default: String = ""): String {
        val idx = args.indexOf(flag)
        return if (idx >= 0 && idx + 1 < args.size) args[idx + 1] else default
    }

    val weightsPath = getArg("--weights")
    if (weightsPath.isEmpty()) {
        System.err.println("Usage: java -jar diffusion_picogpt.jar --weights <model.bin> [--verify <ref.json> | --mode mdlm|block]")
        exitProcess(1)
    }

    val model = loadDpic(weightsPath)
    val verifyPath = getArg("--verify")
    if (verifyPath.isNotEmpty()) {
        verify(model, verifyPath)
        return
    }

    val mode = getArg("--mode", "mdlm")
    val promptStr = getArg("--prompt-ids")
    val promptIds = if (promptStr.isEmpty()) IntArray(0) else promptStr.split(',').map { it.trim().toInt() }.toIntArray()
    val temp = getArg("--temperature", "0.8").toFloat()
    val topK = getArg("--top-k", "50").toInt()
    val seed = getArg("--seed", "42").toInt()

    val out = if (mode == "block") {
        generateBlock(
            model,
            getArg("--num-blocks", "4").toInt(),
            getArg("--block-size", "16").toInt(),
            getArg("--steps", "8").toInt(),
            promptIds, temp, topK, seed,
        )
    } else {
        generateMdlm(
            model,
            getArg("--seq-len", "32").toInt(),
            getArg("--steps", "16").toInt(),
            promptIds, temp, topK, seed,
        )
    }
    println("Generated token IDs: ${out.joinToString(" ")}")
}
