// diffusion_picogpt.swift — Zero-dependency single-file Swift 6 inference for Diffusion-NanoGPT.
// Supports fp32 and per-row int8 DPIC v1 .bin weights, MDLM bidirectional diffusion,
// BD3-LM Block Diffusion, and confidence-based parallel unmasking.
//
// Build:
//   swiftc -O diffusion_picogpt.swift -o diffusion_picogpt

import Foundation

let rmsEps: Float = Float.ulpOfOne
let evalEps: Float = 1e-3

struct Config {
    let vocabSize: Int
    let realVocabSize: Int
    let maskId: Int
    let numLayers: Int
    let modelDim: Int
    let numHeads: Int
    let headDim: Int
    let logitSoftcap: Float
    let attnScale: Float
    let useUnetSkips: Bool
    let useValueEmbeds: Bool
    let useTimeCond: Bool
}

enum TensorData {
    case f32([Float])
    case int8(scales: [Float], qdata: [Int8])
}

struct Tensor {
    let shape: [Int]
    let data: TensorData

    var floats: [Float] {
        if case .f32(let arr) = data { return arr }
        fatalError("expected fp32 tensor")
    }

    func embedRow(_ idx: Int, into dst: inout [Float], offset: Int) {
        let cols = shape[1]
        let base = idx * cols
        switch data {
        case .f32(let arr):
            for c in 0..<cols { dst[offset + c] = arr[base + c] }
        case .int8(let scales, let qdata):
            let sc = scales[idx]
            for c in 0..<cols { dst[offset + c] = Float(qdata[base + c]) * sc }
        }
    }

    func matmulT(_ x: [Float], tLen: Int, into y: inout [Float]) {
        let rows = shape[0], cols = shape[1]
        switch data {
        case .f32(let w):
            w.withUnsafeBufferPointer { wp in
                x.withUnsafeBufferPointer { xp in
                    y.withUnsafeMutableBufferPointer { yp in
                        for t in 0..<tLen {
                            let xb = t * cols, yb = t * rows
                            for r in 0..<rows {
                                let wb = r * cols
                                var acc: Float = 0
                                for c in 0..<cols { acc += xp[xb + c] * wp[wb + c] }
                                yp[yb + r] = acc
                            }
                        }
                    }
                }
            }
        case .int8(let scales, let qdata):
            qdata.withUnsafeBufferPointer { qp in
                scales.withUnsafeBufferPointer { sp in
                    x.withUnsafeBufferPointer { xp in
                        y.withUnsafeMutableBufferPointer { yp in
                            for t in 0..<tLen {
                                let xb = t * cols, yb = t * rows
                                for r in 0..<rows {
                                    let wb = r * cols
                                    var acc: Float = 0
                                    for c in 0..<cols { acc += xp[xb + c] * Float(qp[wb + c]) }
                                    yp[yb + r] = acc * sp[r]
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

struct Block {
    let norm1: Tensor
    let qkv: Tensor
    let proj: Tensor
    let veLamb: Float?
    let norm2: Tensor
    let fc: Tensor
    let mlpProj: Tensor
}

struct Model {
    let cfg: Config
    let embed: Tensor
    let normIn: Tensor
    let normOut: Tensor
    let lmHead: Tensor
    let skipWeights: Tensor?
    let valueEmbeds: [Tensor]
    let timeEmbed: (Tensor, Tensor, Tensor, Tensor)?
    let blocks: [Block]
    let qkvDim: Int
    let mlpDim: Int
}

func align4(_ n: Int) -> Int { (n + 3) & ~3 }

func readU32(_ bytes: [UInt8], _ off: inout Int) -> UInt32 {
    let v = UInt32(bytes[off])
        | (UInt32(bytes[off + 1]) << 8)
        | (UInt32(bytes[off + 2]) << 16)
        | (UInt32(bytes[off + 3]) << 24)
    off += 4
    return v
}

func readF32Array(_ bytes: [UInt8], _ off: inout Int, _ count: Int) -> [Float] {
    var out = [Float](repeating: 0, count: count)
    for i in 0..<count {
        out[i] = Float(bitPattern: readU32(bytes, &off))
    }
    return out
}

func loadModel(path: String) -> Model {
    guard let data = FileManager.default.contents(atPath: path) else {
        fputs("error: cannot open '\(path)'\n", stderr)
        exit(1)
    }
    let bytes = [UInt8](data)
    guard bytes.count >= 16, String(bytes: bytes[0..<4], encoding: .ascii) == "DPIC" else {
        fputs("error: invalid DPIC file\n", stderr)
        exit(1)
    }
    var off = 4
    let version = readU32(bytes, &off)
    _ = readU32(bytes, &off)
    let cfgLen = Int(readU32(bytes, &off))
    guard version == 1 else { fputs("error: unsupported DPIC version\n", stderr); exit(1) }
    let cfgData = Data(bytes[off..<(off + cfgLen)])
    off = align4(off + cfgLen)

    guard let raw = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] else {
        fputs("error: invalid config JSON\n", stderr)
        exit(1)
    }
    let intVal = { (k: String, d: Int) -> Int in (raw[k] as? NSNumber)?.intValue ?? d }
    let boolVal = { (k: String, d: Bool) -> Bool in (raw[k] as? NSNumber)?.boolValue ?? d }
    let optFloat = { (k: String) -> Float? in (raw[k] as? NSNumber)?.floatValue }

    let numHeads = intVal("num_heads", 0)
    let modelDim = intVal("model_dim", 0)
    let headDim = intVal("head_dim", numHeads > 0 ? modelDim / numHeads : 0)
    let realVocab = intVal("real_vocab_size", 50257)
    let attnScale = optFloat("attn_scale") ?? (headDim == 128 ? 0.12 : 1.0 / sqrt(Float(headDim)))
    let cfg = Config(
        vocabSize: intVal("vocab_size", 50258),
        realVocabSize: realVocab,
        maskId: intVal("mask_id", realVocab),
        numLayers: intVal("num_layers", 0),
        modelDim: modelDim,
        numHeads: numHeads,
        headDim: headDim,
        logitSoftcap: optFloat("logit_softcap") ?? 15.0,
        attnScale: attnScale,
        useUnetSkips: boolVal("use_unet_skips", true),
        useValueEmbeds: boolVal("use_value_embeds", true),
        useTimeCond: boolVal("use_time_cond", false)
    )

    let nTensors = Int(readU32(bytes, &off))
    var tensors: [String: Tensor] = [:]
    tensors.reserveCapacity(nTensors)
    for _ in 0..<nTensors {
        let nLen = Int(readU32(bytes, &off))
        let name = String(bytes: bytes[off..<(off + nLen)], encoding: .utf8)!
        off = align4(off + nLen)
        let ndim = Int(readU32(bytes, &off))
        var shape = [Int]()
        var nelem = 1
        for _ in 0..<ndim {
            let d = Int(readU32(bytes, &off))
            shape.append(d)
            nelem *= d
        }
        let dtype = readU32(bytes, &off)
        let tdata: TensorData
        if dtype == 0 {
            tdata = .f32(readF32Array(bytes, &off, nelem))
        } else if dtype == 1 {
            let rows = shape[0], cols = shape[1]
            let scales = readF32Array(bytes, &off, rows)
            let count = rows * cols
            var qdata = [Int8](repeating: 0, count: count)
            for i in 0..<count { qdata[i] = Int8(bitPattern: bytes[off + i]) }
            off = align4(off + count)
            tdata = .int8(scales: scales, qdata: qdata)
        } else {
            fatalError("unsupported dtype \(dtype)")
        }
        tensors[name] = Tensor(shape: shape, data: tdata)
    }

    func req(_ k: String) -> Tensor {
        guard let t = tensors[k] else { fatalError("missing tensor \(k)") }
        return t
    }

    let nVe = (cfg.useValueEmbeds && cfg.numLayers >= 2) ? min(3, cfg.numLayers / 2) : 0
    let valueEmbeds = (0..<nVe).map { req("value_embeds.\($0).weight") }
    let skipWeights = (cfg.useUnetSkips && cfg.numLayers >= 2) ? req("skip_weights") : nil
    let timeEmbed: (Tensor, Tensor, Tensor, Tensor)? =
        (cfg.useTimeCond && tensors["time_embed.fc1.weight"] != nil)
        ? (req("time_embed.fc1.weight"), req("time_embed.fc1.bias"),
           req("time_embed.fc2.weight"), req("time_embed.fc2.bias"))
        : nil

    var blocks = [Block]()
    for i in 0..<cfg.numLayers {
        let p = "blocks.\(i)"
        blocks.append(Block(
            norm1: req("\(p).norm1.gains"),
            qkv: req("\(p).attn.qkv.weight"),
            proj: req("\(p).attn.proj.weight"),
            veLamb: tensors["\(p).attn.ve_lamb"]?.floats[0],
            norm2: req("\(p).norm2.gains"),
            fc: req("\(p).mlp.fc.weight"),
            mlpProj: req("\(p).mlp.proj.weight")
        ))
    }

    return Model(
        cfg: cfg,
        embed: req("embed.weight"),
        normIn: req("norm_in.gains"),
        normOut: req("norm_out.gains"),
        lmHead: req("lm_head.weight"),
        skipWeights: skipWeights,
        valueEmbeds: valueEmbeds,
        timeEmbed: timeEmbed,
        blocks: blocks,
        qkvDim: cfg.numHeads * cfg.headDim,
        mlpDim: blocks[0].fc.shape[0]
    )
}

func rmsNorm(_ src: [Float], gains: [Float]?, rows: Int, dim: Int, into dst: inout [Float]) {
    for r in 0..<rows {
        let base = r * dim
        var ss: Float = 0
        for i in 0..<dim { let v = src[base + i]; ss += v * v }
        let inv = 1.0 / sqrt(ss / Float(dim) + rmsEps)
        if let g = gains {
            for i in 0..<dim { dst[base + i] = src[base + i] * inv * g[i] }
        } else {
            for i in 0..<dim { dst[base + i] = src[base + i] * inv }
        }
    }
}

func rmsNormInplace(_ buf: inout [Float], offset: Int, dim: Int) {
    var ss: Float = 0
    for i in 0..<dim { let v = buf[offset + i]; ss += v * v }
    let inv = 1.0 / sqrt(ss / Float(dim) + rmsEps)
    for i in 0..<dim { buf[offset + i] *= inv }
}

func applyRope(_ buf: inout [Float], offset: Int, headDim: Int, pos: Int, freqs: [Float]) {
    let half = headDim / 2
    for i in 0..<freqs.count {
        let theta = Float(pos) * freqs[i]
        let c = cos(theta), s = sin(theta)
        let a = buf[offset + i], b = buf[offset + half + i]
        buf[offset + i] = a * c + b * s
        buf[offset + half + i] = -a * s + b * c
    }
}

func addTimeEmbed(_ te: (Tensor, Tensor, Tensor, Tensor), x: inout [Float], tVec: [Float]) {
    let (w1, b1, w2, b2) = te
    let tLen = tVec.count, dIn = w1.shape[1], hDim = w1.shape[0], dOut = w2.shape[0]
    let half = dIn / 2
    let denom = Float(max(half - 1, 1))
    var sinBuf = [Float](repeating: 0, count: tLen * dIn)
    for t in 0..<tLen {
        for i in 0..<half {
            let freq = exp(-log(Float(10000.0)) * Float(i) / denom)
            let arg = tVec[t] * freq
            sinBuf[t * dIn + i] = sin(arg)
            sinBuf[t * dIn + half + i] = cos(arg)
        }
    }
    var h = [Float](repeating: 0, count: tLen * hDim)
    w1.matmulT(sinBuf, tLen: tLen, into: &h)
    let b1f = b1.floats
    for t in 0..<tLen {
        for i in 0..<hDim {
            let v = h[t * hDim + i] + b1f[i]
            h[t * hDim + i] = v / (1.0 + exp(-v))
        }
    }
    var out = [Float](repeating: 0, count: tLen * dOut)
    w2.matmulT(h, tLen: tLen, into: &out)
    let b2f = b2.floats
    for t in 0..<tLen {
        for i in 0..<dOut {
            x[t * dOut + i] += out[t * dOut + i] + b2f[i]
        }
    }
}

func forward(
    _ m: Model,
    xNoisy: [Int],
    xClean: [Int]? = nil,
    blockSize: Int = 0,
    tVals: [Float]? = nil
) -> [Float] {
    let c = m.cfg
    let l = xNoisy.count
    let isBlock = (xClean != nil)
    let tLen = isBlock ? 2 * l : l
    let d = c.modelDim, hCnt = c.numHeads, hd = c.headDim, qd = m.qkvDim

    var ids = xNoisy
    var pos = Array(0..<l)
    if let xc = xClean {
        ids.append(contentsOf: xc)
        pos.append(contentsOf: 0..<l)
    }

    let halfRot = hd / 4
    let freqs: [Float] = (0..<halfRot).map { i in
        let frac: Float = halfRot > 1 ? Float(i) / Float(halfRot - 1) : 0.0
        return pow(Float(1.0 / 1024.0), frac)
    }

    var x = [Float](repeating: 0, count: tLen * d)
    for t in 0..<tLen { m.embed.embedRow(ids[t], into: &x, offset: t * d) }
    var xn = [Float](repeating: 0, count: tLen * d)
    rmsNorm(x, gains: m.normIn.floats, rows: tLen, dim: d, into: &xn)
    x = xn

    if let te = m.timeEmbed, let tv = tVals {
        var tVec = [Float](repeating: 0, count: tLen)
        if isBlock {
            for i in 0..<l { tVec[i] = tv[i / blockSize] }
        } else {
            for i in 0..<l { tVec[i] = tv[0] }
        }
        addTimeEmbed(te, x: &x, tVec: tVec)
    }

    let ves: [[Float]] = m.valueEmbeds.map { veW in
        var buf = [Float](repeating: 0, count: tLen * qd)
        for t in 0..<tLen { veW.embedRow(ids[t], into: &buf, offset: t * qd) }
        return buf
    }

    let nSkips = m.skipWeights != nil ? c.numLayers / 2 : 0
    let decStart = c.numLayers - nSkips
    var skips = [[Float]]()

    var qkv = [Float](repeating: 0, count: tLen * 3 * qd)
    var attnOut = [Float](repeating: 0, count: tLen * qd)
    var projOut = [Float](repeating: 0, count: tLen * d)
    var mlpH = [Float](repeating: 0, count: tLen * m.mlpDim)
    var scores = [Float](repeating: 0, count: tLen)

    for (layer, blk) in m.blocks.enumerated() {
        if nSkips > 0 && layer >= decStart {
            let sw = m.skipWeights!.floats[layer - decStart]
            let sk = skips.removeLast()
            for i in 0..<x.count { x[i] += sw * sk[i] }
        }

        rmsNorm(x, gains: blk.norm1.floats, rows: tLen, dim: d, into: &xn)
        blk.qkv.matmulT(xn, tLen: tLen, into: &qkv)

        let nVe = ves.count
        let veIdx: Int? = layer < nVe ? layer : (layer >= c.numLayers - nVe ? c.numLayers - 1 - layer : nil)
        if let vi = veIdx, let lam = blk.veLamb {
            let oneM = 1.0 - lam
            let ve = ves[vi]
            for t in 0..<tLen {
                let vb = t * 3 * qd + 2 * qd
                let veb = t * qd
                for j in 0..<qd { qkv[vb + j] = oneM * qkv[vb + j] + lam * ve[veb + j] }
            }
        }

        for t in 0..<tLen {
            let base = t * 3 * qd
            for h in 0..<hCnt {
                let qo = base + h * hd
                rmsNormInplace(&qkv, offset: qo, dim: hd)
                applyRope(&qkv, offset: qo, headDim: hd, pos: pos[t], freqs: freqs)
                let ko = base + qd + h * hd
                rmsNormInplace(&qkv, offset: ko, dim: hd)
                applyRope(&qkv, offset: ko, headDim: hd, pos: pos[t], freqs: freqs)
            }
        }

        for h in 0..<hCnt {
            for qi in 0..<tLen {
                let qo = qi * 3 * qd + h * hd
                let qClean = isBlock && qi >= l
                let bq = isBlock ? (qi % l) / blockSize : 0
                var maxS = -Float.infinity
                for ki in 0..<tLen {
                    if isBlock {
                        let kClean = ki >= l
                        let bk = (ki % l) / blockSize
                        let ok = (!qClean && !kClean) ? (bq == bk)
                            : (!qClean && kClean) ? (bk < bq)
                            : (qClean && kClean) ? (bk <= bq) : false
                        if !ok { scores[ki] = -Float.infinity; continue }
                    }
                    let ko = ki * 3 * qd + qd + h * hd
                    var dot: Float = 0
                    for j in 0..<hd { dot += qkv[qo + j] * qkv[ko + j] }
                    let s = dot * c.attnScale
                    scores[ki] = s
                    if s > maxS { maxS = s }
                }
                var sumE: Float = 0
                for ki in 0..<tLen {
                    let e = scores[ki].isFinite ? exp(scores[ki] - maxS) : 0
                    scores[ki] = e
                    sumE += e
                }
                let invSum = 1.0 / sumE
                let ob = qi * qd + h * hd
                for j in 0..<hd { attnOut[ob + j] = 0 }
                for ki in 0..<tLen {
                    let w = scores[ki] * invSum
                    if w == 0 { continue }
                    let vo = ki * 3 * qd + 2 * qd + h * hd
                    for j in 0..<hd { attnOut[ob + j] += w * qkv[vo + j] }
                }
            }
        }

        blk.proj.matmulT(attnOut, tLen: tLen, into: &projOut)
        for i in 0..<x.count { x[i] += projOut[i] }

        rmsNorm(x, gains: blk.norm2.floats, rows: tLen, dim: d, into: &xn)
        blk.fc.matmulT(xn, tLen: tLen, into: &mlpH)
        for i in 0..<mlpH.count {
            let r = mlpH[i] > 0 ? mlpH[i] : 0
            mlpH[i] = r * r
        }
        blk.mlpProj.matmulT(mlpH, tLen: tLen, into: &projOut)
        for i in 0..<x.count { x[i] += projOut[i] }

        if nSkips > 0 && layer < nSkips { skips.append(x) }
    }

    rmsNorm(x, gains: m.normOut.floats, rows: l, dim: d, into: &xn)
    var logits = [Float](repeating: 0, count: l * c.vocabSize)
    m.lmHead.matmulT(xn, tLen: l, into: &logits)
    if c.logitSoftcap > 0 {
        let cap = c.logitSoftcap, cap2 = cap * cap
        for i in 0..<logits.count {
            let v = logits[i]
            logits[i] = cap * v / sqrt(v * v + cap2)
        }
    }
    return logits
}

func rngF32(_ state: inout UInt64) -> Float {
    state &+= 0x9e3779b97f4a7c15
    var z = state
    z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
    z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
    return Float((z ^ (z >> 31)) >> 40) * (1.0 / 16777216.0)
}

func sampleRow(_ logits: [Float], offset: Int, realVocab: Int, temperature: Float, topK: Int, rng: inout UInt64) -> (Int, Float) {
    if temperature <= 0 {
        var best = 0, maxV = logits[offset]
        for i in 1..<realVocab {
            let v = logits[offset + i]
            if v > maxV { maxV = v; best = i }
        }
        var sum: Float = 0
        for i in 0..<realVocab { sum += exp(logits[offset + i] - maxV) }
        return (best, 1.0 / sum)
    }
    var pairs = (0..<realVocab).map { (logits[offset + $0] / temperature, $0) }
    let k = (topK > 0 && topK < realVocab) ? topK : realVocab
    if k < realVocab { pairs.sort { $0.0 > $1.0 } }
    var maxV = -Float.infinity
    for i in 0..<k { if pairs[i].0 > maxV { maxV = pairs[i].0 } }
    var probs = [Float](repeating: 0, count: k)
    var sum: Float = 0
    for i in 0..<k {
        let p = exp(pairs[i].0 - maxV)
        probs[i] = p
        sum += p
    }
    let r = rngF32(&rng) * sum
    var cdf: Float = 0
    var pick = k - 1
    for i in 0..<k {
        cdf += probs[i]
        if cdf >= r { pick = i; break }
    }
    return (pairs[pick].1, probs[pick] / sum)
}

func unmaskStep(
    _ xView: inout [Int], viewOffset: Int, logits: [Float], logitsOffset: Int,
    vocab: Int, realVocab: Int, masked: [Int], stepsLeft: Int,
    temperature: Float, topK: Int, rng: inout UInt64
) {
    var scored = [(Float, Int, Int)]()
    scored.reserveCapacity(masked.count)
    for pos in masked {
        let (tok, conf) = sampleRow(logits, offset: logitsOffset + pos * vocab, realVocab: realVocab, temperature: temperature, topK: topK, rng: &rng)
        scored.append((conf, pos, tok))
    }
    scored.sort { $0.0 > $1.0 }
    let k = stepsLeft <= 1 ? masked.count : min(masked.count, max(1, (masked.count + stepsLeft - 1) / stepsLeft))
    for i in 0..<k { xView[viewOffset + scored[i].1] = scored[i].2 }
}

func generateMdlm(
    _ m: Model, seqLen: Int, steps: Int, prompt: [Int], suffix: [Int],
    temperature: Float, topK: Int, rng: inout UInt64
) -> [Int] {
    let maskId = m.cfg.maskId, v = m.cfg.vocabSize, rv = m.cfg.realVocabSize
    var x = [Int](repeating: maskId, count: seqLen)
    for i in 0..<min(prompt.count, seqLen) { x[i] = prompt[i] }
    let ns = min(suffix.count, seqLen)
    for i in 0..<ns { x[seqLen - ns + i] = suffix[i] }
    for step in 0..<steps {
        let masked = (0..<seqLen).filter { x[$0] == maskId }
        if masked.isEmpty { break }
        let t = min(1.0, max(evalEps, Float(masked.count) / Float(seqLen)))
        let logits = forward(m, xNoisy: x, tVals: [t])
        unmaskStep(&x, viewOffset: 0, logits: logits, logitsOffset: 0, vocab: v, realVocab: rv, masked: masked, stepsLeft: steps - step, temperature: temperature, topK: topK, rng: &rng)
    }
    return x
}

func generateBlock(
    _ m: Model, numBlocks: Int, blockSize: Int, stepsPerBlock: Int, prompt: [Int],
    temperature: Float, topK: Int, rng: inout UInt64
) -> [Int] {
    let maskId = m.cfg.maskId, v = m.cfg.vocabSize, rv = m.cfg.realVocabSize
    let total = numBlocks * blockSize
    var xClean = [Int](repeating: 0, count: total)
    var xNoisy = [Int](repeating: maskId, count: total)
    var startBlk = 0
    if !prompt.isEmpty {
        let np = min(prompt.count, total)
        let full = (np / blockSize) * blockSize
        for i in 0..<full { xClean[i] = prompt[i] }
        for i in 0..<np { xNoisy[i] = prompt[i] }
        startBlk = full / blockSize
    }
    for blk in startBlk..<numBlocks {
        let b0 = blk * blockSize, b1 = b0 + blockSize
        for step in 0..<stepsPerBlock {
            let masked = (0..<blockSize).filter { xNoisy[b0 + $0] == maskId }
            if masked.isEmpty { break }
            var tBlocks = [Float](repeating: evalEps, count: blk + 1)
            tBlocks[blk] = min(1.0, max(evalEps, Float(masked.count) / Float(blockSize)))
            let logits = forward(m, xNoisy: Array(xNoisy[0..<b1]), xClean: Array(xClean[0..<b1]), blockSize: blockSize, tVals: tBlocks)
            unmaskStep(&xNoisy, viewOffset: b0, logits: logits, logitsOffset: b0 * v, vocab: v, realVocab: rv, masked: masked, stepsLeft: stepsPerBlock - step, temperature: temperature, topK: topK, rng: &rng)
        }
        for i in b0..<b1 { xClean[i] = xNoisy[i] }
    }
    return xClean
}

func parseCsv(_ s: String) -> [Int] {
    s.isEmpty ? [] : s.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
}

func runCLI() {
    let args = CommandLine.arguments
    var weights = "", mode = "mdlm", tokensS = "", cleanS = "", promptS = "", suffixS = ""
    var seqLen = 64, steps = 32, blockSize = 16, numBlocks = 4, topK = 50
    var temperature: Float = 0.8
    var seed: UInt64 = 42

    var i = 1
    while i < args.count {
        switch args[i] {
        case "--weights": i += 1; weights = args[i]
        case "--mode": i += 1; mode = args[i]
        case "--tokens": i += 1; tokensS = args[i]
        case "--clean-tokens": i += 1; cleanS = args[i]
        case "--prompt-ids": i += 1; promptS = args[i]
        case "--suffix-ids": i += 1; suffixS = args[i]
        case "--seq-len": i += 1; seqLen = Int(args[i])!
        case "--steps": i += 1; steps = Int(args[i])!
        case "--block-size": i += 1; blockSize = Int(args[i])!
        case "--num-blocks": i += 1; numBlocks = Int(args[i])!
        case "--temperature": i += 1; temperature = Float(args[i])!
        case "--top-k": i += 1; topK = Int(args[i])!
        case "--seed": i += 1; seed = UInt64(args[i])!
        default: break
        }
        i += 1
    }
    guard !weights.isEmpty else {
        fputs("usage: \(args[0]) --weights <model.bin> [--mode mdlm|block|forward] ...\n", stderr)
        exit(1)
    }

    let model = loadModel(path: weights)
    if mode == "forward" {
        let toks = parseCsv(tokensS), clean = parseCsv(cleanS)
        guard !toks.isEmpty else { fputs("error: --tokens required\n", stderr); exit(1) }
        let logits = forward(model, xNoisy: toks, xClean: clean.isEmpty ? nil : clean, blockSize: blockSize)
        let v = model.cfg.vocabSize, rv = model.cfg.realVocabSize
        let argmax = (0..<toks.count).map { t -> String in
            var best = 0
            for j in 1..<rv { if logits[t * v + j] > logits[t * v + best] { best = j } }
            return String(best)
        }
        let vals = logits.map { String(format: "%.9g", $0) }
        print("{\"argmax\":[\(argmax.joined(separator: ","))],\"logits\":[\(vals.joined(separator: ","))]}")
    } else if mode == "block" {
        let out = generateBlock(model, numBlocks: numBlocks, blockSize: blockSize, stepsPerBlock: steps, prompt: parseCsv(promptS), temperature: temperature, topK: topK, rng: &seed)
        print(out.map(String.init).joined(separator: " "))
    } else {
        let out = generateMdlm(model, seqLen: seqLen, steps: steps, prompt: parseCsv(promptS), suffix: parseCsv(suffixS), temperature: temperature, topK: topK, rng: &seed)
        print(out.map(String.init).joined(separator: " "))
    }
}

runCLI()
