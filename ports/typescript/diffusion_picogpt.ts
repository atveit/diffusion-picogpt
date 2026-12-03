// diffusion-picogpt: Zero-dependency TypeScript port for Diffusion-NanoGPT (MDLM & BD3-LM Block Diffusion).
// Runs natively with Node 22.18+/25+: `node diffusion_picogpt.ts --weights ../test_tiny_fp32.bin --verify ../test_reference.json`

import fs from "node:fs";

const RMS_EPS = 1.1920929e-7; // float32 machine epsilon (matches PyTorch F.rms_norm & NumPy)
const EVAL_EPS = 1e-3;

interface ModelConfig {
  vocab_size: number;
  real_vocab_size?: number;
  mask_id?: number;
  num_layers: number;
  model_dim: number;
  num_heads: number;
  head_dim: number;
  logit_softcap?: number;
  use_unet_skips?: boolean;
  use_value_embeds?: boolean;
  use_time_cond?: boolean;
  attn_scale?: number | null;
}

interface Tensor {
  shape: number[];
  data: Float32Array;
}

interface Model {
  cfg: ModelConfig;
  tensors: Map<string, Tensor>;
}

function align4(off: number): number {
  return (off + 3) & ~3;
}

export function loadDpic(filePath: string): Model {
  const buf = fs.readFileSync(filePath);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let off = 0;

  const magic = buf.toString("ascii", 0, 4);
  if (magic !== "DPIC") throw new Error(`Invalid magic: ${magic}`);
  off += 4;
  const version = view.getUint32(off, true); off += 4;
  if (version !== 1) throw new Error(`Unsupported DPIC version: ${version}`);
  off += 4; // quant_mode
  const cfgLen = view.getUint32(off, true); off += 4;
  const cfg = JSON.parse(buf.toString("utf8", off, off + cfgLen)) as ModelConfig;
  off = align4(off + cfgLen);

  const nTensors = view.getUint32(off, true); off += 4;
  const tensors = new Map<string, Tensor>();

  for (let t = 0; t < nTensors; t++) {
    const nameLen = view.getUint32(off, true); off += 4;
    const name = buf.toString("utf8", off, off + nameLen);
    off = align4(off + nameLen);

    const ndim = view.getUint32(off, true); off += 4;
    const shape: number[] = [];
    let numel = 1;
    for (let d = 0; d < ndim; d++) {
      const dim = view.getUint32(off, true); off += 4;
      shape.push(dim);
      numel *= dim;
    }
    const dtype = view.getUint32(off, true); off += 4;
    const data = new Float32Array(numel);

    if (dtype === 0) {
      for (let i = 0; i < numel; i++) {
        data[i] = view.getFloat32(off, true);
        off += 4;
      }
    } else if (dtype === 1) {
      const rows = shape[0], cols = shape[1];
      const scales = new Float32Array(rows);
      for (let r = 0; r < rows; r++) {
        scales[r] = view.getFloat32(off, true);
        off += 4;
      }
      for (let r = 0; r < rows; r++) {
        const s = scales[r];
        const base = r * cols;
        for (let c = 0; c < cols; c++) {
          data[base + c] = view.getInt8(off++) * s;
        }
      }
      off = align4(off);
    } else {
      throw new Error(`Unsupported tensor dtype ${dtype} for ${name}`);
    }
    tensors.set(name, { shape, data });
  }
  return { cfg, tensors };
}

function getTensor(model: Model, name: string): Tensor {
  const t = model.tensors.get(name);
  if (!t) throw new Error(`Missing tensor: ${name}`);
  return t;
}

function rmsNorm(x: Float32Array, rows: number, dim: number, gains: Float32Array | null): Float32Array {
  const out = new Float32Array(rows * dim);
  for (let r = 0; r < rows; r++) {
    const base = r * dim;
    let ss = 0;
    for (let i = 0; i < dim; i++) {
      const v = x[base + i];
      ss += v * v;
    }
    const inv = 1.0 / Math.sqrt(ss / dim + RMS_EPS);
    if (gains) {
      for (let i = 0; i < dim; i++) out[base + i] = x[base + i] * inv * gains[i];
    } else {
      for (let i = 0; i < dim; i++) out[base + i] = x[base + i] * inv;
    }
  }
  return out;
}

function matmulT(a: Float32Array, w: Float32Array, m: number, k: number, n: number): Float32Array {
  // Computes A[m, k] @ W[n, k]^T -> Out[m, n]
  const out = new Float32Array(m * n);
  for (let i = 0; i < m; i++) {
    const aOff = i * k;
    const oOff = i * n;
    for (let j = 0; j < n; j++) {
      const wOff = j * k;
      let sum = 0;
      for (let p = 0; p < k; p++) sum += a[aOff + p] * w[wOff + p];
      out[oOff + j] = sum;
    }
  }
  return out;
}

function applyRopeInplace(x: Float32Array, T: number, nHead: number, headDim: number, positions: Int32Array): void {
  const halfD = headDim >> 1;
  const halfRot = headDim >> 2;
  const freqs = new Float32Array(halfD);
  for (let i = 0; i < halfRot; i++) {
    const t = halfRot > 1 ? i / (halfRot - 1) : 0.0;
    freqs[i] = Math.pow(1.0 / 1024.0, t);
  }
  for (let posIdx = 0; posIdx < T; posIdx++) {
    const pos = positions[posIdx];
    for (let h = 0; h < nHead; h++) {
      const base = (posIdx * nHead + h) * headDim;
      for (let i = 0; i < halfRot; i++) {
        const theta = pos * freqs[i];
        const c = Math.cos(theta), s = Math.sin(theta);
        const x1 = x[base + i];
        const x2 = x[base + halfD + i];
        x[base + i] = x1 * c + x2 * s;
        x[base + halfD + i] = -x1 * s + x2 * c;
      }
    }
  }
}

function timeEmbed(model: Model, tVec: Float32Array): Float32Array {
  const w1 = getTensor(model, "time_embed.fc1.weight");
  const b1 = getTensor(model, "time_embed.fc1.bias").data;
  const w2 = getTensor(model, "time_embed.fc2.weight");
  const b2 = getTensor(model, "time_embed.fc2.bias").data;
  const T = tVec.length;
  const inDim = w1.shape[1], hidDim = w1.shape[0], outDim = w2.shape[0];
  const half = inDim >> 1;
  const sinCos = new Float32Array(T * inDim);
  const denom = Math.max(half - 1, 1);
  for (let ti = 0; ti < T; ti++) {
    for (let i = 0; i < half; i++) {
      const freq = Math.exp(-Math.log(10000.0) * i / denom);
      const arg = tVec[ti] * freq;
      sinCos[ti * inDim + i] = Math.sin(arg);
      sinCos[ti * inDim + half + i] = Math.cos(arg);
    }
  }
  const h = matmulT(sinCos, w1.data, T, inDim, hidDim);
  for (let ti = 0; ti < T; ti++) {
    for (let j = 0; j < hidDim; j++) {
      const v = h[ti * hidDim + j] + b1[j];
      h[ti * hidDim + j] = v / (1.0 + Math.exp(-v));
    }
  }
  const out = matmulT(h, w2.data, T, hidDim, outDim);
  for (let ti = 0; ti < T; ti++) {
    for (let j = 0; j < outDim; j++) out[ti * outDim + j] += b2[j];
  }
  return out;
}

export function forward(
  model: Model,
  tokenIds: number[],
  xClean: number[] | null = null,
  blockSize = 0,
  tCond: number[] | null = null,
): Float32Array {
  const { cfg } = model;
  const L = tokenIds.length;
  const isBlock = xClean !== null;
  const T = isBlock ? 2 * L : L;
  const D = cfg.model_dim;
  const H = cfg.num_heads;
  const hd = cfg.head_dim;
  const nLayers = cfg.num_layers;
  const scale = cfg.attn_scale != null ? cfg.attn_scale : (hd === 128 ? 0.12 : 1.0 / Math.sqrt(hd));

  const ids = new Int32Array(T);
  const positions = new Int32Array(T);
  for (let i = 0; i < L; i++) {
    ids[i] = tokenIds[i];
    positions[i] = i;
  }
  if (isBlock && xClean) {
    for (let i = 0; i < L; i++) {
      ids[L + i] = xClean[i];
      positions[L + i] = i;
    }
  }

  // Token embedding + input RMSNorm
  const embedW = getTensor(model, "embed.weight").data;
  const xRaw = new Float32Array(T * D);
  for (let t = 0; t < T; t++) {
    const srcOff = ids[t] * D;
    xRaw.set(embedW.subarray(srcOff, srcOff + D), t * D);
  }
  let x = rmsNorm(xRaw, T, D, getTensor(model, "norm_in.gains").data);

  // Optional continuous-time conditioning
  if (cfg.use_time_cond && tCond && model.tensors.has("time_embed.fc1.weight")) {
    const tVec = new Float32Array(T);
    if (isBlock) {
      for (let i = 0; i < L; i++) tVec[i] = tCond[Math.min(Math.floor(i / blockSize), tCond.length - 1)];
    } else {
      for (let i = 0; i < L; i++) tVec[i] = tCond[Math.min(i, tCond.length - 1)];
    }
    const te = timeEmbed(model, tVec);
    for (let i = 0; i < x.length; i++) x[i] += te[i];
  }

  // Value embeddings
  const useVe = cfg.use_value_embeds ?? true;
  const nVe = useVe && nLayers >= 2 ? Math.min(3, nLayers >> 1) : 0;
  const ves: Float32Array[] = [];
  for (let k = 0; k < nVe; k++) {
    const veW = getTensor(model, `value_embeds.${k}.weight`).data;
    const ve = new Float32Array(T * D);
    for (let t = 0; t < T; t++) {
      const srcOff = ids[t] * D;
      ve.set(veW.subarray(srcOff, srcOff + D), t * D);
    }
    ves.push(ve);
  }

  // U-Net skips
  const useSkips = cfg.use_unet_skips ?? true;
  const nSkips = useSkips && nLayers >= 2 ? (nLayers >> 1) : 0;
  const decStart = nLayers - nSkips;
  const skipWeights = nSkips > 0 ? getTensor(model, "skip_weights").data : null;
  const skips: Float32Array[] = [];

  const qBuf = new Float32Array(T * D);
  const kBuf = new Float32Array(T * D);
  const vBuf = new Float32Array(T * D);
  const attnOut = new Float32Array(T * D);
  const scores = new Float32Array(T);

  for (let layer = 0; layer < nLayers; layer++) {
    if (nSkips > 0 && layer >= decStart && skipWeights) {
      const sw = skipWeights[layer - decStart];
      const saved = skips.pop()!;
      for (let i = 0; i < x.length; i++) x[i] += sw * saved[i];
    }

    const p = `blocks.${layer}`;
    const xNorm1 = rmsNorm(x, T, D, getTensor(model, `${p}.norm1.gains`).data);
    const qkvW = getTensor(model, `${p}.attn.qkv.weight`).data;
    const qkv = matmulT(xNorm1, qkvW, T, D, 3 * D);

    for (let t = 0; t < T; t++) {
      const base = t * 3 * D;
      qBuf.set(qkv.subarray(base, base + D), t * D);
      kBuf.set(qkv.subarray(base + D, base + 2 * D), t * D);
      vBuf.set(qkv.subarray(base + 2 * D, base + 3 * D), t * D);
    }

    const veIdx = layer < nVe ? layer : (layer >= nLayers - nVe ? nLayers - 1 - layer : -1);
    const veLambT = model.tensors.get(`${p}.attn.ve_lamb`);
    if (veIdx >= 0 && veLambT) {
      const lamb = veLambT.data[0];
      const oneMinus = 1.0 - lamb;
      const ve = ves[veIdx];
      for (let i = 0; i < T * D; i++) vBuf[i] = oneMinus * vBuf[i] + lamb * ve[i];
    }

    const qNorm = rmsNorm(qBuf, T * H, hd, null);
    const kNorm = rmsNorm(kBuf, T * H, hd, null);
    applyRopeInplace(qNorm, T, H, hd, positions);
    applyRopeInplace(kNorm, T, H, hd, positions);

    // Multi-head attention (MDLM bidirectional or BD3-LM block mask)
    attnOut.fill(0);
    for (let h = 0; h < H; h++) {
      for (let qi = 0; qi < T; qi++) {
        const qBase = (qi * H + h) * hd;
        const qIsClean = isBlock && qi >= L;
        const bq = isBlock ? Math.floor((qIsClean ? qi - L : qi) / blockSize) : 0;

        let maxScore = -Infinity;
        for (let ki = 0; ki < T; ki++) {
          let allowed = true;
          if (isBlock) {
            const kIsClean = ki >= L;
            const bk = Math.floor((kIsClean ? ki - L : ki) / blockSize);
            allowed = qIsClean ? (kIsClean && bk <= bq) : (kIsClean ? bk < bq : bk === bq);
          }
          if (!allowed) {
            scores[ki] = -Infinity;
            continue;
          }
          const kBase = (ki * H + h) * hd;
          let dot = 0;
          for (let d = 0; d < hd; d++) dot += qNorm[qBase + d] * kNorm[kBase + d];
          const s = dot * scale;
          scores[ki] = s;
          if (s > maxScore) maxScore = s;
        }

        let sumExp = 0;
        for (let ki = 0; ki < T; ki++) {
          const e = scores[ki] === -Infinity ? 0 : Math.exp(scores[ki] - maxScore);
          scores[ki] = e;
          sumExp += e;
        }
        const invSum = 1.0 / sumExp;
        const oBase = (qi * H + h) * hd;
        for (let ki = 0; ki < T; ki++) {
          const w = scores[ki] * invSum;
          if (w === 0) continue;
          const vBase = (ki * H + h) * hd;
          for (let d = 0; d < hd; d++) attnOut[oBase + d] += w * vBuf[vBase + d];
        }
      }
    }

    const attnProj = matmulT(attnOut, getTensor(model, `${p}.attn.proj.weight`).data, T, D, D);
    for (let i = 0; i < x.length; i++) x[i] += attnProj[i];

    // ReLU-squared MLP
    const xNorm2 = rmsNorm(x, T, D, getTensor(model, `${p}.norm2.gains`).data);
    const fcT = getTensor(model, `${p}.mlp.fc.weight`);
    const mlpDim = fcT.shape[0];
    const hMlp = matmulT(xNorm2, fcT.data, T, D, mlpDim);
    for (let i = 0; i < hMlp.length; i++) {
      const r = hMlp[i] > 0 ? hMlp[i] : 0;
      hMlp[i] = r * r;
    }
    const mlpOut = matmulT(hMlp, getTensor(model, `${p}.mlp.proj.weight`).data, T, mlpDim, D);
    for (let i = 0; i < x.length; i++) x[i] += mlpOut[i];

    if (nSkips > 0 && layer < nSkips) skips.push(new Float32Array(x));
  }

  // Final RMSNorm + lm_head (first L tokens) + logit softcap
  const xOut = rmsNorm(x, T, D, getTensor(model, "norm_out.gains").data);
  const lmHead = getTensor(model, "lm_head.weight");
  const V = lmHead.shape[0];
  const logits = matmulT(xOut.subarray(0, L * D), lmHead.data, L, D, V);
  const cap = cfg.logit_softcap ?? 15.0;
  if (cap > 0) {
    const cap2 = cap * cap;
    for (let i = 0; i < logits.length; i++) {
      const v = logits[i];
      logits[i] = (cap * v) / Math.sqrt(v * v + cap2);
    }
  }
  return logits;
}

// --- Confidence-based parallel unmasking generation ---

function makeRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleRow(
  logits: Float32Array,
  rowOff: number,
  realVocab: number,
  temperature: number,
  topK: number,
  rng: () => number,
): { tok: number; conf: number } {
  if (temperature <= 0) {
    let maxVal = -Infinity, bestIdx = 0;
    for (let i = 0; i < realVocab; i++) {
      const v = logits[rowOff + i];
      if (v > maxVal) { maxVal = v; bestIdx = i; }
    }
    let sumExp = 0;
    for (let i = 0; i < realVocab; i++) sumExp += Math.exp(logits[rowOff + i] - maxVal);
    return { tok: bestIdx, conf: 1.0 / sumExp };
  }
  const scaled = new Float32Array(realVocab);
  for (let i = 0; i < realVocab; i++) scaled[i] = logits[rowOff + i] / temperature;
  if (topK > 0 && topK < realVocab) {
    const sorted = Float32Array.from(scaled).sort();
    const cutoff = sorted[realVocab - topK];
    for (let i = 0; i < realVocab; i++) if (scaled[i] < cutoff) scaled[i] = -Infinity;
  }
  let maxVal = -Infinity;
  for (let i = 0; i < realVocab; i++) if (scaled[i] > maxVal) maxVal = scaled[i];
  const probs = new Float32Array(realVocab);
  let sumExp = 0;
  for (let i = 0; i < realVocab; i++) {
    const e = scaled[i] === -Infinity ? 0 : Math.exp(scaled[i] - maxVal);
    probs[i] = e;
    sumExp += e;
  }
  const r = rng();
  let cdf = 0;
  for (let i = 0; i < realVocab; i++) {
    const p = probs[i] / sumExp;
    cdf += p;
    if (r <= cdf || i === realVocab - 1) return { tok: i, conf: p };
  }
  return { tok: realVocab - 1, conf: probs[realVocab - 1] / sumExp };
}

function unmaskStep(
  x: number[],
  offset: number,
  logits: Float32Array,
  logitRowStart: number,
  V: number,
  masked: number[],
  stepsLeft: number,
  temperature: number,
  topK: number,
  realVocab: number,
  rng: () => number,
): void {
  const candidates = masked.map((pos) => {
    const { tok, conf } = sampleRow(logits, (logitRowStart + pos) * V, realVocab, temperature, topK, rng);
    return { pos, tok, conf };
  });
  const k = stepsLeft === 1 ? masked.length : Math.min(masked.length, Math.max(1, Math.ceil(masked.length / stepsLeft)));
  candidates.sort((a, b) => b.conf - a.conf);
  for (let i = 0; i < k; i++) x[offset + candidates[i].pos] = candidates[i].tok;
}

export function generateMdlm(
  model: Model,
  seqLen: number,
  steps: number,
  promptIds: number[] = [],
  temperature = 0.8,
  topK = 50,
  seed = 42,
): number[] {
  const maskId = model.cfg.mask_id ?? 50257;
  const realVocab = model.cfg.real_vocab_size ?? 50257;
  const V = model.cfg.vocab_size;
  const rng = makeRng(seed);
  const x = new Array<number>(seqLen).fill(maskId);
  for (let i = 0; i < Math.min(promptIds.length, seqLen); i++) x[i] = promptIds[i];

  for (let step = 0; step < steps; step++) {
    const masked: number[] = [];
    for (let i = 0; i < seqLen; i++) if (x[i] === maskId) masked.push(i);
    if (masked.length === 0) break;
    const tVal = Math.min(1.0, Math.max(EVAL_EPS, masked.length / seqLen));
    const logits = forward(model, x, null, 0, [tVal]);
    unmaskStep(x, 0, logits, 0, V, masked, steps - step, temperature, topK, realVocab, rng);
  }
  return x;
}

export function generateBlock(
  model: Model,
  numBlocks: number,
  blockSize: number,
  stepsPerBlock: number,
  promptIds: number[] = [],
  temperature = 0.8,
  topK = 50,
  seed = 42,
): number[] {
  const maskId = model.cfg.mask_id ?? 50257;
  const realVocab = model.cfg.real_vocab_size ?? 50257;
  const V = model.cfg.vocab_size;
  const rng = makeRng(seed);
  const totalLen = numBlocks * blockSize;
  const xClean = new Array<number>(totalLen).fill(0);
  const xNoisy = new Array<number>(totalLen).fill(maskId);
  let startBlk = 0;
  if (promptIds.length > 0) {
    const pLen = Math.min(promptIds.length, totalLen);
    const full = Math.floor(pLen / blockSize) * blockSize;
    for (let i = 0; i < full; i++) xClean[i] = promptIds[i];
    for (let i = 0; i < pLen; i++) xNoisy[i] = promptIds[i];
    startBlk = Math.floor(full / blockSize);
  }

  for (let blk = startBlk; blk < numBlocks; blk++) {
    const b0 = blk * blockSize;
    const b1 = (blk + 1) * blockSize;
    for (let step = 0; step < stepsPerBlock; step++) {
      const masked: number[] = [];
      for (let i = 0; i < blockSize; i++) if (xNoisy[b0 + i] === maskId) masked.push(i);
      if (masked.length === 0) break;
      const tBlocks = new Array<number>(blk + 1).fill(EVAL_EPS);
      tBlocks[blk] = Math.min(1.0, Math.max(EVAL_EPS, masked.length / blockSize));
      const logits = forward(model, xNoisy.slice(0, b1), xClean.slice(0, b1), blockSize, tBlocks);
      unmaskStep(xNoisy, b0, logits, b0, V, masked, stepsPerBlock - step, temperature, topK, realVocab, rng);
    }
    for (let i = b0; i < b1; i++) xClean[i] = xNoisy[i];
  }
  return xClean;
}

// --- CLI ---

function verify(model: Model, refPath: string): void {
  const ref = JSON.parse(fs.readFileSync(refPath, "utf8")) as {
    block_size: number;
    x_noisy: number[];
    x_clean: number[];
    mdlm_argmax: number[];
    mdlm_logits_flat: number[];
    block_argmax: number[];
    block_logits_flat: number[];
  };
  const V = model.cfg.vocab_size;
  const check = (label: string, logits: Float32Array, refFlat: number[], refArgmax: number[]) => {
    let maxDiff = 0;
    for (let i = 0; i < refFlat.length; i++) {
      const d = Math.abs(logits[i] - refFlat[i]);
      if (d > maxDiff) maxDiff = d;
    }
    let matches = 0;
    for (let t = 0; t < refArgmax.length; t++) {
      let best = 0;
      for (let v = 1; v < V; v++) if (logits[t * V + v] > logits[t * V + best]) best = v;
      if (best === refArgmax[t]) matches++;
    }
    console.log(`${label}: max_abs_diff=${maxDiff.toExponential(6)} argmax=${matches}/${refArgmax.length}`);
    return { maxDiff, allMatch: matches === refArgmax.length };
  };

  const mdlmRes = check("MDLM ", forward(model, ref.x_noisy), ref.mdlm_logits_flat, ref.mdlm_argmax);
  const blkRes = check("Block", forward(model, ref.x_noisy, ref.x_clean, ref.block_size), ref.block_logits_flat, ref.block_argmax);
  if (!mdlmRes.allMatch || !blkRes.allMatch) process.exit(1);
}

function main(): void {
  const args = process.argv.slice(2);
  const getArg = (flag: string, def = ""): string => {
    const i = args.indexOf(flag);
    return i >= 0 && i + 1 < args.length ? args[i + 1] : def;
  };
  const weightsPath = getArg("--weights");
  if (!weightsPath) {
    console.error("Usage: node diffusion_picogpt.ts --weights <model.bin> [--verify <ref.json> | --mode mdlm|block]");
    process.exit(1);
  }
  const model = loadDpic(weightsPath);
  const verifyPath = getArg("--verify");
  if (verifyPath) {
    verify(model, verifyPath);
    return;
  }
  const mode = getArg("--mode", "mdlm");
  const promptStr = getArg("--prompt-ids");
  const promptIds = promptStr ? promptStr.split(",").map((s) => parseInt(s.trim(), 10)) : [];
  const temp = parseFloat(getArg("--temperature", "0.8"));
  const topK = parseInt(getArg("--top-k", "50"), 10);
  const seed = parseInt(getArg("--seed", "42"), 10);

  if (mode === "block") {
    const out = generateBlock(
      model,
      parseInt(getArg("--num-blocks", "4"), 10),
      parseInt(getArg("--block-size", "16"), 10),
      parseInt(getArg("--steps", "8"), 10),
      promptIds, temp, topK, seed,
    );
    console.log("Generated token IDs:", out.join(" "));
  } else {
    const out = generateMdlm(
      model,
      parseInt(getArg("--seq-len", "32"), 10),
      parseInt(getArg("--steps", "16"), 10),
      promptIds, temp, topK, seed,
    );
    console.log("Generated token IDs:", out.join(" "));
  }
}

main();
