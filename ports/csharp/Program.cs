// diffusion-picogpt: Zero-dependency .NET 9 C# port for Diffusion-NanoGPT (MDLM & BD3-LM Block Diffusion).
// Usage: dotnet run -- --weights ../test_tiny_fp32.bin --verify ../test_reference.json

using System.Buffers.Binary;
using System.Globalization;
using System.Text;
using System.Text.Json;

const float RmsEps = 1.1920929e-7f;
const float EvalEps = 1e-3f;

static int Align4(int off) => (off + 3) & ~3;

static Model LoadDpic(string path)
{
    byte[] buf = File.ReadAllBytes(path);
    int off = 0;
    string magic = Encoding.ASCII.GetString(buf, 0, 4);
    if (magic != "DPIC") throw new InvalidDataException($"Invalid magic: {magic}");
    off += 4;
    uint version = BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
    if (version != 1) throw new InvalidDataException($"Unsupported DPIC version: {version}");
    off += 4; // quant_mode
    int cfgLen = (int)BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
    string cfgJson = Encoding.UTF8.GetString(buf, off, cfgLen);
    off = Align4(off + cfgLen);

    using var doc = JsonDocument.Parse(cfgJson);
    var root = doc.RootElement;
    var cfg = new ModelConfig(
        VocabSize: root.GetProperty("vocab_size").GetInt32(),
        RealVocabSize: root.TryGetProperty("real_vocab_size", out var rv) ? rv.GetInt32() : 50257,
        MaskId: root.TryGetProperty("mask_id", out var mi) ? mi.GetInt32() : 50257,
        NumLayers: root.GetProperty("num_layers").GetInt32(),
        ModelDim: root.GetProperty("model_dim").GetInt32(),
        NumHeads: root.GetProperty("num_heads").GetInt32(),
        HeadDim: root.GetProperty("head_dim").GetInt32(),
        LogitSoftcap: root.TryGetProperty("logit_softcap", out var ls) ? ls.GetSingle() : 15.0f,
        UseUnetSkips: !root.TryGetProperty("use_unet_skips", out var us) || us.GetBoolean(),
        UseValueEmbeds: !root.TryGetProperty("use_value_embeds", out var uv) || uv.GetBoolean(),
        UseTimeCond: root.TryGetProperty("use_time_cond", out var ut) && ut.GetBoolean(),
        AttnScale: root.TryGetProperty("attn_scale", out var asc) && asc.ValueKind == JsonValueKind.Number ? asc.GetSingle() : null
    );

    uint nTensors = BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
    var tensors = new Dictionary<string, Tensor>((int)nTensors);

    for (uint t = 0; t < nTensors; t++)
    {
        int nameLen = (int)BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
        string name = Encoding.UTF8.GetString(buf, off, nameLen);
        off = Align4(off + nameLen);

        int ndim = (int)BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
        int[] shape = new int[ndim];
        int numel = 1;
        for (int d = 0; d < ndim; d++)
        {
            shape[d] = (int)BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
            numel *= shape[d];
        }
        uint dtype = BinaryPrimitives.ReadUInt32LittleEndian(buf.AsSpan(off)); off += 4;
        float[] data = new float[numel];

        if (dtype == 0)
        {
            for (int i = 0; i < numel; i++)
            {
                data[i] = BinaryPrimitives.ReadSingleLittleEndian(buf.AsSpan(off));
                off += 4;
            }
        }
        else if (dtype == 1)
        {
            int rows = shape[0], cols = shape[1];
            float[] scales = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                scales[r] = BinaryPrimitives.ReadSingleLittleEndian(buf.AsSpan(off));
                off += 4;
            }
            for (int r = 0; r < rows; r++)
            {
                float s = scales[r];
                int rowOff = r * cols;
                for (int c = 0; c < cols; c++)
                    data[rowOff + c] = (sbyte)buf[off++] * s;
            }
            off = Align4(off);
        }
        else
        {
            throw new InvalidDataException($"Unsupported dtype {dtype} for {name}");
        }
        tensors[name] = new Tensor(shape, data);
    }
    return new Model(cfg, tensors);
}

static float[] RmsNorm(float[] x, int rows, int dim, float[]? gains)
{
    float[] output = new float[rows * dim];
    for (int r = 0; r < rows; r++)
    {
        int b = r * dim;
        float ss = 0f;
        for (int i = 0; i < dim; i++) ss += x[b + i] * x[b + i];
        float inv = 1.0f / MathF.Sqrt(ss / dim + RmsEps);
        if (gains != null)
            for (int i = 0; i < dim; i++) output[b + i] = x[b + i] * inv * gains[i];
        else
            for (int i = 0; i < dim; i++) output[b + i] = x[b + i] * inv;
    }
    return output;
}

static float[] MatMulT(ReadOnlySpan<float> a, float[] w, int m, int k, int n)
{
    float[] output = new float[m * n];
    for (int i = 0; i < m; i++)
    {
        int aOff = i * k, oOff = i * n;
        for (int j = 0; j < n; j++)
        {
            int wOff = j * k;
            float sum = 0f;
            for (int p = 0; p < k; p++) sum += a[aOff + p] * w[wOff + p];
            output[oOff + j] = sum;
        }
    }
    return output;
}

static void ApplyRopeInplace(float[] x, int T, int nHead, int headDim, int[] positions)
{
    int halfD = headDim / 2;
    int halfRot = headDim / 4;
    float[] freqs = new float[halfRot];
    for (int i = 0; i < halfRot; i++)
    {
        float t = halfRot > 1 ? (float)i / (halfRot - 1) : 0f;
        freqs[i] = MathF.Pow(1.0f / 1024.0f, t);
    }
    for (int ti = 0; ti < T; ti++)
    {
        float pos = positions[ti];
        for (int h = 0; h < nHead; h++)
        {
            int b = (ti * nHead + h) * headDim;
            for (int i = 0; i < halfRot; i++)
            {
                float theta = pos * freqs[i];
                float c = MathF.Cos(theta), s = MathF.Sin(theta);
                float x1 = x[b + i], x2 = x[b + halfD + i];
                x[b + i] = x1 * c + x2 * s;
                x[b + halfD + i] = -x1 * s + x2 * c;
            }
        }
    }
}

static float[] TimeEmbed(Model model, float[] tVec)
{
    var w1 = model.Tensors["time_embed.fc1.weight"];
    var b1 = model.Tensors["time_embed.fc1.bias"].Data;
    var w2 = model.Tensors["time_embed.fc2.weight"];
    var b2 = model.Tensors["time_embed.fc2.bias"].Data;
    int T = tVec.Length, inDim = w1.Shape[1], hidDim = w1.Shape[0], outDim = w2.Shape[0];
    int half = inDim / 2;
    float denom = Math.Max(half - 1, 1);
    float[] sinCos = new float[T * inDim];
    for (int ti = 0; ti < T; ti++)
    {
        for (int i = 0; i < half; i++)
        {
            float freq = MathF.Exp(-MathF.Log(10000.0f) * i / denom);
            float arg = tVec[ti] * freq;
            sinCos[ti * inDim + i] = MathF.Sin(arg);
            sinCos[ti * inDim + half + i] = MathF.Cos(arg);
        }
    }
    float[] h = MatMulT(sinCos, w1.Data, T, inDim, hidDim);
    for (int ti = 0; ti < T; ti++)
        for (int j = 0; j < hidDim; j++)
        {
            float v = h[ti * hidDim + j] + b1[j];
            h[ti * hidDim + j] = v / (1.0f + MathF.Exp(-v));
        }
    float[] output = MatMulT(h, w2.Data, T, hidDim, outDim);
    for (int ti = 0; ti < T; ti++)
        for (int j = 0; j < outDim; j++) output[ti * outDim + j] += b2[j];
    return output;
}

static float[] Forward(Model model, int[] tokenIds, int[]? xClean = null, int blockSize = 0, float[]? tCond = null)
{
    var cfg = model.Cfg;
    int L = tokenIds.Length;
    bool isBlock = xClean != null;
    int T = isBlock ? 2 * L : L;
    int D = cfg.ModelDim, H = cfg.NumHeads, hd = cfg.HeadDim, nLayers = cfg.NumLayers;
    float scale = cfg.AttnScale ?? (hd == 128 ? 0.12f : 1.0f / MathF.Sqrt(hd));

    int[] ids = new int[T];
    int[] positions = new int[T];
    for (int i = 0; i < L; i++) { ids[i] = tokenIds[i]; positions[i] = i; }
    if (isBlock && xClean != null)
        for (int i = 0; i < L; i++) { ids[L + i] = xClean[i]; positions[L + i] = i; }

    float[] embedW = model.Tensors["embed.weight"].Data;
    float[] xRaw = new float[T * D];
    for (int t = 0; t < T; t++)
        Array.Copy(embedW, ids[t] * D, xRaw, t * D, D);
    float[] x = RmsNorm(xRaw, T, D, model.Tensors["norm_in.gains"].Data);

    if (cfg.UseTimeCond && tCond != null && model.Tensors.ContainsKey("time_embed.fc1.weight"))
    {
        float[] tVec = new float[T];
        if (isBlock)
            for (int i = 0; i < L; i++) tVec[i] = tCond[Math.Min(i / blockSize, tCond.Length - 1)];
        else
            for (int i = 0; i < L; i++) tVec[i] = tCond[Math.Min(i, tCond.Length - 1)];
        float[] te = TimeEmbed(model, tVec);
        for (int i = 0; i < x.Length; i++) x[i] += te[i];
    }

    int nVe = (cfg.UseValueEmbeds && nLayers >= 2) ? Math.Min(3, nLayers / 2) : 0;
    var ves = new float[nVe][];
    for (int k = 0; k < nVe; k++)
    {
        float[] veW = model.Tensors[$"value_embeds.{k}.weight"].Data;
        float[] ve = new float[T * D];
        for (int t = 0; t < T; t++) Array.Copy(veW, ids[t] * D, ve, t * D, D);
        ves[k] = ve;
    }

    int nSkips = (cfg.UseUnetSkips && nLayers >= 2) ? nLayers / 2 : 0;
    int decStart = nLayers - nSkips;
    float[]? skipWeights = nSkips > 0 ? model.Tensors["skip_weights"].Data : null;
    var skips = new Stack<float[]>();

    float[] qBuf = new float[T * D], kBuf = new float[T * D], vBuf = new float[T * D];
    float[] attnOut = new float[T * D], scores = new float[T];

    for (int layer = 0; layer < nLayers; layer++)
    {
        if (nSkips > 0 && layer >= decStart && skipWeights != null)
        {
            float sw = skipWeights[layer - decStart];
            float[] saved = skips.Pop();
            for (int i = 0; i < x.Length; i++) x[i] += sw * saved[i];
        }

        string p = $"blocks.{layer}";
        float[] xNorm1 = RmsNorm(x, T, D, model.Tensors[$"{p}.norm1.gains"].Data);
        float[] qkv = MatMulT(xNorm1, model.Tensors[$"{p}.attn.qkv.weight"].Data, T, D, 3 * D);
        for (int t = 0; t < T; t++)
        {
            int b = t * 3 * D;
            Array.Copy(qkv, b, qBuf, t * D, D);
            Array.Copy(qkv, b + D, kBuf, t * D, D);
            Array.Copy(qkv, b + 2 * D, vBuf, t * D, D);
        }

        int veIdx = layer < nVe ? layer : (layer >= nLayers - nVe ? nLayers - 1 - layer : -1);
        if (veIdx >= 0 && model.Tensors.TryGetValue($"{p}.attn.ve_lamb", out var veLambT))
        {
            float lamb = veLambT.Data[0], oneMinus = 1.0f - lamb;
            float[] ve = ves[veIdx];
            for (int i = 0; i < T * D; i++) vBuf[i] = oneMinus * vBuf[i] + lamb * ve[i];
        }

        float[] qNorm = RmsNorm(qBuf, T * H, hd, null);
        float[] kNorm = RmsNorm(kBuf, T * H, hd, null);
        ApplyRopeInplace(qNorm, T, H, hd, positions);
        ApplyRopeInplace(kNorm, T, H, hd, positions);

        Array.Clear(attnOut);
        for (int h = 0; h < H; h++)
        {
            for (int qi = 0; qi < T; qi++)
            {
                int qBase = (qi * H + h) * hd;
                bool qIsClean = isBlock && qi >= L;
                int bq = isBlock ? (qIsClean ? qi - L : qi) / blockSize : 0;

                float maxScore = float.NegativeInfinity;
                for (int ki = 0; ki < T; ki++)
                {
                    bool allowed = true;
                    if (isBlock)
                    {
                        bool kIsClean = ki >= L;
                        int bk = (kIsClean ? ki - L : ki) / blockSize;
                        allowed = qIsClean ? (kIsClean && bk <= bq) : (kIsClean ? bk < bq : bk == bq);
                    }
                    if (!allowed) { scores[ki] = float.NegativeInfinity; continue; }
                    int kBase = (ki * H + h) * hd;
                    float dot = 0f;
                    for (int d = 0; d < hd; d++) dot += qNorm[qBase + d] * kNorm[kBase + d];
                    float s = dot * scale;
                    scores[ki] = s;
                    if (s > maxScore) maxScore = s;
                }

                float sumExp = 0f;
                for (int ki = 0; ki < T; ki++)
                {
                    float e = float.IsNegativeInfinity(scores[ki]) ? 0f : MathF.Exp(scores[ki] - maxScore);
                    scores[ki] = e;
                    sumExp += e;
                }
                float invSum = 1.0f / sumExp;
                int oBase = (qi * H + h) * hd;
                for (int ki = 0; ki < T; ki++)
                {
                    float w = scores[ki] * invSum;
                    if (w == 0f) continue;
                    int vBase = (ki * H + h) * hd;
                    for (int d = 0; d < hd; d++) attnOut[oBase + d] += w * vBuf[vBase + d];
                }
            }
        }

        float[] attnProj = MatMulT(attnOut, model.Tensors[$"{p}.attn.proj.weight"].Data, T, D, D);
        for (int i = 0; i < x.Length; i++) x[i] += attnProj[i];

        float[] xNorm2 = RmsNorm(x, T, D, model.Tensors[$"{p}.norm2.gains"].Data);
        var fcT = model.Tensors[$"{p}.mlp.fc.weight"];
        int mlpDim = fcT.Shape[0];
        float[] hMlp = MatMulT(xNorm2, fcT.Data, T, D, mlpDim);
        for (int i = 0; i < hMlp.Length; i++) { float r = hMlp[i] > 0f ? hMlp[i] : 0f; hMlp[i] = r * r; }
        float[] mlpOut = MatMulT(hMlp, model.Tensors[$"{p}.mlp.proj.weight"].Data, T, mlpDim, D);
        for (int i = 0; i < x.Length; i++) x[i] += mlpOut[i];

        if (nSkips > 0 && layer < nSkips) skips.Push((float[])x.Clone());
    }

    float[] xOut = RmsNorm(x, T, D, model.Tensors["norm_out.gains"].Data);
    var lmHead = model.Tensors["lm_head.weight"];
    int V = lmHead.Shape[0];
    float[] logits = MatMulT(xOut.AsSpan(0, L * D), lmHead.Data, L, D, V);
    if (cfg.LogitSoftcap > 0f)
    {
        float cap = cfg.LogitSoftcap, cap2 = cap * cap;
        for (int i = 0; i < logits.Length; i++)
        {
            float v = logits[i];
            logits[i] = (cap * v) / MathF.Sqrt(v * v + cap2);
        }
    }
    return logits;
}

static (int tok, float conf) SampleRow(float[] logits, int rowOff, int realVocab, float temp, int topK, Random rng)
{
    if (temp <= 0f)
    {
        float maxVal = float.NegativeInfinity;
        int best = 0;
        for (int i = 0; i < realVocab; i++)
        {
            float v = logits[rowOff + i];
            if (v > maxVal) { maxVal = v; best = i; }
        }
        float sumExp = 0f;
        for (int i = 0; i < realVocab; i++) sumExp += MathF.Exp(logits[rowOff + i] - maxVal);
        return (best, 1.0f / sumExp);
    }
    float[] scaled = new float[realVocab];
    for (int i = 0; i < realVocab; i++) scaled[i] = logits[rowOff + i] / temp;
    if (topK > 0 && topK < realVocab)
    {
        float[] sorted = (float[])scaled.Clone();
        Array.Sort(sorted);
        float cutoff = sorted[realVocab - topK];
        for (int i = 0; i < realVocab; i++) if (scaled[i] < cutoff) scaled[i] = float.NegativeInfinity;
    }
    float maxV = float.NegativeInfinity;
    for (int i = 0; i < realVocab; i++) if (scaled[i] > maxV) maxV = scaled[i];
    float[] probs = new float[realVocab];
    float sum = 0f;
    for (int i = 0; i < realVocab; i++)
    {
        float e = float.IsNegativeInfinity(scaled[i]) ? 0f : MathF.Exp(scaled[i] - maxV);
        probs[i] = e;
        sum += e;
    }
    double r = rng.NextDouble();
    double cdf = 0.0;
    for (int i = 0; i < realVocab; i++)
    {
        float p = probs[i] / sum;
        cdf += p;
        if (r <= cdf || i == realVocab - 1) return (i, p);
    }
    return (realVocab - 1, probs[realVocab - 1] / sum);
}

static void UnmaskStep(int[] x, int offset, float[] logits, int logitRowStart, int V, List<int> masked,
    int stepsLeft, float temp, int topK, int realVocab, Random rng)
{
    var cands = new List<(int pos, int tok, float conf)>(masked.Count);
    foreach (int pos in masked)
    {
        var (tok, conf) = SampleRow(logits, (logitRowStart + pos) * V, realVocab, temp, topK, rng);
        cands.Add((pos, tok, conf));
    }
    int k = stepsLeft == 1 ? masked.Count : Math.Min(masked.Count, Math.Max(1, (int)Math.Ceiling((double)masked.Count / stepsLeft)));
    cands.Sort((a, b) => b.conf.CompareTo(a.conf));
    for (int i = 0; i < k; i++) x[offset + cands[i].pos] = cands[i].tok;
}

static int[] GenerateMdlm(Model model, int seqLen, int steps, int[] promptIds, float temp, int topK, int seed)
{
    int maskId = model.Cfg.MaskId, realVocab = model.Cfg.RealVocabSize, V = model.Cfg.VocabSize;
    var rng = new Random(seed);
    int[] x = new int[seqLen];
    Array.Fill(x, maskId);
    Array.Copy(promptIds, 0, x, 0, Math.Min(promptIds.Length, seqLen));
    for (int step = 0; step < steps; step++)
    {
        var masked = new List<int>();
        for (int i = 0; i < seqLen; i++) if (x[i] == maskId) masked.Add(i);
        if (masked.Count == 0) break;
        float tVal = Math.Clamp((float)masked.Count / seqLen, EvalEps, 1.0f);
        float[] logits = Forward(model, x, null, 0, [tVal]);
        UnmaskStep(x, 0, logits, 0, V, masked, steps - step, temp, topK, realVocab, rng);
    }
    return x;
}

static int[] GenerateBlock(Model model, int numBlocks, int blockSize, int stepsPerBlock, int[] promptIds, float temp, int topK, int seed)
{
    int maskId = model.Cfg.MaskId, realVocab = model.Cfg.RealVocabSize, V = model.Cfg.VocabSize;
    var rng = new Random(seed);
    int totalLen = numBlocks * blockSize;
    int[] xClean = new int[totalLen], xNoisy = new int[totalLen];
    Array.Fill(xNoisy, maskId);
    int startBlk = 0;
    if (promptIds.Length > 0)
    {
        int pLen = Math.Min(promptIds.Length, totalLen);
        int full = (pLen / blockSize) * blockSize;
        Array.Copy(promptIds, 0, xClean, 0, full);
        Array.Copy(promptIds, 0, xNoisy, 0, pLen);
        startBlk = full / blockSize;
    }
    for (int blk = startBlk; blk < numBlocks; blk++)
    {
        int b0 = blk * blockSize, b1 = (blk + 1) * blockSize;
        for (int step = 0; step < stepsPerBlock; step++)
        {
            var masked = new List<int>();
            for (int i = 0; i < blockSize; i++) if (xNoisy[b0 + i] == maskId) masked.Add(i);
            if (masked.Count == 0) break;
            float[] tBlocks = new float[blk + 1];
            Array.Fill(tBlocks, EvalEps);
            tBlocks[blk] = Math.Clamp((float)masked.Count / blockSize, EvalEps, 1.0f);
            float[] logits = Forward(model, xNoisy[..b1], xClean[..b1], blockSize, tBlocks);
            UnmaskStep(xNoisy, b0, logits, b0, V, masked, stepsPerBlock - step, temp, topK, realVocab, rng);
        }
        Array.Copy(xNoisy, b0, xClean, b0, blockSize);
    }
    return xClean;
}

static int Verify(Model model, string refPath)
{
    using var doc = JsonDocument.Parse(File.ReadAllText(refPath));
    var r = doc.RootElement;
    int blockSize = r.GetProperty("block_size").GetInt32();
    int[] xNoisy = r.GetProperty("x_noisy").EnumerateArray().Select(e => e.GetInt32()).ToArray();
    int[] xClean = r.GetProperty("x_clean").EnumerateArray().Select(e => e.GetInt32()).ToArray();
    int[] mdlmArgmax = r.GetProperty("mdlm_argmax").EnumerateArray().Select(e => e.GetInt32()).ToArray();
    float[] mdlmRef = r.GetProperty("mdlm_logits_flat").EnumerateArray().Select(e => e.GetSingle()).ToArray();
    int[] blkArgmax = r.GetProperty("block_argmax").EnumerateArray().Select(e => e.GetInt32()).ToArray();
    float[] blkRef = r.GetProperty("block_logits_flat").EnumerateArray().Select(e => e.GetSingle()).ToArray();

    int V = model.Cfg.VocabSize;
    bool Check(string label, float[] logits, float[] refFlat, int[] refArgmax)
    {
        float maxDiff = 0f;
        for (int i = 0; i < refFlat.Length; i++)
            maxDiff = MathF.Max(maxDiff, MathF.Abs(logits[i] - refFlat[i]));
        int matches = 0;
        for (int t = 0; t < refArgmax.Length; t++)
        {
            int best = 0;
            for (int v = 1; v < V; v++) if (logits[t * V + v] > logits[t * V + best]) best = v;
            if (best == refArgmax[t]) matches++;
        }
        Console.WriteLine(string.Create(CultureInfo.InvariantCulture, $"{label}: max_abs_diff={maxDiff:e6} argmax={matches}/{refArgmax.Length}"));
        return matches == refArgmax.Length;
    }

    bool ok1 = Check("MDLM ", Forward(model, xNoisy), mdlmRef, mdlmArgmax);
    bool ok2 = Check("Block", Forward(model, xNoisy, xClean, blockSize), blkRef, blkArgmax);
    return (ok1 && ok2) ? 0 : 1;
}

// --- CLI Entry Point ---
string GetArg(string flag, string def = "")
{
    int idx = Array.IndexOf(args, flag);
    return idx >= 0 && idx + 1 < args.Length ? args[idx + 1] : def;
}

string weightsPath = GetArg("--weights");
if (string.IsNullOrEmpty(weightsPath))
{
    Console.Error.WriteLine("Usage: dotnet run -- --weights <model.bin> [--verify <ref.json> | --mode mdlm|block]");
    return 1;
}

var model = LoadDpic(weightsPath);
string verifyPath = GetArg("--verify");
if (!string.IsNullOrEmpty(verifyPath)) return Verify(model, verifyPath);

string mode = GetArg("--mode", "mdlm");
string promptStr = GetArg("--prompt-ids");
int[] promptIds = string.IsNullOrEmpty(promptStr) ? [] : promptStr.Split(',').Select(s => int.Parse(s.Trim())).ToArray();
float temp = float.Parse(GetArg("--temperature", "0.8"), CultureInfo.InvariantCulture);
int topK = int.Parse(GetArg("--top-k", "50"));
int seed = int.Parse(GetArg("--seed", "42"));

int[] outputIds = mode == "block"
    ? GenerateBlock(model, int.Parse(GetArg("--num-blocks", "4")), int.Parse(GetArg("--block-size", "16")), int.Parse(GetArg("--steps", "8")), promptIds, temp, topK, seed)
    : GenerateMdlm(model, int.Parse(GetArg("--seq-len", "32")), int.Parse(GetArg("--steps", "16")), promptIds, temp, topK, seed);
Console.WriteLine("Generated token IDs: " + string.Join(' ', outputIds));
return 0;

record ModelConfig(
    int VocabSize, int RealVocabSize, int MaskId, int NumLayers, int ModelDim, int NumHeads, int HeadDim,
    float LogitSoftcap, bool UseUnetSkips, bool UseValueEmbeds, bool UseTimeCond, float? AttnScale);
record Tensor(int[] Shape, float[] Data);
record Model(ModelConfig Cfg, Dictionary<string, Tensor> Tensors);
