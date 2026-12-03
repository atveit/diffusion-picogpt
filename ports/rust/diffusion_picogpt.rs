//! diffusion_picogpt.rs — Zero-dependency single-file Rust inference for Diffusion-NanoGPT.
//! Supports fp32 and per-row int8 DPIC v1 .bin weights, MDLM bidirectional diffusion,
//! BD3-LM Block Diffusion, and confidence-based parallel unmasking.
//!
//! Build:
//!   rustc -O diffusion_picogpt.rs -o diffusion_picogpt

use std::collections::HashMap;
use std::convert::TryInto;
use std::env;
use std::fs;
use std::process;

const RMS_EPS: f32 = f32::EPSILON;
const EVAL_EPS: f32 = 1e-3;

struct Config {
    vocab_size: usize,
    real_vocab_size: usize,
    mask_id: usize,
    num_layers: usize,
    model_dim: usize,
    num_heads: usize,
    head_dim: usize,
    logit_softcap: f32,
    attn_scale: f32,
    use_unet_skips: bool,
    use_value_embeds: bool,
    use_time_cond: bool,
}

enum TensorData {
    F32(Vec<f32>),
    Int8 { scales: Vec<f32>, qdata: Vec<i8> },
}

struct Tensor {
    shape: Vec<usize>,
    data: TensorData,
}

impl Tensor {
    fn as_f32(&self) -> &[f32] {
        match &self.data {
            TensorData::F32(v) => v,
            TensorData::Int8 { .. } => panic!("expected fp32 tensor"),
        }
    }

    fn embed_row(&self, idx: usize, dst: &mut [f32]) {
        let cols = self.shape[1];
        let base = idx * cols;
        match &self.data {
            TensorData::F32(v) => dst.copy_from_slice(&v[base..base + cols]),
            TensorData::Int8 { scales, qdata } => {
                let sc = scales[idx];
                let row = &qdata[base..base + cols];
                for c in 0..cols {
                    dst[c] = (row[c] as f32) * sc;
                }
            }
        }
    }

    fn matmul_t(&self, x: &[f32], t_len: usize, y: &mut [f32]) {
        let (rows, cols) = (self.shape[0], self.shape[1]);
        match &self.data {
            TensorData::F32(w) => {
                for t in 0..t_len {
                    let xt = &x[t * cols..(t + 1) * cols];
                    let yt = &mut y[t * rows..(t + 1) * rows];
                    for r in 0..rows {
                        let wr = &w[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            acc += xt[c] * wr[c];
                        }
                        yt[r] = acc;
                    }
                }
            }
            TensorData::Int8 { scales, qdata } => {
                for t in 0..t_len {
                    let xt = &x[t * cols..(t + 1) * cols];
                    let yt = &mut y[t * rows..(t + 1) * rows];
                    for r in 0..rows {
                        let wr = &qdata[r * cols..(r + 1) * cols];
                        let mut acc = 0.0f32;
                        for c in 0..cols {
                            acc += xt[c] * (wr[c] as f32);
                        }
                        yt[r] = acc * scales[r];
                    }
                }
            }
        }
    }
}

struct Block {
    norm1: Tensor,
    qkv: Tensor,
    proj: Tensor,
    ve_lamb: Option<f32>,
    norm2: Tensor,
    fc: Tensor,
    mlp_proj: Tensor,
}

struct Model {
    cfg: Config,
    embed: Tensor,
    norm_in: Tensor,
    norm_out: Tensor,
    lm_head: Tensor,
    skip_weights: Option<Tensor>,
    value_embeds: Vec<Tensor>,
    time_embed: Option<(Tensor, Tensor, Tensor, Tensor)>,
    blocks: Vec<Block>,
    qkv_dim: usize,
    mlp_dim: usize,
}

fn align4(n: usize) -> usize {
    (n + 3) & !3
}

fn read_u32(buf: &[u8], off: &mut usize) -> u32 {
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().expect("EOF reading u32"));
    *off += 4;
    v
}

fn read_f32_vec(buf: &[u8], off: &mut usize, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(f32::from_le_bytes(
            buf[*off..*off + 4].try_into().expect("EOF reading f32"),
        ));
        *off += 4;
    }
    out
}

fn json_val<'a>(js: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{}\"", key);
    let idx = js.find(&pat)? + pat.len();
    let rest = js[idx..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    Some(rest[..end].trim())
}

fn json_usize(js: &str, key: &str, def: usize) -> usize {
    json_val(js, key).and_then(|s| s.parse().ok()).unwrap_or(def)
}

fn json_f32(js: &str, key: &str) -> Option<f32> {
    let s = json_val(js, key)?;
    if s == "null" { None } else { s.parse().ok() }
}

fn json_bool(js: &str, key: &str, def: bool) -> bool {
    match json_val(js, key) {
        Some("true") => true,
        Some("false") => false,
        _ => def,
    }
}

fn take_tensor(map: &mut HashMap<String, Tensor>, k: &str) -> Tensor {
    map.remove(k).unwrap_or_else(|| panic!("missing tensor {}", k))
}

fn load_model(path: &str) -> Model {
    let buf = fs::read(path).unwrap_or_else(|e| {
        eprintln!("error: failed to read '{}': {}", path, e);
        process::exit(1);
    });
    assert!(buf.len() >= 16 && &buf[0..4] == b"DPIC", "invalid DPIC file");
    let mut off = 4;
    let version = read_u32(&buf, &mut off);
    let _quant_mode = read_u32(&buf, &mut off);
    let cfg_len = read_u32(&buf, &mut off) as usize;
    assert_eq!(version, 1, "unsupported DPIC version");
    let cfg_str = std::str::from_utf8(&buf[off..off + cfg_len]).expect("invalid UTF-8 config");
    off = align4(off + cfg_len);

    let num_heads = json_usize(cfg_str, "num_heads", 0);
    let model_dim = json_usize(cfg_str, "model_dim", 0);
    let head_dim = json_usize(cfg_str, "head_dim", if num_heads > 0 { model_dim / num_heads } else { 0 });
    let real_vocab_size = json_usize(cfg_str, "real_vocab_size", 50257);
    let attn_scale = json_f32(cfg_str, "attn_scale")
        .unwrap_or_else(|| if head_dim == 128 { 0.12 } else { 1.0 / (head_dim as f32).sqrt() });
    let cfg = Config {
        vocab_size: json_usize(cfg_str, "vocab_size", 50258),
        real_vocab_size,
        mask_id: json_usize(cfg_str, "mask_id", real_vocab_size),
        num_layers: json_usize(cfg_str, "num_layers", 0),
        model_dim,
        num_heads,
        head_dim,
        logit_softcap: json_f32(cfg_str, "logit_softcap").unwrap_or(15.0),
        attn_scale,
        use_unet_skips: json_bool(cfg_str, "use_unet_skips", true),
        use_value_embeds: json_bool(cfg_str, "use_value_embeds", true),
        use_time_cond: json_bool(cfg_str, "use_time_cond", false),
    };

    let n_tensors = read_u32(&buf, &mut off) as usize;
    let mut map = HashMap::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let nlen = read_u32(&buf, &mut off) as usize;
        let name = std::str::from_utf8(&buf[off..off + nlen]).expect("utf8 name").to_string();
        off = align4(off + nlen);
        let ndim = read_u32(&buf, &mut off) as usize;
        let mut shape = Vec::with_capacity(ndim);
        let mut nelem = 1usize;
        for _ in 0..ndim {
            let d = read_u32(&buf, &mut off) as usize;
            shape.push(d);
            nelem *= d;
        }
        let dtype = read_u32(&buf, &mut off);
        let data = match dtype {
            0 => TensorData::F32(read_f32_vec(&buf, &mut off, nelem)),
            1 => {
                assert_eq!(ndim, 2, "int8 tensor must be 2D");
                let (rows, cols) = (shape[0], shape[1]);
                let scales = read_f32_vec(&buf, &mut off, rows);
                let qdata: Vec<i8> = buf[off..off + rows * cols].iter().map(|&b| b as i8).collect();
                off = align4(off + rows * cols);
                TensorData::Int8 { scales, qdata }
            }
            _ => panic!("unsupported dtype {}", dtype),
        };
        map.insert(name, Tensor { shape, data });
    }

    let embed = take_tensor(&mut map, "embed.weight");
    let norm_in = take_tensor(&mut map, "norm_in.gains");
    let norm_out = take_tensor(&mut map, "norm_out.gains");
    let lm_head = take_tensor(&mut map, "lm_head.weight");

    let n_ve = if cfg.use_value_embeds && cfg.num_layers >= 2 {
        (cfg.num_layers / 2).min(3)
    } else {
        0
    };
    let value_embeds = (0..n_ve)
        .map(|k| take_tensor(&mut map, &format!("value_embeds.{}.weight", k)))
        .collect();
    let skip_weights = if cfg.use_unet_skips && cfg.num_layers >= 2 {
        Some(take_tensor(&mut map, "skip_weights"))
    } else {
        None
    };
    let time_embed = if cfg.use_time_cond && map.contains_key("time_embed.fc1.weight") {
        Some((
            take_tensor(&mut map, "time_embed.fc1.weight"),
            take_tensor(&mut map, "time_embed.fc1.bias"),
            take_tensor(&mut map, "time_embed.fc2.weight"),
            take_tensor(&mut map, "time_embed.fc2.bias"),
        ))
    } else {
        None
    };

    let mut blocks = Vec::with_capacity(cfg.num_layers);
    for i in 0..cfg.num_layers {
        let p = format!("blocks.{}", i);
        let ve_lamb = map.remove(&format!("{}.attn.ve_lamb", p)).map(|t| t.as_f32()[0]);
        blocks.push(Block {
            norm1: take_tensor(&mut map, &format!("{}.norm1.gains", p)),
            qkv: take_tensor(&mut map, &format!("{}.attn.qkv.weight", p)),
            proj: take_tensor(&mut map, &format!("{}.attn.proj.weight", p)),
            ve_lamb,
            norm2: take_tensor(&mut map, &format!("{}.norm2.gains", p)),
            fc: take_tensor(&mut map, &format!("{}.mlp.fc.weight", p)),
            mlp_proj: take_tensor(&mut map, &format!("{}.mlp.proj.weight", p)),
        });
    }
    let mlp_dim = blocks[0].fc.shape[0];
    let qkv_dim = cfg.num_heads * cfg.head_dim;

    Model {
        cfg, embed, norm_in, norm_out, lm_head, skip_weights,
        value_embeds, time_embed, blocks, qkv_dim, mlp_dim,
    }
}

fn rms_norm(src: &[f32], gains: Option<&[f32]>, rows: usize, dim: usize, dst: &mut [f32]) {
    for r in 0..rows {
        let s = &src[r * dim..(r + 1) * dim];
        let d = &mut dst[r * dim..(r + 1) * dim];
        let mut ss = 0.0f32;
        for &v in s { ss += v * v; }
        let inv = 1.0 / (ss / dim as f32 + RMS_EPS).sqrt();
        if let Some(g) = gains {
            for i in 0..dim { d[i] = s[i] * inv * g[i]; }
        } else {
            for i in 0..dim { d[i] = s[i] * inv; }
        }
    }
}

fn rms_norm_inplace(v: &mut [f32]) {
    let mut ss = 0.0f32;
    for &x in v.iter() { ss += x * x; }
    let inv = 1.0 / (ss / v.len() as f32 + RMS_EPS).sqrt();
    for x in v.iter_mut() { *x *= inv; }
}

fn apply_rope(v: &mut [f32], pos: usize, freqs: &[f32]) {
    let half = v.len() / 2;
    for (i, &freq) in freqs.iter().enumerate() {
        let theta = (pos as f32) * freq;
        let (s, c) = theta.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c + b * s;
        v[i + half] = -a * s + b * c;
    }
}

fn add_time_embed(te: &(Tensor, Tensor, Tensor, Tensor), x: &mut [f32], t_vec: &[f32]) {
    let (w1, b1, w2, b2) = te;
    let (t_len, d_in, h_dim, d_out) = (t_vec.len(), w1.shape[1], w1.shape[0], w2.shape[0]);
    let half = d_in / 2;
    let denom = (half.saturating_sub(1).max(1)) as f32;
    let mut sin_buf = vec![0.0f32; t_len * d_in];
    for (t, &tv) in t_vec.iter().enumerate() {
        for i in 0..half {
            let freq = (-(10000.0f32.ln()) * (i as f32) / denom).exp();
            let (s, c) = (tv * freq).sin_cos();
            sin_buf[t * d_in + i] = s;
            sin_buf[t * d_in + half + i] = c;
        }
    }
    let mut h = vec![0.0f32; t_len * h_dim];
    w1.matmul_t(&sin_buf, t_len, &mut h);
    let b1f = b1.as_f32();
    for t in 0..t_len {
        for i in 0..h_dim {
            let v = h[t * h_dim + i] + b1f[i];
            h[t * h_dim + i] = v / (1.0 + (-v).exp());
        }
    }
    let mut out = vec![0.0f32; t_len * d_out];
    w2.matmul_t(&h, t_len, &mut out);
    let b2f = b2.as_f32();
    for t in 0..t_len {
        for i in 0..d_out {
            x[t * d_out + i] += out[t * d_out + i] + b2f[i];
        }
    }
}

fn forward(
    m: &Model,
    x_noisy: &[usize],
    x_clean: Option<&[usize]>,
    block_size: usize,
    t_vals: Option<&[f32]>,
) -> Vec<f32> {
    let c = &m.cfg;
    let l = x_noisy.len();
    let is_block = x_clean.is_some();
    let t_len = if is_block { 2 * l } else { l };
    let (d, h_cnt, hd, qd) = (c.model_dim, c.num_heads, c.head_dim, m.qkv_dim);

    let mut ids = Vec::with_capacity(t_len);
    let mut pos = Vec::with_capacity(t_len);
    ids.extend_from_slice(x_noisy);
    pos.extend(0..l);
    if let Some(xc) = x_clean {
        ids.extend_from_slice(xc);
        pos.extend(0..l);
    }

    let half_rot = hd / 4;
    let freqs: Vec<f32> = (0..half_rot)
        .map(|i| {
            let frac = if half_rot > 1 { i as f32 / (half_rot - 1) as f32 } else { 0.0 };
            (1.0f32 / 1024.0).powf(frac)
        })
        .collect();

    let mut x = vec![0.0f32; t_len * d];
    for (t, &id) in ids.iter().enumerate() {
        m.embed.embed_row(id, &mut x[t * d..(t + 1) * d]);
    }
    let mut xn = vec![0.0f32; t_len * d];
    rms_norm(&x, Some(m.norm_in.as_f32()), t_len, d, &mut xn);
    x.copy_from_slice(&xn);

    if let (Some(te), Some(tv)) = (&m.time_embed, t_vals) {
        let mut t_vec = vec![0.0f32; t_len];
        if is_block {
            for i in 0..l { t_vec[i] = tv[i / block_size]; }
        } else {
            for i in 0..l { t_vec[i] = tv[0]; }
        }
        add_time_embed(te, &mut x, &t_vec);
    }

    let ves: Vec<Vec<f32>> = m.value_embeds.iter().map(|ve_w| {
        let mut buf = vec![0.0f32; t_len * qd];
        for (t, &id) in ids.iter().enumerate() {
            ve_w.embed_row(id, &mut buf[t * qd..(t + 1) * qd]);
        }
        buf
    }).collect();

    let n_skips = if m.skip_weights.is_some() { c.num_layers / 2 } else { 0 };
    let dec_start = c.num_layers - n_skips;
    let mut skips: Vec<Vec<f32>> = Vec::with_capacity(n_skips);

    let mut qkv = vec![0.0f32; t_len * 3 * qd];
    let mut attn_out = vec![0.0f32; t_len * qd];
    let mut proj_out = vec![0.0f32; t_len * d];
    let mut mlp_h = vec![0.0f32; t_len * m.mlp_dim];
    let mut scores = vec![0.0f32; t_len];

    for (layer, blk) in m.blocks.iter().enumerate() {
        if n_skips > 0 && layer >= dec_start {
            let sw = m.skip_weights.as_ref().unwrap().as_f32()[layer - dec_start];
            let sk = skips.pop().unwrap();
            for i in 0..x.len() { x[i] += sw * sk[i]; }
        }

        rms_norm(&x, Some(blk.norm1.as_f32()), t_len, d, &mut xn);
        blk.qkv.matmul_t(&xn, t_len, &mut qkv);

        let n_ve = ves.len();
        let ve_idx = if layer < n_ve {
            Some(layer)
        } else if layer >= c.num_layers - n_ve {
            Some(c.num_layers - 1 - layer)
        } else {
            None
        };
        if let (Some(vi), Some(lam)) = (ve_idx, blk.ve_lamb) {
            let one_m = 1.0 - lam;
            let ve = &ves[vi];
            for t in 0..t_len {
                let vt = &mut qkv[t * 3 * qd + 2 * qd..t * 3 * qd + 3 * qd];
                let vet = &ve[t * qd..(t + 1) * qd];
                for j in 0..qd { vt[j] = one_m * vt[j] + lam * vet[j]; }
            }
        }

        for t in 0..t_len {
            let base = t * 3 * qd;
            for h in 0..h_cnt {
                let qh = &mut qkv[base + h * hd..base + (h + 1) * hd];
                rms_norm_inplace(qh);
                apply_rope(qh, pos[t], &freqs);
                let kh = &mut qkv[base + qd + h * hd..base + qd + (h + 1) * hd];
                rms_norm_inplace(kh);
                apply_rope(kh, pos[t], &freqs);
            }
        }

        for h in 0..h_cnt {
            for qi in 0..t_len {
                let qh = &qkv[qi * 3 * qd + h * hd..qi * 3 * qd + (h + 1) * hd];
                let q_clean = is_block && qi >= l;
                let bq = if is_block { (qi % l) / block_size } else { 0 };
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..t_len {
                    if is_block {
                        let k_clean = ki >= l;
                        let bk = (ki % l) / block_size;
                        let ok = match (q_clean, k_clean) {
                            (false, false) => bq == bk,
                            (false, true) => bk < bq,
                            (true, true) => bk <= bq,
                            (true, false) => false,
                        };
                        if !ok { scores[ki] = f32::NEG_INFINITY; continue; }
                    }
                    let kh = &qkv[ki * 3 * qd + qd + h * hd..ki * 3 * qd + qd + (h + 1) * hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd { dot += qh[j] * kh[j]; }
                    let s = dot * c.attn_scale;
                    scores[ki] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_e = 0.0f32;
                for ki in 0..t_len {
                    let e = if scores[ki].is_finite() { (scores[ki] - max_s).exp() } else { 0.0 };
                    scores[ki] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                let out_h = &mut attn_out[qi * qd + h * hd..qi * qd + (h + 1) * hd];
                out_h.fill(0.0);
                for ki in 0..t_len {
                    let w = scores[ki] * inv_sum;
                    if w == 0.0 { continue; }
                    let vh = &qkv[ki * 3 * qd + 2 * qd + h * hd..ki * 3 * qd + 2 * qd + (h + 1) * hd];
                    for j in 0..hd { out_h[j] += w * vh[j]; }
                }
            }
        }

        blk.proj.matmul_t(&attn_out, t_len, &mut proj_out);
        for i in 0..x.len() { x[i] += proj_out[i]; }

        rms_norm(&x, Some(blk.norm2.as_f32()), t_len, d, &mut xn);
        blk.fc.matmul_t(&xn, t_len, &mut mlp_h);
        for v in mlp_h.iter_mut() {
            let r = v.max(0.0);
            *v = r * r;
        }
        blk.mlp_proj.matmul_t(&mlp_h, t_len, &mut proj_out);
        for i in 0..x.len() { x[i] += proj_out[i]; }

        if n_skips > 0 && layer < n_skips {
            skips.push(x.clone());
        }
    }

    rms_norm(&x[..l * d], Some(m.norm_out.as_f32()), l, d, &mut xn[..l * d]);
    let mut logits = vec![0.0f32; l * c.vocab_size];
    m.lm_head.matmul_t(&xn[..l * d], l, &mut logits);
    if c.logit_softcap > 0.0 {
        let (cap, cap2) = (c.logit_softcap, c.logit_softcap * c.logit_softcap);
        for v in logits.iter_mut() {
            *v = cap * *v / (*v * *v + cap2).sqrt();
        }
    }
    logits
}

fn rng_f32(state: &mut u64) -> f32 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    (((z ^ (z >> 31)) >> 40) as f32) * (1.0 / 16777216.0)
}

fn sample_row(row: &[f32], real_vocab: usize, temperature: f32, top_k: usize, rng: &mut u64) -> (usize, f32) {
    let real = &row[..real_vocab];
    if temperature <= 0.0 {
        let mut best = 0;
        let mut max_v = real[0];
        for (i, &v) in real.iter().enumerate().skip(1) {
            if v > max_v { max_v = v; best = i; }
        }
        let sum: f32 = real.iter().map(|&v| (v - max_v).exp()).sum();
        return (best, 1.0 / sum);
    }
    let mut pairs: Vec<(f32, usize)> = real.iter().enumerate().map(|(i, &v)| (v / temperature, i)).collect();
    let k = if top_k > 0 && top_k < real_vocab { top_k } else { real_vocab };
    if k < real_vocab {
        pairs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    }
    let slice = &pairs[..k];
    let max_v = slice.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = slice.iter().map(|p| (p.0 - max_v).exp()).collect();
    let sum: f32 = probs.iter().sum();
    let r = rng_f32(rng) * sum;
    let mut cdf = 0.0f32;
    let mut pick = k - 1;
    for (i, &p) in probs.iter().enumerate() {
        cdf += p;
        if cdf >= r { pick = i; break; }
    }
    (slice[pick].1, probs[pick] / sum)
}

fn unmask_step(
    x_view: &mut [usize],
    logits: &[f32],
    vocab: usize,
    real_vocab: usize,
    masked: &[usize],
    steps_left: usize,
    temperature: f32,
    top_k: usize,
    rng: &mut u64,
) {
    let mut scored: Vec<(f32, usize, usize)> = Vec::with_capacity(masked.len());
    for &pos in masked {
        let (tok, conf) = sample_row(&logits[pos * vocab..(pos + 1) * vocab], real_vocab, temperature, top_k, rng);
        scored.push((conf, pos, tok));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let k = if steps_left <= 1 {
        masked.len()
    } else {
        masked.len().div_ceil(steps_left).clamp(1, masked.len())
    };
    for &(_, pos, tok) in &scored[..k] {
        x_view[pos] = tok;
    }
}

fn generate_mdlm(
    m: &Model, seq_len: usize, steps: usize, prompt: &[usize], suffix: &[usize],
    temperature: f32, top_k: usize, rng: &mut u64,
) -> Vec<usize> {
    let (mask_id, v, rv) = (m.cfg.mask_id, m.cfg.vocab_size, m.cfg.real_vocab_size);
    let mut x = vec![mask_id; seq_len];
    for (i, &tok) in prompt.iter().take(seq_len).enumerate() { x[i] = tok; }
    for (i, &tok) in suffix.iter().take(seq_len).enumerate() { x[seq_len - suffix.len().min(seq_len) + i] = tok; }
    for step in 0..steps {
        let masked: Vec<usize> = (0..seq_len).filter(|&i| x[i] == mask_id).collect();
        if masked.is_empty() { break; }
        let t = (masked.len() as f32 / seq_len as f32).clamp(EVAL_EPS, 1.0);
        let logits = forward(m, &x, None, 0, Some(&[t]));
        unmask_step(&mut x, &logits, v, rv, &masked, steps - step, temperature, top_k, rng);
    }
    x
}

fn generate_block(
    m: &Model, num_blocks: usize, block_size: usize, steps_per_block: usize, prompt: &[usize],
    temperature: f32, top_k: usize, rng: &mut u64,
) -> Vec<usize> {
    let (mask_id, v, rv) = (m.cfg.mask_id, m.cfg.vocab_size, m.cfg.real_vocab_size);
    let total = num_blocks * block_size;
    let (mut x_clean, mut x_noisy) = (vec![0usize; total], vec![mask_id; total]);
    let mut start_blk = 0;
    if !prompt.is_empty() {
        let np = prompt.len().min(total);
        let full = (np / block_size) * block_size;
        x_clean[..full].copy_from_slice(&prompt[..full]);
        x_noisy[..np].copy_from_slice(&prompt[..np]);
        start_blk = full / block_size;
    }
    for blk in start_blk..num_blocks {
        let (b0, b1) = (blk * block_size, (blk + 1) * block_size);
        for step in 0..steps_per_block {
            let masked: Vec<usize> = (0..block_size).filter(|&i| x_noisy[b0 + i] == mask_id).collect();
            if masked.is_empty() { break; }
            let mut t_blocks = vec![EVAL_EPS; blk + 1];
            t_blocks[blk] = (masked.len() as f32 / block_size as f32).clamp(EVAL_EPS, 1.0);
            let logits = forward(m, &x_noisy[..b1], Some(&x_clean[..b1]), block_size, Some(&t_blocks));
            unmask_step(
                &mut x_noisy[b0..b1], &logits[b0 * v..b1 * v], v, rv,
                &masked, steps_per_block - step, temperature, top_k, rng,
            );
        }
        x_clean[b0..b1].copy_from_slice(&x_noisy[b0..b1]);
    }
    x_clean
}

fn parse_csv(s: &str) -> Vec<usize> {
    if s.is_empty() { return Vec::new(); }
    s.split(',').filter(|p| !p.trim().is_empty()).map(|p| p.trim().parse().expect("int")).collect()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let (mut weights, mut mode) = (String::new(), "mdlm".to_string());
    let (mut tokens_s, mut clean_s, mut prompt_s, mut suffix_s) = (String::new(), String::new(), String::new(), String::new());
    let (mut seq_len, mut steps, mut block_size, mut num_blocks, mut top_k) = (64usize, 32usize, 16usize, 4usize, 50usize);
    let (mut temperature, mut seed) = (0.8f32, 42u64);

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => { i += 1; weights = args[i].clone(); }
            "--mode" => { i += 1; mode = args[i].clone(); }
            "--tokens" => { i += 1; tokens_s = args[i].clone(); }
            "--clean-tokens" => { i += 1; clean_s = args[i].clone(); }
            "--prompt-ids" => { i += 1; prompt_s = args[i].clone(); }
            "--suffix-ids" => { i += 1; suffix_s = args[i].clone(); }
            "--seq-len" => { i += 1; seq_len = args[i].parse().unwrap(); }
            "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
            "--block-size" => { i += 1; block_size = args[i].parse().unwrap(); }
            "--num-blocks" => { i += 1; num_blocks = args[i].parse().unwrap(); }
            "--temperature" => { i += 1; temperature = args[i].parse().unwrap(); }
            "--top-k" => { i += 1; top_k = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            _ => {}
        }
        i += 1;
    }
    if weights.is_empty() {
        eprintln!("usage: {} --weights <model.bin> [--mode mdlm|block|forward] ...", args[0]);
        process::exit(1);
    }

    let model = load_model(&weights);
    if mode == "forward" {
        let toks = parse_csv(&tokens_s);
        let clean = parse_csv(&clean_s);
        assert!(!toks.is_empty(), "--tokens required for forward mode");
        let logits = forward(&model, &toks, if clean.is_empty() { None } else { Some(&clean) }, block_size, None);
        let (v, rv) = (model.cfg.vocab_size, model.cfg.real_vocab_size);
        let argmax: Vec<String> = (0..toks.len()).map(|t| {
            let row = &logits[t * v..t * v + rv];
            let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            best.to_string()
        }).collect();
        let vals: Vec<String> = logits.iter().map(|x| format!("{:.9}", x)).collect();
        println!("{{\"argmax\":[{}],\"logits\":[{}]}}", argmax.join(","), vals.join(","));
    } else if mode == "block" {
        let prompt = parse_csv(&prompt_s);
        let out = generate_block(&model, num_blocks, block_size, steps, &prompt, temperature, top_k, &mut seed);
        println!("{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    } else {
        let prompt = parse_csv(&prompt_s);
        let suffix = parse_csv(&suffix_s);
        let out = generate_mdlm(&model, seq_len, steps, &prompt, &suffix, temperature, top_k, &mut seed);
        println!("{}", out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" "));
    }
}
