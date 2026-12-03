/*
 * diffusion_picogpt.c — Zero-dependency C99 inference for Diffusion-NanoGPT.
 * Supports fp32 and per-row int8 DPIC v1 .bin weights, MDLM bidirectional
 * diffusion, BD3-LM Block Diffusion, and confidence-based parallel unmasking.
 *
 * Build:
 *   clang -O3 -march=native diffusion_picogpt.c -lm -o diffusion_picogpt
 */

#include <ctype.h>
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RMS_EPS 1.1920929e-7f
#define EVAL_EPS 1e-3f

typedef struct {
    int vocab_size, real_vocab_size, mask_id;
    int num_layers, model_dim, num_heads, head_dim;
    float logit_softcap, attn_scale;
    bool has_attn_scale, use_unet_skips, use_value_embeds, use_time_cond;
} Config;

typedef struct {
    char *name;
    int ndim;
    uint32_t shape[4];
    uint32_t dtype; /* 0 = fp32, 1 = int8 per-row */
    float *f32;
    float *scales;
    int8_t *qdata;
} Tensor;

typedef struct {
    const Tensor *norm1, *qkv, *proj, *ve_lamb, *norm2, *fc, *mlp_proj;
} Block;

typedef struct {
    Config cfg;
    uint8_t *file_buf;
    Tensor *tensors;
    uint32_t n_tensors;
    const Tensor *embed, *norm_in, *norm_out, *lm_head, *skip_weights;
    const Tensor *time_w1, *time_b1, *time_w2, *time_b2;
    const Tensor **value_embeds;
    Block *blocks;
    int n_ve, n_skips, mlp_dim, qkv_dim;
} Model;

static void die(const char *msg) {
    fprintf(stderr, "error: %s\n", msg);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz);
    if (!p) die("out of memory");
    return p;
}

static uint32_t read_u32(const uint8_t *buf, size_t *off, size_t len) {
    if (*off + 4 > len) die("unexpected EOF reading u32");
    uint32_t v;
    memcpy(&v, buf + *off, 4);
    *off += 4;
    return v;
}

static size_t align4(size_t n) { return (n + 3u) & ~(size_t)3u; }

/* Minimal JSON flat-object field extractors for DPIC config header. */
static const char *json_find_val(const char *js, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(js, pat);
    if (!p) return NULL;
    p += strlen(pat);
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    return p;
}

static int json_int(const char *js, const char *key, int def) {
    const char *p = json_find_val(js, key);
    return (p && (*p == '-' || isdigit((unsigned char)*p))) ? (int)strtol(p, NULL, 10) : def;
}

static float json_float(const char *js, const char *key, float def, bool *found) {
    const char *p = json_find_val(js, key);
    if (!p || strncmp(p, "null", 4) == 0) {
        if (found) *found = false;
        return def;
    }
    if (found) *found = true;
    return strtof(p, NULL);
}

static bool json_bool(const char *js, const char *key, bool def) {
    const char *p = json_find_val(js, key);
    if (!p) return def;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return def;
}

static const Tensor *find_tensor(const Model *m, const char *name, bool required) {
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    if (required) {
        fprintf(stderr, "error: missing tensor '%s'\n", name);
        exit(1);
    }
    return NULL;
}

static void load_model(Model *m, const char *path) {
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open weights file");
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    if (fsize < 16) die("weights file too small");
    fseek(f, 0, SEEK_SET);
    size_t len = (size_t)fsize;
    m->file_buf = (uint8_t *)xmalloc(len);
    if (fread(m->file_buf, 1, len, f) != len) die("short read on weights file");
    fclose(f);

    if (memcmp(m->file_buf, "DPIC", 4) != 0) die("invalid DPIC magic");
    size_t off = 4;
    uint32_t version = read_u32(m->file_buf, &off, len);
    (void)read_u32(m->file_buf, &off, len); /* quant_mode */
    uint32_t cfg_len = read_u32(m->file_buf, &off, len);
    if (version != 1) die("unsupported DPIC version");
    if (off + cfg_len > len) die("truncated config JSON");

    char *cfg_str = (char *)xmalloc(cfg_len + 1);
    memcpy(cfg_str, m->file_buf + off, cfg_len);
    cfg_str[cfg_len] = '\0';
    off = align4(off + cfg_len);

    Config *c = &m->cfg;
    c->vocab_size = json_int(cfg_str, "vocab_size", 50258);
    c->real_vocab_size = json_int(cfg_str, "real_vocab_size", 50257);
    c->mask_id = json_int(cfg_str, "mask_id", c->real_vocab_size);
    c->num_layers = json_int(cfg_str, "num_layers", 0);
    c->model_dim = json_int(cfg_str, "model_dim", 0);
    c->num_heads = json_int(cfg_str, "num_heads", 0);
    c->head_dim = json_int(cfg_str, "head_dim", c->num_heads ? c->model_dim / c->num_heads : 0);
    c->logit_softcap = json_float(cfg_str, "logit_softcap", 15.0f, NULL);
    c->attn_scale = json_float(cfg_str, "attn_scale", 0.0f, &c->has_attn_scale);
    if (!c->has_attn_scale) c->attn_scale = (c->head_dim == 128) ? 0.12f : 1.0f / sqrtf((float)c->head_dim);
    c->use_unet_skips = json_bool(cfg_str, "use_unet_skips", true);
    c->use_value_embeds = json_bool(cfg_str, "use_value_embeds", true);
    c->use_time_cond = json_bool(cfg_str, "use_time_cond", false);
    free(cfg_str);

    m->n_tensors = read_u32(m->file_buf, &off, len);
    m->tensors = (Tensor *)xcalloc(m->n_tensors, sizeof(Tensor));
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        Tensor *t = &m->tensors[i];
        uint32_t nlen = read_u32(m->file_buf, &off, len);
        if (off + nlen > len) die("truncated tensor name");
        t->name = (char *)xmalloc(nlen + 1);
        memcpy(t->name, m->file_buf + off, nlen);
        t->name[nlen] = '\0';
        off = align4(off + nlen);

        uint32_t ndim = read_u32(m->file_buf, &off, len);
        if (ndim > 4) die("tensor ndim > 4");
        t->ndim = (int)ndim;
        size_t nelem = 1;
        for (uint32_t d = 0; d < ndim; d++) {
            t->shape[d] = read_u32(m->file_buf, &off, len);
            nelem *= t->shape[d];
        }
        t->dtype = read_u32(m->file_buf, &off, len);
        if (t->dtype == 0) {
            size_t bytes = nelem * sizeof(float);
            if (off + bytes > len) die("truncated fp32 tensor");
            t->f32 = (float *)(m->file_buf + off);
            off += bytes;
        } else if (t->dtype == 1) {
            if (ndim != 2) die("int8 tensor must be 2D");
            size_t rows = t->shape[0], cols = t->shape[1];
            if (off + rows * 4 + rows * cols > len) die("truncated int8 tensor");
            t->scales = (float *)(m->file_buf + off);
            off += rows * 4;
            t->qdata = (int8_t *)(m->file_buf + off);
            off = align4(off + rows * cols);
        } else {
            die("unsupported tensor dtype");
        }
    }

    m->embed = find_tensor(m, "embed.weight", true);
    m->norm_in = find_tensor(m, "norm_in.gains", true);
    m->norm_out = find_tensor(m, "norm_out.gains", true);
    m->lm_head = find_tensor(m, "lm_head.weight", true);
    m->qkv_dim = c->num_heads * c->head_dim;

    m->n_ve = (c->use_value_embeds && c->num_layers >= 2) ? (c->num_layers / 2 < 3 ? c->num_layers / 2 : 3) : 0;
    if (m->n_ve > 0) {
        m->value_embeds = (const Tensor **)xcalloc((size_t)m->n_ve, sizeof(Tensor *));
        for (int k = 0; k < m->n_ve; k++) {
            char buf[64];
            snprintf(buf, sizeof(buf), "value_embeds.%d.weight", k);
            m->value_embeds[k] = find_tensor(m, buf, true);
        }
    }

    m->n_skips = (c->use_unet_skips && c->num_layers >= 2) ? (c->num_layers / 2) : 0;
    if (m->n_skips > 0) m->skip_weights = find_tensor(m, "skip_weights", true);

    if (c->use_time_cond) {
        m->time_w1 = find_tensor(m, "time_embed.fc1.weight", false);
        m->time_b1 = find_tensor(m, "time_embed.fc1.bias", false);
        m->time_w2 = find_tensor(m, "time_embed.fc2.weight", false);
        m->time_b2 = find_tensor(m, "time_embed.fc2.bias", false);
    }

    m->blocks = (Block *)xcalloc((size_t)c->num_layers, sizeof(Block));
    for (int i = 0; i < c->num_layers; i++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "blocks.%d.norm1.gains", i);
        m->blocks[i].norm1 = find_tensor(m, buf, true);
        snprintf(buf, sizeof(buf), "blocks.%d.attn.qkv.weight", i);
        m->blocks[i].qkv = find_tensor(m, buf, true);
        snprintf(buf, sizeof(buf), "blocks.%d.attn.proj.weight", i);
        m->blocks[i].proj = find_tensor(m, buf, true);
        snprintf(buf, sizeof(buf), "blocks.%d.attn.ve_lamb", i);
        m->blocks[i].ve_lamb = find_tensor(m, buf, false);
        snprintf(buf, sizeof(buf), "blocks.%d.norm2.gains", i);
        m->blocks[i].norm2 = find_tensor(m, buf, true);
        snprintf(buf, sizeof(buf), "blocks.%d.mlp.fc.weight", i);
        m->blocks[i].fc = find_tensor(m, buf, true);
        snprintf(buf, sizeof(buf), "blocks.%d.mlp.proj.weight", i);
        m->blocks[i].mlp_proj = find_tensor(m, buf, true);
    }
    m->mlp_dim = (int)m->blocks[0].fc->shape[0];
}

static void free_model(Model *m) {
    for (uint32_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
    free(m->tensors);
    free(m->value_embeds);
    free(m->blocks);
    free(m->file_buf);
}

/* Tensor primitives: embedding row lookup, linear projection (fp32/int8), RMSNorm, RoPE. */
static void embed_row(float *dst, const Tensor *w, int idx) {
    int cols = (int)w->shape[1];
    if (w->dtype == 0) {
        memcpy(dst, w->f32 + (size_t)idx * cols, (size_t)cols * sizeof(float));
    } else {
        float sc = w->scales[idx];
        const int8_t *row = w->qdata + (size_t)idx * cols;
        for (int c = 0; c < cols; c++) dst[c] = (float)row[c] * sc;
    }
}

static void matmul_t(float *y, const float *x, const Tensor *w, int T) {
    int rows = (int)w->shape[0], cols = (int)w->shape[1];
    if (w->dtype == 0) {
        for (int t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * cols;
            float *yt = y + (size_t)t * rows;
            for (int r = 0; r < rows; r++) {
                const float *wr = w->f32 + (size_t)r * cols;
                float acc = 0.0f;
                for (int c = 0; c < cols; c++) acc += xt[c] * wr[c];
                yt[r] = acc;
            }
        }
    } else {
        for (int t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * cols;
            float *yt = y + (size_t)t * rows;
            for (int r = 0; r < rows; r++) {
                const int8_t *wr = w->qdata + (size_t)r * cols;
                float acc = 0.0f;
                for (int c = 0; c < cols; c++) acc += xt[c] * (float)wr[c];
                yt[r] = acc * w->scales[r];
            }
        }
    }
}

static void rms_norm(float *dst, const float *src, const float *gains, int rows, int dim) {
    for (int r = 0; r < rows; r++) {
        const float *s = src + (size_t)r * dim;
        float *d = dst + (size_t)r * dim;
        float ss = 0.0f;
        for (int i = 0; i < dim; i++) ss += s[i] * s[i];
        float inv = 1.0f / sqrtf(ss / (float)dim + RMS_EPS);
        if (gains) {
            for (int i = 0; i < dim; i++) d[i] = s[i] * inv * gains[i];
        } else {
            for (int i = 0; i < dim; i++) d[i] = s[i] * inv;
        }
    }
}

static void apply_rope(float *x, int pos, int head_dim, const float *freqs) {
    int half = head_dim / 2;
    int half_rot = head_dim / 4;
    for (int i = 0; i < half_rot; i++) {
        float theta = (float)pos * freqs[i];
        float c = cosf(theta), s = sinf(theta);
        float a = x[i], b = x[i + half];
        x[i] = a * c + b * s;
        x[i + half] = -a * s + b * c;
    }
}

static void add_time_embed(const Model *m, float *x, const float *t_vec, int T) {
    int d_in = (int)m->time_w1->shape[1], h_dim = (int)m->time_w1->shape[0];
    int d_out = (int)m->time_w2->shape[0], half = d_in / 2;
    float *sin_buf = (float *)xmalloc((size_t)T * d_in * sizeof(float));
    float *h = (float *)xmalloc((size_t)T * h_dim * sizeof(float));
    float *out = (float *)xmalloc((size_t)T * d_out * sizeof(float));
    float denom = (float)(half > 1 ? half - 1 : 1);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < half; i++) {
            float freq = expf(-logf(10000.0f) * (float)i / denom);
            float arg = t_vec[t] * freq;
            sin_buf[(size_t)t * d_in + i] = sinf(arg);
            sin_buf[(size_t)t * d_in + half + i] = cosf(arg);
        }
    }
    matmul_t(h, sin_buf, m->time_w1, T);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < h_dim; i++) {
            float v = h[(size_t)t * h_dim + i] + m->time_b1->f32[i];
            h[(size_t)t * h_dim + i] = v / (1.0f + expf(-v));
        }
    }
    matmul_t(out, h, m->time_w2, T);
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < d_out; i++) {
            x[(size_t)t * d_out + i] += out[(size_t)t * d_out + i] + m->time_b2->f32[i];
        }
    }
    free(sin_buf);
    free(h);
    free(out);
}

/* Forward pass: MDLM (x_clean == NULL) or vectorized BD3-LM Block Diffusion (x_clean != NULL). */
static void forward(const Model *m, const int *x_noisy, int L, const int *x_clean,
                    int block_size, const float *t_vals, float *logits_out) {
    const Config *c = &m->cfg;
    const bool is_block = (x_clean != NULL);
    const int T = is_block ? 2 * L : L;
    const int D = c->model_dim, H = c->num_heads, HD = c->head_dim, QD = m->qkv_dim;

    int *ids = (int *)xmalloc((size_t)T * sizeof(int));
    int *pos = (int *)xmalloc((size_t)T * sizeof(int));
    for (int i = 0; i < L; i++) { ids[i] = x_noisy[i]; pos[i] = i; }
    if (is_block) {
        for (int i = 0; i < L; i++) { ids[L + i] = x_clean[i]; pos[L + i] = i; }
    }

    float *x = (float *)xmalloc((size_t)T * D * sizeof(float));
    float *xn = (float *)xmalloc((size_t)T * D * sizeof(float));
    float *qkv = (float *)xmalloc((size_t)T * 3 * QD * sizeof(float));
    float *attn_out = (float *)xmalloc((size_t)T * QD * sizeof(float));
    float *proj_out = (float *)xmalloc((size_t)T * D * sizeof(float));
    float *mlp_h = (float *)xmalloc((size_t)T * m->mlp_dim * sizeof(float));
    float *scores = (float *)xmalloc((size_t)T * sizeof(float));

    int half_rot = HD / 4;
    float *freqs = (float *)xmalloc((size_t)(half_rot > 0 ? half_rot : 1) * sizeof(float));
    for (int i = 0; i < half_rot; i++) {
        float frac = (half_rot > 1) ? ((float)i / (float)(half_rot - 1)) : 0.0f;
        freqs[i] = powf(1.0f / 1024.0f, frac);
    }

    for (int t = 0; t < T; t++) embed_row(x + (size_t)t * D, m->embed, ids[t]);
    rms_norm(x, x, m->norm_in->f32, T, D);

    if (c->use_time_cond && t_vals && m->time_w1) {
        float *t_vec = (float *)xcalloc((size_t)T, sizeof(float));
        if (is_block) {
            for (int i = 0; i < L; i++) t_vec[i] = t_vals[i / block_size];
        } else {
            for (int i = 0; i < L; i++) t_vec[i] = t_vals[0];
        }
        add_time_embed(m, x, t_vec, T);
        free(t_vec);
    }

    float **ves = NULL;
    if (m->n_ve > 0) {
        ves = (float **)xmalloc((size_t)m->n_ve * sizeof(float *));
        for (int k = 0; k < m->n_ve; k++) {
            ves[k] = (float *)xmalloc((size_t)T * QD * sizeof(float));
            for (int t = 0; t < T; t++) embed_row(ves[k] + (size_t)t * QD, m->value_embeds[k], ids[t]);
        }
    }

    float **skips = NULL;
    int skip_top = 0, dec_start = c->num_layers - m->n_skips;
    if (m->n_skips > 0) {
        skips = (float **)xmalloc((size_t)m->n_skips * sizeof(float *));
        for (int k = 0; k < m->n_skips; k++) skips[k] = (float *)xmalloc((size_t)T * D * sizeof(float));
    }

    for (int layer = 0; layer < c->num_layers; layer++) {
        if (m->n_skips > 0 && layer >= dec_start) {
            float sw = m->skip_weights->f32[layer - dec_start];
            const float *sk = skips[--skip_top];
            for (size_t i = 0; i < (size_t)T * D; i++) x[i] += sw * sk[i];
        }

        const Block *blk = &m->blocks[layer];
        rms_norm(xn, x, blk->norm1->f32, T, D);
        matmul_t(qkv, xn, blk->qkv, T);

        int ve_idx = -1;
        if (layer < m->n_ve) ve_idx = layer;
        else if (layer >= c->num_layers - m->n_ve) ve_idx = c->num_layers - 1 - layer;
        if (ve_idx >= 0 && blk->ve_lamb) {
            float lam = blk->ve_lamb->f32[0], one_m = 1.0f - lam;
            const float *ve = ves[ve_idx];
            for (int t = 0; t < T; t++) {
                float *vt = qkv + (size_t)t * 3 * QD + 2 * QD;
                const float *vet = ve + (size_t)t * QD;
                for (int j = 0; j < QD; j++) vt[j] = one_m * vt[j] + lam * vet[j];
            }
        }

        for (int t = 0; t < T; t++) {
            float *qt = qkv + (size_t)t * 3 * QD;
            float *kt = qt + QD;
            for (int h = 0; h < H; h++) {
                float *qh = qt + h * HD;
                float *kh = kt + h * HD;
                rms_norm(qh, qh, NULL, 1, HD);
                rms_norm(kh, kh, NULL, 1, HD);
                apply_rope(qh, pos[t], HD, freqs);
                apply_rope(kh, pos[t], HD, freqs);
            }
        }

        for (int h = 0; h < H; h++) {
            for (int qi = 0; qi < T; qi++) {
                const float *qh = qkv + (size_t)qi * 3 * QD + h * HD;
                bool q_clean = is_block && (qi >= L);
                int bq = is_block ? ((qi % L) / block_size) : 0;
                float max_s = -INFINITY;
                for (int ki = 0; ki < T; ki++) {
                    if (is_block) {
                        bool k_clean = (ki >= L);
                        int bk = (ki % L) / block_size;
                        bool ok = (!q_clean && !k_clean) ? (bq == bk)
                                : (!q_clean && k_clean)  ? (bk < bq)
                                : (q_clean && k_clean)   ? (bk <= bq) : false;
                        if (!ok) { scores[ki] = -INFINITY; continue; }
                    }
                    const float *kh = qkv + (size_t)ki * 3 * QD + QD + h * HD;
                    float dot = 0.0f;
                    for (int j = 0; j < HD; j++) dot += qh[j] * kh[j];
                    float s = dot * c->attn_scale;
                    scores[ki] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int ki = 0; ki < T; ki++) {
                    float e = isfinite(scores[ki]) ? expf(scores[ki] - max_s) : 0.0f;
                    scores[ki] = e;
                    sum_e += e;
                }
                float inv_sum = 1.0f / sum_e;
                float *out_h = attn_out + (size_t)qi * QD + h * HD;
                memset(out_h, 0, (size_t)HD * sizeof(float));
                for (int ki = 0; ki < T; ki++) {
                    float w = scores[ki] * inv_sum;
                    if (w == 0.0f) continue;
                    const float *vh = qkv + (size_t)ki * 3 * QD + 2 * QD + h * HD;
                    for (int j = 0; j < HD; j++) out_h[j] += w * vh[j];
                }
            }
        }

        matmul_t(proj_out, attn_out, blk->proj, T);
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_out[i];

        rms_norm(xn, x, blk->norm2->f32, T, D);
        matmul_t(mlp_h, xn, blk->fc, T);
        for (size_t i = 0; i < (size_t)T * m->mlp_dim; i++) {
            float v = mlp_h[i] > 0.0f ? mlp_h[i] : 0.0f;
            mlp_h[i] = v * v;
        }
        matmul_t(proj_out, mlp_h, blk->mlp_proj, T);
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] += proj_out[i];

        if (m->n_skips > 0 && layer < m->n_skips) {
            memcpy(skips[skip_top++], x, (size_t)T * D * sizeof(float));
        }
    }

    rms_norm(xn, x, m->norm_out->f32, L, D);
    matmul_t(logits_out, xn, m->lm_head, L);
    if (c->logit_softcap > 0.0f) {
        float cap = c->logit_softcap, cap2 = cap * cap;
        size_t total = (size_t)L * c->vocab_size;
        for (size_t i = 0; i < total; i++) {
            float v = logits_out[i];
            logits_out[i] = cap * v / sqrtf(v * v + cap2);
        }
    }

    if (ves) { for (int k = 0; k < m->n_ve; k++) free(ves[k]); free(ves); }
    if (skips) { for (int k = 0; k < m->n_skips; k++) free(skips[k]); free(skips); }
    free(freqs); free(scores); free(mlp_h); free(proj_out);
    free(attn_out); free(qkv); free(xn); free(x); free(pos); free(ids);
}

/* SplitMix64 PRNG + confidence-based parallel unmasking. */
static float rng_f32(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return (float)((z ^ (z >> 31)) >> 40) * (1.0f / 16777216.0f);
}

typedef struct { float val; int idx; } Pair;
static int cmp_pair_desc(const void *a, const void *b) {
    float va = ((const Pair *)a)->val, vb = ((const Pair *)b)->val;
    return (va < vb) - (va > vb);
}

static void sample_row(const float *row, int real_vocab, float temperature, int top_k,
                       uint64_t *rng, int *tok_out, float *conf_out) {
    float *probs = (float *)xmalloc((size_t)real_vocab * sizeof(float));
    if (temperature <= 0.0f) {
        float max_v = row[0];
        int best = 0;
        for (int i = 1; i < real_vocab; i++) if (row[i] > max_v) { max_v = row[i]; best = i; }
        float sum = 0.0f;
        for (int i = 0; i < real_vocab; i++) sum += expf(row[i] - max_v);
        *tok_out = best;
        *conf_out = 1.0f / sum;
        free(probs);
        return;
    }
    Pair *pairs = (Pair *)xmalloc((size_t)real_vocab * sizeof(Pair));
    for (int i = 0; i < real_vocab; i++) { pairs[i].val = row[i] / temperature; pairs[i].idx = i; }
    int k = (top_k > 0 && top_k < real_vocab) ? top_k : real_vocab;
    if (k < real_vocab) qsort(pairs, (size_t)real_vocab, sizeof(Pair), cmp_pair_desc);
    float max_v = -INFINITY;
    for (int i = 0; i < k; i++) if (pairs[i].val > max_v) max_v = pairs[i].val;
    float sum = 0.0f;
    for (int i = 0; i < k; i++) { probs[i] = expf(pairs[i].val - max_v); sum += probs[i]; }
    float r = rng_f32(rng) * sum, cdf = 0.0f;
    int pick = k - 1;
    for (int i = 0; i < k; i++) { cdf += probs[i]; if (cdf >= r) { pick = i; break; } }
    *tok_out = pairs[pick].idx;
    *conf_out = probs[pick] / sum;
    free(pairs);
    free(probs);
}

static void unmask_step(int *x_view, const float *logits, int vocab, int real_vocab,
                        const int *masked, int n_masked, int steps_left,
                        float temperature, int top_k, uint64_t *rng) {
    int *preds = (int *)xmalloc((size_t)n_masked * sizeof(int));
    Pair *confs = (Pair *)xmalloc((size_t)n_masked * sizeof(Pair));
    for (int i = 0; i < n_masked; i++) {
        int pos = masked[i];
        sample_row(logits + (size_t)pos * vocab, real_vocab, temperature, top_k, rng, &preds[i], &confs[i].val);
        confs[i].idx = i;
    }
    qsort(confs, (size_t)n_masked, sizeof(Pair), cmp_pair_desc);
    int k = (steps_left <= 1) ? n_masked : (n_masked + steps_left - 1) / steps_left;
    if (k < 1) k = 1;
    if (k > n_masked) k = n_masked;
    for (int i = 0; i < k; i++) {
        int mi = confs[i].idx;
        x_view[masked[mi]] = preds[mi];
    }
    free(preds);
    free(confs);
}

static void generate_mdlm(const Model *m, int *out, int seq_len, int steps,
                          const int *prompt, int n_prompt, const int *suffix, int n_suffix,
                          float temperature, int top_k, uint64_t *rng) {
    int mask_id = m->cfg.mask_id, V = m->cfg.vocab_size, RV = m->cfg.real_vocab_size;
    for (int i = 0; i < seq_len; i++) out[i] = mask_id;
    for (int i = 0; i < n_prompt && i < seq_len; i++) out[i] = prompt[i];
    for (int i = 0; i < n_suffix && i < seq_len; i++) out[seq_len - n_suffix + i] = suffix[i];

    float *logits = (float *)xmalloc((size_t)seq_len * V * sizeof(float));
    int *masked = (int *)xmalloc((size_t)seq_len * sizeof(int));
    for (int step = 0; step < steps; step++) {
        int nm = 0;
        for (int i = 0; i < seq_len; i++) if (out[i] == mask_id) masked[nm++] = i;
        if (nm == 0) break;
        float t = (float)nm / (float)seq_len;
        if (t < EVAL_EPS) t = EVAL_EPS;
        if (t > 1.0f) t = 1.0f;
        forward(m, out, seq_len, NULL, 0, &t, logits);
        unmask_step(out, logits, V, RV, masked, nm, steps - step, temperature, top_k, rng);
    }
    free(masked);
    free(logits);
}

static void generate_block(const Model *m, int *out, int num_blocks, int block_size,
                           int steps_per_block, const int *prompt, int n_prompt,
                           float temperature, int top_k, uint64_t *rng) {
    int mask_id = m->cfg.mask_id, V = m->cfg.vocab_size, RV = m->cfg.real_vocab_size;
    int total = num_blocks * block_size;
    int *x_noisy = (int *)xmalloc((size_t)total * sizeof(int));
    for (int i = 0; i < total; i++) { out[i] = 0; x_noisy[i] = mask_id; }

    int start_blk = 0;
    if (n_prompt > 0) {
        int np = n_prompt < total ? n_prompt : total;
        int full = (np / block_size) * block_size;
        for (int i = 0; i < full; i++) out[i] = prompt[i];
        for (int i = 0; i < np; i++) x_noisy[i] = prompt[i];
        start_blk = full / block_size;
    }

    float *logits = (float *)xmalloc((size_t)total * V * sizeof(float));
    float *t_blocks = (float *)xmalloc((size_t)num_blocks * sizeof(float));
    int *masked = (int *)xmalloc((size_t)block_size * sizeof(int));
    for (int blk = start_blk; blk < num_blocks; blk++) {
        int b0 = blk * block_size, b1 = b0 + block_size;
        for (int step = 0; step < steps_per_block; step++) {
            int nm = 0;
            for (int i = 0; i < block_size; i++) if (x_noisy[b0 + i] == mask_id) masked[nm++] = i;
            if (nm == 0) break;
            for (int b = 0; b < blk; b++) t_blocks[b] = EVAL_EPS;
            float t = (float)nm / (float)block_size;
            t_blocks[blk] = t < EVAL_EPS ? EVAL_EPS : (t > 1.0f ? 1.0f : t);
            forward(m, x_noisy, b1, out, block_size, t_blocks, logits);
            unmask_step(x_noisy + b0, logits + (size_t)b0 * V, V, RV, masked, nm,
                        steps_per_block - step, temperature, top_k, rng);
        }
        memcpy(out + b0, x_noisy + b0, (size_t)block_size * sizeof(int));
    }
    free(masked); free(t_blocks); free(logits); free(x_noisy);
}

static int parse_csv_ints(const char *s, int **out) {
    if (!s || !*s) { *out = NULL; return 0; }
    int cap = 16, n = 0;
    int *arr = (int *)xmalloc((size_t)cap * sizeof(int));
    const char *p = s;
    while (*p) {
        if (n == cap) { cap *= 2; arr = (int *)realloc(arr, (size_t)cap * sizeof(int)); }
        char *end = NULL;
        arr[n++] = (int)strtol(p, &end, 10);
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    *out = arr;
    return n;
}

int main(int argc, char **argv) {
    const char *weights = NULL, *mode = "mdlm";
    const char *tokens_s = NULL, *clean_s = NULL, *prompt_s = NULL, *suffix_s = NULL;
    int seq_len = 64, steps = 32, block_size = 16, num_blocks = 4, top_k = 50;
    float temperature = 0.8f;
    uint64_t seed = 42;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) tokens_s = argv[++i];
        else if (strcmp(argv[i], "--clean-tokens") == 0 && i + 1 < argc) clean_s = argv[++i];
        else if (strcmp(argv[i], "--prompt-ids") == 0 && i + 1 < argc) prompt_s = argv[++i];
        else if (strcmp(argv[i], "--suffix-ids") == 0 && i + 1 < argc) suffix_s = argv[++i];
        else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) seq_len = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--block-size") == 0 && i + 1 < argc) block_size = atoi(argv[++i]);
        else if (strcmp(argv[i], "--num-blocks") == 0 && i + 1 < argc) num_blocks = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temperature") == 0 && i + 1 < argc) temperature = strtof(argv[++i], NULL);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
    }
    if (!weights) {
        fprintf(stderr, "usage: %s --weights <model.bin> [--mode mdlm|block|forward] ...\n", argv[0]);
        return 1;
    }

    Model m;
    load_model(&m, weights);

    if (strcmp(mode, "forward") == 0) {
        int *toks = NULL, *clean = NULL;
        int L = parse_csv_ints(tokens_s, &toks);
        int Lc = parse_csv_ints(clean_s, &clean);
        if (L <= 0) die("--tokens required for forward mode");
        if (Lc > 0 && Lc != L) die("--clean-tokens length must match --tokens");
        float *logits = (float *)xmalloc((size_t)L * m.cfg.vocab_size * sizeof(float));
        forward(&m, toks, L, Lc > 0 ? clean : NULL, block_size, NULL, logits);
        printf("{\"argmax\":[");
        for (int i = 0; i < L; i++) {
            const float *row = logits + (size_t)i * m.cfg.vocab_size;
            int best = 0;
            for (int v = 1; v < m.cfg.real_vocab_size; v++) if (row[v] > row[best]) best = v;
            printf("%s%d", i ? "," : "", best);
        }
        printf("],\"logits\":[");
        size_t total = (size_t)L * m.cfg.vocab_size;
        for (size_t i = 0; i < total; i++) printf("%s%.9g", i ? "," : "", logits[i]);
        printf("]}\n");
        free(logits); free(toks); free(clean);
    } else if (strcmp(mode, "block") == 0) {
        int *prompt = NULL;
        int np = parse_csv_ints(prompt_s, &prompt);
        int total = num_blocks * block_size;
        int *out = (int *)xmalloc((size_t)total * sizeof(int));
        generate_block(&m, out, num_blocks, block_size, steps, prompt, np, temperature, top_k, &seed);
        for (int i = 0; i < total; i++) printf("%s%d", i ? " " : "", out[i]);
        printf("\n");
        free(out); free(prompt);
    } else {
        int *prompt = NULL, *suffix = NULL;
        int np = parse_csv_ints(prompt_s, &prompt);
        int ns = parse_csv_ints(suffix_s, &suffix);
        int *out = (int *)xmalloc((size_t)seq_len * sizeof(int));
        generate_mdlm(&m, out, seq_len, steps, prompt, np, suffix, ns, temperature, top_k, &seed);
        for (int i = 0; i < seq_len; i++) printf("%s%d", i ? " " : "", out[i]);
        printf("\n");
        free(out); free(prompt); free(suffix);
    }

    free_model(&m);
    return 0;
}
