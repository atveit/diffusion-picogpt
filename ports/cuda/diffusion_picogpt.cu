// diffusion-picogpt: Zero-dependency single-file CUDA C++ port for Diffusion-NanoGPT.
// Supports fp32 and per-row int8 DPIC v1 .bin weights, MDLM bidirectional diffusion,
// BD3-LM Block Diffusion, and confidence-based parallel unmasking.
//
// Build: nvcc -O3 diffusion_picogpt.cu -o diffusion_picogpt
// Run:   ./diffusion_picogpt --weights ../test_tiny_fp32.bin --verify ../test_reference.json

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#define RMS_EPS 1.1920929e-7f
#define EVAL_EPS 1e-3f

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                    cudaGetErrorString(err__));                                        \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// --- CUDA Kernels ---

__global__ void embed_gather_kernel(const float *embed, const int *ids, float *out, int T, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    out[idx] = embed[(size_t)ids[t] * D + d];
}

__global__ void rms_norm_kernel(const float *x, const float *gains, float *out, int rows, int dim) {
    __shared__ float sdata[256];
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    size_t base = (size_t)r * dim;

    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[base + i];
        ss += v * v;
    }
    sdata[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(sdata[0] / (float)dim + RMS_EPS);
    for (int i = tid; i < dim; i += blockDim.x) {
        float y = x[base + i] * inv;
        out[base + i] = gains ? (y * gains[i]) : y;
    }
}

__global__ void matmul_t_kernel(const float *a, const float *w, float *out, int m, int k, int n) {
    // Computes Out[m, n] = A[m, k] @ W[n, k]^T
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m || col >= n) return;
    const float *a_row = a + (size_t)row * k;
    const float *w_row = w + (size_t)col * k;
    float sum = 0.0f;
    for (int p = 0; p < k; p++) sum += a_row[p] * w_row[p];
    out[(size_t)row * n + col] = sum;
}

__global__ void split_qkv_ve_kernel(
    const float *qkv, const float *ve, float ve_lamb, bool use_ve,
    float *q, float *k, float *v, int T, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    size_t src = (size_t)t * 3 * D;
    q[idx] = qkv[src + d];
    k[idx] = qkv[src + D + d];
    float vv = qkv[src + 2 * D + d];
    v[idx] = use_ve ? ((1.0f - ve_lamb) * vv + ve_lamb * ve[idx]) : vv;
}

__global__ void rope_kernel(float *x, const int *positions, int T, int H, int hd) {
    int half_d = hd >> 1;
    int half_rot = hd >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * H * half_rot;
    if (idx >= total) return;

    int i = (int)(idx % half_rot);
    size_t th = idx / half_rot;
    int h = (int)(th % H);
    int ti = (int)(th / H);

    float t_frac = (half_rot > 1) ? ((float)i / (float)(half_rot - 1)) : 0.0f;
    float freq = powf(1.0f / 1024.0f, t_frac);
    float theta = (float)positions[ti] * freq;
    float s, c;
    sincosf(theta, &s, &c);

    size_t base = ((size_t)ti * H + h) * hd;
    float x1 = x[base + i];
    float x2 = x[base + half_d + i];
    x[base + i] = x1 * c + x2 * s;
    x[base + half_d + i] = -x1 * s + x2 * c;
}

__global__ void bd3_attention_kernel(
    const float *q, const float *k, const float *v, float *out,
    int T, int L, int H, int hd, float scale, bool is_block, int block_size
) {
    // One block per (head, query_pos) with online softmax (O(1) memory, supports any T and hd <= 1024).
    __shared__ float sdata[256];
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;

    bool q_clean = is_block && (qi >= L);
    int bq = is_block ? ((q_clean ? qi - L : qi) / block_size) : 0;
    size_t q_base = ((size_t)qi * H + h) * hd;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < 4; c++) {
        int d = tid + c * 256;
        if (d < hd) q_reg[c] = q[q_base + d];
    }

    float m = -FLT_MAX;
    float l = 0.0f;

    for (int ki = 0; ki < T; ki++) {
        bool allowed = true;
        if (is_block) {
            bool k_clean = (ki >= L);
            int bk = (k_clean ? ki - L : ki) / block_size;
            allowed = q_clean ? (k_clean && bk <= bq) : (k_clean ? (bk < bq) : (bk == bq));
        }
        if (!allowed) continue;

        size_t kv_base = ((size_t)ki * H + h) * hd;
        float partial = 0.0f;
        for (int c = 0; c < 4; c++) {
            int d = tid + c * 256;
            if (d < hd) partial += q_reg[c] * k[kv_base + d];
        }
        sdata[tid] = partial;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) sdata[tid] += sdata[tid + s];
            __syncthreads();
        }

        float score = sdata[0] * scale;
        __syncthreads();
        float m_new = fmaxf(m, score);
        float alpha = (l == 0.0f) ? 0.0f : expf(m - m_new);
        float beta = expf(score - m_new);
        l = l * alpha + beta;
        for (int c = 0; c < 4; c++) {
            int d = tid + c * 256;
            if (d < hd) acc[c] = acc[c] * alpha + beta * v[kv_base + d];
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int c = 0; c < 4; c++) {
        int d = tid + c * 256;
        if (d < hd) out[q_base + d] = acc[c] * inv_l;
    }
}

__global__ void relu_sq_kernel(float *x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r = x[i] > 0.0f ? x[i] : 0.0f;
    x[i] = r * r;
}

__global__ void add_scaled_kernel(float *y, const float *x, float alpha, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] += alpha * x[i];
}

__global__ void softcap_kernel(float *x, float cap, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = (cap * v) / sqrtf(v * v + cap * cap);
}

__global__ void time_sincos_kernel(const float *t_vec, float *out, int T, int in_dim) {
    int half = in_dim >> 1;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * half) return;
    int ti = (int)(idx / half);
    int i = (int)(idx % half);
    float denom = (half > 1) ? (float)(half - 1) : 1.0f;
    float freq = expf(-logf(10000.0f) * (float)i / denom);
    float arg = t_vec[ti] * freq;
    float s, c;
    sincosf(arg, &s, &c);
    out[(size_t)ti * in_dim + i] = s;
    out[(size_t)ti * in_dim + half + i] = c;
}

__global__ void silu_bias_kernel(float *h, const float *b, int T, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * dim) return;
    float v = h[idx] + b[idx % dim];
    h[idx] = v / (1.0f + expf(-v));
}

__global__ void add_bias_kernel(float *h, const float *b, int T, int dim) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)T * dim) return;
    h[idx] += b[idx % dim];
}

// --- Host Structures & Minimal JSON Helpers ---

struct ModelConfig {
    int vocab_size = 50304, real_vocab_size = 50257, mask_id = 50257;
    int num_layers = 12, model_dim = 768, num_heads = 6, head_dim = 128;
    float logit_softcap = 15.0f, attn_scale = 0.0f;
    bool has_attn_scale = false, use_unet_skips = true, use_value_embeds = true, use_time_cond = false;
};

struct GpuTensor {
    std::vector<int> shape;
    float *d_data = nullptr;
    std::vector<float> h_small; // host mirror for tiny scalars/vectors (ve_lamb, skip_weights)
};

struct Model {
    ModelConfig cfg;
    std::unordered_map<std::string, GpuTensor> tensors;

    ~Model() {
        for (auto &kv : tensors) {
            if (kv.second.d_data) cudaFree(kv.second.d_data);
        }
    }
};

static size_t align4(size_t n) { return (n + 3u) & ~(size_t)3u; }

static uint32_t read_u32(const uint8_t *buf, size_t &off, size_t len) {
    if (off + 4 > len) { fprintf(stderr, "Unexpected EOF reading u32\n"); exit(1); }
    uint32_t v;
    memcpy(&v, buf + off, 4);
    off += 4;
    return v;
}

static const char *json_find_val(const char *js, const char *key) {
    std::string pat = std::string("\"") + key + "\"";
    const char *p = strstr(js, pat.c_str());
    if (!p) return nullptr;
    p += pat.size();
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':')) p++;
    return p;
}

static int json_int(const char *js, const char *key, int def) {
    const char *p = json_find_val(js, key);
    return (p && (*p == '-' || isdigit((unsigned char)*p))) ? (int)strtol(p, nullptr, 10) : def;
}

static float json_float(const char *js, const char *key, float def, bool *found = nullptr) {
    const char *p = json_find_val(js, key);
    if (!p || strncmp(p, "null", 4) == 0) {
        if (found) *found = false;
        return def;
    }
    if (found) *found = true;
    return strtof(p, nullptr);
}

static bool json_bool(const char *js, const char *key, bool def) {
    const char *p = json_find_val(js, key);
    if (!p) return def;
    if (strncmp(p, "true", 4) == 0) return true;
    if (strncmp(p, "false", 5) == 0) return false;
    return def;
}

static std::vector<int> json_int_vec(const char *js, const char *key) {
    std::vector<int> out;
    const char *p = json_find_val(js, key);
    if (!p || *p != '[') return out;
    p++;
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r')) p++;
        if (!*p || *p == ']') break;
        char *end = nullptr;
        out.push_back((int)strtol(p, &end, 10));
        p = end;
    }
    return out;
}

static std::vector<float> json_float_vec(const char *js, const char *key) {
    std::vector<float> out;
    const char *p = json_find_val(js, key);
    if (!p || *p != '[') return out;
    p++;
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r')) p++;
        if (!*p || *p == ']') break;
        char *end = nullptr;
        out.push_back(strtof(p, &end));
        p = end;
    }
    return out;
}

static std::vector<uint8_t> read_file_bytes(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open file: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)sz);
    if (sz > 0 && fread(buf.data(), 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read file: %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

// --- DPIC Loader (uploads fp32 / dequantized int8 tensors directly to GPU) ---

static void load_dpic(const char *path, Model &model) {
    std::vector<uint8_t> buf = read_file_bytes(path);
    size_t len = buf.size(), off = 0;
    if (len < 16 || memcmp(buf.data(), "DPIC", 4) != 0) {
        fprintf(stderr, "Invalid DPIC magic\n");
        exit(1);
    }
    off += 4;
    uint32_t version = read_u32(buf.data(), off, len);
    if (version != 1) { fprintf(stderr, "Unsupported DPIC version %u\n", version); exit(1); }
    (void)read_u32(buf.data(), off, len); // quant_mode
    uint32_t cfg_len = read_u32(buf.data(), off, len);
    std::string cfg_json((const char *)buf.data() + off, cfg_len);
    off = align4(off + cfg_len);

    model.cfg.vocab_size = json_int(cfg_json.c_str(), "vocab_size", 50304);
    model.cfg.real_vocab_size = json_int(cfg_json.c_str(), "real_vocab_size", 50257);
    model.cfg.mask_id = json_int(cfg_json.c_str(), "mask_id", 50257);
    model.cfg.num_layers = json_int(cfg_json.c_str(), "num_layers", 12);
    model.cfg.model_dim = json_int(cfg_json.c_str(), "model_dim", 768);
    model.cfg.num_heads = json_int(cfg_json.c_str(), "num_heads", 6);
    model.cfg.head_dim = json_int(cfg_json.c_str(), "head_dim", 128);
    model.cfg.logit_softcap = json_float(cfg_json.c_str(), "logit_softcap", 15.0f);
    model.cfg.use_unet_skips = json_bool(cfg_json.c_str(), "use_unet_skips", true);
    model.cfg.use_value_embeds = json_bool(cfg_json.c_str(), "use_value_embeds", true);
    model.cfg.use_time_cond = json_bool(cfg_json.c_str(), "use_time_cond", false);
    model.cfg.attn_scale = json_float(cfg_json.c_str(), "attn_scale", 0.0f, &model.cfg.has_attn_scale);

    uint32_t n_tensors = read_u32(buf.data(), off, len);
    for (uint32_t t = 0; t < n_tensors; t++) {
        uint32_t name_len = read_u32(buf.data(), off, len);
        std::string name((const char *)buf.data() + off, name_len);
        off = align4(off + name_len);

        uint32_t ndim = read_u32(buf.data(), off, len);
        GpuTensor gt;
        size_t numel = 1;
        for (uint32_t d = 0; d < ndim; d++) {
            uint32_t dim = read_u32(buf.data(), off, len);
            gt.shape.push_back((int)dim);
            numel *= dim;
        }
        uint32_t dtype = read_u32(buf.data(), off, len);
        std::vector<float> host_data(numel);

        if (dtype == 0) {
            memcpy(host_data.data(), buf.data() + off, numel * sizeof(float));
            off += numel * sizeof(float);
        } else if (dtype == 1) {
            int rows = gt.shape[0], cols = gt.shape[1];
            const float *scales = (const float *)(buf.data() + off);
            off += (size_t)rows * sizeof(float);
            const int8_t *qdata = (const int8_t *)(buf.data() + off);
            off = align4(off + (size_t)rows * cols);
            for (int r = 0; r < rows; r++) {
                float s = scales[r];
                size_t base = (size_t)r * cols;
                for (int c = 0; c < cols; c++) host_data[base + c] = (float)qdata[base + c] * s;
            }
        } else {
            fprintf(stderr, "Unsupported dtype %u for %s\n", dtype, name.c_str());
            exit(1);
        }

        if (numel <= 64) gt.h_small = host_data;
        CUDA_CHECK(cudaMalloc(&gt.d_data, numel * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(gt.d_data, host_data.data(), numel * sizeof(float), cudaMemcpyHostToDevice));
        model.tensors[name] = std::move(gt);
    }
}

static const GpuTensor &get_tensor(const Model &model, const std::string &name) {
    auto it = model.tensors.find(name);
    if (it == model.tensors.end()) {
        fprintf(stderr, "Missing tensor: %s\n", name.c_str());
        exit(1);
    }
    return it->second;
}

static void launch_matmul_t(const float *a, const float *w, float *out, int m, int k, int n) {
    dim3 block(16, 16);
    dim3 grid((n + 15) / 16, (m + 15) / 16);
    matmul_t_kernel<<<grid, block>>>(a, w, out, m, k, n);
}

// --- GPU Forward Pass (MDLM & BD3-LM Block Diffusion) ---

static std::vector<float> forward_gpu(
    const Model &model,
    const std::vector<int> &token_ids,
    const std::vector<int> *x_clean = nullptr,
    int block_size = 0,
    const std::vector<float> *t_cond = nullptr
) {
    const auto &cfg = model.cfg;
    int L = (int)token_ids.size();
    bool is_block = (x_clean != nullptr);
    int T = is_block ? 2 * L : L;
    int D = cfg.model_dim, H = cfg.num_heads, hd = cfg.head_dim, n_layers = cfg.num_layers;
    float scale = cfg.has_attn_scale ? cfg.attn_scale : (hd == 128 ? 0.12f : 1.0f / sqrtf((float)hd));

    std::vector<int> h_ids(T), h_pos(T);
    for (int i = 0; i < L; i++) { h_ids[i] = token_ids[i]; h_pos[i] = i; }
    if (is_block) {
        for (int i = 0; i < L; i++) { h_ids[L + i] = (*x_clean)[i]; h_pos[L + i] = i; }
    }

    int *d_ids = nullptr, *d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, T * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_pos, T * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), T * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), T * sizeof(int), cudaMemcpyHostToDevice));

    int mlp_dim = get_tensor(model, "blocks.0.mlp.fc.weight").shape[0];
    int V = get_tensor(model, "lm_head.weight").shape[0];
    size_t td = (size_t)T * D;

    float *d_x = nullptr, *d_tmp = nullptr, *d_qkv = nullptr;
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_qn = nullptr, *d_kn = nullptr;
    float *d_attn = nullptr, *d_mlp = nullptr, *d_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv, td * 3 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_attn, td * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mlp, (size_t)T * mlp_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)L * V * sizeof(float)));

    int grid_td = (int)((td + 255) / 256);
    embed_gather_kernel<<<grid_td, 256>>>(get_tensor(model, "embed.weight").d_data, d_ids, d_tmp, T, D);
    rms_norm_kernel<<<T, 256>>>(d_tmp, get_tensor(model, "norm_in.gains").d_data, d_x, T, D);

    // Optional continuous-time conditioning
    if (cfg.use_time_cond && t_cond && !t_cond->empty() && model.tensors.count("time_embed.fc1.weight")) {
        std::vector<float> h_tvec(T, 0.0f);
        for (int i = 0; i < L; i++) {
            int idx = is_block ? (i / block_size) : i;
            if (idx >= (int)t_cond->size()) idx = (int)t_cond->size() - 1;
            h_tvec[i] = (*t_cond)[idx];
        }
        const auto &w1 = get_tensor(model, "time_embed.fc1.weight");
        const auto &b1 = get_tensor(model, "time_embed.fc1.bias");
        const auto &w2 = get_tensor(model, "time_embed.fc2.weight");
        const auto &b2 = get_tensor(model, "time_embed.fc2.bias");
        int in_d = w1.shape[1], hid_d = w1.shape[0], out_d = w2.shape[0];
        float *d_tv = nullptr, *d_sc = nullptr, *d_th = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tv, T * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)T * in_d * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_th, (size_t)T * hid_d * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tv, h_tvec.data(), T * sizeof(float), cudaMemcpyHostToDevice));
        time_sincos_kernel<<<(unsigned int)(((size_t)T * (in_d / 2) + 255) / 256), 256>>>(d_tv, d_sc, T, in_d);
        launch_matmul_t(d_sc, w1.d_data, d_th, T, in_d, hid_d);
        silu_bias_kernel<<<(unsigned int)(((size_t)T * hid_d + 255) / 256), 256>>>(d_th, b1.d_data, T, hid_d);
        launch_matmul_t(d_th, w2.d_data, d_tmp, T, hid_d, out_d);
        add_bias_kernel<<<(unsigned int)(((size_t)T * out_d + 255) / 256), 256>>>(d_tmp, b2.d_data, T, out_d);
        add_scaled_kernel<<<grid_td, 256>>>(d_x, d_tmp, 1.0f, td);
        cudaFree(d_tv); cudaFree(d_sc); cudaFree(d_th);
    }

    int n_ve = (cfg.use_value_embeds && n_layers >= 2) ? std::min(3, n_layers / 2) : 0;
    std::vector<float *> d_ves(n_ve, nullptr);
    for (int k = 0; k < n_ve; k++) {
        CUDA_CHECK(cudaMalloc(&d_ves[k], td * sizeof(float)));
        embed_gather_kernel<<<grid_td, 256>>>(
            get_tensor(model, "value_embeds." + std::to_string(k) + ".weight").d_data,
            d_ids, d_ves[k], T, D);
    }

    int n_skips = (cfg.use_unet_skips && n_layers >= 2) ? (n_layers / 2) : 0;
    int dec_start = n_layers - n_skips;
    std::vector<float *> d_skips;
    int half_rot = hd >> 2;
    int grid_rope = (int)(((size_t)T * H * half_rot + 255) / 256);

    for (int layer = 0; layer < n_layers; layer++) {
        if (n_skips > 0 && layer >= dec_start) {
            float sw = get_tensor(model, "skip_weights").h_small[layer - dec_start];
            float *saved = d_skips.back();
            d_skips.pop_back();
            add_scaled_kernel<<<grid_td, 256>>>(d_x, saved, sw, td);
            cudaFree(saved);
        }

        std::string p = "blocks." + std::to_string(layer);
        rms_norm_kernel<<<T, 256>>>(d_x, get_tensor(model, p + ".norm1.gains").d_data, d_tmp, T, D);
        launch_matmul_t(d_tmp, get_tensor(model, p + ".attn.qkv.weight").d_data, d_qkv, T, D, 3 * D);

        int ve_idx = (layer < n_ve) ? layer : ((layer >= n_layers - n_ve) ? (n_layers - 1 - layer) : -1);
        auto ve_it = model.tensors.find(p + ".attn.ve_lamb");
        bool use_ve = (ve_idx >= 0 && ve_it != model.tensors.end());
        float ve_lamb = use_ve ? ve_it->second.h_small[0] : 0.0f;
        split_qkv_ve_kernel<<<grid_td, 256>>>(
            d_qkv, use_ve ? d_ves[ve_idx] : nullptr, ve_lamb, use_ve, d_q, d_k, d_v, T, D);

        rms_norm_kernel<<<T * H, 256>>>(d_q, nullptr, d_qn, T * H, hd);
        rms_norm_kernel<<<T * H, 256>>>(d_k, nullptr, d_kn, T * H, hd);
        if (half_rot > 0) {
            rope_kernel<<<grid_rope, 256>>>(d_qn, d_pos, T, H, hd);
            rope_kernel<<<grid_rope, 256>>>(d_kn, d_pos, T, H, hd);
        }

        dim3 attn_grid(T, H);
        bd3_attention_kernel<<<attn_grid, 256>>>(d_qn, d_kn, d_v, d_attn, T, L, H, hd, scale, is_block, block_size);
        launch_matmul_t(d_attn, get_tensor(model, p + ".attn.proj.weight").d_data, d_tmp, T, D, D);
        add_scaled_kernel<<<grid_td, 256>>>(d_x, d_tmp, 1.0f, td);

        rms_norm_kernel<<<T, 256>>>(d_x, get_tensor(model, p + ".norm2.gains").d_data, d_tmp, T, D);
        const auto &fc_t = get_tensor(model, p + ".mlp.fc.weight");
        int cur_mlp = fc_t.shape[0];
        launch_matmul_t(d_tmp, fc_t.d_data, d_mlp, T, D, cur_mlp);
        relu_sq_kernel<<<(unsigned int)(((size_t)T * cur_mlp + 255) / 256), 256>>>(d_mlp, (size_t)T * cur_mlp);
        launch_matmul_t(d_mlp, get_tensor(model, p + ".mlp.proj.weight").d_data, d_tmp, T, cur_mlp, D);
        add_scaled_kernel<<<grid_td, 256>>>(d_x, d_tmp, 1.0f, td);

        if (n_skips > 0 && layer < n_skips) {
            float *saved = nullptr;
            CUDA_CHECK(cudaMalloc(&saved, td * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(saved, d_x, td * sizeof(float), cudaMemcpyDeviceToDevice));
            d_skips.push_back(saved);
        }
    }

    rms_norm_kernel<<<T, 256>>>(d_x, get_tensor(model, "norm_out.gains").d_data, d_tmp, T, D);
    launch_matmul_t(d_tmp, get_tensor(model, "lm_head.weight").d_data, d_logits, L, D, V);
    if (cfg.logit_softcap > 0.0f) {
        size_t lv = (size_t)L * V;
        softcap_kernel<<<(unsigned int)((lv + 255) / 256), 256>>>(d_logits, cfg.logit_softcap, lv);
    }

    std::vector<float> h_logits((size_t)L * V);
    CUDA_CHECK(cudaMemcpy(h_logits.data(), d_logits, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (float *p : d_ves) cudaFree(p);
    for (float *p : d_skips) cudaFree(p);
    cudaFree(d_ids); cudaFree(d_pos); cudaFree(d_x); cudaFree(d_tmp);
    cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_k); cudaFree(d_v);
    cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_attn); cudaFree(d_mlp); cudaFree(d_logits);
    return h_logits;
}

// --- Confidence-based Parallel Unmasking Generation ---

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 42ULL) {}
    float next_f32() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return (float)(state & 0xFFFFFFULL) / 16777216.0f;
    }
};

static void sample_row(const float *logits, int real_vocab, float temp, int top_k, Rng &rng, int &tok, float &conf) {
    if (temp <= 0.0f) {
        float max_v = -FLT_MAX;
        int best = 0;
        for (int i = 0; i < real_vocab; i++) {
            if (logits[i] > max_v) { max_v = logits[i]; best = i; }
        }
        float sum_e = 0.0f;
        for (int i = 0; i < real_vocab; i++) sum_e += expf(logits[i] - max_v);
        tok = best;
        conf = 1.0f / sum_e;
        return;
    }
    std::vector<float> scaled(real_vocab);
    for (int i = 0; i < real_vocab; i++) scaled[i] = logits[i] / temp;
    if (top_k > 0 && top_k < real_vocab) {
        std::vector<float> tmp = scaled;
        std::nth_element(tmp.begin(), tmp.begin() + (real_vocab - top_k), tmp.end());
        float cutoff = tmp[real_vocab - top_k];
        for (int i = 0; i < real_vocab; i++) if (scaled[i] < cutoff) scaled[i] = -FLT_MAX;
    }
    float max_v = -FLT_MAX;
    for (int i = 0; i < real_vocab; i++) if (scaled[i] > max_v) max_v = scaled[i];
    std::vector<float> probs(real_vocab);
    float sum_e = 0.0f;
    for (int i = 0; i < real_vocab; i++) {
        float e = (scaled[i] <= -FLT_MAX * 0.5f) ? 0.0f : expf(scaled[i] - max_v);
        probs[i] = e;
        sum_e += e;
    }
    float r = rng.next_f32(), cdf = 0.0f;
    for (int i = 0; i < real_vocab; i++) {
        float p = probs[i] / sum_e;
        cdf += p;
        if (r <= cdf || i == real_vocab - 1) { tok = i; conf = p; return; }
    }
}

static void unmask_step(
    std::vector<int> &x, int offset, const std::vector<float> &logits, int row_start, int V,
    const std::vector<int> &masked, int steps_left, float temp, int top_k, int real_vocab, Rng &rng
) {
    struct Cand { int pos, tok; float conf; };
    std::vector<Cand> cands(masked.size());
    for (size_t i = 0; i < masked.size(); i++) {
        int pos = masked[i];
        cands[i].pos = pos;
        sample_row(logits.data() + (size_t)(row_start + pos) * V, real_vocab, temp, top_k, rng, cands[i].tok, cands[i].conf);
    }
    int m = (int)masked.size();
    int k = (steps_left == 1) ? m : std::min(m, std::max(1, (m + steps_left - 1) / steps_left));
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.conf > b.conf; });
    for (int i = 0; i < k; i++) x[offset + cands[i].pos] = cands[i].tok;
}

static std::vector<int> generate_mdlm(
    const Model &model, int seq_len, int steps, const std::vector<int> &prompt_ids,
    float temp, int top_k, uint64_t seed
) {
    int mask_id = model.cfg.mask_id, real_vocab = model.cfg.real_vocab_size, V = model.cfg.vocab_size;
    Rng rng(seed);
    std::vector<int> x(seq_len, mask_id);
    for (size_t i = 0; i < std::min(prompt_ids.size(), (size_t)seq_len); i++) x[i] = prompt_ids[i];
    for (int step = 0; step < steps; step++) {
        std::vector<int> masked;
        for (int i = 0; i < seq_len; i++) if (x[i] == mask_id) masked.push_back(i);
        if (masked.empty()) break;
        float t_val = std::min(1.0f, std::max(EVAL_EPS, (float)masked.size() / (float)seq_len));
        std::vector<float> t_cond(1, t_val);
        auto logits = forward_gpu(model, x, nullptr, 0, &t_cond);
        unmask_step(x, 0, logits, 0, V, masked, steps - step, temp, top_k, real_vocab, rng);
    }
    return x;
}

static std::vector<int> generate_block(
    const Model &model, int num_blocks, int block_size, int steps_per_block,
    const std::vector<int> &prompt_ids, float temp, int top_k, uint64_t seed
) {
    int mask_id = model.cfg.mask_id, real_vocab = model.cfg.real_vocab_size, V = model.cfg.vocab_size;
    Rng rng(seed);
    int total_len = num_blocks * block_size;
    std::vector<int> x_clean(total_len, 0), x_noisy(total_len, mask_id);
    int start_blk = 0;
    if (!prompt_ids.empty()) {
        int p_len = std::min((int)prompt_ids.size(), total_len);
        int full = (p_len / block_size) * block_size;
        for (int i = 0; i < full; i++) x_clean[i] = prompt_ids[i];
        for (int i = 0; i < p_len; i++) x_noisy[i] = prompt_ids[i];
        start_blk = full / block_size;
    }
    for (int blk = start_blk; blk < num_blocks; blk++) {
        int b0 = blk * block_size, b1 = (blk + 1) * block_size;
        for (int step = 0; step < steps_per_block; step++) {
            std::vector<int> masked;
            for (int i = 0; i < block_size; i++) if (x_noisy[b0 + i] == mask_id) masked.push_back(i);
            if (masked.empty()) break;
            std::vector<float> t_blocks(blk + 1, EVAL_EPS);
            t_blocks[blk] = std::min(1.0f, std::max(EVAL_EPS, (float)masked.size() / (float)block_size));
            std::vector<int> xn_sub(x_noisy.begin(), x_noisy.begin() + b1);
            std::vector<int> xc_sub(x_clean.begin(), x_clean.begin() + b1);
            auto logits = forward_gpu(model, xn_sub, &xc_sub, block_size, &t_blocks);
            unmask_step(x_noisy, b0, logits, b0, V, masked, steps_per_block - step, temp, top_k, real_vocab, rng);
        }
        for (int i = b0; i < b1; i++) x_clean[i] = x_noisy[i];
    }
    return x_clean;
}

// --- Verification & CLI ---

static int verify(const Model &model, const char *ref_path) {
    auto bytes = read_file_bytes(ref_path);
    std::string ref_json((const char *)bytes.data(), bytes.size());
    int block_size = json_int(ref_json.c_str(), "block_size", 4);
    auto x_noisy = json_int_vec(ref_json.c_str(), "x_noisy");
    auto x_clean = json_int_vec(ref_json.c_str(), "x_clean");
    auto mdlm_argmax = json_int_vec(ref_json.c_str(), "mdlm_argmax");
    auto mdlm_ref = json_float_vec(ref_json.c_str(), "mdlm_logits_flat");
    auto blk_argmax = json_int_vec(ref_json.c_str(), "block_argmax");
    auto blk_ref = json_float_vec(ref_json.c_str(), "block_logits_flat");

    int V = model.cfg.vocab_size;
    auto check = [&](const char *label, const std::vector<float> &logits,
                     const std::vector<float> &ref_flat, const std::vector<int> &ref_arg) -> bool {
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref_flat.size(); i++) {
            float d = fabsf(logits[i] - ref_flat[i]);
            if (d > max_diff) max_diff = d;
        }
        int matches = 0;
        for (size_t t = 0; t < ref_arg.size(); t++) {
            int best = 0;
            for (int v = 1; v < V; v++) if (logits[t * V + v] > logits[t * V + best]) best = v;
            if (best == ref_arg[t]) matches++;
        }
        printf("%s: max_abs_diff=%.6e argmax=%d/%zu\n", label, max_diff, matches, ref_arg.size());
        return matches == (int)ref_arg.size();
    };

    bool ok1 = check("MDLM ", forward_gpu(model, x_noisy), mdlm_ref, mdlm_argmax);
    bool ok2 = check("Block", forward_gpu(model, x_noisy, &x_clean, block_size), blk_ref, blk_argmax);
    return (ok1 && ok2) ? 0 : 1;
}

int main(int argc, char **argv) {
    auto get_arg = [&](const char *flag, const char *def = "") -> std::string {
        for (int i = 1; i + 1 < argc; i++) {
            if (strcmp(argv[i], flag) == 0) return argv[i + 1];
        }
        return def;
    };

    std::string weights_path = get_arg("--weights");
    if (weights_path.empty()) {
        fprintf(stderr, "Usage: %s --weights <model.bin> [--verify <ref.json> | --mode mdlm|block]\n", argv[0]);
        return 1;
    }

    Model model;
    load_dpic(weights_path.c_str(), model);

    std::string verify_path = get_arg("--verify");
    if (!verify_path.empty()) return verify(model, verify_path.c_str());

    std::string mode = get_arg("--mode", "mdlm");
    std::string prompt_str = get_arg("--prompt-ids");
    std::vector<int> prompt_ids;
    if (!prompt_str.empty()) {
        const char *p = prompt_str.c_str();
        while (*p) {
            while (*p == ',' || *p == ' ') p++;
            if (!*p) break;
            char *end = nullptr;
            prompt_ids.push_back((int)strtol(p, &end, 10));
            p = end;
        }
    }
    float temp = strtof(get_arg("--temperature", "0.8").c_str(), nullptr);
    int top_k = atoi(get_arg("--top-k", "50").c_str());
    uint64_t seed = (uint64_t)strtoull(get_arg("--seed", "42").c_str(), nullptr, 10);

    std::vector<int> out = (mode == "block")
        ? generate_block(model, atoi(get_arg("--num-blocks", "4").c_str()),
                         atoi(get_arg("--block-size", "16").c_str()),
                         atoi(get_arg("--steps", "8").c_str()), prompt_ids, temp, top_k, seed)
        : generate_mdlm(model, atoi(get_arg("--seq-len", "32").c_str()),
                        atoi(get_arg("--steps", "16").c_str()), prompt_ids, temp, top_k, seed);

    printf("Generated token IDs:");
    for (int id : out) printf(" %d", id);
    printf("\n");
    return 0;
}
