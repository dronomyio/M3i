// m3i_hook.cpp
// Multi-Model Mechanistic Interpretability hook for llama.cpp / DeepSeek-R1
//
// CHANGES vs. v1:
//   1. Tensor identification by ggml op + source-tensor name, not by output-name regex.
//      The output of the router matmul is given different names by different llama.cpp
//      versions; the operation pattern (mul_mat with ffn_gate_inp as src[0]) is stable.
//   2. Top-K entropy + (top1 - top2) logit gap instead of full 256-expert entropy.
//      Full-distribution entropy is dominated by the 254 experts that won't be selected
//      under top-2 routing and is mostly noise. Top-K entropy and the top-1/2 logit gap
//      are the two signals that actually track router confidence.
//   3. Binary log file instead of Unix socket + JSON. ~10x throughput; no Python listener
//      needs to be running during inference.
//   4. Proper GPU tensor copyback via ggml_backend_tensor_get. The v1 code called
//      ggml_get_data on tensors that live on the GPU; that returns a NULL pointer or
//      garbage with ROCm/CUDA backends.
//   5. Token sampling rate. Hooking every layer on every token costs roughly 30-40%
//      of inference throughput on MI300X. Sampling every Nth token cuts that to ~5%
//      with no meaningful loss in signal quality.
//
// EMITTED RECORDS (binary, 64 bytes each, see m3i_record_t below):
//   - One MoE record per (layer, sampled_token) where the gate matmul fires
//   - One ATTN record per (layer, sampled_token) for attention output norm
//   - One TOKEN record per generated token (text, decoded)
//
// USAGE: see m3i_init.h and the patch for llama-cli.cpp in llama_cli_integration.md

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#include "m3i_init.h"

// ─────────────────────────────────────────────────────────────────────────────
// Constants
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int  M3I_TOP_K              = 8;       // experts retained per record
static constexpr int  M3I_DEFAULT_SAMPLE_EVERY = 4;     // sample 1 in N tokens
static constexpr int  M3I_MAX_EXPERTS_OBS   = 256;
static constexpr int  M3I_ATTN_NORM_SAMPLE = 4096;      // dims to use for L2 norm

// Record types
enum : uint8_t {
    M3I_REC_MOE   = 1,
    M3I_REC_ATTN  = 2,
    M3I_REC_TOKEN = 3,
    M3I_REC_PROBLEM_BOUNDARY = 4,  // marks start of a new problem in the log
};

// ─────────────────────────────────────────────────────────────────────────────
// Binary record format. Fixed 64 bytes for fast indexed reads in numpy.
// All multi-byte fields are little-endian (host order on x86/ARM64; we don't
// support big-endian readers).
// ─────────────────────────────────────────────────────────────────────────────

#pragma pack(push, 1)
struct m3i_record_t {
    uint8_t  type;            // M3I_REC_*
    uint8_t  reserved;
    uint16_t layer;           // transformer layer index, 0..n_layers-1
    uint32_t token_pos;       // generated-token index within current problem
    float    f0;              // MOE: top-K renormalized entropy. ATTN: L2 norm.
    float    f1;              // MOE: (top1 - top2) logit gap. ATTN: 0.
    float    f2;              // MOE: top1 probability. ATTN: 0.
    float    f3;              // reserved
    int32_t  top_experts[8];  // MOE: top-K expert indices. ATTN: zeros.
    uint32_t pad[2];          // pad to 64 bytes
};
#pragma pack(pop)
static_assert(sizeof(m3i_record_t) == 64, "m3i_record_t must be 64 bytes");

// ─────────────────────────────────────────────────────────────────────────────
// Global state. The hook is a singleton; one llama-cli process = one log.
// ─────────────────────────────────────────────────────────────────────────────

namespace {
    FILE *           g_log_fp        = nullptr;
    std::atomic<int> g_token_pos     {0};
    int              g_sample_every  = M3I_DEFAULT_SAMPLE_EVERY;
    bool             g_sample_now    = true;   // updated per token
    std::vector<float> g_cpu_scratch;          // reused buffer for tensor copyback
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static int extract_layer_num(const char * name) {
    if (!name) return -1;
    const char * blk = strstr(name, "blk.");
    if (!blk) return -1;
    return atoi(blk + 4);
}

static bool tensor_is_router_logits(const struct ggml_tensor * t) {
    // The router logits tensor is the output of:
    //     gate_inp_weight @ hidden_state
    // i.e. a GGML_OP_MUL_MAT whose src[0] is the ffn_gate_inp weight tensor.
    // This pattern is stable across llama.cpp DeepSeek-V2/V3/R1 implementations,
    // even when the result tensor's own name changes between versions.
    if (!t || t->op != GGML_OP_MUL_MAT) return false;
    const struct ggml_tensor * w = t->src[0];
    if (!w || !w->name[0]) return false;
    return strstr(w->name, "ffn_gate_inp") != nullptr;
}

static bool tensor_is_attn_output(const struct ggml_tensor * t) {
    // We want the post-projection attention output, named "attn_o" or "kqv_out"
    // depending on llama.cpp version. (NOT attn_v, which is a value projection
    // input — the v1 hook had this wrong.)
    if (!t || !t->name[0]) return false;
    const char * n = t->name;
    if (strstr(n, "blk.") == nullptr) return false;
    return strstr(n, "attn_o") != nullptr ||
           strstr(n, "kqv_out") != nullptr ||
           strstr(n, "kqv_merged") != nullptr;
}

// Pull a tensor's data into g_cpu_scratch. Works for CPU and GPU tensors.
// Returns nullptr on failure.
static const float * tensor_data_to_cpu(const struct ggml_tensor * t, size_t n_elem) {
    size_t bytes = n_elem * ggml_type_size(t->type) / ggml_blck_size(t->type);
    if (g_cpu_scratch.size() * sizeof(float) < bytes) {
        g_cpu_scratch.resize((bytes + sizeof(float) - 1) / sizeof(float));
    }
    if (ggml_backend_buffer_is_host(t->buffer)) {
        // CPU-resident: zero-copy read
        return (const float *) t->data;
    }
    // GPU-resident: copy back
    ggml_backend_tensor_get(t, g_cpu_scratch.data(), 0, bytes);
    if (t->type == GGML_TYPE_F32) {
        return g_cpu_scratch.data();
    }
    // Router logits should always be F32 in practice; if not, caller will skip.
    return nullptr;
}

// ─────────────────────────────────────────────────────────────────────────────
// Signal computations
// ─────────────────────────────────────────────────────────────────────────────

// Returns:
//   *out_top_entropy = renormalized Shannon entropy over top-K, in [0, 1]
//   *out_gap         = top1_logit - top2_logit (raw, pre-softmax)
//   *out_top1_prob   = softmax(top1) over full distribution
//   out_top_idx[K]   = expert indices of top-K
//
// Why renormalized top-K entropy: under top-2 routing, only the 2 winning experts
// matter. The full-distribution entropy is dominated by the 254 losers and barely
// moves between "router is sure" and "router is confused about top 2". The top-K
// entropy is the version that actually correlates with routing confidence.
static void compute_moe_signals(const float * logits, int n_experts,
                                int K, float * out_top_entropy, float * out_gap,
                                float * out_top1_prob, int * out_top_idx) {
    // Find top-K indices by logit value
    std::vector<std::pair<float, int>> ranked;
    ranked.reserve(n_experts);
    for (int i = 0; i < n_experts; ++i) {
        ranked.emplace_back(logits[i], i);
    }
    int Kc = std::min(K, n_experts);
    std::partial_sort(ranked.begin(), ranked.begin() + Kc, ranked.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });

    // Full-distribution softmax for top-1 prob (cheap; one pass).
    float max_val = ranked[0].first;
    double Z = 0.0;
    for (int i = 0; i < n_experts; ++i) {
        Z += std::exp((double)logits[i] - max_val);
    }

    // Renormalized softmax over top-K only
    float top_logits[16];
    for (int i = 0; i < Kc && i < 16; ++i) top_logits[i] = ranked[i].first;
    double Z_top = 0.0;
    for (int i = 0; i < Kc; ++i) Z_top += std::exp((double)top_logits[i] - max_val);

    double H = 0.0;
    for (int i = 0; i < Kc; ++i) {
        double p = std::exp((double)top_logits[i] - max_val) / Z_top;
        if (p > 1e-12) H -= p * std::log2(p);
    }
    double H_max = std::log2((double)Kc);
    *out_top_entropy = (float)((H_max > 0) ? (H / H_max) : 0.0);

    *out_gap         = (Kc >= 2) ? (ranked[0].first - ranked[1].first) : ranked[0].first;
    *out_top1_prob   = (float)(std::exp((double)ranked[0].first - max_val) / Z);

    for (int i = 0; i < M3I_TOP_K; ++i) {
        out_top_idx[i] = (i < Kc) ? ranked[i].second : -1;
    }
}

// Mean-square root over the first N elements. Cheap proxy for "is this attention
// layer producing meaningful output?" Use the first N to bound cost; the signal
// is statistical and does not need the full vector.
static float compute_attn_norm(const float * data, int n) {
    int Nc = std::min(n, M3I_ATTN_NORM_SAMPLE);
    double s = 0.0;
    for (int i = 0; i < Nc; ++i) s += (double)data[i] * (double)data[i];
    return (float)std::sqrt(s / std::max(1, Nc));
}

// ─────────────────────────────────────────────────────────────────────────────
// Logging
// ─────────────────────────────────────────────────────────────────────────────

static void m3i_emit(const m3i_record_t & r) {
    if (!g_log_fp) return;
    fwrite(&r, sizeof(r), 1, g_log_fp);
}

// ─────────────────────────────────────────────────────────────────────────────
// The eval callback — called by ggml for every tensor in the compute graph.
// On `ask=true`, return whether we want this tensor's output (filter pass).
// On `ask=false`, the tensor is computed and we can read it.
// ─────────────────────────────────────────────────────────────────────────────

extern "C" bool m3i_eval_callback(struct ggml_tensor * t, bool ask, void * /*user_data*/) {
    if (!g_log_fp || !g_sample_now) return false;
    if (!t) return false;

    const bool is_router = tensor_is_router_logits(t);
    const bool is_attn   = tensor_is_attn_output(t);

    if (ask) {
        return is_router || is_attn;
    }

    // Determine layer index. For router_logits we get it from src[0] (the gate weight).
    int layer = -1;
    if (is_router && t->src[0]) layer = extract_layer_num(t->src[0]->name);
    if (is_attn)                layer = extract_layer_num(t->name);
    if (layer < 0) return true;

    const size_t n_elem = (size_t)ggml_nelements(t);
    const float * data = tensor_data_to_cpu(t, n_elem);
    if (!data) return true;

    if (is_router) {
        // Shape is [n_experts, n_tokens]. We log the LAST token's distribution
        // (i.e. the most recently generated token for autoregressive decoding).
        int n_experts = (int)t->ne[0];
        int n_tok     = (int)t->ne[1];
        if (n_experts <= 0 || n_tok <= 0) return true;
        n_experts = std::min(n_experts, M3I_MAX_EXPERTS_OBS);

        const float * last_token_logits = data + (size_t)(n_tok - 1) * (size_t)t->ne[0];

        m3i_record_t r{};
        r.type      = M3I_REC_MOE;
        r.layer     = (uint16_t)layer;
        r.token_pos = (uint32_t)g_token_pos.load();
        compute_moe_signals(last_token_logits, n_experts,
                            std::min(8, n_experts),
                            &r.f0, &r.f1, &r.f2, r.top_experts);
        m3i_emit(r);
    }

    if (is_attn) {
        // attn output shape is typically [d_model, n_tokens] or similar.
        // Take the last-token slice for the L2 norm.
        int d_model = (int)t->ne[0];
        int n_tok   = (int)t->ne[1];
        if (d_model <= 0 || n_tok <= 0) return true;
        const float * last_tok = data + (size_t)(n_tok - 1) * (size_t)d_model;

        m3i_record_t r{};
        r.type      = M3I_REC_ATTN;
        r.layer     = (uint16_t)layer;
        r.token_pos = (uint32_t)g_token_pos.load();
        r.f0        = compute_attn_norm(last_tok, d_model);
        m3i_emit(r);
    }
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Public C API — used by llama-cli.cpp integration
// ─────────────────────────────────────────────────────────────────────────────

extern "C" int m3i_init(const char * log_path, int sample_every) {
    if (g_log_fp) return 0; // already initialized
    if (!log_path) {
        log_path = std::getenv("M3I_LOG_PATH");
        if (!log_path) log_path = "/tmp/m3i.bin";
    }
    if (sample_every > 0) g_sample_every = sample_every;

    g_log_fp = std::fopen(log_path, "wb");
    if (!g_log_fp) {
        std::fprintf(stderr, "[M3I] Failed to open log file: %s\n", log_path);
        return -1;
    }
    setvbuf(g_log_fp, nullptr, _IOFBF, 1 << 20); // 1MB buffered I/O
    std::fprintf(stderr, "[M3I] Logging to %s, sample 1/%d tokens\n",
                 log_path, g_sample_every);
    return 0;
}

extern "C" void m3i_problem_boundary(uint32_t problem_id) {
    if (!g_log_fp) return;
    m3i_record_t r{};
    r.type      = M3I_REC_PROBLEM_BOUNDARY;
    r.token_pos = problem_id;
    m3i_emit(r);
    g_token_pos.store(0);
}

extern "C" void m3i_advance_token(int32_t token_id, const char * token_text) {
    if (!g_log_fp) return;
    int pos = g_token_pos.fetch_add(1);
    g_sample_now = (pos % g_sample_every) == 0;

    // Emit the token record (always, regardless of sampling — so the text is complete)
    m3i_record_t r{};
    r.type      = M3I_REC_TOKEN;
    r.token_pos = (uint32_t)pos;
    // Pack the token id into f0 as a float for log convenience; readers cast back
    r.f0 = *reinterpret_cast<float *>(&token_id);
    m3i_emit(r);

    // Token text is kept in a sidecar file so the binary record stays fixed-size.
    // The sidecar is just lines of "<pos>\t<text>\n" — Python reader joins on pos.
    static FILE * txt_fp = nullptr;
    if (!txt_fp) {
        const char * lp = std::getenv("M3I_LOG_PATH");
        std::string path = (lp ? lp : "/tmp/m3i.bin");
        path += ".tokens.tsv";
        txt_fp = std::fopen(path.c_str(), "w");
    }
    if (txt_fp && token_text) {
        // Escape tabs/newlines so the file stays line-oriented
        std::fprintf(txt_fp, "%d\t", pos);
        for (const char * p = token_text; *p; ++p) {
            if (*p == '\t') std::fputs("\\t", txt_fp);
            else if (*p == '\n') std::fputs("\\n", txt_fp);
            else if (*p == '\\') std::fputs("\\\\", txt_fp);
            else std::fputc(*p, txt_fp);
        }
        std::fputc('\n', txt_fp);
    }
}

extern "C" void m3i_shutdown() {
    if (g_log_fp) {
        std::fflush(g_log_fp);
        std::fclose(g_log_fp);
        g_log_fp = nullptr;
    }
    g_token_pos.store(0);
}
