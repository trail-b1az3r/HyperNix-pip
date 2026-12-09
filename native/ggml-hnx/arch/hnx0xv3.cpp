// hnx0xv3.cpp -- HyperNix0xV3 and HyperNix0xV3-2 in llama.cpp.
//
// Copied into llama.cpp's src/models/ by tools/patch_llamacpp.py, which
// also registers the two architectures ("hnx0xv3", "hnx0xv3-2"), their
// tensor names, and the hooks below. The Python side is
// hypernix/models/hnx0xv3.py, hnx0xv3_2.py (the model) and hnx0xv3_gguf.py
// (the file); tests/quant/test_llama_hnx0xv3.py checks this graph's logits
// against PyTorch's.
//
// How a sequence is run
// ---------------------
// Tidepool attention looks at the last W tokens exactly and at a pooled
// summary of every earlier chunk of C tokens; Keel keeps a few slots that are
// rewritten once per chunk. Both are exact functions of the token sequence,
// and this first version computes them exactly that way: the token ids seen
// so far are kept in the sequence's recurrent state (llama.cpp's
// llama_memory_recurrent, one float per token, up to the trained context),
// and each ubatch runs the whole model over history + new tokens, keeping the
// logits of the new ones. Results equal PyTorch's; the cost of a token grows
// with the context. Keeping Tidepool's window and summaries and Keel's slots
// in the state instead (constant work per token) is the next step.
//
// Everything that depends on positions (masks, chunk boundaries) is decided
// on the host when the graph is built, from ubatch.pos; the graph is never
// reused for a different ubatch.

#include "models.h"

#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

// Named, not anonymous: the model struct holds these types, and GCC warns
// (-Wsubobject-linkage) when a type with external linkage has a member of
// one with internal linkage. Distinct per file, for llama.cpp's unity build.
namespace hnx_v3 {

constexpr float HNX_NEG = -1e30f;

struct hnx_block {
    ggml_tensor * attn_norm = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * salience = nullptr, * gamma = nullptr;
    ggml_tensor * gate1 = nullptr, * gate2 = nullptr;
    ggml_tensor * keel_norm = nullptr, * slots = nullptr;
    ggml_tensor * read_q = nullptr, * read_k = nullptr, * read_v = nullptr, * read_o = nullptr;
    ggml_tensor * write_q = nullptr, * write_k = nullptr, * write_v = nullptr;
    ggml_tensor * persist_w = nullptr, * persist_b = nullptr;
    ggml_tensor * kgate_w = nullptr, * kgate_b = nullptr, * state_norm = nullptr;
    ggml_tensor * ffn_norm = nullptr, * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    ggml_tensor * skip_w = nullptr, * skip_b = nullptr;   // V3-2's per-block gate
};

// Host data for the graph's constant inputs (positions, masks, thresholds),
// filled when the graph is built and copied in when it is run. Never reused:
// the next ubatch has other positions.
class hnx_input : public llm_graph_input_i {
public:
    ggml_tensor * tokens = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   f32;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> i32;

    void set_input(const llama_ubatch * ub) override {
        GGML_ASSERT(ub->token && "hnx0xv3 takes token ids, not embeddings");
        ggml_backend_tensor_set(tokens, ub->token, 0, ub->n_tokens * sizeof(int32_t));
        for (auto & p : f32) {
            ggml_backend_tensor_set(p.first, p.second.data(), 0, p.second.size() * sizeof(float));
        }
        for (auto & p : i32) {
            ggml_backend_tensor_set(p.first, p.second.data(), 0, p.second.size() * sizeof(int32_t));
        }
    }

    bool can_reuse(const llm_graph_params &) override { return false; }
};

} // namespace hnx_v3

using hnx_v3::HNX_NEG;
using hnx_v3::hnx_block;
using hnx_v3::hnx_input;

struct llama_model_hnx0xv3 : public llama_model_base {
    explicit llama_model_hnx0xv3(const struct llama_model_params & params) : llama_model_base(params) {}

    bool     v32        = false;
    uint32_t window     = 256;
    uint32_t chunk      = 64;
    uint32_t n_slots    = 16;
    uint32_t slot_dim   = 0;
    uint32_t n_prelude  = 0, n_core = 0, n_loops = 1, n_coda = 0, max_loops = 1;
    float    loop_exit  = 0.0f;
    float    skip_thr   = 0.0f;
    bool     tool_layer = false;
    float    tool_thr   = 0.5f;
    float    theta      = 500000.0f;

    std::vector<hnx_block> blocks;
    ggml_tensor * inject_norm  = nullptr;
    ggml_tensor * inject_scale = nullptr;
    ggml_tensor * loop_embd    = nullptr;
    ggml_tensor * tool_w       = nullptr;
    ggml_tensor * tool_b       = nullptr;

    void load_arch_hparams(llama_model_loader & ml) override {
        const std::string a = llm_arch_name(arch);
        // V3-3 has the same trained weights and forward graph as V3-2.
        // Its TurboQuant KV cache is a serving optimization; this llama.cpp
        // graph currently uses the exact full-history fallback instead.
        v32 = arch == LLM_ARCH_HNX0XV3_2 || arch == LLM_ARCH_HNX0XV3_3;
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
        ml.get_key(LLM_KV_ROPE_FREQ_BASE, theta, false);
        ml.get_key(a + ".tidepool.window", window);
        ml.get_key(a + ".tidepool.chunk",  chunk);
        ml.get_key(a + ".keel.slots",      n_slots);
        ml.get_key(a + ".keel.slot_dim",   slot_dim);
        uint32_t max_summaries = 0;
        ml.get_key(a + ".tidepool.max_summaries", max_summaries, false);
        if (max_summaries != 0) {
            throw std::runtime_error("hnx0xv3: max_summaries is not supported by this build");
        }
        if (v32) {
            ml.get_key(a + ".loop.prelude", n_prelude);
            ml.get_key(a + ".loop.core",    n_core);
            ml.get_key(a + ".loop.count",   n_loops);
            ml.get_key(a + ".loop.coda",    n_coda);
            ml.get_key(a + ".loop.max",     max_loops);
            ml.get_key(a + ".loop.exit_threshold", loop_exit, false);
            ml.get_key(a + ".skip.threshold",      skip_thr,  false);
            uint32_t tool = 0;                       // a uint32: libllama has no string-keyed get_key<bool>
            ml.get_key(a + ".tool.layer",          tool,      false);
            tool_layer = tool != 0;
            ml.get_key(a + ".tool.threshold",      tool_thr,  false);
            if (n_prelude + n_core + n_coda + (tool_layer ? 1u : 0u) != hparams.n_layer()) {
                throw std::runtime_error("hnx0xv3-2: prelude + core + coda + tool != block_count");
            }
        }
        // The recurrent state holds the token history: one float per token,
        // up to the trained context (Mamba's conv-state layout, d_inner 1).
        hparams.ssm_d_conv  = hparams.n_ctx_train + 1;
        hparams.ssm_d_inner = 1;
        hparams.ssm_d_state = 1;
        hparams.ssm_n_group = 0;
        type = LLM_TYPE_UNKNOWN;
    }

    void load_arch_tensors(llama_model_loader &) override {
        LLAMA_LOAD_LOCALS;
        const int64_t D  = n_embd_head_k;
        const int64_t ds = slot_dim;
        const int64_t S  = n_slots;

        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
        if (output == nullptr) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
        }
        const int n_gated = v32 ? (int) (n_prelude + n_core + n_coda) : 0;
        blocks.resize(n_layer);
        for (int i = 0; i < n_layer; ++i) {
            auto & b = blocks[i];
            b.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM,   "weight", i), {n_embd}, 0);
            b.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), {n_embd, n_head * D}, 0);
            b.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), {n_embd, n_head_kv * D}, 0);
            b.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), {n_embd, n_head_kv * D}, 0);
            b.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_head * D, n_embd}, 0);
            b.salience  = create_tensor(tn(LLM_TENSOR_HNX_TP_SALIENCE, i), {D, n_head_kv}, 0);
            b.gamma     = create_tensor(tn(LLM_TENSOR_HNX_TP_GAMMA,    i), {n_head}, 0);
            b.gate1     = create_tensor(tn(LLM_TENSOR_HNX_RES_GATE1,   i), {n_embd}, 0);
            b.gate2     = create_tensor(tn(LLM_TENSOR_HNX_RES_GATE2,   i), {n_embd}, 0);
            b.keel_norm = create_tensor(tn(LLM_TENSOR_HNX_KEEL_NORM, "weight", i), {n_embd}, 0);
            b.slots     = create_tensor(tn(LLM_TENSOR_HNX_KEEL_SLOTS, i), {ds, S}, 0);
            b.read_q    = create_tensor(tn(LLM_TENSOR_HNX_KEEL_READ_Q,  "weight", i), {n_embd, ds}, 0);
            b.read_k    = create_tensor(tn(LLM_TENSOR_HNX_KEEL_READ_K,  "weight", i), {ds, ds}, 0);
            b.read_v    = create_tensor(tn(LLM_TENSOR_HNX_KEEL_READ_V,  "weight", i), {ds, ds}, 0);
            b.read_o    = create_tensor(tn(LLM_TENSOR_HNX_KEEL_READ_O,  "weight", i), {ds, n_embd}, 0);
            b.write_q   = create_tensor(tn(LLM_TENSOR_HNX_KEEL_WRITE_Q, "weight", i), {ds, ds}, 0);
            b.write_k   = create_tensor(tn(LLM_TENSOR_HNX_KEEL_WRITE_K, "weight", i), {n_embd, ds}, 0);
            b.write_v   = create_tensor(tn(LLM_TENSOR_HNX_KEEL_WRITE_V, "weight", i), {n_embd, ds}, 0);
            b.persist_w = create_tensor(tn(LLM_TENSOR_HNX_KEEL_PERSIST, "weight", i), {n_embd, 1}, 0);
            b.persist_b = create_tensor(tn(LLM_TENSOR_HNX_KEEL_PERSIST, "bias",   i), {1}, 0);
            b.kgate_w   = create_tensor(tn(LLM_TENSOR_HNX_KEEL_GATE,    "weight", i), {2 * ds, ds}, 0);
            b.kgate_b   = create_tensor(tn(LLM_TENSOR_HNX_KEEL_GATE,    "bias",   i), {ds}, 0);
            b.state_norm= create_tensor(tn(LLM_TENSOR_HNX_KEEL_STATE_NORM, "weight", i), {ds}, 0);
            b.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
            b.ffn_gate  = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            b.ffn_up    = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
            b.ffn_down  = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            if (i < n_gated) {
                b.skip_w = create_tensor(tn(LLM_TENSOR_HNX_SKIP_GATE, "weight", i), {n_embd, 1}, 0);
                b.skip_b = create_tensor(tn(LLM_TENSOR_HNX_SKIP_GATE, "bias",   i), {1}, 0);
            }
        }
        if (v32) {
            inject_norm  = create_tensor(tn(LLM_TENSOR_HNX_INJECT_NORM, "weight"), {n_embd}, 0);
            inject_scale = create_tensor(tn(LLM_TENSOR_HNX_INJECT_SCALE), {n_embd}, 0);
            loop_embd    = create_tensor(tn(LLM_TENSOR_HNX_LOOP_EMBD), {n_embd, (int64_t) max_loops}, 0);
            if (tool_layer) {
                tool_w = create_tensor(tn(LLM_TENSOR_HNX_TOOL_GATE, "weight"), {n_embd, 1}, 0);
                tool_b = create_tensor(tn(LLM_TENSOR_HNX_TOOL_GATE, "bias"),   {1}, 0);
            }
        }
    }

    struct graph : public llm_graph_context {
        const llama_model_hnx0xv3 & m;
        hnx_input * in = nullptr;

        graph(const llama_model_hnx0xv3 & model, const llm_graph_params & params);

        ggml_tensor * constant(std::vector<float> data, int64_t ne0, int64_t ne1 = 1) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne0, ne1);
            ggml_set_input(t);
            in->f32.emplace_back(t, std::move(data));
            return t;
        }
        ggml_tensor * positions(int64_t T) {
            std::vector<int32_t> p(T);
            for (int64_t i = 0; i < T; ++i) p[i] = (int32_t) i;
            ggml_tensor * t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, T);
            ggml_set_input(t);
            in->i32.emplace_back(t, std::move(p));
            return t;
        }
        ggml_tensor * rms(ggml_tensor * x, ggml_tensor * w) {
            return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w);
        }
        // Concatenate along dim in a balanced tree: O(n log k) copying, not O(n k).
        ggml_tensor * concat_all(std::vector<ggml_tensor *> parts, int dim) {
            while (parts.size() > 1) {
                std::vector<ggml_tensor *> next;
                for (size_t i = 0; i + 1 < parts.size(); i += 2) {
                    next.push_back(ggml_concat(ctx0, parts[i], parts[i + 1], dim));
                }
                if (parts.size() % 2) next.push_back(parts.back());
                parts.swap(next);
            }
            return parts[0];
        }

        ggml_tensor * tidepool(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T);
        ggml_tensor * keel(const hnx_block & b, ggml_tensor * x, int64_t T);
        ggml_tensor * block(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T);
        ggml_tensor * gated(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T);
        ggml_tensor * forward(ggml_tensor * ids, int64_t T);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<graph>(*this, params);
    }
};

// -- Tidepool: exact local window + salience-pooled chunk summaries, one softmax --

ggml_tensor * llama_model_hnx0xv3::graph::tidepool(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T) {
    const int64_t H = n_head, KV = n_head_kv, D = n_embd_head_k, group = H / KV;
    const int64_t W = m.window, C = m.chunk;
    const float scale = 1.0f / std::sqrt((float) D);

    ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wq, x), D, H, T);
    ggml_tensor * k = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wk, x), D, KV, T);
    ggml_tensor * v = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wv, x), D, KV, T);

    ggml_tensor * qr = ggml_rope_ext(ctx0, q, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, m.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * kr = ggml_rope_ext(ctx0, k, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, m.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

    ggml_tensor * qp = ggml_cont(ctx0, ggml_permute(ctx0, qr, 0, 2, 1, 3));   // [D, T, H]
    ggml_tensor * kp = ggml_cont(ctx0, ggml_permute(ctx0, kr, 0, 2, 1, 3));   // [D, T, KV]
    ggml_tensor * vt = ggml_cont(ctx0, ggml_permute(ctx0, v,  1, 2, 0, 3));   // [T, D, KV]

    // Summaries of every complete chunk, from the keys before RoPE.
    const int64_t n = T / C;
    ggml_tensor * ksum = nullptr, * vsumT = nullptr, * bias = nullptr, * qu = nullptr;
    if (n > 0) {
        qu = ggml_cont(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3));               // [D, T, H] unrotated
        ggml_tensor * u  = ggml_reshape_3d(ctx0, b.salience, D, KV, 1);
        ggml_tensor * s  = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, u));          // [1, KV, T]
        s = ggml_reshape_2d(ctx0, s, KV, T);
        s = ggml_view_2d(ctx0, s, KV, n * C, s->nb[1], 0);
        s = ggml_cont(ctx0, ggml_transpose(ctx0, s));                           // [nC, KV]
        ggml_tensor * smax = ggml_pool_1d(ctx0, s, GGML_OP_POOL_MAX, C, C, 0);  // [n, KV]
        ggml_tensor * s3   = ggml_reshape_3d(ctx0, s, C, n, KV);
        ggml_tensor * m3   = ggml_reshape_3d(ctx0, smax, 1, n, KV);
        ggml_tensor * lse  = ggml_sum_rows(ctx0, ggml_exp(ctx0, ggml_sub(ctx0, s3, m3)));
        lse = ggml_add(ctx0, ggml_log(ctx0, lse), m3);
        lse = ggml_scale_bias(ctx0, lse, 1.0f, -std::log((float) C));          // [1, n, KV]
        ggml_tensor * a = ggml_reshape_4d(ctx0, ggml_soft_max(ctx0, s3), C, 1, n, KV);

        auto pool = [&](ggml_tensor * t) {                                      // [D, KV, T] -> [D, n, KV]
            ggml_tensor * c = ggml_view_3d(ctx0, t, D, KV, n * C, t->nb[1], t->nb[2], 0);
            c = ggml_reshape_4d(ctx0, ggml_cont(ctx0, c), D, KV, C, n);
            c = ggml_cont(ctx0, ggml_permute(ctx0, c, 1, 3, 0, 2));            // [C, D, n, KV]
            return ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, c, a), D, n, KV);
        };
        ksum  = pool(k);
        vsumT = ggml_cont(ctx0, ggml_permute(ctx0, pool(v), 1, 0, 2, 3));      // [n, D, KV]

        ggml_tensor * l = ggml_reshape_3d(ctx0, lse, n, 1, KV);
        l = ggml_repeat(ctx0, l, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n, group, KV));
        l = ggml_reshape_2d(ctx0, ggml_cont(ctx0, l), n, H);
        bias = ggml_reshape_3d(ctx0, ggml_mul(ctx0, l, ggml_reshape_2d(ctx0, b.gamma, 1, H)), n, 1, H);
    }

    std::vector<ggml_tensor *> outs;
    for (int64_t a0 = 0; a0 < T; a0 += C) {
        const int64_t a1 = std::min(T, a0 + C), nb = a1 - a0;
        const int64_t k0 = std::max<int64_t>(0, a0 - W + 1), Lk = a1 - k0;

        std::vector<float> lm((size_t) (Lk * nb));
        for (int64_t i = 0; i < nb; ++i) {
            const int64_t qi = a0 + i;
            for (int64_t j = 0; j < Lk; ++j) {
                const int64_t kj = k0 + j;
                lm[(size_t) (i * Lk + j)] = (kj <= qi && kj > qi - W) ? 0.0f : HNX_NEG;
            }
        }
        ggml_tensor * qb = ggml_view_3d(ctx0, qp, D, nb, H, qp->nb[1], qp->nb[2], a0 * qp->nb[1]);
        ggml_tensor * kb = ggml_view_3d(ctx0, kp, D, Lk, KV, kp->nb[1], kp->nb[2], k0 * kp->nb[1]);
        ggml_tensor * sc = ggml_scale(ctx0, ggml_mul_mat(ctx0, kb, qb), scale);           // [Lk, nb, H]
        sc = ggml_add(ctx0, sc, constant(std::move(lm), Lk, nb));

        // Far: chunk c is visible to query i once it ends before the window.
        bool far = false;
        std::vector<float> fm;
        if (n > 0) {
            fm.assign((size_t) (n * nb), HNX_NEG);
            for (int64_t i = 0; i < nb; ++i) {
                const int64_t qi = a0 + i;
                for (int64_t c = 0; c < n; ++c) {
                    if ((c + 1) * C - 1 <= qi - W) { fm[(size_t) (i * n + c)] = 0.0f; far = true; }
                }
            }
        }
        ggml_tensor * w;
        if (far) {
            ggml_tensor * qub = ggml_view_3d(ctx0, qu, D, nb, H, qu->nb[1], qu->nb[2], a0 * qu->nb[1]);
            ggml_tensor * fs = ggml_scale(ctx0, ggml_mul_mat(ctx0, ksum, qub), scale);      // [n, nb, H]
            fs = ggml_add(ctx0, ggml_add(ctx0, fs, bias), constant(std::move(fm), n, nb));
            w = ggml_soft_max(ctx0, ggml_concat(ctx0, sc, fs, 0));                          // [Lk+n, nb, H]
        } else {
            w = ggml_soft_max(ctx0, sc);
        }
        ggml_tensor * wl = far ? ggml_cont(ctx0, ggml_view_3d(ctx0, w, Lk, nb, H, w->nb[1], w->nb[2], 0)) : w;
        ggml_tensor * vb = ggml_view_3d(ctx0, vt, Lk, D, KV, vt->nb[1], vt->nb[2], k0 * vt->nb[0]);
        ggml_tensor * ob = ggml_mul_mat(ctx0, ggml_cont(ctx0, vb), wl);                     // [D, nb, H]
        if (far) {
            ggml_tensor * wf = ggml_cont(ctx0, ggml_view_3d(ctx0, w, n, nb, H, w->nb[1], w->nb[2], Lk * w->nb[0]));
            ob = ggml_add(ctx0, ob, ggml_mul_mat(ctx0, vsumT, wf));
        }
        outs.push_back(ob);
    }
    ggml_tensor * o = concat_all(outs, 1);                                                  // [D, T, H]
    o = ggml_cont(ctx0, ggml_permute(ctx0, o, 0, 2, 1, 3));                                 // [D, H, T]
    return ggml_mul_mat(ctx0, b.wo, ggml_reshape_2d(ctx0, o, D * H, T));
}

// -- Keel: a few slots, read by every token, rewritten after each complete chunk --

ggml_tensor * llama_model_hnx0xv3::graph::keel(const hnx_block & b, ggml_tensor * x, int64_t T) {
    const int64_t ds = m.slot_dim, C = m.chunk;
    const float scale = 1.0f / std::sqrt((float) ds);

    ggml_tensor * q_all  = ggml_mul_mat(ctx0, b.read_q,  x);                                // [ds, T]
    ggml_tensor * wk_all = ggml_mul_mat(ctx0, b.write_k, x);
    ggml_tensor * wvT    = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, b.write_v, x)));  // [T, ds]
    ggml_tensor * z      = ggml_add(ctx0, ggml_mul_mat(ctx0, b.persist_w, x), b.persist_b);  // [1, T]
    ggml_tensor * logp   = ggml_neg(ctx0, ggml_softplus(ctx0, ggml_neg(ctx0, z)));           // log sigmoid
    logp = ggml_reshape_2d(ctx0, logp, T, 1);

    ggml_tensor * s = b.slots;                                                               // [ds, S]
    std::vector<ggml_tensor *> outs;
    for (int64_t a0 = 0; a0 < T; a0 += C) {
        const int64_t Lc = std::min(C, T - a0);
        ggml_tensor * rk  = ggml_mul_mat(ctx0, b.read_k, s);
        ggml_tensor * rvT = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, b.read_v, s)));   // [S, ds]
        ggml_tensor * qc  = ggml_view_2d(ctx0, q_all, ds, Lc, q_all->nb[1], a0 * q_all->nb[1]);
        ggml_tensor * att = ggml_soft_max(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, rk, qc), scale));  // [S, Lc]
        outs.push_back(ggml_mul_mat(ctx0, rvT, att));                                        // [ds, Lc]
        if (Lc == C) {
            ggml_tensor * wq  = ggml_mul_mat(ctx0, b.write_q, s);                            // [ds, S]
            ggml_tensor * wkc = ggml_view_2d(ctx0, wk_all, ds, C, wk_all->nb[1], a0 * wk_all->nb[1]);
            ggml_tensor * wl  = ggml_scale(ctx0, ggml_mul_mat(ctx0, wkc, wq), scale);       // [C, S]
            ggml_tensor * lp  = ggml_view_2d(ctx0, logp, C, 1, logp->nb[1], a0 * logp->nb[0]);
            wl = ggml_soft_max(ctx0, ggml_add(ctx0, wl, lp));
            ggml_tensor * wvc = ggml_view_2d(ctx0, wvT, C, ds, wvT->nb[1], a0 * wvT->nb[0]);
            ggml_tensor * wr  = ggml_mul_mat(ctx0, ggml_cont(ctx0, wvc), wl);               // [ds, S]
            ggml_tensor * g   = ggml_sigmoid(ctx0, ggml_add(ctx0,
                                    ggml_mul_mat(ctx0, b.kgate_w, ggml_concat(ctx0, s, wr, 0)), b.kgate_b));
            s = rms(ggml_add(ctx0, wr, ggml_mul(ctx0, g, ggml_sub(ctx0, s, wr))), b.state_norm);
        }
    }
    return ggml_mul_mat(ctx0, b.read_o, concat_all(outs, 1));
}

ggml_tensor * llama_model_hnx0xv3::graph::block(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T) {
    x = ggml_add(ctx0, x, ggml_mul(ctx0, tidepool(b, rms(x, b.attn_norm), pos, T), b.gate1));
    x = ggml_add(ctx0, x, ggml_mul(ctx0, keel(b, rms(x, b.keel_norm), T), b.gate2));
    ggml_tensor * h = rms(x, b.ffn_norm);
    ggml_tensor * f = ggml_mul(ctx0, ggml_silu(ctx0, ggml_mul_mat(ctx0, b.ffn_gate, h)), ggml_mul_mat(ctx0, b.ffn_up, h));
    return ggml_add(ctx0, x, ggml_mul_mat(ctx0, b.ffn_down, f));
}

// x_t + g_t * (block(x)_t - x_t), g_t = sigmoid(w . mean_{s<=t}(x_s) + b):
// a running mean, so causal. A gate below the skip threshold is 0.
ggml_tensor * llama_model_hnx0xv3::graph::gated(const hnx_block & b, ggml_tensor * x, ggml_tensor * pos, int64_t T) {
    std::vector<float> inv((size_t) T);
    for (int64_t t = 0; t < T; ++t) inv[(size_t) t] = 1.0f / (float) (t + 1);
    ggml_tensor * cs = ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, x)));                  // [T, d]
    cs = ggml_mul(ctx0, cs, constant(std::move(inv), T, 1));
    ggml_tensor * mean = ggml_cont(ctx0, ggml_transpose(ctx0, cs));                                 // [d, T]
    ggml_tensor * g = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, b.skip_w, mean), b.skip_b));  // [1, T]
    if (m.skip_thr > 0.0f) {
        g = ggml_mul(ctx0, g, ggml_step(ctx0, ggml_scale_bias(ctx0, g, 1.0f, -m.skip_thr)));
    }
    ggml_tensor * y = block(b, x, pos, T);
    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_sub(ctx0, y, x), g));
}

ggml_tensor * llama_model_hnx0xv3::graph::forward(ggml_tensor * ids, int64_t T) {
    ggml_tensor * pos = positions(T);
    ggml_tensor * x = ggml_get_rows(ctx0, m.tok_embd, ids);                                 // [d, T]
    if (!m.v32) {
        for (const auto & b : m.blocks) x = block(b, x, pos, T);
        return x;
    }
    size_t i = 0;
    for (uint32_t p = 0; p < m.n_prelude; ++p) x = gated(m.blocks[i++], x, pos, T);
    ggml_tensor * e = ggml_mul(ctx0, rms(x, m.inject_norm), m.inject_scale);
    const size_t core0 = i;
    ggml_tensor * h = x;
    ggml_tensor * running = nullptr;                                                        // [1, T]: still looping
    for (uint32_t pass = 0; pass < m.n_loops; ++pass) {
        ggml_tensor * le = ggml_view_1d(ctx0, m.loop_embd, n_embd, pass * m.loop_embd->nb[1]);
        ggml_tensor * start = h;
        ggml_tensor * hp = ggml_add(ctx0, ggml_add(ctx0, h, e), le);
        ggml_tensor * before = hp;
        for (uint32_t c = 0; c < m.n_core; ++c) hp = gated(m.blocks[core0 + c], hp, pos, T);
        h = running ? ggml_add(ctx0, start, ggml_mul(ctx0, ggml_sub(ctx0, hp, start), running)) : hp;
        if (m.loop_exit > 0.0f && pass + 1 < m.n_loops) {
            // Per token: a token stops once a pass barely changes it.
            ggml_tensor * dn = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, ggml_sub(ctx0, hp, before))));  // [1, T]
            ggml_tensor * ln = ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, hp)));
            ln = ggml_scale_bias(ctx0, ggml_relu(ctx0, ggml_scale_bias(ctx0, ln, 1.0f, -1e-6f)), 1.0f, 1e-6f);
            ggml_tensor * go = ggml_step(ctx0, ggml_scale_bias(ctx0, ggml_div(ctx0, dn, ln), 1.0f, -m.loop_exit));
            running = running ? ggml_mul(ctx0, running, go) : go;
        }
    }
    i = core0 + m.n_core;
    for (uint32_t c = 0; c < m.n_coda; ++c) h = gated(m.blocks[i++], h, pos, T);
    if (m.tool_layer) {
        // Per token: a gate below the tool threshold is 0.
        ggml_tensor * t = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, m.tool_w, h), m.tool_b));   // [1, T]
        t = ggml_mul(ctx0, t, ggml_step(ctx0, ggml_scale_bias(ctx0, t, 1.0f, -m.tool_thr)));
        ggml_tensor * y = block(m.blocks[i], h, pos, T);
        h = ggml_add(ctx0, h, ggml_mul(ctx0, ggml_sub(ctx0, y, h), t));
    }
    return h;
}

llama_model_hnx0xv3::graph::graph(const llama_model_hnx0xv3 & model, const llm_graph_params & params)
        : llm_graph_context(params), m(model) {
    auto owned = std::make_unique<hnx_input>();
    in = owned.get();
    in->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(in->tokens);
    res->t_inp_tokens = in->tokens;
    res->add_input(std::move(owned));

    auto * rs_inp = build_rs_inp();
    const auto * mctx_cur = rs_inp->mctx;
    const int64_t n_seqs = ubatch.n_seqs, n_seq_tokens = ubatch.n_seq_tokens;
    GGML_ASSERT(ubatch.equal_seqs());
    const int64_t Hs = hparams.n_ctx_train;                       // history slots per sequence
    GGML_ASSERT(n_seq_tokens <= Hs && "hnx0xv3: a ubatch longer than the trained context");

    // History: [Hs, n_seqs], right-aligned (zeros before the first token).
    ggml_tensor * hist_all = mctx_cur->get_r_l(0);
    ggml_tensor * hist = ggml_reshape_2d(ctx0, build_rs(rs_inp, hist_all, hparams.n_embd_r(), n_seqs), Hs, n_seqs);
    ggml_tensor * ids_f = ggml_reshape_2d(ctx0, ggml_cast(ctx0, in->tokens, GGML_TYPE_F32), n_seq_tokens, n_seqs);
    ggml_tensor * full = ggml_concat(ctx0, hist, ids_f, 0);                                 // [Hs + n, n_seqs]
    ggml_build_forward_expand(gf, ggml_cpy(ctx0,
        ggml_view_2d(ctx0, full, Hs, n_seqs, full->nb[1], n_seq_tokens * full->nb[0]),
        ggml_view_1d(ctx0, hist_all, Hs * n_seqs, mctx_cur->get_head() * Hs * ggml_element_size(hist_all))));

    std::vector<ggml_tensor *> rows;
    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_past = ubatch.pos ? (int64_t) ubatch.pos[s * n_seq_tokens] : 0;
        const int64_t T = std::min<int64_t>(n_past + n_seq_tokens, Hs);
        ggml_tensor * ids = ggml_view_1d(ctx0, full, T, s * full->nb[1] + (Hs + n_seq_tokens - T) * full->nb[0]);
        ids = ggml_cast(ctx0, ggml_cont(ctx0, ids), GGML_TYPE_I32);
        ggml_tensor * h = forward(ids, T);
        rows.push_back(ggml_view_2d(ctx0, h, n_embd, n_seq_tokens, h->nb[1], (T - n_seq_tokens) * h->nb[1]));
    }
    ggml_tensor * cur = ggml_cont(ctx0, concat_all(rows, 1));                               // [d, n_tokens]
    ggml_tensor * out_ids = build_inp_out_ids();
    if (out_ids) cur = ggml_get_rows(ctx0, cur, out_ids);
    cur = rms(cur, m.output_norm);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;
    cur = ggml_mul_mat(ctx0, m.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}

// -- hooks the patcher calls from llama-model.cpp and llama-context.cpp --

llama_model * llama_hnx_new_model(const struct llama_model_params & params);
uint32_t llama_hnx_graph_max_nodes(const llama_model & model, uint32_t n_ctx, uint32_t n_seq_max);

llama_model * llama_hnx_new_model(const struct llama_model_params & params) {
    return new llama_model_hnx0xv3(params);
}

uint32_t llama_hnx_graph_max_nodes(const llama_model & model, uint32_t n_ctx, uint32_t n_seq_max) {
    const auto * mm = dynamic_cast<const llama_model_hnx0xv3 *>(&model);
    if (mm == nullptr) return 0;
    const uint64_t ctx    = std::min<uint64_t>(n_ctx ? n_ctx : mm->hparams.n_ctx_train, mm->hparams.n_ctx_train);
    const uint64_t chunks = ctx / std::max<uint32_t>(1, mm->chunk) + 2;
    uint64_t calls = mm->blocks.size();
    if (mm->v32) calls += (uint64_t) mm->n_core * (mm->n_loops - 1);
    const uint64_t per_call = 256 + chunks * 160;     // tensors per block call: generous, it is only metadata
    const uint64_t total = 4096 + calls * per_call * std::max<uint32_t>(1, n_seq_max);
    return (uint32_t) std::min<uint64_t>(total, 1u << 26);
}
