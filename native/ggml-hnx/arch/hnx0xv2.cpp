// hnx0xv2.cpp -- HyperNix0xV2 (Brewer's model) as its own llama.cpp architecture.
//
// Copied into llama.cpp's src/models/ by tools/patch_llamacpp.py. V2 already
// runs in stock llama.cpp as "llama", but only up to its sliding window:
// llama has no per-layer window, so the exporter caps the context there.
// "hnx0xv2" runs the model as it was trained, at any length:
//
//   * attention: GQA, rotary embeddings rotating the first half of each head
//     against the second (NeoX order, so Q and K are stored unpermuted);
//   * odd layers attend to the last `sliding_window` tokens only (0..W-1
//     back, which is llama.cpp's standard SWA), even layers to everything;
//   * pre-norm RMSNorm blocks with a SwiGLU feed-forward, tied embeddings.
//
// It uses llama.cpp's own KV cache (the interleaved-SWA one when there is a
// window), so a token costs the same however long the conversation.
// tests/quant/test_llama_hnx0xv3.py checks its logits against PyTorch's.

#include "models.h"

#include <cmath>
#include <memory>
#include <type_traits>

namespace {

// build_attn gained (pinned b12774) or lost (master) an output-scale
// argument between llama.cpp revisions; call whichever this one has.
template <typename G, typename I>
auto hnx_build_attn(const G & g, I * inp, ggml_tensor * wo, ggml_tensor * q, ggml_tensor * k,
                    ggml_tensor * v, float scale, int il, int)
        -> decltype(g.build_attn(inp, wo, (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, q, k, v,
                                 (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, (ggml_tensor *) nullptr,
                                 scale, il)) {
    return g.build_attn(inp, wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
}

template <typename G, typename I>
auto hnx_build_attn(const G & g, I * inp, ggml_tensor * wo, ggml_tensor * q, ggml_tensor * k,
                    ggml_tensor * v, float scale, int il, long)
        -> decltype(g.build_attn(inp, wo, (ggml_tensor *) nullptr, q, k, v, (ggml_tensor *) nullptr,
                                 (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, scale, il)) {
    return g.build_attn(inp, wo, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
}

} // namespace

struct llama_model_hnx0xv2 : public llama_model_base {
    explicit llama_model_hnx0xv2(const struct llama_model_params & params) : llama_model_base(params) {}

    float theta = 500000.0f;

    void load_arch_hparams(llama_model_loader & ml) override {
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
        theta = hparams.rope_freq_base_train;
        ml.get_key(LLM_KV_ROPE_FREQ_BASE, theta, false);
        uint32_t window = 0;
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, window, false);
        if (window > 0 && hparams.n_layer() > 1) {
            hparams.n_swa    = window;
            hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;      // keys 0..W-1 back, as Brewer's mask
            hparams.set_swa_pattern(2, /* dense_first */ true);   // odd layers windowed
            hparams.rope_freq_base_train_swa  = theta;
            hparams.rope_freq_scale_train_swa = 1.0f;
        } else {
            hparams.swa_type = LLAMA_SWA_TYPE_NONE;
        }
        type = LLM_TYPE_UNKNOWN;
    }

    void load_arch_tensors(llama_model_loader &) override {
        LLAMA_LOAD_LOCALS;
        const int64_t D = n_embd_head_k;
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
        if (output == nullptr) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
        }
        for (int i = 0; i < n_layer; ++i) {
            auto & layer = layers[i];
            layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,    "weight", i), {n_embd, n_head * D}, 0);
            layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,    "weight", i), {n_embd, n_head_kv * D}, 0);
            layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,    "weight", i), {n_embd, n_head_kv * D}, 0);
            layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,  "weight", i), {n_head * D, n_embd}, 0);
            layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);
            layer.ffn_gate  = create_tensor(tn(LLM_TENSOR_FFN_GATE,  "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_up    = create_tensor(tn(LLM_TENSOR_FFN_UP,    "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down  = create_tensor(tn(LLM_TENSOR_FFN_DOWN,  "weight", i), {n_ff, n_embd}, 0);
        }
    }

    template <bool iswa>
    struct graph : public llm_graph_context {
        graph(const llama_model_hnx0xv2 & m, const llm_graph_params & params) : llm_graph_context(params) {
            const int64_t D = n_embd_head_k;
            ggml_tensor * x = build_inp_embd(m.tok_embd);
            ggml_tensor * pos = build_inp_pos();
            using inp_t = std::conditional_t<iswa, llm_graph_input_attn_kv_iswa, llm_graph_input_attn_kv>;
            inp_t * inp;
            if constexpr (iswa) {
                inp = build_attn_inp_kv_iswa();
            } else {
                inp = build_attn_inp_kv();
            }
            ggml_tensor * out_ids = build_inp_out_ids();

            for (int il = 0; il < n_layer; ++il) {
                const auto & L = m.layers[il];
                ggml_tensor * h = build_norm(x, L.attn_norm, nullptr, LLM_NORM_RMS, il);
                ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, L.wq, h), D, n_head,    n_tokens);
                ggml_tensor * k = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, L.wk, h), D, n_head_kv, n_tokens);
                ggml_tensor * v = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, L.wv, h), D, n_head_kv, n_tokens);
                q = ggml_rope_ext(ctx0, q, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, m.theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx0, k, pos, nullptr, D, GGML_ROPE_TYPE_NEOX, 0, m.theta,
                                  1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                ggml_tensor * a = hnx_build_attn(*this, inp, L.wo, q, k, v, 1.0f / std::sqrt((float) D), il, 0);
                if (il == n_layer - 1 && out_ids) {
                    a = ggml_get_rows(ctx0, a, out_ids);
                    x = ggml_get_rows(ctx0, x, out_ids);
                }
                x = ggml_add(ctx0, x, a);
                h = build_norm(x, L.ffn_norm, nullptr, LLM_NORM_RMS, il);
                ggml_tensor * f = ggml_mul(ctx0, ggml_silu(ctx0, ggml_mul_mat(ctx0, L.ffn_gate, h)),
                                           ggml_mul_mat(ctx0, L.ffn_up, h));
                x = ggml_add(ctx0, x, ggml_mul_mat(ctx0, L.ffn_down, f));
                cb(x, "l_out", il);
            }
            x = build_norm(x, m.output_norm, nullptr, LLM_NORM_RMS, -1);
            cb(x, "result_norm", -1);
            res->t_embd = x;
            x = ggml_mul_mat(ctx0, m.output, x);
            cb(x, "result_output", -1);
            res->t_logits = x;
            ggml_build_forward_expand(gf, x);
        }
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        if (hparams.swa_type == LLAMA_SWA_TYPE_STANDARD) {
            return std::make_unique<graph<true>>(*this, params);
        }
        return std::make_unique<graph<false>>(*this, params);
    }
};

llama_model * llama_hnx0xv2_new_model(const struct llama_model_params & params);

llama_model * llama_hnx0xv2_new_model(const struct llama_model_params & params) {
    return new llama_model_hnx0xv2(params);
}
