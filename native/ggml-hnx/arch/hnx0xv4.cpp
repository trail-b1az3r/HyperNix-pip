// hnx0xv4.cpp -- HyperNix0xV4 and V4-MoE in llama.cpp.
//
// Copied into llama.cpp's src/models/ by tools/patch_llamacpp.py, which also
// registers the architecture ("hnx0xv4"), its tensor names, its memory (a
// hybrid of a sliding-window KV cache and per-layer recurrent rows) and the
// hooks below. The Python side is hypernix/models/hnx0xv4.py (the model) and
// hnx0xv4_gguf.py (the file); tests/quant/test_llama_hnx0xv4.py checks this
// graph's logits against PyTorch's.
//
// A layer is
//
//     x += engram(x)                       (only at the n-gram memory's layers)
//     x += mixer(rms(x))                   Gated DeltaNet-2, or sliding-window attention
//     x += ffn(rms(x))                     SwiGLU, or routed + shared experts
//
// State
// -----
// Attention layers keep their window in llama.cpp's KV cache (masked as a
// standard sliding window). Every layer also has a recurrent row, laid out as
//
//     [ GDN-2 convolution tail: (K-1) x 3*inner | n-gram convolution tail: span x n_embd | n-gram history ]
//
// and a state row holding GDN-2's H matrices of D x D. Rows are sized through
// the RWKV fields of llama_hparams (token_shift_count, wkv_head_size), the
// one place llama.cpp sizes recurrent rows by n_embd alone. The n-gram
// history holds the folded ids of the last max(order) - 1 tokens, minus the
// padding id, so a fresh (zeroed) row reads as padding, as in PyTorch.
//
// The Gated DeltaNet-2 recurrence and the n-gram hashing are two CPU custom
// ops; everything else is ordinary ggml. Speculative rollback (n_rs_seq > 0)
// is refused.

#include "models.h"

#include "gguf.h"
#include "llama-cparams.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Named, not anonymous: the model struct holds these types, and GCC warns
// (-Wsubobject-linkage) when a type with external linkage has a member of
// one with internal linkage. Distinct per file, for llama.cpp's unity build.
namespace hnx_v4 {

struct v4_engram {
    std::vector<int64_t> orders;
    int64_t heads = 0, head_dim = 0, kernel = 0, dilation = 0, pad = 0;
    std::vector<int64_t> sizes, offsets, mult;   // one layer's

    int64_t n_back()   const { return orders.empty() ? 0 : orders.back() - 1; }
    int64_t span()     const { return (kernel - 1) * dilation; }
    int64_t n_tables() const { return (int64_t) sizes.size(); }
    int64_t width()    const { return n_tables() * head_dim; }
};

struct v4_block {
    bool gdn = true;
    ggml_tensor * attn_norm = nullptr, * ffn_norm = nullptr;
    ggml_tensor * qkv = nullptr, * conv = nullptr, * erase = nullptr, * write = nullptr, * alpha = nullptr;
    ggml_tensor * dt = nullptr, * a = nullptr, * gate = nullptr, * ssm_norm = nullptr, * ssm_out = nullptr;
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    ggml_tensor * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    ggml_tensor * gate_inp = nullptr, * gate_exps = nullptr, * up_exps = nullptr, * down_exps = nullptr;
    ggml_tensor * gate_sh = nullptr, * up_sh = nullptr, * down_sh = nullptr;
    int engram = -1;
    ggml_tensor * e_table = nullptr, * e_key = nullptr, * e_value = nullptr;
    ggml_tensor * e_hn = nullptr, * e_kn = nullptr, * e_vn = nullptr, * e_conv = nullptr;
};

// The folded token ids, minus the padding id, made on the host from the ubatch.
class v4_input : public llm_graph_input_i {
public:
    ggml_tensor * folded = nullptr;
    const std::vector<int32_t> * compress = nullptr;
    int32_t pad = 0;

    void set_input(const llama_ubatch * ub) override {
        if (folded == nullptr) return;
        GGML_ASSERT(ub->token && "hnx0xv4 takes token ids, not embeddings");
        std::vector<float> v(ub->n_tokens);
        for (uint32_t i = 0; i < ub->n_tokens; ++i) {
            const int32_t t = ub->token[i];
            const int32_t f = (t >= 0 && (size_t) t < compress->size()) ? (*compress)[t] : t;
            v[i] = (float) (f - pad);
        }
        ggml_backend_tensor_set(folded, v.data(), 0, v.size() * sizeof(float));
    }

    bool can_reuse(const llm_graph_params &) override { return false; }
};

template <typename T> inline const T * at(const ggml_tensor * t, int64_t i1, int64_t i2 = 0, int64_t i3 = 0) {
    return (const T *) ((const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
}

// Gated DeltaNet-2, token by token, one (head, sequence) per job.
//   src: q, k, w*v, b*k, exp(g)   [D, H, T, S]   and the state [D*D*H (+ padding), S]
//   dst: [D*H, T + D, S]: rows 0..T-1 the outputs, then the new state, flat [H][D_k][D_v]
//   S <- Diag(a) S;  S <- S + k (w*v - S^T (b*k))^T;  o = S^T q
static void gdn2_op(ggml_tensor * dst, int ith, int nth, void *) {
    const ggml_tensor * q = dst->src[0], * k = dst->src[1], * v = dst->src[2];
    const ggml_tensor * e = dst->src[3], * al = dst->src[4], * s0 = dst->src[5];
    const int64_t D = q->ne[0], H = q->ne[1], T = q->ne[2], S = q->ne[3];
    std::vector<float> r(D);
    for (int64_t job = ith; job < H * S; job += nth) {
        const int64_t h = job % H, s = job / H;
        float * St = (float *) ((char *) dst->data + s * dst->nb[2] + T * dst->nb[1]) + h * D * D;
        std::memcpy(St, at<float>(s0, s) + h * D * D, (size_t) (D * D) * sizeof(float));
        for (int64_t t = 0; t < T; ++t) {
            const float * qt = at<float>(q, h, t, s), * kt = at<float>(k, h, t, s), * vt = at<float>(v, h, t, s);
            const float * et = at<float>(e, h, t, s), * at_ = at<float>(al, h, t, s);
            for (int64_t i = 0; i < D; ++i) {
                float * row = St + i * D;
                const float a = at_[i];
                for (int64_t j = 0; j < D; ++j) row[j] *= a;
            }
            std::fill(r.begin(), r.end(), 0.0f);
            for (int64_t i = 0; i < D; ++i) {
                const float * row = St + i * D;
                const float ei = et[i];
                for (int64_t j = 0; j < D; ++j) r[j] += row[j] * ei;
            }
            for (int64_t i = 0; i < D; ++i) {
                float * row = St + i * D;
                const float ki = kt[i];
                for (int64_t j = 0; j < D; ++j) row[j] += ki * (vt[j] - r[j]);
            }
            float * o = (float *) ((char *) dst->data + s * dst->nb[2] + t * dst->nb[1]) + h * D;
            for (int64_t j = 0; j < D; ++j) o[j] = 0.0f;
            for (int64_t i = 0; i < D; ++i) {
                const float * row = St + i * D;
                const float qi = qt[i];
                for (int64_t j = 0; j < D; ++j) o[j] += row[j] * qi;
            }
        }
    }
}

// Engram's hashing: src the history [n_back, S] and the folded ids [T, S]
// (both minus the padding id); dst the table rows [n_tables, T, S] (I32).
static void hash_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const v4_engram & e = *(const v4_engram *) userdata;
    const ggml_tensor * hist = dst->src[0], * fold = dst->src[1];
    const int64_t T = fold->ne[0], S = fold->ne[1], nb = e.n_back();
    for (int64_t job = ith; job < T * S; job += nth) {
        const int64_t t = job % T, s = job / T;
        const float * f = at<float>(fold, s);
        const float * hrow = nb ? at<float>(hist, s) : nullptr;
        auto id = [&](int64_t back) -> int64_t {
            const int64_t p = t - back;
            return (int64_t) llroundf(p >= 0 ? f[p] : hrow[nb + p]) + e.pad;
        };
        int32_t * out = (int32_t *) ((char *) dst->data + t * dst->nb[1] + s * dst->nb[2]);
        for (size_t o = 0; o < e.orders.size(); ++o) {
            int64_t mix = id(0) * e.mult[0];
            for (int64_t j = 1; j < e.orders[o]; ++j) mix ^= id(j) * e.mult[j];
            for (int64_t hh = 0; hh < e.heads; ++hh) {
                const int64_t slot = (int64_t) o * e.heads + hh;
                out[slot] = (int32_t) (mix % e.sizes[slot] + e.offsets[slot]);
            }
        }
    }
}

static std::vector<int64_t> read_ints(const gguf_context * g, const std::string & key, bool required = true) {
    const int64_t kid = gguf_find_key(g, key.c_str());
    if (kid < 0) {
        if (required) throw std::runtime_error("hnx0xv4: missing " + key);
        return {};
    }
    if (gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) throw std::runtime_error("hnx0xv4: " + key + " is not an array");
    const size_t n = gguf_get_arr_n(g, kid);
    const void * data = gguf_get_arr_data(g, kid);
    std::vector<int64_t> out(n);
    switch (gguf_get_arr_type(g, kid)) {
        case GGUF_TYPE_INT64:  for (size_t i = 0; i < n; ++i) out[i] = ((const int64_t  *) data)[i]; break;
        case GGUF_TYPE_UINT64: for (size_t i = 0; i < n; ++i) out[i] = (int64_t) ((const uint64_t *) data)[i]; break;
        case GGUF_TYPE_INT32:  for (size_t i = 0; i < n; ++i) out[i] = ((const int32_t  *) data)[i]; break;
        case GGUF_TYPE_UINT32: for (size_t i = 0; i < n; ++i) out[i] = ((const uint32_t *) data)[i]; break;
        case GGUF_TYPE_BOOL:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_UINT8:  for (size_t i = 0; i < n; ++i) out[i] = ((const uint8_t  *) data)[i]; break;
        default: throw std::runtime_error("hnx0xv4: " + key + " has an unexpected element type");
    }
    return out;
}

// build_attn has an output-scale argument in some llama.cpp revisions (b12774) and not in
// others (b13056, b13132, master); call whichever this one has (the int/long tag picks the first that fits).
template <typename G, typename I>
auto v4_build_attn(const G & g, I * inp, ggml_tensor * wo, ggml_tensor * q, ggml_tensor * k,
                   ggml_tensor * v, float scale, int il, int)
        -> decltype(g.build_attn(inp, wo, (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, q, k, v,
                                 (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, (ggml_tensor *) nullptr,
                                 scale, il)) {
    return g.build_attn(inp, wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
}

template <typename G, typename I>
auto v4_build_attn(const G & g, I * inp, ggml_tensor * wo, ggml_tensor * q, ggml_tensor * k,
                   ggml_tensor * v, float scale, int il, long)
        -> decltype(g.build_attn(inp, wo, (ggml_tensor *) nullptr, q, k, v, (ggml_tensor *) nullptr,
                                 (ggml_tensor *) nullptr, (ggml_tensor *) nullptr, scale, il)) {
    return g.build_attn(inp, wo, nullptr, q, k, v, nullptr, nullptr, nullptr, scale, il);
}

} // namespace hnx_v4

using hnx_v4::v4_engram;
using hnx_v4::v4_block;
using hnx_v4::v4_input;
using hnx_v4::gdn2_op;
using hnx_v4::hash_op;
using hnx_v4::read_ints;
using hnx_v4::v4_build_attn;

struct llama_model_hnx0xv4 : public llama_model_base {
    explicit llama_model_hnx0xv4(const struct llama_model_params & params) : llama_model_base(params) {}

    int64_t H = 0, D = 0, K = 4;           // GDN-2 heads, head size, convolution
    float   erase_range = 1.0f, decay_floor = -1.0f;
    int64_t n_shared_ff = 0;
    int64_t off_engram = 0, off_hist = 0;  // offsets (floats) in the recurrent row
    std::vector<v4_engram> engrams;
    std::vector<int32_t>   compress;
    int32_t                pad = 0;
    std::vector<v4_block>  blocks;

    int64_t inner() const { return H * D; }

    void load_arch_hparams(llama_model_loader & ml) override {
        const std::string a = llm_arch_name(arch);
        const gguf_context * g = ml.metadata;
        const uint32_t n_layer = hparams.n_layer();
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
        uint32_t u = 0;
        ml.get_key(LLM_KV_SSM_GROUP_COUNT, u);  H = u;
        ml.get_key(LLM_KV_SSM_STATE_SIZE, u);   D = u;
        ml.get_key(LLM_KV_SSM_CONV_KERNEL, u);  K = u;
        ml.get_key(a + ".gdn2.erase_range", erase_range, false);
        ml.get_key(a + ".gdn2.decay_floor", decay_floor, false);
        if (H <= 0 || D <= 0 || K < 2) throw std::runtime_error("hnx0xv4: bad Gated DeltaNet-2 sizes");
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
        ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
        n_shared_ff = hparams.n_ff_shexp;

        std::vector<int64_t> recr = read_ints(g, a + ".attention.recurrent_layers", false);
        uint32_t every = 2;
        ml.get_key(a + ".full_attention_interval", every, false);
        for (uint32_t il = 0; il < n_layer; ++il) {
            const bool gdn = recr.size() >= n_layer ? recr[il] != 0 : !(every && (il + 1) % every == 0);
            hparams.is_recr_impl[il] = gdn;
            hparams.is_swa_impl[il] = false;
        }
        hparams.swa_type = LLAMA_SWA_TYPE_NONE;   // the memory masks the window itself (see the patcher)

        std::vector<int64_t> layers = read_ints(g, a + ".engram.layers", false);
        blocks.assign(n_layer, v4_block{});
        int64_t engram_floats = 0;
        if (!layers.empty()) {
            std::vector<int64_t> orders = read_ints(g, a + ".engram.orders");
            std::sort(orders.begin(), orders.end());
            std::vector<int64_t> sizes = read_ints(g, a + ".engram.table_sizes");
            std::vector<int64_t> mult  = read_ints(g, a + ".engram.multipliers");
            std::vector<int64_t> comp  = read_ints(g, a + ".engram.compress");
            uint32_t heads = 0, hd = 0, kernel = 4, dil = 0, p = 0;
            ml.get_key(a + ".engram.heads", heads);
            ml.get_key(a + ".engram.head_dim", hd);
            ml.get_key(a + ".engram.conv_kernel", kernel, false);
            ml.get_key(a + ".engram.pad", p, false);
            dil = (uint32_t) orders.back();
            ml.get_key(a + ".engram.conv_dilation", dil, false);
            const int64_t n_tab = (int64_t) orders.size() * heads, n_max = orders.back();
            if (orders.front() < 2 || heads == 0 || hd == 0 || kernel < 1 ||
                (int64_t) sizes.size() != n_tab * (int64_t) layers.size() ||
                (int64_t) mult.size() != n_max * (int64_t) layers.size()) {
                throw std::runtime_error("hnx0xv4: the n-gram memory metadata is inconsistent");
            }
            compress.assign(comp.begin(), comp.end());
            pad = (int32_t) p;
            for (size_t j = 0; j < layers.size(); ++j) {
                if (layers[j] < 0 || layers[j] >= (int64_t) n_layer) throw std::runtime_error("hnx0xv4: bad engram layer");
                v4_engram e;
                e.orders = orders;
                e.heads = heads; e.head_dim = hd; e.kernel = kernel; e.dilation = dil; e.pad = pad;
                e.sizes.assign(sizes.begin() + j * n_tab, sizes.begin() + (j + 1) * n_tab);
                e.mult.assign(mult.begin() + j * n_max, mult.begin() + (j + 1) * n_max);
                int64_t off = 0;
                for (int64_t s : e.sizes) { e.offsets.push_back(off); off += s; }
                if (off > INT32_MAX) throw std::runtime_error("hnx0xv4: n-gram tables too large");
                blocks[layers[j]].engram = (int) engrams.size();
                engrams.push_back(std::move(e));
            }
            engram_floats = engrams[0].span() * hparams.n_embd + engrams[0].n_back();
        }
        off_engram = (K - 1) * 3 * inner();
        off_hist   = off_engram + (engrams.empty() ? 0 : engrams[0].span() * (int64_t) hparams.n_embd);
        const int64_t r = off_engram + engram_floats;
        const int64_t s = H * D * D;
        const int64_t n_embd = hparams.n_embd;
        hparams.token_shift_count = (uint32_t) ((r + n_embd - 1) / n_embd);
        hparams.wkv_head_size     = (uint32_t) ((s + n_embd - 1) / n_embd);
        type = LLM_TYPE_UNKNOWN;
    }

    void load_arch_tensors(llama_model_loader &) override {
        LLAMA_LOAD_LOCALS;
        const int64_t I = inner();
        const int64_t hd = n_embd_head_k;
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
        if (output == nullptr) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
        }
        const int64_t n_exp = hparams.n_expert, ff_exp = hparams.n_ff_exp();
        for (int i = 0; i < n_layer; ++i) {
            auto & b = blocks[i];
            b.gdn = hparams.is_recr(i);
            b.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            b.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);
            if (b.gdn) {
                b.qkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", i), {n_embd, 3 * I}, 0);
                b.conv     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", i), {K, 3 * I}, 0);
                b.erase    = create_tensor(tn(LLM_TENSOR_HNX_SSM_ERASE, "weight", i), {n_embd, I}, 0);
                b.write    = create_tensor(tn(LLM_TENSOR_HNX_SSM_WRITE, "weight", i), {n_embd, I}, 0);
                b.alpha    = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", i), {n_embd, I}, 0);
                b.dt       = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   i), {I}, 0);
                b.a        = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, i), {H}, 0);
                b.gate     = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", i), {n_embd, I}, 0);
                b.ssm_norm = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", i), {D}, 0);
                b.ssm_out  = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", i), {I, n_embd}, 0);
            } else {
                b.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_head * hd}, 0);
                b.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, n_head_kv * hd}, 0);
                b.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, n_head_kv * hd}, 0);
                b.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_head * hd, n_embd}, 0);
            }
            if (n_exp > 0) {
                b.gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), {n_embd, n_exp}, 0);
                b.gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd, ff_exp, n_exp}, 0);
                b.up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd, ff_exp, n_exp}, 0);
                b.down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {ff_exp, n_embd, n_exp}, 0);
                if (n_shared_ff > 0) {
                    b.gate_sh = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_shared_ff}, 0);
                    b.up_sh   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_shared_ff}, 0);
                    b.down_sh = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_shared_ff, n_embd}, 0);
                }
            } else {
                b.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
                b.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
                b.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            }
            if (b.engram >= 0) {
                const v4_engram & e = engrams[b.engram];
                int64_t rows = 0;
                for (int64_t s : e.sizes) rows += s;
                b.e_table = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_TABLE, "weight", i), {e.head_dim, rows}, 0);
                b.e_key   = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_KEY,   "weight", i), {e.width(), n_embd}, 0);
                b.e_value = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_VALUE, "weight", i), {e.width(), n_embd}, 0);
                b.e_hn    = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_H_NORM, "weight", i), {n_embd}, 0);
                b.e_kn    = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_K_NORM, "weight", i), {n_embd}, 0);
                b.e_vn    = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_V_NORM, "weight", i), {n_embd}, 0);
                b.e_conv  = create_tensor(tn(LLM_TENSOR_HNX_ENGRAM_CONV,   "weight", i), {e.kernel, n_embd}, 0);
            }
        }
    }

    struct graph : public llm_graph_context {
        const llama_model_hnx0xv4 & m;
        v4_input * in = nullptr;

        graph(const llama_model_hnx0xv4 & model, const llm_graph_params & params);

        ggml_tensor * rms(ggml_tensor * x, ggml_tensor * w) {
            return ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w);
        }
        ggml_tensor * swiglu(ggml_tensor * x, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) {
            ggml_tensor * g = ggml_silu(ctx0, build_lora_mm(gate, x));
            return build_lora_mm(down, ggml_mul(ctx0, g, build_lora_mm(up, x)));
        }
        // Rows [n, S] of a per-sequence row, starting at float `off`.
        ggml_tensor * part(ggml_tensor * rows, int64_t n, int64_t off) {
            return ggml_cont(ctx0, ggml_view_2d(ctx0, rows, n, rows->ne[1], rows->nb[1], off * sizeof(float)));
        }
        // Store [n, S] (any layout of n * S floats) into each sequence's cell at float `off`.
        void store(ggml_tensor * src, ggml_tensor * all, int64_t n_state, int64_t n, int64_t off, int64_t head, int64_t S) {
            const size_t row = (size_t) n_state * sizeof(float);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, src,
                ggml_view_2d(ctx0, all, n, S, row, head * row + off * sizeof(float))));
        }

        ggml_tensor * engram(const v4_block & b, ggml_tensor * x, ggml_tensor * rows, ggml_tensor * r_all,
                             int64_t head, int64_t Tn, int64_t S);
        ggml_tensor * gdn2(const v4_block & b, ggml_tensor * h, ggml_tensor * rows, ggml_tensor * r_all,
                           ggml_tensor * state, ggml_tensor * s_all, int64_t head, int64_t Tn, int64_t S);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<graph>(*this, params);
    }
};

ggml_tensor * llama_model_hnx0xv4::graph::engram(const v4_block & b, ggml_tensor * x, ggml_tensor * rows,
                                                 ggml_tensor * r_all, int64_t head, int64_t Tn, int64_t S) {
    const v4_engram & e = m.engrams[b.engram];
    const int64_t E = n_embd, nb = e.n_back(), span = e.span(), n_r = hparams.n_embd_r();
    ggml_tensor * fold = ggml_reshape_2d(ctx0, in->folded, Tn, S);
    ggml_tensor * hist = nb ? part(rows, nb, m.off_hist) : ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, S);
    ggml_tensor * args[2] = {hist, fold};
    ggml_tensor * ids = ggml_custom_4d(ctx0, GGML_TYPE_I32, e.n_tables(), Tn, S, 1, args, 2, hash_op,
                                       GGML_N_TASKS_MAX, const_cast<v4_engram *>(&e));
    ggml_tensor * emb = ggml_get_rows(ctx0, b.e_table, ggml_reshape_1d(ctx0, ids, e.n_tables() * Tn * S));
    emb = ggml_reshape_2d(ctx0, emb, e.width(), Tn * S);
    ggml_tensor * key   = build_lora_mm(b.e_key, emb);
    ggml_tensor * value = build_lora_mm(b.e_value, emb);
    ggml_tensor * score = ggml_sum_rows(ctx0, ggml_mul(ctx0, rms(x, b.e_hn), rms(key, b.e_kn)));
    score = ggml_scale(ctx0, score, 1.0f / std::sqrt((float) E));                         // [1, n_tokens]
    score = ggml_mul(ctx0, ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, score), 1e-6f, FLT_MAX)),
                     ggml_sgn(ctx0, score));
    ggml_tensor * gated = ggml_mul(ctx0, value, ggml_sigmoid(ctx0, score));               // [E, n_tokens]
    ggml_tensor * normed = ggml_reshape_3d(ctx0, rms(gated, b.e_vn), E, Tn, S);
    ggml_tensor * seq = normed;
    if (span) {
        ggml_tensor * tail = ggml_reshape_3d(ctx0, part(rows, span * E, m.off_engram), E, span, S);
        seq = ggml_concat(ctx0, tail, normed, 1);                                          // [E, span + Tn, S]
        store(ggml_view_3d(ctx0, seq, E, span, S, seq->nb[1], seq->nb[2], Tn * seq->nb[1]),
              r_all, n_r, span * E, m.off_engram, head, S);
    }
    ggml_tensor * wt = ggml_cont(ctx0, ggml_transpose(ctx0, b.e_conv));                  // [E, K]
    ggml_tensor * conv = nullptr;
    for (int64_t j = 0; j < e.kernel; ++j) {
        ggml_tensor * shifted = ggml_view_3d(ctx0, seq, E, Tn, S, seq->nb[1], seq->nb[2], j * e.dilation * seq->nb[1]);
        ggml_tensor * term = ggml_mul(ctx0, ggml_cont(ctx0, shifted), ggml_view_1d(ctx0, wt, E, j * wt->nb[1]));
        conv = conv ? ggml_add(ctx0, conv, term) : term;
    }
    if (nb) {
        ggml_tensor * full = ggml_concat(ctx0, hist, fold, 0);                             // [nb + Tn, S]
        store(ggml_view_2d(ctx0, full, nb, S, full->nb[1], Tn * full->nb[0]), r_all, n_r, nb, m.off_hist, head, S);
    }
    return ggml_add(ctx0, ggml_silu(ctx0, ggml_reshape_2d(ctx0, conv, E, Tn * S)), gated);
}

ggml_tensor * llama_model_hnx0xv4::graph::gdn2(const v4_block & b, ggml_tensor * h, ggml_tensor * rows,
                                               ggml_tensor * r_all, ggml_tensor * state, ggml_tensor * s_all,
                                               int64_t head, int64_t Tn, int64_t S) {
    const int64_t H = m.H, D = m.D, I = m.inner(), K = m.K, n_tok = Tn * S;
    ggml_tensor * qkv = ggml_reshape_3d(ctx0, build_lora_mm(b.qkv, h), 3 * I, Tn, S);
    ggml_tensor * tail = ggml_reshape_3d(ctx0, part(rows, (K - 1) * 3 * I, 0), K - 1, 3 * I, S);
    ggml_tensor * conv_x = ggml_concat(ctx0, tail, ggml_transpose(ctx0, qkv), 0);          // [K-1+Tn, 3I, S]
    store(ggml_view_3d(ctx0, conv_x, K - 1, 3 * I, S, conv_x->nb[1], conv_x->nb[2], Tn * conv_x->nb[0]),
          r_all, hparams.n_embd_r(), (K - 1) * 3 * I, 0, head, S);
    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_x, b.conv));           // [3I, Tn, S]
    auto piece = [&](int64_t i) {
        ggml_tensor * v = ggml_view_3d(ctx0, mixed, I, Tn, S, mixed->nb[1], mixed->nb[2], i * I * sizeof(float));
        return ggml_reshape_4d(ctx0, ggml_cont(ctx0, v), D, H, Tn, S);
    };
    ggml_tensor * q = ggml_scale(ctx0, ggml_l2_norm(ctx0, piece(0), 1e-12f), 1.0f / std::sqrt((float) D));
    ggml_tensor * k = ggml_l2_norm(ctx0, piece(1), 1e-12f);
    ggml_tensor * v = piece(2);
    auto gate4 = [&](ggml_tensor * w) {
        return ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, build_lora_mm(w, h)), D, H, Tn, S);
    };
    ggml_tensor * erase = ggml_mul(ctx0, ggml_scale(ctx0, gate4(b.erase), m.erase_range), k);
    ggml_tensor * write = ggml_mul(ctx0, gate4(b.write), v);
    ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(b.alpha, h), b.dt));     // [I, n_tok]
    g = ggml_mul(ctx0, ggml_reshape_3d(ctx0, g, D, H, n_tok), ggml_reshape_2d(ctx0, b.a, 1, H));
    g = ggml_exp(ctx0, ggml_clamp(ctx0, g, m.decay_floor, FLT_MAX));
    g = ggml_reshape_4d(ctx0, g, D, H, Tn, S);
    ggml_tensor * s0 = ggml_view_2d(ctx0, state, H * D * D, S, state->nb[1], 0);
    ggml_tensor * args[6] = {ggml_cont(ctx0, q), ggml_cont(ctx0, k), ggml_cont(ctx0, write), ggml_cont(ctx0, erase),
                             ggml_cont(ctx0, g), s0};
    ggml_tensor * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, I, Tn + D, S, 1, args, 6, gdn2_op, GGML_N_TASKS_MAX, nullptr);
    store(ggml_view_2d(ctx0, out, H * D * D, S, out->nb[2], Tn * out->nb[1]), s_all, hparams.n_embd_s(),
          H * D * D, 0, head, S);
    ggml_tensor * o = ggml_cont(ctx0, ggml_view_3d(ctx0, out, I, Tn, S, out->nb[1], out->nb[2], 0));
    o = rms(ggml_reshape_3d(ctx0, o, D, H, n_tok), b.ssm_norm);
    o = ggml_mul(ctx0, ggml_reshape_2d(ctx0, o, I, n_tok), ggml_silu(ctx0, build_lora_mm(b.gate, h)));
    return build_lora_mm(b.ssm_out, o);
}

llama_model_hnx0xv4::graph::graph(const llama_model_hnx0xv4 & model, const llm_graph_params & params)
        : llm_graph_context(params), m(model) {
    if (cparams.n_rs_seq != 0) {
        throw std::runtime_error("hnx0xv4 does not support recurrent rollback (n_rs_seq); turn speculative decoding off");
    }
    GGML_ASSERT(ubatch.equal_seqs());
    const int64_t Tn = ubatch.n_seq_tokens, S = ubatch.n_seqs;

    auto owned = std::make_unique<v4_input>();
    in = owned.get();
    if (!m.engrams.empty()) {
        in->folded = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, Tn * S);
        ggml_set_input(in->folded);
        in->compress = &m.compress;
        in->pad = m.pad;
    }
    res->add_input(std::move(owned));

    ggml_tensor * x = build_inp_embd(m.tok_embd);
    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * pos = build_inp_pos();
    ggml_tensor * out_ids = build_inp_out_ids();
    auto * rs = inp->get_recr();
    const auto * mr = rs->mctx;
    const int64_t head = mr->get_head();
    const int64_t hd = hparams.n_embd_head_k();
    for (int il = 0; il < n_layer; ++il) {
        const v4_block & b = m.blocks[il];
        ggml_tensor * r_all = mr->get_r_l(il);
        ggml_tensor * s_all = mr->get_s_l(il);
        // Read each state once, before anything below writes it back.
        ggml_tensor * rows  = (b.gdn || b.engram >= 0) ? build_rs(rs, r_all, hparams.n_embd_r(), S) : nullptr;
        ggml_tensor * state = b.gdn ? build_rs(rs, s_all, hparams.n_embd_s(), S) : nullptr;
        if (b.engram >= 0) {
            x = ggml_add(ctx0, x, engram(b, x, rows, r_all, head, Tn, S));
        }
        ggml_tensor * h = rms(x, b.attn_norm);
        ggml_tensor * y;
        if (b.gdn) {
            y = gdn2(b, h, rows, r_all, state, s_all, head, Tn, S);
        } else {
            ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(b.wq, h), hd, hparams.n_head(il), Tn * S);
            ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(b.wk, h), hd, hparams.n_head_kv(il), Tn * S);
            ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(b.wv, h), hd, hparams.n_head_kv(il), Tn * S);
            q = build_rope(q, pos, il);
            k = build_rope(k, pos, il);
            y = v4_build_attn(*this, inp->get_attn(), b.wo, q, k, v, 1.0f / std::sqrt((float) hd), il, 0);
        }
        x = ggml_add(ctx0, x, y);
        h = rms(x, b.ffn_norm);
        ggml_tensor * f;
        if (b.gate_inp) {
            f = build_moe_ffn(h, b.gate_inp, b.up_exps, b.gate_exps, b.down_exps, nullptr,
                              hparams.n_expert, hparams.n_expert_used(il), LLM_FFN_SILU, true, 1.0f,
                              LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
            if (b.up_sh) f = ggml_add(ctx0, f, swiglu(h, b.gate_sh, b.up_sh, b.down_sh));
        } else {
            f = swiglu(h, b.ffn_gate, b.ffn_up, b.ffn_down);
        }
        x = ggml_add(ctx0, x, f);
        cb(x, "l_out", il);
    }
    if (out_ids) x = ggml_get_rows(ctx0, x, out_ids);
    x = rms(x, m.output_norm);
    cb(x, "result_norm", -1);
    res->t_embd = x;
    x = build_lora_mm(m.output, x);
    cb(x, "result_output", -1);
    res->t_logits = x;
    ggml_build_forward_expand(gf, x);
}

// -- hooks the patcher calls from llama-model.cpp --

llama_model * llama_hnx0xv4_new_model(const struct llama_model_params & params);

llama_model * llama_hnx0xv4_new_model(const struct llama_model_params & params) {
    return new llama_model_hnx0xv4(params);
}

// A sliding-window KV cache for the attention layers (masked as a standard window) and a
// recurrent row on every layer: the n-gram memory sits on attention layers too.
llama_memory_i * llama_hnx0xv4_create_memory(const llama_model & model, const llama_memory_params & params,
                                             const llama_cparams & cparams);

llama_memory_i * llama_hnx0xv4_create_memory(const llama_model & model, const llama_memory_params & params,
                                             const llama_cparams & cparams) {
    const llama_hparams & hp = model.hparams;
    return new llama_memory_hybrid(model, params.no_alloc, params.type_k, params.type_v, !cparams.flash_attn,
                                   cparams.n_ctx_seq, hp.n_swa, LLAMA_SWA_TYPE_STANDARD,
                                   GGML_TYPE_F32, GGML_TYPE_F32, std::max((uint32_t) 1, cparams.n_seq_max),
                                   cparams.n_seq_max, cparams.n_rs_seq, cparams.rs_replay, cparams.offload_kqv,
                                   cparams.kv_unified,
                                   [&hp](uint32_t il) { return !hp.is_recr(il); },
                                   [](uint32_t) { return true; });
}
