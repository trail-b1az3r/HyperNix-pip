// hnx0xv4_1.cpp -- HyperNix0xV4.1 and V4.1-MoE in llama.cpp.
//
// Copied into llama.cpp's src/models/ by tools/patch_llamacpp.py, which also
// registers the architecture ("hnx0xv4-1") and the hooks below. The Python
// side is hypernix/models/hnx0xv4_1.py (the model) and hnx0xv4_1_gguf.py (the
// file, format 2); tests/quant/test_llama_hnx0xv4_1.py checks this graph's
// logits against PyTorch's.
//
// V4.1 is V4 (Gated DeltaNet-2, n-gram memory, SwiGLU or experts) with two
// attention types in turn -- sliding-window attention and V3's Tidepool --
// V3's Keel memory on the Tidepool layers, and a looped core:
//
//     prelude blocks; e = rms(x) * inject_scale
//     n_loops times: h = h + e + loop_embd[pass]; core blocks
//     coda blocks
//
// and a block is
//
//     x += engram(x)                       (only at the n-gram memory's layers)
//     x += mixer(rms(x))                   GDN-2, sliding-window attention or Tidepool
//     x += mem_gate * keel(rms(x))         (Tidepool layers)
//     x += ffn(rms(x))                     SwiGLU, or routed + shared experts
//
// How a sequence is run: as hnx0xv3.cpp does. The token ids seen so far are
// the sequence's recurrent state (one float per token, up to the trained
// context), and each ubatch runs the whole model over history + new tokens,
// keeping the logits of the new ones. Every part then starts from its
// initial state (a zero DeltaNet state, padding for the n-gram history), so
// the result is PyTorch's full forward pass exactly; the cost of a token
// grows with the context. The TurboQuant cache is a PyTorch serving
// optimisation and is not used here (the arithmetic is the lossless one).

#include "models.h"

#include "gguf.h"
#include "llama-memory-recurrent.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Named, not anonymous, and distinct from hnx_v3/hnx_v4: see hnx0xv3.cpp.
namespace hnx_v41 {

constexpr float NEG = -1e30f;

enum kind_t : int { GDN = 0, SWA = 1, TIDE = 2 };

struct engram_t {
    std::vector<int64_t> orders;
    int64_t heads = 0, head_dim = 0, kernel = 0, dilation = 0, pad = 0;
    std::vector<int64_t> sizes, offsets, mult;

    int64_t n_back()   const { return orders.empty() ? 0 : orders.back() - 1; }
    int64_t span()     const { return (kernel - 1) * dilation; }
    int64_t n_tables() const { return (int64_t) sizes.size(); }
    int64_t width()    const { return n_tables() * head_dim; }
};

struct block_t {
    int kind = GDN;
    ggml_tensor * attn_norm = nullptr, * ffn_norm = nullptr;
    // Gated DeltaNet-2
    ggml_tensor * qkv = nullptr, * conv = nullptr, * erase = nullptr, * write = nullptr, * alpha = nullptr;
    ggml_tensor * dt = nullptr, * a = nullptr, * gate = nullptr, * ssm_norm = nullptr, * ssm_out = nullptr;
    // attention (both types)
    ggml_tensor * wq = nullptr, * wk = nullptr, * wv = nullptr, * wo = nullptr;
    // Tidepool + Keel
    ggml_tensor * salience = nullptr, * gamma = nullptr, * mem_gate = nullptr, * keel_norm = nullptr;
    ggml_tensor * slots = nullptr;
    ggml_tensor * read_q = nullptr, * read_k = nullptr, * read_v = nullptr, * read_o = nullptr;
    ggml_tensor * write_q = nullptr, * write_k = nullptr, * write_v = nullptr;
    ggml_tensor * persist_w = nullptr, * persist_b = nullptr;
    ggml_tensor * kgate_w = nullptr, * kgate_b = nullptr, * state_norm = nullptr;
    // feed-forward
    ggml_tensor * ffn_gate = nullptr, * ffn_up = nullptr, * ffn_down = nullptr;
    ggml_tensor * gate_inp = nullptr, * gate_exps = nullptr, * up_exps = nullptr, * down_exps = nullptr;
    ggml_tensor * gate_sh = nullptr, * up_sh = nullptr, * down_sh = nullptr;
    // n-gram memory
    int engram = -1;
    ggml_tensor * e_table = nullptr, * e_key = nullptr, * e_value = nullptr;
    ggml_tensor * e_hn = nullptr, * e_kn = nullptr, * e_vn = nullptr, * e_conv = nullptr;
};

// Host data for the graph's constant inputs, filled when the graph is built.
class input_t : public llm_graph_input_i {
public:
    ggml_tensor * tokens = nullptr;
    std::vector<std::pair<ggml_tensor *, std::vector<float>>>   f32;
    std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> i32;

    void set_input(const llama_ubatch * ub) override {
        GGML_ASSERT(ub->token && "hnx0xv4-1 takes token ids, not embeddings");
        ggml_backend_tensor_set(tokens, ub->token, 0, ub->n_tokens * sizeof(int32_t));
        for (auto & p : f32) ggml_backend_tensor_set(p.first, p.second.data(), 0, p.second.size() * sizeof(float));
        for (auto & p : i32) ggml_backend_tensor_set(p.first, p.second.data(), 0, p.second.size() * sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params &) override { return false; }
};

template <typename T> inline const T * at(const ggml_tensor * t, int64_t i1, int64_t i2 = 0, int64_t i3 = 0) {
    return (const T *) ((const char *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
}

// Gated DeltaNet-2, token by token (as hnx0xv4.cpp's gdn2_op).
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

// The n-gram hashing (as hnx0xv4.cpp's hash_op).
static void hash_op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    const engram_t & e = *(const engram_t *) userdata;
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
        if (required) throw std::runtime_error("hnx0xv4-1: missing " + key);
        return {};
    }
    if (gguf_get_kv_type(g, kid) != GGUF_TYPE_ARRAY) throw std::runtime_error("hnx0xv4-1: " + key + " is not an array");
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
        default: throw std::runtime_error("hnx0xv4-1: " + key + " has an unexpected element type");
    }
    return out;
}

} // namespace hnx_v41

using hnx_v41::block_t;
using hnx_v41::engram_t;
using hnx_v41::input_t;

struct llama_model_hnx0xv4_1 : public llama_model_base {
    explicit llama_model_hnx0xv4_1(const struct llama_model_params & params) : llama_model_base(params) {}

    // Gated DeltaNet-2
    int64_t H = 0, D = 0, K = 4;
    float   erase_range = 1.0f, decay_floor = -1.0f;
    int64_t n_shared_ff = 0;
    // attention
    uint32_t window = 256, chunk = 64;
    float    theta = 10000.0f;
    // Keel
    uint32_t n_slots = 16, slot_dim = 0;
    // looping
    uint32_t n_prelude = 0, n_core = 0, n_coda = 0, n_loops = 1, max_loops = 1;
    // n-gram memory
    std::vector<engram_t> engrams;
    std::vector<float>    compress;     // token id -> folded id, as floats (exact below 2^24)
    int32_t               pad = 0;
    std::vector<block_t>  blocks;

    int64_t inner() const { return H * D; }

    void load_arch_hparams(llama_model_loader & ml) override {
        const std::string a = llm_arch_name(arch);
        const gguf_context * g = ml.metadata;
        const uint32_t n_layer = hparams.n_layer();
        uint32_t format = 1;
        ml.get_key(a + ".format", format, false);
        if (format < 2) {
            throw std::runtime_error("hnx0xv4-1: this file predates the llama.cpp layout (format 1); "
                                     "export it again with a current hypernix (hnx brew export --format gguf)");
        }
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
        ml.get_key(LLM_KV_ROPE_FREQ_BASE, theta, false);
        ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, window);
        uint32_t u = 0;
        ml.get_key(LLM_KV_SSM_GROUP_COUNT, u);  H = u;
        ml.get_key(LLM_KV_SSM_STATE_SIZE, u);   D = u;
        ml.get_key(LLM_KV_SSM_CONV_KERNEL, u);  K = u;
        ml.get_key(a + ".gdn2.erase_range", erase_range, false);
        ml.get_key(a + ".gdn2.decay_floor", decay_floor, false);
        if (H <= 0 || D <= 0 || K < 2) throw std::runtime_error("hnx0xv4-1: bad Gated DeltaNet-2 sizes");
        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
        ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
        n_shared_ff = hparams.n_ff_shexp;
        ml.get_key(a + ".tidepool.chunk", chunk);
        ml.get_key(a + ".keel.slots", n_slots);
        ml.get_key(a + ".keel.slot_dim", slot_dim);
        ml.get_key(a + ".loop.prelude", n_prelude);
        ml.get_key(a + ".loop.core", n_core);
        ml.get_key(a + ".loop.coda", n_coda);
        ml.get_key(a + ".loop.count", n_loops);
        ml.get_key(a + ".loop.max", max_loops);
        if (n_prelude + n_core + n_coda != n_layer || n_loops < 1 || n_loops > max_loops) {
            throw std::runtime_error("hnx0xv4-1: prelude + core + coda != block_count, or a bad loop count");
        }
        if (chunk < 1 || window < 1) throw std::runtime_error("hnx0xv4-1: bad window or chunk");

        std::vector<int64_t> types = hnx_v41::read_ints(g, a + ".layer_types");
        if (types.size() != n_layer) throw std::runtime_error("hnx0xv4-1: layer_types does not match block_count");
        blocks.assign(n_layer, block_t{});
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (types[il] < 0 || types[il] > 2) throw std::runtime_error("hnx0xv4-1: unknown layer type");
            blocks[il].kind = (int) types[il];
        }

        std::vector<int64_t> layers = hnx_v41::read_ints(g, a + ".engram.layers", false);
        if (!layers.empty()) {
            std::vector<int64_t> orders = hnx_v41::read_ints(g, a + ".engram.orders");
            std::sort(orders.begin(), orders.end());
            std::vector<int64_t> sizes = hnx_v41::read_ints(g, a + ".engram.table_sizes");
            std::vector<int64_t> mult  = hnx_v41::read_ints(g, a + ".engram.multipliers");
            std::vector<int64_t> comp  = hnx_v41::read_ints(g, a + ".engram.compress");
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
                throw std::runtime_error("hnx0xv4-1: the n-gram memory metadata is inconsistent");
            }
            compress.assign(comp.begin(), comp.end());
            pad = (int32_t) p;
            for (size_t j = 0; j < layers.size(); ++j) {
                if (layers[j] < 0 || layers[j] >= (int64_t) n_layer) throw std::runtime_error("hnx0xv4-1: bad engram layer");
                engram_t e;
                e.orders = orders;
                e.heads = heads; e.head_dim = hd; e.kernel = kernel; e.dilation = dil; e.pad = pad;
                e.sizes.assign(sizes.begin() + j * n_tab, sizes.begin() + (j + 1) * n_tab);
                e.mult.assign(mult.begin() + j * n_max, mult.begin() + (j + 1) * n_max);
                int64_t off = 0;
                for (int64_t s : e.sizes) { e.offsets.push_back(off); off += s; }
                if (off > INT32_MAX) throw std::runtime_error("hnx0xv4-1: n-gram tables too large");
                blocks[layers[j]].engram = (int) engrams.size();
                engrams.push_back(std::move(e));
            }
        }
        // The recurrent state holds the token history (as hnx0xv3.cpp).
        hparams.ssm_d_conv  = hparams.n_ctx_train + 1;
        hparams.ssm_d_inner = 1;
        hparams.ssm_d_state = 1;
        hparams.ssm_n_group = 0;
        type = LLM_TYPE_UNKNOWN;
    }

    void load_arch_tensors(llama_model_loader &) override {
        LLAMA_LOAD_LOCALS;
        const int64_t I = inner();
        const int64_t hd = n_embd_head_k;
        const int64_t ds = slot_dim, S = n_slots;
        tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
        output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
        output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
        if (output == nullptr) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
        }
        const int64_t n_exp = hparams.n_expert, ff_exp = hparams.n_ff_exp();
        for (int i = 0; i < n_layer; ++i) {
            auto & b = blocks[i];
            b.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
            b.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), {n_embd}, 0);
            if (b.kind == hnx_v41::GDN) {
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
            if (b.kind == hnx_v41::TIDE) {
                b.salience  = create_tensor(tn(LLM_TENSOR_HNX_TP_SALIENCE, i), {hd, n_head_kv}, 0);
                b.gamma     = create_tensor(tn(LLM_TENSOR_HNX_TP_GAMMA,    i), {n_head}, 0);
                b.mem_gate  = create_tensor(tn(LLM_TENSOR_HNX_RES_GATE2,   i), {n_embd}, 0);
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
                const engram_t & e = engrams[b.engram];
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
        inject_norm  = create_tensor(tn(LLM_TENSOR_HNX_INJECT_NORM, "weight"), {n_embd}, 0);
        inject_scale = create_tensor(tn(LLM_TENSOR_HNX_INJECT_SCALE), {n_embd}, 0);
        loop_embd    = create_tensor(tn(LLM_TENSOR_HNX_LOOP_EMBD), {n_embd, (int64_t) max_loops}, 0);
    }

    ggml_tensor * inject_norm  = nullptr;
    ggml_tensor * inject_scale = nullptr;
    ggml_tensor * loop_embd    = nullptr;

    struct graph : public llm_graph_context {
        const llama_model_hnx0xv4_1 & m;
        input_t * in = nullptr;
        ggml_tensor * compress_t = nullptr;     // [1, n_vocab]: folded id per token

        graph(const llama_model_hnx0xv4_1 & model, const llm_graph_params & params);

        ggml_tensor * constant(std::vector<float> data, int64_t ne0, int64_t ne1 = 1) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ne0, ne1);
            ggml_set_input(t);
            in->f32.emplace_back(t, std::move(data));
            return t;
        }
        ggml_tensor * zeros(int64_t ne0, int64_t ne1 = 1) {
            return constant(std::vector<float>((size_t) (ne0 * ne1), 0.0f), ne0, ne1);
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
        ggml_tensor * swiglu(ggml_tensor * x, ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) {
            ggml_tensor * g = ggml_silu(ctx0, ggml_mul_mat(ctx0, gate, x));
            return ggml_mul_mat(ctx0, down, ggml_mul(ctx0, g, ggml_mul_mat(ctx0, up, x)));
        }
        ggml_tensor * concat_all(std::vector<ggml_tensor *> parts, int dim) {
            while (parts.size() > 1) {
                std::vector<ggml_tensor *> next;
                for (size_t i = 0; i + 1 < parts.size(); i += 2) next.push_back(ggml_concat(ctx0, parts[i], parts[i + 1], dim));
                if (parts.size() % 2) next.push_back(parts.back());
                parts.swap(next);
            }
            return parts[0];
        }

        ggml_tensor * engram(const block_t & b, ggml_tensor * x, ggml_tensor * fold, int64_t T);
        ggml_tensor * gdn2(const block_t & b, ggml_tensor * h, int64_t T);
        ggml_tensor * attention(const block_t & b, ggml_tensor * x, ggml_tensor * pos, int64_t T);
        ggml_tensor * keel(const block_t & b, ggml_tensor * x, int64_t T);
        ggml_tensor * block(int il, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * fold, int64_t T);
        ggml_tensor * forward(ggml_tensor * ids, int64_t T);
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<graph>(*this, params);
    }
};

// -- the n-gram memory, over the whole sequence from a padding history --

ggml_tensor * llama_model_hnx0xv4_1::graph::engram(const block_t & b, ggml_tensor * x, ggml_tensor * fold, int64_t T) {
    const engram_t & e = m.engrams[b.engram];
    const int64_t E = n_embd, nb = e.n_back(), span = e.span();
    ggml_tensor * hist = zeros(std::max<int64_t>(1, nb), 1);          // the folded id of padding, minus pad: 0
    ggml_tensor * args[2] = {hist, fold};
    ggml_tensor * ids = ggml_custom_4d(ctx0, GGML_TYPE_I32, e.n_tables(), T, 1, 1, args, 2, hnx_v41::hash_op,
                                       GGML_N_TASKS_MAX, const_cast<engram_t *>(&e));
    ggml_tensor * emb = ggml_get_rows(ctx0, b.e_table, ggml_reshape_1d(ctx0, ids, e.n_tables() * T));
    emb = ggml_reshape_2d(ctx0, emb, e.width(), T);
    ggml_tensor * key   = ggml_mul_mat(ctx0, b.e_key, emb);
    ggml_tensor * value = ggml_mul_mat(ctx0, b.e_value, emb);
    ggml_tensor * score = ggml_sum_rows(ctx0, ggml_mul(ctx0, rms(x, b.e_hn), rms(key, b.e_kn)));
    score = ggml_scale(ctx0, score, 1.0f / std::sqrt((float) E));
    score = ggml_mul(ctx0, ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, score), 1e-6f, FLT_MAX)),
                     ggml_sgn(ctx0, score));
    ggml_tensor * gated = ggml_mul(ctx0, value, ggml_sigmoid(ctx0, score));               // [E, T]
    ggml_tensor * seq = rms(gated, b.e_vn);
    if (span) seq = ggml_concat(ctx0, zeros(E, span), seq, 1);                             // [E, span + T]
    ggml_tensor * wt = ggml_cont(ctx0, ggml_transpose(ctx0, b.e_conv));                  // [E, K]
    ggml_tensor * conv = nullptr;
    for (int64_t j = 0; j < e.kernel; ++j) {
        ggml_tensor * shifted = ggml_view_2d(ctx0, seq, E, T, seq->nb[1], j * e.dilation * seq->nb[1]);
        ggml_tensor * term = ggml_mul(ctx0, ggml_cont(ctx0, shifted), ggml_view_1d(ctx0, wt, E, j * wt->nb[1]));
        conv = conv ? ggml_add(ctx0, conv, term) : term;
    }
    return ggml_add(ctx0, ggml_silu(ctx0, conv), gated);
}

// -- Gated DeltaNet-2 over the whole sequence, from a zero state --

ggml_tensor * llama_model_hnx0xv4_1::graph::gdn2(const block_t & b, ggml_tensor * h, int64_t T) {
    const int64_t H = m.H, D = m.D, I = m.inner(), K = m.K;
    ggml_tensor * qkv = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.qkv, h), 3 * I, T, 1);  // [3I, T, 1]
    ggml_tensor * tail = ggml_reshape_3d(ctx0, zeros((K - 1) * 3 * I), K - 1, 3 * I, 1);
    ggml_tensor * conv_x = ggml_concat(ctx0, tail, ggml_transpose(ctx0, qkv), 0);         // [K-1+T, 3I, 1]
    ggml_tensor * mixed = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_x, b.conv));           // [3I, T, 1]
    auto piece = [&](int64_t i) {
        ggml_tensor * v = ggml_view_3d(ctx0, mixed, I, T, 1, mixed->nb[1], mixed->nb[2], i * I * sizeof(float));
        return ggml_reshape_4d(ctx0, ggml_cont(ctx0, v), D, H, T, 1);
    };
    ggml_tensor * q = ggml_scale(ctx0, ggml_l2_norm(ctx0, piece(0), 1e-12f), 1.0f / std::sqrt((float) D));
    ggml_tensor * k = ggml_l2_norm(ctx0, piece(1), 1e-12f);
    ggml_tensor * v = piece(2);
    auto gate4 = [&](ggml_tensor * w) {
        return ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, ggml_mul_mat(ctx0, w, h)), D, H, T, 1);
    };
    ggml_tensor * erase = ggml_mul(ctx0, ggml_scale(ctx0, gate4(b.erase), m.erase_range), k);
    ggml_tensor * write = ggml_mul(ctx0, gate4(b.write), v);
    ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, b.alpha, h), b.dt));   // [I, T]
    g = ggml_mul(ctx0, ggml_reshape_3d(ctx0, g, D, H, T), ggml_reshape_2d(ctx0, b.a, 1, H));
    g = ggml_exp(ctx0, ggml_clamp(ctx0, g, m.decay_floor, FLT_MAX));
    g = ggml_reshape_4d(ctx0, g, D, H, T, 1);
    ggml_tensor * s0 = zeros(H * D * D, 1);
    ggml_tensor * args[6] = {ggml_cont(ctx0, q), ggml_cont(ctx0, k), ggml_cont(ctx0, write), ggml_cont(ctx0, erase),
                             ggml_cont(ctx0, g), s0};
    ggml_tensor * out = ggml_custom_4d(ctx0, GGML_TYPE_F32, I, T + D, 1, 1, args, 6, hnx_v41::gdn2_op,
                                       GGML_N_TASKS_MAX, nullptr);
    ggml_tensor * o = ggml_cont(ctx0, ggml_view_2d(ctx0, out, I, T, out->nb[1], 0));
    o = rms(ggml_reshape_3d(ctx0, o, D, H, T), b.ssm_norm);
    o = ggml_mul(ctx0, ggml_reshape_2d(ctx0, o, I, T), ggml_silu(ctx0, ggml_mul_mat(ctx0, b.gate, h)));
    return ggml_mul_mat(ctx0, b.ssm_out, o);
}

// -- attention: the exact local window, plus (Tidepool) salience-pooled chunk summaries --
//
// Sliding-window layers rotate adjacent pairs (V4); Tidepool rotates halves (V3).

ggml_tensor * llama_model_hnx0xv4_1::graph::attention(const block_t & b, ggml_tensor * x, ggml_tensor * pos, int64_t T) {
    const bool tide = b.kind == hnx_v41::TIDE;
    const int64_t H = n_head, KV = n_head_kv, D = n_embd_head_k, group = H / KV;
    const int64_t W = m.window, C = m.chunk;
    const float scale = 1.0f / std::sqrt((float) D);
    const int mode = tide ? GGML_ROPE_TYPE_NEOX : 0;

    ggml_tensor * q = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wq, x), D, H, T);
    ggml_tensor * k = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wk, x), D, KV, T);
    ggml_tensor * v = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, b.wv, x), D, KV, T);
    ggml_tensor * qr = ggml_rope_ext(ctx0, q, pos, nullptr, D, mode, 0, m.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * kr = ggml_rope_ext(ctx0, k, pos, nullptr, D, mode, 0, m.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * qp = ggml_cont(ctx0, ggml_permute(ctx0, qr, 0, 2, 1, 3));   // [D, T, H]
    ggml_tensor * kp = ggml_cont(ctx0, ggml_permute(ctx0, kr, 0, 2, 1, 3));   // [D, T, KV]
    ggml_tensor * vt = ggml_cont(ctx0, ggml_permute(ctx0, v,  1, 2, 0, 3));   // [T, D, KV]

    const int64_t n = tide ? T / C : 0;
    ggml_tensor * ksum = nullptr, * vsumT = nullptr, * bias = nullptr, * qu = nullptr;
    if (n > 0) {
        qu = ggml_cont(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3));
        ggml_tensor * u  = ggml_reshape_3d(ctx0, b.salience, D, KV, 1);
        ggml_tensor * s  = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, u));
        s = ggml_reshape_2d(ctx0, s, KV, T);
        s = ggml_view_2d(ctx0, s, KV, n * C, s->nb[1], 0);
        s = ggml_cont(ctx0, ggml_transpose(ctx0, s));
        ggml_tensor * smax = ggml_pool_1d(ctx0, s, GGML_OP_POOL_MAX, C, C, 0);
        ggml_tensor * s3   = ggml_reshape_3d(ctx0, s, C, n, KV);
        ggml_tensor * m3   = ggml_reshape_3d(ctx0, smax, 1, n, KV);
        ggml_tensor * lse  = ggml_sum_rows(ctx0, ggml_exp(ctx0, ggml_sub(ctx0, s3, m3)));
        lse = ggml_add(ctx0, ggml_log(ctx0, lse), m3);
        lse = ggml_scale_bias(ctx0, lse, 1.0f, -std::log((float) C));
        ggml_tensor * a = ggml_reshape_4d(ctx0, ggml_soft_max(ctx0, s3), C, 1, n, KV);
        auto pool = [&](ggml_tensor * t) {
            ggml_tensor * c = ggml_view_3d(ctx0, t, D, KV, n * C, t->nb[1], t->nb[2], 0);
            c = ggml_reshape_4d(ctx0, ggml_cont(ctx0, c), D, KV, C, n);
            c = ggml_cont(ctx0, ggml_permute(ctx0, c, 1, 3, 0, 2));
            return ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, c, a), D, n, KV);
        };
        ksum  = pool(k);
        vsumT = ggml_cont(ctx0, ggml_permute(ctx0, pool(v), 1, 0, 2, 3));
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
                lm[(size_t) (i * Lk + j)] = (kj <= qi && kj > qi - W) ? 0.0f : hnx_v41::NEG;
            }
        }
        ggml_tensor * qb = ggml_view_3d(ctx0, qp, D, nb, H, qp->nb[1], qp->nb[2], a0 * qp->nb[1]);
        ggml_tensor * kb = ggml_view_3d(ctx0, kp, D, Lk, KV, kp->nb[1], kp->nb[2], k0 * kp->nb[1]);
        ggml_tensor * sc = ggml_scale(ctx0, ggml_mul_mat(ctx0, kb, qb), scale);
        sc = ggml_add(ctx0, sc, constant(std::move(lm), Lk, nb));
        bool far = false;
        std::vector<float> fm;
        if (n > 0) {
            fm.assign((size_t) (n * nb), hnx_v41::NEG);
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
            ggml_tensor * fs = ggml_scale(ctx0, ggml_mul_mat(ctx0, ksum, qub), scale);
            fs = ggml_add(ctx0, ggml_add(ctx0, fs, bias), constant(std::move(fm), n, nb));
            w = ggml_soft_max(ctx0, ggml_concat(ctx0, sc, fs, 0));
        } else {
            w = ggml_soft_max(ctx0, sc);
        }
        ggml_tensor * wl = far ? ggml_cont(ctx0, ggml_view_3d(ctx0, w, Lk, nb, H, w->nb[1], w->nb[2], 0)) : w;
        ggml_tensor * vb = ggml_view_3d(ctx0, vt, Lk, D, KV, vt->nb[1], vt->nb[2], k0 * vt->nb[0]);
        ggml_tensor * ob = ggml_mul_mat(ctx0, ggml_cont(ctx0, vb), wl);
        if (far) {
            ggml_tensor * wf = ggml_cont(ctx0, ggml_view_3d(ctx0, w, n, nb, H, w->nb[1], w->nb[2], Lk * w->nb[0]));
            ob = ggml_add(ctx0, ob, ggml_mul_mat(ctx0, vsumT, wf));
        }
        outs.push_back(ob);
    }
    ggml_tensor * o = concat_all(outs, 1);
    o = ggml_cont(ctx0, ggml_permute(ctx0, o, 0, 2, 1, 3));
    return ggml_mul_mat(ctx0, b.wo, ggml_reshape_2d(ctx0, o, D * H, T));
}

// -- Keel: a few slots, read by every token, rewritten after each complete chunk --

ggml_tensor * llama_model_hnx0xv4_1::graph::keel(const block_t & b, ggml_tensor * x, int64_t T) {
    const int64_t ds = m.slot_dim, C = m.chunk;
    const float scale = 1.0f / std::sqrt((float) ds);
    ggml_tensor * q_all  = ggml_mul_mat(ctx0, b.read_q,  x);
    ggml_tensor * wk_all = ggml_mul_mat(ctx0, b.write_k, x);
    ggml_tensor * wvT    = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, b.write_v, x)));
    ggml_tensor * z      = ggml_add(ctx0, ggml_mul_mat(ctx0, b.persist_w, x), b.persist_b);
    ggml_tensor * logp   = ggml_neg(ctx0, ggml_softplus(ctx0, ggml_neg(ctx0, z)));
    logp = ggml_reshape_2d(ctx0, logp, T, 1);
    ggml_tensor * s = b.slots;
    std::vector<ggml_tensor *> outs;
    for (int64_t a0 = 0; a0 < T; a0 += C) {
        const int64_t Lc = std::min(C, T - a0);
        ggml_tensor * rk  = ggml_mul_mat(ctx0, b.read_k, s);
        ggml_tensor * rvT = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, b.read_v, s)));
        ggml_tensor * qc  = ggml_view_2d(ctx0, q_all, ds, Lc, q_all->nb[1], a0 * q_all->nb[1]);
        ggml_tensor * att = ggml_soft_max(ctx0, ggml_scale(ctx0, ggml_mul_mat(ctx0, rk, qc), scale));
        outs.push_back(ggml_mul_mat(ctx0, rvT, att));
        if (Lc == C) {
            ggml_tensor * wq  = ggml_mul_mat(ctx0, b.write_q, s);
            ggml_tensor * wkc = ggml_view_2d(ctx0, wk_all, ds, C, wk_all->nb[1], a0 * wk_all->nb[1]);
            ggml_tensor * wl  = ggml_scale(ctx0, ggml_mul_mat(ctx0, wkc, wq), scale);
            ggml_tensor * lp  = ggml_view_2d(ctx0, logp, C, 1, logp->nb[1], a0 * logp->nb[0]);
            wl = ggml_soft_max(ctx0, ggml_add(ctx0, wl, lp));
            ggml_tensor * wvc = ggml_view_2d(ctx0, wvT, C, ds, wvT->nb[1], a0 * wvT->nb[0]);
            ggml_tensor * wr  = ggml_mul_mat(ctx0, ggml_cont(ctx0, wvc), wl);
            ggml_tensor * g   = ggml_sigmoid(ctx0, ggml_add(ctx0,
                                    ggml_mul_mat(ctx0, b.kgate_w, ggml_concat(ctx0, s, wr, 0)), b.kgate_b));
            s = rms(ggml_add(ctx0, wr, ggml_mul(ctx0, g, ggml_sub(ctx0, s, wr))), b.state_norm);
        }
    }
    return ggml_mul_mat(ctx0, b.read_o, concat_all(outs, 1));
}

ggml_tensor * llama_model_hnx0xv4_1::graph::block(int il, ggml_tensor * x, ggml_tensor * pos, ggml_tensor * fold, int64_t T) {
    const block_t & b = m.blocks[il];
    if (b.engram >= 0) x = ggml_add(ctx0, x, engram(b, x, fold, T));
    ggml_tensor * h = rms(x, b.attn_norm);
    x = ggml_add(ctx0, x, b.kind == hnx_v41::GDN ? gdn2(b, h, T) : attention(b, h, pos, T));
    if (b.kind == hnx_v41::TIDE) {
        x = ggml_add(ctx0, x, ggml_mul(ctx0, keel(b, rms(x, b.keel_norm), T), b.mem_gate));
    }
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
    return ggml_add(ctx0, x, f);
}

ggml_tensor * llama_model_hnx0xv4_1::graph::forward(ggml_tensor * ids, int64_t T) {
    ggml_tensor * pos = positions(T);
    ggml_tensor * fold = nullptr;
    if (compress_t) {
        // Folded ids minus the padding's, as the n-gram hashing reads them.
        fold = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, compress_t, ids), T, 1);
        fold = ggml_scale_bias(ctx0, fold, 1.0f, -(float) m.pad);
    }
    ggml_tensor * x = ggml_get_rows(ctx0, m.tok_embd, ids);
    int il = 0;
    for (uint32_t p = 0; p < m.n_prelude; ++p, ++il) x = block(il, x, pos, fold, T);
    ggml_tensor * e = ggml_mul(ctx0, rms(x, m.inject_norm), m.inject_scale);
    const int core0 = il;
    ggml_tensor * h = x;
    for (uint32_t pass = 0; pass < m.n_loops; ++pass) {
        ggml_tensor * le = ggml_view_1d(ctx0, m.loop_embd, n_embd, pass * m.loop_embd->nb[1]);
        h = ggml_add(ctx0, ggml_add(ctx0, h, e), le);
        for (uint32_t c = 0; c < m.n_core; ++c) h = block(core0 + (int) c, h, pos, fold, T);
    }
    il = core0 + (int) m.n_core;
    for (uint32_t c = 0; c < m.n_coda; ++c, ++il) h = block(il, h, pos, fold, T);
    return h;
}

llama_model_hnx0xv4_1::graph::graph(const llama_model_hnx0xv4_1 & model, const llm_graph_params & params)
        : llm_graph_context(params), m(model) {
    auto owned = std::make_unique<input_t>();
    in = owned.get();
    in->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(in->tokens);
    res->t_inp_tokens = in->tokens;
    res->add_input(std::move(owned));
    if (!m.engrams.empty()) {
        compress_t = constant(m.compress, 1, (int64_t) m.compress.size());
    }

    auto * rs_inp = build_rs_inp();
    const auto * mctx_cur = rs_inp->mctx;
    const int64_t n_seqs = ubatch.n_seqs, n_seq_tokens = ubatch.n_seq_tokens;
    GGML_ASSERT(ubatch.equal_seqs());
    const int64_t Hs = hparams.n_ctx_train;
    GGML_ASSERT(n_seq_tokens <= Hs && "hnx0xv4-1: a ubatch longer than the trained context");

    ggml_tensor * hist_all = mctx_cur->get_r_l(0);
    ggml_tensor * hist = ggml_reshape_2d(ctx0, build_rs(rs_inp, hist_all, hparams.n_embd_r(), n_seqs), Hs, n_seqs);
    ggml_tensor * ids_f = ggml_reshape_2d(ctx0, ggml_cast(ctx0, in->tokens, GGML_TYPE_F32), n_seq_tokens, n_seqs);
    ggml_tensor * full = ggml_concat(ctx0, hist, ids_f, 0);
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
    ggml_tensor * cur = ggml_cont(ctx0, concat_all(rows, 1));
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

llama_model * llama_hnx0xv4_1_new_model(const struct llama_model_params & params);
uint32_t llama_hnx0xv4_1_graph_max_nodes(const llama_model & model, uint32_t n_ctx, uint32_t n_seq_max);

llama_model * llama_hnx0xv4_1_new_model(const struct llama_model_params & params) {
    return new llama_model_hnx0xv4_1(params);
}

uint32_t llama_hnx0xv4_1_graph_max_nodes(const llama_model & model, uint32_t n_ctx, uint32_t n_seq_max) {
    const auto * mm = dynamic_cast<const llama_model_hnx0xv4_1 *>(&model);
    if (mm == nullptr) return 0;
    const uint64_t ctx    = std::min<uint64_t>(n_ctx ? n_ctx : mm->hparams.n_ctx_train, mm->hparams.n_ctx_train);
    const uint64_t chunks = ctx / std::max<uint32_t>(1, mm->chunk) + 2;
    const uint64_t calls  = mm->blocks.size() + (uint64_t) mm->n_core * (mm->n_loops - 1);
    const uint64_t per_call = 512 + chunks * 200;
    const uint64_t total = 4096 + calls * per_call * std::max<uint32_t>(1, n_seq_max);
    return (uint32_t) std::min<uint64_t>(total, 1u << 26);
}
