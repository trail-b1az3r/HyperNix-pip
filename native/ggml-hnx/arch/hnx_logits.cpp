// hnx_logits -- run token ids through a GGUF with libllama and write the logits.
//
//   hnx_logits MODEL.gguf OUT.f32 STEP ID [ID ...]
//
// Feeds the ids in ubatches of STEP tokens (the first ubatch is the prompt,
// the rest arrive as a chat's next tokens would), asks for the logits of every
// token, and writes them to OUT.f32 as n_tokens x n_vocab float32, in order.
// tests/quant/test_llama_hnx0xv3.py compares them with PyTorch's.

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s MODEL.gguf OUT.f32 STEP ID [ID ...]\n", argv[0]);
        return 2;
    }
    const int step = std::atoi(argv[3]);
    std::vector<llama_token> ids;
    for (int i = 4; i < argc; ++i) ids.push_back((llama_token) std::atoi(argv[i]));

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "could not load %s\n", argv[1]); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) ids.size() + 8;
    cp.n_batch = cp.n_ubatch = (uint32_t) (step > 0 ? step : ids.size());
    cp.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "could not make a context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out;
    llama_batch batch = llama_batch_init((int32_t) cp.n_batch, 0, 1);
    for (size_t at = 0; at < ids.size(); at += cp.n_batch) {
        const size_t n = std::min<size_t>(cp.n_batch, ids.size() - at);
        batch.n_tokens = (int32_t) n;
        for (size_t i = 0; i < n; ++i) {
            batch.token[i] = ids[at + i];
            batch.pos[i] = (llama_pos) (at + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed at %zu\n", at); return 1; }
        for (size_t i = 0; i < n; ++i) {
            const float * row = llama_get_logits_ith(ctx, (int32_t) i);
            out.insert(out.end(), row, row + n_vocab);
        }
    }
    FILE * f = std::fopen(argv[2], "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    std::fwrite(out.data(), sizeof(float), out.size(), f);
    std::fclose(f);
    std::printf("%zu %d\n", ids.size(), n_vocab);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
