#pragma once
// Datasets for retrieval: documents in, chunks and embeddings stored, the best chunks out.

#include "context.hpp"
#include "runtime.hpp"

#include <map>
#include <mutex>
#include <thread>

namespace hnxlab {

// Plain text from a file: text and code as they are, HTML without tags, PDF through pdftotext.
std::string extract_text(const fs::path &path);
// Chunks of about *size* characters, broken at paragraph or sentence ends, *overlap* repeated.
std::vector<std::string> chunk_text(const std::string &text, size_t size, size_t overlap);
// Lexical score of *text* for *query* (term overlap weighted by rarity), for datasets with no embedding model.
double keyword_score(const std::string &query, const std::string &text);

class Rag {
public:
    Rag(Context &ctx, Runtimes &runtimes) : ctx_(ctx), runtimes_(runtimes) {}
    ~Rag();

    json datasets() const;
    json create(const json &args);       // {name, description, embed_model, chunk_chars, overlap_chars}
    json update(const json &args);
    void remove(int64_t id);
    json documents(int64_t dataset) const;
    void remove_document(int64_t id);
    // Adds files (or every supported file in folders) and embeds them in the background.
    json ingest(int64_t dataset, const std::vector<std::string> &paths);
    // The k best chunks over *datasets* for *query*.
    json search(const std::vector<int64_t> &datasets, const std::string &query, int k);

    // Embeddings from the runtime serving *model*, loaded (as an embedding model) if it is not.
    std::vector<std::vector<float>> embed(const std::string &model, const std::vector<std::string> &texts);

private:
    Context &ctx_;
    Runtimes &runtimes_;
    std::mutex mu_;
    std::vector<std::thread> jobs_;
    void ingest_one(int64_t dataset, int64_t doc, const fs::path &path);
};

}  // namespace hnxlab
