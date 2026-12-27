#pragma once

#include "aether/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace aether {

// Zero-dependency Byte-Level BPE Tokenizer compatible with HuggingFace `tokenizer.json`
// (Llama-3, Qwen-2.5, GPT-2, Mistral BPE models) as well as programmatic vocab construction.
class BPETokenizer {
public:
    BPETokenizer() = default;

    // Loads a standard HuggingFace `tokenizer.json` file (parses model.vocab, model.merges,
    // and added_tokens without any third-party JSON dependency).
    StatusCode load_from_huggingface_json(const std::string& path);

    // Loads directly from raw HuggingFace `tokenizer.json` string content.
    StatusCode load_from_json_string(const std::string& json_text);

    // Programmatic initializer (useful for unit tests and embedded vocab bundles).
    StatusCode load_from_tables(const std::vector<std::string>& id_to_token,
                                const std::vector<std::pair<std::string, std::string>>& merges,
                                uint32_t bos_id = 1,
                                uint32_t eos_id = 2,
                                bool byte_level = true);

    std::vector<uint32_t> encode(const std::string& text, bool add_bos = false) const;
    std::string decode(const std::vector<uint32_t>& token_ids, bool skip_special_tokens = true) const;
    std::string decode_token(uint32_t token_id) const;

    // Raw piece string (decoded to raw bytes for grammar/FSM masking).
    const std::string& token_bytes(uint32_t token_id) const;

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_piece_.size()); }
    uint32_t bos_token_id() const noexcept { return bos_id_; }
    uint32_t eos_token_id() const noexcept { return eos_id_; }
    bool is_special_token(uint32_t token_id) const noexcept;
    bool is_loaded() const noexcept { return !id_to_piece_.empty(); }

private:
    static std::string bytes_to_gpt2_unicode(const std::string& raw_bytes);
    static std::string gpt2_unicode_to_bytes(const std::string& unicode_piece);
    static std::vector<std::string> split_utf8_chars(const std::string& s);

    std::vector<uint32_t> encode_segment(const std::string& segment) const;

    std::vector<std::string> id_to_piece_;       // Raw vocab piece (possibly GPT-2 byte-level unicode)
    std::vector<std::string> id_to_raw_bytes_;   // Decoded UTF-8 / raw byte text for each token
    std::unordered_map<std::string, uint32_t> piece_to_id_;
    std::unordered_map<std::string, uint32_t> special_to_id_;
    std::vector<std::string> special_tokens_sorted_; // Longest-first for greedy special matching
    std::unordered_map<uint64_t, uint32_t> merge_ranks_; // (id_a << 32 | id_b) -> rank
    uint32_t bos_id_ = 1;
    uint32_t eos_id_ = 2;
    bool byte_level_ = true;
};

} // namespace aether
