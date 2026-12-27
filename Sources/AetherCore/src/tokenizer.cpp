#include "aether/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>

namespace aether {

namespace {

// Standard GPT-2 / Llama-3 / Qwen-2.5 reversible byte <-> Unicode codepoint mapping.
struct ByteUnicodeTable {
    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    ByteUnicodeTable() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;

        uint32_t extra_cp = 256;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra_cp++;
            append_utf8(byte_to_utf8[b], cp);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }
};

const ByteUnicodeTable& byte_unicode_table() {
    static const ByteUnicodeTable kTable;
    return kTable;
}

uint32_t decode_utf8_cp(const std::string& s, std::size_t& pos) {
    const uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if ((c0 & 0x80) == 0) {
        ++pos;
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((c0 & 0x0F) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((c0 & 0x07) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3F) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3F) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return c0;
}

// Minimal recursive-descent JSON reader tailored for HuggingFace `tokenizer.json`.
class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& src) : s_(src) {}

    void skip_ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\r' || s_[p_] == '\n')) {
            ++p_;
        }
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < s_.size() && s_[p_] == c) {
            ++p_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= s_.size() || s_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) return false;
                char esc = s_[p_++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p_ + 4 > s_.size()) return false;
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[p_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else return false;
                        }
                        ByteUnicodeTable::append_utf8(out, cp);
                        break;
                    }
                    default:
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint(uint32_t& out) {
        skip_ws();
        if (p_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[p_]))) return false;
        uint64_t val = 0;
        while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) {
            val = val * 10 + static_cast<uint64_t>(s_[p_++] - '0');
        }
        out = static_cast<uint32_t>(val);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (s_.compare(p_, 4, "true") == 0) {
            p_ += 4;
            out = true;
            return true;
        }
        if (s_.compare(p_, 5, "false") == 0) {
            p_ += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (p_ >= s_.size()) return false;
        char c = s_[p_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (s_.compare(p_, 4, "true") == 0) { p_ += 4; return true; }
        if (s_.compare(p_, 5, "false") == 0) { p_ += 5; return true; }
        if (s_.compare(p_, 4, "null") == 0) { p_ += 4; return true; }
        // Number
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() &&
                   (std::isdigit(static_cast<unsigned char>(s_[p_])) ||
                    s_[p_] == '.' || s_[p_] == 'e' || s_[p_] == 'E' ||
                    s_[p_] == '+' || s_[p_] == '-')) {
                ++p_;
            }
            return true;
        }
        return false;
    }

    char peek() {
        skip_ws();
        return p_ < s_.size() ? s_[p_] : '\0';
    }

private:
    const std::string& s_;
    std::size_t p_ = 0;
};

} // namespace

std::string BPETokenizer::bytes_to_gpt2_unicode(const std::string& raw_bytes) {
    const auto& tbl = byte_unicode_table();
    std::string out;
    out.reserve(raw_bytes.size() * 2);
    for (unsigned char b : raw_bytes) {
        out += tbl.byte_to_utf8[b];
    }
    return out;
}

std::string BPETokenizer::gpt2_unicode_to_bytes(const std::string& unicode_piece) {
    const auto& tbl = byte_unicode_table();
    std::string out;
    out.reserve(unicode_piece.size());
    std::size_t pos = 0;
    while (pos < unicode_piece.size()) {
        const std::size_t start = pos;
        const uint32_t cp = decode_utf8_cp(unicode_piece, pos);
        auto it = tbl.cp_to_byte.find(cp);
        if (it != tbl.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            // Preserve unmapped characters (e.g., direct UTF-8 or SentencePiece metaspace ▁)
            if (cp == 0x2581) { // '▁' SentencePiece space marker
                out.push_back(' ');
            } else {
                out.append(unicode_piece.data() + start, pos - start);
            }
        }
    }
    return out;
}

std::vector<std::string> BPETokenizer::split_utf8_chars(const std::string& s) {
    std::vector<std::string> chars;
    std::size_t pos = 0;
    while (pos < s.size()) {
        const std::size_t start = pos;
        (void)decode_utf8_cp(s, pos);
        chars.emplace_back(s.data() + start, pos - start);
    }
    return chars;
}

StatusCode BPETokenizer::load_from_huggingface_json(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        return StatusCode::IOError;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return load_from_json_string(ss.str());
}

StatusCode BPETokenizer::load_from_json_string(const std::string& json_text) {
    MiniJsonParser parser(json_text);
    if (!parser.consume('{')) {
        return StatusCode::FormatError;
    }

    std::unordered_map<uint32_t, std::string> vocab_by_id;
    std::vector<std::pair<std::string, std::string>> merges;
    std::unordered_map<std::string, uint32_t> specials;
    uint32_t max_id = 0;
    bool detected_byte_level = true;

    if (parser.peek() != '}') {
        while (true) {
            std::string key;
            if (!parser.parse_string(key) || !parser.consume(':')) {
                return StatusCode::FormatError;
            }

            if (key == "added_tokens") {
                if (!parser.consume('[')) return StatusCode::FormatError;
                if (parser.peek() != ']') {
                    while (true) {
                        if (!parser.consume('{')) return StatusCode::FormatError;
                        uint32_t tok_id = 0;
                        std::string content;
                        bool is_special = false;
                        bool has_id = false;
                        if (parser.peek() != '}') {
                            while (true) {
                                std::string ak;
                                if (!parser.parse_string(ak) || !parser.consume(':')) {
                                    return StatusCode::FormatError;
                                }
                                if (ak == "id") {
                                    if (!parser.parse_uint(tok_id)) return StatusCode::FormatError;
                                    has_id = true;
                                } else if (ak == "content") {
                                    if (!parser.parse_string(content)) return StatusCode::FormatError;
                                } else if (ak == "special") {
                                    if (!parser.parse_bool(is_special)) return StatusCode::FormatError;
                                } else {
                                    if (!parser.skip_value()) return StatusCode::FormatError;
                                }
                                if (parser.consume('}')) break;
                                if (!parser.consume(',')) return StatusCode::FormatError;
                            }
                        } else {
                            parser.consume('}');
                        }
                        if (has_id && !content.empty()) {
                            vocab_by_id[tok_id] = content;
                            max_id = std::max(max_id, tok_id);
                            if (is_special) {
                                specials[content] = tok_id;
                            }
                        }
                        if (parser.consume(']')) break;
                        if (!parser.consume(',')) return StatusCode::FormatError;
                    }
                } else {
                    parser.consume(']');
                }
            } else if (key == "model") {
                if (!parser.consume('{')) return StatusCode::FormatError;
                if (parser.peek() != '}') {
                    while (true) {
                        std::string mk;
                        if (!parser.parse_string(mk) || !parser.consume(':')) {
                            return StatusCode::FormatError;
                        }
                        if (mk == "vocab") {
                            if (!parser.consume('{')) return StatusCode::FormatError;
                            if (parser.peek() != '}') {
                                while (true) {
                                    std::string tok;
                                    uint32_t id = 0;
                                    if (!parser.parse_string(tok) || !parser.consume(':') ||
                                        !parser.parse_uint(id)) {
                                        return StatusCode::FormatError;
                                    }
                                    vocab_by_id[id] = tok;
                                    max_id = std::max(max_id, id);
                                    if (parser.consume('}')) break;
                                    if (!parser.consume(',')) return StatusCode::FormatError;
                                }
                            } else {
                                parser.consume('}');
                            }
                        } else if (mk == "merges") {
                            if (!parser.consume('[')) return StatusCode::FormatError;
                            if (parser.peek() != ']') {
                                while (true) {
                                    if (parser.peek() == '"') {
                                        std::string line;
                                        if (!parser.parse_string(line)) return StatusCode::FormatError;
                                        const auto sp = line.find(' ');
                                        if (sp != std::string::npos) {
                                            merges.emplace_back(line.substr(0, sp), line.substr(sp + 1));
                                        }
                                    } else if (parser.consume('[')) {
                                        // Newer HuggingFace tokenizers store merges as ["a", "b"] pairs
                                        std::string a, b;
                                        if (!parser.parse_string(a) || !parser.consume(',') ||
                                            !parser.parse_string(b) || !parser.consume(']')) {
                                            return StatusCode::FormatError;
                                        }
                                        merges.emplace_back(std::move(a), std::move(b));
                                    } else {
                                        return StatusCode::FormatError;
                                    }
                                    if (parser.consume(']')) break;
                                    if (!parser.consume(',')) return StatusCode::FormatError;
                                }
                            } else {
                                parser.consume(']');
                            }
                        } else {
                            if (!parser.skip_value()) return StatusCode::FormatError;
                        }
                        if (parser.consume('}')) break;
                        if (!parser.consume(',')) return StatusCode::FormatError;
                    }
                } else {
                    parser.consume('}');
                }
            } else if (key == "decoder") {
                // Keep byte_level true by default (standard for GPT-2/Llama-3/Qwen-2.5).
                if (!parser.skip_value()) return StatusCode::FormatError;
            } else {
                if (!parser.skip_value()) return StatusCode::FormatError;
            }

            if (parser.consume('}')) break;
            if (!parser.consume(',')) return StatusCode::FormatError;
        }
    }

    if (vocab_by_id.empty()) {
        return StatusCode::FormatError;
    }

    std::vector<std::string> table(static_cast<std::size_t>(max_id) + 1);
    for (const auto& [id, piece] : vocab_by_id) {
        table[id] = piece;
    }

    // Detect common BOS/EOS special tokens automatically.
    uint32_t bos = 1, eos = 2;
    for (const char* cand : {"<|begin_of_text|>", "<s>", "<bos>", "<|im_start|>"}) {
        auto it = specials.find(cand);
        if (it != specials.end()) { bos = it->second; break; }
    }
    for (const char* cand : {"<|end_of_text|>", "<|eot_id|>", "</s>", "<eos>", "<|im_end|>", "<|endoftext|>"}) {
        auto it = specials.find(cand);
        if (it != specials.end()) { eos = it->second; break; }
    }

    StatusCode st = load_from_tables(table, merges, bos, eos, detected_byte_level);
    if (st != StatusCode::Ok) return st;

    special_to_id_ = specials;
    special_tokens_sorted_.clear();
    for (const auto& [tok, id] : special_to_id_) {
        special_tokens_sorted_.push_back(tok);
        // Special tokens decode to empty/raw literal rather than byte-unicode mapped
        if (id < id_to_raw_bytes_.size()) {
            id_to_raw_bytes_[id] = tok;
        }
    }
    std::sort(special_tokens_sorted_.begin(), special_tokens_sorted_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    return StatusCode::Ok;
}

StatusCode BPETokenizer::load_from_tables(
    const std::vector<std::string>& id_to_token,
    const std::vector<std::pair<std::string, std::string>>& merges,
    uint32_t bos_id,
    uint32_t eos_id,
    bool byte_level) {
    if (id_to_token.empty()) {
        return StatusCode::InvalidArgument;
    }

    id_to_piece_ = id_to_token;
    id_to_raw_bytes_.resize(id_to_token.size());
    piece_to_id_.clear();
    piece_to_id_.reserve(id_to_token.size());
    special_to_id_.clear();
    special_tokens_sorted_.clear();
    merge_ranks_.clear();

    bos_id_ = bos_id;
    eos_id_ = eos_id;
    byte_level_ = byte_level;

    for (uint32_t id = 0; id < id_to_piece_.size(); ++id) {
        const auto& piece = id_to_piece_[id];
        if (!piece.empty()) {
            piece_to_id_[piece] = id;
            id_to_raw_bytes_[id] = byte_level_ ? gpt2_unicode_to_bytes(piece) : piece;
        }
    }

    for (uint32_t rank = 0; rank < merges.size(); ++rank) {
        auto ita = piece_to_id_.find(merges[rank].first);
        auto itb = piece_to_id_.find(merges[rank].second);
        if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
            const uint64_t pair_key =
                (static_cast<uint64_t>(ita->second) << 32) | static_cast<uint64_t>(itb->second);
            merge_ranks_[pair_key] = rank;
        }
    }

    return StatusCode::Ok;
}

bool BPETokenizer::is_special_token(uint32_t token_id) const noexcept {
    if (token_id == bos_id_ || token_id == eos_id_) return true;
    if (token_id >= id_to_piece_.size()) return false;
    return special_to_id_.find(id_to_piece_[token_id]) != special_to_id_.end();
}

std::vector<uint32_t> BPETokenizer::encode_segment(const std::string& segment) const {
    if (segment.empty()) return {};

    const std::string mapped = byte_level_ ? bytes_to_gpt2_unicode(segment) : segment;
    std::vector<std::string> symbols = split_utf8_chars(mapped);

    // Iteratively merge the lowest-rank adjacent BPE pair until no eligible pairs remain.
    while (symbols.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        std::size_t best_idx = std::numeric_limits<std::size_t>::max();

        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            auto ita = piece_to_id_.find(symbols[i]);
            auto itb = piece_to_id_.find(symbols[i + 1]);
            if (ita == piece_to_id_.end() || itb == piece_to_id_.end()) continue;
            const uint64_t key =
                (static_cast<uint64_t>(ita->second) << 32) | static_cast<uint64_t>(itb->second);
            auto mit = merge_ranks_.find(key);
            if (mit != merge_ranks_.end() && mit->second < best_rank) {
                best_rank = mit->second;
                best_idx = i;
            }
        }

        if (best_idx == std::numeric_limits<std::size_t>::max()) {
            break;
        }

        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
    }

    std::vector<uint32_t> ids;
    ids.reserve(symbols.size());
    for (const auto& sym : symbols) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) {
            ids.push_back(it->second);
        }
    }
    return ids;
}

std::vector<uint32_t> BPETokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> out;
    if (add_bos && bos_id_ < id_to_piece_.size()) {
        out.push_back(bos_id_);
    }

    std::size_t cursor = 0;
    while (cursor < text.size()) {
        // Check for greedy special token match at current cursor.
        bool matched_special = false;
        for (const auto& sp : special_tokens_sorted_) {
            if (!sp.empty() && text.compare(cursor, sp.size(), sp) == 0) {
                out.push_back(special_to_id_.at(sp));
                cursor += sp.size();
                matched_special = true;
                break;
            }
        }
        if (matched_special) continue;

        // Advance until next special token boundary or whitespace-delimited pre-token chunk.
        std::size_t next_stop = text.size();
        for (const auto& sp : special_tokens_sorted_) {
            if (sp.empty()) continue;
            const auto found = text.find(sp, cursor);
            if (found != std::string::npos && found < next_stop) {
                next_stop = found;
            }
        }

        const auto seg_ids = encode_segment(text.substr(cursor, next_stop - cursor));
        out.insert(out.end(), seg_ids.begin(), seg_ids.end());
        cursor = next_stop;
    }

    return out;
}

std::string BPETokenizer::decode_token(uint32_t token_id) const {
    if (token_id >= id_to_raw_bytes_.size()) return {};
    return id_to_raw_bytes_[token_id];
}

std::string BPETokenizer::decode(const std::vector<uint32_t>& token_ids,
                                 bool skip_special_tokens) const {
    std::string out;
    for (uint32_t id : token_ids) {
        if (id >= id_to_raw_bytes_.size()) continue;
        if (skip_special_tokens && is_special_token(id)) continue;
        out += id_to_raw_bytes_[id];
    }
    return out;
}

const std::string& BPETokenizer::token_bytes(uint32_t token_id) const {
    static const std::string kEmpty;
    if (token_id >= id_to_raw_bytes_.size()) return kEmpty;
    return id_to_raw_bytes_[token_id];
}

} // namespace aether
