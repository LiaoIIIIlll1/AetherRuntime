#include "aether/grammar.hpp"

#include <cmath>
#include <limits>

namespace aether {

void JsonGrammarMasker::reset() noexcept {
    state_ = State{};
    state_.mode = Mode::ExpectValue;
    state_.stack.clear();
}

bool JsonGrammarMasker::is_complete() const noexcept {
    if (!state_.stack.empty()) return false;
    switch (state_.mode) {
        case Mode::Done:
        case Mode::AfterValue:
        case Mode::InNumberInt:
        case Mode::InNumberZero:
        case Mode::InNumberFrac:
        case Mode::InNumberExp:
            return true;
        default:
            return false;
    }
}

bool JsonGrammarMasker::finish_scalar(State& st) noexcept {
    if (st.stack.empty()) {
        st.mode = Mode::Done;
    } else {
        st.mode = Mode::AfterValue;
    }
    return true;
}

bool JsonGrammarMasker::step_char(State& st, char c) noexcept {
    const unsigned char uc = static_cast<unsigned char>(c);

    switch (st.mode) {
        case Mode::Done:
            return is_ws(c);

        case Mode::ExpectValue:
            if (is_ws(c)) return true;
            if (c == '{') {
                st.stack.push_back(Container::Object);
                st.mode = Mode::ObjExpectKeyOrEnd;
                return true;
            }
            if (c == '[') {
                st.stack.push_back(Container::Array);
                st.mode = Mode::ArrExpectValOrEnd;
                return true;
            }
            if (c == '"') {
                st.in_obj_key_string = false;
                st.mode = Mode::InString;
                return true;
            }
            if (c == '-') {
                st.mode = Mode::InNumberStart;
                return true;
            }
            if (c == '0') {
                st.mode = Mode::InNumberZero;
                return true;
            }
            if (c >= '1' && c <= '9') {
                st.mode = Mode::InNumberInt;
                return true;
            }
            if (c == 't') {
                st.literal_target = "true";
                st.literal_pos = 1;
                st.mode = Mode::InLiteral;
                return true;
            }
            if (c == 'f') {
                st.literal_target = "false";
                st.literal_pos = 1;
                st.mode = Mode::InLiteral;
                return true;
            }
            if (c == 'n') {
                st.literal_target = "null";
                st.literal_pos = 1;
                st.mode = Mode::InLiteral;
                return true;
            }
            return false;

        case Mode::ArrExpectValOrEnd:
            if (is_ws(c)) return true;
            if (c == ']') {
                st.stack.pop_back();
                return finish_scalar(st);
            }
            st.mode = Mode::ExpectValue;
            return step_char(st, c);

        case Mode::ObjExpectKeyOrEnd:
            if (is_ws(c)) return true;
            if (c == '}') {
                st.stack.pop_back();
                return finish_scalar(st);
            }
            if (c == '"') {
                st.in_obj_key_string = true;
                st.mode = Mode::InString;
                return true;
            }
            return false;

        case Mode::ObjExpectKey:
            if (is_ws(c)) return true;
            if (c == '"') {
                st.in_obj_key_string = true;
                st.mode = Mode::InString;
                return true;
            }
            return false;

        case Mode::ObjExpectColon:
            if (is_ws(c)) return true;
            if (c == ':') {
                st.mode = Mode::ExpectValue;
                return true;
            }
            return false;

        case Mode::InString:
            if (c == '"') {
                if (st.in_obj_key_string) {
                    st.in_obj_key_string = false;
                    st.mode = Mode::ObjExpectColon;
                    return true;
                }
                return finish_scalar(st);
            }
            if (c == '\\') {
                st.mode = Mode::InStringEscape;
                return true;
            }
            // Control chars < 0x20 must be escaped in JSON strings.
            return uc >= 0x20;

        case Mode::InStringEscape:
            if (c == '"' || c == '\\' || c == '/' || c == 'b' ||
                c == 'f' || c == 'n' || c == 'r' || c == 't') {
                st.mode = Mode::InString;
                return true;
            }
            if (c == 'u') {
                st.unicode_rem = 4;
                st.mode = Mode::InStringUnicode;
                return true;
            }
            return false;

        case Mode::InStringUnicode: {
            const bool is_hex =
                (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!is_hex) return false;
            if (--st.unicode_rem == 0) {
                st.mode = Mode::InString;
            }
            return true;
        }

        case Mode::InNumberStart:
            if (c == '0') { st.mode = Mode::InNumberZero; return true; }
            if (c >= '1' && c <= '9') { st.mode = Mode::InNumberInt; return true; }
            return false;

        case Mode::InNumberZero:
            if (c == '.') { st.mode = Mode::InNumberFracStart; return true; }
            if (c == 'e' || c == 'E') { st.mode = Mode::InNumberExpStart; return true; }
            finish_scalar(st);
            return step_char(st, c);

        case Mode::InNumberInt:
            if (c >= '0' && c <= '9') return true;
            if (c == '.') { st.mode = Mode::InNumberFracStart; return true; }
            if (c == 'e' || c == 'E') { st.mode = Mode::InNumberExpStart; return true; }
            finish_scalar(st);
            return step_char(st, c);

        case Mode::InNumberFracStart:
            if (c >= '0' && c <= '9') { st.mode = Mode::InNumberFrac; return true; }
            return false;

        case Mode::InNumberFrac:
            if (c >= '0' && c <= '9') return true;
            if (c == 'e' || c == 'E') { st.mode = Mode::InNumberExpStart; return true; }
            finish_scalar(st);
            return step_char(st, c);

        case Mode::InNumberExpStart:
            if (c == '+' || c == '-') { st.mode = Mode::InNumberExpSign; return true; }
            if (c >= '0' && c <= '9') { st.mode = Mode::InNumberExp; return true; }
            return false;

        case Mode::InNumberExpSign:
            if (c >= '0' && c <= '9') { st.mode = Mode::InNumberExp; return true; }
            return false;

        case Mode::InNumberExp:
            if (c >= '0' && c <= '9') return true;
            finish_scalar(st);
            return step_char(st, c);

        case Mode::InLiteral:
            if (!st.literal_target || st.literal_target[st.literal_pos] != c) {
                return false;
            }
            ++st.literal_pos;
            if (st.literal_target[st.literal_pos] == '\0') {
                st.literal_target = nullptr;
                return finish_scalar(st);
            }
            return true;

        case Mode::AfterValue:
            if (is_ws(c)) return true;
            if (st.stack.empty()) {
                st.mode = Mode::Done;
                return false;
            }
            if (st.stack.back() == Container::Object) {
                if (c == ',') { st.mode = Mode::ObjExpectKey; return true; }
                if (c == '}') {
                    st.stack.pop_back();
                    return finish_scalar(st);
                }
                return false;
            } else {
                if (c == ',') { st.mode = Mode::ExpectValue; return true; }
                if (c == ']') {
                    st.stack.pop_back();
                    return finish_scalar(st);
                }
                return false;
            }
    }
    return false;
}

bool JsonGrammarMasker::can_accept_piece(const std::string& piece) const noexcept {
    if (piece.empty()) return false;
    State sim = state_;
    for (char c : piece) {
        if (!step_char(sim, c)) {
            return false;
        }
    }
    return true;
}

bool JsonGrammarMasker::accept_piece(const std::string& piece) noexcept {
    State sim = state_;
    for (char c : piece) {
        if (!step_char(sim, c)) {
            return false;
        }
    }
    state_ = std::move(sim);
    return true;
}

uint32_t JsonGrammarMasker::mask_logits(const BPETokenizer& tokenizer,
                                        float* logits,
                                        uint32_t vocab_size) const noexcept {
    if (!logits || vocab_size == 0) return 0;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const uint32_t eos_id = tokenizer.eos_token_id();
    const bool complete = is_complete();
    uint32_t allowed = 0;

    for (uint32_t id = 0; id < vocab_size; ++id) {
        if (id == eos_id) {
            if (complete) {
                ++allowed;
            } else {
                logits[id] = neg_inf;
            }
            continue;
        }
        if (tokenizer.is_special_token(id)) {
            logits[id] = neg_inf;
            continue;
        }
        const std::string& piece = tokenizer.token_bytes(id);
        if (can_accept_piece(piece)) {
            ++allowed;
        } else {
            logits[id] = neg_inf;
        }
    }
    return allowed;
}

} // namespace aether
