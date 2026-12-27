#pragma once

#include "aether/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace aether {

// Incremental Pushdown Automaton (PDA) JSON Grammar Constrained Decoder.
// Masks disallowed tokens (-infinity) directly on CPU logits during sampling so
// 1B-3B on-device iPhone models produce 100% syntactically valid JSON for iOS App Intents
// and structured tool calling with sub-millisecond overhead.
class JsonGrammarMasker {
public:
    JsonGrammarMasker() { reset(); }

    void reset() noexcept;

    // Checks whether appending raw string `piece` preserves a valid JSON prefix.
    bool can_accept_piece(const std::string& piece) const noexcept;

    // Advances the parser state by consuming `piece`. Returns false if invalid.
    bool accept_piece(const std::string& piece) noexcept;

    // Masks logits in-place (`logits[id] = -inf`) for every token whose byte piece
    // cannot legally extend the current JSON prefix. Allows EOS only once JSON is complete.
    // Returns number of unmasked valid tokens.
    uint32_t mask_logits(const BPETokenizer& tokenizer,
                         float* logits,
                         uint32_t vocab_size) const noexcept;

    bool is_complete() const noexcept;

private:
    enum class Mode : uint8_t {
        ExpectValue,
        InString,
        InStringEscape,
        InStringUnicode,
        InNumberStart,      // After optional '-'
        InNumberInt,        // Inside integer digits (non-zero leading)
        InNumberZero,       // Saw leading '0'
        InNumberFracStart,  // Right after '.'
        InNumberFrac,       // Inside fractional digits
        InNumberExpStart,   // Right after 'e'/'E'
        InNumberExpSign,    // Right after 'e+'/'e-'
        InNumberExp,        // Inside exponent digits
        InLiteral,          // Matching "true", "false", or "null"
        AfterValue,         // Completed a value; expect ',' / '}' / ']' / EOF
        ObjExpectKeyOrEnd,  // Right after '{'
        ObjExpectKey,       // Right after ',' inside object
        ObjExpectColon,     // After object key string
        ArrExpectValOrEnd,  // Right after '['
        Done,               // Root JSON value complete (only trailing whitespace / EOS allowed)
    };

    enum class Container : uint8_t {
        Object,
        Array,
    };

    struct State {
        Mode mode = Mode::ExpectValue;
        std::vector<Container> stack;
        const char* literal_target = nullptr;
        uint8_t literal_pos = 0;
        uint8_t unicode_rem = 0;
        bool in_obj_key_string = false;
    };

    static bool step_char(State& st, char c) noexcept;
    static bool finish_scalar(State& st) noexcept;
    static bool is_ws(char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    State state_;
};

} // namespace aether
