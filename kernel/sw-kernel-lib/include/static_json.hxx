#ifndef STATIC_JSON_HXX_
#define STATIC_JSON_HXX_

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "jsmn.h"

template <size_t BufferSize, size_t MaxTokens>
class StaticJsonParser {
private:
    char json_[BufferSize + 1]{};
    mutable char value_[BufferSize + 1]{};
    jsmntok_t tokens_[MaxTokens]{};
    jsmn_parser parser_{};
    int token_count_ = 0;

    int next_token(int index) const {
        if (index < 0 || index >= token_count_) return token_count_;

        int next = index + 1;
        if (tokens_[index].type == JSMN_ARRAY) {
            for (int i = 0; i < tokens_[index].size; ++i) {
                next = next_token(next);
            }
        } else if (tokens_[index].type == JSMN_OBJECT) {
            for (int i = 0; i < tokens_[index].size; ++i) {
                next = next_token(next);
                next = next_token(next);
            }
        }
        return next;
    }

public:
    bool set_json(const char *json) {
        if (!json) return false;
        const size_t size = strlen(json);
        if (size == 0 || size > BufferSize) return false;

        memcpy(json_, json, size + 1);
        return true;
    }

    bool parse() {
        jsmn_init(&parser_);
        token_count_ = jsmn_parse(&parser_, json_, strlen(json_),
                                  tokens_, MaxTokens);
        return token_count_ > 0;
    }

    int token_count() const {
        return token_count_;
    }

    jsmntype_t token_type(int index) const {
        if (index < 0 || index >= token_count_) return JSMN_UNDEFINED;
        return tokens_[index].type;
    }

    int token_size(int index) const {
        if (index < 0 || index >= token_count_) return -1;
        return tokens_[index].size;
    }

    const char *token_value(int index) const {
        if (index < 0 || index >= token_count_) return nullptr;
        const auto &token = tokens_[index];
        if (token.start < 0 || token.end < token.start) return nullptr;

        const size_t size = token.end - token.start;
        if (size >= sizeof(value_)) return nullptr;
        memcpy(value_, json_ + token.start, size);
        value_[size] = 0;
        return value_;
    }

    int find_token(const char *name) const {
        if (!name || token_type(0) != JSMN_OBJECT) return -1;
        const size_t name_size = strlen(name);
        int key_index = 1;
        for (int i = 0; i < tokens_[0].size; ++i) {
            if (key_index + 1 >= token_count_) return -1;
            const auto &key = tokens_[key_index];
            const size_t token_size = key.end - key.start;
            if (token_size == name_size &&
                strncmp(json_ + key.start, name, name_size) == 0) {
                return key_index + 1;
            }
            key_index = next_token(key_index + 1);
        }
        return -1;
    }

    bool number_at(int index, uint64_t &result) const {
        if (token_type(index) != JSMN_PRIMITIVE) return false;
        const char *value = token_value(index);
        if (!value || value[0] < '0' || value[0] > '9') return false;

        char *end = nullptr;
        const uint64_t parsed = strtoull(value, &end, 10);
        if (!end || *end != 0) return false;
        result = parsed;
        return true;
    }

    bool number(const char *name, uint64_t &result) const {
        return number_at(find_token(name), result);
    }
};

#endif
