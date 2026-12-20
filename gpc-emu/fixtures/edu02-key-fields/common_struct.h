#ifndef EDU02_COMMON_STRUCT_H_
#define EDU02_COMMON_STRUCT_H_

#include <cstdint>

#include "compose_keys.hxx"

namespace edu02 {

// Поля перечислены от младшей части ключа к старшей.
STRUCT128(key)
{
    uint64_t local_id : 32;
    uint64_t category : 16;
    uint64_t revision : 16;
    uint64_t tenant   : 32;
    uint64_t kind     : 16;
    uint64_t flags    : 16;
};

static_assert(sizeof(key) == sizeof(uint128_t));

}

#endif
