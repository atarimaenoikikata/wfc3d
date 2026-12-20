#ifndef EDU08_COMMON_STRUCT_H_
#define EDU08_COMMON_STRUCT_H_

#include "common_defs.h"

// Описание ключа и значения используется host, Python и sw-kernel.
RALIGNED_STRUCT(long_Key,
    uint64_t item = 0;
    uint64_t partition = 0;
    uint64_t group = 0;
    uint64_t tenant = 0;
)

LALIGNED_STRUCT(long_Value,
    uint64_t score = 0;
    uint64_t flags = 0;
)

#endif
