#ifndef EDU07_COMMON_STRUCT_H_
#define EDU07_COMMON_STRUCT_H_

#include "common_defs.h"

// Описание ключа и значения используется host, Python и sw-kernel.
RALIGNED_STRUCT(range_Key,
    uint64_t item = 0;
    uint32_t group = 0;
    uint32_t tenant = 0; // В ключе LNH используются младшие 4 бита поля.
)

LALIGNED_STRUCT(range_Value,
    uint64_t score = 0;
)

#endif
