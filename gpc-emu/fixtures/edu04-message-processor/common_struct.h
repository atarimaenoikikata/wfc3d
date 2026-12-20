#ifndef EDU04_COMMON_STRUCT_H_
#define EDU04_COMMON_STRUCT_H_

#include "common_defs.h"

// Описание ключа и значения используется host, Python и sw-kernel.
RALIGNED_STRUCT(account_Key,
    uint64_t account_id = 0;
    uint64_t region = 0;
)

LALIGNED_STRUCT(account_Value,
    uint64_t balance = 0;
    uint64_t flags = 0;
)

#endif
