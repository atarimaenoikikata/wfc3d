#ifndef EDU03_COMMON_STRUCT_H_
#define EDU03_COMMON_STRUCT_H_

#include <cstdint>

#include "compose_keys.hxx"

enum Structures : uint32_t {
    records_pnum = 1,
};

struct records {
    int struct_number;
    constexpr records(int number) : struct_number(number) {}

    // Поля идут от младшей части ключа к старшей.
    // Поэтому item изменяется первым, а tenant задает старшую границу диапазона.
    STRUCT128(key)
    {
        uint64_t item    : 32;  // Биты 0-31.
        uint64_t group   : 32;  // Биты 32-63.
        uint64_t tenant  : 36;  // Биты 64-99.
        uint64_t unused  : 28 = 0; // Старшие биты за пределами ключа LNH.
    };

    STRUCT64(value)
    {
        uint64_t score   : 32;  // Значение, связанное с ключом.
        uint64_t source  : 32; // Источник записи.
    };

};

constexpr records RECORDS(records_pnum);

#endif // EDU03_COMMON_STRUCT_H_
