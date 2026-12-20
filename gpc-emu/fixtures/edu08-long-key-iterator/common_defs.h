#ifndef COMMON_DEFS
#define COMMON_DEFS

// Макрос для вычисления смещений (не для битовых полей)

#define FIELD_OFFSET(struct_type, field) (reinterpret_cast<uintptr_t>(&(reinterpret_cast<struct_type*>(0)->field)))
// Смещение в 8-байтных кусках по МЛАДШЕМУ биту
#define FIELD_U64_LOFFSET(struct_type, field) (FIELD_OFFSET(struct_type, field)/sizeof(uint64_t))
// Смещение в 8-байтных кусках по СТАРШЕМУ биту
#define FIELD_U64_ROFFSET(struct_type, field) ((FIELD_OFFSET(struct_type, field) + sizeof(((struct_type*)0)->field) - 1) / sizeof(uint64_t))

// Макрос для вычисления уникального номера обработчика

#define DECLARE_EVENT_HANDLER(handler) \
            const unsigned int event_ ## handler =__LINE__; \
            void handler ();
#define __event__(handler) event_ ## handler

// Макрос для создания выровненной структуры

#define RALIGNED_STRUCT(NAME, ...) \
    struct NAME##_unaligned { __VA_ARGS__ } __attribute__((__packed__)); \
    enum { NAME##_UNALIGNED_SIZE = sizeof(struct NAME##_unaligned) }; \
    enum { NAME##_PADDING_SIZE = ((8 - (NAME##_UNALIGNED_SIZE % 8)) % 8) }; \
    struct NAME { \
        uint8_t _padding[(NAME##_PADDING_SIZE != 0) ? NAME##_PADDING_SIZE : 0] = {}; \
        __VA_ARGS__ \
        constexpr uint64_t size() const { return NAME##_UNALIGNED_SIZE; } \
    } __attribute__((aligned(8),__packed__)); \
    static_assert( \
        sizeof(struct NAME) % 8 == 0, \
        "Structure is not 64-bit aligned!" \
    ); 

#define LALIGNED_STRUCT(NAME, ...) \
    struct NAME##_unaligned { __VA_ARGS__ } __attribute__((__packed__)); \
    enum { NAME##_UNALIGNED_SIZE = sizeof(struct NAME##_unaligned) }; \
    enum { NAME##_PADDING_SIZE = ((8 - (NAME##_UNALIGNED_SIZE % 8)) % 8) }; \
    struct NAME { \
        __VA_ARGS__ \
        uint8_t _padding[(NAME##_PADDING_SIZE != 0) ? NAME##_PADDING_SIZE : 0] = {}; \
        constexpr uint64_t size() const { return NAME##_UNALIGNED_SIZE; } \
    } __attribute__((aligned(8),__packed__)); \
    static_assert( \
        sizeof(struct NAME) % 8 == 0, \
        "Structure is not 64-bit aligned!" \
    ); 

#endif