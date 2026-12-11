#ifndef COMPOSE_KEYS_HXX_
#define COMPOSE_KEYS_HXX_
#include <stdint.h>
#include "lnh64.h"

template <typename T>
struct alignas(uint64_t) _base_uint64_t{ //Без выравнивания на 8 байт gcc упорно не хочет размещать структуру в регистрах
  [[gnu::always_inline]] operator uint64_t() noexcept {
    static_assert(sizeof(T)==sizeof(uint64_t));
    uint64_t value;
    __builtin_memcpy(&value, static_cast<T *>(this), sizeof(value));
    return value;
  };
  [[gnu::always_inline]] static T from_int(uint64_t i) noexcept {
    static_assert(sizeof(T)==sizeof(uint64_t));
    T value;
    __builtin_memcpy(&value, &i, sizeof(value));
    return value;
  };
};
#define STRUCT64(name) struct __attribute__((packed)) name:_base_uint64_t<name>

template <typename T>
struct alignas(uint64_t) _base_uint128_t{ 
  [[gnu::always_inline]] operator uint128_t() noexcept {
    static_assert(sizeof(T)==sizeof(uint128_t));
    uint128_t value;
    __builtin_memcpy(&value, static_cast<T *>(this), sizeof(value));
    return value;
  };
  [[gnu::always_inline]] static T from_int(uint128_t i) noexcept {
    static_assert(sizeof(T)==sizeof(uint128_t));
    T value;
    __builtin_memcpy(&value, &i, sizeof(value));
    return value;
  };
};
#define STRUCT128(name) struct __attribute__((packed)) name:_base_uint128_t<name>

// Шаблонный базовый класс для представления структуры как массива uint64_t
template <typename T>
struct alignas(uint64_t) _base_uint64_array {
    static_assert(sizeof(T) % sizeof(uint64_t) == 0, "Size of T must be a multiple of sizeof(uint64_t)");

    // Оператор преобразования структуры в массив uint64_t
    [[gnu::always_inline]] operator const uint64_t*() const noexcept {
        return reinterpret_cast<const uint64_t*>(this);
    }

    // Оператор преобразования структуры в массив uint64_t (неконстантная версия)
    [[gnu::always_inline]] operator uint64_t*() noexcept {
        return reinterpret_cast<uint64_t*>(this);
    }

    // Преобразование массива uint64_t в структуру
    [[gnu::always_inline]] static T& from_array(uint64_t* arr) noexcept {
        return *reinterpret_cast<T*>(arr);
    }

    // Преобразование массива uint64_t в структуру (константная версия)
    [[gnu::always_inline]] static const T& from_array(const uint64_t* arr) noexcept {
        return *reinterpret_cast<const T*>(arr);
    }
};

// Макрос для определения структуры, которая может быть представлена как массив uint64_t
#define STRUCT64_ARRAY(name) name : _base_uint64_array<name>
//#define STRUCT64_ARRAY(name, size) struct __attribute__((packed)) name : _base_uint64_array<name, size>


#endif /*COMPOSE_KEYS_HXX_*/
