#ifndef GPC_HOST_H
#define GPC_HOST_H

#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/ioctl.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>
#include <list>
#include <cstdint>
#include <type_traits>
#include <stdexcept>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <poll.h>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <memory>
#include <string>
#include <optional>
#include <stdexcept>
#include <vector>
#include <array>
#include "gpc_defs.h"
#include "io_ctl.h"

// Определяем uint128_t если не определен
#ifndef __SIZEOF_INT128__
    // Для компиляторов без поддержки 128-битных целых
    #include "uint128.h"
#else
    // Используем встроенную поддержку компилятора
    typedef unsigned __int128 uint128_t;
#endif

// Константы
#define GPC_DEV_PATH_MAX 32
#ifndef WAIT_FOR_IDLE
#define WAIT_FOR_IDLE 5000 // 5 секунд
#endif

// Определение режима работы (CLOUD_MANAGEMENT или CONTAINER_GUEST)
#ifndef GPC_MODE
#define GPC_MODE CLOUD_MANAGEMENT // По умолчанию cloud management
#endif

// Режимы работы
#define CLOUD_MANAGEMENT 1    // Полный доступ к /dev/lnh_mgmt
#define CONTAINER_GUEST  2    // Только доступ к выделенным GPC

// Для выравнивания длины до кратного 8
#define align_to_8(len) ((len + 7) & ~7)

//=============================================
// Класс для управления Graph Processing Core
//=============================================

class gpc
{
private:
    int gpc_dev;
    int lnh_mgmt_dev;
    struct pollfd pfd;
    struct lnh_mgmt mgmt;
    
    // Мьютексы и условные переменные для управления очередями
    std::mutex mq_send_mutex;
    std::mutex mq_send_it_mutex;
    std::mutex mq_receive_mutex;
    std::mutex mq_receive_it_mutex;
    std::mutex mq_send_finished_mutex;
    std::mutex mq_received_finished_mutex;
    std::condition_variable mq_send_finished;
    std::condition_variable mq_received_finished;
    
    // Счетчики для синхронизации
    uint64_t received;
    uint64_t sent;
    uint64_t todo_received;
    uint64_t todo_sent;

    // Вспомогательные методы
    int open_file(const char* filename);
    void close_file(int fd);
    void mq_send_thread(uint64_t sent_expected, uint32_t bufsize, const char* buf);
    void mq_receive_thread(uint64_t receive_expected, uint32_t bufsize, char* buf);
    bool validate_device_path(const char* path);
    
    // Методы для разных режимов
    int allocate_cloud();      // Cloud management версия (через lnh_mgmt)
    int allocate_container();  // Container guest версия (перебор ядер)
    int release_cloud();       // Cloud management версия
    int release_container();   // Container guest версия
    
    // Общие вспомогательные методы
    bool try_open_device(const char* device_path);
    bool get_all_nfo(struct lnh_nfo_all& all_nfo);  // Получение информации обо всех ядрах
    std::vector<std::pair<std::string, lnh_nfo>> get_available_cores();  // Получение списка доступных ядер
    static std::mutex allocation_mutex; // Статический мьютекс для синхронизации выделения

public:
    char gpc_dev_path[GPC_DEV_PATH_MAX];
    int minor;
    lnh_nfo nfo[MAX_CARD_COUNT][CORE_COUNT];
    
    // Конструкторы
    gpc(); // Автоматический захват первого свободного GPC
    gpc(const char* chardev); // Захват конкретного устройства
    gpc(const char* chardev, const char* rawbinary); // Захват устройства с загрузкой кода
    
    // Деструктор
    ~gpc();
    
    // Основные методы управления
    int allocate();
    int release();
    int start(uint64_t event_handler);
    int wait_ready(int timeout_ms);
    void finish();
    int load_swk(const char* rawbinary);
    void sync();
    void debug();
    int read_nfo();
    bool is_valid();
    
    // Методы работы с очередями сообщений
    void mq_send(uint64_t data);
    void mq_send128(uint128_t data);
    std::thread* mq_send(uint32_t bufsize, const char* buf);
    
    uint64_t mq_receive();
    uint128_t mq_receive128();
    std::thread* mq_receive(uint32_t bufsize, char* buf);
    
    // Утилиты
    const char* get_device_path() const { return gpc_dev_path; }
    bool is_valid() const { return gpc_dev >= 0; }
    
    // Удаление копирования
    gpc(const gpc&) = delete;
    gpc& operator=(const gpc&) = delete;
    
    // Разрешение перемещения
    gpc(gpc&& other) noexcept;
    gpc& operator=(gpc&& other) noexcept;
};

#endif // GPC_HOST_H
