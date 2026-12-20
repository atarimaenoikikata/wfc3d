#ifndef LNH64_H
#define LNH64_H

#include <thread>
#include <mutex>
#include <array>
#include <cstring>
#include <type_traits>
#include "gpc_defs.h" 
#include "gpc_host.h"
#include "uint128.h"
#include "io_ctl.h"

extern "C" {
    uint64_t gpc_get_token();
    void gpc_set_token(uint64_t token);
    void gpc_reset_token();
}

// Для выравнивания длины до кратного 8
#define LNH64_ALIGN_TO_8(len) ((len + 7) & ~7)

// ===========================================
// Шаблонный класс пакетного процессора для LNH64
// ===========================================
template <typename K, typename V = void>
class Lnh64MessageProcessor {
private:
    std::thread *mq_send_th;
    std::mutex mq_send_th_init;
    std::mutex mq_send_th_write;
    std::thread *mq_receive_th;
    std::mutex mq_receive_th_init;
    std::mutex mq_receive_th_read;

public:
    gpc *gpc_inst; 
    size_t key_size = sizeof(K);
    std::array<uint8_t, MAX_KEY_SIZE> key_buffer;
    size_t value_size = sizeof(V);
    std::array<uint8_t, MAX_VALUE_SIZE> value_buffer;
    
    static_assert(sizeof(K) <= MAX_KEY_SIZE, "Size of Key must be less MAX_KEY_SIZE");
    static_assert(sizeof(V) <= MAX_VALUE_SIZE, "Size of Value must be less MAX_VALUE_SIZE");

    Lnh64MessageProcessor(gpc *gpc_inst) : gpc_inst(gpc_inst) {};  
    ~Lnh64MessageProcessor() {};  

    // Передача сообщения
    void send_thread(const K& key, const uint32_t k_size, const V& value = V{}, const uint32_t v_size = 0) {
        mq_send_th_write.lock();
        key_size = k_size; // Фактическая длина поля ключа 
        memcpy(key_buffer.data(), &key, key_size);
        
        // Отправка длины ключа в байт
        gpc_inst->mq_send(key_size); 
        
        // Отправка ключа
        const uint64_t* key_ptr = reinterpret_cast<const uint64_t*>(key_buffer.data());
        for (size_t i = 0; i < LNH64_ALIGN_TO_8(key_size)/sizeof(uint64_t); i++) {
            gpc_inst->mq_send(key_ptr[i]);
        }
        
        if constexpr (!std::is_void_v<V>) {
            value_size = v_size; // Фактическая длина поля значения 
            memcpy(value_buffer.data(), &value, value_size);
            
            // Отправка длины значения в байт
            gpc_inst->mq_send(value_size); 
            
            // Отправка значения
            const uint64_t* value_ptr = reinterpret_cast<const uint64_t*>(value_buffer.data());
            for (size_t i = 0; i < LNH64_ALIGN_TO_8(value_size)/sizeof(uint64_t); i++) {
                gpc_inst->mq_send(value_ptr[i]);
            }
        }
        
        mq_send_th_write.unlock();
    }

    std::thread* send_async() {
        if constexpr (std::is_void_v<V>) {
            return send_async(key_buffer, key_size);
        } else {
            return send_async(key_buffer, key_size, value_buffer, value_size);
        }
    }

    // Передача сообщения
    std::thread* send_async(const K& key, const uint32_t k_size, const V& value = V{}, const uint32_t v_size = 0) {
        mq_send_th_init.lock();
        std::thread *mq_send_thread_ = new std::thread(&Lnh64MessageProcessor::send_thread, this, key, k_size, value, v_size);
        mq_send_th_init.unlock();
        return mq_send_thread_;
    }

    // Передача сообщения
    std::thread* send_async(const K& key, const V& value = V{}) {
        if constexpr (std::is_void_v<V>) {
            return send_async(key, sizeof(K));
        } else {
            return send_async(key, sizeof(K), value, sizeof(V));
        }
    }

    // Передача сообщения
    void send_sync(const K& key, const uint32_t k_size, const V& value = V{}, const uint32_t v_size = 0) {
        std::thread *mq_send_thread_ = send_async(key, k_size, value, v_size);
        if (mq_send_thread_) {
            mq_send_thread_->join();
            delete mq_send_thread_;
        }
    }    

    // Прием сообщения
    void receive_thread(K& key, V& value = V{}) {
        mq_receive_th_read.lock();
        
        // Получаем длину
        uint32_t k_size = gpc_inst->mq_receive();
        if (k_size > MAX_KEY_SIZE) {
            mq_receive_th_read.unlock(); 
            return;
        }
        
        uint64_t* key_ptr = reinterpret_cast<uint64_t*>(&key);
        // Получаем данные
        for (size_t i = 0; i < LNH64_ALIGN_TO_8(k_size)/sizeof(uint64_t); i++) {
            key_ptr[i] = gpc_inst->mq_receive();
        }
        
        if constexpr (!std::is_void_v<V>) {
            // Получаем длину значения
            uint32_t v_size = gpc_inst->mq_receive();
            if (v_size > MAX_VALUE_SIZE) {
                mq_receive_th_read.unlock(); 
                return;
            }
            
            uint64_t* value_ptr = reinterpret_cast<uint64_t*>(&value);
            // Получаем данные
            for (size_t i = 0; i < LNH64_ALIGN_TO_8(v_size)/sizeof(uint64_t); i++) {
                value_ptr[i] = gpc_inst->mq_receive();
            }
        }
        
        mq_receive_th_read.unlock();
    }
        
    std::thread* receive_async() {
        if constexpr (std::is_void_v<V>) {
            return receive_async(key_buffer);
        } else {
            return receive_async(key_buffer, value_buffer);
        }
    }

    // Прием сообщения
    std::thread* receive_async(K& key, V& value = V{}) {
        mq_receive_th_init.lock();
        std::thread *mq_receive_thread_ = new std::thread(&Lnh64MessageProcessor::receive_thread, this, std::ref(key), std::ref(value));
        mq_receive_th_init.unlock();
        return mq_receive_thread_;
    }

    // Прием сообщения
    void receive_sync(K& key, V& value = V{}) {
        std::thread *mq_receive_thread_ = receive_async(key, value);
        if (mq_receive_thread_) {
            mq_receive_thread_->join();
            delete mq_receive_thread_;
        }
    }
};

// Псевдоним для совместимости
template <typename K, typename V = void>
using MessageProcessor = Lnh64MessageProcessor<K, V>;

// ===========================================
// Основное API (сишные функции)
// ===========================================

// Объявления функций C++
void* _open();
void* _open_device(const char* device_path);
void* _open_with_swk(const char* device_path, const char* rawbinary);
int _load_swk(gpc *gpc64_inst, const char* sw_kernel);
void _start_handler(gpc *gpc64_inst, int handler);
int _close(gpc *gpc64_inst);
void _finish(gpc *gpc64_inst);
int _finish_timeout(gpc *gpc64_inst, int timeout_ms);
void _sync(gpc *gpc64_inst);
void _mq_send(gpc *gpc64_inst, unsigned long long data);
void _mq_send128(gpc *gpc64_inst, uint128_t data);
std::thread* _mq_send_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf);
void _join(gpc *gpc64_inst, std::thread* thread);
unsigned long long _mq_receive(gpc *gpc64_inst);
uint128_t _mq_receive128(gpc *gpc64_inst);
std::thread* _mq_receive_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf);
char *_dev_path(gpc *gpc64_inst);
int _debug(gpc *gpc64_inst);
int _read_nfo(gpc *gpc64_inst);

// C-совместимый интерфейс
extern "C" {
    // Основные функции
    void* open_dev();
    void* open_dev_path(const char* device_path);
    void* open_dev_with_swk(const char* device_path, const char* rawbinary);
    int load_swk(gpc *gpc64_inst, const char* sw_kernel);
    void start(gpc *gpc64_inst, int handler);
    int close_dev(gpc *gpc64_inst);
    void finish(gpc *gpc64_inst);
    int finish_timeout(gpc *gpc64_inst, int timeout_ms);
    void sync_with_gpc(gpc *gpc64_inst);
    
    // Работа с очередями сообщений
    void mq_send_ull(gpc *gpc64_inst, unsigned long long data);
    void mq_send_ull128(gpc *gpc64_inst, uint128_t data);
    std::thread* mq_send_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf);
    void join(gpc *gpc64_inst, std::thread* thread);
    unsigned long long mq_receive_ull(gpc *gpc64_inst);
    uint128_t mq_receive_ull128(gpc *gpc64_inst);
    std::thread* mq_receive_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf);
    
    // Утилиты
    char *dev_path(gpc *gpc64_inst);
    int debug(gpc *gpc64_inst);
    int read_nfo(gpc *gpc64_inst);
}

void reverse_string(char* dest, const char* src, int len);

#endif // LNH64_H
