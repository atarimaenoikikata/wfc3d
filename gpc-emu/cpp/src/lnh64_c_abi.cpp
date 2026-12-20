// C ABI (and underscore helpers) expected from liblnh64.so.
// Mirrors /opt/gpc/src/lnh64.so/lnh64.c, but drives our emulated gpc class.

#include "lnh64.h"
#include "gpc_emu_ffi.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <new>
#include <thread>

namespace {
std::atomic<uint64_t> g_token{0};
}

extern "C" {
uint64_t gpc_get_token() { return g_token.load(); }
void gpc_set_token(uint64_t token) { g_token.store(token); }
void gpc_reset_token() {
    uint64_t token = 0;
    if (const char *s = std::getenv("gpc_access_token")) {
        token = std::strtoull(s, nullptr, 0);
    }
    g_token.store(token);
}
}

void *_open() {
    try {
        auto *p = new gpc();
        if (!p->is_valid()) {
            delete p;
            return nullptr;
        }
        return p;
    } catch (const std::exception &e) {
        std::cerr << "Ошибка создания GPC: " << e.what() << std::endl;
        return nullptr;
    }
}

void *_open_device(const char *device_path) {
    if (!device_path) return nullptr;
    try {
        auto *p = new gpc(device_path);
        if (!p->is_valid()) {
            delete p;
            return nullptr;
        }
        return p;
    } catch (const std::exception &e) {
        std::cerr << "Ошибка открытия устройства " << device_path << ": " << e.what() << std::endl;
        return nullptr;
    }
}

void *_open_with_swk(const char *device_path, const char *rawbinary) {
    if (!device_path || !rawbinary) return nullptr;
    try {
        auto *p = new gpc(device_path, rawbinary);
        if (!p->is_valid()) {
            delete p;
            return nullptr;
        }
        return p;
    } catch (const std::exception &e) {
        std::cerr << "Ошибка открытия устройства с SW-ядром: " << e.what() << std::endl;
        return nullptr;
    }
}

int _close(gpc *gpc64_inst) {
    if (!gpc64_inst) return -1;
    delete gpc64_inst;
    return 0;
}

void _start_handler(gpc *gpc64_inst, int handler) {
    if (!gpc64_inst) return;
    gpc64_inst->start(static_cast<uint64_t>(handler));
}

void _finish(gpc *gpc64_inst) {
    if (gpc64_inst) gpc64_inst->finish();
}

int _finish_timeout(gpc *gpc64_inst, int timeout_ms) {
    if (!gpc64_inst) return -1;
    return gpc64_inst->wait_ready(timeout_ms);
}

int _load_swk(gpc *gpc64_inst, const char *sw_kernel) {
    if (!gpc64_inst || !sw_kernel) return -1;
    return gpc64_inst->load_swk(sw_kernel);
}

void _sync(gpc *gpc64_inst) {
    if (gpc64_inst) gpc64_inst->sync();
}

void _mq_send(gpc *gpc64_inst, unsigned long long data) {
    if (!gpc64_inst) return;
    try {
        gpc64_inst->mq_send(static_cast<uint64_t>(data));
    } catch (const std::exception &e) {
        std::cerr << "Ошибка отправки: " << e.what() << std::endl;
    }
}

void _mq_send128(gpc *gpc64_inst, uint128_t data) {
    if (!gpc64_inst) return;
    try {
        gpc64_inst->mq_send128(data);
    } catch (const std::exception &e) {
        std::cerr << "Ошибка отправки 128: " << e.what() << std::endl;
    }
}

std::thread *_mq_send_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf) {
    if (!gpc64_inst || !buf || bufsize == 0) return nullptr;
    try {
        return gpc64_inst->mq_send(bufsize, buf);
    } catch (const std::exception &e) {
        std::cerr << "Ошибка отправки буфера: " << e.what() << std::endl;
        return nullptr;
    }
}

void _join(gpc *, std::thread *thread) {
    if (!thread) return;
    try {
        thread->join();
        delete thread;
    } catch (const std::exception &e) {
        std::cerr << "Ошибка ожидания потока: " << e.what() << std::endl;
    }
}

unsigned long long _mq_receive(gpc *gpc64_inst) {
    if (!gpc64_inst) return 0;
    try {
        return static_cast<unsigned long long>(gpc64_inst->mq_receive());
    } catch (const std::exception &e) {
        std::cerr << "Ошибка получения: " << e.what() << std::endl;
        return 0;
    }
}

uint128_t _mq_receive128(gpc *gpc64_inst) {
    if (!gpc64_inst) return 0;
    try {
        return gpc64_inst->mq_receive128();
    } catch (const std::exception &e) {
        std::cerr << "Ошибка получения 128: " << e.what() << std::endl;
        return 0;
    }
}

std::thread *_mq_receive_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf) {
    if (!gpc64_inst || !buf || bufsize == 0) return nullptr;
    try {
        return gpc64_inst->mq_receive(bufsize, buf);
    } catch (const std::exception &e) {
        std::cerr << "Ошибка получения буфера: " << e.what() << std::endl;
        return nullptr;
    }
}

char *_dev_path(gpc *gpc64_inst) {
    return gpc64_inst ? gpc64_inst->gpc_dev_path : nullptr;
}

int _debug(gpc *gpc64_inst) {
    if (!gpc64_inst) return -1;
    gpc64_inst->debug();
    return 0;
}

int _read_nfo(gpc *gpc64_inst) {
    return gpc64_inst ? gpc64_inst->read_nfo() : -1;
}

extern "C" {

void *open_dev() { return _open(); }
void *open_dev_path(const char *device_path) { return _open_device(device_path); }
void *open_dev_with_swk(const char *device_path, const char *rawbinary) {
    return _open_with_swk(device_path, rawbinary);
}
int load_swk(gpc *gpc64_inst, const char *sw_kernel) {
    return _load_swk(gpc64_inst, sw_kernel);
}
void start(gpc *gpc64_inst, int handler) { _start_handler(gpc64_inst, handler); }
int close_dev(gpc *gpc64_inst) { return _close(gpc64_inst); }
void finish(gpc *gpc64_inst) { _finish(gpc64_inst); }
int finish_timeout(gpc *gpc64_inst, int timeout_ms) {
    return _finish_timeout(gpc64_inst, timeout_ms);
}
void sync_with_gpc(gpc *gpc64_inst) { _sync(gpc64_inst); }

void mq_send_ull(gpc *gpc64_inst, unsigned long long data) {
    _mq_send(gpc64_inst, data);
}
void mq_send_ull128(gpc *gpc64_inst, uint128_t data) {
    _mq_send128(gpc64_inst, data);
}
std::thread *mq_send_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf) {
    return _mq_send_buf(gpc64_inst, bufsize, buf);
}
void join(gpc *gpc64_inst, std::thread *thread) { _join(gpc64_inst, thread); }
unsigned long long mq_receive_ull(gpc *gpc64_inst) {
    return _mq_receive(gpc64_inst);
}
uint128_t mq_receive_ull128(gpc *gpc64_inst) {
    return _mq_receive128(gpc64_inst);
}
std::thread *mq_receive_buf(gpc *gpc64_inst, unsigned int bufsize, char *buf) {
    return _mq_receive_buf(gpc64_inst, bufsize, buf);
}
char *dev_path(gpc *gpc64_inst) { return _dev_path(gpc64_inst); }
int debug(gpc *gpc64_inst) { return _debug(gpc64_inst); }
int read_nfo(gpc *gpc64_inst) { return _read_nfo(gpc64_inst); }

} // extern "C"

void reverse_string(char *dest, const char *src, int len) {
    if (!dest || !src || len <= 0) return;
    for (int i = 0; i < len; ++i) dest[i] = src[len - 1 - i];
}
