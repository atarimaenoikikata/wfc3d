// C++ ABI shim: implements the public `gpc` class from gpc_host.h by
// forwarding to the Rust emulator C API (gpc_emu_*).

#include "gpc_host.h"
#include "gpc_emu_ffi.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

std::mutex g_handles_mutex;
std::unordered_map<const gpc *, void *> g_handles;

void *handle_for(const gpc *self) {
    std::lock_guard<std::mutex> lock(g_handles_mutex);
    auto it = g_handles.find(self);
    return it == g_handles.end() ? nullptr : it->second;
}

void set_handle(const gpc *self, void *h) {
    std::lock_guard<std::mutex> lock(g_handles_mutex);
    g_handles[self] = h;
}

void *take_handle(const gpc *self) {
    std::lock_guard<std::mutex> lock(g_handles_mutex);
    auto it = g_handles.find(self);
    if (it == g_handles.end()) return nullptr;
    void *h = it->second;
    g_handles.erase(it);
    return h;
}

void *require_handle(const gpc *self) {
    void *h = handle_for(self);
    if (!h) throw std::runtime_error("Устройство GPC не открыто");
    return h;
}

} // namespace

std::mutex gpc::allocation_mutex;

gpc::gpc()
    : gpc_dev(-1), lnh_mgmt_dev(-1), pfd{}, mgmt{}, received(0), sent(0),
      todo_received(0), todo_sent(0) {
    std::memset(gpc_dev_path, 0, sizeof(gpc_dev_path));
    std::memset(nfo, 0, sizeof(nfo));
    std::memset(&pfd, 0, sizeof(pfd));
    std::memset(&mgmt, 0, sizeof(mgmt));
    pfd.fd = -1;
    pfd.events = GPC_STATE;
    mgmt.status = mgmt_request_err;
    minor = 0;

    void *h = gpc_emu_new();
    if (!h) {
        std::cerr << "Не удалось аллоцировать устройство GPC" << std::endl;
        return;
    }
    set_handle(this, h);
    gpc_dev = 0;
    mgmt.status = mgmt_request_ok;
    mgmt.minor = 0;
    std::snprintf(gpc_dev_path, sizeof(gpc_dev_path), "/dev/gpc0");
}

gpc::gpc(const char *chardev) : gpc() {
    if (!chardev || chardev[0] == '\0' || std::strncmp(chardev, "/dev/gpc", 8) != 0) {
        release();
        return;
    }
    const char *num = chardev + 8;
    if (*num == '\0') {
        release();
        return;
    }
    for (const char *p = num; *p; ++p) {
        if (*p < '0' || *p > '9') {
            release();
            return;
        }
    }
    unsigned int m = 0;
    if (std::sscanf(chardev, "/dev/gpc%u", &m) != 1) {
        release();
        return;
    }
    std::snprintf(gpc_dev_path, sizeof(gpc_dev_path), "/dev/gpc%u", m);
    minor = static_cast<int>(m);
    mgmt.minor = m;
    mgmt.status = mgmt_request_ok;
}

gpc::gpc(const char *chardev, const char *rawbinary) : gpc(chardev) {
    if (gpc_dev < 0) return;
    if (!rawbinary || load_swk(rawbinary) != 0) {
        release();
    }
}

gpc::~gpc() {
    release();
}

gpc::gpc(gpc &&other) noexcept
    : gpc_dev(other.gpc_dev), lnh_mgmt_dev(other.lnh_mgmt_dev),
      pfd(other.pfd), mgmt(other.mgmt), received(other.received),
      sent(other.sent), todo_received(other.todo_received),
      todo_sent(other.todo_sent) {
    std::memcpy(gpc_dev_path, other.gpc_dev_path, sizeof(gpc_dev_path));
    std::memcpy(nfo, other.nfo, sizeof(nfo));
    minor = other.minor;
    void *h = take_handle(&other);
    if (h) set_handle(this, h);
    other.gpc_dev = -1;
    other.minor = 0;
    other.pfd.fd = -1;
    other.mgmt.status = mgmt_request_err;
    other.gpc_dev_path[0] = '\0';
}

gpc &gpc::operator=(gpc &&other) noexcept {
    if (this != &other) {
        release();
        gpc_dev = other.gpc_dev;
        lnh_mgmt_dev = other.lnh_mgmt_dev;
        pfd = other.pfd;
        mgmt = other.mgmt;
        received = other.received;
        sent = other.sent;
        todo_received = other.todo_received;
        todo_sent = other.todo_sent;
        std::memcpy(gpc_dev_path, other.gpc_dev_path, sizeof(gpc_dev_path));
        std::memcpy(nfo, other.nfo, sizeof(nfo));
        minor = other.minor;
        void *h = take_handle(&other);
        if (h) set_handle(this, h);
        other.gpc_dev = -1;
        other.minor = 0;
        other.pfd.fd = -1;
        other.mgmt.status = mgmt_request_err;
        other.gpc_dev_path[0] = '\0';
    }
    return *this;
}

int gpc::allocate() {
    if (gpc_dev >= 0 && handle_for(this)) return 0;
    return -1;
}

int gpc::release() {
    void *h = take_handle(this);
    if (h) gpc_emu_free(h);
    gpc_dev = -1;
    lnh_mgmt_dev = -1;
    pfd.fd = -1;
    mgmt.status = mgmt_request_err;
    return 0;
}

int gpc::load_swk(const char *rawbinary) {
    void *h = handle_for(this);
    if (!h || !rawbinary) return -1;
    return gpc_emu_load_swk_file(h, rawbinary);
}

int gpc::start(uint64_t event_handler) {
    void *h = handle_for(this);
    if (!h) return -1;
    if (gpc_emu_start(h, event_handler) != 0) {
        std::cerr << "Ошибка запуска обработчика" << std::endl;
        return -1;
    }
    return 0;
}

int gpc::wait_ready(int timeout_ms) {
    void *h = handle_for(this);
    if (!h) return -1;
    return gpc_emu_wait_ready(h, timeout_ms);
}

void gpc::finish() {
    void *h = handle_for(this);
    if (h) gpc_emu_finish(h);
}

void gpc::sync() {
    void *h = handle_for(this);
    if (h) gpc_emu_sync(h);
}

void gpc::debug() {}

int gpc::read_nfo() {
    return handle_for(this) ? 0 : -1;
}

bool gpc::is_valid() {
    return gpc_dev >= 0 && handle_for(this) != nullptr;
}

void gpc::mq_send(uint64_t data) {
    gpc_emu_send_word(require_handle(this), data);
}

void gpc::mq_send128(uint128_t data) {
    const uint64_t lo = static_cast<uint64_t>(data);
    const uint64_t hi = static_cast<uint64_t>(data >> 64);
    mq_send(lo);
    mq_send(hi);
}

std::thread *gpc::mq_send(uint32_t bufsize, const char *buf) {
    void *h = require_handle(this);
    if (!buf || bufsize == 0) {
        throw std::invalid_argument("Некорректные параметры буфера");
    }
    std::vector<uint8_t> copy(reinterpret_cast<const uint8_t *>(buf),
                              reinterpret_cast<const uint8_t *>(buf) + bufsize);
    return new std::thread([h, data = std::move(copy)]() {
        gpc_emu_send_bytes(h, data.data(), data.size());
    });
}

uint64_t gpc::mq_receive() {
    return gpc_emu_recv_word(require_handle(this));
}

uint128_t gpc::mq_receive128() {
    const uint64_t lo = mq_receive();
    const uint64_t hi = mq_receive();
    return (static_cast<uint128_t>(hi) << 64) | lo;
}

std::thread *gpc::mq_receive(uint32_t bufsize, char *buf) {
    void *h = require_handle(this);
    if (!buf || bufsize == 0) {
        throw std::invalid_argument("Некорректные параметры буфера");
    }
    uintptr_t dst = reinterpret_cast<uintptr_t>(buf);
    return new std::thread([h, dst, bufsize]() {
        gpc_emu_recv_bytes(h, reinterpret_cast<uint8_t *>(dst), bufsize);
    });
}

// Private helpers declared in gpc_host.h; kept minimal.

int gpc::open_file(const char *) { return -1; }
void gpc::close_file(int) {}
bool gpc::validate_device_path(const char *path) {
    return path && std::strncmp(path, "/dev/gpc", 8) == 0;
}
void gpc::mq_send_thread(uint64_t, uint32_t, const char *) {}
void gpc::mq_receive_thread(uint64_t, uint32_t, char *) {}
int gpc::allocate_cloud() { return -1; }
int gpc::allocate_container() { return -1; }
int gpc::release_cloud() { return 0; }
int gpc::release_container() { return 0; }
bool gpc::try_open_device(const char *) { return false; }
bool gpc::get_all_nfo(struct lnh_nfo_all &) { return false; }
std::vector<std::pair<std::string, lnh_nfo>> gpc::get_available_cores() {
    return {};
}
