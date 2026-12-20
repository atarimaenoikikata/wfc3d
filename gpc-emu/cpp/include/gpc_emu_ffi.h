#ifndef GPC_EMU_FFI_H
#define GPC_EMU_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void *gpc_emu_new(void);
void gpc_emu_free(void *handle);
int gpc_emu_load_swk_file(void *handle, const char *path);
int gpc_emu_load_swk_bytes(void *handle, const uint8_t *data, size_t len);
int gpc_emu_start(void *handle, uint64_t handler);
int gpc_emu_wait_ready(void *handle, int timeout_ms);
void gpc_emu_finish(void *handle);
int gpc_emu_send_bytes(void *handle, const uint8_t *data, size_t len);
int gpc_emu_recv_bytes(void *handle, uint8_t *data, size_t len);
void gpc_emu_send_word(void *handle, uint64_t word);
uint64_t gpc_emu_recv_word(void *handle);
void gpc_emu_sync(void *handle);
const char *gpc_emu_dev_path(void);
void *gpc_emu_send_bytes_async(void *handle, const uint8_t *data, size_t len);
void *gpc_emu_recv_bytes_async(void *handle, uint8_t *data, size_t len);
void *gpc_emu_send_word_async(void *handle, uint64_t word);
void gpc_emu_join(void *handle, void *thread);

#ifdef __cplusplus
}
#endif

#endif
