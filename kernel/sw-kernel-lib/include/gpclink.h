#ifndef GPCLINK_H_
#define GPCLINK_H_

#include <stdint.h>
#include "gpc_swk.h"

// ============================================================
//  Регистры gpc_axil_if (относительно IC_MEMORY_BASE)
// ============================================================
#define QCL_REG_PUSH_DATA       0x000
#define QCL_REG_PUSH_QID        0x008
#define QCL_REG_PUSH_COMMIT     0x010
#define QCL_REG_POP_QID         0x018
#define QCL_REG_POP_COMMIT      0x020
#define QCL_REG_STATUS_QID      0x028
#define QCL_REG_STATUS_DATA     0x030
#define QCL_REG_HAS_DATA        0x038
#define QCL_REG_SW_RESET        0x040

#define QCL_CFG_BASE            0x100
#define QCL_CFG_CONTROL         0x000
#define QCL_CFG_CAPABILITIES    0x008
#define QCL_CFG_LOCAL_MINOR     0x010
#define QCL_CFG_QUEUE_COUNT     0x018
#define QCL_CFG_LOG_TO_PHYS     0x100
#define QCL_CFG_PHYS_TO_LOG     0x200
#define QCL_CFG_DESC_BASE       0x300
#define QCL_CFG_BCAST_STATE     0xF00 
#define QCL_CFG_BCAST_BASE      0xB00
#define QCL_CFG_DIAG_BASE       0xC00

#define QCL_DESC_STRIDE         64
#define QCL_DESC_W0             0
#define QCL_DESC_W1             8
#define QCL_DESC_W2             16
#define QCL_DESC_W3             24
#define QCL_DESC_W4             32

#define QCL_PUSH_TIMEOUT        100000000ULL
#define QCL_POP_TIMEOUT         100000ULL

#define QCL_PING_ARMED       0x600D1000ULL
#define QCL_PING_OK          0x600D1001ULL
#define QCL_PING_ECHO_DONE   0x600D1002ULL

#define QCL_PING_BAD_ARGS    0xDEAD1000ULL
#define QCL_PING_PUSH_FAIL   0xDEAD1001ULL
#define QCL_PING_RECV_FAIL   0xDEAD1002ULL
#define QCL_PING_TOKEN_FAIL  0xDEAD1003ULL
#define QCL_PING_SPIN_TIMEOUT 100000000ULL
#define QCL_PING_MAX_REPLIES (QCL_INIT_MAX_QUEUES - 1)

// ============================================================
//  Формат init-сообщения (4 слова на очередь)
// ============================================================
#define QCL_INIT_MAGIC          0x514C494E49543031ULL  // "QLINIT01"
#define QCL_INIT_MAX_QUEUES     32
#define QCL_INIT_WORDS_PER_QUEUE 3
#define QCL_INIT_MAX_BCAST_PEERS 32

typedef struct {
    uint8_t  log;
    uint8_t  phys;
    uint8_t  is_out;
    uint8_t  bcast_remote_data_log;
    uint16_t  bram_base;
    uint8_t  crd_batch;
    uint16_t depth;
    uint16_t peer_minor;
    uint8_t  peer_qid;
    uint16_t credit;
    uint16_t crd_dst;
    uint8_t  crd_off;
} qcl_q_t;

typedef struct {
    uint16_t local_minor;
    uint8_t  n_queues;
    qcl_q_t  queues[QCL_INIT_MAX_QUEUES];
} qcl_local_t;

// ============================================================
//  Публичный API
// ============================================================
int qcl_init_from_host(void);
const qcl_local_t* qcl_local(void);
int qcl_phys_of_log(uint8_t log, uint8_t *phys_out, uint8_t *is_out_out);

void     qcl_push(uint8_t q_log_id, uint64_t data);
int      qcl_push_wait(uint8_t q_log_id, uint64_t data);
uint64_t qcl_pop_wait(uint8_t q_log_id);
uint64_t qcl_has_data(uint8_t q_log_id);
uint64_t qcl_status_data(void);
uint64_t qcl_cfg_read(uint32_t cfg_off);
void     qcl_soft_reset(void);

uint64_t qcl_raw_has_data(void);
uint64_t qcl_raw_push_commit(void);
uint64_t qcl_raw_pop_commit(void);

// ============================================================
//  Сброс IN-очередей (только IN, не OUT!)
// ============================================================

// Быстрый сброс: перезапись word4 для каждой IN-очереди.
// Сбрасывает nw_in_mem[phys] в (head=0, tail=0, has_data=0, credit=исходный).
// OUT-очереди НЕ трогает.
void qcl_reset_in_queues(void);

// Вычерпывание: для каждой IN-очереди делает POP, пока has_data=1.
// Возвращает число вычерпанных пакетов.
// Ограничение GUARD_PER_QUEUE=256 на каждую очередь - защита от зацикливания.
uint64_t qcl_drain_in_queues(void);

// Комбинированный сброс: reset - пауза (последовательность AXI-чтений) - drain.
// Возвращает число вычерпанных пакетов в drain-фазе.
uint64_t qcl_reset_and_drain_in_queues(uint32_t pause_iterations);

// ============================================================
//  Handler: приём полной конфигурации топологии от host
//  (регистрируется в sw_kernel_main)
// ============================================================
int qcl_apply_topology_from_host(void);
int qcl_prepare_topology_from_host(void);
int qcl_enable_credit_from_host(void);

typedef struct {
    uint64_t control;
    uint64_t queue_count;
    uint64_t local_minor;

    uint64_t push_commit;
    uint64_t push_qid_stage;
    uint64_t pop_qid_stage;
    uint64_t has_data;

    uint64_t log_to_phys;
    uint64_t desc[5];
    uint64_t diag;

    uint8_t log;
    uint8_t phys;
    uint8_t is_out;
    uint8_t found;
} qcl_debug_snapshot_t;

/*
 * Возвращает:
 *   0  - очередь найдена, снимок заполнен;
 *  -1  - log отсутствует в локальной таблице;
 *  -2  - некорректный указатель или номер очереди.
 */
int qcl_debug_snapshot(uint8_t q_log_id,
                       qcl_debug_snapshot_t *out);


uint64_t qcl_ping_receive(uint8_t in_log, uint64_t expected_token);

#endif // GPCLINK_H_
