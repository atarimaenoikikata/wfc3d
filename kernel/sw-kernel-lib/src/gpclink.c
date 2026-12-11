#include "gpclink.h"
#include "gpc_io_swk.h"

#define QCL_REG(off) \
    (*((volatile unsigned long long *) \
       ((uintptr_t)IC_MEMORY_BASE + (off))))

/*
 * Аппаратная конфигурация текущего проекта.
 * Это число физических слотов RTL, а не количество
 * очередей в текущей топологии.
 */
#define QCL_HW_QUEUE_SLOTS 32u

// ============================================================
//  Регистры AXI-моста: offset относительно IC_MEMORY_BASE.
// ============================================================
static inline void qcl_wr(uint32_t off, uint64_t val)
{
    QCL_REG(off) = val;
}

static inline uint64_t qcl_rd(uint32_t off)
{
    return QCL_REG(off);
}

// ============================================================
//  Конфигурация контроллера: offset относительно QCL_CFG_BASE.
//  Вызывающий код НЕ добавляет QCL_CFG_BASE самостоятельно.
// ============================================================
static inline void qcl_cfg_wr(uint32_t cfg_off, uint64_t val)
{
    qcl_wr(QCL_CFG_BASE + cfg_off, val);
}

static inline uint64_t qcl_cfg_rd(uint32_t cfg_off)
{
    return qcl_rd(QCL_CFG_BASE + cfg_off);
}

/*
 * Два чтения CONTROL для паузы/readback между фазами
 * конфигурирования.
 *
 * Это не проверка конкретного значения CONTROL и не сброс
 * сетевых пакетов, уже находящихся в маршрутизаторах.
 */
static inline void qcl_cfg_readback(void)
{
    (void)qcl_cfg_rd(QCL_CFG_CONTROL);
    (void)qcl_cfg_rd(QCL_CFG_CONTROL);
}

static inline uint32_t qcl_desc_base(uint32_t phys)
{
    return QCL_CFG_DESC_BASE + phys * QCL_DESC_STRIDE;
}

static qcl_local_t g_local;

const qcl_local_t *qcl_local(void)
{
    return &g_local;
}

int qcl_phys_of_log(uint8_t log,
                    uint8_t *phys_out,
                    uint8_t *is_out_out)
{
    for (uint8_t i = 0; i < g_local.n_queues; ++i) {
        if (g_local.queues[i].log == log) {
            *phys_out   = g_local.queues[i].phys;
            *is_out_out = g_local.queues[i].is_out;
            return 0;
        }
    }

    return -1;
}

// ============================================================
//  Полная смена топологии:
//  инвалидировать ВСЕ старые маппинги и дескрипторы.
//
//  Вызывать только при выключенном контроллере / credit TX.
//
//  Нулевой word0 снимает valid. Остальные поля дескриптора
//  могут физически сохраняться, но очередь не должна
//  использоваться, пока valid=0.
// ============================================================
static void qcl_invalidate_all_queues(void)
{
    for (uint32_t p = 0; p < QCL_HW_QUEUE_SLOTS; ++p) {
        qcl_cfg_wr(QCL_CFG_LOG_TO_PHYS + p * 8u, 0);
        qcl_cfg_wr(QCL_CFG_PHYS_TO_LOG + p * 8u, 0);
        qcl_cfg_wr(qcl_desc_base(p) + QCL_DESC_W0, 0);
    }

    qcl_cfg_readback();
}

// ============================================================
//  Запись дескриптора одной очереди.
//
//  Предусловия:
//    - контроллер выключен;
//    - старые дескрипторы уже инвалидированы.
//
//  word0 с valid=1 записывается последним.
//
//  Для broadcast OUT word4 здесь НЕ записывается:
//  он должен быть записан после всех bcast_peer.
// ============================================================
static void qcl_write_queue(const qcl_q_t *q)
{
    uint32_t base = qcl_desc_base(q->phys);
    uint64_t w0 = 0;

    if (q->is_out) {
        if (q->phys == 0) {

            // BROADCAST OUT:
            //   w0[QW-1:0] = log удалённой Broadcast IN
            //   w0[17] = НЕ используется (RTL ставит QDIR_OUT аппаратно)
            //   w0[63] = valid
            w0 |= (uint64_t)(q->bcast_remote_data_log & 0x1F);
            // убрать: w0 |= 1 << 17;
            w0 |= UINT64_C(1) << 63;
            // w4 отложить (см. п. 1)

            /*
             * Broadcast word4 отложен до завершения
             * конфигурации bcast_peer.
             */
        } else {
            // UNICAST OUT.
            w0 |= (uint64_t)(q->peer_minor & 0xFFF);
            w0 |= (uint64_t)(q->peer_qid & 0x1F) << 12;
            w0 |= UINT64_C(1) << 17;
            w0 |= UINT64_C(1) << 63;

            qcl_cfg_wr(base + QCL_DESC_W4,
                       (uint64_t)(q->credit & 0x3FF));
        }
    } else {
        // IN: BRAM base и depth.
        uint64_t w1 = 0;
        w1 |= (uint64_t)(q->bram_base & 0x1FF);
        w1 |= (uint64_t)(q->depth & 0xFFFF) << 32;

        qcl_cfg_wr(base + QCL_DESC_W1, w1);

        // IN: credit batch, 0 означает программный default=4.
        qcl_cfg_wr(base + QCL_DESC_W2,
                   (uint64_t)(q->crd_batch ? q->crd_batch : 4));

        // IN: адрес возврата credit.
        uint64_t w3 = 0;
        w3 |= (uint64_t)(q->crd_dst & 0xFFF);
        w3 |= (uint64_t)(q->peer_qid & 0x1F) << 12;
        w3 |= (uint64_t)(q->crd_off & 0xFF) << 17;

        qcl_cfg_wr(base + QCL_DESC_W3, w3);

        // IN: начальное состояние очереди.
        qcl_cfg_wr(base + QCL_DESC_W4,
                   (uint64_t)(q->credit & 0x3FF));

        // IN: ожидаемый отправитель, направление IN, valid.
        w0 |= (uint64_t)(q->peer_minor & 0xFFF);
        w0 |= UINT64_C(1) << 63;
    }

    // Активировать дескриптор после записи его параметров.
    qcl_cfg_wr(base + QCL_DESC_W0, w0);
}

// ============================================================
//  Программный сброс текущих операций.
//
//  Это НЕ полная очистка дескрипторов и маппингов.
// ============================================================
void qcl_soft_reset(void)
{
    qcl_wr(QCL_REG_SW_RESET, 1);
    (void)qcl_rd(QCL_REG_HAS_DATA);
    (void)qcl_rd(QCL_REG_HAS_DATA);
}


// ============================================================
//  Phase 1: PREPARE.
//  Сбрасывает ТОЛЬКО свой контроллер и своё программное состояние.
//  Router pipelines (tx_request_handler / transit_assembler /
//  local_delivery_unit / slot_classifier) НЕ трогает - они общие
//  для всех ядер на этом FPGA.
// ============================================================
int qcl_prepare_topology_from_host(void)
{
    // 1. Disable: никаких новых push'ей и credit'ов.
    qcl_cfg_wr(QCL_CFG_CONTROL, 0);
    qcl_cfg_readback();

    // 2. Soft reset ТОЛЬКО своего gpcredit_controller
    //    (существующий sw_reset_i во внутренних регистрах контроллера).
    qcl_soft_reset();

    // 3. Полная инвалидация всех 32 слотов.
    g_local.n_queues = 0;
    for (uint32_t p = 0; p < QCL_HW_QUEUE_SLOTS; ++p) {
        qcl_cfg_wr(QCL_CFG_LOG_TO_PHYS + p * 8u, 0);
        qcl_cfg_wr(QCL_CFG_PHYS_TO_LOG + p * 8u, 0);
        qcl_cfg_wr(qcl_desc_base(p) + QCL_DESC_W0, 0);
    }
    qcl_cfg_readback();

    // 4. КЛЮЧЕВОЙ МОМЕНТ: выдержка на дренаж.
    //    Пока у нас valid=0, любой in-flight пакет долетает до
    //    адресата и отбрасывается в rx_mapping_valid_r2=0.
    //    На N=7 (7 хопов × ~20 тактов + буферы ~700 слотов)
    //    10000 AXI-чтений с запасом покрывает полный дренаж.
    for (int i = 0; i < 10000; ++i)
        (void)qcl_rd(QCL_REG_HAS_DATA);

    return 0;
}

static int qcl_apply_cfg_from_mq(void)
{
    // ===== Phase 2: APPLY =====
    // Предусловие: qcl_prepare_topology_from_host() уже отработал
    //              и БАРЬЕР 1 пройден. Никаких in-flight пакетов нет.

    // 1. Сброс diag-флагов (при enable=0, credit_tx=0).
    qcl_cfg_wr(QCL_CFG_CONTROL, UINT64_C(1) << 2);   // clear=1
    qcl_cfg_readback();
    qcl_cfg_wr(QCL_CFG_CONTROL, 0);
    qcl_cfg_readback();

    // 2. Заголовок из MQ.
    uint64_t magic = mq_receive();
    if (magic != QCL_INIT_MAGIC) return -1;

    uint64_t w1 = mq_receive();
    g_local.local_minor = (uint16_t)(w1 & 0xFFFF);
    uint8_t queue_count  = (uint8_t)((w1 >> 16) & 0xFF);
    /* credit_tx_en игнорируется в Phase 2 - включим в Phase 3 */
    uint8_t n_queues     = (uint8_t)((w1 >> 25) & 0x7F);
    if (n_queues > QCL_INIT_MAX_QUEUES) return -2;

    uint64_t w2 = mq_receive();
    uint8_t n_bcast_peers = (uint8_t)(w2 & 0xFF);
    if (n_bcast_peers > QCL_INIT_MAX_BCAST_PEERS) return -3;

    // 3. Принять все wa/wb/wc из MQ (раскладка полей - как раньше,
    //    с фиксом bit-overlap, см. ниже).
    for (uint8_t i = 0; i < n_queues; ++i) {
        uint64_t wa = mq_receive();
        uint64_t wb = mq_receive();
        uint64_t wc = mq_receive();
        qcl_q_t *q = &g_local.queues[i];
        q->phys      = (uint8_t)(wa & 0xFF);
        q->log       = (uint8_t)((wa >> 8) & 0xFF);
        q->is_out    = (uint8_t)((wa >> 16) & 0x01);
        q->bram_base = (uint16_t)((wa >> 17) & 0x1FF);
        q->crd_batch = (uint8_t)((wa >> 26) & 0x7F);
        q->bcast_remote_data_log = (uint8_t)((wa >> 33) & 0x1F);  // FIXED
        q->depth      = (uint16_t)(wb & 0xFFFF);
        q->peer_minor = (uint16_t)((wb >> 16) & 0xFFFF);
        q->peer_qid   = (uint8_t)((wb >> 32) & 0xFF);
        q->credit     = (uint16_t)((wb >> 40) & 0xFFFF);
        q->crd_dst = (uint16_t)(wc & 0xFFF);
        q->crd_off = (uint8_t)((wc >> 17) & 0xFF);
    }

    // 4. LOCAL_MINOR и QUEUE_COUNT.
    qcl_cfg_wr(QCL_CFG_LOCAL_MINOR, (uint64_t)g_local.local_minor);
    qcl_cfg_wr(QCL_CFG_QUEUE_COUNT, (uint64_t)queue_count);

    // 5. Маппинги log<->phys.
    for (uint8_t i = 0; i < n_queues; ++i) {
        const qcl_q_t *q = &g_local.queues[i];
        qcl_cfg_wr(QCL_CFG_LOG_TO_PHYS + (uint32_t)q->log * 8u,
                   (uint64_t)(q->phys & 0x1F) | (UINT64_C(1) << 63));
        qcl_cfg_wr(QCL_CFG_PHYS_TO_LOG + (uint32_t)q->phys * 8u,
                   (uint64_t)(q->log & 0x1F) | (UINT64_C(1) << 63));
    }

    // 6. Дескрипторы (broadcast w4 отложен).
    for (uint8_t i = 0; i < n_queues; ++i)
        qcl_write_queue(&g_local.queues[i]);

    // 7. bcast_peer.
    uint64_t peers[QCL_INIT_MAX_BCAST_PEERS];
    for (uint8_t k = 0; k < n_bcast_peers; ++k)
        peers[k] = mq_receive();

    for (uint8_t k = 0; k < n_bcast_peers; ++k)
        qcl_cfg_wr(QCL_CFG_BCAST_BASE + (uint32_t)k * 8u, peers[k]);
    for (uint32_t k = n_bcast_peers; k < QCL_INIT_MAX_BCAST_PEERS; ++k)
        qcl_cfg_wr(QCL_CFG_BCAST_BASE + k * 8u, 0);
    qcl_cfg_readback();

    // 8. broadcast w4 - строго после bcast_peer.
    for (uint8_t i = 0; i < n_queues; ++i) {
        const qcl_q_t *q = &g_local.queues[i];
        if (q->is_out && q->phys == 0)
            qcl_cfg_wr(qcl_desc_base(q->phys) + QCL_DESC_W4,
                       (uint64_t)(q->credit & 0x3FF));
    }
    qcl_cfg_readback();

    g_local.n_queues = n_queues;

    // 9. Enable WITHOUT credit_tx (Phase 3 включит кредиты).
    qcl_cfg_wr(QCL_CFG_CONTROL, UINT64_C(1));
    qcl_cfg_readback();

    return 0;
}

// ============================================================
//  Phase 3: ENABLE CREDIT.
//  Вызывается ТОЛЬКО после БАРЬЕРА 2 (все ядра закончили Phase 2).
// ============================================================
int qcl_enable_credit_from_host(void)
{
    qcl_cfg_wr(QCL_CFG_CONTROL, UINT64_C(1) | (UINT64_C(1) << 3));
    qcl_cfg_readback();

    // Дать credit-сканеру выдать стартовые кредиты.
    for (int i = 0; i < 500; ++i)
        (void)qcl_rd(QCL_REG_HAS_DATA);

    return 0;
}

// ============================================================
//  Handler: приём топологии от host.
// ============================================================
int qcl_apply_topology_from_host(void)
{
    return qcl_apply_cfg_from_mq();
}

// ============================================================
//  PUSH.
//
//  PUSH_COMMIT read:
//    bit 0 - push_ready;
//    bit 1 - push_busy.
//
//  Здесь ожидаем освобождения слота моста по busy.
//  После COMMIT снятие busy означает передачу запроса
//  контроллеру, но не подтверждение доставки получателю.
// ============================================================
void qcl_push(uint8_t q_log_id, uint64_t data)
{
    qcl_push_wait(q_log_id, data);
}

int qcl_push_wait(uint8_t q_log_id, uint64_t data)
{
    uint8_t phys, is_out;

    if (qcl_phys_of_log(q_log_id, &phys, &is_out) != 0)
        return 0;

    if (!is_out)
        return 0;

    uint64_t i;

    // Освободить слот предыдущего запроса в мосте.
    for (i = 0; i < QCL_PUSH_TIMEOUT; ++i) {
        uint64_t st = qcl_rd(QCL_REG_PUSH_COMMIT);

        if ((st & UINT64_C(2)) == 0)
            break;
    }

    if (i == QCL_PUSH_TIMEOUT)
        return 0;

    qcl_wr(QCL_REG_PUSH_DATA, data);
    qcl_wr(QCL_REG_PUSH_QID, (uint64_t)q_log_id);
    qcl_wr(QCL_REG_PUSH_COMMIT, 1);

    // Дождаться передачи запроса из моста контроллеру.
    for (i = 0; i < QCL_PUSH_TIMEOUT; ++i) {
        uint64_t st = qcl_rd(QCL_REG_PUSH_COMMIT);

        if ((st & UINT64_C(2)) == 0)
            return 1;
    }

    return 0;
}

// ============================================================
//  HAS_DATA по логическому номеру очереди.
// ============================================================
uint64_t qcl_has_data(uint8_t q_log_id)
{
    uint8_t phys, is_out;

    if (qcl_phys_of_log(q_log_id, &phys, &is_out) != 0)
        return 0;

    if (is_out)
        return 0;

    uint64_t mask = UINT64_C(1) << phys;

    return (qcl_rd(QCL_REG_HAS_DATA) & mask) ? 1 : 0;
}

uint64_t qcl_status_data(void)
{
    return qcl_rd(QCL_REG_STATUS_DATA);
}

/*
 * Сохранён внешний интерфейс qcl_cfg_read().
 * Внутри используем единый helper qcl_cfg_rd().
 */
uint64_t qcl_cfg_read(uint32_t cfg_off)
{
    return qcl_cfg_rd(cfg_off);
}

uint64_t qcl_raw_has_data(void)
{
    return qcl_rd(QCL_REG_HAS_DATA);
}

uint64_t qcl_raw_push_commit(void)
{
    return qcl_rd(QCL_REG_PUSH_COMMIT);
}

uint64_t qcl_raw_pop_commit(void)
{
    return qcl_rd(QCL_REG_POP_COMMIT);
}

static int qcl_queue_pop_count(uint8_t q_log_id,
                               uint8_t phys,
                               uint16_t *pop_count)
{
    qcl_wr(QCL_REG_STATUS_QID, (uint64_t)q_log_id);

    for (uint64_t i = 0; i < QCL_POP_TIMEOUT; ++i) {
        uint64_t diag_before =
            qcl_cfg_rd(QCL_CFG_DIAG_BASE + (uint32_t)phys * 8u);
        uint64_t status = qcl_rd(QCL_REG_STATUS_DATA);
        uint64_t diag_after =
            qcl_cfg_rd(QCL_CFG_DIAG_BASE + (uint32_t)phys * 8u);
        uint16_t rx_before = (uint16_t)(diag_before >> 16);
        uint16_t rx_after = (uint16_t)(diag_after >> 16);

        if (((status >> 8) & UINT64_C(0xFF)) == phys &&
            rx_before == rx_after) {
            uint16_t occupancy = (uint16_t)(status >> 48);
            *pop_count = (uint16_t)(rx_before - occupancy);
            return 1;
        }
    }

    return 0;
}

// ============================================================
//  POP: чтение результата только после завершения операции.
// ============================================================
uint64_t qcl_pop_wait(uint8_t q_log_id)
{
    uint8_t phys, is_out;

    if (qcl_phys_of_log(q_log_id, &phys, &is_out) != 0 || is_out)
        return 0;

    uint16_t before = 0;
    if (!qcl_queue_pop_count(q_log_id, phys, &before))
        return 0;

    qcl_wr(QCL_REG_POP_QID, (uint64_t)q_log_id);
    qcl_wr(QCL_REG_POP_COMMIT, 1);

    for (uint64_t i = 0; i < QCL_POP_TIMEOUT; ++i) {
        uint16_t after = before;
        if (qcl_queue_pop_count(q_log_id, phys, &after) && after != before)
            return qcl_rd(QCL_REG_POP_COMMIT);
    }

    return 0;
}

// ============================================================
//  Быстрый сброс состояния IN-очередей через word4.
//
//  word0 НЕ обнуляем: конфигурация и valid сохраняются.
// ============================================================
void qcl_reset_in_queues(void)
{
    for (uint8_t i = 0; i < g_local.n_queues; ++i) {
        const qcl_q_t *q = &g_local.queues[i];

        if (q->is_out)
            continue;

        uint32_t base = qcl_desc_base(q->phys);

        qcl_cfg_wr(base + QCL_DESC_W4,
                   (uint64_t)(q->credit & 0x3FF));
    }
}

// ============================================================
//  Вычерпывание IN-очередей через подтвержденный POP.
// ============================================================
uint64_t qcl_drain_in_queues(void)
{
    uint64_t drained = 0;
    const uint64_t GUARD_PER_QUEUE = 256;

    for (uint8_t i = 0; i < g_local.n_queues; ++i) {
        const qcl_q_t *q = &g_local.queues[i];

        if (q->is_out)
            continue;

        for (uint64_t g = 0; g < GUARD_PER_QUEUE; ++g) {
            if (qcl_has_data(q->log) == 0)
                break;

            (void)qcl_pop_wait(q->log);
            ++drained;
        }
    }

    return drained;
}

// ============================================================
//  Комбинированный сброс: reset -> пауза -> drain.
// ============================================================
uint64_t qcl_reset_and_drain_in_queues(uint32_t pause_iterations)
{
    qcl_reset_in_queues();

    for (uint32_t k = 0; k < pause_iterations; ++k)
        (void)qcl_rd(QCL_REG_HAS_DATA);

    return qcl_drain_in_queues();
}

int qcl_debug_snapshot(uint8_t q_log_id,
                       qcl_debug_snapshot_t *out)
{
    if (out == 0 || q_log_id >= QCL_HW_QUEUE_SLOTS)
        return -2;

    *out = (qcl_debug_snapshot_t){0};
    out->log = q_log_id;

    /*
     * Только безопасные чтения.
     * POP_COMMIT здесь намеренно отсутствует.
     */
    out->control =
        qcl_cfg_rd(QCL_CFG_CONTROL);

    out->queue_count =
        qcl_cfg_rd(QCL_CFG_QUEUE_COUNT);

    out->local_minor =
        qcl_cfg_rd(QCL_CFG_LOCAL_MINOR);

    out->push_commit =
        qcl_rd(QCL_REG_PUSH_COMMIT);

    out->push_qid_stage =
        qcl_rd(QCL_REG_PUSH_QID);

    out->pop_qid_stage =
        qcl_rd(QCL_REG_POP_QID);

    out->has_data =
        qcl_rd(QCL_REG_HAS_DATA);

    out->log_to_phys =
        qcl_cfg_rd(QCL_CFG_LOG_TO_PHYS +
                   (uint32_t)q_log_id * 8u);

    uint8_t phys;
    uint8_t is_out;

    if (qcl_phys_of_log(q_log_id, &phys, &is_out) != 0)
        return -1;

    if (phys >= QCL_HW_QUEUE_SLOTS)
        return -2;

    out->phys   = phys;
    out->is_out = is_out;
    out->found  = 1;

    uint32_t base = qcl_desc_base(phys);

    out->desc[0] = qcl_cfg_rd(base + QCL_DESC_W0);
    out->desc[1] = qcl_cfg_rd(base + QCL_DESC_W1);
    out->desc[2] = qcl_cfg_rd(base + QCL_DESC_W2);
    out->desc[3] = qcl_cfg_rd(base + QCL_DESC_W3);
    out->desc[4] = qcl_cfg_rd(base + QCL_DESC_W4);

    out->diag =
        qcl_cfg_rd(QCL_CFG_DIAG_BASE +
                   (uint32_t)phys * 8u);

    return 0;
}

uint64_t qcl_ping_receive(uint8_t in_log,
                                 uint64_t expected_token)
{
    uint8_t phys = 0;
    uint8_t is_out = 0;

    if (qcl_phys_of_log(in_log, &phys, &is_out) != 0 || is_out)
        return QCL_PING_BAD_ARGS;

    uint64_t spins = 0;

    while (!qcl_has_data(in_log)) {
        if (++spins >= QCL_PING_SPIN_TIMEOUT)
            return QCL_PING_RECV_FAIL;
    }

    uint64_t got = qcl_pop_wait(in_log);

    if (got != expected_token)
        return QCL_PING_TOKEN_FAIL;

    return QCL_PING_OK;
}
