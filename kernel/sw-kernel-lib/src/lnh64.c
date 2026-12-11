/*
 * lnh64.c
 *
 * sw_kernel library
 *
 *  Created on: January 14, 2023
 *      Author: A.Popov
 */

#include "lnh64.h"

using namespace std;

//====================================================
// Глобальная структура ядра Leonhard
//====================================================

lnh lnh_core;

static bool lnh_receive_mailbox_result(uint8_t first_id);

//====================================================
// Аппаратный сброс процессора Leonhard
//====================================================

void lnh_hw_reset() {
    //Reset Leonhard and RISCV, clock pulse formed automatically
    LNH_CNTL = RESET_GPN;
    LNH_CNTL = 0ull;
}

//====================================================
// Програмный сброс процессора Leonhard
//====================================================

void lnh_sw_reset() {
    //Delete all structures, that requires O(1) for each
    for (unsigned long long int i=1; i<lnh_s_count; i++) lnh_del_str_sync(i);
    //Reset TSC counter
    LNH_CNTL = (1ull<<RESET_TSC);
}

//====================================================
// Инициализация структуры
//====================================================

void lnh_init(bool clear_structures) {
    //Initialise Leonhard microprocessor descriptor
    //Set AXI4 buffers and pointers
    lnh_core.buf32_ptr = &(lnh_core.buf32);
    lnh_core.buf64_ptr = &(lnh_core.buf64);
    lnh_core.buf128_ptr = &(lnh_core.buf128);
    //now check memory controller BIST status
    lnh_core.result.status = LNH_STATE;
    //Get partition and region
    lnh_core.partition.data_partition=(lnh_core.result.status>>LNH_DATA_PARTITION) & 0x7;
	lnh_core.partition.index_partition=(lnh_core.result.status>>LNH_INDEX_PARTITION) & 0x7;
	lnh_core.partition.index_region=(lnh_core.result.status>>LNH_INDEX_REGION) & 0x3;
    //Send Hardware Reset signal to Leonhard
    #ifdef LNH_HW_RESET_ENABLE
    lnh_hw_reset();
    #endif
    //Delete all structures
    if (clear_structures) lnh_sw_reset();
	//Initialise IO credits
    lnh_core.axi2lnh_queue_credits = AXI2LNH_QUEUE_CREDITS_MAX;
}

//=======================================================================
// Преобразовать float в uint для хранения в целочисленном порядке ключей
//=======================================================================

uint32_t float2uint(float value){

    return * (uint32_t *)&value + (1<<31);
}

//=======================================================================
// Преобразовать uint в float для хранения в целочисленном порядке ключей
//=======================================================================

float uint2float(uint32_t value){

    uint32_t tmp = value + (1<<31);
    return *(float *)&tmp;
}


//=======================================================================
// Преобразовать double в ull для хранения в целочисленном порядке ключей
//=======================================================================

uint64_t double2ull(double value){

    return * (uint64_t *)&value + (1ull<<63);
}

//=======================================================================
// Преобразовать ull в double для хранения в целочисленном порядке ключей
//=======================================================================

double ull2double(uint64_t value){

    uint64_t tmp = value + (1ull<<63);
    return *(double *)&tmp;
}



//====================================================
// Служебная команда ожидания готовности очереди
//====================================================

void lnh_sync() {
	// RTL включает в ALL_DONE пустую очередь и завершение промежуточных стадий.
	while ((LNH_STATE & (1ULL << SPU_ALL_DONE)) == 0);
}

//=========================================================================================
// Служебная команда ожидания готовности очереди и записи рузультата в регистр mailbox
//=========================================================================================

void lnh_syncm(int mbr) {
	// Очередь пуста и процеcсор готов к выполнению следующей команды (двойная проверка)
	lnh_sync();
    // Результат записан в регистр mailbox
    while ((LNH_STATE & ( 1ull<<MBOX_VFLAG[mbr]  )) == 0ull );
    //do {lnh_rd_reg64_byval(LNH_STATE); wait;} while ((lnh_core.buf64 & ( 1ull<<MBOX_VFLAG[mbr] )) == 0ull);
}


//====================================================
// Команды с ожиданием результата без очереди
//====================================================

//====================================================
// Добавление (Структура, Ключ, Значение)
//====================================================

bool lnh_ins_sync(uint64_t str, uint128_t key, uint64_t value)
{
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        VAL2LNH = value;
    	CMD2LNH = (INS<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// Удаление (Структура, Ключ)
//====================================================

bool lnh_del_sync(uint64_t str, uint128_t key) {

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (DEL<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    const uint64_t key_lo = LNH2KEY;
	    const uint64_t key_hi = LNH2KEYH;
	    lnh_core.result.key = (static_cast<uint128_t>(key_hi) << 64) | key_lo;
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// Мощность (Структура)
//====================================================

uint32_t lnh_get_num(uint64_t str) {
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

	//запись исходных данных
		CMD2LNH =  (NOP<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();
        
        return CARDINALITY;
}

//====================================================
// Удаление структуры (Структура)
//====================================================

bool lnh_del_str_sync(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (DELSTR<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}


//====================================================
// Сжатие (Структура)
//====================================================

bool lnh_sq_sync(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (SQUIZ<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// ИЛИ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_or_sync(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (POR<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// И (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_and_sync(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (PAND<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// НЕ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_not_sync(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (PNOT<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// LSEQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_lseq_sync(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (LSEQ<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}


//====================================================
// LS (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_ls_sync(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (LS<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// GREQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_greq_sync(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (GREQ<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//====================================================
// GR (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_gr_sync(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (GR<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

//=================================================================================
// GRLS (Ключ левой границы, Ключ правой границы, Структура1, Структура результата)
//=================================================================================

bool lnh_grls_sync(uint128_t key_gr, uint128_t key_ls, uint64_t A, uint64_t R) {

    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key_gr).lo;
	    KEY2LNHH = to_uint128_u(key_gr).hi;
	    GRLSKEY2LNH  = to_uint128_u(key_ls).lo;
	    GRLSKEY2LNHH = to_uint128_u(key_ls).hi;
	    CMD2LNH = (GRLS<<lnh_cmd)|str;

    //ожидание готовности очереди команд
		lnh_sync();

    //чтение результата
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}



//====================================================
// Поиск (Структура, Ключ, Результат)
//====================================================

static bool lnh_read_result() {
    lnh_sync();
    const uint64_t key_lo = LNH2KEY;
    const uint64_t key_hi = LNH2KEYH;
    lnh_core.result.key = (static_cast<uint128_t>(key_hi) << 64) | key_lo;
    lnh_core.result.value = LNH2VAL;
    lnh_core.result.status = LNH_STATE;
    return (lnh_core.result.status & (1ULL << SPU_ERROR_FLAG)) == 0;
}

bool lnh_search(uint64_t str, uint128_t key){
    lnh_axi2lnh_queue_credits_check;
    KEY2LNH = static_cast<uint64_t>(key);
    KEY2LNHH = static_cast<uint64_t>(key >> 64);
    CMD2LNH = (SEARCH << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// Следующий (Структура, Ключ, Результат)
//====================================================

bool lnh_next(uint64_t str, uint128_t key){
    lnh_axi2lnh_queue_credits_check;
    KEY2LNH = static_cast<uint64_t>(key);
    KEY2LNHH = static_cast<uint64_t>(key >> 64);
    CMD2LNH = (NEXT << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// Предыдущий (Структура, Ключ, Результат)
//====================================================

bool lnh_prev(uint64_t str, uint128_t key){
    lnh_axi2lnh_queue_credits_check;
    KEY2LNH = static_cast<uint64_t>(key);
    KEY2LNHH = static_cast<uint64_t>(key >> 64);
    CMD2LNH = (PREV << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// Меньший (Структура, Ключ, Результат)
//====================================================

bool lnh_nsm(uint64_t str, uint128_t key){
    lnh_axi2lnh_queue_credits_check;
    KEY2LNH = static_cast<uint64_t>(key);
    KEY2LNHH = static_cast<uint64_t>(key >> 64);
    CMD2LNH = (NSM << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// Больший (Структура, Ключ, Результат)
//====================================================

bool lnh_ngr(uint64_t str, uint128_t key){
    lnh_axi2lnh_queue_credits_check;
    KEY2LNH = static_cast<uint64_t>(key);
    KEY2LNHH = static_cast<uint64_t>(key >> 64);
    CMD2LNH = (NGR << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// Меньший (Структура, Ключ, Результат)
//====================================================

bool lnh_nsm_signed(uint64_t str, __int128_t key){

	bool nsm_exists = lnh_nsm(str,(uint128_t)key);
	if (key<0 && nsm_exists && (static_cast<uint64_t>(lnh_core.result.key >> 64)<(1ull<<35)))
		return false;
	if ((key>=0) && !nsm_exists && (lnh_search(str,(__int128_t)-1)))
		return true; 
	if ((key>=0) && !nsm_exists && (lnh_nsm(str,(__int128_t)-1)) && (static_cast<uint64_t>(lnh_core.result.key >> 64)<(1ull<<35)))
		return false;
	return nsm_exists;

}

//====================================================
// Больший (Структура, Ключ, Результат)
//====================================================

bool lnh_ngr_signed(uint64_t str, __int128_t key){

	bool ngr_exists = lnh_ngr(str,(uint128_t)key);

	if (key>=0 && ngr_exists && (static_cast<uint64_t>(lnh_core.result.key >> 64)>=(1ull<<35)))
		return false;
	if ((key<0) && !ngr_exists && (lnh_search(str,(uint128_t)0ull)))
		return true; 
	if ((key<0) && !ngr_exists && (lnh_ngr(str,(uint128_t)0ull)) && (static_cast<uint64_t>(lnh_core.result.key >> 64)>=(1ull<<35)))
		return false;
	return ngr_exists;

}

//====================================================
// MIN (Структура, Результат)
//====================================================

bool lnh_get_first(uint64_t str){
    lnh_axi2lnh_queue_credits_check;
    CMD2LNH = (FST << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// MAX (Структура, Результат)
//====================================================

bool lnh_get_last(uint64_t str){
    lnh_axi2lnh_queue_credits_check;
    CMD2LNH = (LST << lnh_cmd) | str;
    return lnh_read_result();
}

//====================================================
// MIN (Структура, Результат) знаковый
//====================================================

bool lnh_get_first_signed(uint64_t str){

	//Если есть числа из отрицателього диапазона
	if (lnh_ngr(str,((uint128_t)1<<99)-1)) return true;
	//Иначе выбрать из положительного диапазона
	else return lnh_get_first(str);

}

//====================================================
// MAX (Структура, Результат) знаковый
//====================================================

bool lnh_get_last_signed(uint64_t str){

	//Если есть числа из положительного диапазона
	if (lnh_nsm(str,((uint128_t)1<<99))) return true;
	//Иначе выбрать из положительного диапазона
	else return lnh_get_last(str);

}


//====================================================
// Команды без ожидания результата и запиью в очередь
//====================================================

//====================================================
// Добавление (Структура, Ключ, Значение)
//====================================================

bool lnh_ins_syncq(uint64_t str, uint128_t key, uint64_t value)
{
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        VAL2LNH = value;
    	CMD2LNH =  (INSQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Удаление (Структура, Ключ)
//====================================================

bool lnh_del_syncq(uint64_t str, uint128_t key) {

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (DELQ<<lnh_cmd)|str;

    //results
		return true;

}

//====================================================
// Мощность (Структура)
//====================================================

uint32_t lnh_get_numq(uint64_t str) {
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

        CMD2LNH = (NUMQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Удаление структуры (Структура)
//====================================================

bool lnh_del_str_syncq(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (DELSTRQ<<lnh_cmd)|str;

    //results
		return true;
}


//====================================================
// Сжатие (Структура)
//====================================================

bool lnh_sq_syncq(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (SQUIZQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// ИЛИ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_or_syncq(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (PORQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// И (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_and_syncq(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (PANDQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// НЕ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_not_syncq(uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (PNOTQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// LSEQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_lseq_syncq(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (LSEQQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// LS (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_ls_syncq(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (LSQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// GREQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_greq_syncq(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (GREQQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// GR (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_gr_syncq(uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (GRQ<<lnh_cmd)|str;

    //results
		return true;
}

//=================================================================================
// GRLS (Ключ левой границы, Ключ правой границы, Структура1, Структура результата)
//=================================================================================

bool lnh_grls_syncq(uint128_t key_gr, uint128_t key_ls, uint64_t A, uint64_t R) {

    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key_gr).lo;
	    KEY2LNHH = to_uint128_u(key_gr).hi;
	    GRLSKEY2LNH  = to_uint128_u(key_ls).lo;
	    GRLSKEY2LNHH = to_uint128_u(key_ls).hi;
	    CMD2LNH = (GRLSQ<<lnh_cmd)|str;

    //results
		return true;
}



//====================================================
// Поиск (Структура, Ключ, Результат)
//====================================================

bool lnh_searchq(uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (SEARCHQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Следующий (Структура, Ключ, Результат)
//====================================================

bool lnh_nextq(uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (NEXTQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Предыдущий (Структура, Ключ, Результат)
//====================================================

bool lnh_prevq(uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (PREVQ<<lnh_cmd)|str;

    //results
		return true;

}

//====================================================
// Меньший (Структура, Ключ, Результат)
//====================================================

bool lnh_nsmq(uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (NSMQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Больший (Структура, Ключ, Результат)
//====================================================

bool lnh_ngrq(uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (NGRQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// MIN (Структура, Результат)
//====================================================

bool lnh_get_firstq(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (FSTQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// MAX (Структура, Результат)
//====================================================

bool lnh_get_lastq(uint64_t str){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
    	CMD2LNH = (LSTQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Чтение результата из очереди
//====================================================

bool lnh_get_q() {

	//ожидание готовности очереди
	    while ((LNH_STATE & (1<<SPU_ALL_DONE))==0);
 
	//чтение результата
	    const uint64_t key_lo = LNH2KEY;
	    const uint64_t key_hi = LNH2KEYH;
	    lnh_core.result.key = (static_cast<uint128_t>(key_hi) << 64) | key_lo;
	    lnh_core.result.value = LNH2VAL;
	    lnh_core.result.status = LNH_STATE;

    //results
	    if ((lnh_core.result.status & (1<<SPU_ERROR_FLAG)) != 0) {
			return false;
		} else {
			return true;
		}
}

static uint64_t lnh_read_mailbox_word(uint8_t word) {
    volatile uint64_t *reg = (volatile uint64_t *)(
        (uintptr_t)AXL4LNH64_BASE +
        (uintptr_t)(16 + word) * sizeof(uint64_t));
    return *reg;
}

static uint64_t lnh_mailbox_result_mask(uint8_t first_id) {
    return (1ULL << MBOX_VFLAG[first_id]) |
           (1ULL << MBOX_VFLAG[first_id + 1]) |
           (1ULL << MBOX_VFLAG[first_id + 2]);
}

static bool lnh_receive_mailbox_result(uint8_t first_id) {
    lnh_sync();
    const uint64_t ready_mask = lnh_mailbox_result_mask(first_id);
    while ((LNH_STATE & ready_mask) != ready_mask) {}

    const uint8_t key_word = first_id * 2;
    const uint8_t value_word = key_word + 2;
    const uint8_t status_word = key_word + 4;
    // Старшую половину читаем один раз: это сбрасывает содержимое и valid mailbox.
    const uint64_t key_lo = lnh_read_mailbox_word(key_word);
    const uint64_t key_hi = lnh_read_mailbox_word(key_word + 1);
    lnh_core.result.key = (static_cast<uint128_t>(key_hi) << 64) | key_lo;
    lnh_core.result.value = lnh_read_mailbox_word(value_word);
    (void)lnh_read_mailbox_word(value_word + 1);
    lnh_core.result.status = lnh_read_mailbox_word(status_word);
    (void)lnh_read_mailbox_word(status_word + 1);
    return (lnh_core.result.status & (1ULL << SPU_ERROR_FLAG)) == 0;
}

bool lnh_search_mailbox(uint64_t str, uint128_t key) {
    const uint8_t first_id = 0;
    return lnh_searchm(first_id, first_id + 1, first_id + 2, str, key) &&
           lnh_receive_mailbox_result(first_id);
}

bool lnh_nsm_mailbox(uint64_t str, uint128_t key) {
    const uint8_t first_id = 0;
    return lnh_nsmm(first_id, first_id + 1, first_id + 2, str, key) &&
           lnh_receive_mailbox_result(first_id);
}

bool lnh_ngr_mailbox(uint64_t str, uint128_t key) {
    const uint8_t first_id = 0;
    return lnh_ngrm(first_id, first_id + 1, first_id + 2, str, key) &&
           lnh_receive_mailbox_result(first_id);
}




//====================================================
// Команды без ожидания результата с записью в mbox
//====================================================


//====================================================
// Добавление (Структура, Ключ, Значение)
//====================================================

bool lnh_ins_syncm(int st_mreg, uint64_t str, uint128_t key, uint64_t value)
{
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        VAL2LNH = value;
    	CMD2LNH =  (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(INS<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Удаление (Структура, Ключ)
//====================================================

bool lnh_del_syncm(int st_mreg, uint64_t str, uint128_t key) {

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(DEL<<lnh_cmd)|str;

    //results
		return true;

}

//====================================================
// Мощность (Структура)
//====================================================

uint32_t lnh_get_numm(uint64_t str) {
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

        CMD2LNH = (MBOX_FAKE_ID<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(NOP<<lnh_cmd)|str;

    //ожидание готовности очереди команд
        lnh_syncm(MBOX_FAKE_ID);

    //results
 	    uint64_t tmp = lnh_get_m(mrf);

	    (void)lnh_get_m(mr7h);
    return static_cast<uint32_t>(tmp >> 32);

}

//====================================================
// Удаление структуры (Структура)
//====================================================

bool lnh_del_str_syncm(int st_mreg, uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(DELSTR<<lnh_cmd)|str;

    //results
		return true;
}


//====================================================
// Сжатие (Структура)
//====================================================

bool lnh_sq_syncm(int st_mreg, uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(SQUIZ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// ИЛИ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_or_syncm(int st_mreg, uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(POR<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// И (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_and_syncm(int st_mreg, uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(PAND<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// НЕ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_not_syncm(int st_mreg, uint64_t A, uint64_t B, uint64_t R){
    uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(PNOT<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// LSEQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_lseq_syncm(int st_mreg, uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(LSEQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// LS (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_ls_syncm(int st_mreg, uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(LS<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// GREQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_greq_syncm(int st_mreg, uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(GREQ<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// GR (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_gr_syncm(int st_mreg, uint128_t key, uint64_t A, uint64_t R){
    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(GR<<lnh_cmd)|str;

    //results
		return true;
}

//=================================================================================
// GRLS (Ключ левой границы, Ключ правой границы, Структура1, Структура результата)
//=================================================================================

bool lnh_grls_syncm(int st_mreg, uint128_t key_gr, uint128_t key_ls, uint64_t A, uint64_t R) {

    uint64_t str = (A<<lnh_s)|(R<<0);
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key_gr).lo;
	    KEY2LNHH = to_uint128_u(key_gr).hi;
	    GRLSKEY2LNH  = to_uint128_u(key_ls).lo;
	    GRLSKEY2LNHH = to_uint128_u(key_ls).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(MBOX_FAKE_ID<<lnh_mbox_val)|(MBOX_FAKE_ID<<lnh_mbox_key)|(GRLS<<lnh_cmd)|str;

    //results
		return true;
}



//====================================================
// Поиск (Структура, Ключ, Результат)
//====================================================

bool lnh_searchm(int key_mreg, int val_mreg, int st_mreg, uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(SEARCH<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Следующий (Структура, Ключ, Результат)
//====================================================

bool lnh_nextm(int key_mreg, int val_mreg, int st_mreg, uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(NEXT<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Предыдущий (Структура, Ключ, Результат)
//====================================================

bool lnh_prevm(int key_mreg, int val_mreg, int st_mreg, uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(PREV<<lnh_cmd)|str;

    //results
		return true;

}

//====================================================
// Меньший (Структура, Ключ, Результат)
//====================================================

bool lnh_nsmm(int key_mreg, int val_mreg, int st_mreg, uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
        CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(NSM<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Больший (Структура, Ключ, Результат)
//====================================================

bool lnh_ngrm(int key_mreg, int val_mreg, int st_mreg, uint64_t str, uint128_t key){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(NGR<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// MIN (Структура, Результат)
//====================================================

bool lnh_get_firstm(int key_mreg, int val_mreg, int st_mreg, uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(FST<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// MAX (Структура, Результат)
//====================================================

bool lnh_get_lastm(int key_mreg, int val_mreg, int st_mreg, uint64_t str){

    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
    	CMD2LNH = (st_mreg<<lnh_mbox_st)|(val_mreg<<lnh_mbox_val)|(key_mreg<<lnh_mbox_key)|(LST<<lnh_cmd)|str;

    //results
		return true;
}

//====================================================
// Чтение результата из очереди
//====================================================

uint64_t lnh_get_m(int mreg) {
    // mr0..mr7h задают слова, valid относится к паре слов mailbox.
    lnh_syncm(mreg / 2);
    return MBOX[mreg];
}



//====================================================
// Команды без ожидания результата
//====================================================

//====================================================
// Добавление (Структура, Ключ, Значение)
//====================================================

bool lnh_ins_async(uint64_t str, uint128_t key, uint64_t value)
{
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

        //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
	    VAL2LNH = value;
		CMD2LNH = (INS<<lnh_cmd)|str;

		return true;
}

//====================================================
// Удаление (Структура, Ключ)
//====================================================

bool lnh_del_async(uint64_t str, uint128_t key) {
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
		CMD2LNH = (DEL<<lnh_cmd)|str;

		return true;
}

//====================================================
// Удаление структуры (Структура)
//====================================================

bool lnh_del_str_async(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    CMD2LNH = (DELSTR<<lnh_cmd)|str;

	    return true;
}


//====================================================
// Сжатие (Структура)
//====================================================

bool lnh_sq_async(uint64_t str){
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
		CMD2LNH = (SQUIZ<<lnh_cmd)|str;

		return true;
}

//====================================================
// ИЛИ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_or_async(uint64_t A, uint64_t B, uint64_t R){
	    
        uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
        
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
		CMD2LNH = (POR<<lnh_cmd)|str;

		return true;
}

//====================================================
// И (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_and_async(uint64_t A, uint64_t B, uint64_t R){
        
        uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
    
    //проверка готовности устройства
        lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
		CMD2LNH = (PAND<<lnh_cmd)|str;

		return true;

}

//====================================================
// НЕ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_not_async(uint64_t A, uint64_t B, uint64_t R){
        
        uint64_t str = (B<<2*lnh_s)|(A<<lnh_s)|(R<<0);
        
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
		CMD2LNH = (PNOT<<lnh_cmd)|str;

		return true;
}

//====================================================
// LSEQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_lseq_async(uint128_t key, uint64_t A, uint64_t R){
        
        uint64_t str = (A<<lnh_s)|(R<<0);
    
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
		CMD2LNH = (LSEQ<<lnh_cmd)|str;

		return true;
}

//====================================================
// LS (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_ls_async(uint128_t key, uint64_t A, uint64_t R){
        
        uint64_t str = (A<<lnh_s)|(R<<0);
        
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
		CMD2LNH = (LS<<lnh_cmd)|str;

		return true;
}

//====================================================
// GREQ (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_greq_async(uint128_t key, uint64_t A, uint64_t R){
        
        uint64_t str = (A<<lnh_s)|(R<<0);
    
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
		CMD2LNH = (GREQ<<lnh_cmd)|str;

		return true;
}

//====================================================
// GR (Структура1, Структура2, Структура результата)
//====================================================

bool lnh_gr_async(uint128_t key, uint64_t A, uint64_t R){

        uint64_t str = (A<<lnh_s)|(R<<0);
        
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;
        
    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key).lo;
	    KEY2LNHH = to_uint128_u(key).hi;
		CMD2LNH = (GR<<lnh_cmd)|str;

		return true;
}

//=================================================================================
// GRLS (Ключ левой границы, Ключ правой границы, Структура1, Структура результата)
//=================================================================================

bool lnh_grls_async(uint128_t key_gr, uint128_t key_ls, uint64_t A, uint64_t R) {

        uint64_t str = (A<<lnh_s)|(R<<0);
    
    //проверка готовности устройства
	    lnh_axi2lnh_queue_credits_check;

    //запись исходных данных
	    KEY2LNH  = to_uint128_u(key_gr).lo;
	    KEY2LNHH = to_uint128_u(key_gr).hi;
	    GRLSKEY2LNH  = to_uint128_u(key_ls).lo;
	    GRLSKEY2LNHH = to_uint128_u(key_ls).hi;
		CMD2LNH =  (GRLS<<lnh_cmd)|str;

		return true;
}

