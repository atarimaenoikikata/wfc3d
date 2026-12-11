#include "lnh64.h"
#include "uint128.h"
#include "gpc_io_swk.h"
using namespace std;

//====================================================
// Чтение 64 бит из очереди
//====================================================
unsigned long long mq_receive64() {
    return mq_receive();
}

unsigned long long mq_receive() {
    unsigned long long h2c_cidx=H2C_CIDX;
    unsigned long long data;
    while (H2C_PIDX == h2c_cidx);
    data = *((volatile unsigned long long*)(MSG_MEMORY_BASE + (h2c_cidx<<3)));
    H2C_CIDX = (h2c_cidx+1) % (MSG_DATA>>3);
    return data;
}

//====================================================
// Чтение 128 бит из очереди
//====================================================

uint128_t mq_receive128() {
    // Слова очереди читаются последовательно: сначала lo, затем hi.
    const uint64_t lo = mq_receive();
    const uint64_t hi = mq_receive();
    return (static_cast<uint128_t>(hi) << 64) | lo;
}


//====================================================
// Чтение всего содержимого из очереди
//====================================================

unsigned int mq_receive(unsigned int bufsize,char *buf) {
    unsigned int offs=0;
    unsigned long long h2c_cidx=H2C_CIDX;
    while (offs<bufsize) {
        while (H2C_PIDX == h2c_cidx);
        *((volatile unsigned long long*)(buf+offs)) = *((volatile unsigned long long*)(MSG_MEMORY_BASE + (h2c_cidx<<3)));
        h2c_cidx = (h2c_cidx+1) % (MSG_DATA>>3);
        H2C_CIDX=h2c_cidx;
        offs+=sizeof(unsigned long long);
    }
    return offs;
}

//====================================================
// Запись в DMA FIFO с немедленной отправкой
//====================================================

void mq_send_flush(unsigned long long data) {
    C2H = data;
    C2H_FLUSH = 1; //Используется watchdog
}

//====================================================
// Запись в DMA FIFO 128 бит с немедленной отправкой
//====================================================

void mq_send_flush128(uint128_t data) {
    C2H = to_uint128_u(data).lo;
    C2H = to_uint128_u(data).hi;
    C2H_FLUSH = 1; //Используется watchdog
}

//====================================================
// Запись в DMA FIFO с пакетной отправкой
//====================================================

void mq_send64(unsigned long long data) {
    mq_send(data);
}

void mq_send(unsigned long long data) {
    C2H = data;
}

//====================================================
// Запись в DMA FIFO 128 бит с пакетной отправкой
//====================================================

void mq_send128(uint128_t data) {
    C2H = to_uint128_u(data).lo;
    C2H = to_uint128_u(data).hi;
}

//====================================================
// Запись блока в DMA FIFO с пакетной отправкой
//====================================================

void mq_send(unsigned int bufsize,char *buf) {
    for (int i = 0; i < (bufsize+sizeof(uint64_t)-1)/sizeof(uint64_t); i++)
        mq_send(((uint64_t*)buf)[i]);
}


//====================================================
// Чтение из MSG памяти в RAM
//====================================================


void msg_read(unsigned int size, char *local_buf)
{
    for (unsigned long long int i=0; i<size; i+=8) 
        *((volatile unsigned long long *)(local_buf + i)) = *((volatile unsigned long long*)(MSG_MEMORY_BASE + i));
}


//====================================================
// Запись в MSG из RAM 
//====================================================

void msg_write(unsigned int size, char *local_buf)
{
    for (unsigned long long int i=0; i<size; i+=8) 
        *((volatile unsigned long long*)(MSG_MEMORY_BASE + i)) = *((volatile unsigned long long *)(local_buf + i));
}



//====================================================
// Чтение буфера из global memory в RAM
//====================================================

void bin_read(unsigned int size, char *local_buf)
{
    for (unsigned long long int i=0; i<size; i+=8) 
        *((volatile unsigned long long *)(local_buf + i)) = *((volatile unsigned long long*)(BIN_MEMORY_BASE + i));
}


//====================================================
// Чтение буфера из global memory в RAM
//====================================================

void bin_write(unsigned int size, char *local_buf)
{
    for (unsigned long long int i=0; i<size; i+=8) 
        *((volatile unsigned long long*)(BIN_MEMORY_BASE + i)) = *((volatile unsigned long long *)(local_buf + i));
}

//====================================================
// Синхронизация с хост (рукопожатие)
//====================================================
void sync() 
{
    while (mq_receive()!=0xdeadbeafdeadbeaf);
    mq_send_flush(0xbeafdeadbeafdead);
}

//====================================================
// Получить и переслать в HOST отладочную информацию
//====================================================

void send_debug_data() {
	//DEBUG must be enabled in lnh64!
	// debug_queue_in[21+10+27+10-1:0] = {debug_loadstore_state[31:11],debug_loadstore_state[10:1],debug_main_state[37:11],debug_main_state[10:1]}; //RUN signal
    uint128_c LNH_key;
	for (;;) {
	    //  wait for signal to start debug
	    if (mq_receive() == 1ull) {
	        break;
	    } else {
	        unsigned char queue_empty = (LNH_STATE>>7) & 0x1;
	        LNH_key = uint128_c((queue_empty)?0:DBG_A, (queue_empty)?0:DBG_B);
	        uint64_t main_st         = (LNH_key>> 0) & ((1ull<<10)-1);
	        uint64_t main_fbs        = (LNH_key>>10) & ((1ull<<27)-1);
	        uint64_t loadstore_st    = (LNH_key>>37) & ((1ull<<10)-1);
	        uint64_t loadstore_fbs   = (LNH_key>>47) & ((1ull<<27)-1);
	        //pop record from queue
	        LNH_key.lo  = DBG_D;
	        mq_send(main_st);      
	        mq_send(main_fbs);    
	        mq_send(loadstore_st); 
	        mq_send(loadstore_fbs);
	    }
	}
}
