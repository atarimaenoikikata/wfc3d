#include "lnh64.h"
#include "gpc_io_swk.h"
#include "chains.hxx"

using namespace std;

ChainProcessor::ChainProcessor(int struct_number,uint32_t longkey_in_size, uint64_t *longkey_in): CHAIN(struct_number) {
    for (int i=0;i<(longkey_in_size+sizeof(uint64_t)-1)/sizeof(uint64_t);i++) longkey[i]=longkey_in[i];
    longkeyBufferSize_ = longkey_in_size;
    longkeyChunkCount = ((longkeyBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
    longkeyLastChunkWidth = (longkeyBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    //longkey[0] = longkey[0] & ((1ull>>((longkeyLastChunkWidth+1)*8))-1ull);
}

void ChainProcessor::send_key() {
    mq_send(longkeyBufferSize_);
    for (int i = 0; i < (longkeyBufferSize_+sizeof(uint64_t)-1)/sizeof(uint64_t); i++)
        mq_send(longkey[i]);
}
void ChainProcessor::send_val() {
    mq_send(longvalBufferSize_);
    for (int i = 0; i < (longvalBufferSize_+sizeof(uint64_t)-1)/sizeof(uint64_t); i++)
        mq_send(longval[i]);
}
void ChainProcessor::send() {
    send_key();
    send_val();
}
void ChainProcessor::receive_key() {
    longkeyBufferSize_ = mq_receive();
    longkeyChunkCount = ((longkeyBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
    longkeyLastChunkWidth = (longkeyBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    mq_receive(longkeyBufferSize_,(char*)longkey);
    //longkey[0] = longkey[0] & ((1ull>>((longkeyLastChunkWidth+1)*8))-1ull);
}
void ChainProcessor::receive_val() {
    longvalBufferSize_ = mq_receive();
    longvalChunkCount = ((longvalBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
    longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    mq_receive(longvalBufferSize_,(char*)longval);
}
void ChainProcessor::receive() {
    receive_key();
    receive_val();
}
// Вставка ключа и значения
bool ChainProcessor::insert() {
    uint32_t inode_idx = 0ull; //индекс блока 
    uint32_t inode_up = chain::idx_max; //индекс предыдущего блока
    bool do_insert = false; //флаг : вставка нового 
    //long key insert
    for (int32_t chunk_seqnum=longkeyChunkCount-1; chunk_seqnum>=0; chunk_seqnum--) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & ((1ull<<((chunk_bytes+1)*8))-1ull);
        if (!do_insert) {
            auto inode = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
            if (inode) { //блок найден, определяем inode нижнего уровня
                inode_up = inode_idx;
                inode_idx = inode.value().inode_down;
            } else { //блок не найден, далее выполняется вставка
                do_insert = true;
                auto free_inode = CHAIN.nsm(chain::inode_longkey{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=chain::idx_max,.region=chain::invalid_inode});
                if (free_inode && free_inode.key().region==chain::invalid_inode) {
                    CHAIN.ins_async(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx},
                        chain::item_longkey{.inode_down=free_inode.key().inode,.inode_up=inode_up});
                    CHAIN.del_async(free_inode.key());                    
                    inode_up = inode_idx;
                    inode_idx = free_inode.key().inode;
                } else {
                    CHAIN.ins_async(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx},
                        chain::item_longkey{.inode_down=++LastValidInode,.inode_up=inode_up});
                    inode_up = inode_idx;
                    inode_idx = LastValidInode;
                }
            }
        } else {
            auto free_inode = CHAIN.nsm(chain::inode_longkey{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=chain::idx_max,.region=chain::invalid_inode});
            if (free_inode && free_inode.key().region==chain::invalid_inode) {
                CHAIN.ins_async(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx},
                    chain::item_longkey{.inode_down=free_inode.key().inode,.inode_up=inode_up});
                CHAIN.del_async(free_inode.key());                    
                inode_up = inode_idx;
                inode_idx = free_inode.key().inode;
            } else {
                CHAIN.ins_async(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx},
                    chain::item_longkey{.inode_down=++LastValidInode,.inode_up=inode_up});
                inode_up = inode_idx;
                inode_idx = LastValidInode;
            }
        }       
    }
    //long value insert
    for (uint64_t chunk_seqnum=0; chunk_seqnum<longvalChunkCount; chunk_seqnum++) {
        uint8_t chunk_bytes = (chunk_seqnum==longvalChunkCount-1) ? longvalLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longval[chunk_seqnum] = longval[chunk_seqnum] & ((1ull<<((chunk_bytes+1)*8))-1ull);
        CHAIN.ins_async(chain::inode_longval{.chunk_bytes=chunk_bytes,.chunk=chunk_seqnum,.inode=inode_idx},
            chain::item_longval{.data=longval[chunk_seqnum]}); 
    }
    // Удаляем части старого значения, если новая запись короче.
    auto inode = CHAIN.ngr(chain::inode_longval{
        .chunk_bytes=chain::chunk_bytes_max,
        .chunk=longvalChunkCount-1,
        .inode=inode_idx});
    while (inode && inode.key().inode==inode_idx &&
           inode.key().region==chain::valid_inode) {
        CHAIN.del_async(inode.key());
        inode = CHAIN.ngr(inode.key());
    }
    return true;
}
// Поиск по ключу и копирование значения в буфер
bool ChainProcessor::search() {
    uint32_t inode_idx = 0; //индекс блока 
    longvalBufferSize_ = 0; //размер массива значений
    //long key search
    for (int32_t chunk_seqnum=longkeyChunkCount-1; chunk_seqnum>=0; chunk_seqnum--) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & ((1ull<<((chunk_bytes+1)*8))-1ull);
        auto inode = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if (inode) { //блок найден, определяем inode нижнего уровня
            inode_idx = inode.value().inode_down;
        } else { //блок не найден, возвращаем false
            return false;
        }
    }
    //long value read
    uint64_t longvalChunkCount = 0; //максимальный индекс поиска значений
    auto inode = CHAIN.ngr(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx-1});
    while (inode && inode.key().inode==inode_idx && longvalChunkCount<MAX_KEY_SIZE/sizeof(uint64_t)) {
        longval[longvalChunkCount]=inode.value().data;
        if (inode.key().chunk_bytes<chain::chunk_bytes_max) longval[longvalChunkCount] = longval[longvalChunkCount] & ((1ull<<((inode.key().chunk_bytes+1)*8))-1ull);
        longvalBufferSize_ += (inode.key().chunk_bytes + 1);
        inode = CHAIN.ngr(inode.key());
        longvalChunkCount++;
    }
    longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    return true;
}


// Поиск по ключу и копирование значения в буферma
bool ChainProcessor::remove() {
    uint32_t inode_idx = 0ull; //индекс блока 
    uint32_t inode_up = chain::idx_max; //индекс блока 
    longvalBufferSize_ = 0; //размер массива значений
    //long key search
    for (int32_t chunk_seqnum=longkeyChunkCount-1; chunk_seqnum>=0; chunk_seqnum--) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & ((1ull<<((chunk_bytes+1)*8))-1ull);
        auto inode = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if (inode) { //блок найден, определяем inode нижнего уровня
            inode_up = inode_idx;
            inode_idx = inode.value().inode_down;
        } else { //блок не найден, возвращаем false
            return false;
        }
    }
    //long value read
    uint64_t idx; //максимальный индекс поиска значений
    auto inode = CHAIN.nsm(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx});
    while (inode && inode.key().inode==inode_idx) {
        //Записи существуют, записываем ее по ее индексу
        idx=inode.key().chunk;
        longval[idx]=inode.value().data;
        if (inode.key().chunk_bytes<chain::chunk_bytes_max) longval[idx] = longval[idx] & ((1ull<<((inode.key().chunk_bytes+1)*8))-1ull);
        longvalBufferSize_ += (inode.key().chunk_bytes + 1);
        //Удаляем запись
        CHAIN.del_async(inode.key());
        inode = CHAIN.nsm(inode.key());
    }
    longvalChunkCount = ((longvalBufferSize_+((1<<log_chunk_size_bytes)-1))>>log_chunk_size_bytes);
    longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    //Move inode to invalid region
    CHAIN.ins_sync(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx,.region=chain::invalid_inode},chain::item_longval{.data=0ull});
    //Go up and delete inodes if no other links
    int chunk_seqnum = 0;
    while (inode_up!=chain::idx_max) {
        inode_idx = inode_up;  
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & ((1ull<<((chunk_bytes+1)*8))-1ull);
        auto inode = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        inode_up = inode.value().inode_up;
        CHAIN.del_async(inode.key());
        auto other_valid_inode = CHAIN.nsm(chain::inode_longkey{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx});
        if (!other_valid_inode || other_valid_inode.key().inode!=inode_idx) {
            CHAIN.ins_sync(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx,.region=chain::invalid_inode},chain::item_longval{.data=0ull});         
        } else {
            break;
        }
        chunk_seqnum++;
    }
    return true;
}

// Поиск по ключу ближайшего меньшего
bool ChainProcessor::nsm(uint32_t chunk) {
    if (chunk>longkeyChunkCount-1) return false;
    uint32_t inode_idx = 0; //индекс блока 
    uint32_t inode_up = -1; //индекс предыдущего блока 
    longvalBufferSize_ = 0; //размер массива значений
    enum nsm_state{search_down,find_nsm,down_to_first,get_value};
    nsm_state state = search_down;
    int chunk_seqnum;
    int chunk_seqnum_rev=0;
    Handle<chain::inode_longkey, chain::item_longkey> inode_record;
    //long key search
    for (chunk_seqnum=longkeyChunkCount-1; chunk_seqnum>=0; chunk_seqnum--,chunk_seqnum_rev++) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & (~(1ull<<((chunk_bytes+1)*8)));
        inode_record = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if (inode_record) { //блок найден, определяем inode нижнего уровня
            inode_up = inode_idx;
            inode_idx = inode_record.value().inode_down;
            longkeyrev[chunk_seqnum_rev]=longkey[chunk_seqnum]; 
        } else { 
            //блок не найден, переходим к соседнему
            state=find_nsm;
            break;
        }
    }
    if (state!=find_nsm) {
        state=find_nsm;
        chunk_seqnum++;
        chunk_seqnum_rev--;
        inode_idx = inode_up;
    }
    while (state==find_nsm) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & (~(1ull<<((chunk_bytes+1)*8)));
        inode_record = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        auto nsm = CHAIN.nsm(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if(nsm && nsm.key().inode==inode_idx) {
            state = down_to_first;
            inode_record = nsm;
        } else {
            if (inode_record && inode_record.value().inode_up!=chain::idx_max && chunk_seqnum<chunk) {
                inode_idx = inode_record.value().inode_up;
                chunk_seqnum++;
                chunk_seqnum_rev--;
            } else {
                return false;
            }
        }
    }
    while (state==down_to_first) {
        longkeyBufferSize_ = chunk_seqnum_rev*sizeof(uint64_t) + inode_record.key().chunk_bytes + 1;
        longkeyrev[chunk_seqnum_rev++]=inode_record.key().chunk; 
        chunk_seqnum--;
        inode_idx = inode_record.value().inode_down;
        if (chunk_seqnum < 0) { // Value
            longkeyChunkCount = ((longkeyBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
            longkeyLastChunkWidth = (longkeyBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
            state = get_value;
        } else {
            inode_record = CHAIN.nsm(chain::inode_longkey{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx});
        }
    }
    //reverse chunk order
    int p,q;
    for (p = 0, q = chunk_seqnum_rev-1; p<chunk_seqnum_rev; p++,q--) {
        longkey[q] = longkeyrev[p];
    }
    //long value read
    uint64_t longvalChunkCount = 0; //максимальный индекс поиска значений
    auto inode = CHAIN.ngr(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx-1});
    while (inode && inode.key().inode==inode_idx && longvalChunkCount<MAX_KEY_SIZE/sizeof(uint64_t)) {
        longval[longvalChunkCount]=inode.value().data;
        if (inode.key().chunk_bytes<chain::chunk_bytes_max) longval[longvalChunkCount] = longval[longvalChunkCount] & ((1ull<<((inode.key().chunk_bytes+1)*8))-1ull);
        longvalBufferSize_ += (inode.key().chunk_bytes + 1);
        inode = CHAIN.ngr(inode.key());
        longvalChunkCount++;
    }
    longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    return true;
}


// Поиск по ключу ближайшего меньшего
bool ChainProcessor::ngr(uint32_t chunk) {
    if (chunk>longkeyChunkCount-1) return false;
    uint32_t inode_idx = 0; //индекс блока 
    uint32_t inode_up = -1; //индекс предыдущего блока 
    longvalBufferSize_ = 0; //размер массива значений
    enum ngr_state{search_down,find_ngr,down_to_first,get_value};
    ngr_state state = search_down;
    int32_t chunk_seqnum;
    int chunk_seqnum_rev=0;
    Handle<chain::inode_longkey, chain::item_longkey> inode_record;
    //long key search
    for (chunk_seqnum=longkeyChunkCount-1; chunk_seqnum>=0; chunk_seqnum--,chunk_seqnum_rev++) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & (~(1ull<<((chunk_bytes+1)*8)));
        inode_record = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if (inode_record) { //блок найден, определяем inode нижнего уровня
            inode_up = inode_idx;
            inode_idx = inode_record.value().inode_down;
            longkeyrev[chunk_seqnum_rev]=longkey[chunk_seqnum]; 
        } else { 
            //блок не найден, переходим к соседнему
            state=find_ngr;
            break;
        }
    }
    if (state!=find_ngr) {
        state=find_ngr;
        chunk_seqnum++;
        chunk_seqnum_rev--;
        inode_idx = inode_up;
    }
    while (state==find_ngr) {
        uint8_t chunk_bytes = (chunk_seqnum==0) ? longkeyLastChunkWidth : chain::chunk_bytes_max;
        if (chunk_bytes<chain::chunk_bytes_max) longkey[chunk_seqnum] = longkey[chunk_seqnum] & (~(1ull<<((chunk_bytes+1)*8)));
        inode_record = CHAIN.search(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        auto ngr = CHAIN.ngr(chain::inode_longkey{.chunk_bytes=chunk_bytes,.chunk=longkey[chunk_seqnum],.inode=inode_idx});
        if(ngr && ngr.key().inode==inode_idx) {
            state = down_to_first;
            inode_record = ngr;
        } else {
            if (inode_record && inode_record.value().inode_up!=chain::idx_max && chunk_seqnum<chunk) {
                inode_idx = inode_record.value().inode_up;
                chunk_seqnum++;
                chunk_seqnum_rev--;
            } else {
                return false;
            }
        }
    }
    while (state==down_to_first) {
        longkeyBufferSize_ = chunk_seqnum_rev*sizeof(uint64_t) + inode_record.key().chunk_bytes + 1;
        longkeyrev[chunk_seqnum_rev++]=inode_record.key().chunk;
        chunk_seqnum--;
        inode_idx = inode_record.value().inode_down;
        if (chunk_seqnum < 0) { // Value
            longkeyChunkCount = ((longkeyBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
            longkeyLastChunkWidth = (longkeyBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
            state = get_value;
        } else {
            inode_record = CHAIN.ngr(chain::inode_longkey{.chunk_bytes=chain::chunk_bytes_max,.chunk=0,.inode=inode_idx});
        }
    }
    //reverse chunk order
    int p,q;
    for (p = 0, q = chunk_seqnum_rev-1; p<chunk_seqnum_rev; p++,q--) {
        longkey[q] = longkeyrev[p];
    }
    //long value read
    uint64_t longvalChunkCount = 0; //максимальный индекс поиска значений
    auto inode = CHAIN.ngr(chain::inode_longval{.chunk_bytes=chain::chunk_bytes_max,.chunk=chain::chunk_max,.inode=inode_idx-1});
    while (inode && inode.key().inode==inode_idx && longvalChunkCount<MAX_KEY_SIZE/sizeof(uint64_t)) {
        longval[longvalChunkCount]=inode.value().data;
        if (inode.key().chunk_bytes<chain::chunk_bytes_max) longval[longvalChunkCount] = longval[longvalChunkCount] & ((1ull<<((inode.key().chunk_bytes+1)*8))-1ull);
        longvalBufferSize_ += (inode.key().chunk_bytes + 1);
        inode = CHAIN.ngr(inode.key());
        longvalChunkCount++;
    }
    longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
    return true;
}

// Поиск по ключу ближайшего меньшего
bool ChainProcessor::nsm() {
    return nsm(longkeyChunkCount-1);
}

// Поиск по ключу ближайшего большего
bool ChainProcessor::ngr() {
    return ngr(longkeyChunkCount-1);
}

//Реверс строки для хранения строк в ключе с little-endian порядком байт
void reverse_string(char *str, int len) {
    if (!len) return;
    for (int i = 0; i < len / 2; i++) {
        char temp = str[i];
        str[i] = str[len - 1 - i];
        str[len - 1 - i] = temp;
    }
}
void reversed_string(char* dest, const char* src, int len) {
    if (!len) return;
    if (!src) return;
    if (!dest) return;
    for (int i = 0; i < len; i++) {
        dest[i] = src[len - 1 - i];
    }
}

bool streq(const void* buf1, const void* buf2, size_t size) {
    return (memcmp(buf1, buf2, size) == 0);
}
