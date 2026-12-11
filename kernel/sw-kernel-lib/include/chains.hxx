#ifndef CHAINS_HXX_
#define CHAINS_HXX_

#include <cassert>
#include "string.h"
#include "map.h"
#include "compose_keys.hxx"
#include "lnh64.hxx"

#ifdef __riscv64__
//Задание даипазонов и курсоров
template<typename Range>
struct reverse {
        Range r;
        [[gnu::always_inline]] reverse(Range r) : r(r) {}
        [[gnu::always_inline]] auto begin() {return r.rbegin();}
        [[gnu::always_inline]] auto end() {return r.rend();}
};

template<typename K, typename V>
struct Handle {
        bool ret_val;
        K k{get_result_key<K>()};
        V v{get_result_value<V>()};
        
        [[gnu::always_inline]] Handle() : ret_val(false) {
        }       

        [[gnu::always_inline]] Handle(bool ret_val) : ret_val(ret_val) {
        }

        [[gnu::always_inline]] operator bool() const {
                return ret_val;
        }

        [[gnu::always_inline]] K key() const {
                return k;
        }

        [[gnu::always_inline]] V value() const {
                return v;
        }
};

#endif


const uint32_t MAX_KEY_SIZE     = 512; // Размер статического буфера ключа в байтах
const uint32_t MAX_VALUE_SIZE   = 512; // Размер статического буфера значения в байтах

//////////////////////////////////////
// Описание формата ключа и значения
//////////////////////////////////////

struct chain {
	using inode_t = uint32_t;
        int struct_number;
        constexpr chain(int struct_number) : struct_number(struct_number) {}
	static const uint32_t inode_bits        = (key_length-chunk_size_bits-log_chunk_size_bytes-2);
	static const uint64_t idx_max           = ((1ull<<inode_bits)-1ull);
	static const uint64_t chunk_max         = -1ull;
	static const uint8_t  chunk_bytes_max   = ((1<<log_chunk_size_bytes)-1);
        static const uint32_t link_bits         = (64-inode_bits);
        static const uint8_t  valid_inode       = 0;
        static const uint8_t  invalid_inode     = 1;

	//Запись для формирования ключей (* - наиболее значимые биты поля)
	STRUCT128(inode_longkey)
	{
            uint8_t     chunk_bytes     :log_chunk_size_bytes;          //Поле 0: количество валидных байт в chunk (0 - 1 байт,..., 7 - 8 байт)
	    uint64_t	chunk           :chunk_size_bits; 		//Поле 1: часть ключа
	    uint32_t	inode           :inode_bits;	                //Поле 2: индекс записи
	    uint8_t	region          :1 = valid_inode;	        //Поле 3: номер региона записей (0-валидные записи; 1-удаленные записи)
	    uint8_t     namespace_bit :1 = 1;                    // Пространство частей длинного ключа
	    uint32_t	nu              :(128-key_length) = 0;
	};

	//Запись для формирования значений
	STRUCT64(item_longkey)
	{
	    uint32_t    inode_down      :inode_bits;                    //Поле 0: индекс следующей записи
	    uint32_t    inode_up        :inode_bits;                    //Поле 1: индекс предыдущей записи 
	};

	//Запись для формирования ключей (* - наиболее значимые биты поля)
	STRUCT128(inode_longval)
	{
                uint8_t         chunk_bytes     :log_chunk_size_bytes;          //Поле 0: количество валидных байт в chunk (0 - 1 байт,..., 7 - 8 байт)
                uint64_t	chunk           :chunk_size_bits; 		//Поле 2: часть ключа
                uint32_t	inode           :inode_bits;	                //Поле 3: индекс записи
                uint8_t	        region          :1 = valid_inode;	        //Поле 4: номер региона записей (0-валидные записи; 1-удаленные записи) 
                uint8_t          namespace_bit :1 = 0;      // Пространство частей значения
                uint32_t	nu              :(128-key_length) = 0;
                };

	//Запись для формирования значений
	STRUCT64(item_longval)
	{
	    uint64_t    data            = 0ull;                      //Поле 0: количество линков в записи / 
	};

        //Обязательная типизация
	#ifdef __riscv64__
        DEFINE_DEFAULT_KEYVAL(inode_longkey, item_longkey)
        DEFINE_KEYVAL(inode_longval, item_longval)

        [[gnu::always_inline]] Handle<inode_longkey, item_longkey>
        search_mailbox(inode_longkey key) const {
                return {lnh_search_mailbox(struct_number, key)};
        }

        [[gnu::always_inline]] Handle<inode_longval, item_longval>
        search_mailbox(inode_longval key) const {
                return {lnh_search_mailbox(struct_number, key)};
        }

        [[gnu::always_inline]] Handle<inode_longkey, item_longkey>
        nsm_mailbox(inode_longkey key) const {
                return {lnh_nsm_mailbox(struct_number, key)};
        }

        [[gnu::always_inline]] Handle<inode_longval, item_longval>
        nsm_mailbox(inode_longval key) const {
                return {lnh_nsm_mailbox(struct_number, key)};
        }

        [[gnu::always_inline]] Handle<inode_longkey, item_longkey>
        ngr_mailbox(inode_longkey key) const {
                return {lnh_ngr_mailbox(struct_number, key)};
        }

        [[gnu::always_inline]] Handle<inode_longval, item_longval>
        ngr_mailbox(inode_longval key) const {
                return {lnh_ngr_mailbox(struct_number, key)};
        }

        // Поиск дочернего inode по части длинного ключа.
        [[gnu::always_inline]] bool find_child(inode_t parent,
                                               uint64_t chunk,
                                               inode_t &child,
                                               uint8_t chunk_bytes = chunk_bytes_max) const {
                const auto record = search(inode_longkey{
                        .chunk_bytes = chunk_bytes,
                        .chunk = chunk,
                        .inode = parent,
                        .region = valid_inode});
                if (!record) return false;

                child = record.value().inode_down;
                return true;
        }
	#endif


};

//Итератор для обхода всех ключей inode


struct cursor{
        Handle<chain::inode_longkey, chain::item_longkey> record;
        int level;
};

struct inode_sentinel {};
struct inode_iterator {
        chain CHAIN;
        chain::inode_t inode; //Исходная запись о inode
        cursor c;
        [[gnu::always_inline]] inode_iterator(chain CHAIN, chain::inode_t inode, Handle<chain::inode_longkey, chain::item_longkey> inode_record) : CHAIN(CHAIN), inode(inode), c(cursor{.record=inode_record,.level=0}) {}


        [[gnu::always_inline]] cursor operator*() const {
                return c;
        }

        [[gnu::always_inline]] inode_iterator& operator++() { //Обход по возрастанию младшей части ключа
                auto key = c.record.key();
                if (key.chunk == chain::chunk_max) {
                        c.record = {};
                } else {
                        ++key.chunk;
                        c.record = CHAIN.ngr(key);
                }
                return *this;
        }

        [[gnu::always_inline]] bool operator==(const inode_iterator rhs) {
                assert(inode == rhs.c.record.key().inode); //Сравнение записей для различных inode не имеет смысла
                return ((!c.record) || (inode != c.record.key().inode));
        }

        //Достигнут ли конец
        [[gnu::always_inline]] bool operator==(const inode_sentinel rhs) {
                return ((!c.record) || (inode != c.record.key().inode));
        }

};
struct inode_range {
        chain CHAIN;
        chain::inode_t inode;
        [[gnu::always_inline]] inode_range(chain CHAIN, chain::inode_t inode) : CHAIN(CHAIN), inode(inode) {}
        [[gnu::always_inline]] auto begin() {return inode_iterator(CHAIN, inode, CHAIN.ngr(chain::inode_longkey{.chunk_bytes=0, .chunk = 0, .inode = inode}));}
        [[gnu::always_inline]] auto end() {return inode_sentinel{};}
};


class ChainProcessor {
    public:
        ChainProcessor(int struct_number): CHAIN(struct_number) {}
        ChainProcessor(int struct_number, uint32_t longkey_in_size, uint64_t *longkey_in);

        bool set_key(const void *bytes, uint32_t size) {
            if (!bytes || size == 0 || size > MAX_KEY_SIZE) return false;

            memset(longkey, 0, sizeof(longkey));
            const uint32_t first_chunk = (size - 1) % sizeof(uint64_t) + 1;
            memcpy(longkey, bytes, first_chunk);
            memcpy(reinterpret_cast<char *>(longkey) + sizeof(uint64_t),
                   reinterpret_cast<const char *>(bytes) + first_chunk,
                   size - first_chunk);
            longkeyBufferSize_ = size;
            longkeyChunkCount =
                (size + sizeof(uint64_t) - 1) / sizeof(uint64_t);
            longkeyLastChunkWidth = (size - 1) % sizeof(uint64_t);
            return true;
        }

        bool set_value(const void *bytes, uint32_t size) {
            if (!bytes || size == 0 || size > MAX_VALUE_SIZE) return false;

            memset(longval, 0, sizeof(longval));
            memcpy(longval, bytes, size);
            longvalBufferSize_ = size;
            longvalChunkCount =
                (size + sizeof(uint64_t) - 1) / sizeof(uint64_t);
            longvalLastChunkWidth = (size - 1) % sizeof(uint64_t);
            return true;
        }

        template <typename T>
        bool set_value(const T &value) {
            return set_value(&value, sizeof(value));
        }

        bool clear() {
            if (!CHAIN.del_str_sync()) return false;
            LastValidInode = 0;
            return true;
        }

        //Шаблоны возвращаемого ключа
        template <typename T>
        [[gnu::always_inline]] T& get_key_as() noexcept {
            static_assert(sizeof(T) <= MAX_KEY_SIZE, "Key type too large");
            return *reinterpret_cast<T*>(longkey);
        }
        //Шаблоны возвращаемого значения
        template <typename T>
        [[gnu::always_inline]] T& get_val_as() noexcept {
            static_assert(sizeof(T) <= MAX_VALUE_SIZE, "Value type too large");
            return *reinterpret_cast<T*>(longval);
        }
        // Пересылка данных в/из хоста
		void send_key();
		void send_val();
                void send();
		void receive_key();
		void receive_val();
                void receive();
        // Вставка ключа и значения
		bool insert();
		bool search();
		bool remove();
                bool nsm();
                bool ngr();
                bool nsm(uint32_t chunk);
                bool ngr(uint32_t chunk);
    protected:
		chain CHAIN;
                uint32_t LastValidInode = 0;
                uint64_t longkey[MAX_KEY_SIZE/sizeof(uint64_t)];
                uint64_t longkeyrev[MAX_KEY_SIZE/sizeof(uint64_t)];
                uint32_t longkeyBufferSize_ = 0;       // Текущий размер данных в буфере ключа
                uint32_t longkeyChunkCount = 0;
                uint32_t longkeyLastChunkWidth = 0;
                uint64_t longval[MAX_VALUE_SIZE/sizeof(uint64_t)];
                uint32_t longvalBufferSize_ = 0;       // Текущий размер данных в буфере значения
                uint32_t longvalChunkCount = 0;
                uint32_t longvalLastChunkWidth = 0;
};

// Шаблонный класс пакетного процессора
template <typename K, typename V>
class MessageProcessor : public ChainProcessor {
private:
    bool raw_nsm_active_ = false;
    bool raw_ngr_active_ = false;

    [[gnu::always_inline]] bool nsm_direct() {
        const uint128_t raw_key = raw_nsm_active_
            ? lnh_core.result.key
            : *reinterpret_cast<const uint128_t *>(&key());
        if (!lnh_nsm(CHAIN.struct_number, raw_key)) return false;

        raw_nsm_active_ = true;
        raw_ngr_active_ = false;
        return true;
    }

    [[gnu::always_inline]] bool ngr_mailbox_direct() {
        const uint128_t raw_key = raw_ngr_active_
            ? lnh_core.result.key
            : *reinterpret_cast<const uint128_t *>(&key());
        if (!lnh_ngr_mailbox(CHAIN.struct_number, raw_key)) return false;

        raw_ngr_active_ = true;
        raw_nsm_active_ = false;
        return true;
    }
    [[gnu::always_inline]] bool ngr_direct() {
        const uint128_t raw_key = raw_ngr_active_
            ? lnh_core.result.key
            : *reinterpret_cast<const uint128_t *>(&key());
        if (!lnh_ngr(CHAIN.struct_number, raw_key)) return false;

        raw_ngr_active_ = true;
        raw_nsm_active_ = false;
        return true;
    }

public:

    MessageProcessor(int struct_number): ChainProcessor(struct_number) {}
    MessageProcessor(int struct_number, uint32_t longkey_in_size, uint64_t *longkey_in): ChainProcessor(struct_number,longkey_in_size,longkey_in) {};

    static_assert(sizeof(K) <= MAX_KEY_SIZE, "Size of Key must be less MAX_KEY_SIZE");
    static_assert(sizeof(V) <= MAX_VALUE_SIZE, "Size of Value must be less MAX_VALUE_SIZE");

    [[gnu::always_inline]] uint32_t key_size() noexcept {
        return longkeyBufferSize_;
    }

    [[gnu::always_inline]] uint32_t value_size() noexcept {
        return longvalBufferSize_;
    }

    [[gnu::always_inline]] K& key() noexcept {
        return this->template get_key_as<K>();
    }
    
    [[gnu::always_inline]] const K& key() const noexcept {
        return this->template get_key_as<const K>();
    }
    
    // Только если V не void
    [[gnu::always_inline]] V& value() noexcept {
        return this->template get_val_as<V>();
    }
    
    [[gnu::always_inline]] const V& value() const noexcept {
        return this->template get_val_as<const V>();
    }
    
    // Операторы приведения
    [[gnu::always_inline]] operator K&() noexcept { return key(); }
    [[gnu::always_inline]] operator const K&() const noexcept { return key(); }
    
    [[gnu::always_inline]] operator V&() noexcept { return value(); }

   [[gnu::always_inline]] void receive() {
        ChainProcessor::receive();
        raw_nsm_active_ = false;
        raw_ngr_active_ = false;
   }

    void key(uint32_t size, K k) {
        raw_nsm_active_ = false;
        raw_ngr_active_ = false;
        uint64_t *t = (reinterpret_cast<uint64_t *>(&k));
        longkeyBufferSize_ = size;
        longkeyChunkCount = ((longkeyBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
        longkeyLastChunkWidth = (longkeyBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
        for (int i=0;i<align_to_8(sizeof(K))/sizeof(uint64_t);i++) longkey[i]=t[i];
        //longkey[0] = longkey[0] & (~(1ull>>((longkeyLastChunkWidth+1)*8)));
      }; 
  

   [[gnu::always_inline]] void key(K k) {
        key(sizeof(K),k);
   };

   void value(uint32_t size, V v) noexcept {
      uint64_t *t = (reinterpret_cast<uint64_t *>(&v));
      longvalBufferSize_ = size;
      longvalChunkCount = ((longvalBufferSize_+(1<<log_chunk_size_bytes)-1)>>log_chunk_size_bytes);
      longvalLastChunkWidth = (longvalBufferSize_-1) & ((1<<log_chunk_size_bytes)-1);
      for (int i=0;i<align_to_8(sizeof(V))/sizeof(uint64_t);i++) longval[i]=t[i];
   };

   [[gnu::always_inline]] void value(V v) {
        value(sizeof(V),v);
   };

   // Для обычной пары 128-битный ключ и 64-битное значение
   // MessageProcessor обращается к записи LNH напрямую.
   // Длинные ключи сохраняют прежний цепочечный режим ChainProcessor.
   [[gnu::always_inline]] bool insert() {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            const uint128_t raw_key = uint128_u(longkey[0], longkey[1]).value;
            return lnh_ins_sync(CHAIN.struct_number, raw_key, longval[0]);
        } else {
            return ChainProcessor::insert();
        }
   }

   [[gnu::always_inline]] bool nsm(uint32_t chunk) {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return nsm_direct();
        } else {
            return ChainProcessor::nsm(chunk);
        }
   }

   [[gnu::always_inline]] bool nsm() {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return nsm_direct();
        } else {
            return ChainProcessor::nsm();
        }
   }

   [[gnu::always_inline]] bool ngr() {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return ngr_direct();
        } else {
            return ChainProcessor::ngr();
        }
   }

   [[gnu::always_inline]] bool ngr(uint32_t chunk) {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return ngr_direct();
        } else {
            return ChainProcessor::ngr(chunk);
        }
   }

   [[gnu::always_inline]] bool ngr_mailbox() {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return ngr_mailbox_direct();
        } else {
            return false;
        }
   }

   [[gnu::always_inline]] K result_key() const {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return *reinterpret_cast<const K *>(&lnh_core.result.key);
        } else {
            return key();
        }
   }

   [[gnu::always_inline]] V result_value() const {
        if constexpr (sizeof(K) == sizeof(uint128_t) && sizeof(V) == sizeof(uint64_t)) {
            return *reinterpret_cast<const V *>(&lnh_core.result.value);
        } else {
            return value();
        }
   }

};

//Реверс строки для хранения строк в ключе с little-endian порядком байт
void reverse_string(char *str, int len);

//Сравнение буферов
bool streq(const void* buf1, const void* buf2, size_t size);

#endif /*CHAINS_HXX_*/
