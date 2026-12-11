#ifndef UINT128_H_
#define UINT128_H_

#include <stdint.h>
#include <defs.h>

#ifndef __riscv64__

#include <stdexcept>
#include <string>
#include <iostream>
#include <climits>

#endif
//==============================================
// Поддержка расширенного формата ключей 100 бит
//==============================================

#define key_length 100
#define value_length 64
#define chunk_size_bits 64  //Размер одного блока ключа в пакете
#define chunk_size_bytes (chunk_size_bits/8)
#define log_chunk_size_bytes 3 //log2(chunk_chunk_size_bytes)

#define uint128_t __uint128_t
#define int128_t __int128_t

// Для выравнивания длины до кратного 8
#define align_to_8(len) ((len + 7) & ~7)


// union 
union alignas(uint64_t) uint128_u
{
    struct {
        uint64_t                 lo;		// low
        uint64_t                 hi;		// high
    } __attribute__((packed));
    uint128_t                    value;  

	uint128_u() 						: lo(0), hi(0)                              	{}
	uint128_u(uint128_t value)			: value(value)               					{}
	uint128_u(uint64_t lo, uint64_t hi)	: lo(lo), hi(hi)      							{}

};

// Чтение половин числа без обращения через указатель другого типа.
inline uint128_u to_uint128_u(uint128_t value) {
    return {static_cast<uint64_t>(value), static_cast<uint64_t>(value >> 64)};
}


// numeric literal operator
    
namespace detail_ull128
{
    constexpr uint8_t hexval(char c) 
    { return c>='a' ? (10+c-'a') : c>='A' ? (10+c-'A') : c-'0'; }

    template <int BASE, uint128_t V>
    constexpr uint128_t lit_eval() { return V; }
    
    template <int BASE, uint128_t V, char C, char... Cs>
    constexpr uint128_t lit_eval() {
        static_assert( BASE!=16 || sizeof...(Cs) <=  32-1, "Literal too large for BASE=16");
        static_assert( BASE!=10 || sizeof...(Cs) <=  39-1, "Literal too large for BASE=10");
        static_assert( BASE!=8  || sizeof...(Cs) <=  44-1, "Literal too large for BASE=8");
        static_assert( BASE!=2  || sizeof...(Cs) <= 128-1, "Literal too large for BASE=2");
        return lit_eval<BASE, BASE*V + hexval(C), Cs...>();
    }
    
    template<char... Cs > struct LitEval 
    {static constexpr uint128_t eval() {return lit_eval<10,0,Cs...>();} };

    template<char... Cs> struct LitEval<'0','x',Cs...> 
    {static constexpr uint128_t eval() {return lit_eval<16,0,Cs...>();} };

    template<char... Cs> struct LitEval<'0','b',Cs...> 
    {static constexpr uint128_t eval() {return lit_eval<2,0,Cs...>();} };

    template<char... Cs> struct LitEval<'0',Cs...> 
    {static constexpr uint128_t eval() {return lit_eval<8,0,Cs...>();} };
    
    template<char... Cs> 
    constexpr uint128_t operator "" _ull128() {return LitEval<Cs...>::eval();}
}

template<char... Cs> 
constexpr uint128_t operator "" _ull128() {return ::detail_ull128::operator "" _ull128<Cs...>();}
    

// uint128 class
#ifndef __riscv64__
namespace {
template <typename T>
static void divide(const T &numerator, const T &denominator, T &quotient, T &remainder) {

	static const int bits = sizeof(T) * CHAR_BIT;

	if(denominator == 0_ull128) {
		exit(-1);
	} else {
		T n      = numerator;
		T d      = denominator;
		T x      = 1;
		T answer = 0;

		while((n >= d) && (((d >> (bits - 1)) & 1) == 0)) {
			x <<= 1;
			d <<= 1;
		}

		while(x != 0_ull128) {
			if(n >= d) {
				n -= d;
				answer |= x;
			}

			x >>= 1;
			d >>= 1;
		}

		quotient = answer;
		remainder = n;
	}
}
}
#endif


class uint128_c {
public:
	typedef uint64_t base_type;

public:
	static const unsigned int size = (sizeof(base_type) + sizeof(base_type)) * 8 * sizeof(char);

public:
    union alignas(uint64_t)
    {
        struct {
            base_type                 lo;		// low
            base_type                 hi;		// high
        };
        uint128_t                     value;     // low & high
    } __attribute__((packed));    

public:
	// constructors for all basic types
	uint128_c()                       		: lo(0), hi(0)                              	{}
	uint128_c(int data)              		: lo(static_cast<base_type>(data)), hi(0)  		{ if(data < 0) hi = static_cast<base_type>(-1); }
	uint128_c(unsigned int data)     		: lo(static_cast<base_type>(data)), hi(0)  		{}
	uint128_c(float data)            		: lo(static_cast<base_type>(data)), hi(0)  		{}
	uint128_c(double data)           		: lo(static_cast<base_type>(data)), hi(0)  		{}
	uint128_c(const uint128_c &data) 		: lo(data.lo), hi (data.hi)               		{}
	uint128_c(base_type data)        		: lo(data), hi(0)                          		{}
	uint128_c(base_type lo, base_type hi)	: lo(lo), hi(hi)								{}
	uint128_c(uint128_t data)				: value(data)									{}

	uint128_c &operator=(const uint128_c &other) {
		if(&other != this) {
			lo = other.lo;
			hi = other.hi;
		}
		return *this;
	}

public: // comparison operators

	bool operator==(const uint128_c &o) const {
		return hi == o.hi && lo == o.lo;
	}

	bool operator!=(const uint128_c &o) const {
		return hi != o.hi || lo != o.lo;
	}

	bool operator!=(const uint128_t &o) const {
		return hi != to_uint128_u(o).hi || lo != to_uint128_u(o).lo;
	}

	bool operator<(const uint128_c &o) const {
		return (hi == o.hi) ? lo < o.lo : hi < o.hi;
	}

public: // unary operators

    bool operator!() const {
		return !(hi != 0 || lo != 0);
	}

    uint128_c operator-() const {
		return ~uint128_c(*this)+1;
	}

    uint128_c operator~() const {
		uint128_c t(*this);
		t.lo = ~t.lo;
		t.hi = ~t.hi;
		return t;
	}

    uint128_c &operator++() {
    	if(++lo == 0) {
			++hi;
		}
    	return *this;
	}

    uint128_c &operator--() {
    	if(lo-- == 0) {
        	--hi;
		}
    	return *this;
	}

public: // basic math operators

    uint128_c &operator+=(const uint128_c &b) {
		const base_type old_lo = lo;

    	lo += b.lo;
    	hi += b.hi;

		if(lo < old_lo) {
			++hi;
		}

    	return *this;
	}

    uint128_c &operator-=(const uint128_c &b) {
		return *this += -b;
    }

    uint128_c &operator*=(const uint128_c &b) {

		if(b == 0) {
			hi = 0;
			lo = 0;
		} else if (b != 1) {

    		uint128_c a(*this);
    		uint128_c t = b;

    		lo = 0;
    		hi = 0;

    		for (unsigned int i = 0; i < size; ++i) {
        		if((t & 1) != 0) {
            		*this += (a << i);
				}

        		t >>= 1;
    		}
		}

    	return *this;
	}

    uint128_c &operator|=(const uint128_c &b) {
    	hi |= b.hi;
    	lo |= b.lo;
    	return *this;
	}

    uint128_c &operator&=(const uint128_c &b) {
    	hi &= b.hi;
    	lo &= b.lo;
    	return *this;
	}

    uint128_c &operator^=(const uint128_c &b) {
    	hi ^= b.hi;
    	lo ^= b.lo;
    	return *this;
	}

    uint128_c &operator<<=(const uint128_c& rhs) {

		unsigned int n = rhs.to_integer();

		if(n >= size) {
			hi = 0;
			lo = 0;
		} else {
			const unsigned int halfsize = size / 2;

    		if(n >= halfsize){
        		n -= halfsize;
        		hi = lo;
        		lo = 0;
    		}

    		if(n != 0) {
				// shift high half
        		hi <<= n;

				const base_type mask(~(base_type(-1) >> n));

				// and add them to high half
        		hi |= (lo & mask) >> (halfsize - n);

				// and finally shift also low half
        		lo <<= n;
    		}
		}

    	return *this;
	}

    uint128_c &operator>>=(const uint128_c& rhs) {

		unsigned int n = rhs.to_integer();

		if(n >= size) {
			hi = 0;
			lo = 0;
		} else {
			const unsigned int halfsize = size / 2;

    		if(n >= halfsize) {
        		n -= halfsize;
        		lo = hi;
        		hi = 0;
    		}

    		if(n != 0) {
				// shift low half
        		lo >>= n;

				// get lower N bits of high half
				const base_type mask(~(base_type(-1) << n));

				// and add them to low qword
        		lo |= (hi & mask) << (halfsize - n);

				// and finally shift also high half
        		hi >>= n;
    		}
		}

    	return *this;
	}

public:
	[[gnu::always_inline]] int to_integer() const {
		return static_cast<int>(lo);
	}

	[[gnu::always_inline]] base_type to_base_type() const {
		return lo;
	}

    [[gnu::always_inline]] operator uint128_t() noexcept {
        return this->value;
    };


	#ifndef __riscv64__
    std::string to_string(unsigned int radix = 10) const {
    	if(*this == 0) {
			return "0";
		}

    	if(radix < 2 || radix > 37) {
			return "(invalid radix)";
		}

		// at worst it will be size digits (base 2) so make our buffer
		// that plus room for null terminator
    	static char sz [size + 1];
		sz[sizeof(sz) - 1] = '\0';

    	uint128_c ii(*this);
    	int i = size - 1;

    	while (ii != 0_ull128 && i) {

			uint128_c remainder;
			divide(ii, uint128_c(radix), ii, remainder);
        	sz [--i] = "0123456789abcdefghijklmnopqrstuvwxyz"[remainder.to_integer()];
    	}

    	return &sz[i];
	}
	#endif

};

// convinience macro
#define to_uint128_c(T) uint128(#T)

#ifndef __riscv64__
inline std::ostream &operator<<(std::ostream &o, const uint128_c &n) {
	switch(o.flags() & (std::ios_base::hex | std::ios_base::dec | std::ios_base::oct)) {
	case std::ios_base::hex:
		o << n.to_string(16);
		break;
	case std::ios_base::dec:
		o << n.to_string(10);
		break;
	case std::ios_base::oct:
		o << n.to_string(8);
		break;
	default:
		o << n.to_string();
		break;
	}
	return o;
}
#endif

#endif
