BASE_MEMORY_ADDR = 0x0000000000100000
AXI4BRAM_BASE_ADDR = 0x0000000000200000
MEM_SIZE_KB = 64
STACK_SIZE_KB = 8

MEM_SIZE_B = $$(($(MEM_SIZE_KB)*1024))
STACK_SIZE_B = $$(($(STACK_SIZE_KB)*1024))

BOARD_CFLAGS = -DAXI4BRAM_BASE_ADDR=$(AXI4BRAM_BASE_ADDR)
COMMON_CFLAGS = $(BOARD_CFLAGS) -march=rv64im -mabi=lp64 -Os \
	-ffunction-sections -fdata-sections --specs=picolibc.specs \
	-fno-stack-protector -fno-unwind-tables -fno-asynchronous-unwind-tables \
	-flto

CFLAGS += $(COMMON_CFLAGS)
CXXFLAGS += $(COMMON_CFLAGS) -fno-rtti -fno-exceptions -std=gnu++20
LDFLAGS = -flto -Wl,--print-memory-usage,-gc-sections \
	-Xlinker --defsym=__executable_start=$(BASE_MEMORY_ADDR) \
	-Xlinker --defsym=__mem_addr=$(BASE_MEMORY_ADDR) \
	-Xlinker --defsym=__mem_size=$(MEM_SIZE_B) \
	-Xlinker --defsym=__stack_size=$(STACK_SIZE_B)

CC = riscv64-unknown-elf-g++
OBJDUMP = riscv64-unknown-elf-objdump
OBJCOPY = riscv64-unknown-elf-objcopy
AR = riscv64-unknown-elf-gcc-ar
RANLIB = riscv64-unknown-elf-gcc-ranlib
RM = rm -f
RMDIR = rm -rf
