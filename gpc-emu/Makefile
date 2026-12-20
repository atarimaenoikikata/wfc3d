# Build the Rust emulator cdylib and the C/C++ shim replacement for liblnh64.so.

CARGO ?= cargo
CXX ?= g++
CXXFLAGS ?= -std=gnu++20 -O2 -fPIC -Wall -Wextra
RUST_LIB := target/release/libgpc_emu.so
SHIM_LIB := target/release/liblnh64.so
SHIM_LINK := target/release/lnh64.so

.PHONY: all shim test-shim clean

all: shim

$(RUST_LIB): Cargo.toml $(wildcard src/*.rs)
	$(CARGO) build --release

shim: $(RUST_LIB)
	$(CXX) $(CXXFLAGS) -shared -Icpp/include \
		cpp/src/gpc_shim.cpp cpp/src/lnh64_c_abi.cpp \
		-Ltarget/release -lgpc_emu -Wl,-rpath,'$$ORIGIN' -lpthread \
		-o $(SHIM_LIB)
	ln -sf liblnh64.so $(SHIM_LINK)

test-shim: shim
	./scripts/test_shim.sh

clean:
	$(CARGO) clean
	rm -f $(SHIM_LIB) $(SHIM_LINK)
