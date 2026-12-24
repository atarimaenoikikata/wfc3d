#!/bin/sh
# Build the C/C++ shim and run the actual course host binaries against it.
set -eu
cd "$(dirname "$0")/.."

make shim

LIBDIR="$PWD/target/release"
OUT="$PWD/target/hosts"
mkdir -p "$OUT"

EXAMPLES="
edu01-gpc-hello
edu02-key-fields
edu03-btree-range
edu04-message-processor
edu05-message-processor-btree
edu06-message-processor-range
edu07-range-iterator
edu08-long-key-iterator
edu09-json-long-key
sw-kernel-lib-tests
"

for d in $EXAMPLES; do
    g++ -std=gnu++20 -O2 -Wall -Icpp/include -Ifixtures/"$d" \
        fixtures/"$d"/host_main.cpp \
        -L"$LIBDIR" -llnh64 -Wl,-rpath,"$LIBDIR" -lpthread \
        -o "$OUT/$d"
done

for d in edu01-gpc-hello edu02-key-fields edu03-btree-range edu04-message-processor edu09-json-long-key sw-kernel-lib-tests; do
    echo "== $d"
    LD_LIBRARY_PATH="$LIBDIR" "$OUT/$d" fixtures/"$d"/sw_kernel.rawbinary
done

for d in edu05-message-processor-btree edu06-message-processor-range edu07-range-iterator edu08-long-key-iterator; do
    echo "== $d"
    LD_LIBRARY_PATH="$LIBDIR" "$OUT/$d" fixtures/"$d"/sw_kernel.rawbinary 200
done

# C ABI smoke test (what gpc64io calls through ctypes).
LD_LIBRARY_PATH="$LIBDIR" python3 - <<'PY'
import array
from ctypes import CDLL, c_void_p, c_int, c_char_p, c_char, c_ulonglong

lib = CDLL("lnh64.so")
lib.open_dev.restype = c_void_p
lib.load_swk.argtypes = [c_void_p, c_char_p]
lib.load_swk.restype = c_int
lib.start.argtypes = [c_void_p, c_int]
lib.close_dev.argtypes = [c_void_p]
lib.finish_timeout.argtypes = [c_void_p, c_int]
lib.finish_timeout.restype = c_int
lib.mq_send_buf.argtypes = [c_void_p, c_int, c_char_p]
lib.mq_send_buf.restype = c_void_p
lib.mq_receive_buf.argtypes = [c_void_p, c_int, c_char_p]
lib.mq_receive_buf.restype = c_void_p
lib.join.argtypes = [c_void_p, c_void_p]
lib.dev_path.argtypes = [c_void_p]
lib.dev_path.restype = c_char_p

dev = lib.open_dev()
assert dev
assert lib.dev_path(dev) == b"/dev/gpc0"
assert lib.load_swk(dev, b"fixtures/edu01-gpc-hello/sw_kernel.rawbinary") == 0
lib.start(dev, 10)  # event_echo_mq from gpc_handlers.h
out = bytearray(array.array("Q", [0x1122334455667788, 0x99AABBCCDDEEFF00]).tobytes())
inp = bytearray(len(out))
w = lib.mq_send_buf(dev, len(out), (c_char * len(out)).from_buffer(out))
r = lib.mq_receive_buf(dev, len(inp), (c_char * len(inp)).from_buffer(inp))
lib.join(dev, w)
lib.join(dev, r)
assert bytes(out) == bytes(inp)
assert lib.finish_timeout(dev, 5000) == 1
lib.close_dev(dev)
print("C ABI: PASS")
PY
