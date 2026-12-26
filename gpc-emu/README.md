# gpc-emu

CPU-only proof-of-concept emulator for the TeraCloud GPC (Leonhard Euler).
It executes the real RISC-V `sw_kernel.rawbinary` programs from the course
examples and implements the host-visible GPC interfaces (MMIO, message queues,
LNH).  In `wfc3d` it is used to develop and test LNH-heavy kernel code
(sparse layers, set operations, BFS, CSG) locally without the board.

## What is implemented

- **RV64IM interpreter** via the [`risky-core`](https://crates.io/crates/risky-core)
  crate (`Cpu64`, per-instruction `step`). The kernel uses no CSRs, atomics,
  compressed instructions or traps.
- **Memory map** (`src/cpu.rs`):
  - `0x100000..0x110000` — 64 KB program RAM (loaded with the rawbinary)
  - `0x200000..` — GPC control registers (`START`, `STATE`, `CONFIG`, `IRQ`)
  - `0x201000..` — MSG memory: 252-word H2C ring + `pidx`/`cidx`
  - `0x300000..` — LNH register interface
  - `0x400000..` — C2H FIFO / flush
- **LNH model** (`src/lnh.rs`): eight ordered `BTreeMap<u128, u64>` structures
  with sync commands (`INS`, `DEL`, `SEARCH`, `NSM`, `NGR`, `NEXT`, `PREV`,
  `FST`, `LST`, `NUM`, `DELSTR`, ...), queued (`*Q`) and mailbox (`*m` /
  `*_mailbox`) result variants, status/error flags and TSC/CSC counters.
- **Host/GPC concurrency** (`src/emu.rs`, `src/shared.rs`): the CPU runs in a
  thread; host writes block when the H2C ring is full; host reads block until
  C2H bytes arrive; handler start/ready uses the same state machine as the real
  driver.
- **Handler parsing** (`src/handlers.rs`): runs `cpp` and extracts the
  `__LINE__`-based event ids exactly like `gpc64io.def_handlers()`.
- **Example host protocols** (`src/example_hosts.rs`): reproduces the C++
  `host_main` logic for edu01..edu09 against the unmodified example
  rawbinaries.

## Run

```bash
cd gpc-emu
cargo run -- demo              # runs edu01..edu09, prints PASS lines
cargo test                     # same checks as an integration test
cargo run -- run <rawbinary> <handlers.h> <handler> \
    --send-word 0x1234 --send-word 0xBEEF --recv 2
```

`fixtures/` contains the `sw_kernel.rawbinary` and `gpc_handlers.h` files
copied from `teracloud1:~/examples/edu/edu01..edu09` (edu01 was built on the
remote first with `make -C ~/examples/edu/edu01-gpc-hello sw-kernel-app`).

Verified locally:

```
== edu01-gpc-hello
echo uint128: PASS
== edu02-key-fields
key fields: PASS
== edu03-btree-range
nsm range: PASS
== edu04-message-processor
key: PASS
value: PASS
result: PASS
== edu05-message-processor-btree
records: 200
stored: PASS
found: PASS
key: PASS
value: PASS
result: PASS
== edu06-message-processor-range
edu06-message-processor-range: range PASS
== edu07-range-iterator
edu07-range-iterator: range PASS
== edu08-long-key-iterator
edu08: range PASS
== edu09-json-long-key
edu09: insert/duplicate/lookup/byte-identity/invalid PASS
```

The `wfc3d` kernel's `ping` and `world_stats` handlers were also checked
manually against the rawbinary from `~/wfc3d/kernel/sw-kernel/sw_kernel.rawbinary`;
the same shim is used for the LNH layer/CSG/BFS handlers.


## C/C++ shim (`liblnh64.so` replacement)

`cpp/` contains a drop-in replacement for `liblnh64.so` that drives the
in-process emulator instead of `/dev/gpc*`:

- `cpp/include/gpc_emu_ffi.h` — C API exported by the Rust cdylib.
- `cpp/src/gpc_shim.cpp` — implements the original `gpc` C++ class from
  `gpc_host.h` (the header is vendored unchanged in `cpp/include/`).
- `cpp/src/lnh64_c_abi.cpp` — implements the `lnh64.c` C ABI
  (`open_dev`, `load_swk`, `start`, `finish_timeout`, `mq_send_ull`,
  `mq_send_buf`, `mq_receive_buf`, `join`, …) used by `gpc64io`.
- `src/ffi.rs` — Rust `cdylib` API (`gpc_emu_*`).

Build:

```bash
make shim
# produces target/release/libgpc_emu.so, liblnh64.so and lnh64.so symlink
```

Use with Python/`gpc64io`:

```bash
LD_LIBRARY_PATH=$PWD/target/release python3 your_notebook.py
```

Use with C++ hosts compiled from the examples:

```bash
g++ -std=gnu++20 -O2 -Icpp/include fixtures/edu01-gpc-hello/host_main.cpp \
    -Ltarget/release -llnh64 -Wl,-rpath,$PWD/target/release -lpthread \
    -o /tmp/host_main
/tmp/host_main fixtures/edu01-gpc-hello/sw_kernel.rawbinary
```

Run the end-to-end shim test (compiles and executes the unmodified example
`host_main.cpp` binaries, the official `sw-kernel-lib/tests` kernel, plus a
C ABI smoke test):

```bash
make test-shim
```

Building the C++ shim requires `g++`, `linux-headers` and `make` (on Alpine:
`apk add g++ linux-headers make`).

## Limitations / next steps

- The LNH set operations `POR`, `PAND`, `PNOT` and range cuts `LSEQ`, `LS`,
  `GREQ`, `GR`, `GRLS` are implemented on the ordered key maps (A-precedence on
  overlapping keys; `GRLS` keeps `KEY2LNH < key < GRLSKEY2LNH`). Queue-reset
  (`*R`/`*QR`) and mailbox-reset control bits are modelled; `SQUIZ` is a no-op
  because the `BTreeMap` model needs no compaction.
- Real-GPC set-operation quirks that the ideal `BTreeMap` cannot reproduce are
  handled conservatively: self-AND (`PAND` with `A == B`) with `R < A`, and
  `PNOT` with `R < A`, report an error instead of returning the corrupt
  duplicated/truncated tree observed on hardware. The kernel avoids both
  patterns (it copies via batched traversal + inserts and falls back to manual
  `A \ B` when `R < A`). The real `POR` traversal bug and the interaction
  between ordered traversal and interleaved writes to another structure are
  not modelled; the kernel avoids `POR` and batches every traverse-then-write
  loop.
- Exact LNH capacity limits, queue credits and hardware timing are not modelled.
  `TSC`/`CSC` simply count guest instructions.
- The CUSE device frontend is **not included**; the `liblnh64.so` shim is the
  supported integration path. On this container `/dev/cuse` exists but
  `open()` fails with `EACCES` (container device/capability policy), so it
  could not be tested here.
