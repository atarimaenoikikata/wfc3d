#include <cstdint>
#include <iomanip>
#include <iostream>

#include "host_main.h"

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: host/host_main <sw_kernel.rawbinary> [device]\n";
        return 2;
    }

    gpc device = argc == 3 ? gpc(argv[2]) : gpc();
    if (device.load_swk(argv[1]) != 0) {
        std::cerr << "Cannot load sw_kernel: " << argv[1] << '\n';
        return 1;
    }

    edu02::key message{
        .local_id = 0xA1B2C3D4u,
        .category = 0x1357u,
        .revision = 0x2468u,
        .tenant = 0x89ABCDEFu,
        .kind = 0x55AAu,
        .flags = 0x0F0Fu,
    };
    const uint128_t sent = message;

    device.start(event_inspect_key);
    device.mq_send128(sent);

    const uint64_t status = device.mq_receive();
    const uint64_t local_id = device.mq_receive();
    const uint64_t category = device.mq_receive();
    const uint64_t revision = device.mq_receive();
    const uint64_t tenant = device.mq_receive();
    const uint64_t kind = device.mq_receive();
    const uint64_t flags = device.mq_receive();
    const uint128_t received = device.mq_receive128();

    const uint128_c sent_words(sent);
    const uint128_c received_words(received);
    const bool fields_ok =
        local_id == message.local_id &&
        category == message.category &&
        revision == message.revision &&
        tenant == message.tenant &&
        kind == message.kind &&
        flags == message.flags;
    const bool words_ok =
        received_words.lo == sent_words.lo &&
        received_words.hi == sent_words.hi;
    const bool passed = status == 0xED02001ULL && fields_ok && words_ok;

    std::cout << "GPC: " << device.gpc_dev_path << '\n';
    std::cout << "key fields: " << (fields_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "lo: 0x" << std::hex << std::setw(16) << std::setfill('0')
              << sent_words.lo << " -> 0x" << std::setw(16) << received_words.lo << '\n';
    std::cout << "hi: 0x" << std::setw(16) << sent_words.hi << " -> 0x"
              << std::setw(16) << received_words.hi << '\n';
    std::cout << "uint128 layout: " << (words_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
