#include <cstdint>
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

    const uint64_t message_lo = 0xDEADBEEFDEADBEEFull;
    const uint64_t message_hi = 0x0123456789ABCDEFull;
    const uint128_t message =
        (static_cast<uint128_t>(message_hi) << 64) | message_lo;

    device.start(event_echo_mq);
    device.mq_send128(message);
    const uint128_t answer = device.mq_receive128();

    std::cout << "GPC: " << device.gpc_dev_path << '\n';
    std::cout << "echo uint128: "
              << (answer == message ? "PASS" : "FAIL") << '\n';
    return answer == message ? 0 : 1;
}
