#include <iostream>
#include "gpc_host.h"

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    gpc device;
    if (!device.is_valid() || device.load_swk(argv[1]) != 0) return 1;
    device.start(1);
    const auto failure = device.mq_receive();
    std::cout << "LNH: " << (failure == 0 ? "PASS" : "FAIL")
              << ", stage=" << failure << '\n';
    return failure == 0 ? 0 : 1;
}
