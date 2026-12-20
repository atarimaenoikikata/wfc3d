#include <array>
#include <cstdint>
#include <iostream>

#include "host_main.h"

namespace {

constexpr std::array<uint64_t, 4> EXPECTED_ITEMS = {70, 40, 20, 10};
constexpr uint64_t EXPECTED_STORED_COUNT = 68;

bool read_and_check_range(gpc &device) {
    // Формат ответа совпадает с порядком mq_send в sw-kernel.
    const uint64_t count = device.mq_receive();
    bool passed = count == EXPECTED_ITEMS.size();

    std::cout << "nsm range count: " << count << '\n';
    for (uint64_t i = 0; i < count; ++i) {
        const uint64_t item = device.mq_receive();
        const uint64_t score = device.mq_receive();
        std::cout << "  item=" << item << ", score=" << score << '\n';
        passed = passed && i < EXPECTED_ITEMS.size() &&
                 item == EXPECTED_ITEMS[i] && score == item * 10;
    }

    std::cout << "nsm range: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed;
}

}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: host/host_main <sw_kernel.rawbinary> [device]\n";
        return 2;
    }

    // lnh64.so предоставляет host API и выбирает GPC из выделенных контейнеру устройств.
    gpc device = argc == 3 ? gpc(argv[2]) : gpc();
    if (device.load_swk(argv[1]) != 0) {
        std::cerr << "Cannot load sw_kernel: " << argv[1] << '\n';
        return 1;
    }

    // sw-kernel возвращает status, диапазон результатов и число всех записей.
    device.start(event_run_range_demo);
    const bool status_ok = device.mq_receive() == 0xED03001ULL;
    const bool range_ok = read_and_check_range(device);
    const bool stored_ok = device.mq_receive() == EXPECTED_STORED_COUNT;
    const bool passed = status_ok && range_ok && stored_ok;

    std::cout << "stored records: " << (stored_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
