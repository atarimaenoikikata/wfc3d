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
    // Один объект MessageProcessor описывает и отправку, и прием K-V.
    MessageProcessor<account_Key, account_Value> account(&device);
    account_Key sent_key{.account_id = 42, .region = 3};
    account_Value sent_value{.balance = 125000, .flags = 5};
    account_Key received_key;
    account_Value received_value;

    device.start(event_store_and_fetch);
    account.send_sync(sent_key, sent_key.size(), sent_value, sent_value.size());

    const bool status_ok = device.mq_receive() == 0xED04001ULL;
    account.receive_sync(received_key, received_value);

    const bool key_ok =
        received_key.account_id == sent_key.account_id &&
        received_key.region == sent_key.region;
    const bool value_ok =
        received_value.balance == sent_value.balance &&
        received_value.flags == sent_value.flags;
    const bool passed = status_ok && key_ok && value_ok;

    std::cout << "key: " << (key_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "value: " << (value_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
