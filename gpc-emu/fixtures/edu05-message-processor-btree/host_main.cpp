#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "host_main.h"

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "Usage: host/host_main <sw_kernel.rawbinary> [record_count] [device]\n";
        return 2;
    }

    constexpr uint64_t DEFAULT_RECORD_COUNT = 1'000'000;
    constexpr uint64_t MAX_RECORD_COUNT = 1'000'000;
    const uint64_t record_count = argc >= 3 ? std::stoull(argv[2]) : DEFAULT_RECORD_COUNT;
    if (record_count == 0 || record_count > MAX_RECORD_COUNT) {
        std::cerr << "record_count must be in range 1..1000000\n";
        return 2;
    }
    const uint64_t target_id = record_count / 2;

    gpc device = argc == 4 ? gpc(argv[3]) : gpc();
    if (device.load_swk(argv[1]) != 0) {
        std::cerr << "Cannot load sw_kernel: " << argv[1] << '\n';
        return 1;
    }
    // Один объект MessageProcessor описывает ответный K-V обмен.
    MessageProcessor<account_Key, account_Value> account(&device);
    account_Key target_key{.account_id = target_id, .region = 3};
    account_Value target_value{.balance = target_id * 10, .flags = target_id % 16};
    account_Key received_key;
    account_Value received_value;

    // Каждый элемент повторяет формат MessageProcessor: размер K, K, размер V, V.
    std::vector<uint64_t> batch;
    batch.reserve(1 + 6 * (record_count + 1));
    batch.push_back(record_count);
    for (uint64_t id = 0; id < record_count; ++id) {
        batch.push_back(sizeof(account_Key));
        batch.push_back(id);
        batch.push_back(3);
        batch.push_back(sizeof(account_Value));
        batch.push_back(id * 10);
        batch.push_back(id % 16);
    }
    batch.push_back(target_key.size());
    batch.push_back(target_key.account_id);
    batch.push_back(target_key.region);
    batch.push_back(target_value.size());
    batch.push_back(target_value.balance);
    batch.push_back(target_value.flags);

    device.start(event_store_and_search);
    std::thread *writer = device.mq_send(
        static_cast<uint32_t>(batch.size() * sizeof(uint64_t)),
        reinterpret_cast<const char *>(batch.data()));
    writer->join();
    delete writer;

    const uint64_t response_status = device.mq_receive();
    const bool found_ok = response_status == 0xED05001ULL;
    if (!found_ok) std::cerr << "Статус ответа: 0x" << std::hex << response_status << std::dec << '\n';
    const uint64_t stored_count = device.mq_receive();
    if (found_ok) account.receive_sync(received_key, received_value);

    const bool key_ok =
        received_key.account_id == target_key.account_id &&
        received_key.region == target_key.region;
    const bool value_ok =
        received_value.balance == target_value.balance &&
        received_value.flags == target_value.flags;
    const bool count_ok = stored_count == record_count;
    const bool passed = found_ok && count_ok && key_ok && value_ok;

    std::cout << "records: " << record_count << '\n';
    std::cout << "stored: " << (count_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "found: " << (found_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "key: " << (key_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "value: " << (value_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
