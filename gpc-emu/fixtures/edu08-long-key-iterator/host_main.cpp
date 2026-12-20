#include <cstdint>
#include <iostream>
#include <vector>

#include "host_main.h"

namespace {

constexpr uint64_t DEFAULT_RECORD_COUNT = 10'000;
constexpr uint64_t EXPECTED_RANGE_COUNT = 100;
constexpr uint64_t TARGET_TENANT = 7;
constexpr uint64_t TARGET_GROUP = 42;

void append_record(std::vector<uint64_t> &batch,
                   uint64_t item,
                   uint64_t partition,
                   uint64_t group,
                   uint64_t tenant,
                   uint64_t score,
                   uint64_t flags) {
    batch.push_back(sizeof(long_Key));
    batch.push_back(item);
    batch.push_back(partition);
    batch.push_back(group);
    batch.push_back(tenant);
    batch.push_back(sizeof(long_Value));
    batch.push_back(score);
    batch.push_back(flags);
}

}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 4) {
        std::cerr << "Usage: host/host_main <sw_kernel.rawbinary> [record_count] [device]\n";
        return 2;
    }

    const uint64_t record_count = argc >= 3 ? std::stoull(argv[2]) : DEFAULT_RECORD_COUNT;
    if (record_count < EXPECTED_RANGE_COUNT) {
        std::cerr << "record_count must be at least 100\n";
        return 2;
    }

    gpc device = argc == 4 ? gpc(argv[3]) : gpc();
    if (device.load_swk(argv[1]) != 0) {
        std::cerr << "Cannot load sw_kernel: " << argv[1] << '\n';
        return 1;
    }

    MessageProcessor<long_Key, long_Value> record(&device);
    std::vector<uint64_t> batch;
    batch.reserve(1 + 8 * record_count);
    batch.push_back(record_count);

    for (uint64_t item = 0; item < EXPECTED_RANGE_COUNT; ++item) {
        append_record(batch, item, 0, TARGET_GROUP, TARGET_TENANT,
                      item * 10, item / 50);
    }
    for (uint64_t item = EXPECTED_RANGE_COUNT; item < record_count; ++item) {
        const uint64_t group = 100 + item % 50;
        const uint64_t tenant = 8 + (item / 50) % 10;
        append_record(batch, item, 0, group, tenant, item * 10, item / 50);
    }

    device.start(event_load_records);
    std::thread *writer = device.mq_send(
        static_cast<uint32_t>(batch.size() * sizeof(uint64_t)),
        reinterpret_cast<const char *>(batch.data()));
    writer->join();
    delete writer;
    const bool load_ok = device.mq_receive() == 0xED08001ULL;
    const uint64_t stored_count = device.mq_receive();
    std::vector<uint64_t> query;
    query.reserve(8);
    append_record(query, UINT64_MAX, 0, TARGET_GROUP, TARGET_TENANT, 0, 0);

    device.start(event_range_query);
    writer = device.mq_send(
        static_cast<uint32_t>(query.size() * sizeof(uint64_t)),
        reinterpret_cast<const char *>(query.data()));
    writer->join();
    delete writer;
    const bool query_ok = device.mq_receive() == 0xED08002ULL;
    const uint64_t range_count = device.mq_receive();
    bool range_ok = load_ok && query_ok &&
                    stored_count == record_count &&
                    range_count == EXPECTED_RANGE_COUNT;

    for (uint64_t position = 0; position < range_count; ++position) {
        device.start(event_range_item);
        const bool item_ok = device.mq_receive() == 0xED08003ULL;
        const uint64_t item = device.mq_receive();
        const uint64_t expected_item = EXPECTED_RANGE_COUNT - 1 - position;
        range_ok = range_ok && item_ok && item == expected_item;
    }

    // После конца диапазона handler также возвращает полную пару слов.
    device.start(event_range_item);
    const uint64_t end_status = device.mq_receive();
    const uint64_t end_item = device.mq_receive();
    range_ok = range_ok && end_status == 0 && end_item == 0;
    device.finish();

    const bool passed = load_ok && query_ok && range_ok;
    std::cout << "records: " << record_count << '\n';
    std::cout << "stored: " << (stored_count == record_count ? "PASS" : "FAIL") << '\n';
    std::cout << "range count: " << range_count << '\n';
    std::cout << "range: " << (range_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
