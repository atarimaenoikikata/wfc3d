#include <cstdint>
#include <iostream>
#include <vector>

#include "host_main.h"

namespace {

constexpr uint64_t DEFAULT_RECORD_COUNT = 10'000;
constexpr uint32_t EXPECTED_RANGE_COUNT = 100;
constexpr uint64_t TARGET_TENANT = 7;
constexpr uint32_t TARGET_GROUP = 42;

void append_record(std::vector<uint64_t> &batch,
                   uint64_t item,
                   uint32_t group,
                   uint64_t tenant,
                   uint64_t score) {
    batch.push_back(sizeof(range_Key));
    batch.push_back(item);
    batch.push_back(static_cast<uint64_t>(group) |
                    (static_cast<uint64_t>(tenant) << 32));
    batch.push_back(sizeof(range_Value));
    batch.push_back(score);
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

    MessageProcessor<range_Key, range_Value> record(&device);
    std::vector<uint64_t> batch;
    batch.reserve(1 + 5 * record_count);
    batch.push_back(record_count);

    for (uint32_t item = 0; item < EXPECTED_RANGE_COUNT; ++item) {
        append_record(batch, item, TARGET_GROUP, TARGET_TENANT, item * 10);
    }
    for (uint64_t i = EXPECTED_RANGE_COUNT; i < record_count; ++i) {
        const uint32_t group = 100 + static_cast<uint32_t>(i % 50);
        const uint64_t tenant = 8 + (i / 50) % 8;
        append_record(batch, i, group, tenant, i * 10);
    }

    device.start(event_load_records);
    std::thread *writer = device.mq_send(
        static_cast<uint32_t>(batch.size() * sizeof(uint64_t)),
        reinterpret_cast<const char *>(batch.data()));
    writer->join();
    delete writer;

    const bool load_ok = device.mq_receive() == 0xED07001ULL;
    const uint64_t stored_count = device.mq_receive();

    std::vector<uint64_t> query;
    query.reserve(5);
    // Максимум item задает верхнюю границу целевого диапазона.
    append_record(query, UINT64_MAX, TARGET_GROUP, TARGET_TENANT, 0);

    device.start(event_range_query);
    writer = device.mq_send(
        static_cast<uint32_t>(query.size() * sizeof(uint64_t)),
        reinterpret_cast<const char *>(query.data()));
    writer->join();
    delete writer;

    const bool query_ok = device.mq_receive() == 0xED07002ULL;
    const uint64_t range_count = device.mq_receive();
    bool range_ok = load_ok && query_ok &&
                    stored_count == record_count &&
                    range_count == EXPECTED_RANGE_COUNT;

    for (uint64_t i = 0; i < range_count; ++i) {
        range_Key key;
        range_Value value;
        record.receive_sync(key, value);
        const uint32_t expected_item = EXPECTED_RANGE_COUNT - 1 - static_cast<uint32_t>(i);
        range_ok = range_ok &&
                   key.item == expected_item &&
                   key.group == TARGET_GROUP &&
                   key.tenant == TARGET_TENANT &&
                   value.score == expected_item * 10;
    }

    const bool passed = load_ok && query_ok && range_ok;
    std::cout << "records: " << record_count << '\n';
    std::cout << "stored: " << (stored_count == record_count ? "PASS" : "FAIL") << '\n';
    std::cout << "range count: " << range_count << '\n';
    std::cout << "range: " << (range_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
