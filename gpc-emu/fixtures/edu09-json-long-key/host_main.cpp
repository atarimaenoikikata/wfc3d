#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include "host_main.h"

namespace {

struct DocumentResponse {
    uint64_t status;
    uint64_t storage_id;
    uint64_t document_id;
    uint64_t sample_count;
};

void send_json(gpc &device, const std::string &json) {
    device.mq_send(json.size());
    for (size_t offset = 0; offset < json.size(); offset += sizeof(uint64_t)) {
        uint64_t word = 0;
        const size_t bytes = std::min(sizeof(word), json.size() - offset);
        std::memcpy(&word, json.data() + offset, bytes);
        device.mq_send(word);
    }
}

DocumentResponse access_document(gpc &device,
                                 uint32_t handler,
                                 const std::string &json) {
    device.start(handler);
    send_json(device, json);
    return {
        device.mq_receive(),
        device.mq_receive(),
        device.mq_receive(),
        device.mq_receive()
    };
}

}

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

    device.start(event_reset_documents);
    const bool reset_ok = device.mq_receive() == DOCUMENT_RESET_OK;

    const std::array<std::string, 3> documents = {
        R"({"id":17,"kind":"sensor","samples":[10,20,30]})",
        R"({"id":23,"kind":"sensor","samples":[7,11]})",
        R"({"id":31,"kind":"actuator","samples":[1]})"
    };
    const std::array<uint64_t, 3> document_ids = {17, 23, 31};
    const std::array<uint64_t, 3> sample_counts = {3, 2, 1};

    bool insert_ok = reset_ok;
    for (size_t i = 0; i < documents.size(); ++i) {
        const auto response =
            access_document(device, event_insert_document, documents[i]);
        insert_ok = insert_ok &&
                    response.status == DOCUMENT_INSERTED &&
                    response.storage_id == i + 1 &&
                    response.document_id == document_ids[i] &&
                    response.sample_count == sample_counts[i];
    }

    const auto duplicate =
        access_document(device, event_insert_document, documents[0]);
    const bool duplicate_ok =
        duplicate.status == DOCUMENT_EXISTING &&
        duplicate.storage_id == 1 &&
        duplicate.document_id == document_ids[0];

    bool lookup_ok = true;
    for (size_t i = 0; i < documents.size(); ++i) {
        const auto response =
            access_document(device, event_lookup_document, documents[i]);
        lookup_ok = lookup_ok &&
                    response.status == DOCUMENT_FOUND &&
                    response.storage_id == i + 1 &&
                    response.document_id == document_ids[i] &&
                    response.sample_count == sample_counts[i];
    }

    const std::string same_object_other_bytes =
        R"({"samples":[10,20,30], "kind":"sensor", "id":17})";
    const auto byte_identity =
        access_document(device, event_lookup_document, same_object_other_bytes);
    const bool byte_identity_ok =
        byte_identity.status == DOCUMENT_NOT_FOUND &&
        byte_identity.storage_id == 0;

    const auto invalid =
        access_document(device, event_insert_document, R"({"id":99})");
    const bool invalid_ok = invalid.status == DOCUMENT_INVALID;
    device.finish();

    const bool passed = insert_ok && duplicate_ok && lookup_ok &&
                        byte_identity_ok && invalid_ok;
    std::cout << "insert: " << (insert_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "duplicate: " << (duplicate_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "lookup: " << (lookup_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "byte identity: " << (byte_identity_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "invalid JSON: " << (invalid_ok ? "PASS" : "FAIL") << '\n';
    std::cout << "result: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
