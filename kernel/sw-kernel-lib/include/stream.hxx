#include <functional>
#include <cstddef>
#include "gpc_io_swk.h"

const size_t STREAM_READ_SIZE = 8;
const size_t STREAM_WRITE_SIZE = 7;
const size_t STREAM_BUF_SIZE = 128; // Размер статического буфера

class StreamProcessor {
    public:
        StreamProcessor(std::function<void(const char*, size_t)> send, std::function<size_t(char*, size_t)> receive)
            : send_(send), receive_(receive) {}
    
        // Метод для чтения данных
        void read() {
            char buffer[STREAM_READ_SIZE];
            size_t bytesRead = 0;
    
            while (bytesRead = receive_(buffer, STREAM_READ_SIZE)) {
                for (size_t i = 0; i < bytesRead; ++i) {
                    processByte(buffer[i]);
                }
            }
        }
    
        // Метод для записи данных
        void write() {
            while (writeBufferSize_ > 0) {
                size_t bytesToWrite = std::min(writeBufferSize_, STREAM_WRITE_SIZE);
                send_(writeBuffer_, bytesToWrite);
    
                // Сдвигаем оставшиеся данные в начало буфера вручную
                for (size_t i = 0; i < writeBufferSize_ - bytesToWrite; ++i) {
                    writeBuffer_[i] = writeBuffer_[i + bytesToWrite];
                }
                writeBufferSize_ -= bytesToWrite;
            }
        }
    
        // Метод для удаления экранирующих символов
        void remove_escape_chars() {
            size_t resultIndex = 0;
            bool escapeNext = false;
    
            for (size_t i = 0; i < readBufferSize_; ++i) {
                char currentByte = readBuffer_[i];
    
                if (escapeNext) {
                    // Если предыдущий символ был ESCAPE_MARKER, обрабатываем текущий символ как экранированный
                    if (currentByte == END_MARKER) {
                        writeBuffer_[writeBufferSize_++] = END_MARKER;
                    }
                    escapeNext = false;
                } else if (currentByte == ESCAPE_MARKER) {
                    // Если текущий символ ESCAPE_MARKER, устанавливаем флаг для следующего символа
                    escapeNext = true;
                } else if (currentByte != SPACE_MARKER) {
                    // Пропускаем SPACE_MARKER, остальные символы добавляем в буфер записи
                    writeBuffer_[writeBufferSize_++] = currentByte;
                }
            }
    
            readBufferSize_ = 0; // Очищаем буфер чтения после обработки
        }
    
    private:
        void processByte(char byte) {
            if (readBufferSize_ < STREAM_BUF_SIZE) {
                readBuffer_[readBufferSize_++] = byte; // Добавляем байт в буфер чтения
            } else {
                // Если буфер переполнен, обрабатываем данные и очищаем буфер
                remove_escape_chars();
                readBuffer_[readBufferSize_++] = byte; // Добавляем текущий байт
            }
        }
    
        std::function<void(const char*, size_t)> send_;
        std::function<size_t(char*, size_t)> receive_;
    
        char readBuffer_[STREAM_BUF_SIZE]; // Буфер для хранения прочитанных данных
        size_t readBufferSize_ = 0;       // Текущий размер данных в буфере чтения
    
        char writeBuffer_[STREAM_BUF_SIZE]; // Буфер для хранения данных, готовых к записи
        size_t writeBufferSize_ = 0;       // Текущий размер данных в буфере записи
};

    
// Пример пользовательских функций для ввода и вывода
void sendFunction(const char* data, size_t size) {
    // Реализация функции отправки данных (например, запись в файл или сеть)
    // Здесь можно использовать write(), send() или другую низкоуровневую функцию.
    // Например:
    // write(fileDescriptor, data, size);
    mq_send(*(uint64_t*)data);
}

size_t receiveFunction(char* data, size_t size) {
    // Реализация функции получения данных (например, чтение из файла или сети)
    // Здесь можно использовать read(), recv() или другую низкоуровневую функцию.
    // Например:
    // read(fileDescriptor, data, size);
    uint64_t chunk = mq_receive();
    for (int i;i<size;i++) {
        data[i] = ((char*)&chunk)[i];
    }
    return 8;
}


