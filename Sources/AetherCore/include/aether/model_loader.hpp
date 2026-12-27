#pragma once

#include "aether/types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace aether {

struct TensorView {
    const void* data = nullptr;
    TensorDesc desc;
};

// Writer for the 16KB-page-aligned .aeth binary container format.
// Every tensor payload is aligned to kApplePageSize (16,384 bytes) so iOS can
// wrap mmap'd slices directly with MTLDevice.makeBuffer(bytesNoCopy:).
class AethModelWriter {
public:
    explicit AethModelWriter(const TransformerConfig& config);

    void add_tensor(const std::string& name,
                    DType dtype,
                    const std::vector<uint64_t>& shape,
                    const void* data,
                    std::size_t byte_size);

    StatusCode write_to_file(const std::string& path) const;

private:
    struct PendingTensor {
        TensorDesc desc;
        std::vector<uint8_t> payload;
    };

    TransformerConfig config_;
    std::vector<PendingTensor> tensors_;
};

// Zero-copy read-only POSIX mmap loader for .aeth weight containers.
class AethModelFile {
public:
    AethModelFile() = default;
    ~AethModelFile();

    AethModelFile(const AethModelFile&) = delete;
    AethModelFile& operator=(const AethModelFile&) = delete;
    AethModelFile(AethModelFile&& other) noexcept;
    AethModelFile& operator=(AethModelFile&& other) noexcept;

    StatusCode open(const std::string& path);
    void close() noexcept;

    bool is_open() const noexcept { return mapped_base_ != nullptr; }
    const void* mapped_base() const noexcept { return mapped_base_; }
    std::size_t mapped_size() const noexcept { return mapped_size_; }
    const TransformerConfig& config() const noexcept { return config_; }

    bool has_tensor(const std::string& name) const noexcept;
    StatusCode get_tensor(const std::string& name, TensorView& out_view) const noexcept;
    std::vector<std::string> tensor_names() const;

private:
    int fd_ = -1;
    void* mapped_base_ = nullptr;
    std::size_t mapped_size_ = 0;
    TransformerConfig config_{};
    std::unordered_map<std::string, TensorDesc> index_;
};

} // namespace aether
