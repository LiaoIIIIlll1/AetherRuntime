#include "aether/model_loader.hpp"

#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace aether {

namespace {

constexpr char kAethMagic[8] = {'A', 'E', 'T', 'H', '0', '0', '0', '1'};
constexpr uint32_t kAethVersion = 1;

#pragma pack(push, 1)
struct AethBinaryHeader {
    char magic[8];
    uint32_t version;
    uint32_t page_alignment;
    uint32_t num_tensors;
    uint32_t reserved;
    uint64_t directory_offset;
    uint64_t directory_size;
    // Serialized TransformerConfig fields
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_attention_heads;
    uint32_t num_kv_heads;
    uint32_t max_seq_len;
    uint32_t vision_hidden_size;
    float rms_norm_eps;
    float rope_theta;
    uint32_t weight_dtype;
    uint32_t pad;
};

struct AethTensorEntryDisk {
    uint32_t name_len;
    uint32_t dtype;
    uint32_t ndims;
    uint32_t reserved;
    uint64_t shape[4];
    uint64_t data_offset;
    uint64_t byte_size;
};
#pragma pack(pop)

} // namespace

AethModelWriter::AethModelWriter(const TransformerConfig& config) : config_(config) {}

void AethModelWriter::add_tensor(const std::string& name,
                                 DType dtype,
                                 const std::vector<uint64_t>& shape,
                                 const void* data,
                                 std::size_t byte_size) {
    PendingTensor t{};
    t.desc.name = name;
    t.desc.dtype = dtype;
    t.desc.shape = shape;
    t.desc.byte_size = byte_size;
    t.payload.resize(byte_size);
    if (byte_size > 0 && data != nullptr) {
        std::memcpy(t.payload.data(), data, byte_size);
    }
    tensors_.push_back(std::move(t));
}

StatusCode AethModelWriter::write_to_file(const std::string& path) const {
    // Compute directory size first.
    std::size_t dir_size = 0;
    for (const auto& t : tensors_) {
        dir_size += sizeof(AethTensorEntryDisk) + t.desc.name.size();
    }

    const uint64_t dir_offset = sizeof(AethBinaryHeader);
    uint64_t cursor = align_up(dir_offset + dir_size, kApplePageSize);

    std::vector<uint64_t> offsets;
    offsets.reserve(tensors_.size());
    for (const auto& t : tensors_) {
        offsets.push_back(cursor);
        cursor = align_up(cursor + t.desc.byte_size, kApplePageSize);
    }

    AethBinaryHeader hdr{};
    std::memcpy(hdr.magic, kAethMagic, sizeof(kAethMagic));
    hdr.version = kAethVersion;
    hdr.page_alignment = static_cast<uint32_t>(kApplePageSize);
    hdr.num_tensors = static_cast<uint32_t>(tensors_.size());
    hdr.directory_offset = dir_offset;
    hdr.directory_size = dir_size;
    hdr.vocab_size = config_.vocab_size;
    hdr.hidden_size = config_.hidden_size;
    hdr.intermediate_size = config_.intermediate_size;
    hdr.num_layers = config_.num_layers;
    hdr.num_attention_heads = config_.num_attention_heads;
    hdr.num_kv_heads = config_.num_kv_heads;
    hdr.max_seq_len = config_.max_seq_len;
    hdr.vision_hidden_size = config_.vision_hidden_size;
    hdr.rms_norm_eps = config_.rms_norm_eps;
    hdr.rope_theta = config_.rope_theta;
    hdr.weight_dtype = static_cast<uint32_t>(config_.weight_dtype);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return StatusCode::IOError;
    }

    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        const auto& t = tensors_[i];
        AethTensorEntryDisk entry{};
        entry.name_len = static_cast<uint32_t>(t.desc.name.size());
        entry.dtype = static_cast<uint32_t>(t.desc.dtype);
        entry.ndims = static_cast<uint32_t>(std::min<std::size_t>(t.desc.shape.size(), 4));
        for (uint32_t d = 0; d < entry.ndims; ++d) {
            entry.shape[d] = t.desc.shape[d];
        }
        entry.data_offset = offsets[i];
        entry.byte_size = t.desc.byte_size;

        out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
        out.write(t.desc.name.data(), static_cast<std::streamsize>(t.desc.name.size()));
    }

    std::vector<char> zeros(kApplePageSize, 0);
    auto pad_to = [&](uint64_t target_offset) {
        const uint64_t pos = static_cast<uint64_t>(out.tellp());
        if (target_offset > pos) {
            uint64_t rem = target_offset - pos;
            while (rem > 0) {
                const std::size_t chunk = static_cast<std::size_t>(std::min<uint64_t>(rem, zeros.size()));
                out.write(zeros.data(), static_cast<std::streamsize>(chunk));
                rem -= chunk;
            }
        }
    };

    for (std::size_t i = 0; i < tensors_.size(); ++i) {
        pad_to(offsets[i]);
        const auto& payload = tensors_[i].payload;
        if (!payload.empty()) {
            out.write(reinterpret_cast<const char*>(payload.data()),
                      static_cast<std::streamsize>(payload.size()));
        }
    }
    // Pad final file size to page boundary so bytesNoCopy lengths are always page-aligned.
    pad_to(cursor);

    if (!out.good()) {
        return StatusCode::IOError;
    }
    return StatusCode::Ok;
}

AethModelFile::~AethModelFile() {
    close();
}

AethModelFile::AethModelFile(AethModelFile&& other) noexcept
    : fd_(other.fd_),
      mapped_base_(other.mapped_base_),
      mapped_size_(other.mapped_size_),
      config_(other.config_),
      index_(std::move(other.index_)) {
    other.fd_ = -1;
    other.mapped_base_ = nullptr;
    other.mapped_size_ = 0;
}

AethModelFile& AethModelFile::operator=(AethModelFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        mapped_base_ = other.mapped_base_;
        mapped_size_ = other.mapped_size_;
        config_ = other.config_;
        index_ = std::move(other.index_);
        other.fd_ = -1;
        other.mapped_base_ = nullptr;
        other.mapped_size_ = 0;
    }
    return *this;
}

StatusCode AethModelFile::open(const std::string& path) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return StatusCode::IOError;
    }

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(AethBinaryHeader))) {
        close();
        return StatusCode::FormatError;
    }

    mapped_size_ = static_cast<std::size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        close();
        return StatusCode::IOError;
    }
    mapped_base_ = ptr;

    const auto* base_bytes = static_cast<const uint8_t*>(mapped_base_);
    AethBinaryHeader hdr{};
    std::memcpy(&hdr, base_bytes, sizeof(hdr));

    if (std::memcmp(hdr.magic, kAethMagic, sizeof(kAethMagic)) != 0 ||
        hdr.version != kAethVersion ||
        hdr.page_alignment != kApplePageSize) {
        close();
        return StatusCode::FormatError;
    }

    if (hdr.directory_offset + hdr.directory_size > mapped_size_) {
        close();
        return StatusCode::FormatError;
    }

    config_.vocab_size = hdr.vocab_size;
    config_.hidden_size = hdr.hidden_size;
    config_.intermediate_size = hdr.intermediate_size;
    config_.num_layers = hdr.num_layers;
    config_.num_attention_heads = hdr.num_attention_heads;
    config_.num_kv_heads = hdr.num_kv_heads;
    config_.max_seq_len = hdr.max_seq_len;
    config_.vision_hidden_size = hdr.vision_hidden_size;
    config_.rms_norm_eps = hdr.rms_norm_eps;
    config_.rope_theta = hdr.rope_theta;
    config_.weight_dtype = static_cast<DType>(hdr.weight_dtype);

    std::size_t cursor = static_cast<std::size_t>(hdr.directory_offset);
    const std::size_t dir_end = cursor + static_cast<std::size_t>(hdr.directory_size);

    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        if (cursor + sizeof(AethTensorEntryDisk) > dir_end) {
            close();
            return StatusCode::FormatError;
        }
        AethTensorEntryDisk entry{};
        std::memcpy(&entry, base_bytes + cursor, sizeof(entry));
        cursor += sizeof(entry);

        if (cursor + entry.name_len > dir_end || entry.ndims > 4) {
            close();
            return StatusCode::FormatError;
        }

        TensorDesc desc{};
        desc.name.assign(reinterpret_cast<const char*>(base_bytes + cursor), entry.name_len);
        cursor += entry.name_len;

        desc.dtype = static_cast<DType>(entry.dtype);
        desc.shape.assign(entry.shape, entry.shape + entry.ndims);
        desc.data_offset = entry.data_offset;
        desc.byte_size = entry.byte_size;

        // Enforce 16KB alignment and bounds safety.
        if ((desc.data_offset % kApplePageSize) != 0 ||
            desc.data_offset + desc.byte_size > mapped_size_) {
            close();
            return StatusCode::FormatError;
        }

        index_.emplace(desc.name, std::move(desc));
    }

    return StatusCode::Ok;
}

void AethModelFile::close() noexcept {
    index_.clear();
    if (mapped_base_ != nullptr) {
        ::munmap(mapped_base_, mapped_size_);
        mapped_base_ = nullptr;
        mapped_size_ = 0;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool AethModelFile::has_tensor(const std::string& name) const noexcept {
    return index_.find(name) != index_.end();
}

StatusCode AethModelFile::get_tensor(const std::string& name, TensorView& out_view) const noexcept {
    if (!is_open()) {
        return StatusCode::IOError;
    }
    auto it = index_.find(name);
    if (it == index_.end()) {
        return StatusCode::InvalidArgument;
    }
    out_view.desc = it->second;
    out_view.data = static_cast<const uint8_t*>(mapped_base_) + it->second.data_offset;
    return StatusCode::Ok;
}

std::vector<std::string> AethModelFile::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(index_.size());
    for (const auto& kv : index_) {
        names.push_back(kv.first);
    }
    return names;
}

} // namespace aether
