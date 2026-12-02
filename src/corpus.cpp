#include "bpe/corpus.hpp"

#include <utility>

#include "bpe/util.hpp"

namespace bpe {

std::vector<std::size_t> split_chunks(std::string_view data, std::uint32_t chunk_len) {
  std::vector<std::size_t> starts;
  for_each_chunk(data, chunk_len, [&](std::size_t offset, std::size_t) { starts.push_back(offset); });
  starts.push_back(data.size());
  return starts;
}

Corpus::Corpus(std::string data, std::uint32_t chunk_len)
    : data_(std::move(data)), chunk_len_(chunk_len), starts_(split_chunks(data_, chunk_len)) {}

Corpus Corpus::from_file(const std::string& path, std::uint32_t chunk_len, std::uint64_t offset,
                         std::uint64_t max_bytes) {
  return Corpus(read_file(path, offset, max_bytes), chunk_len);
}

}  // namespace bpe
