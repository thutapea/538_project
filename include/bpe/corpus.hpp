// Corpus: raw training bytes plus the chunk boundaries that merges may not
// cross. Chunk rule (shared by training and encoding): a chunk ends after each
// '\n' byte, and additionally after `chunk_len` bytes when chunk_len > 0.
// Chunks are never empty.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bpe {

// Returns chunk start offsets followed by a sentinel equal to data.size().
std::vector<std::size_t> split_chunks(std::string_view data, std::uint32_t chunk_len);

// Calls f(offset, length) for every chunk without materializing the list.
template <typename F>
void for_each_chunk(std::string_view data, std::uint32_t chunk_len, F&& f) {
  std::size_t start = 0;
  const std::size_t n = data.size();
  while (start < n) {
    std::size_t end = start;
    const std::size_t cap = chunk_len == 0 ? n : (n - start < chunk_len ? n : start + chunk_len);
    while (end < cap) {
      if (data[end++] == '\n') break;
    }
    f(start, end - start);
    start = end;
  }
}

class Corpus {
 public:
  Corpus(std::string data, std::uint32_t chunk_len);
  static Corpus from_file(const std::string& path, std::uint32_t chunk_len,
                          std::uint64_t offset = 0, std::uint64_t max_bytes = 0);

  const std::string& data() const noexcept { return data_; }
  std::size_t size() const noexcept { return data_.size(); }
  std::uint32_t chunk_len() const noexcept { return chunk_len_; }
  std::size_t num_chunks() const noexcept { return starts_.empty() ? 0 : starts_.size() - 1; }
  // Start offsets of all chunks plus a trailing sentinel (== size()).
  const std::vector<std::size_t>& chunk_starts() const noexcept { return starts_; }

 private:
  std::string data_;
  std::uint32_t chunk_len_;
  std::vector<std::size_t> starts_;
};

}  // namespace bpe
