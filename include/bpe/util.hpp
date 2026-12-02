// Small utilities: timing, peak memory, checksums, file I/O.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "bpe/common.hpp"

namespace bpe {

class Timer {
 public:
  Timer() : start_(Clock::now()) {}
  void reset() { start_ = Clock::now(); }
  double elapsed_ms() const {
    return std::chrono::duration<double, std::milli>(Clock::now() - start_).count();
  }
  double elapsed_s() const { return elapsed_ms() / 1000.0; }

 private:
  using Clock = std::chrono::steady_clock;
  Clock::time_point start_;
};

// Peak resident set size of this process in KiB (Linux VmHWM, Windows
// PeakWorkingSetSize). Returns 0 when unavailable.
std::uint64_t peak_rss_kib();

// CRC-32 (IEEE 802.3 polynomial, reflected), used by the model file.
std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t crc = 0);

// FNV-1a 64-bit over a token sequence; used to compare encoder outputs.
std::uint64_t fnv1a64_tokens(const std::vector<TokenId>& tokens);

// Reads up to max_bytes (0 = all) starting at offset. Throws InputError.
std::string read_file(const std::string& path, std::uint64_t offset = 0,
                      std::uint64_t max_bytes = 0);
void write_file(const std::string& path, std::string_view bytes);

}  // namespace bpe
