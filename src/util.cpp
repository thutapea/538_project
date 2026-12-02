#include "bpe/util.hpp"

#include <array>
#include <fstream>
#include <limits>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// windows.h must precede psapi.h
#include <psapi.h>
#elif defined(__linux__)
#include <cstdio>
#include <cstring>
#endif

namespace bpe {

std::uint64_t peak_rss_kib() {
#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<std::uint64_t>(pmc.PeakWorkingSetSize) / 1024u;
  }
  return 0;
#elif defined(__linux__)
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return 0;
  char line[256];
  std::uint64_t kib = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::strncmp(line, "VmHWM:", 6) == 0) {
      kib = std::strtoull(line + 6, nullptr, 10);
      break;
    }
  }
  std::fclose(f);
  return kib;
#else
  return 0;
#endif
}

namespace {
std::array<std::uint32_t, 256> make_crc_table() {
  std::array<std::uint32_t, 256> table{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    table[i] = c;
  }
  return table;
}
}  // namespace

std::uint32_t crc32(const void* data, std::size_t size, std::uint32_t crc) {
  static const std::array<std::uint32_t, 256> table = make_crc_table();
  const auto* p = static_cast<const unsigned char*>(data);
  crc = ~crc;
  for (std::size_t i = 0; i < size; ++i) crc = table[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  return ~crc;
}

std::uint64_t fnv1a64_tokens(const std::vector<TokenId>& tokens) {
  std::uint64_t h = 0xCBF29CE484222325ull;
  for (TokenId t : tokens) {
    for (int b = 0; b < 4; ++b) {
      h ^= (t >> (8 * b)) & 0xFFu;
      h *= 0x100000001B3ull;
    }
  }
  return h;
}

std::string read_file(const std::string& path, std::uint64_t offset, std::uint64_t max_bytes) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw InputError("cannot open file: " + path);
  const std::streamoff end = in.tellg();
  if (end < 0) throw InputError("cannot determine size of file: " + path);
  const auto file_size = static_cast<std::uint64_t>(end);
  if (offset > file_size) throw InputError("offset beyond end of file: " + path);
  std::uint64_t n = file_size - offset;
  if (max_bytes != 0 && max_bytes < n) n = max_bytes;
  if (n > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    throw InputError("file too large: " + path);
  }
  std::string data(static_cast<std::size_t>(n), '\0');
  in.seekg(static_cast<std::streamoff>(offset));
  if (n > 0 && !in.read(data.data(), static_cast<std::streamsize>(n))) {
    throw InputError("failed to read file: " + path);
  }
  return data;
}

void write_file(const std::string& path, std::string_view bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw InputError("cannot open file for writing: " + path);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw InputError("failed to write file: " + path);
}

}  // namespace bpe
