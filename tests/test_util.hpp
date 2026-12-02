// Helpers shared by the trainer/encoder tests, including an independent
// reference BPE trainer built only on std::map / std::vector.
#pragma once

#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "bpe/common.hpp"
#include "bpe/corpus.hpp"

namespace testutil {

// Random text over a small alphabet (lots of overlapping runs and ties),
// with occasional newlines so chunking matters.
inline std::string random_text(std::mt19937& rng, std::size_t n, int alphabet, bool newlines) {
  std::string s;
  s.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (newlines && rng() % 23 == 0) {
      s.push_back('\n');
    } else {
      s.push_back(static_cast<char>('a' + static_cast<int>(rng() % static_cast<unsigned>(alphabet))));
    }
  }
  return s;
}

inline std::string random_bytes(std::mt19937& rng, std::size_t n) {
  std::string s(n, '\0');
  for (auto& c : s) c = static_cast<char>(rng() & 0xFFu);
  return s;
}

struct ReferenceResult {
  std::vector<bpe::Merge> merges;
  std::vector<std::int64_t> counts;
  std::size_t final_tokens = 0;
};

// Straightforward BPE written independently of the library: chunks as
// vectors, counts in std::map, ties via explicit comparison.
inline ReferenceResult reference_train(const std::string& text, std::uint32_t chunk_len,
                                       std::size_t vocab, std::int64_t min_freq) {
  std::vector<std::vector<std::uint32_t>> chunks;
  bpe::for_each_chunk(text, chunk_len, [&](std::size_t off, std::size_t len) {
    std::vector<std::uint32_t> c;
    for (std::size_t i = 0; i < len; ++i) c.push_back(static_cast<unsigned char>(text[off + i]));
    chunks.push_back(c);
  });
  ReferenceResult res;
  while (256 + res.merges.size() < vocab) {
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::int64_t> counts;
    for (const auto& c : chunks) {
      for (std::size_t i = 0; i + 1 < c.size(); ++i) ++counts[{c[i], c[i + 1]}];
    }
    bool found = false;
    std::pair<std::uint32_t, std::uint32_t> best{};
    std::int64_t best_count = 0;
    for (const auto& [pair, count] : counts) {  // map order = (left, right) ascending
      if (!found || count > best_count) {
        best = pair;
        best_count = count;
        found = true;
      }
    }
    if (!found || best_count < min_freq) break;
    const std::uint32_t id = static_cast<std::uint32_t>(256 + res.merges.size());
    for (auto& c : chunks) {
      std::vector<std::uint32_t> out;
      for (std::size_t i = 0; i < c.size();) {
        if (i + 1 < c.size() && c[i] == best.first && c[i + 1] == best.second) {
          out.push_back(id);
          i += 2;
        } else {
          out.push_back(c[i++]);
        }
      }
      c.swap(out);
    }
    res.merges.push_back({best.first, best.second});
    res.counts.push_back(best_count);
  }
  for (const auto& c : chunks) res.final_tokens += c.size();
  return res;
}

}  // namespace testutil
