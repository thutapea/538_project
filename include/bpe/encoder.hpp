// Encoder: applies a Model's merges to text. Encoding semantics equal
// training semantics: within each chunk, merges are applied in rank order,
// each one greedily left to right. Both encoders must produce identical ids.
//
// NaiveEncoder  repeatedly scans the chunk for the lowest-rank adjacent pair
//               and merges all its occurrences. O(L * D) per chunk of length
//               L with D distinct merges applied (worst case O(L^2)).
// HeapEncoder   linked symbol list + min-heap of (rank, position) candidates
//               with lazy invalidation. O(L log L) per chunk.
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "bpe/common.hpp"
#include "bpe/flat_hash_map.hpp"
#include "bpe/min_heap.hpp"
#include "bpe/model.hpp"

namespace bpe {

struct EncodeStats {
  std::uint64_t chunks = 0;
  std::uint64_t bytes = 0;
  std::uint64_t rank_lookups = 0;
  std::uint64_t merges_applied = 0;
  std::uint64_t heap_pushes = 0;
  std::uint64_t heap_pops = 0;
  std::uint64_t stale_pops = 0;
  bool time_limit_hit = false;
};

class Encoder {
 public:
  explicit Encoder(const Model& model);
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  virtual ~Encoder() = default;

  virtual const char* name() const noexcept = 0;

  // Encodes `text` with the model's chunk rule.
  std::vector<TokenId> encode(std::string_view text);
  // Encodes `text` with an explicit chunk rule, appending ids to `out`.
  // Stops early (stats().time_limit_hit) after time_limit_seconds if > 0.
  void encode(std::string_view text, std::uint32_t chunk_len, std::vector<TokenId>& out,
              double time_limit_seconds = 0.0);

  const EncodeStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept { stats_ = EncodeStats{}; }

 protected:
  static constexpr std::uint32_t kNoRank = 0xFFFFFFFFu;

  virtual void encode_chunk(const unsigned char* bytes, std::size_t n,
                            std::vector<TokenId>& out) = 0;

  std::uint32_t rank_of(TokenId left, TokenId right) noexcept {
    ++stats_.rank_lookups;
    const std::uint32_t* r = ranks_.find(make_pair_key(left, right));
    return r ? *r : kNoRank;
  }

  const Merge& merge_at(std::uint32_t rank) const noexcept { return merges_[rank]; }

  EncodeStats stats_;

 private:
  std::vector<Merge> merges_;                  // rank -> pair
  FlatHashMap<PairKey, std::uint32_t> ranks_;  // pair -> merge rank
  std::uint32_t model_chunk_len_;
};

class NaiveEncoder final : public Encoder {
 public:
  using Encoder::Encoder;
  const char* name() const noexcept override { return "naive"; }

 protected:
  void encode_chunk(const unsigned char* bytes, std::size_t n, std::vector<TokenId>& out) override;

 private:
  std::vector<TokenId> buf_;
};

class HeapEncoder final : public Encoder {
 public:
  using Encoder::Encoder;
  const char* name() const noexcept override { return "heap"; }

 protected:
  void encode_chunk(const unsigned char* bytes, std::size_t n, std::vector<TokenId>& out) override;

 private:
  struct Candidate {
    std::uint32_t rank;
    std::uint32_t pos;
  };
  struct CandidateLess {
    bool operator()(const Candidate& a, const Candidate& b) const noexcept {
      return a.rank != b.rank ? a.rank < b.rank : a.pos < b.pos;
    }
  };
  void push_candidate(std::uint32_t pos);

  std::vector<TokenId> sym_;
  std::vector<std::uint32_t> prev_;
  std::vector<std::uint32_t> next_;
  MinHeap<Candidate, CandidateLess> heap_;
};

// "naive" | "heap"; throws InputError otherwise.
std::unique_ptr<Encoder> make_encoder(std::string_view name, const Model& model);

}  // namespace bpe
