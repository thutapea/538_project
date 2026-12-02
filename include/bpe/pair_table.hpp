// PairTable: live adjacent-pair statistics for the incremental trainer.
// Each live pair has a dense id with its count and an occurrence list of
// left-symbol positions. Occurrence lists may hold stale positions; the
// trainer validates each position before merging. Ids are recycled through a
// free list once a pair's count drops to zero.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bpe/common.hpp"
#include "bpe/flat_hash_map.hpp"

namespace bpe {

class PairTable {
 public:
  PairTable() : index_(1u << 16) {}

  std::uint32_t find(TokenId left, TokenId right) const {
    const std::uint32_t* id = index_.find(make_pair_key(left, right));
    return id ? *id : kNoIndex;
  }

  std::uint32_t get_or_create(TokenId left, TokenId right) {
    const PairKey key = make_pair_key(left, right);
    if (const std::uint32_t* id = index_.find(key)) return *id;
    std::uint32_t id;
    if (!free_ids_.empty()) {
      id = free_ids_.back();
      free_ids_.pop_back();
    } else {
      id = static_cast<std::uint32_t>(count_.size());
      count_.push_back(0);
      left_.push_back(kInvalidToken);
      right_.push_back(kInvalidToken);
      positions_.emplace_back();
    }
    count_[id] = 0;
    left_[id] = left;
    right_[id] = right;
    index_.insert(key, id);
    return id;
  }

  // Frees a pair whose count is zero; its id may be reused.
  void release(std::uint32_t id) {
    index_.erase(make_pair_key(left_[id], right_[id]));
    count_[id] = 0;
    left_[id] = kInvalidToken;
    right_[id] = kInvalidToken;
    std::vector<std::uint32_t>().swap(positions_[id]);
    free_ids_.push_back(id);
  }

  void add(std::uint32_t id, std::int64_t delta) noexcept { count_[id] += delta; }

  std::int64_t count(std::uint32_t id) const noexcept { return count_[id]; }
  TokenId left(std::uint32_t id) const noexcept { return left_[id]; }
  TokenId right(std::uint32_t id) const noexcept { return right_[id]; }
  PairPriority priority(std::uint32_t id) const noexcept {
    return PairPriority{count_[id], left_[id], right_[id]};
  }
  bool is_live(std::uint32_t id) const noexcept {
    return id < count_.size() && left_[id] != kInvalidToken;
  }

  std::vector<std::uint32_t>& positions(std::uint32_t id) noexcept { return positions_[id]; }

  std::uint32_t id_limit() const noexcept { return static_cast<std::uint32_t>(count_.size()); }
  std::size_t live_pairs() const noexcept { return index_.size(); }
  const FlatHashMap<PairKey, std::uint32_t>& index() const noexcept { return index_; }

 private:
  FlatHashMap<PairKey, std::uint32_t> index_;
  std::vector<std::int64_t> count_;
  std::vector<TokenId> left_;
  std::vector<TokenId> right_;
  std::vector<std::vector<std::uint32_t>> positions_;
  std::vector<std::uint32_t> free_ids_;
};

}  // namespace bpe
