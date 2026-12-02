// Shared vocabulary types, pair packing, error types and the deterministic
// pair-priority rule used by every trainer and selector.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace bpe {

using TokenId = std::uint32_t;
using PairKey = std::uint64_t;

inline constexpr TokenId kByteVocabSize = 256;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;
inline constexpr std::uint32_t kNoIndex = 0xFFFFFFFFu;

constexpr PairKey make_pair_key(TokenId left, TokenId right) noexcept {
  return (static_cast<PairKey>(left) << 32) | static_cast<PairKey>(right);
}
constexpr TokenId pair_left(PairKey key) noexcept { return static_cast<TokenId>(key >> 32); }
constexpr TokenId pair_right(PairKey key) noexcept {
  return static_cast<TokenId>(key & 0xFFFFFFFFu);
}

// Merge r (0-based rank) creates token id 256 + r from (left, right).
struct Merge {
  TokenId left = 0;
  TokenId right = 0;
  friend bool operator==(const Merge& a, const Merge& b) noexcept {
    return a.left == b.left && a.right == b.right;
  }
  friend bool operator!=(const Merge& a, const Merge& b) noexcept { return !(a == b); }
};

class BpeError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};
class ModelError : public BpeError {  // corrupt / incompatible model file
 public:
  using BpeError::BpeError;
};
class InputError : public BpeError {  // bad user input (files, token ids, options)
 public:
  using BpeError::BpeError;
};

// Pair priority used everywhere: higher count first; ties broken by the
// smaller left id, then the smaller right id. A total order on distinct pairs,
// so every correct selector must pick exactly the same pair.
struct PairPriority {
  std::int64_t count = 0;
  TokenId left = 0;
  TokenId right = 0;
};

struct HigherPriority {
  bool operator()(const PairPriority& a, const PairPriority& b) const noexcept {
    if (a.count != b.count) return a.count > b.count;
    if (a.left != b.left) return a.left < b.left;
    return a.right < b.right;
  }
};

}  // namespace bpe
