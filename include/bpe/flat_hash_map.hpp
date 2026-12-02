// FlatHashMap: open-addressing hash table with linear probing and
// backward-shift deletion (no tombstones). Custom implementation; STL vectors
// are used only as storage.
//
// Complexity (n = size, load factor <= 0.7): expected O(1) find/insert/erase,
// amortized O(1) insert including growth, O(capacity) clear/iteration.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace bpe {

// splitmix64 finalizer: cheap, well-mixed hash for integer keys.
struct IntHash {
  std::uint64_t operator()(std::uint64_t x) const noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
  }
};

template <typename Key, typename Value, typename Hash = IntHash>
class FlatHashMap {
 public:
  explicit FlatHashMap(std::size_t expected_size = 0, Hash hash = Hash{})
      : hash_(std::move(hash)) {
    reserve(expected_size);
  }

  std::size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  std::size_t capacity() const noexcept { return keys_.size(); }

  // Ensure `expected_size` elements fit without growing.
  void reserve(std::size_t expected_size) {
    std::size_t needed = kMinCapacity;
    while (needed * kMaxLoadNum < expected_size * kMaxLoadDen) needed *= 2;
    if (needed > capacity()) rehash(needed);
  }

  // Removes all elements; keeps capacity. O(capacity).
  void clear() noexcept {
    std::fill(used_.begin(), used_.end(), std::uint8_t{0});
    size_ = 0;
  }

  Value* find(const Key& key) noexcept {
    const std::size_t i = find_index(key);
    return i == kNpos ? nullptr : &values_[i];
  }
  const Value* find(const Key& key) const noexcept {
    const std::size_t i = find_index(key);
    return i == kNpos ? nullptr : &values_[i];
  }
  bool contains(const Key& key) const noexcept { return find_index(key) != kNpos; }

  // Inserts (key, value) if key is absent. Returns the stored value and
  // whether an insertion happened. Pointers are invalidated by later inserts.
  std::pair<Value*, bool> insert(const Key& key, const Value& value) {
    if ((size_ + 1) * kMaxLoadDen > capacity() * kMaxLoadNum) rehash(capacity() * 2);
    std::size_t i = home(key);
    while (used_[i]) {
      if (keys_[i] == key) return {&values_[i], false};
      i = (i + 1) & mask_;
    }
    used_[i] = 1;
    keys_[i] = key;
    values_[i] = value;
    ++size_;
    return {&values_[i], true};
  }

  Value& operator[](const Key& key) { return *insert(key, Value{}).first; }

  bool erase(const Key& key) {
    const std::size_t i = find_index(key);
    if (i == kNpos) return false;
    erase_at(i);
    return true;
  }

  // Visits every (key, value). The map must not be modified during the visit.
  template <typename F>
  void for_each(F&& f) const {
    for (std::size_t i = 0; i < keys_.size(); ++i) {
      if (used_[i]) f(keys_[i], values_[i]);
    }
  }

  // Test hook: every element is reachable from its home slot through an
  // unbroken run of occupied slots, keys are unique, and size_ is accurate.
  bool check_invariants() const {
    std::size_t counted = 0;
    for (std::size_t j = 0; j < keys_.size(); ++j) {
      if (!used_[j]) continue;
      ++counted;
      for (std::size_t k = home(keys_[j]); k != j; k = (k + 1) & mask_) {
        if (!used_[k]) return false;
      }
      if (find_index(keys_[j]) != j) return false;  // duplicate key earlier in run
    }
    return counted == size_ && size_ * kMaxLoadDen <= capacity() * kMaxLoadNum;
  }

  std::size_t memory_bytes() const noexcept {
    return capacity() * (sizeof(Key) + sizeof(Value) + sizeof(std::uint8_t));
  }

 private:
  static constexpr std::size_t kMinCapacity = 16;
  static constexpr std::size_t kMaxLoadNum = 7;  // max load factor 0.7
  static constexpr std::size_t kMaxLoadDen = 10;
  static constexpr std::size_t kNpos = static_cast<std::size_t>(-1);

  std::size_t home(const Key& key) const noexcept {
    return static_cast<std::size_t>(hash_(key)) & mask_;
  }

  std::size_t find_index(const Key& key) const noexcept {
    std::size_t i = home(key);
    while (used_[i]) {
      if (keys_[i] == key) return i;
      i = (i + 1) & mask_;
    }
    return kNpos;
  }

  // Backward-shift deletion: pull later run members into the hole when their
  // home slot is not cyclically inside (hole, j]. Keeps probe runs gap-free.
  void erase_at(std::size_t hole) {
    std::size_t j = hole;
    for (;;) {
      j = (j + 1) & mask_;
      if (!used_[j]) break;
      const std::size_t k = home(keys_[j]);
      const bool stays = (hole <= j) ? (hole < k && k <= j) : (hole < k || k <= j);
      if (stays) continue;
      keys_[hole] = keys_[j];
      values_[hole] = std::move(values_[j]);
      hole = j;
    }
    used_[hole] = 0;
    --size_;
  }

  void rehash(std::size_t new_capacity) {
    std::vector<Key> old_keys = std::move(keys_);
    std::vector<Value> old_values = std::move(values_);
    std::vector<std::uint8_t> old_used = std::move(used_);
    keys_.assign(new_capacity, Key{});
    values_.assign(new_capacity, Value{});
    used_.assign(new_capacity, 0);
    mask_ = new_capacity - 1;
    for (std::size_t i = 0; i < old_keys.size(); ++i) {
      if (!old_used[i]) continue;
      std::size_t j = home(old_keys[i]);
      while (used_[j]) j = (j + 1) & mask_;
      used_[j] = 1;
      keys_[j] = old_keys[i];
      values_[j] = std::move(old_values[i]);
    }
  }

  Hash hash_;
  std::vector<Key> keys_;
  std::vector<Value> values_;
  std::vector<std::uint8_t> used_;
  std::size_t size_ = 0;
  std::size_t mask_ = 0;
};

}  // namespace bpe
