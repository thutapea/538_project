// IndexedHeap<Priority, Compare>: binary heap over integer ids in [0, limit)
// with a position index, so the priority of an id can be changed or the id
// removed in O(log n). Compare(a, b) == true means priority `a` goes above `b`.
//
// Complexity: push_or_update/erase/pop O(log n), top O(1), contains O(1).
// Space: O(limit) for the position/priority arrays plus O(n) for the heap.
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace bpe {

template <typename Priority, typename Compare>
class IndexedHeap {
 public:
  static constexpr std::uint32_t kAbsent = 0xFFFFFFFFu;

  explicit IndexedHeap(Compare cmp = Compare{}) : cmp_(std::move(cmp)) {}

  bool empty() const noexcept { return heap_.empty(); }
  std::size_t size() const noexcept { return heap_.size(); }
  bool contains(std::uint32_t id) const noexcept {
    return id < pos_.size() && pos_[id] != kAbsent;
  }

  std::uint32_t top_id() const {
    assert(!heap_.empty());
    return heap_.front();
  }
  const Priority& priority(std::uint32_t id) const {
    assert(contains(id));
    return prio_[id];
  }

  // Inserts `id` or changes its priority.
  void push_or_update(std::uint32_t id, const Priority& p) {
    if (id >= pos_.size()) {
      std::size_t n = pos_.size() < 16 ? 16 : pos_.size();
      while (n <= id) n *= 2;
      pos_.resize(n, kAbsent);
      prio_.resize(n);
    }
    if (pos_[id] == kAbsent) {
      pos_[id] = static_cast<std::uint32_t>(heap_.size());
      heap_.push_back(id);
      prio_[id] = p;
      sift_up(heap_.size() - 1);
      ++inserts_;
      if (heap_.size() > peak_size_) peak_size_ = heap_.size();
    } else {
      const Priority old = prio_[id];
      prio_[id] = p;
      if (cmp_(p, old)) {
        sift_up(pos_[id]);
      } else {
        sift_down(pos_[id]);
      }
      ++updates_;
    }
  }

  void erase(std::uint32_t id) {
    assert(contains(id));
    const std::size_t i = pos_[id];
    const std::uint32_t last = heap_.back();
    heap_.pop_back();
    pos_[id] = kAbsent;
    ++erases_;
    if (i < heap_.size()) {
      heap_[i] = last;
      pos_[last] = static_cast<std::uint32_t>(i);
      sift_up(i);
      sift_down(pos_[last]);
    }
  }

  std::uint32_t pop() {
    const std::uint32_t id = top_id();
    erase(id);
    return id;
  }

  void clear() noexcept {
    for (std::uint32_t id : heap_) pos_[id] = kAbsent;
    heap_.clear();
  }

  bool check_invariants() const {
    for (std::size_t i = 0; i < heap_.size(); ++i) {
      if (heap_[i] >= pos_.size() || pos_[heap_[i]] != i) return false;
      if (i > 0 && cmp_(prio_[heap_[i]], prio_[heap_[(i - 1) / 2]])) return false;
    }
    std::size_t present = 0;
    for (std::uint32_t p : pos_) present += (p != kAbsent) ? 1u : 0u;
    return present == heap_.size();
  }

  std::uint64_t inserts() const noexcept { return inserts_; }
  std::uint64_t updates() const noexcept { return updates_; }
  std::uint64_t erases() const noexcept { return erases_; }
  std::size_t peak_size() const noexcept { return peak_size_; }

 private:
  bool before(std::size_t a, std::size_t b) const {
    return cmp_(prio_[heap_[a]], prio_[heap_[b]]);
  }
  void swap_slots(std::size_t a, std::size_t b) {
    std::swap(heap_[a], heap_[b]);
    pos_[heap_[a]] = static_cast<std::uint32_t>(a);
    pos_[heap_[b]] = static_cast<std::uint32_t>(b);
  }
  void sift_up(std::size_t i) {
    while (i > 0) {
      const std::size_t parent = (i - 1) / 2;
      if (!before(i, parent)) break;
      swap_slots(i, parent);
      i = parent;
    }
  }
  void sift_down(std::size_t i) {
    const std::size_t n = heap_.size();
    for (;;) {
      std::size_t child = 2 * i + 1;
      if (child >= n) break;
      if (child + 1 < n && before(child + 1, child)) ++child;
      if (!before(child, i)) break;
      swap_slots(i, child);
      i = child;
    }
  }

  Compare cmp_;
  std::vector<std::uint32_t> heap_;  // heap slot -> id
  std::vector<std::uint32_t> pos_;   // id -> heap slot or kAbsent
  std::vector<Priority> prio_;       // id -> priority (valid while present)
  std::uint64_t inserts_ = 0;
  std::uint64_t updates_ = 0;
  std::uint64_t erases_ = 0;
  std::size_t peak_size_ = 0;
};

}  // namespace bpe
