// MinHeap<T, Compare>: array-backed binary heap. Compare(a, b) == true means
// `a` must be closer to the top than `b` (std::less -> min-heap). Used as the
// lazy heap of the LazyHeapSelector and as the candidate queue of HeapEncoder.
//
// Complexity: push/pop O(log n), top O(1), assign (Floyd heapify) O(n).
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace bpe {

template <typename T, typename Compare = std::less<T>>
class MinHeap {
 public:
  explicit MinHeap(Compare cmp = Compare{}) : cmp_(std::move(cmp)) {}

  bool empty() const noexcept { return data_.empty(); }
  std::size_t size() const noexcept { return data_.size(); }
  void reserve(std::size_t n) { data_.reserve(n); }
  void clear() noexcept { data_.clear(); }

  const T& top() const {
    assert(!data_.empty());
    return data_.front();
  }

  void push(T value) {
    data_.push_back(std::move(value));
    sift_up(data_.size() - 1);
    ++pushes_;
    if (data_.size() > peak_size_) peak_size_ = data_.size();
  }

  T pop() {
    assert(!data_.empty());
    T out = std::move(data_.front());
    if (data_.size() > 1) data_.front() = std::move(data_.back());
    data_.pop_back();
    if (!data_.empty()) sift_down(0);
    ++pops_;
    return out;
  }

  // Replace the contents with `values` and heapify bottom-up in O(n).
  void assign(std::vector<T> values) {
    data_ = std::move(values);
    for (std::size_t i = data_.size() / 2; i-- > 0;) sift_down(i);
    if (data_.size() > peak_size_) peak_size_ = data_.size();
  }

  bool check_invariants() const {
    for (std::size_t i = 1; i < data_.size(); ++i) {
      if (cmp_(data_[i], data_[(i - 1) / 2])) return false;
    }
    return true;
  }

  std::uint64_t pushes() const noexcept { return pushes_; }
  std::uint64_t pops() const noexcept { return pops_; }
  std::size_t peak_size() const noexcept { return peak_size_; }
  void reset_counters() noexcept {
    pushes_ = 0;
    pops_ = 0;
    peak_size_ = data_.size();
  }

 private:
  void sift_up(std::size_t i) {
    T v = std::move(data_[i]);
    while (i > 0) {
      const std::size_t parent = (i - 1) / 2;
      if (!cmp_(v, data_[parent])) break;
      data_[i] = std::move(data_[parent]);
      i = parent;
    }
    data_[i] = std::move(v);
  }

  void sift_down(std::size_t i) {
    const std::size_t n = data_.size();
    T v = std::move(data_[i]);
    for (;;) {
      std::size_t child = 2 * i + 1;
      if (child >= n) break;
      if (child + 1 < n && cmp_(data_[child + 1], data_[child])) ++child;
      if (!cmp_(data_[child], v)) break;
      data_[i] = std::move(data_[child]);
      i = child;
    }
    data_[i] = std::move(v);
  }

  Compare cmp_;
  std::vector<T> data_;
  std::uint64_t pushes_ = 0;
  std::uint64_t pops_ = 0;
  std::size_t peak_size_ = 0;
};

}  // namespace bpe
