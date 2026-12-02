// Data-structure tests: random operation sequences checked against STL
// references (used only here) plus explicit invariant checks.
#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <unordered_map>
#include <vector>

#include "bpe/common.hpp"
#include "bpe/flat_hash_map.hpp"
#include "bpe/indexed_heap.hpp"
#include "bpe/min_heap.hpp"
#include "test_framework.hpp"

using namespace bpe;

namespace {

// Terrible hash that forces long collision runs and wrap-around.
struct CollidingHash {
  std::uint64_t operator()(std::uint64_t x) const noexcept { return (x % 7) * 1000003ull; }
};

template <typename Map>
void random_map_ops(Map& map, std::uint64_t key_range, int ops, std::uint32_t seed) {
  std::mt19937_64 rng(seed);
  std::unordered_map<std::uint64_t, std::uint64_t> ref;
  for (int i = 0; i < ops; ++i) {
    const std::uint64_t key = rng() % key_range;
    const int op = static_cast<int>(rng() % 4);
    if (op <= 1) {
      const std::uint64_t value = rng();
      const auto [ptr, inserted] = map.insert(key, value);
      const bool ref_inserted = ref.emplace(key, value).second;
      CHECK_EQ(inserted, ref_inserted);
      CHECK_EQ(*ptr, ref[key]);
    } else if (op == 2) {
      CHECK_EQ(map.erase(key), ref.erase(key) == 1);
    } else {
      const std::uint64_t* found = map.find(key);
      const auto it = ref.find(key);
      CHECK_EQ(found != nullptr, it != ref.end());
      if (found) CHECK_EQ(*found, it->second);
    }
    CHECK_EQ(map.size(), ref.size());
    if (i % 97 == 0) CHECK(map.check_invariants());
  }
  CHECK(map.check_invariants());
  std::size_t visited = 0;
  map.for_each([&](std::uint64_t k, std::uint64_t v) {
    ++visited;
    CHECK(ref.count(k) == 1);
    CHECK_EQ(ref[k], v);
  });
  CHECK_EQ(visited, ref.size());
}

}  // namespace

TEST(hash_map_basic_operations) {
  FlatHashMap<std::uint64_t, std::uint64_t> m;
  CHECK(m.empty());
  CHECK(m.find(42) == nullptr);
  CHECK(m.insert(42, 7).second);
  CHECK(!m.insert(42, 9).second);  // no overwrite
  CHECK_EQ(*m.find(42), 7u);
  m[42] = 11;
  CHECK_EQ(*m.find(42), 11u);
  ++m[5];
  CHECK_EQ(*m.find(5), 1u);
  CHECK(m.erase(42));
  CHECK(!m.erase(42));
  CHECK_EQ(m.size(), 1u);
  m.clear();
  CHECK(m.empty());
  CHECK(m.find(5) == nullptr);
  CHECK(m.check_invariants());
}

TEST(hash_map_growth_keeps_all_keys) {
  FlatHashMap<std::uint64_t, std::uint64_t> m;
  for (std::uint64_t i = 0; i < 100000; ++i) m.insert(i * 2654435761ull, i);
  CHECK_EQ(m.size(), 100000u);
  for (std::uint64_t i = 0; i < 100000; ++i) CHECK_EQ(*m.find(i * 2654435761ull), i);
  CHECK(m.check_invariants());
}

TEST(hash_map_random_ops_vs_unordered_map) {
  for (std::uint32_t seed = 1; seed <= 5; ++seed) {
    FlatHashMap<std::uint64_t, std::uint64_t> m;
    random_map_ops(m, 500, 20000, seed);
  }
}

TEST(hash_map_collisions_and_backward_shift_delete) {
  // Only 7 distinct home slots: long runs that wrap around the table, so
  // deletion must shift entries back correctly or later lookups fail.
  for (std::uint32_t seed = 1; seed <= 5; ++seed) {
    FlatHashMap<std::uint64_t, std::uint64_t, CollidingHash> m;
    random_map_ops(m, 200, 10000, seed);
  }
}

TEST(min_heap_matches_sorted_order) {
  std::mt19937 rng(7);
  MinHeap<int> heap;
  std::multiset<int> ref;
  for (int i = 0; i < 20000; ++i) {
    if (ref.empty() || rng() % 3 != 0) {
      const int v = static_cast<int>(rng() % 1000);
      heap.push(v);
      ref.insert(v);
    } else {
      CHECK_EQ(heap.top(), *ref.begin());
      CHECK_EQ(heap.pop(), *ref.begin());
      ref.erase(ref.begin());
    }
    CHECK_EQ(heap.size(), ref.size());
    if (i % 101 == 0) CHECK(heap.check_invariants());
  }
  while (!heap.empty()) {
    CHECK_EQ(heap.pop(), *ref.begin());
    ref.erase(ref.begin());
  }
  CHECK(ref.empty());
}

TEST(min_heap_assign_heapifies) {
  std::vector<int> values;
  for (int i = 0; i < 1000; ++i) values.push_back((i * 7919) % 1000);
  MinHeap<int, std::greater<int>> heap;  // max-heap via comparator
  heap.assign(values);
  CHECK(heap.check_invariants());
  std::sort(values.begin(), values.end(), std::greater<int>());
  for (int v : values) CHECK_EQ(heap.pop(), v);
}

TEST(indexed_heap_random_ops_vs_set) {
  std::mt19937 rng(11);
  IndexedHeap<PairPriority, HigherPriority> heap;
  std::map<std::uint32_t, PairPriority> current;
  auto best_ref = [&]() {
    std::uint32_t best = kNoIndex;
    for (const auto& [id, p] : current) {
      if (best == kNoIndex || HigherPriority{}(p, current[best])) best = id;
    }
    return best;
  };
  for (int i = 0; i < 20000; ++i) {
    const std::uint32_t id = rng() % 300;
    const int op = static_cast<int>(rng() % 3);
    if (op < 2) {
      // Distinct (left, right) per id keeps the priority order total.
      const PairPriority p{static_cast<std::int64_t>(rng() % 50), id, id + 1};
      heap.push_or_update(id, p);
      current[id] = p;
    } else if (heap.contains(id)) {
      heap.erase(id);
      current.erase(id);
    }
    CHECK_EQ(heap.size(), current.size());
    if (!current.empty()) CHECK_EQ(heap.top_id(), best_ref());
    if (i % 101 == 0) CHECK(heap.check_invariants());
  }
  while (!heap.empty()) {
    const std::uint32_t expected = best_ref();
    CHECK_EQ(heap.pop(), expected);
    current.erase(expected);
  }
  CHECK(heap.check_invariants());
}

TEST(pair_priority_tie_break_rule) {
  const HigherPriority before;
  CHECK(before({5, 300, 1}, {4, 0, 0}));  // higher count wins
  CHECK(before({5, 97, 99}, {5, 98, 97}));  // then smaller left id
  CHECK(before({5, 97, 97}, {5, 97, 98}));  // then smaller right id
  CHECK(!before({5, 97, 98}, {5, 97, 98}));
}
