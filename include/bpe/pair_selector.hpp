// PairSelector: interchangeable policy that finds the highest-priority live
// pair (see HigherPriority) for the incremental trainer.
//
//   ScanSelector        linear scan of all pair ids per merge   O(P) select
//   LazyHeapSelector    max-heap, push on every change; stale    O(log H) amortized
//                       entries are discarded when they surface
//   IndexedHeapSelector heap with position index; exact          O(log P) update
//                       decrease/increase-key and removal
//
// Protocol: reset() once after the initial counts are built, on_update(id)
// after any batch of count changes for `id` (including the drop to zero,
// before the id is released), select() before each merge.
#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "bpe/common.hpp"
#include "bpe/indexed_heap.hpp"
#include "bpe/min_heap.hpp"
#include "bpe/pair_table.hpp"

namespace bpe {

struct SelectorStats {
  std::uint64_t updates = 0;     // on_update calls
  std::uint64_t pushes = 0;      // heap insertions
  std::uint64_t pops = 0;        // heap removals (incl. stale)
  std::uint64_t stale_pops = 0;  // lazy heap: outdated entries discarded
  std::uint64_t sifts = 0;       // indexed heap: in-place key changes
  std::uint64_t scanned = 0;     // scan: pair slots examined
  std::uint64_t rebuilds = 0;    // lazy heap: compaction rebuilds
  std::uint64_t peak_size = 0;   // largest heap size
  std::uint64_t heap_ops() const noexcept { return pushes + pops + sifts; }
};

class PairSelector {
 public:
  PairSelector() = default;
  PairSelector(const PairSelector&) = delete;
  PairSelector& operator=(const PairSelector&) = delete;
  virtual ~PairSelector() = default;

  virtual const char* name() const noexcept = 0;
  virtual void reset(const PairTable& table) = 0;
  virtual void on_update(const PairTable& table, std::uint32_t id) = 0;
  // Returns the id of the best live pair, or kNoIndex if there is none.
  virtual std::uint32_t select(const PairTable& table) = 0;

  const SelectorStats& stats() const noexcept { return stats_; }

 protected:
  SelectorStats stats_;
};

class ScanSelector final : public PairSelector {
 public:
  const char* name() const noexcept override { return "scan"; }
  void reset(const PairTable& table) override;
  void on_update(const PairTable& table, std::uint32_t id) override;
  std::uint32_t select(const PairTable& table) override;
};

class LazyHeapSelector final : public PairSelector {
 public:
  const char* name() const noexcept override { return "lazy"; }
  void reset(const PairTable& table) override;
  void on_update(const PairTable& table, std::uint32_t id) override;
  std::uint32_t select(const PairTable& table) override;

 private:
  struct Entry {
    PairPriority prio;
    std::uint32_t id;
  };
  struct EntryBefore {
    bool operator()(const Entry& a, const Entry& b) const noexcept {
      return HigherPriority{}(a.prio, b.prio);
    }
  };
  void rebuild(const PairTable& table);
  MinHeap<Entry, EntryBefore> heap_;
};

class IndexedHeapSelector final : public PairSelector {
 public:
  const char* name() const noexcept override { return "indexed"; }
  void reset(const PairTable& table) override;
  void on_update(const PairTable& table, std::uint32_t id) override;
  std::uint32_t select(const PairTable& table) override;

 private:
  void sync_stats();
  IndexedHeap<PairPriority, HigherPriority> heap_;
};

// "scan" | "lazy" | "indexed"; throws InputError otherwise.
std::unique_ptr<PairSelector> make_selector(std::string_view name);

}  // namespace bpe
