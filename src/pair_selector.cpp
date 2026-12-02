#include "bpe/pair_selector.hpp"

#include <string>
#include <vector>

namespace bpe {

// ---------------------------------------------------------------- Scan ----

void ScanSelector::reset(const PairTable&) { stats_ = SelectorStats{}; }

void ScanSelector::on_update(const PairTable&, std::uint32_t) { ++stats_.updates; }

std::uint32_t ScanSelector::select(const PairTable& table) {
  const HigherPriority before;
  std::uint32_t best = kNoIndex;
  PairPriority best_prio;
  const std::uint32_t limit = table.id_limit();
  stats_.scanned += limit;
  for (std::uint32_t id = 0; id < limit; ++id) {
    if (table.count(id) <= 0) continue;
    const PairPriority p = table.priority(id);
    if (best == kNoIndex || before(p, best_prio)) {
      best = id;
      best_prio = p;
    }
  }
  return best;
}

// ----------------------------------------------------------- Lazy heap ----

void LazyHeapSelector::reset(const PairTable& table) {
  stats_ = SelectorStats{};
  rebuild(table);
  stats_.rebuilds = 0;
}

void LazyHeapSelector::rebuild(const PairTable& table) {
  std::vector<Entry> entries;
  entries.reserve(table.live_pairs());
  for (std::uint32_t id = 0; id < table.id_limit(); ++id) {
    if (table.count(id) > 0) entries.push_back(Entry{table.priority(id), id});
  }
  heap_.assign(std::move(entries));
  ++stats_.rebuilds;
  if (heap_.size() > stats_.peak_size) stats_.peak_size = heap_.size();
}

void LazyHeapSelector::on_update(const PairTable& table, std::uint32_t id) {
  ++stats_.updates;
  if (table.count(id) <= 0) return;  // old entries become stale on their own
  heap_.push(Entry{table.priority(id), id});
  ++stats_.pushes;
  if (heap_.size() > stats_.peak_size) stats_.peak_size = heap_.size();
}

std::uint32_t LazyHeapSelector::select(const PairTable& table) {
  // Compact when stale entries dominate, so the heap stays O(live pairs).
  if (heap_.size() > 4 * table.live_pairs() + 4096) rebuild(table);
  while (!heap_.empty()) {
    const Entry& e = heap_.top();
    // An entry is current iff its id still denotes the same pair with the
    // same count. Recycled ids fail the left/right check.
    if (e.prio.count > 0 && table.count(e.id) == e.prio.count &&
        table.left(e.id) == e.prio.left && table.right(e.id) == e.prio.right) {
      return e.id;
    }
    heap_.pop();
    ++stats_.pops;
    ++stats_.stale_pops;
  }
  return kNoIndex;
}

// -------------------------------------------------------- Indexed heap ----

void IndexedHeapSelector::reset(const PairTable& table) {
  heap_ = IndexedHeap<PairPriority, HigherPriority>{};
  for (std::uint32_t id = 0; id < table.id_limit(); ++id) {
    if (table.count(id) > 0) heap_.push_or_update(id, table.priority(id));
  }
  stats_ = SelectorStats{};
  sync_stats();
}

void IndexedHeapSelector::on_update(const PairTable& table, std::uint32_t id) {
  ++stats_.updates;
  if (table.count(id) > 0) {
    heap_.push_or_update(id, table.priority(id));
  } else if (heap_.contains(id)) {
    heap_.erase(id);
  }
  sync_stats();
}

std::uint32_t IndexedHeapSelector::select(const PairTable&) {
  return heap_.empty() ? kNoIndex : heap_.top_id();
}

void IndexedHeapSelector::sync_stats() {
  stats_.pushes = heap_.inserts();
  stats_.pops = heap_.erases();
  stats_.sifts = heap_.updates();
  stats_.peak_size = heap_.peak_size();
}

// ------------------------------------------------------------- Factory ----

std::unique_ptr<PairSelector> make_selector(std::string_view name) {
  if (name == "scan") return std::make_unique<ScanSelector>();
  if (name == "lazy") return std::make_unique<LazyHeapSelector>();
  if (name == "indexed") return std::make_unique<IndexedHeapSelector>();
  throw InputError("unknown selector '" + std::string(name) + "' (expected scan|lazy|indexed)");
}

}  // namespace bpe
