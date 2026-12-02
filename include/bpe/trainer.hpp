// Trainer: learns an ordered merge list from a Corpus.
//
// Semantics shared by all trainers (the correctness contract):
//   * pairs are counted over adjacent symbols inside each chunk, overlapping
//     occurrences included ("aaa" contains (a,a) twice);
//   * the pair with the highest HigherPriority is merged next;
//   * a merge rewrites each chunk greedily left to right ("aaa" -> [X, a]);
//   * training stops at vocab_size, or when the best count < min_frequency.
//
// RescanTrainer      recounts every pair after every merge.
//                    Time O(M * N), space O(N + P).
// IncrementalTrainer keeps counts, occurrence lists and a linked symbol list;
//                    a merge touches only the occurrences of the merged pair.
//                    Time O(N + sum_k occ_k log occ_k + U * c_select), space O(N + P).
// (N = corpus bytes, M = merges, P = distinct pairs, U = count updates.)
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "bpe/corpus.hpp"
#include "bpe/model.hpp"
#include "bpe/pair_selector.hpp"
#include "bpe/pair_table.hpp"

namespace bpe {

struct TrainConfig {
  std::size_t vocab_size = 1000;
  std::int64_t min_frequency = 2;
  bool audit = false;               // verify all pair counts after every merge (slow)
  double time_limit_seconds = 0.0;  // stop early after this long (0 = unlimited)
};

struct TrainStats {
  double init_ms = 0.0;   // building the initial sequence / counts
  double merge_ms = 0.0;  // the merge loop (selection + updates)
  std::size_t merges = 0;
  std::uint64_t initial_tokens = 0;
  std::uint64_t final_tokens = 0;
  std::uint64_t peak_live_pairs = 0;
  std::uint64_t count_updates = 0;  // pair-count increments/decrements
  bool time_limit_hit = false;
  SelectorStats selector;
};

struct TrainResult {
  Model model;
  std::vector<std::int64_t> merge_counts;  // count of each merged pair when chosen
  TrainStats stats;
};

class Trainer {
 public:
  Trainer() = default;
  Trainer(const Trainer&) = delete;
  Trainer& operator=(const Trainer&) = delete;
  virtual ~Trainer() = default;

  virtual std::string name() const = 0;
  virtual TrainResult train(const Corpus& corpus, const TrainConfig& config) = 0;
};

class RescanTrainer final : public Trainer {
 public:
  std::string name() const override { return "rescan"; }
  TrainResult train(const Corpus& corpus, const TrainConfig& config) override;
};

class IncrementalTrainer final : public Trainer {
 public:
  explicit IncrementalTrainer(std::unique_ptr<PairSelector> selector);
  std::string name() const override;
  TrainResult train(const Corpus& corpus, const TrainConfig& config) override;

 private:
  void build(const Corpus& corpus);
  std::uint64_t apply_merge(std::uint32_t pair_id, TokenId new_token);
  void decrement(TokenId left, TokenId right);
  void increment(TokenId left, TokenId right, std::uint32_t position);
  void touch(std::uint32_t id);
  void flush_touched();
  void audit() const;  // throws std::logic_error on any inconsistency

  std::unique_ptr<PairSelector> selector_;
  PairTable table_;
  std::vector<TokenId> sym_;         // symbol at position, kInvalidToken if absorbed
  std::vector<std::uint32_t> prev_;  // linked symbol list inside each chunk
  std::vector<std::uint32_t> next_;
  std::vector<std::uint32_t> heads_;  // first position of each chunk
  std::vector<std::uint32_t> touched_;
  std::vector<std::uint8_t> touched_flag_;
  std::uint64_t count_updates_ = 0;
};

// trainer: "rescan" | "incremental"; selector used only for incremental.
std::unique_ptr<Trainer> make_trainer(std::string_view trainer, std::string_view selector);

}  // namespace bpe
