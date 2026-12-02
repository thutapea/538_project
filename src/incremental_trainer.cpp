// Incremental trainer: pair counts, occurrence lists and a linked symbol list
// are updated locally around each merged occurrence; a PairSelector picks the
// next pair.
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "bpe/trainer.hpp"
#include "bpe/util.hpp"

namespace bpe {

IncrementalTrainer::IncrementalTrainer(std::unique_ptr<PairSelector> selector)
    : selector_(std::move(selector)) {
  if (!selector_) throw std::invalid_argument("IncrementalTrainer requires a selector");
}

std::string IncrementalTrainer::name() const {
  return std::string("incremental-") + selector_->name();
}

void IncrementalTrainer::build(const Corpus& corpus) {
  const std::string& data = corpus.data();
  if (data.size() >= kNoIndex) throw InputError("corpus too large (must be < 4 GiB)");
  const std::size_t n = data.size();
  table_ = PairTable{};
  sym_.assign(n, kInvalidToken);
  prev_.assign(n, kNoIndex);
  next_.assign(n, kNoIndex);
  heads_.clear();
  touched_.clear();
  touched_flag_.clear();
  count_updates_ = 0;

  const std::vector<std::size_t>& starts = corpus.chunk_starts();
  for (std::size_t c = 0; c + 1 < starts.size(); ++c) {
    const auto begin = static_cast<std::uint32_t>(starts[c]);
    const auto end = static_cast<std::uint32_t>(starts[c + 1]);
    heads_.push_back(begin);
    for (std::uint32_t i = begin; i < end; ++i) {
      sym_[i] = static_cast<unsigned char>(data[i]);
      if (i > begin) prev_[i] = i - 1;
      if (i + 1 < end) next_[i] = i + 1;
    }
    for (std::uint32_t i = begin; i + 1 < end; ++i) {
      const std::uint32_t id = table_.get_or_create(sym_[i], sym_[i + 1]);
      table_.add(id, 1);
      table_.positions(id).push_back(i);
    }
  }
  touched_flag_.assign(table_.id_limit(), 0);
}

void IncrementalTrainer::touch(std::uint32_t id) {
  if (id >= touched_flag_.size()) touched_flag_.resize(std::max<std::size_t>(id + 1, touched_flag_.size() * 2), 0);
  if (!touched_flag_[id]) {
    touched_flag_[id] = 1;
    touched_.push_back(id);
  }
}

void IncrementalTrainer::decrement(TokenId left, TokenId right) {
  const std::uint32_t id = table_.find(left, right);
  if (id == kNoIndex || table_.count(id) <= 0) {
    throw std::logic_error("pair count underflow for (" + std::to_string(left) + "," +
                           std::to_string(right) + ")");
  }
  table_.add(id, -1);
  ++count_updates_;
  touch(id);
}

void IncrementalTrainer::increment(TokenId left, TokenId right, std::uint32_t position) {
  const std::uint32_t id = table_.get_or_create(left, right);
  table_.add(id, 1);
  table_.positions(id).push_back(position);
  ++count_updates_;
  touch(id);
}

// Merges every current occurrence of pair `pair_id` left to right. Positions
// are processed in increasing order so overlapping runs ("aaaa") behave
// exactly like the greedy rescan; stale positions are skipped by checking the
// live symbols. Returns the number of occurrences merged.
std::uint64_t IncrementalTrainer::apply_merge(std::uint32_t pair_id, TokenId new_token) {
  const TokenId a = table_.left(pair_id);
  const TokenId b = table_.right(pair_id);
  std::vector<std::uint32_t> occurrences = std::move(table_.positions(pair_id));
  table_.positions(pair_id) = {};
  std::sort(occurrences.begin(), occurrences.end());

  std::uint64_t merged = 0;
  for (const std::uint32_t p : occurrences) {
    if (sym_[p] != a) continue;
    const std::uint32_t q = next_[p];
    if (q == kNoIndex || sym_[q] != b) continue;
    const std::uint32_t l = prev_[p];
    const std::uint32_t r = next_[q];

    // Remove the three pairs destroyed by this merge ...
    if (l != kNoIndex) decrement(sym_[l], a);
    if (r != kNoIndex) decrement(b, sym_[r]);
    decrement(a, b);
    // ... splice q out of the list and relabel p ...
    sym_[p] = new_token;
    sym_[q] = kInvalidToken;
    next_[p] = r;
    if (r != kNoIndex) prev_[r] = p;
    // ... and add the (at most two) pairs that now exist.
    if (l != kNoIndex) increment(sym_[l], new_token, l);
    if (r != kNoIndex) increment(new_token, sym_[r], p);
    ++merged;
  }
  return merged;
}

void IncrementalTrainer::flush_touched() {
  for (const std::uint32_t id : touched_) {
    touched_flag_[id] = 0;
    if (table_.count(id) < 0) throw std::logic_error("negative pair count");
    selector_->on_update(table_, id);  // before release: selector may drop the id
    if (table_.count(id) == 0) table_.release(id);
  }
  touched_.clear();
}

TrainResult IncrementalTrainer::train(const Corpus& corpus, const TrainConfig& config) {
  Timer timer;
  TrainStats stats;
  build(corpus);
  selector_->reset(table_);
  stats.initial_tokens = corpus.size();
  stats.init_ms = timer.elapsed_ms();
  if (config.audit) audit();

  timer.reset();
  const std::int64_t min_freq = config.min_frequency < 1 ? 1 : config.min_frequency;
  const std::size_t target =
      config.vocab_size > kByteVocabSize ? config.vocab_size - kByteVocabSize : 0;
  std::vector<Merge> merges;
  std::vector<std::int64_t> merge_counts;
  std::uint64_t tokens = corpus.size();
  stats.peak_live_pairs = table_.live_pairs();

  while (merges.size() < target) {
    const std::uint32_t best = selector_->select(table_);
    if (best == kNoIndex) break;
    const std::int64_t count = table_.count(best);
    if (count < min_freq) break;

    const TokenId new_token = static_cast<TokenId>(kByteVocabSize + merges.size());
    merges.push_back(Merge{table_.left(best), table_.right(best)});
    merge_counts.push_back(count);
    const std::uint64_t merged = apply_merge(best, new_token);
    if (table_.count(best) != 0 || static_cast<std::int64_t>(merged) > count) {
      throw std::logic_error("merged pair count did not reach zero");
    }
    tokens -= merged;
    flush_touched();
    stats.peak_live_pairs = std::max<std::uint64_t>(stats.peak_live_pairs, table_.live_pairs());
    if (config.audit) audit();

    if (config.time_limit_seconds > 0 && timer.elapsed_s() > config.time_limit_seconds) {
      stats.time_limit_hit = merges.size() < target;
      break;
    }
  }

  stats.merge_ms = timer.elapsed_ms();
  stats.merges = merges.size();
  stats.final_tokens = tokens;
  stats.count_updates = count_updates_;
  stats.selector = selector_->stats();
  return TrainResult{Model(std::move(merges), corpus.chunk_len()), std::move(merge_counts),
                     stats};
}

// Recomputes all pair counts from the linked lists with std::map (an
// independent structure) and compares them with the table. Also checks the
// list links and the hash-map invariants.
void IncrementalTrainer::audit() const {
  std::map<PairKey, std::int64_t> expected;
  for (const std::uint32_t head : heads_) {
    if (prev_[head] != kNoIndex) throw std::logic_error("audit: chunk head has a predecessor");
    for (std::uint32_t p = head; p != kNoIndex; p = next_[p]) {
      if (sym_[p] == kInvalidToken) throw std::logic_error("audit: dead symbol reachable");
      const std::uint32_t q = next_[p];
      if (q == kNoIndex) break;
      if (q <= p || prev_[q] != p) throw std::logic_error("audit: broken symbol links");
      ++expected[make_pair_key(sym_[p], sym_[q])];
    }
  }
  std::size_t live = 0;
  for (std::uint32_t id = 0; id < table_.id_limit(); ++id) {
    if (!table_.is_live(id)) {
      if (table_.count(id) != 0) throw std::logic_error("audit: released id has a count");
      continue;
    }
    ++live;
    const auto it = expected.find(make_pair_key(table_.left(id), table_.right(id)));
    if (it == expected.end() || it->second != table_.count(id)) {
      throw std::logic_error("audit: count mismatch for pair (" + std::to_string(table_.left(id)) +
                             "," + std::to_string(table_.right(id)) + ")");
    }
  }
  if (live != expected.size() || live != table_.live_pairs()) {
    throw std::logic_error("audit: live pair set mismatch");
  }
  if (!table_.index().check_invariants()) throw std::logic_error("audit: hash map invariant");
}

std::unique_ptr<Trainer> make_trainer(std::string_view trainer, std::string_view selector) {
  if (trainer == "rescan") return std::make_unique<RescanTrainer>();
  if (trainer == "incremental") return std::make_unique<IncrementalTrainer>(make_selector(selector));
  throw InputError("unknown trainer '" + std::string(trainer) + "' (expected rescan|incremental)");
}

}  // namespace bpe
