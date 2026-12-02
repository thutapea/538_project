// Baseline trainer: full recount of all adjacent pairs before every merge.
#include <utility>

#include "bpe/flat_hash_map.hpp"
#include "bpe/trainer.hpp"
#include "bpe/util.hpp"

namespace bpe {

TrainResult RescanTrainer::train(const Corpus& corpus, const TrainConfig& config) {
  Timer timer;
  TrainStats stats;
  const std::string& data = corpus.data();

  std::vector<TokenId> tokens(data.size());
  for (std::size_t i = 0; i < data.size(); ++i) tokens[i] = static_cast<unsigned char>(data[i]);
  // ends[c] = one past the last token of chunk c (in the current token array).
  const std::vector<std::size_t>& starts = corpus.chunk_starts();
  std::vector<std::size_t> ends(starts.begin() + 1, starts.end());
  FlatHashMap<PairKey, std::int64_t> counts(1u << 16);
  stats.initial_tokens = tokens.size();
  stats.init_ms = timer.elapsed_ms();

  timer.reset();
  const std::int64_t min_freq = config.min_frequency < 1 ? 1 : config.min_frequency;
  const std::size_t target =
      config.vocab_size > kByteVocabSize ? config.vocab_size - kByteVocabSize : 0;
  std::vector<Merge> merges;
  std::vector<std::int64_t> merge_counts;
  const HigherPriority before;

  while (merges.size() < target) {
    // 1. Recount every adjacent pair inside every chunk.
    counts.clear();
    std::size_t begin = 0;
    for (std::size_t end : ends) {
      for (std::size_t i = begin; i + 1 < end; ++i) {
        ++counts[make_pair_key(tokens[i], tokens[i + 1])];
      }
      begin = end;
    }
    stats.count_updates += tokens.size();

    // 2. Pick the highest-priority pair by scanning the table.
    bool found = false;
    PairPriority best;
    counts.for_each([&](PairKey key, std::int64_t c) {
      const PairPriority p{c, pair_left(key), pair_right(key)};
      if (!found || before(p, best)) {
        best = p;
        found = true;
      }
    });
    stats.selector.scanned += counts.size();
    if (!found || best.count < min_freq) break;

    // 3. Rewrite every chunk greedily left to right, compacting in place.
    const TokenId new_token = static_cast<TokenId>(kByteVocabSize + merges.size());
    std::size_t write = 0;
    begin = 0;
    for (std::size_t& end : ends) {
      std::size_t i = begin;
      const std::size_t old_end = end;
      while (i < old_end) {
        if (i + 1 < old_end && tokens[i] == best.left && tokens[i + 1] == best.right) {
          tokens[write++] = new_token;
          i += 2;
        } else {
          tokens[write++] = tokens[i++];
        }
      }
      begin = old_end;
      end = write;
    }
    tokens.resize(write);
    merges.push_back(Merge{best.left, best.right});
    merge_counts.push_back(best.count);
    if (counts.size() > stats.peak_live_pairs) stats.peak_live_pairs = counts.size();

    if (config.time_limit_seconds > 0 && timer.elapsed_s() > config.time_limit_seconds) {
      stats.time_limit_hit = merges.size() < target;
      break;
    }
  }

  stats.merge_ms = timer.elapsed_ms();
  stats.merges = merges.size();
  stats.final_tokens = tokens.size();
  return TrainResult{Model(std::move(merges), corpus.chunk_len()), std::move(merge_counts),
                     stats};
}

}  // namespace bpe
