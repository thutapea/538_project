// Trainer correctness: hand-computed examples, the per-merge audit, and exact
// agreement of all trainer/selector designs with an independent reference.
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "bpe/trainer.hpp"
#include "test_framework.hpp"
#include "test_util.hpp"

using namespace bpe;

namespace {

const char* const kDesigns[][2] = {
    {"rescan", ""}, {"incremental", "scan"}, {"incremental", "lazy"}, {"incremental", "indexed"}};

TrainResult run(const char* trainer, const char* selector, const std::string& text,
                std::uint32_t chunk_len, std::size_t vocab, std::int64_t min_freq = 2,
                bool audit = false) {
  TrainConfig cfg;
  cfg.vocab_size = vocab;
  cfg.min_frequency = min_freq;
  cfg.audit = audit && std::string(trainer) == "incremental";
  return make_trainer(trainer, selector)->train(Corpus(text, chunk_len), cfg);
}

void check_against_reference(const std::string& text, std::uint32_t chunk_len, std::size_t vocab,
                             std::int64_t min_freq, bool audit) {
  const testutil::ReferenceResult ref = testutil::reference_train(text, chunk_len, vocab, min_freq);
  for (const auto& d : kDesigns) {
    const TrainResult r = run(d[0], d[1], text, chunk_len, vocab, min_freq, audit);
    CHECK_EQ(r.model.merges().size(), ref.merges.size());
    for (std::size_t i = 0; i < ref.merges.size(); ++i) {
      if (r.model.merges()[i] != ref.merges[i] || r.merge_counts[i] != ref.counts[i]) {
        throw testing::Failure(std::string(d[0]) + "-" + d[1] + " diverges from reference at merge " +
                               std::to_string(i));
      }
    }
    CHECK_EQ(r.stats.final_tokens, ref.final_tokens);
    CHECK_EQ(r.model.chunk_len(), chunk_len);
  }
}

}  // namespace

TEST(trainer_hand_example_abab) {
  for (const auto& d : kDesigns) {
    const TrainResult r = run(d[0], d[1], "abab", 0, 257);
    CHECK_EQ(r.model.merges().size(), 1u);
    CHECK(r.model.merges()[0] == (Merge{97, 98}));  // token 256 = "ab"
    CHECK_EQ(r.merge_counts[0], 2);
    CHECK_EQ(r.stats.final_tokens, 2u);
  }
}

TEST(trainer_hand_example_aaabdaaabac) {
  // Worked by hand (see README): counts aa=4 -> 256=(a,a); then (256,a)=2 and
  // (a,b)=2 tie, smaller left id wins -> 257=(a,b); then 258=(256,257) with
  // count 2; every remaining pair occurs once -> stop (min_freq 2).
  for (const auto& d : kDesigns) {
    const TrainResult r = run(d[0], d[1], "aaabdaaabac", 0, 1000, 2, true);
    const std::vector<Merge> expected = {{97, 97}, {97, 98}, {256, 257}};
    CHECK(r.model.merges() == expected);
    CHECK(r.merge_counts == (std::vector<std::int64_t>{4, 2, 2}));
    CHECK_EQ(r.stats.final_tokens, 5u);  // [258, 'd', 258, 'a', 'c']
  }
}

TEST(trainer_overlapping_runs) {
  // "aaaaa": (a,a) count 4 -> [X, X, a]; then (X,X)=1 and (X,a)=1 < min_freq.
  for (const auto& d : kDesigns) {
    const TrainResult r = run(d[0], d[1], "aaaaa", 0, 1000, 2, true);
    CHECK_EQ(r.model.merges().size(), 1u);
    CHECK_EQ(r.merge_counts[0], 4);
    CHECK_EQ(r.stats.final_tokens, 3u);
  }
  check_against_reference(std::string(1000, 'a'), 0, 300, 1, true);
  check_against_reference(std::string(37, 'z'), 0, 300, 1, true);
}

TEST(trainer_empty_and_tiny_corpora) {
  for (const auto& d : kDesigns) {
    CHECK_EQ(run(d[0], d[1], "", 0, 1000).model.merges().size(), 0u);
    CHECK_EQ(run(d[0], d[1], "x", 0, 1000).model.merges().size(), 0u);
    CHECK_EQ(run(d[0], d[1], "xy", 0, 1000, 1).model.merges().size(), 1u);
    CHECK_EQ(run(d[0], d[1], "abab", 0, 256).model.merges().size(), 0u);  // vocab == bytes
  }
}

TEST(trainer_chunk_boundaries_block_merges) {
  // chunk_len 1: no adjacent pairs at all. "ab\nab\n" splits into "ab\n" and
  // "ab\n": (b,\n) exists but (\n,a) never does, since '\n' ends a chunk.
  for (const auto& d : kDesigns) {
    CHECK_EQ(run(d[0], d[1], "abababab", 1, 1000, 1).model.merges().size(), 0u);
    const TrainResult r = run(d[0], d[1], "ab\nab\n", 0, 1000, 1);
    CHECK(r.model.merges()[0] == (Merge{97, 98}));
    for (const Merge& m : r.model.merges()) CHECK(m.left != '\n');
  }
}

TEST(trainer_all_byte_values) {
  std::mt19937 rng(3);
  std::string text = testutil::random_bytes(rng, 3000);
  text += text;  // guarantee repeated pairs
  check_against_reference(text, 0, 400, 2, true);
  check_against_reference(text, 64, 400, 2, true);
}

TEST(trainer_random_corpora_match_reference_with_audit) {
  std::mt19937 rng(12345);
  const std::uint32_t chunk_lens[] = {0, 2, 3, 7, 64};
  for (int iter = 0; iter < 60; ++iter) {
    const int alphabet = 1 + static_cast<int>(rng() % 5);
    const std::string text = testutil::random_text(rng, 50 + rng() % 700, alphabet, rng() % 2 == 0);
    const std::uint32_t chunk_len = chunk_lens[rng() % 5];
    const std::size_t vocab = 256 + rng() % 120;
    const std::int64_t min_freq = 1 + static_cast<std::int64_t>(rng() % 3);
    check_against_reference(text, chunk_len, vocab, min_freq, true);
  }
}

TEST(trainer_larger_random_corpus_designs_agree) {
  // Bigger input without the O(N) audit; all four designs and the reference
  // must still produce identical merges.
  std::mt19937 rng(99);
  std::string text;
  for (int i = 0; i < 400; ++i) text += testutil::random_text(rng, 40, 6, true) + "the cat sat ";
  check_against_reference(text, 0, 700, 2, false);
  check_against_reference(text, 16, 700, 2, false);
}

TEST(trainer_time_limit_stops_early) {
  std::mt19937 rng(5);
  const std::string text = testutil::random_text(rng, 200000, 26, true);
  TrainConfig cfg;
  cfg.vocab_size = 100000;
  cfg.min_frequency = 1;
  cfg.time_limit_seconds = 1e-9;
  const TrainResult r = RescanTrainer().train(Corpus(text, 0), cfg);
  CHECK(r.stats.time_limit_hit);
  CHECK_EQ(r.model.merges().size(), 1u);
}

TEST(trainer_factory_rejects_unknown_names) {
  CHECK_THROWS(make_trainer("bogus", "lazy"), InputError);
  CHECK_THROWS(make_trainer("incremental", "bogus"), InputError);
}
