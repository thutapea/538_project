// Encoder correctness: hand examples, naive == heap on random inputs,
// byte-exact round trips, and token file formats.
#include <random>
#include <string>
#include <vector>

#include "bpe/encoder.hpp"
#include "bpe/token_io.hpp"
#include "bpe/trainer.hpp"
#include "test_framework.hpp"
#include "test_util.hpp"

using namespace bpe;

namespace {

Model train_model(const std::string& text, std::uint32_t chunk_len, std::size_t vocab,
                  std::int64_t min_freq = 2) {
  TrainConfig cfg;
  cfg.vocab_size = vocab;
  cfg.min_frequency = min_freq;
  return IncrementalTrainer(make_selector("indexed")).train(Corpus(text, chunk_len), cfg).model;
}

std::vector<TokenId> encode_with(const char* name, const Model& model, const std::string& text) {
  return make_encoder(name, model)->encode(text);
}

}  // namespace

TEST(encoder_hand_example_abab) {
  const Model model({{97, 98}}, 0);
  for (const char* e : {"naive", "heap"}) {
    const std::vector<TokenId> ids = encode_with(e, model, "abab");
    CHECK(ids == (std::vector<TokenId>{256, 256}));
    CHECK_EQ(model.decode(ids), std::string("abab"));
  }
}

TEST(encoder_hand_example_aaabdaaabac) {
  const Model model({{97, 97}, {97, 98}, {256, 257}}, 0);
  for (const char* e : {"naive", "heap"}) {
    CHECK(encode_with(e, model, "aaabdaaabac") == (std::vector<TokenId>{258, 'd', 258, 'a', 'c'}));
  }
}

TEST(encoder_overlapping_runs_are_greedy_left_to_right) {
  const Model model({{97, 97}}, 0);
  for (const char* e : {"naive", "heap"}) {
    CHECK(encode_with(e, model, "aaa") == (std::vector<TokenId>{256, 'a'}));
    CHECK(encode_with(e, model, "aaaa") == (std::vector<TokenId>{256, 256}));
  }
  // Merge order matters: (a,a) before (a,b) means "aab" -> [aa, b].
  const Model ordered({{97, 97}, {97, 98}}, 0);
  for (const char* e : {"naive", "heap"}) {
    CHECK(encode_with(e, ordered, "aab") == (std::vector<TokenId>{256, 'b'}));
  }
}

TEST(encoder_empty_input_and_empty_model) {
  const Model empty;
  for (const char* e : {"naive", "heap"}) {
    CHECK(encode_with(e, empty, "").empty());
    CHECK(encode_with(e, empty, "xyz") == (std::vector<TokenId>{'x', 'y', 'z'}));
  }
  CHECK(empty.decode({}).empty());
}

TEST(encoder_reproduces_training_segmentation) {
  // Encoding the training text must yield exactly the trainer's final count.
  std::mt19937 rng(17);
  for (int iter = 0; iter < 20; ++iter) {
    const std::string text = testutil::random_text(rng, 2000, 1 + static_cast<int>(rng() % 6), true);
    const std::uint32_t chunk_len = iter % 2 ? 0 : 32;
    TrainConfig cfg;
    cfg.vocab_size = 400;
    const TrainResult r =
        IncrementalTrainer(make_selector("lazy")).train(Corpus(text, chunk_len), cfg);
    for (const char* e : {"naive", "heap"}) {
      const std::vector<TokenId> ids = encode_with(e, r.model, text);
      CHECK_EQ(ids.size(), r.stats.final_tokens);
      CHECK_EQ(r.model.decode(ids), text);
    }
  }
}

TEST(encoder_naive_equals_heap_on_random_inputs) {
  std::mt19937 rng(2024);
  for (int iter = 0; iter < 30; ++iter) {
    const int alphabet = 1 + static_cast<int>(rng() % 8);
    const std::string train = testutil::random_text(rng, 3000, alphabet, rng() % 2 == 0);
    const std::uint32_t chunk_len = static_cast<std::uint32_t>(rng() % 3 == 0 ? 0 : 1 + rng() % 100);
    const Model model = train_model(train, chunk_len, 256 + rng() % 300, 1);
    const std::string held_out = testutil::random_text(rng, 2000, alphabet + 1, true);
    const auto a = encode_with("naive", model, held_out);
    const auto b = encode_with("heap", model, held_out);
    CHECK(a == b);
    CHECK_EQ(model.decode(a), held_out);
  }
}

TEST(encoder_round_trip_all_byte_values) {
  std::mt19937 rng(8);
  std::string train = testutil::random_bytes(rng, 5000);
  train += train;
  const Model model = train_model(train, 0, 600);
  for (int iter = 0; iter < 10; ++iter) {
    std::string text = testutil::random_bytes(rng, 1 + rng() % 4000);
    text.push_back('\0');
    text.push_back(static_cast<char>(0xFF));
    for (const char* e : {"naive", "heap"}) {
      CHECK_EQ(model.decode(encode_with(e, model, text)), text);
    }
  }
}

TEST(encoder_repeated_bytes_long_chunk) {
  const std::string text(5000, 'q');
  const Model model = train_model(text, 0, 270, 1);
  for (const char* e : {"naive", "heap"}) {
    const auto ids = encode_with(e, model, text);
    CHECK_EQ(model.decode(ids), text);
  }
  CHECK(encode_with("naive", model, text) == encode_with("heap", model, text));
}

TEST(encoder_chunk_len_override) {
  const Model model({{97, 98}}, 0);
  auto enc = make_encoder("heap", model);
  std::vector<TokenId> out;
  enc->encode("abab", 1, out);  // 1-byte chunks: nothing can merge
  CHECK(out == (std::vector<TokenId>{'a', 'b', 'a', 'b'}));
  CHECK_EQ(enc->stats().chunks, 4u);
}

TEST(decode_rejects_unknown_token_ids) {
  const Model model({{97, 98}}, 0);
  CHECK_THROWS(model.decode({257}), InputError);
  CHECK_THROWS(model.decode({0xFFFFFFFFu}), InputError);
  CHECK_EQ(model.decode({256, 255}), std::string("ab\xFF"));
}

TEST(token_io_round_trips_and_validation) {
  const std::vector<TokenId> ids = {0, 1, 256, 65535, 4294967295u};
  CHECK(tokens_from_text(tokens_to_text(ids)) == ids);
  CHECK(tokens_from_bin(tokens_to_bin(ids)) == ids);
  CHECK_EQ(tokens_to_text({256, 256}), std::string("256 256\n"));
  CHECK(tokens_from_text("").empty());
  CHECK(tokens_from_text(" 1\n\t2\r\n") == (std::vector<TokenId>{1, 2}));
  CHECK_THROWS(tokens_from_text("1 x 2"), InputError);
  CHECK_THROWS(tokens_from_text("-1"), InputError);
  CHECK_THROWS(tokens_from_text("12abc"), InputError);
  CHECK_THROWS(tokens_from_text("99999999999"), InputError);
  CHECK_THROWS(tokens_from_bin("abc"), InputError);
}

TEST(encoder_factory_rejects_unknown_name) {
  CHECK_THROWS(make_encoder("bogus", Model{}), InputError);
}
