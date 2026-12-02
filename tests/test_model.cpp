// Model file tests: round trip and rejection of every kind of corruption.
#include <string>
#include <vector>

#include "bpe/model.hpp"
#include "bpe/util.hpp"
#include "test_framework.hpp"

using namespace bpe;

namespace {

Model sample_model() { return Model({{97, 98}, {256, 99}, {257, 257}}, 4096); }

// Re-seal a modified body with a correct CRC so structural checks are reached.
std::string reseal(std::string bytes) {
  bytes.resize(bytes.size() - 4);
  const std::uint32_t crc = crc32(bytes.data(), bytes.size());
  for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<char>((crc >> (8 * i)) & 0xFFu));
  return bytes;
}

}  // namespace

TEST(model_vocab_and_token_bytes) {
  const Model m = sample_model();
  CHECK_EQ(m.vocab_size(), 259u);
  CHECK_EQ(m.token_bytes(256), std::string("ab"));
  CHECK_EQ(m.token_bytes(257), std::string("abc"));
  CHECK_EQ(m.token_bytes(258), std::string("abcabc"));
  CHECK_EQ(m.token_bytes('z'), std::string("z"));
}

TEST(model_file_round_trip) {
  const Model m = sample_model();
  const Model back = ModelFile::deserialize(ModelFile::serialize(m));
  CHECK(back.merges() == m.merges());
  CHECK_EQ(back.chunk_len(), 4096u);
  CHECK_EQ(back.fingerprint(), m.fingerprint());
  const Model empty = ModelFile::deserialize(ModelFile::serialize(Model{}));
  CHECK_EQ(empty.vocab_size(), 256u);
}

TEST(model_file_detects_every_single_byte_flip) {
  const std::string good = ModelFile::serialize(sample_model());
  for (std::size_t i = 0; i < good.size(); ++i) {
    std::string bad = good;
    bad[i] = static_cast<char>(bad[i] ^ 0x01);
    CHECK_THROWS(ModelFile::deserialize(bad), ModelError);
  }
}

TEST(model_file_rejects_truncation_and_trailing_bytes) {
  const std::string good = ModelFile::serialize(sample_model());
  for (std::size_t n = 0; n < good.size(); ++n) {
    CHECK_THROWS(ModelFile::deserialize(good.substr(0, n)), ModelError);
  }
  CHECK_THROWS(ModelFile::deserialize(good + "x"), ModelError);
}

TEST(model_file_rejects_bad_header_fields) {
  std::string bad_magic = ModelFile::serialize(sample_model());
  bad_magic[0] = 'X';
  CHECK_THROWS(ModelFile::deserialize(reseal(bad_magic)), ModelError);

  std::string bad_version = ModelFile::serialize(sample_model());
  bad_version[4] = 2;
  CHECK_THROWS(ModelFile::deserialize(reseal(bad_version)), ModelError);

  std::string huge_count = ModelFile::serialize(sample_model());
  for (int i = 12; i < 16; ++i) huge_count[static_cast<std::size_t>(i)] = '\xFF';
  CHECK_THROWS(ModelFile::deserialize(reseal(huge_count)), ModelError);
}

TEST(model_rejects_invalid_merge_structure) {
  CHECK_THROWS(Model({{256, 97}}, 0), ModelError);        // refers to itself
  CHECK_THROWS(Model({{97, 98}, {97, 300}}, 0), ModelError);  // refers to the future
  CHECK_THROWS(Model({{97, 98}, {97, 98}}, 0), ModelError);   // duplicate pair
  // Same checks must fire when loading a correctly checksummed file.
  std::string forward_ref = ModelFile::serialize(Model({{97, 98}}, 0));
  forward_ref[16] = '\x00';
  forward_ref[17] = '\x01';  // left = 256, i.e. the token being defined
  CHECK_THROWS(ModelFile::deserialize(reseal(forward_ref)), ModelError);
}

TEST(model_file_missing_path_is_input_error) {
  CHECK_THROWS(ModelFile::load("this/path/does/not/exist.bpe"), InputError);
}
