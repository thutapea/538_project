// Model: the ordered merge list (rank r creates token 256 + r) plus the chunk
// rule it was trained with. ModelFile: versioned, checksummed binary format.
//
// File layout (all integers little-endian uint32):
//   [0]  magic "BPEM"
//   [4]  version (= 1)
//   [8]  chunk_len
//   [12] num_merges M
//   [16] M x (left, right)
//   [16 + 8M] CRC-32 of all preceding bytes
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "bpe/common.hpp"

namespace bpe {

class Model {
 public:
  Model() : Model({}, 0) {}
  // Throws ModelError if a merge references a token that does not exist yet
  // or if a pair is merged twice.
  Model(std::vector<Merge> merges, std::uint32_t chunk_len);

  std::size_t vocab_size() const noexcept { return kByteVocabSize + merges_.size(); }
  const std::vector<Merge>& merges() const noexcept { return merges_; }
  std::uint32_t chunk_len() const noexcept { return chunk_len_; }

  // Byte string of a token. Throws InputError for an unknown id.
  const std::string& token_bytes(TokenId id) const;

  // Concatenates token byte strings. Throws InputError on unknown ids.
  std::string decode(const std::vector<TokenId>& tokens) const;

  // CRC of the merge list; equal models <=> equal fingerprints (in practice).
  std::uint32_t fingerprint() const noexcept;

 private:
  std::vector<Merge> merges_;
  std::uint32_t chunk_len_;
  std::vector<std::string> token_bytes_;
};

class ModelFile {
 public:
  static constexpr std::uint32_t kVersion = 1;

  static std::string serialize(const Model& model);
  static Model deserialize(std::string_view bytes);  // throws ModelError
  static void save(const Model& model, const std::string& path);
  static Model load(const std::string& path);  // throws ModelError / InputError
};

}  // namespace bpe
