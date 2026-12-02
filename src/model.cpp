#include "bpe/model.hpp"

#include <cstring>
#include <utility>

#include "bpe/flat_hash_map.hpp"
#include "bpe/util.hpp"

namespace bpe {

namespace {

constexpr char kMagic[4] = {'B', 'P', 'E', 'M'};
constexpr std::size_t kHeaderBytes = 16;
constexpr std::size_t kMergeBytes = 8;
constexpr std::size_t kCrcBytes = 4;

void put_u32(std::string& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((v >> (8 * i)) & 0xFFu));
}

std::uint32_t get_u32(std::string_view in, std::size_t offset) {
  std::uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<std::uint32_t>(static_cast<unsigned char>(in[offset + static_cast<std::size_t>(i)]))
         << (8 * i);
  }
  return v;
}

}  // namespace

Model::Model(std::vector<Merge> merges, std::uint32_t chunk_len)
    : merges_(std::move(merges)), chunk_len_(chunk_len) {
  token_bytes_.reserve(vocab_size());
  for (unsigned b = 0; b < kByteVocabSize; ++b) {
    token_bytes_.emplace_back(1, static_cast<char>(b));
  }
  FlatHashMap<PairKey, std::uint32_t> seen(merges_.size());
  for (std::size_t r = 0; r < merges_.size(); ++r) {
    const Merge& m = merges_[r];
    const std::size_t new_id = kByteVocabSize + r;
    if (m.left >= new_id || m.right >= new_id) {
      throw ModelError("merge " + std::to_string(r) + " references token not yet defined");
    }
    if (!seen.insert(make_pair_key(m.left, m.right), static_cast<std::uint32_t>(r)).second) {
      throw ModelError("merge " + std::to_string(r) + " duplicates an earlier merge");
    }
    token_bytes_.push_back(token_bytes_[m.left] + token_bytes_[m.right]);
  }
}

const std::string& Model::token_bytes(TokenId id) const {
  if (id >= token_bytes_.size()) {
    throw InputError("token id " + std::to_string(id) + " out of range (vocab size " +
                     std::to_string(vocab_size()) + ")");
  }
  return token_bytes_[id];
}

std::string Model::decode(const std::vector<TokenId>& tokens) const {
  std::string out;
  for (TokenId t : tokens) out += token_bytes(t);
  return out;
}

std::uint32_t Model::fingerprint() const noexcept {
  std::uint32_t crc = crc32(&chunk_len_, sizeof(chunk_len_));
  for (const Merge& m : merges_) {
    const std::uint32_t pair[2] = {m.left, m.right};
    crc = crc32(pair, sizeof(pair), crc);
  }
  return crc;
}

std::string ModelFile::serialize(const Model& model) {
  std::string out;
  out.reserve(kHeaderBytes + kMergeBytes * model.merges().size() + kCrcBytes);
  out.append(kMagic, sizeof(kMagic));
  put_u32(out, kVersion);
  put_u32(out, model.chunk_len());
  put_u32(out, static_cast<std::uint32_t>(model.merges().size()));
  for (const Merge& m : model.merges()) {
    put_u32(out, m.left);
    put_u32(out, m.right);
  }
  put_u32(out, crc32(out.data(), out.size()));
  return out;
}

Model ModelFile::deserialize(std::string_view bytes) {
  if (bytes.size() < kHeaderBytes + kCrcBytes) throw ModelError("model file truncated");
  if (std::memcmp(bytes.data(), kMagic, sizeof(kMagic)) != 0) {
    throw ModelError("bad magic: not a BPE model file");
  }
  const std::uint32_t version = get_u32(bytes, 4);
  if (version != kVersion) {
    throw ModelError("unsupported model version " + std::to_string(version));
  }
  const std::uint32_t chunk_len = get_u32(bytes, 8);
  const std::uint64_t num_merges = get_u32(bytes, 12);
  const std::uint64_t expected = kHeaderBytes + kMergeBytes * num_merges + kCrcBytes;
  if (bytes.size() != expected) {
    throw ModelError("model size mismatch: expected " + std::to_string(expected) +
                     " bytes, found " + std::to_string(bytes.size()));
  }
  const std::size_t body = bytes.size() - kCrcBytes;
  if (crc32(bytes.data(), body) != get_u32(bytes, body)) {
    throw ModelError("checksum mismatch: model file is corrupt");
  }
  std::vector<Merge> merges(static_cast<std::size_t>(num_merges));
  for (std::size_t r = 0; r < merges.size(); ++r) {
    merges[r].left = get_u32(bytes, kHeaderBytes + kMergeBytes * r);
    merges[r].right = get_u32(bytes, kHeaderBytes + kMergeBytes * r + 4);
  }
  return Model(std::move(merges), chunk_len);  // validates merge structure
}

void ModelFile::save(const Model& model, const std::string& path) {
  write_file(path, serialize(model));
}

Model ModelFile::load(const std::string& path) { return deserialize(read_file(path)); }

}  // namespace bpe
