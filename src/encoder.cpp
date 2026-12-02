#include "bpe/encoder.hpp"

#include <string>

#include "bpe/corpus.hpp"
#include "bpe/util.hpp"

namespace bpe {

// -------------------------------------------------------------- Encoder ----

Encoder::Encoder(const Model& model)
    : merges_(model.merges()), ranks_(model.merges().size()), model_chunk_len_(model.chunk_len()) {
  const std::vector<Merge>& merges = model.merges();
  for (std::size_t r = 0; r < merges.size(); ++r) {
    ranks_.insert(make_pair_key(merges[r].left, merges[r].right), static_cast<std::uint32_t>(r));
  }
}

std::vector<TokenId> Encoder::encode(std::string_view text) {
  std::vector<TokenId> out;
  encode(text, model_chunk_len_, out);
  return out;
}

void Encoder::encode(std::string_view text, std::uint32_t chunk_len, std::vector<TokenId>& out,
                     double time_limit_seconds) {
  const Timer timer;
  const auto* base = reinterpret_cast<const unsigned char*>(text.data());
  bool stop = false;
  for_each_chunk(text, chunk_len, [&](std::size_t offset, std::size_t length) {
    if (stop) return;
    encode_chunk(base + offset, length, out);
    ++stats_.chunks;
    stats_.bytes += length;
    if (time_limit_seconds > 0 && (stats_.chunks & 255u) == 0 &&
        timer.elapsed_s() > time_limit_seconds) {
      stop = true;
      stats_.time_limit_hit = true;
    }
  });
}

// --------------------------------------------------------- NaiveEncoder ----

void NaiveEncoder::encode_chunk(const unsigned char* bytes, std::size_t n,
                                std::vector<TokenId>& out) {
  buf_.assign(bytes, bytes + n);
  std::size_t len = n;
  for (;;) {
    // Find the lowest-rank adjacent pair.
    std::uint32_t best = kNoRank;
    for (std::size_t i = 0; i + 1 < len; ++i) {
      const std::uint32_t r = rank_of(buf_[i], buf_[i + 1]);
      if (r < best) best = r;
    }
    if (best == kNoRank) break;
    // Merge all of its occurrences left to right.
    const TokenId new_token = kByteVocabSize + best;
    const TokenId a = merge_at(best).left;
    const TokenId b = merge_at(best).right;
    std::size_t write = 0;
    std::size_t i = 0;
    while (i < len) {
      if (i + 1 < len && buf_[i] == a && buf_[i + 1] == b) {
        buf_[write++] = new_token;
        i += 2;
        ++stats_.merges_applied;
      } else {
        buf_[write++] = buf_[i++];
      }
    }
    len = write;
  }
  out.insert(out.end(), buf_.begin(), buf_.begin() + static_cast<std::ptrdiff_t>(len));
}

// ---------------------------------------------------------- HeapEncoder ----

void HeapEncoder::push_candidate(std::uint32_t pos) {
  const std::uint32_t q = next_[pos];
  if (q == kNoIndex) return;
  const std::uint32_t r = rank_of(sym_[pos], sym_[q]);
  if (r != kNoRank) {
    heap_.push(Candidate{r, pos});
    ++stats_.heap_pushes;
  }
}

void HeapEncoder::encode_chunk(const unsigned char* bytes, std::size_t n,
                               std::vector<TokenId>& out) {
  const auto len = static_cast<std::uint32_t>(n);
  sym_.assign(bytes, bytes + n);
  prev_.resize(n);
  next_.resize(n);
  for (std::uint32_t i = 0; i < len; ++i) {
    prev_[i] = i == 0 ? kNoIndex : i - 1;
    next_[i] = i + 1 == len ? kNoIndex : i + 1;
  }
  heap_.clear();
  for (std::uint32_t i = 0; i + 1 < len; ++i) push_candidate(i);

  // Pops come out in (rank, position) order: all occurrences of one merge,
  // left to right, before any higher rank -- exactly the greedy semantics.
  // A candidate is stale if its left symbol was absorbed or the pair at that
  // position changed (ranks are unique per pair, so comparing ranks suffices).
  while (!heap_.empty()) {
    const Candidate c = heap_.pop();
    ++stats_.heap_pops;
    const std::uint32_t p = c.pos;
    const std::uint32_t q = next_[p];
    if (sym_[p] == kInvalidToken || q == kNoIndex || rank_of(sym_[p], sym_[q]) != c.rank) {
      ++stats_.stale_pops;
      continue;
    }
    sym_[p] = kByteVocabSize + c.rank;
    sym_[q] = kInvalidToken;
    next_[p] = next_[q];
    if (next_[p] != kNoIndex) prev_[next_[p]] = p;
    ++stats_.merges_applied;
    if (prev_[p] != kNoIndex) push_candidate(prev_[p]);
    push_candidate(p);
  }
  for (std::uint32_t p = 0; p != kNoIndex && len > 0; p = next_[p]) out.push_back(sym_[p]);
}

std::unique_ptr<Encoder> make_encoder(std::string_view name, const Model& model) {
  if (name == "naive") return std::make_unique<NaiveEncoder>(model);
  if (name == "heap") return std::make_unique<HeapEncoder>(model);
  throw InputError("unknown encoder '" + std::string(name) + "' (expected naive|heap)");
}

}  // namespace bpe
