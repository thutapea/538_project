// Command-line driver: bpe train | encode | decode | info
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "bpe/corpus.hpp"
#include "bpe/encoder.hpp"
#include "bpe/model.hpp"
#include "bpe/token_io.hpp"
#include "bpe/trainer.hpp"
#include "bpe/util.hpp"

namespace {

using namespace bpe;

constexpr const char* kUsage = R"(usage:
  bpe train  --input FILE --model OUT --vocab N
             [--trainer incremental|rescan] [--selector indexed|lazy|scan]
             [--chunk-len L] [--min-freq F] [--offset B] [--max-bytes B]
             [--time-limit SEC] [--audit] [--json]
  bpe encode --model FILE --input FILE [--output FILE] [--encoder heap|naive]
             [--format text|bin] [--chunk-len L] [--offset B] [--max-bytes B]
             [--time-limit SEC] [--json]
  bpe decode --model FILE --input TOKENS --output FILE [--format text|bin]
  bpe info   --model FILE
  bpe show   --model FILE [--text TEXT]
             shows how TEXT is split into tokens (pieces and ids); without
             --text, reads lines interactively until an empty line or EOF.

  chunk rule: chunks end after every '\n' and after L bytes (L = 0: no cap);
  merges never cross chunk boundaries. Default L = 4096.
  --json prints one JSON object of measurements to stdout.
)";

class UsageError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Args {
 public:
  Args(int argc, char** argv, const std::set<std::string>& options,
       const std::set<std::string>& flags) {
    for (int i = 2; i < argc; ++i) {
      const std::string key = argv[i];
      if (flags.count(key)) {
        flags_.insert(key);
      } else if (options.count(key)) {
        if (i + 1 >= argc) throw UsageError("missing value for " + key);
        values_[key] = argv[++i];
      } else {
        throw UsageError("unknown argument '" + key + "'");
      }
    }
  }
  bool flag(const std::string& key) const { return flags_.count(key) != 0; }
  bool has(const std::string& key) const { return values_.count(key) != 0; }
  std::string get(const std::string& key, const std::string& fallback = "") const {
    const auto it = values_.find(key);
    return it == values_.end() ? fallback : it->second;
  }
  std::string require(const std::string& key) const {
    if (!has(key)) throw UsageError("missing required option " + key);
    return get(key);
  }
  std::uint64_t u64(const std::string& key, std::uint64_t fallback) const {
    if (!has(key)) return fallback;
    const std::string v = get(key);
    if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) {
      throw UsageError("option " + key + " expects a non-negative integer, got '" + v + "'");
    }
    try {
      return std::stoull(v);
    } catch (const std::exception&) {
      throw UsageError("option " + key + " is out of range: '" + v + "'");
    }
  }
  double real(const std::string& key, double fallback) const {
    if (!has(key)) return fallback;
    try {
      std::size_t used = 0;
      const double d = std::stod(get(key), &used);
      if (used != get(key).size() || d < 0) throw std::invalid_argument("bad");
      return d;
    } catch (const std::exception&) {
      throw UsageError("option " + key + " expects a non-negative number");
    }
  }

 private:
  std::map<std::string, std::string> values_;
  std::set<std::string> flags_;
};

class Json {
 public:
  Json& num(const std::string& k, double v) {
    std::ostringstream os;
    os.precision(10);
    os << v;
    return raw(k, os.str());
  }
  Json& num(const std::string& k, std::uint64_t v) { return raw(k, std::to_string(v)); }
  Json& str(const std::string& k, const std::string& v) { return raw(k, "\"" + v + "\""); }
  Json& boolean(const std::string& k, bool v) { return raw(k, v ? "true" : "false"); }
  std::string dump() const { return "{" + body_ + "}"; }

 private:
  Json& raw(const std::string& k, const std::string& v) {
    if (!body_.empty()) body_ += ", ";
    body_ += "\"" + k + "\": " + v;
    return *this;
  }
  std::string body_;
};

std::string hex32(std::uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", v);
  return buf;
}
std::string hex64(std::uint64_t v) {
  char buf[24];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

std::uint32_t chunk_len_arg(const Args& args, std::uint64_t fallback) {
  const std::uint64_t v = args.u64("--chunk-len", fallback);
  if (v > 0xFFFFFFFFull) throw UsageError("--chunk-len too large");
  return static_cast<std::uint32_t>(v);
}

int cmd_train(int argc, char** argv) {
  const Args args(argc, argv,
                  {"--input", "--model", "--vocab", "--trainer", "--selector", "--chunk-len",
                   "--min-freq", "--offset", "--max-bytes", "--time-limit"},
                  {"--audit", "--json"});
  const Timer total;
  TrainConfig config;
  config.vocab_size = static_cast<std::size_t>(args.u64("--vocab", 0));
  if (!args.has("--vocab")) throw UsageError("missing required option --vocab");
  if (config.vocab_size < kByteVocabSize) throw UsageError("--vocab must be at least 256");
  config.min_frequency = static_cast<std::int64_t>(args.u64("--min-freq", 2));
  config.audit = args.flag("--audit");
  config.time_limit_seconds = args.real("--time-limit", 0.0);
  const std::string trainer_name = args.get("--trainer", "incremental");
  const std::string selector_name = args.get("--selector", "indexed");
  const std::string model_path = args.require("--model");
  auto trainer = make_trainer(trainer_name, selector_name);

  Timer read_timer;
  const Corpus corpus =
      Corpus::from_file(args.require("--input"), chunk_len_arg(args, 4096),
                        args.u64("--offset", 0), args.u64("--max-bytes", 0));
  const double read_ms = read_timer.elapsed_ms();

  const TrainResult result = trainer->train(corpus, config);
  ModelFile::save(result.model, model_path);
  const TrainStats& s = result.stats;
  const double tpb =
      corpus.size() ? static_cast<double>(s.final_tokens) / static_cast<double>(corpus.size()) : 0.0;

  if (args.flag("--json")) {
    Json j;
    j.str("cmd", "train")
        .str("trainer", trainer_name)
        .str("selector", trainer_name == "rescan" ? "none" : selector_name)
        .num("input_bytes", static_cast<std::uint64_t>(corpus.size()))
        .num("chunks", static_cast<std::uint64_t>(corpus.num_chunks()))
        .num("chunk_len", static_cast<std::uint64_t>(corpus.chunk_len()))
        .num("vocab_target", static_cast<std::uint64_t>(config.vocab_size))
        .num("merges", static_cast<std::uint64_t>(s.merges))
        .num("read_ms", read_ms)
        .num("init_ms", s.init_ms)
        .num("merge_ms", s.merge_ms)
        .num("train_ms", s.init_ms + s.merge_ms)
        .num("total_ms", total.elapsed_ms())
        .num("peak_rss_kib", peak_rss_kib())
        .num("final_tokens", s.final_tokens)
        .num("tokens_per_byte", tpb)
        .num("peak_live_pairs", s.peak_live_pairs)
        .num("count_updates", s.count_updates)
        .num("heap_pushes", s.selector.pushes)
        .num("heap_pops", s.selector.pops)
        .num("heap_stale_pops", s.selector.stale_pops)
        .num("heap_sifts", s.selector.sifts)
        .num("heap_ops", s.selector.heap_ops())
        .num("heap_peak", s.selector.peak_size)
        .num("heap_rebuilds", s.selector.rebuilds)
        .num("scan_slots", s.selector.scanned)
        .boolean("time_limit_hit", s.time_limit_hit)
        .boolean("audited", config.audit)
        .str("model_fingerprint", hex32(result.model.fingerprint()));
    std::cout << j.dump() << "\n";
  } else {
    std::cout << trainer->name() << ": " << s.merges << " merges (vocab "
              << result.model.vocab_size() << ") on " << corpus.size() << " bytes in "
              << corpus.num_chunks() << " chunks\n"
              << "  init " << s.init_ms << " ms, merges " << s.merge_ms << " ms, peak RSS "
              << peak_rss_kib() / 1024 << " MiB\n"
              << "  tokens/byte on training text: " << tpb << "\n"
              << (s.time_limit_hit ? "  WARNING: time limit hit, model is partial\n" : "")
              << "  model written to " << model_path << "\n";
  }
  return 0;
}

int cmd_encode(int argc, char** argv) {
  const Args args(argc, argv,
                  {"--model", "--input", "--output", "--encoder", "--format", "--chunk-len",
                   "--offset", "--max-bytes", "--time-limit"},
                  {"--json"});
  const Timer total;
  const Model model = ModelFile::load(args.require("--model"));
  const std::string format = args.get("--format", "text");
  if (format != "text" && format != "bin") throw UsageError("--format must be text or bin");
  const std::string encoder_name = args.get("--encoder", "heap");
  auto encoder = make_encoder(encoder_name, model);
  const std::uint32_t chunk_len = chunk_len_arg(args, model.chunk_len());
  const std::string text =
      read_file(args.require("--input"), args.u64("--offset", 0), args.u64("--max-bytes", 0));

  std::vector<TokenId> tokens;
  tokens.reserve(text.size() / 2);
  const Timer enc_timer;
  encoder->encode(text, chunk_len, tokens, args.real("--time-limit", 0.0));
  const double encode_ms = enc_timer.elapsed_ms();
  const EncodeStats& s = encoder->stats();

  if (args.has("--output")) {
    write_file(args.get("--output"), format == "bin" ? tokens_to_bin(tokens) : tokens_to_text(tokens));
  }
  const double bytes = static_cast<double>(s.bytes);
  const double tpb = s.bytes ? static_cast<double>(tokens.size()) / bytes : 0.0;
  const double mbps = encode_ms > 0 ? (bytes / 1.0e6) / (encode_ms / 1000.0) : 0.0;

  if (args.flag("--json")) {
    Json j;
    j.str("cmd", "encode")
        .str("encoder", encoder_name)
        .num("vocab", static_cast<std::uint64_t>(model.vocab_size()))
        .num("chunk_len", static_cast<std::uint64_t>(chunk_len))
        .num("input_bytes", static_cast<std::uint64_t>(text.size()))
        .num("encoded_bytes", s.bytes)
        .num("chunks", s.chunks)
        .num("encode_ms", encode_ms)
        .num("total_ms", total.elapsed_ms())
        .num("mb_per_s", mbps)
        .num("tokens", static_cast<std::uint64_t>(tokens.size()))
        .num("tokens_per_byte", tpb)
        .num("rank_lookups", s.rank_lookups)
        .num("merges_applied", s.merges_applied)
        .num("heap_pushes", s.heap_pushes)
        .num("heap_pops", s.heap_pops)
        .num("heap_stale_pops", s.stale_pops)
        .num("peak_rss_kib", peak_rss_kib())
        .boolean("time_limit_hit", s.time_limit_hit)
        .str("token_hash", hex64(fnv1a64_tokens(tokens)));
    std::cout << j.dump() << "\n";
  } else {
    std::cout << encoder->name() << " encoder: " << s.bytes << " bytes -> " << tokens.size()
              << " tokens (" << tpb << " tokens/byte) in " << encode_ms << " ms (" << mbps
              << " MB/s)\n"
              << (s.time_limit_hit ? "  WARNING: time limit hit, output is partial\n" : "");
  }
  return 0;
}

int cmd_decode(int argc, char** argv) {
  const Args args(argc, argv, {"--model", "--input", "--output", "--format"}, {});
  const Model model = ModelFile::load(args.require("--model"));
  const std::string format = args.get("--format", "text");
  if (format != "text" && format != "bin") throw UsageError("--format must be text or bin");
  const std::string raw = read_file(args.require("--input"));
  const std::vector<TokenId> tokens = format == "bin" ? tokens_from_bin(raw) : tokens_from_text(raw);
  write_file(args.require("--output"), model.decode(tokens));
  return 0;
}

// Printable form of a token's bytes: ASCII as-is, everything else escaped
// (bytes >= 0x80 are shown individually because tokens are byte-level and may
// split a multi-byte UTF-8 character).
std::string printable(const std::string& bytes) {
  std::string out;
  for (const char ch : bytes) {
    const auto b = static_cast<unsigned char>(ch);
    if (b == '\n') {
      out += "\\n";
    } else if (b == '\t') {
      out += "\\t";
    } else if (b == '\\') {
      out += "\\\\";
    } else if (b >= 0x20 && b < 0x7F) {
      out += ch;
    } else {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\x%02X", b);
      out += buf;
    }
  }
  return out;
}

int cmd_info(int argc, char** argv) {
  const Args args(argc, argv, {"--model"}, {});
  const Model model = ModelFile::load(args.require("--model"));
  std::cout << "model OK (checksum verified)\n"
            << "  vocab size: " << model.vocab_size() << "\n"
            << "  merges:     " << model.merges().size() << "\n"
            << "  chunk len:  " << model.chunk_len() << "\n"
            << "  fingerprint " << hex32(model.fingerprint()) << "\n";
  const std::size_t show = model.merges().size() < 10 ? model.merges().size() : 10;
  if (show) std::cout << "  first merges (id = left + right):\n";
  for (std::size_t r = 0; r < show; ++r) {
    const Merge& m = model.merges()[r];
    const auto id = static_cast<TokenId>(kByteVocabSize + r);
    std::cout << "  " << id << " = (" << m.left << ", " << m.right << ")  \""
              << printable(model.token_bytes(m.left)) << "\" + \""
              << printable(model.token_bytes(m.right)) << "\" -> \""
              << printable(model.token_bytes(id)) << "\"\n";
  }
  return 0;
}

void show_tokens(const Model& model, Encoder& encoder, const std::string& text) {
  const std::vector<TokenId> tokens = encoder.encode(text);
  std::cout << "  " << text.size() << " bytes -> " << tokens.size() << " tokens\n  pieces: ";
  for (const TokenId t : tokens) std::cout << '[' << printable(model.token_bytes(t)) << ']';
  std::cout << "\n  ids:    ";
  for (std::size_t i = 0; i < tokens.size(); ++i) std::cout << (i ? " " : "") << tokens[i];
  std::cout << "\n";
  if (model.decode(tokens) != text) throw BpeError("round trip failed");  // never expected
}

int cmd_show(int argc, char** argv) {
  const Args args(argc, argv, {"--model", "--text"}, {});
  const Model model = ModelFile::load(args.require("--model"));
  auto encoder = make_encoder("heap", model);
  if (args.has("--text")) {
    show_tokens(model, *encoder, args.get("--text"));
    return 0;
  }
  std::cout << "vocab " << model.vocab_size() << ". Type text and press Enter (empty line quits).\n";
  std::string line;
  while (true) {
    std::cout << "text> " << std::flush;
    if (!std::getline(std::cin, line) || line.empty()) break;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    show_tokens(model, *encoder, line);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  if (argc < 2 || std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h") {
    std::cout << kUsage;
    return argc < 2 ? 2 : 0;
  }
  const std::string cmd = argv[1];
  try {
    if (cmd == "train") return cmd_train(argc, argv);
    if (cmd == "encode") return cmd_encode(argc, argv);
    if (cmd == "decode") return cmd_decode(argc, argv);
    if (cmd == "info") return cmd_info(argc, argv);
    if (cmd == "show") return cmd_show(argc, argv);
    throw UsageError("unknown command '" + cmd + "'");
  } catch (const UsageError& e) {
    std::cerr << "usage error: " << e.what() << "\n\n" << kUsage;
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
