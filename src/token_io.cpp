#include "bpe/token_io.hpp"

#include <charconv>

namespace bpe {

std::string tokens_to_text(const std::vector<TokenId>& tokens) {
  std::string out;
  out.reserve(tokens.size() * 6);
  char buf[16];
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    if (i) out.push_back(' ');
    const auto res = std::to_chars(buf, buf + sizeof(buf), tokens[i]);
    out.append(buf, res.ptr);
  }
  if (!tokens.empty()) out.push_back('\n');
  return out;
}

std::vector<TokenId> tokens_from_text(std::string_view text) {
  std::vector<TokenId> tokens;
  const char* p = text.data();
  const char* end = p + text.size();
  auto is_space = [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; };
  while (p < end) {
    if (is_space(*p)) {
      ++p;
      continue;
    }
    TokenId value = 0;
    const auto res = std::from_chars(p, end, value);
    if (res.ec != std::errc{} || (res.ptr < end && !is_space(*res.ptr))) {
      throw InputError("invalid token id in text input at byte " +
                       std::to_string(static_cast<std::size_t>(p - text.data())));
    }
    tokens.push_back(value);
    p = res.ptr;
  }
  return tokens;
}

std::string tokens_to_bin(const std::vector<TokenId>& tokens) {
  std::string out;
  out.reserve(tokens.size() * 4);
  for (TokenId t : tokens) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<char>((t >> (8 * i)) & 0xFFu));
  }
  return out;
}

std::vector<TokenId> tokens_from_bin(std::string_view bytes) {
  if (bytes.size() % 4 != 0) throw InputError("binary token file size is not a multiple of 4");
  std::vector<TokenId> tokens(bytes.size() / 4);
  for (std::size_t k = 0; k < tokens.size(); ++k) {
    TokenId v = 0;
    for (std::size_t i = 0; i < 4; ++i) {
      v |= static_cast<TokenId>(static_cast<unsigned char>(bytes[4 * k + i])) << (8 * i);
    }
    tokens[k] = v;
  }
  return tokens;
}

}  // namespace bpe
