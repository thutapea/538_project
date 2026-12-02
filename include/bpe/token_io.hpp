// Token-id file formats.
//   text: decimal ids separated by single spaces, terminated by '\n'
//         (an empty sequence is an empty file). Any ASCII whitespace is
//         accepted when reading.
//   bin:  little-endian uint32 per id.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "bpe/common.hpp"

namespace bpe {

std::string tokens_to_text(const std::vector<TokenId>& tokens);
std::vector<TokenId> tokens_from_text(std::string_view text);  // throws InputError
std::string tokens_to_bin(const std::vector<TokenId>& tokens);
std::vector<TokenId> tokens_from_bin(std::string_view bytes);  // throws InputError

}  // namespace bpe
