// Minimal self-registering test framework (no external dependencies).
#pragma once

#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace testing {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    registry().push_back({name, std::move(fn)});
  }
};

class Failure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline std::string where(const char* file, int line) {
  return std::string(file) + ":" + std::to_string(line);
}

}  // namespace testing

#define TEST_CONCAT2(a, b) a##b
#define TEST_CONCAT(a, b) TEST_CONCAT2(a, b)

#define TEST(name)                                                            \
  static void name();                                                         \
  static const ::testing::Registrar TEST_CONCAT(registrar_, name)(#name, name); \
  static void name()

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) throw ::testing::Failure(::testing::where(__FILE__, __LINE__) +      \
                                          ": CHECK(" #cond ") failed");               \
  } while (0)

#define CHECK_EQ(a, b)                                                                \
  do {                                                                                \
    const auto& va_ = (a);                                                            \
    const auto& vb_ = (b);                                                            \
    if (!(va_ == vb_)) {                                                              \
      std::ostringstream os_;                                                         \
      os_ << ::testing::where(__FILE__, __LINE__) << ": CHECK_EQ(" #a ", " #b ") failed"; \
      throw ::testing::Failure(os_.str());                                            \
    }                                                                                 \
  } while (0)

#define CHECK_THROWS(expr, ExType)                                                    \
  do {                                                                                \
    bool thrown_ = false;                                                             \
    try {                                                                             \
      (void)(expr);                                                                   \
    } catch (const ExType&) {                                                         \
      thrown_ = true;                                                                 \
    }                                                                                 \
    if (!thrown_) throw ::testing::Failure(::testing::where(__FILE__, __LINE__) +     \
                                           ": expected " #ExType " from " #expr);     \
  } while (0)
