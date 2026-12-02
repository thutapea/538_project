cmake_minimum_required(VERSION 3.16)
project(bpe_tokenizer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(BPE_SANITIZE "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

add_library(bpe_core STATIC
  src/corpus.cpp
  src/encoder.cpp
  src/incremental_trainer.cpp
  src/model.cpp
  src/pair_selector.cpp
  src/rescan_trainer.cpp
  src/token_io.cpp
  src/util.cpp
)
target_include_directories(bpe_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(bpe_core PUBLIC
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wnon-virtual-dtor
    -Woverloaded-virtual -Wold-style-cast -Wcast-align)
  if(BPE_SANITIZE)
    target_compile_options(bpe_core PUBLIC
      -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
    target_link_options(bpe_core PUBLIC -fsanitize=address,undefined)
  endif()
elseif(MSVC)
  target_compile_options(bpe_core PUBLIC /W4 /permissive-)
endif()

if(WIN32)
  target_link_libraries(bpe_core PUBLIC psapi)
endif()
if(MINGW)
  # Avoid picking up a different libstdc++ DLL from PATH at run time.
  target_link_options(bpe_core PUBLIC -static)
endif()

add_executable(bpe tools/bpe_main.cpp)
target_link_libraries(bpe PRIVATE bpe_core)

add_executable(bpe_tests
  tests/test_main.cpp
  tests/test_containers.cpp
  tests/test_model.cpp
  tests/test_trainer.cpp
  tests/test_encoder.cpp
)
target_link_libraries(bpe_tests PRIVATE bpe_core)

enable_testing()
add_test(NAME unit_tests COMMAND bpe_tests)
add_test(NAME cli_end_to_end
  COMMAND ${CMAKE_COMMAND}
    -DBPE=$<TARGET_FILE:bpe>
    -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_test_work
    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_test.cmake)
