#!/usr/bin/env bash
# Builds the library + tests with AddressSanitizer and UndefinedBehaviorSanitizer
# and runs the full unit-test suite plus a CLI round trip.
# Linux/WSL/macOS with g++ or clang++. Uses CMake when available, otherwise
# compiles directly.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp/bpe_sanitize}"
CXX="${CXX:-g++}"
mkdir -p "$OUT"

if command -v cmake >/dev/null 2>&1; then
  cmake -S "$ROOT" -B "$OUT" -DCMAKE_BUILD_TYPE=Debug -DBPE_SANITIZE=ON >/dev/null
  cmake --build "$OUT" -j"$(nproc)"
else
  echo "cmake not found; compiling directly with $CXX"
  FLAGS=(-std=c++17 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all
         -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Wshadow -Wconversion -I"$ROOT/include")
  "$CXX" "${FLAGS[@]}" "$ROOT"/src/*.cpp "$ROOT"/tests/*.cpp -o "$OUT/bpe_tests"
  "$CXX" "${FLAGS[@]}" "$ROOT"/src/*.cpp "$ROOT"/tools/bpe_main.cpp -o "$OUT/bpe"
fi

export ASAN_OPTIONS=detect_leaks=1:abort_on_error=1
export UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
"$OUT/bpe_tests"

# CLI round trip under the sanitizers (exercises file I/O and error paths).
W="$OUT/cli"
mkdir -p "$W"
for i in $(seq 1 300); do echo "line $i: the quick brown fox jumps over the lazy dog"; done > "$W/c.txt"
for sel in scan lazy indexed; do
  "$OUT/bpe" train --input "$W/c.txt" --model "$W/c.bpe" --vocab 500 --selector "$sel" --audit >/dev/null
done
"$OUT/bpe" train --input "$W/c.txt" --model "$W/r.bpe" --vocab 500 --trainer rescan >/dev/null
cmp "$W/c.bpe" "$W/r.bpe"
for enc in naive heap; do
  "$OUT/bpe" encode --model "$W/c.bpe" --input "$W/c.txt" --output "$W/ids.$enc" --encoder "$enc" >/dev/null
  "$OUT/bpe" decode --model "$W/c.bpe" --input "$W/ids.$enc" --output "$W/out.$enc"
  cmp "$W/c.txt" "$W/out.$enc"
done
cmp "$W/ids.naive" "$W/ids.heap"
echo "garbage" > "$W/bad.bpe"
if "$OUT/bpe" info --model "$W/bad.bpe" 2>/dev/null; then echo "corrupt model accepted"; exit 1; fi
echo "SANITIZER RUN PASSED (ASan + UBSan, leak detection on)"
