# End-to-end CLI test: run with
#   cmake -DBPE=<path to bpe> -DWORK=<scratch dir> -P tests/cli_test.cmake
# Checks the proposal's hand example through the real executable, a text/bin
# round trip, and that bad inputs fail with a non-zero exit code.

file(REMOVE_RECURSE "${WORK}")
file(MAKE_DIRECTORY "${WORK}")

function(run_ok)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT rc EQUAL 0)
    message(FATAL_ERROR "command failed (${rc}): ${ARGN}\n${out}\n${err}")
  endif()
endfunction()

function(run_fail expected_rc)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE rc OUTPUT_QUIET ERROR_QUIET)
  if(NOT rc EQUAL expected_rc)
    message(FATAL_ERROR "expected exit ${expected_rc}, got ${rc}: ${ARGN}")
  endif()
endfunction()

function(expect_file path expected)
  file(READ "${path}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "${path}: expected [${expected}] got [${actual}]")
  endif()
endfunction()

# 1. Hand example: one merge on "abab" -> token 256 = (97, 98) -> [256, 256].
file(WRITE "${WORK}/abab.txt" "abab")
foreach(t "--trainer;rescan" "--selector;scan" "--selector;lazy" "--selector;indexed")
  run_ok("${BPE}" train --input "${WORK}/abab.txt" --model "${WORK}/abab.bpe" --vocab 257 ${t})
  run_ok("${BPE}" encode --model "${WORK}/abab.bpe" --input "${WORK}/abab.txt" --output "${WORK}/abab.ids")
  expect_file("${WORK}/abab.ids" "256 256\n")
  run_ok("${BPE}" decode --model "${WORK}/abab.bpe" --input "${WORK}/abab.ids" --output "${WORK}/abab.out")
  expect_file("${WORK}/abab.out" "abab")
endforeach()
run_ok("${BPE}" info --model "${WORK}/abab.bpe")
execute_process(COMMAND "${BPE}" show --model "${WORK}/abab.bpe" --text "ababa"
                RESULT_VARIABLE rc OUTPUT_VARIABLE out)
if(NOT rc EQUAL 0 OR NOT out MATCHES "pieces: \\[ab\\]\\[ab\\]\\[a\\]" OR NOT out MATCHES "ids: +256 256 97")
  message(FATAL_ERROR "show: unexpected output (${rc}):\n${out}")
endif()

# 2. Larger round trip through both encoders and both formats.
set(text "")
foreach(i RANGE 200)
  string(APPEND text "line ${i}: the quick brown fox jumps over the lazy dog\n")
endforeach()
file(WRITE "${WORK}/corpus.txt" "${text}")
run_ok("${BPE}" train --input "${WORK}/corpus.txt" --model "${WORK}/c.bpe" --vocab 400 --audit)
foreach(enc naive heap)
  foreach(fmt text bin)
    run_ok("${BPE}" encode --model "${WORK}/c.bpe" --input "${WORK}/corpus.txt"
           --output "${WORK}/c.${enc}.${fmt}" --encoder ${enc} --format ${fmt})
    run_ok("${BPE}" decode --model "${WORK}/c.bpe" --input "${WORK}/c.${enc}.${fmt}"
           --output "${WORK}/c.${enc}.${fmt}.out" --format ${fmt})
    expect_file("${WORK}/c.${enc}.${fmt}.out" "${text}")
  endforeach()
endforeach()

# 3. Error handling: usage errors exit 2, runtime errors exit 1.
run_fail(2 "${BPE}")
run_fail(2 "${BPE}" frobnicate)
run_fail(2 "${BPE}" train --input "${WORK}/abab.txt" --model "${WORK}/x.bpe")
run_fail(2 "${BPE}" train --input "${WORK}/abab.txt" --model "${WORK}/x.bpe" --vocab 12)
run_fail(2 "${BPE}" train --input "${WORK}/abab.txt" --model "${WORK}/x.bpe" --vocab abc)
run_fail(1 "${BPE}" train --input "${WORK}/missing.txt" --model "${WORK}/x.bpe" --vocab 300)
run_fail(1 "${BPE}" train --input "${WORK}/abab.txt" --model "${WORK}/x.bpe" --vocab 300 --selector bogus)
file(WRITE "${WORK}/garbage.bpe" "definitely not a model file")
run_fail(1 "${BPE}" info --model "${WORK}/garbage.bpe")
run_fail(1 "${BPE}" encode --model "${WORK}/garbage.bpe" --input "${WORK}/abab.txt")
file(WRITE "${WORK}/bad.ids" "256 9999\n")
run_fail(1 "${BPE}" decode --model "${WORK}/abab.bpe" --input "${WORK}/bad.ids" --output "${WORK}/bad.out")

message(STATUS "CLI end-to-end tests passed")
