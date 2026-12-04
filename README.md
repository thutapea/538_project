# Byte-level BPE tokenizer: which trainer and encoder designs hold up?

EE 538 Final Project, Track B (LLM/MLSys module): a byte-level BPE tokenizer trainer and runtime in C++17.

**Design question.** Which trainer and encoder designs hold up as corpus size, vocabulary size and text structure change?

To answer it, the project compares:
- a full-rescan trainer against an incremental trainer, using three interchangeable pair selectors;
- a naive encoder against a heap-based encoder.

All designs are bound by one exact semantic contract, so every comparison is between designs that produce the same output. The tests and the experiment runner both check this.

| | |
|---|---|
| Language / build | C++17, CMake ≥ 3.16; no third-party libraries |
| Interface | `bpe train`, `bpe encode`, `bpe decode`, `bpe info`, `bpe show` (command-line tool) |
| Tests | `ctest`: 37 unit tests + an end-to-end CLI script; ASan + UBSan run via `scripts/sanitize.sh` |
| Experiments | `scripts/run_experiments.py` (Python only runs the C++ binary and plots results) |
| Results | [`results/RESULTS.md`](results/RESULTS.md), raw data in `results/raw/results.jsonl` |

---

## 1. Build, test, run

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release   # or omit -G Ninja
cmake --build build
cd build && ctest --output-on-failure && cd ..             # unit + CLI tests
bash scripts/sanitize.sh                                    # ASan + UBSan (Linux / WSL)
```

**Compiler options and versions:**
- Release builds use `-O3 -DNDEBUG`, plus `-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wnon-virtual-dtor -Woverloaded-virtual -Wold-style-cast -Wcast-align`. The build produces zero warnings.
- Tested with GCC 13.2 (MinGW-w64, Windows 11) and GCC 13.3 (Ubuntu 24.04, also used for the sanitizer run).
- MinGW builds link statically (`-static`) so the program can't load a mismatched `libstdc++` DLL from PATH.
- `-DBPE_SANITIZE=ON` adds `-fsanitize=address,undefined`.

**Example session (the hand example from the proposal):**

```text
$ printf 'abab' > abab.txt
$ build/bpe train  --input abab.txt --model abab.bpe --vocab 257
$ build/bpe encode --model abab.bpe --input abab.txt --output abab.ids
$ cat abab.ids
256 256
$ build/bpe decode --model abab.bpe --input abab.ids --output out.txt   # out.txt == "abab"
$ build/bpe info --model abab.bpe
model OK (checksum verified)
  vocab size: 257
  ...
  256 = (97, 98)  "a" + "b" -> "ab"
$ build/bpe show --model abab.bpe --text ababa
  5 bytes -> 3 tokens
  pieces: [ab][ab][a]
  ids:    256 256 97
```

`bpe show` without `--text` reads lines interactively, which is useful for trying arbitrary input. With a 5k-vocab model trained on 10 MB of Wikipedia:

```text
  pieces: [The ][t][ok][en][iz][er ][sp][l][its ][un][believ][ably ][long ][word][s, ]...
```

The output of a tokenizer is the sequence of integer ids. A language model then looks each id up in its embedding table to get a vector. That embedding step belongs to the model and is outside this project.

**Full command reference:**

```text
bpe train  --input FILE --model OUT --vocab N
           [--trainer incremental|rescan] [--selector indexed|lazy|scan]
           [--chunk-len L] [--min-freq F] [--offset B] [--max-bytes B]
           [--time-limit SEC] [--audit] [--json]
bpe encode --model FILE --input FILE [--output FILE] [--encoder heap|naive]
           [--format text|bin] [--chunk-len L] [--offset B] [--max-bytes B]
           [--time-limit SEC] [--json]
bpe decode --model FILE --input TOKENS --output FILE [--format text|bin]
bpe info   --model FILE
bpe show   --model FILE [--text TEXT]      # no --text: interactive
```

**Exit codes:** `0` success, `1` runtime error (missing file, corrupt model, invalid token id, …), `2` usage error.
- `--json` prints a single JSON object of measurements, which the experiment runner reads.
- `--audit` re-verifies every pair count after every merge. It is slow and intended for testing.

## 2. Problem, interface and semantic contract

**Input.** Any byte file.
- Training reads a corpus and a target vocabulary size V and writes a binary model holding V − 256 merges.
- Encoding maps bytes to token ids; decoding maps ids back to the original bytes exactly.

**Chunking.** The corpus is split into *chunks*, and merges never cross a chunk boundary.
- A chunk ends after every `\n`, and after `L` bytes when `--chunk-len L > 0`. The default is `L = 4096`.
- `L` is stored in the model so encoding uses the same rule.
- Chunk length is one of the experiment factors.

**The contract every design must satisfy:**
1. Count adjacent pairs inside each chunk, including overlapping occurrences: `aaa` contains `(a,a)` twice.
2. Merge the pair with the highest priority:
   - highest count first;
   - **ties → smaller left id, then smaller right id**.

   This is a total order, so the merge sequence is unique.
3. Rewrite every chunk greedily from left to right, so `aaa` → `[X, a]` and `aaaa` → `[X, X]`.
4. Stop at the target vocabulary size, or when the best count is below `--min-freq` (default 2).
5. Encoding applies merges in rank order, each one greedily from left to right, so encoding the training text reproduces the training segmentation exactly.

**Hand-computed example (unit test `trainer_hand_example_aaabdaaabac`):** `aaabdaaabac`, chunk cap off, `min_freq = 2`.

| step | pair counts (top) | chosen | sequence after |
|---|---|---|---|
| 1 | `aa`=4, `ab`=2, others 1 | 256 = (a,a) | `256 a b d 256 a b a c` |
| 2 | `(256,a)`=2, `(a,b)`=2 tie → left id 97 < 256 | 257 = (a,b) | `256 257 d 256 257 a c` |
| 3 | `(256,257)`=2 | 258 = (256,257) | `258 d 258 a c` |
| 4 | all counts 1 < 2 | stop | 5 tokens |

## 3. Design

### Classes and ownership

```
Corpus            bytes + chunk boundaries (owns std::string / vectors)
Trainer           abstract: train(Corpus, TrainConfig) -> TrainResult
 ├─ RescanTrainer       baseline: recount all pairs every merge
 └─ IncrementalTrainer  linked symbol list + PairTable + PairSelector (owned via unique_ptr)
PairTable         live pair statistics: FlatHashMap pair->id, counts, occurrence lists, id free-list
PairSelector      abstract policy: reset / on_update / select
 ├─ ScanSelector         linear scan over pair ids
 ├─ LazyHeapSelector     MinHeap<Entry, EntryBefore> with stale-entry skipping + compaction
 └─ IndexedHeapSelector  IndexedHeap<PairPriority, HigherPriority> with decrease/increase-key
Encoder           abstract: encode(text) -> ids; owns pair->rank FlatHashMap
 ├─ NaiveEncoder        repeated min-rank scan per chunk
 └─ HeapEncoder         linked list + MinHeap<(rank, pos)> with lazy invalidation
Model / ModelFile merge list, token byte strings, checksummed binary format
```

- **RAII.** All storage lives in `std::vector`/`std::string` members, and files are handled through `std::fstream`.
- **Copying.** Trainers, selectors and encoders hold large state and are interchangeable policies. They are non-copyable (copy operations are deleted) and owned through `std::unique_ptr`.
- **Virtual dispatch** is used where policies are swapped at run time: `--trainer`, `--selector` and `--encoder`.
- **Templates:** `FlatHashMap<Key, Value, Hash>`, `MinHeap<T, Compare>` and `IndexedHeap<Priority, Compare>`.

### Custom data structures (written here, not from a library)

| Structure | File | Used for | Notes |
|---|---|---|---|
| `FlatHashMap` | `include/bpe/flat_hash_map.hpp` | pair→id (trainer), pair→count (rescan), pair→rank (encoders) | Open addressing with linear probing at load factor ≤ 0.7. **Backward-shift deletion** means no tombstones. splitmix64 hashing. Invariant checker for tests. |
| `MinHeap<T,Compare>` | `include/bpe/min_heap.hpp` | Lazy pair heap; encoder candidate queue | Binary heap; Floyd O(n) `assign` for compaction |
| `IndexedHeap<P,Compare>` | `include/bpe/indexed_heap.hpp` | Exact pair priority queue | Position index gives O(log n) update/erase by id |
| Linked symbol list | `IncrementalTrainer`, `HeapEncoder` | Merging in place without shifting | Arrays `sym/prev/next` (12 B per input byte); absorbed symbols marked dead |
| `PairTable` | `include/bpe/pair_table.hpp` | Counts and occurrence lists | Occurrence lists may hold stale positions, which are validated on use; ids are recycled |

**STL use, disclosed.**
- STL containers are used only for storage.
- `std::sort` orders each merged pair's occurrence list. This is supporting work; the algorithmic contribution is the incremental update around it.
- `std::map`, `std::multiset` and `std::unordered_map` appear **only** in tests and in the `--audit` verifier, where they serve as independent references.

### Algorithms

1. **Incremental merge update.** To merge `(A,B)` into `X`:
   - Take the pair's occurrence list and sort it, so processing goes left to right, as in the greedy rescan.
   - For each position `p` that still holds `A` followed by `B`:
     - decrement the three pairs this merge destroys: `(L,A)`, `(B,R)` and `(A,B)`;
     - splice the right symbol out of the linked list;
     - increment the two new pairs `(L,X)` and `(X,R)`, recording their positions.

   Skipping positions that no longer match, and processing in sorted order, makes overlapping runs (`aaaa`) behave exactly like the rescan trainer.
2. **Pair selection.** All three selectors share one protocol: after each merge, every pair whose count changed is reported **once**, in a batch.
   - **Scan** looks at every pair id.
   - **Lazy heap** pushes a fresh entry on every change. An entry is current only if its id still holds the same pair with the same count; stale entries are popped and discarded when they reach the top. When the heap grows beyond 4× the number of live pairs, it is rebuilt in O(n).
   - **Indexed heap** updates or erases the existing entry in place.
3. **Heap encoder.** Candidates are ordered by (rank, position). A pop is valid only if the pair at that position still has that rank (ranks are unique per pair). A merge pushes at most two new candidates, and their ranks are always higher than the current one. Pops therefore come out exactly in the order "merges in rank order, each left to right", which is the naive encoder's semantics.
4. **Model file:**
   - Fields are stored as little-endian `uint32`: magic `BPEM`, version, chunk_len, M, then M × (left, right), then CRC-32 of everything before it.
   - Loading rejects:
     - the wrong magic number or version;
     - any size mismatch (truncation or trailing bytes);
     - a checksum mismatch;
     - a merge that references a token not yet defined;
     - a pair that appears twice.

### Complexity

N = corpus bytes, M = merges, P = live distinct pairs, k_i = occurrences merged at step i (Σk_i ≤ N, because each occurrence removes one token), U = count updates (≤ 5·Σk_i), L = chunk length.

| Operation | Time | Space |
|---|---|---|
| Rescan trainer | Θ(Σ_i n_i) ≤ O(M·N), where n_i is the current token count; each step does O(n_i) expected hash work plus an O(P) scan | O(N + P) |
| Incremental build | O(N) expected | O(N) for the list, O(N + P) for the table |
| Incremental merge loop (excluding selection) | O(Σ s_i log s_i + U), where s_i = occurrence-list length including stale entries, Σ s_i ≤ 3N, so O(N log N) overall | occurrence lists ≤ 3N positions |
| … + scan selector | + O(M · P_ids) | – |
| … + lazy heap | + O(U log H) amortized; each pushed entry is popped at most once; compaction is amortized against the pushes | H ≤ 4P + 4096 |
| … + indexed heap | + O(U log P) worst case | O(P) |
| Naive encoder | O(L · D) per chunk, D = distinct merges applied; **O(L²) worst case** | O(L) |
| Heap encoder | O(L log L) per chunk worst case | O(L) |

Hash-map operations are expected O(1); with adversarial collisions they degrade to O(n) in the worst case. Heap bounds are worst case, except the lazy heap's, which are amortized.

## 4. Correctness evidence

Run with `ctest`, or directly with `build/bpe_tests [name-filter]`.

**Hand-computed full inputs:**
- `abab` → merge 256 = (97, 98) → `[256, 256]` → `abab`. Covered both as a unit test and through the real executable in `tests/cli_test.cmake`.
- `aaabdaaabac`, the 4-step table above.

**An independent reference implementation.** `tests/test_util.hpp` contains a third BPE trainer written only with `std::map` and `std::vector`.
- 60 random corpora are tested, over alphabets of 1–5 letters, which produce many overlapping runs and ties.
- Random chunk caps {0, 2, 3, 7, 64}, vocabulary sizes and `min_freq` are used.
- All four trainer designs must produce **exactly the same merge list, merge counts and final token count** as the reference.

**Per-merge audit.** `--audit` and `config.audit` recompute every pair count from the linked list after each merge and compare it with the table. They also check list links and hash-map invariants. This runs in the randomized tests and in the CLI test.

**Encoders:**
- The naive and heap encoders must produce identical ids on 30 random model/input pairs.
- Encoding the training text must reproduce the trainer's final token count.
- Round trips are tested over all 256 byte values, including `\0` and `0xFF`.

**Boundary cases:**
- empty corpus and empty input;
- 1-byte corpus;
- vocabulary of exactly 256;
- `chunk_len = 1` (no pairs at all);
- runs of a single repeated byte (`aaaa…`, 5000 × `q`);
- newline boundaries.

**Invalid input:**
- **Corrupt models:** every single-byte flip of a model file is rejected, as are every truncation, trailing bytes, a bad magic number or version, a huge merge count, and forward-reference or duplicate merges, even when re-sealed with a correct CRC.
- **Bad token files:** non-numeric, negative, overflowing or out-of-range ids, and binary files of the wrong length.
- **Bad command lines:** wrong options produce exit code 2; runtime errors such as a missing file produce exit code 1.

**Data-structure invariants:**
- `FlatHashMap` is checked against `std::unordered_map` over random operation sequences, including with a deliberately terrible hash, so that backward-shift deletion has to handle long, wrapping runs.
- `MinHeap` is checked against `std::multiset`, and `IndexedHeap` against a brute-force maximum.
- Each structure's invariant checker runs throughout.

**Memory safety.** `scripts/sanitize.sh` builds with `-fsanitize=address,undefined -fno-sanitize-recover=all` and leak detection on. It runs every unit test plus a CLI train/encode/decode/corrupt-model round trip. Result: clean (Ubuntu 24.04, GCC 13.3). On Windows/MinGW, sanitizers are unavailable, so we used WSL.

**Checks at experiment scale.** After the grid finishes, the runner groups runs that must agree and checks them (`results/raw/consistency.json`):
- training runs with the same corpus and settings must have the same model fingerprint;
- encoding runs with the same model and input must have the same token hash.

**Known limits.**
- Passing tests show that the covered cases work, not that every input does.
- The random tests use small alphabets and corpora, and large corpora are checked only through the cross-design consistency check above.
- A model trained with `--time-limit` is partial, and is flagged as such.

## 5. Experiments

**Question.** Which trainer and encoder designs hold up as corpus size, vocabulary size and text structure change?

| Factor | Levels |
|---|---|
| Corpus size | 1, 10, 100 MB (prefixes of the training files) |
| Vocabulary | 1k, 5k, 20k (744 / 4,744 / 19,744 merges) |
| Text type | Wikipedia XML (enwik9), Linux C source, synthetic Zipf text |
| Repetition | synthetic with 0 / 50 / 90 % of lines repeating an earlier line |
| Chunk cap | 64, 512, 4096, none |
| Held-out encode size | 1, 10, 100 MB (non-overlapping with training) |

**Designs compared:**
- Trainers: rescan vs incremental, with the incremental trainer run under each selector (scan / lazy / indexed).
- Encoders: naive vs heap.

**Metrics:**
- **Time:** wall-clock time of the measured region.
  - Training time is initial build + merge loop; the file read is reported separately.
  - Encoding time excludes model load and file I/O.
- **Peak memory:** process peak RSS (VmHWM / PeakWorkingSetSize). It includes the corpus bytes and all data structures.
- **Heap operations:** pushes + pops + in-place sifts, plus the lazy heap's stale pops.
- **Throughput:** MB/s.
- **Compression:** tokens per byte.
- **Repetitions:** 5 per setting. Tables report the median with the (min–max) range.

**Data** (`scripts/prepare_data.py`, recorded with SHA-256 in `data/MANIFEST.json`):

| Dataset | Training file | Held-out file |
|---|---|---|
| Wikipedia XML | enwik9 bytes [0, 100 MB), identical to enwik8 | [500, 600 MB) |
| Linux C source | the first 100 MB of `.c`/`.h` files from the linux-6.12 tarball, in archive order | the next 20 MB |
| Synthetic | seeded (538/539/540) Zipf(1.1) text over a 50k-word lexicon | separate held-out region |

If a download fails, the runner falls back to the synthetic corpus.

**Reproduce:**

```bash
python scripts/prepare_data.py                        # ~1 min with a fast connection
python scripts/run_experiments.py --plan full         # resumable; --plan quick for a lighter grid
python scripts/run_experiments.py --plan serial       # same settings, one run at a time
python scripts/plot_results.py                        # -> results/RESULTS.md, results/figures/
# or, on a fresh Linux box / GitHub Codespace:  bash scripts/overnight.sh
```

**How runs are executed:**
- Every run is a separate process.
- Runs execute in parallel, with long runs scheduled first and admission capped by a memory budget.
- Each run is capped at 4 h for training and 30 min for encoding. A capped run is recorded and flagged, never silently dropped.
- Running in parallel inflates absolute times through shared caches and memory bandwidth. The `serial` plan repeats one setting with nothing else running, to measure that effect (see RESULTS.md).
- All designs ran under the same conditions, so the comparisons between them are fair.

## 6. Results

See [`results/RESULTS.md`](results/RESULTS.md) for all tables and figures, including the machine, compiler and flags used.

<!-- RESULTS-SUMMARY -->
The full grid ran 640 runs, plus 30 for the serial interference check.
- **Consistency:** all 40 cross-design consistency groups matched. Every trainer design produced the same model and both encoders produced the same tokens at every setting.
- **Repetitions:** each setting was run 5 times. Of the 98 training settings, 76 have every run within ±10% of the median and 88 within ±20%.
- **Conditions:** times below come from runs executed in parallel (10 at a time), on an Intel Core (28 logical CPUs) under Windows 11 with GCC 13.2 at `-O3`.

![Training time vs corpus size](results/figures/train_time_vs_size.png)

**1. The rescan baseline does not hold up; the incremental trainer does.**

Training time in seconds, Wikipedia XML, chunk cap 4096 (median of 5 runs):

| corpus | vocab | rescan | incremental + indexed heap | speedup |
|---|---|---|---|---|
| 1 MB | 1k | 1.8 | 0.11 | 17× |
| 10 MB | 5k | 435 | 2.4 | 181× |
| 10 MB | 20k | 2,591 | 3.5 | 734× |
| 100 MB | 5k | 5,124 | 25.2 | 204× |
| 100 MB | 20k | > 14,400 (4 h cap) | 29.9 | > 481× |

- **Rescan hit the 4-hour cap at 100 MB / 20k.** It stopped after 10.9k of the 19.7k merges on Wikipedia and 18.1k on C source. Its time per merge rises as merging creates millions of distinct pairs, and the pair table then no longer fits in cache.
- **The incremental trainer grows about linearly with corpus size.** At 20k vocab, 1 → 100 MB takes it 0.30 → 29.9 s.
- **It does far less work.** At 100 MB / 5k, the incremental trainer made 3.5 × 10⁸ pair-count updates, against 1.7 × 10¹¹ for rescan, about 490× fewer.
- **With a small vocabulary, the initial build dominates.** At 1k vocab, almost all of the incremental time is the one-pass build (e.g. 9.4 of 9.5 s on 100 MB of C source).

**2. The pair selector matters only once vocabulary is large.**
- **At 1k vocab, all three selectors finish in the same time.**
- **At 20k vocab, the scan selector falls far behind.** It is 8–10× slower than either heap: 302 s against 30–38 s on 100 MB of Wikipedia, because it scans every live pair on each of the 19,744 merges.
- **The two heaps are close.**
  - The indexed heap is 10–20% faster at 100 MB / 20k.
  - The lazy heap is equal or slightly faster on small inputs.
  - Their operation counts are within 5% of each other.
  - The share of the lazy heap's work spent discarding stale entries falls from 26% at 1 MB to 5% at 100 MB (figure `heap_ops.png`).
- **Recommendation:** the indexed heap is the safer default, with a worst-case bound and no unbounded stale entries.

**3. Memory is the price of the incremental design.**
- Its peak memory is about 20–25 bytes per corpus byte: 1.9–2.7 GB at 100 MB.
- Rescan needs about 5–6.5 bytes per corpus byte: 0.5–0.65 GB.
- The difference comes from the linked symbol list and the per-pair occurrence lists (`train_memory_vs_size.png`).
- **Consequence:** above roughly 1 GB of training text on a 32 GB machine, the incremental trainer would need streaming or a compact position encoding.

**4. Text type and repetition change rescan time much more than incremental time.**
- **Rescan** ranges from 168 s to 435 s across the five corpora (10 MB, vocab 5k).
- **The incremental trainer with either heap** stays between 1.9 and 3.0 s.
- **More repetition means fewer distinct pairs.** As synthetic repetition goes from 0% to 90%, the scan selector speeds up from 7.9 s to 2.9 s and rescan from 353 s to 168 s (`text_type.png`).
- **Compression** follows the text: C source and XML reach 0.28 tokens per byte, synthetic text 0.18–0.21.

**5. The chunk cap barely affects training time but changes encoding.**
- **Training:** across caps of 64 / 512 / 4096 / none, training time stays within run-to-run noise. A cap of 64 costs a little compression (0.296 against 0.284 tokens per byte).
- **Encoding:** the naive encoder is faster with short chunks (6.8 MB/s at a cap of 64, against 3.7 at 4096), consistent with its O(L · D) cost per chunk.
- **Most Wikipedia lines are already shorter than 4096 bytes,** so "no cap" behaves like 4096.

**6. The heap encoder is 3–5× faster than the naive encoder.**
- It runs at 11–22 MB/s against 2.3–6.1 MB/s for the naive encoder, with identical output (`encode_throughput.png`).
- The gap widens with vocabulary size and input size. At 100 MB with 20k vocab it is 11.3 against 2.25 MB/s, 5.0×.
- Naive throughput dropped at 100 MB in this run. Heap throughput stayed almost flat.

**7. Running jobs in parallel slowed everything by the same factor.**
- Running the wiki 10 MB / 5k setting alone made every design about 2.0–2.2× faster than in the parallel grid.
- Absolute times above are therefore pessimistic, but the ratios between designs hold.

**Answer to the design question:**
- Train with the incremental trainer and an indexed-heap selector. It is the only design that held up across corpus size, vocabulary size and text type.
- Encode with the heap encoder.
- The cost is about 4× more training memory than the rescan baseline.

## 7. Scope, sources and limitations

**Non-goals:**
- Unicode normalization and pre-tokenization regexes (GPT-style splitting); chunking is newline/length only.
- Neural models.
- Multi-threaded training.

**Sources:**
- R. Sennrich, B. Haddow, A. Birch, "Neural Machine Translation of Rare Words with Subword Units", ACL 2016: the BPE merge algorithm.
- T. Kudo, J. Richardson, "SentencePiece", EMNLP 2018 (demos): background for the tokenizer runtime and model files.

The byte-level variant, the chunk rule, the tie-break rule, all three selectors, the encoders and the file format are this project's own design and implementation. No code was copied, and no tokenizer package is used. Test references are written independently in `tests/`.

**Limitations:**
- Timings come from one machine with jobs running in parallel.
- At 100 MB / 20k, the rescan runs stopped at the 4-hour cap. Those times are lower bounds, so the speedups reported for them are lower bounds too.
- The serial check covers one setting (wiki 10 MB / 5k). The interference factor at other sizes is assumed, not measured.
- The synthetic text has no real morphology.
- Peak RSS includes the corpus and the process baseline, not only the data structures.

## 8. Repository layout

```
include/bpe/   headers (data structures are header-only templates)
src/           library implementation
tools/         bpe_main.cpp - command-line driver
tests/         unit tests, reference trainer, CLI test script
scripts/       prepare_data.py, run_experiments.py, plot_results.py, sanitize.sh, overnight.sh
results/       RESULTS.md, summary CSVs, figures, raw/results.jsonl (raw measurements)
.devcontainer/ GitHub Codespaces definition (16-core, CMake, Ninja, matplotlib)
```

## 9. Team and responsibilities

| Member | Responsibilities |
|---|---|
| Timothy Hutapea | trainers, naive encoder, hash table, heaps, selectors, rescan baseline |
| *(Member 2)* | heap encoder, model file, experiments, integration |
| *(Member 3)* | |
