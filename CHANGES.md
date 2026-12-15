# Polish pass 2 (Dec 2026)

Verified here: CMake Release build with -Wall -Wextra (no warnings), 12/12 Catch2 cases (3 new), 9/9 pytest binding tests (1 new).

- **Loader hardening.** `load()` checked the magic and version, but a file that passed them could still carry
  out-of-range neighbor ids (out-of-bounds reads during search: undefined behaviour) or a forged node count
  (multi-terabyte allocation, `std::bad_alloc`). Every field is now validated before it sizes an allocation or
  indexes an array: dim/M sanity, max level ≤ 64, node count bounded by the file size, entry point < n, per-node
  level ≤ max level, degree ≤ Mmax per layer, every neighbor id < n. Two new tests corrupt a real file
  (a neighbor id; the node count) and require a `runtime_error`; both crashed or misbehaved before.
- **Constructor validation.** `M < 2` made the level multiplier `1/ln M` infinite and `random_level()` cast
  infinity to `int` (UB); `dim == 0` produced a useless index. Both now throw `std::invalid_argument`
  (`ValueError` in Python).
- README: restored the "built to understand the algorithm, not to beat hnswlib" framing from your local copy.

## Likely interview questions
1. Why a flat level-0 array but nested vectors above? (every query ends at level 0; ~1/M of nodes have upper links)
2. What does the diversity heuristic buy you over "M nearest"? (connectivity across clusters → recall on clustered data)
3. Why is it not thread-safe, and what would you change? (shared `VisitedTable`; per-query tables or a pool)
4. Where does the 3–16% QPS gap to hnswlib come from? (software prefetch of neighbor vectors, memory layout of links + data)
5. How would you support deletes? (tombstones + periodic repair, as hnswlib does)

# Changes in this drop (hnswlite)

Source: your local `Desktop/College/projects/hnswlite` (not yet on GitHub). Target: a new public repo `KaiGrindelwald/hnswlite`.

Verified here: CMake Release build, 9/9 Catch2 cases, 8/8 pytest binding tests, and a 20k-vector benchmark re-run. Recall still matches hnswlib after the changes.

- `.gitignore` excluded `bench/results/`, so the README's benchmark plot and raw numbers would never have been pushed. That line is removed.
- Index file format now starts with a magic number and a format version, and every read is checked. Loading a wrong or truncated file used to read garbage into the graph silently; it now throws. There are two new Catch2 tests for this. Old `.bin` files saved before this change will not load; rebuild them.
- Added the missing `<cmath>` include (`std::log`) in `hnsw.hpp`, and `<limits>`/`<string>` in the bindings. These only compiled before through transitive includes.
- Bindings: `k=0` now raises instead of returning empty arrays, and `len(index)` works.
- New `tests/python/test_bindings.py` (recall vs brute force, validation, dtype casting, padding when k > size, save/load, garbage file). CI runs it.
- README: test inventory, embedded benchmark plot, and a takeaway line with the measured hnswlib gap (84–97% of its QPS at equal recall).
