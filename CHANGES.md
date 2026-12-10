# Changes in this drop (hnswlite)

Source: your local `Desktop/College/projects/hnswlite` (not yet on GitHub). Target: a new public repo `KaiGrindelwald/hnswlite`.

Verified here: CMake Release build, 9/9 Catch2 cases, 8/8 pytest binding tests, and a 20k-vector benchmark re-run. Recall still matches hnswlib after the changes.

- `.gitignore` excluded `bench/results/`, so the README's benchmark plot and raw numbers would never have been pushed. That line is removed.
- Index file format now starts with a magic number and a format version, and every read is checked. Loading a wrong or truncated file used to read garbage into the graph silently; it now throws. There are two new Catch2 tests for this. Old `.bin` files saved before this change will not load; rebuild them.
- Added the missing `<cmath>` include (`std::log`) in `hnsw.hpp`, and `<limits>`/`<string>` in the bindings. These only compiled before through transitive includes.
- Bindings: `k=0` now raises instead of returning empty arrays, and `len(index)` works.
- New `tests/python/test_bindings.py` (recall vs brute force, validation, dtype casting, padding when k > size, save/load, garbage file). CI runs it.
- README: test inventory, embedded benchmark plot, and a takeaway line with the measured hnswlib gap (84–97% of its QPS at equal recall).
