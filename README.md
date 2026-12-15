# hnswlite

HNSW approximate nearest-neighbor search implemented from the
[paper](https://arxiv.org/abs/1603.09320) in header-only C++20, with SIMD
distance kernels and Python bindings.

Built to understand the algorithm properly, not to beat hnswlib — the goal is
readable code that still lands on the same recall/QPS curve family as the
production libraries (see the benchmark, run it yourself).

## What's inside

- **`include/hnswlite/hnsw.hpp`** — the index. Design choices that matter:
  - Vectors live in one contiguous `float` buffer; level-0 adjacency (the hot
    path — every query terminates there) is a single flat array with fixed
    stride, so search is array walks, not pointer chasing. Upper levels are
    nested vectors (cold path: with M=16, ~6% of nodes have any).
  - Visited tracking is an epoch-stamped array — O(1) reset per query instead
    of clearing a hash set.
  - Neighbor selection uses the paper's diversity heuristic (Algorithm 4),
    which is what keeps recall high on clustered data.
- **`include/hnswlite/distance.hpp`** — AVX2 L2 / inner-product kernels with
  FMA and scalar tail handling; scalar fallback when AVX2 isn't available.
- **`bindings/`** — pybind11 module, numpy in / numpy out.
- **`tests/`** — Catch2 (9 cases): recall vs. brute force, save/load
  roundtrip, rejection of corrupt/truncated index files, SIMD-vs-scalar
  agreement (on a dimension that exercises the tail path). `tests/python/`
  covers the bindings with pytest (shape/k validation, dtype casting,
  padding when k > size, persistence).
- **Index file format** — magic + version header, so loading a wrong or
  truncated file raises instead of reading garbage.

## Limitations (known, deliberate for v1)

- Single-threaded. Concurrent queries need per-query visited tables; that and
  a build-time lock are the v2 roadmap.
- No deletions, no metadata filtering, no quantization (int8 distance mode is
  the planned first extension).
- `InnerProduct` metric assumes normalized vectors if you want cosine.

## Build & test (Linux / WSL)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Python

```bash
pip install .          # builds the extension via scikit-build-core

python - <<'EOF'
import numpy as np, hnswlite
data = np.random.randn(100_000, 64).astype(np.float32)
idx = hnswlite.Index(dim=64, M=16, ef_construction=200)
idx.add_items(data)
ids, dists = idx.search(data[:3], k=10, ef_search=64)
print(ids)
EOF

pip install pytest && pytest tests/python
```

## Benchmark

```bash
pip install hnswlib faiss-cpu matplotlib   # comparison targets (optional)
python bench/bench.py --n 100000 --dim 64
```

| system | ef_search | recall@10 | QPS |
|---|---|---|---|
| hnswlite | 64 | 0.607 | 5,340 |
| hnswlib | 64 | 0.605 | 6,144 |
| faiss-HNSW | 64 | 0.609 | 5,766 |
| hnswlite | 256 | 0.890 | 1,403 |
| hnswlib | 256 | 0.890 | 1,676 |
| faiss-HNSW | 256 | 0.875 | 1,373 |

Hardware: AMD Ryzen 7 250 (2 vCPUs exposed to a Linux VM), single thread for
all three libraries. n=100,000, dim=64, 500 queries, M=16, ef_construction=200,
i.i.d. Gaussian data (a hard case for any graph index: no cluster structure,
hence the modest recall at low ef). Full sweep (raw output in
`bench/results/bench_n100k_dim64.txt`):

![recall vs QPS](bench/results/curve.png)

Takeaway: recall tracks hnswlib to within 0.003 at every ef, at roughly
84–97% of its single-thread QPS; the gap is hnswlib's prefetching and
memory-layout tricks, which are deliberately left out for readability.
