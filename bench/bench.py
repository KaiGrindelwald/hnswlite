"""Recall@10 vs QPS benchmark: hnswlite against brute force ground truth,
and against hnswlib / faiss if installed (pip install hnswlib faiss-cpu).

    python bench/bench.py --n 100000 --dim 64 --queries 500

Sweeps ef_search to trace the recall/QPS curve; prints a table and writes
bench/results/curve.png if matplotlib is available. For README numbers use
--n 1000000 on a quiet machine and report the hardware.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def ground_truth(data: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact top-k by blocked brute force (memory-friendly)."""
    out = np.empty((len(queries), k), dtype=np.int64)
    data_sq = (data * data).sum(1)
    for i in range(0, len(queries), 100):
        q = queries[i:i + 100]
        # ||q-x||^2 = ||q||^2 - 2 q.x + ||x||^2  (avoids a [100, n, dim] temporary)
        d = (q * q).sum(1)[:, None] - 2.0 * (q @ data.T) + data_sq[None, :]
        out[i:i + 100] = np.argpartition(d, k, axis=1)[:, :k]
        # argpartition doesn't sort within the top-k; sort those k now
        rows = np.arange(len(q))[:, None]
        order = np.argsort(d[rows, out[i:i + 100]], axis=1)
        out[i:i + 100] = out[i:i + 100][rows, order]
    return out


def recall_at_k(pred: np.ndarray, truth: np.ndarray) -> float:
    hits = sum(len(set(p) & set(t)) for p, t in zip(pred, truth))
    return hits / truth.size


def bench_hnswlite(data, queries, truth, k, ef_values):
    import hnswlite
    idx = hnswlite.Index(dim=data.shape[1], M=16, ef_construction=200)
    t0 = time.perf_counter()
    idx.add_items(data)
    build_s = time.perf_counter() - t0
    rows = []
    for ef in ef_values:
        t0 = time.perf_counter()
        ids, _ = idx.search(queries, k=k, ef_search=ef)
        dt = time.perf_counter() - t0
        rows.append(("hnswlite", ef, recall_at_k(ids, truth), len(queries) / dt))
    return build_s, rows


def bench_hnswlib(data, queries, truth, k, ef_values):
    try:
        import hnswlib
    except ImportError:
        return None, []
    idx = hnswlib.Index(space="l2", dim=data.shape[1])
    idx.init_index(max_elements=len(data), M=16, ef_construction=200)
    idx.set_num_threads(1)  # hnswlite is single-threaded; compare like for like
    t0 = time.perf_counter()
    idx.add_items(data)
    build_s = time.perf_counter() - t0
    rows = []
    for ef in ef_values:
        idx.set_ef(ef)
        t0 = time.perf_counter()
        ids, _ = idx.knn_query(queries, k=k)
        dt = time.perf_counter() - t0
        rows.append(("hnswlib", ef, recall_at_k(ids, truth), len(queries) / dt))
    return build_s, rows


def bench_faiss(data, queries, truth, k, ef_values):
    try:
        import faiss
    except ImportError:
        return None, []
    faiss.omp_set_num_threads(1)  # hnswlite is single-threaded; compare like for like
    idx = faiss.IndexHNSWFlat(data.shape[1], 16)
    idx.hnsw.efConstruction = 200
    t0 = time.perf_counter()
    idx.add(data)
    build_s = time.perf_counter() - t0
    rows = []
    for ef in ef_values:
        idx.hnsw.efSearch = ef
        t0 = time.perf_counter()
        _, ids = idx.search(queries, k)
        dt = time.perf_counter() - t0
        rows.append(("faiss-hnsw", ef, recall_at_k(ids, truth), len(queries) / dt))
    return build_s, rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data = rng.standard_normal((args.n, args.dim), dtype=np.float32)
    queries = rng.standard_normal((args.queries, args.dim), dtype=np.float32)

    print(f"computing ground truth for {args.queries} queries over {args.n} vectors...")
    truth = ground_truth(data, queries, args.k)

    ef_values = [16, 32, 64, 128, 256]
    all_rows = []
    for name, fn in [("hnswlite", bench_hnswlite), ("hnswlib", bench_hnswlib),
                     ("faiss", bench_faiss)]:
        build_s, rows = fn(data, queries, truth, args.k, ef_values)
        if build_s is not None:
            print(f"{name}: build {build_s:.1f}s")
            all_rows.extend(rows)
        else:
            print(f"{name}: not installed, skipping")

    print(f"\n{'system':<12}{'ef':>6}{'recall@10':>12}{'QPS':>12}")
    for system, ef, rec, qps in all_rows:
        print(f"{system:<12}{ef:>6}{rec:>12.4f}{qps:>12.0f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 5))
        for system in {r[0] for r in all_rows}:
            pts = sorted((r[2], r[3]) for r in all_rows if r[0] == system)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=system)
        ax.set_xlabel("recall@10")
        ax.set_ylabel("QPS")
        ax.set_yscale("log")
        ax.set_title(f"n={args.n}, dim={args.dim}")
        ax.legend()
        out = Path(__file__).parent / "results"
        out.mkdir(exist_ok=True)
        fig.savefig(out / "curve.png", dpi=150, bbox_inches="tight")
        print(f"\nplot -> {out / 'curve.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
