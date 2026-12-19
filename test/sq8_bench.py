"""Compare raw and SQ8 HNSW on a SIFT prefix in one disposable session."""
import argparse
import io
import json
import statistics
import time
from contextlib import closing

import h5py
import numpy as np
import psycopg2


def exact_neighbors(train, queries, k):
    # The original HDF5 neighbors refer to one million rows, not this prefix.
    # SIFT coordinates are small integers, so these FP64 distances are exact.
    base = train.astype(np.float64)
    norms = np.einsum("ij,ij->i", base, base)
    result = []
    for start in range(0, len(queries), 64):
        batch = queries[start : start + 64].astype(np.float64)
        distances = norms - 2.0 * (batch @ base.T)  # query norm cancels
        # Stable sort breaks exact ties by zero-based row ID.
        result.extend(set(ids) for ids in np.argsort(distances, kind="stable")[:, :k])
    return result


def vector_text(row):
    return "[" + ",".join(format(x, ".9g") for x in row) + "]"


def measure(cur, queries, truth, k, runs, compressed):
    statement = "SELECT id FROM sq8_demo ORDER BY v <-> %s::vector LIMIT %s"
    cur.execute("EXPLAIN (FORMAT JSON) " + statement, (queries[0], k))
    if '"sq8_demo_hnsw"' not in json.dumps(cur.fetchone()[0]):
        raise RuntimeError("query plan did not use sq8_demo_hnsw")

    modes = ["full", "quantized"] if compressed else ["raw"]
    results = {mode: [] for mode in modes}
    for r in range(runs):
        for mode in modes[:: 1 if r % 2 == 0 else -1]:
            cur.execute("SET LOCAL hnsw.sq8_full_query = %s", (mode != "quantized",))
            for query in queries[:50]:
                cur.execute(statement, (query, k))
                cur.fetchall()
            rows = []
            start = time.perf_counter()
            for query in queries:
                cur.execute(statement, (query, k))
                rows.append(cur.fetchall())
            seconds = time.perf_counter() - start
            if any(len(row) != k for row in rows):
                raise RuntimeError("incomplete top-k result")
            hits = sum(len(expected.intersection(i for i, in row))
                       for expected, row in zip(truth, rows))
            results[mode].append({"qps": round(len(queries) / seconds, 1),
                                  "recall_at_10": hits / (k * len(queries))})
    for mode, samples in results.items():
        results[mode] = {"runs": samples,
                         "median_qps": statistics.median(s["qps"] for s in samples)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sift", help="ANN Benchmarks sift-128-euclidean.hdf5")
    parser.add_argument("--rows", type=int, default=20000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    k = 10
    with h5py.File(args.sift, "r") as data:
        if not (k <= args.rows <= len(data["train"]) and
                1 <= args.queries <= len(data["test"]) and args.runs >= 1):
            parser.error("invalid row, query or run count")
        train = data["train"][:args.rows]
        tests = data["test"][:args.queries]
        if train.shape[1:] != (128,) or tests.shape[1:] != (128,):
            parser.error("expected 128-dimensional SIFT data")
    truth = exact_neighbors(train, tests, k)
    queries = [vector_text(q) for q in tests]
    report = {"rows": len(train), "queries": len(tests), "dim": 128,
              "m": 12, "ef_construction": 60, "ef_search": 80, "k": k}

    # libpq reads PGHOST / PGPORT / PGUSER / PGDATABASE. Rollback on close.
    with closing(psycopg2.connect("")) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE sq8_demo (id int, v vector(128)) ON COMMIT DROP")
        cur.execute("ALTER TABLE sq8_demo ALTER COLUMN v SET STORAGE PLAIN")
        cur.execute("SELECT version(), current_setting('hnsw.sq8_kernel')")
        report["server"], report["kernel"] = cur.fetchone()
        for start in range(0, len(train), 1000):
            buf = io.StringIO()
            for idx, row in enumerate(train[start : start + 1000], start):
                buf.write(f"{idx}\t{vector_text(row)}\n")
            buf.seek(0)
            cur.copy_expert("COPY pg_temp.sq8_demo (id, v) FROM STDIN", buf)
        cur.execute("ANALYZE pg_temp.sq8_demo")
        cur.execute("SET LOCAL maintenance_work_mem = '256MB'")
        cur.execute("SET LOCAL max_parallel_maintenance_workers = 0")
        cur.execute("SET LOCAL enable_seqscan = off")
        cur.execute("SET LOCAL hnsw.ef_search = 80")
        cur.execute("SET LOCAL hnsw.iterative_scan = off")
        for policy in ("off", "on"):
            start = time.perf_counter()
            cur.execute("CREATE INDEX sq8_demo_hnsw ON pg_temp.sq8_demo "
                        "USING hnsw (v vector_l2_ops) "
                        "WITH (m=12, ef_construction=60, sq8=%s)", (policy,))
            build_seconds = time.perf_counter() - start
            cur.execute("SELECT pg_relation_size('pg_temp.sq8_demo_hnsw')")
            report[policy] = {"index_bytes": cur.fetchone()[0],
                              "build_seconds": round(build_seconds, 3),
                              "queries": measure(cur, queries, truth, k, args.runs, policy == "on")}
            cur.execute("DROP INDEX pg_temp.sq8_demo_hnsw")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
