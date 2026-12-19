# PolarDB × pgvector · HNSW Performance Tuning

[简体中文](README.md) · **English**　｜　[Finals rules](ROUND2/README.md) · [Local testing](test/README.md) · [Core implementation](polardb/external/pgvector/src/hnswutils.c)

How quickly can PolarDB for PostgreSQL build an HNSW index over 10 million vectors while meeting a minimum recall target? By changing how pgvector stores vectors, computes distances and traverses the graph, we **cut build time from 10 min 35 s to 4 min 47 s** and reached **2,945 queries per second** at recall above 0.85.

PolarDB Database Innovation Design Competition · **National Merit Award (全国优胜奖), 19th in the finals** · 3,534 teams entered the competition.

## Post-competition build

[Run the SQ8 comparison](test/SQ8.md) · [Distance kernels](polardb/external/pgvector/src/hnswsq8.c) · [Regression checks](test/sq8_check.sql)

On a public SIFT subset (20,000 rows and 1,000 queries), SQ8 reduced index size from **15.63 to 7.51 MiB** against an uncompressed HNSW index in this build. Retaining the original query precision recovered **0.14 percentage points of Recall@10** on the same compressed graph in each of two builds. The competition figures below describe the historical submission.

> **Upgrade** · The new disk layout restores ten heap TIDs per node. Stop old sessions and run `REINDEX INDEX index_name` for each existing HNSW index in an isolated test installation before using it. Do not mix binaries. The table data is unchanged.

## Finals results

| Metric | Baseline pgvector | Tuned build | Change |
| :--- | ---: | ---: | ---: |
| Build time | 635,156 ms | **286,979 ms** | −54.8% (2.21× speedup) |
| Peak qualifying QPS | 2,709 | **2,945** | +8.7% |
| Index size | 6,010 MB | **3,962 MB** | −34.1% |

The [finals protocol](ROUND2/README.md) measures build time from the start of data import through index completion. The benchmark sweeps search settings and selects the highest QPS among runs with **recall > 0.85**.

- **Dataset** — A private sample of Text-to-Image 1B with 10 million 200-dimensional FP32 vectors and 10,000 queries.
- **Environment** — The database container had 8 cores and 32 GB of RAM. The load generator had 8 cores and 8 GB. The competition build targeted AVX-512.
- **Settings recorded by the team** — `m = 12`, `ef_construction = 60`, `ef_search ≈ 81–87`.

> The figures come from the team's competition records. The [configuration template](ROUND2/config/config.conf) points to the competition baseline with `m = 20` and `ef_construction = 200`. Running it unchanged will not reproduce the best submission.

## Performance trade-offs

**Why did a 74% reduction in vector payload shrink the index by 34.1%?** A 200-dimensional FP32 vector takes 800 bytes for its coordinates. SQ8 stores one byte per dimension plus two 4-byte floats for scale and bias, bringing the payload to 208 bytes. Graph edges, tuple headers and page metadata still take up space.

Each row compares one step with the preceding build. Prefetching illustrates why we tracked both metrics. It reduced build time but also lowered query throughput.

| Change | Build time | QPS |
| :--- | ---: | ---: |
| Loop unrolling and SIMD for L2 distance | −6.63% | −2.57% |
| Compiler and linker tuning, including LTO | −32.55% | +9.07% |
| Neighbor prefetching | −13.84% | −4.02% |
| SQ8 scalar quantization | −12.59% | +6.96% |
| Optimistic reads with adjacency list version checks | −1.91% | −1.68% |
| Early termination and hot path cleanup | −2.89% | +1.34% |

## Code walkthrough

Follow a vector from insertion to search in [hnswutils.c](polardb/external/pgvector/src/hnswutils.c).

1. **Store** — `sq8=auto` compresses eligible L2 values only when it saves aligned tuple space. The metapage records the format for inserts, scans and vacuum.
2. **Compare** — [hnswsq8.c](polardb/external/pgvector/src/hnswsq8.c) selects a scalar, AVX2 or AVX-512 kernel at load time. Full-precision queries are the default. `SET hnsw.sq8_full_query = off` switches to quantized queries without rebuilding.
3. **Traverse** — Serial builds read private neighbor lists directly. Parallel builds copy live entries under a shared lock. Iterative scans count visited candidates to honor the scan budget.

## Local benchmark

This example uses the public 128-dimensional SIFT dataset to exercise the benchmark. The finals sample is private. Hardware, dimensionality and data distribution all affect the results.

**Prerequisites** — The extension no longer requires a globally enabled AVX-512 target. The [short benchmark](test/SQ8.md) uses a disposable PostgreSQL or PolarDB installation. The original competition container workflow follows.


### 1. Prepare the development environment

```bash
git clone https://github.com/kkkkikun/polardb-pgvector-tuning.git
cd polardb-pgvector-tuning
docker pull registry.cn-hangzhou.aliyuncs.com/polardb_pg/polardb_pg_devel:ubuntu24.04
```

Continue at step 2 of the Docker section in the [local guide](test/README.md) (Chinese). Mount this checkout at `/home/postgres/polardb_competition_2025` in the container. In an isolated test environment, install `psycopg2`, `numpy` and `h5py` in a Python virtual environment. From `polardb/`, run `bash build.sh --port=5432 --prefix="$HOME"` using the supplied [build script](polardb/build.sh). Complete the database setup, put the installed PostgreSQL binaries on your PATH and return to the repository root inside the container.

### 2. Load data, build the index and run queries

This example assumes the local `postgres` database accepts connections from the `postgres` user and that `sift_demo` does not exist. The scripts expect an [ANN Benchmarks](https://github.com/erikbern/ann-benchmarks) HDF5 file.

```bash
set -e
cd test
data=sift-128-euclidean.hdf5
wget -nc "https://ann-benchmarks.com/$data"

psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U postgres -d postgres <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE sift_demo (id bigint PRIMARY KEY, embedding vector(128));
ALTER TABLE sift_demo ALTER COLUMN embedding SET STORAGE PLAIN;
SQL

python3 load.py --filename "$data" --tablename sift_demo

psql -X -v ON_ERROR_STOP=1 -h 127.0.0.1 -U postgres -d postgres <<'SQL'
\timing on
CREATE INDEX sift_demo_hnsw ON sift_demo USING hnsw (embedding vector_l2_ops)
  WITH (m = 12, ef_construction = 60);
ANALYZE sift_demo;
SELECT pg_size_pretty(pg_relation_size('sift_demo_hnsw'));
SQL

for ef in 40 60 80 100 120; do
  python3 query.py --hdf5_file "$data" --table_name sift_demo \
    --metric l2 --k 10 --workers 8 --pgvector_hnsw_ef_search "$ef"
done
```

For a fair comparison, keep the data, hardware, concurrency and warm-up procedure fixed. Record recall and QPS for each run and discard points at or below 0.85 recall. The `\timing` output measures index creation separately. Include the time spent in [load.py](test/load.py) to match the competition's build metric. See [query.py](test/query.py) for the query and recall calculations.

## Project details

- **Team** — 静以修身 (1321481) · Ordos Institute of Technology · Yongfeng Wei (魏永峰) and Chen Jingru (陈静茹)
- **Best submission** — [Original Gitee repository](https://gitee.com/mikupromax/polardb_competition_2025) · `17c0ee0c718aa88d767bb148294863b1b087e64e`
- **Development** — The team profiled hot paths with `perf` and used Claude Code CLI to help interpret samples, prototype changes and refine the implementation.
- **Contact** — [Blog](https://blog.kkkkikun.dpdns.org) · [Email](mailto:3581957503@qq.com)

This project builds on [PolarDB for PostgreSQL](https://github.com/ApsaraDB/PolarDB-for-PostgreSQL/tree/polardb-competition-2025) and [pgvector](https://github.com/pgvector/pgvector). See the [PolarDB copyright notice](polardb/COPYRIGHT) and [pgvector license](polardb/external/pgvector/LICENSE) for redistribution terms.
