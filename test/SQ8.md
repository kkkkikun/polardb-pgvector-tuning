# SQ8 索引与查询精度的独立对照

这个实验回答两个问题。压缩索引能省多少空间？图不变时，保留查询向量的原精度能找回多少近邻？

## 结果

内核提交 [493338c](https://github.com/kkkkikun/polardb-pgvector-tuning/commit/493338c0702ccf1c5ab797b83fed6e3c6b721bac)，PolarDB 15.14.5.0，Linux x86-64，Xeon Platinum 8573C，GCC 14.2，AVX-512 路径。单客户端通过本地 Unix socket 访问临时表。每次实验独立建图，斜杠两侧依次为[第一次](results/polar-sift.json)和[第二次](results/polar-sift-repeat.json)的实测值。

| 索引 | 查询 | 索引大小 | Recall@10 | QPS 中位数 |
| --- | --- | ---: | ---: | ---: |
| 原精度 | 原精度 | 15.63 MiB | 99.56% / 99.68% | 762.6 / 742.5 |
| SQ8 | SQ8 | 7.51 MiB | 99.04% / 98.92% | 2,123.3 / 1,504.3 |
| SQ8 | 原精度 | 7.51 MiB | 99.18% / 99.06% | 2,141.1 / 1,617.6 |

- **索引体积**　同一代码版本、同一组参数，切换 `sq8=off` 和 `sq8=on`，索引从 16,392,192 字节减到 7,872,512 字节，减少 51.97%。这个对照包含图节点和邻接表开销。
- **查询精度**　后两行共用索引，在每次构建的 10,000 个目标近邻中，原精度查询都多命中 14 个。与未量化索引相比，仍损失 0.38 和 0.62 个百分点。SQ8 只压缩索引副本，保留查询精度无法恢复索引量化时丢失的信息。
- **性能边界**　每种配置各跑三轮，计入客户端 SQL 往返与结果接收。机器负载和 HNSW 随机建图都会影响结果。临时表不记录常规表的 WAL，JSON 中的建索引耗时不含导入。这些数据不能外推到千万级私有决赛集，也不能据此认定两种查询路径有稳定的吞吐差异。

## 如何复测

使用单独的测试实例和与之匹配的开发头文件。以下命令假定 `pg_config`、`psql` 都来自该实例，安装目录可写，且 `PGHOST`、`PGPORT`、`PGUSER`、`PGDATABASE` 已指向空测试库。若从 GitHub 获取代码，请切到本分支后在仓库根目录执行。

```sh
set -eu
ext=polardb/external/pgvector
make -C "$ext" USE_PGXS=1 clean
make -C "$ext" USE_PGXS=1 -j2
make -C "$ext" USE_PGXS=1 install
psql -X -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION vector'
psql -X -f test/sq8_check.sql

python3 -m venv pg-venv
pg-venv/bin/python -m pip install numpy h5py psycopg2-binary
file=sift-128-euclidean.hdf5
curl -fL "https://ann-benchmarks.com/$file" -o "$file"
echo "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984  $file" | sha256sum -c -
OPENBLAS_NUM_THREADS=1 pg-venv/bin/python test/sq8_bench.py "$file"
```

脚本从 [ANN Benchmarks](https://github.com/erikbern/ann-benchmarks) 的 SIFT-128 数据读取前 20,000 条训练向量和前 1,000 条测试向量。完整数据集的近邻标签不适用于截取的子集，脚本用 FP64 全量计算子集内真实近邻，等距时按行号先后取前 10。固定 `m=12`、`ef_construction=60`、`ef_search=80`，禁用并行建图，检查执行计划，用 50 条查询预热，每轮交替两种 SQ8 查询的执行顺序。运行完毕连接关闭，临时表随之清理。

## 兼容性与回归

- **升级**　旧竞赛分支使用单 TID 布局。新格式恢复每节点最多 10 个 TID，使用独立的格式标记。先在隔离副本验证，停用旧会话、安装新扩展后，使用新连接对已有 HNSW 索引逐个执行 `REINDEX INDEX schema_name.index_name`。不可混用旧库文件。已验证旧索引会提示重建，重建后可检索。
- **存储**　默认 `sq8=auto` 只压缩能减少对齐后元组大小的 `vector_l2_ops` 和 `halfvec_l2_ops`。强制 `sq8=on` 会拒绝其他算子类。`ALTER INDEX ... SET (sq8=off)` 在重建后生效。`SET hnsw.sq8_full_query = off` 只切换本会话的搜索精度。
- **指令集**　首次加载扩展后用 `SHOW hnsw.sq8_kernel` 查看实际路径。在同一台支持 AVX-512 的主机上，分别用默认编译、`PG_CPPFLAGS=-DSQ8_NO_AVX512`、`PG_CPPFLAGS=-DDISABLE_DISPATCH` 三套独立 PostgreSQL 安装验证了 AVX-512、AVX2 和标量路径。未在三种物理 CPU 上分别测试。
- **基础回归**　PostgreSQL 15.14 与 PolarDB 15.14.5.0 均通过 `make -C polardb/external/pgvector USE_PGXS=1 installcheck` 的全部 14 项。该命令会重建回归测试库，只在测试实例使用。[专项 SQL](sq8_check.sql) 另外覆盖两种类型、13 种维度、常量、查询维度不匹配、索引重建及不支持的算子类。
- **可靠性**　在 PostgreSQL 15.14 上选跑原仓库 TAP 套件中的 010、015、023、027、031、043，共 6 个文件、58 个断言通过。010 使用真实主备实例进行 31 次比较。原版 `ce8ec43` 的 010 备库读取索引第 0 页失败，015 重复向量只返回 1 条，043 扫描预算的三个上限断言失败。测试预期均保持原样。
