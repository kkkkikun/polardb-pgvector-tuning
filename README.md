# PolarDB × pgvector · HNSW 性能优化

**简体中文** · [English](README.en.md)　｜　[决赛规则](ROUND2/README.md) · [本地测试](test/README.md) · [核心实现](polardb/external/pgvector/src/hnswutils.c)

在 PolarDB for PostgreSQL 中，如何让 HNSW 更快地构建千万级向量索引，同时满足查询召回率要求？我们从 pgvector 的索引写入、距离计算和邻居遍历入手，在决赛评测中将**构建耗时从 10 分 35 秒缩短到 4 分 47 秒**，并在 Recall > 0.85 时达到 **2,945 QPS**。

全国大学生计算机系统能力大赛 · PolarDB 数据库创新设计赛 · **全国优胜奖，决赛第 19 名**（赛事共 3,534 支队伍）

## 赛后版本与公开复测

[复现实验与原始数据](test/SQ8.md) · [距离计算源码](polardb/external/pgvector/src/hnswsq8.c) · [专项回归](test/sq8_check.sql)

在公开 SIFT 子集的 2 万条向量、1,000 条查询上，本版本开启 SQ8 后，索引从 **15.63 MiB 缩至 7.51 MiB**。在同一张压缩图上保留查询原精度，两次独立建图的 Recall@10 均比压缩查询提高 **0.14 个百分点**。下方决赛成绩来自历史参赛版本。

> **升级提示**　新格式恢复每个节点最多 10 个堆元组指针。请在隔离测试环境停止旧会话，更换扩展后对每个已有 HNSW 索引执行 `REINDEX INDEX 索引名`，避免混用新旧二进制。无需修改原表数据。

## 决赛成绩

| 指标 | 原始 pgvector | 优化版本 | 变化 |
| :--- | ---: | ---: | ---: |
| 构建耗时 | 635,156 ms | **286,979 ms** | −54.8%（2.21×） |
| 最高合格 QPS | 2,709 | **2,945** | +8.7% |
| 索引大小 | 6,010 MB | **3,962 MB** | −34.1% |

[决赛规则](ROUND2/README.md)将构建耗时定义为从数据导入到索引构建完成的时间。查询阶段扫描多组参数，只取 **Recall > 0.85** 的最高 QPS。

- **数据集**　从 Text-to-Image 1B 随机抽取的私有样本，含 1,000 万条 200 维 FP32 向量和 1 万条查询。
- **评测环境**　数据库容器 8 核、32 GB，压测容器 8 核、8 GB。参赛版本针对 AVX-512 编译。
- **团队记录的参数**　`m = 12`、`ef_construction = 60`、`ef_search ≈ 81–87`。

> 表中数据来自团队的比赛记录。[配置模板](ROUND2/config/config.conf)指向赛事基线，使用 `m = 20`、`ef_construction = 200`。直接运行模板无法重现最佳提交。

## 优化取舍

**为什么索引缩小了 34.1%，而向量载荷能缩小 74%？** 200 维 FP32 向量的坐标占 800 字节。SQ8 为每维保存一个字节，再为整条向量保存两个 4 字节浮点数（缩放系数和偏移量），合计 208 字节。索引还要存储图的邻接关系、元组头和页面元数据。

团队逐步加入优化时记录了以下变化。每行都与上一步比较，负数表示相应指标下降。预取缩短了构建时间，却降低了查询吞吐，因此需要同时观察两项指标。

| 改动 | 构建耗时 | QPS |
| :--- | ---: | ---: |
| L2 距离循环展开与 SIMD | −6.63% | −2.57% |
| 编译与链接优化（含 LTO） | −32.55% | +9.07% |
| 邻居预取 | −13.84% | −4.02% |
| SQ8 标量量化 | −12.59% | +6.96% |
| 邻接表版本校验与乐观读取 | −1.91% | −1.68% |
| 提前终止与热路径精简 | −2.89% | +1.34% |

## 源码导读

沿着一条向量从写入索引到参与搜索的路径阅读 [hnswutils.c](polardb/external/pgvector/src/hnswutils.c)。

1. **写入**　`sq8=auto` 仅在 L2 向量量化后能节省对齐后的元组空间时启用。元数据页记录实际格式，插入、查询和 VACUUM 都按该格式处理。
2. **计算距离**　[hnswsq8.c](polardb/external/pgvector/src/hnswsq8.c) 在加载时选择标量、AVX2 或 AVX-512 实现。查询默认保留原精度，可执行 `SET hnsw.sq8_full_query = off` 切换到量化查询，不用重建索引。
3. **遍历邻居**　串行构建直接读取私有邻接表，并行构建在共享锁内复制有效邻居。迭代扫描统计已访问候选数，以遵守扫描上限。

## 本地测试

以下示例使用公开的 128 维 SIFT 数据集验证测试流程。决赛样本未公开，硬件、维度和数据分布都会影响结果。

**环境要求**　扩展已移除全局 AVX-512 编译要求。建议先在独立的 PostgreSQL 或 PolarDB 实例上运行[小规模复测](test/SQ8.md)。以下保留赛事容器流程。


### 1. 准备开发环境

```bash
git clone https://github.com/kkkkikun/polardb-pgvector-tuning.git
cd polardb-pgvector-tuning
docker pull registry.cn-hangzhou.aliyuncs.com/polardb_pg/polardb_pg_devel:ubuntu24.04
```

从[本地测试指南](test/README.md)的“拉取镜像并运行容器”第 2 步继续，将当前仓库挂载到容器内的 `/home/postgres/polardb_competition_2025`。在独立测试环境中安装 Python 依赖，使用 [build.sh](polardb/build.sh) 编译并启动数据库。完成数据库配置后，回到容器内的仓库根目录。

### 2. 导入数据、建索引并测试

以下命令假设本地测试库 `postgres` 允许用户 `postgres` 连接，且表 `sift_demo` 尚不存在。脚本使用 [ANN Benchmarks](https://github.com/erikbern/ann-benchmarks) 格式的 HDF5 文件。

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

对比两个版本时，固定数据、硬件、并发数和预热方式。记录每轮 Recall 与 QPS，过滤掉 Recall ≤ 0.85 的结果。上面的 `\timing` 单独显示建索引耗时，按比赛口径计时还需包含 [load.py](test/load.py) 的导入时间。查询与召回率计算见 [query.py](test/query.py)。

## 项目信息

- **队伍**　静以修身（1321481）· 鄂尔多斯应用技术学院 · 魏永峰、陈静茹
- **最佳提交**　[原始 Gitee 仓库](https://gitee.com/mikupromax/polardb_competition_2025) · `17c0ee0c718aa88d767bb148294863b1b087e64e`
- **开发过程**　团队使用 `perf` 分析热点，借助 Claude Code CLI 辅助解读采样结果、编写原型和迭代实现。
- **联系**　[博客](https://blog.kkkkikun.dpdns.org) · [邮箱](mailto:3581957503@qq.com)

本项目基于 [PolarDB for PostgreSQL](https://github.com/ApsaraDB/PolarDB-for-PostgreSQL/tree/polardb-competition-2025) 和 [pgvector](https://github.com/pgvector/pgvector)。使用或分发代码时请参阅 [PolarDB 版权声明](polardb/COPYRIGHT) 和 [pgvector 许可证](polardb/external/pgvector/LICENSE)。
