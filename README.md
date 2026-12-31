# 大数据处理视角下的生成式推荐核心代码（GenRec-BigData）

本仓库为研究生课程《大数据处理（47081203C02）》综述报告 **《大数据处理视角下的生成式推荐技术综述：从语义离散索引、规模扩展到可信在线服务》** 的配套核心实现，涵盖从交互日志流批 ETL、语义离散索引（Semantic ID）、自回归与并行生成推荐模型、前缀树在线约束解码到可信性联合审计的端到端核心代码。

---

## 1. 目录结构与综述章节映射

```text
GenRec_BigData_CoreCode/
├── README.md                    # 项目简介、运行说明与核心实验摘要
├── requirements.txt             # Python 依赖清单
├── config.py                    # 全局超参数、随机种子与数据路径配置
├── run_benchmark.py             # 统一命令行入口（支持 demo 零数据自检 / full 完整复现）
├── LICENSE                      # MIT 开源许可
├── .gitignore                   # Git 忽略规则（排除缓存、原始数据与输出文件）
└── src/
    ├── data_etl.py              # 模块 1：列式压缩、5-core 清洗、水位线延迟反馈与存储缩放
    ├── semantic_indexing.py     # 模块 2：防泄漏融合特征、RQ-VAE / LETTER 量化与 OPQ 编码
    ├── models.py                # 模块 3：GRU4Rec / SASRec / TIGER / RPG-Parallel 与 DPO / GRPO
    ├── constrained_serving.py   # 模块 4：前缀树约束解码、动态目录软下架与 KV-Cache 共享估算
    └── evaluation.py            # 模块 5：排序指标、配对 t 检验、束宽敏感性与可信性联合审计
```

| 代码模块 | 对应综述章节与附录 | 核心实现内容 |
| :--- | :--- | :--- |
| `src/data_etl.py` | 第 1.3、2.1、3.1、4.2、5.2 节 | TSV vs Parquet（Snappy / ZSTD）压缩与回读（式 4-6）；3 轮迭代 5-core 过滤；事件时间水位线与延迟反馈归因（式 1-1、表 3-2）；用户级复用（式 3-1）与嵌入表存储缩放（式 3-2、表 5-7/5-8）；严格 Leave-Last-Out 切分 |
| `src/semantic_indexing.py` | 第 2.5.2、3.2、4.3.1、5.2.3、5.4.1 节；**附录 A-1** | TF-IDF + SVD 内容特征与严格训练期协同 SVD 融合（图 4-2）；`Random-Hash`、`Flat-KMeans`、`RQ-KMeans`、`RQ-VAE-Sem`、`LETTER-RQ-VAE` 五方案对比；经验熵（式 2-2）、碰撞率（式 4-5）、最大桶统计、消歧位与 8 子空间 OPQ |
| `src/models.py` | 第 2.2、3.3、3.5、4.3 节；**附录 A-3** | `GRU4Rec`、`SASRec`、`TIGERModel`（4-token 自回归语义标识生成）、`RPGParallelModel`（8 头并行预测与单次前向打分）、`DPO`（式 3-11/3-12）与 `GRPO` 偏好对齐损失 |
| `src/constrained_serving.py` | 第 3.2.4、3.6、5.3 节；**附录 A-2** | `build_trie` 前缀树构建与反查表；支持增量入库与软下架版本隔离的 `CatalogPrefixTrie`（表 3-6）；`TIGER-AR` 与 `TIGER-Trie` 束搜索解码（含式 3-13 合法分支内重归一化开关）；KV-Cache 历史共享显存节省计算（式 3-14） |
| `src/evaluation.py` | 第 3.7、4.4、5.3、5.4.2、5.6 节 | `Recall@K`、`NDCG@K`、`Coverage@10`、`InvalidRate`、分名次区间命中分解（表 5-12）、GPU 同步 P50/P95 延迟、双侧配对 t 检验、束宽敏感性、异常扰动曝光与效用联合审计（图 3-16）及共享前缀删除邻域审计（图 3-17） |

---

## 2. 环境准备与快速运行

### 2.1 安装依赖

推荐使用 Python 3.10+（综述实验环境为 Python 3.12 + PyTorch 2.6 + CUDA 11.8，也兼容纯 CPU 运行）：

```bash
pip install -r requirements.txt
```

### 2.2 模式一：零外部数据一键自检（Demo 模式）

无需预先下载任何数据集，脚本自动生成包含主题序贯转移与长尾分布的合成电影/图书日志，几十秒内跑通全部五大模块：

```bash
python run_benchmark.py --mode demo
```

也可按需仅运行部分模块（可选 `etl`、`indexing`、`models`、`serving`、`audit`）：

```bash
python run_benchmark.py --mode demo --modules etl indexing
```

### 2.3 模式二：真实数据集完整复现（Full 模式）

下载公开学术数据集 [MovieLens-100K](https://grouplens.org/datasets/movielens/100k/)（RecBole 格式：`ml-100k.inter` 与 `ml-100k.item`）及 `Douban-Book`（`douban-book.inter`）后，放入 `data/` 目录或通过命令行指定路径运行：

```bash
python run_benchmark.py --mode full \
  --ml100k-dir ./data/ml-100k \
  --douban-path ./data/douban-book/douban-book.inter \
  --out-dir ./results
```

运行完成后，终端会输出各模块核心指标汇总表，完整结果保存在 `results/demo_results.json` 或 `results/benchmark_results.json`。

---

## 3. 综述核心实验结论速览

下表摘录自综述第 5 章基于本地 MovieLens-100K（200 名测试用户、3 组随机种子 `{42, 1024, 2026}`）与 Douban-Book 的主要实测结果：

### 3.1 列式存储与稀疏日志清洗（表 4-3、表 5-5 / 5-6）

| 日志数据集 | 原始规模 | 处理结果 / 压缩体积（TSV -> Parquet-ZSTD） | 回读耗时（TSV -> ZSTD） |
| :--- | :--- | :--- | :--- |
| **MovieLens-100K** | 943 用户 / 1,682 电影 / 100,000 交互 | `1,932.8 KB` -> `366.3 KB`（**5.28x** 压缩） | `45.72 ms` -> `46.78 ms`（0.98x） |
| **Douban-Book** | 13,024 用户 / 22,347 图书 / 792,062 交互 | 3 轮 5-core 过滤耗时 `105.70 ms`（留存 10,864 用户）；`7,531.3 KB` -> `1,599.6 KB`（**4.71x** 压缩） | `75.25 ms` -> `22.76 ms`（**3.31x** 加速） |

### 3.2 MovieLens-100K 六模型排序、无效编码与单请求延迟（表 5-10 / 5-11）

| 模型 | Recall@10 | NDCG@10 | Coverage@10 | 无效编码率 | P50 延迟 (ms) | 嵌入参数量 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Popularity` | 0.0400 | 0.0152 | 0.59% | 0.00% | 0.02 | 0 |
| `GRU4Rec` | **0.1017** ± 0.0024 | **0.0433** ± 0.0031 | 19.12% | 0.00% | 0.53 | 107,712 |
| `SASRec` | 0.0650 ± 0.0227 | 0.0354 ± 0.0136 | **36.76%** | 0.00% | 1.91 | 107,712 |
| `TIGER-AR` | 0.0650 ± 0.0108 | 0.0317 ± 0.0045 | 17.54% | 0.42% | 10.37 | 10,176 |
| `TIGER-Trie` | 0.0650 ± 0.0108 | 0.0317 ± 0.0045 | 17.58% | **0.00%** | 9.00 | 10,176 |
| `RPG-Parallel` | 0.0667 ± 0.0062 | 0.0363 ± 0.0022 | 28.42% | **0.00%** | 3.95 | **3,168** |

- **语义量化对比（表 5-9）**：引入训练期协同特征与软熵多样性正则后，`LETTER-RQ-VAE` 将 3 层前缀碰撞率从纯内容 `RQ-VAE-Sem` 的 `66.65%` 降至 `18.01%`，码本利用率提升至 `100.00%`。
- **前缀树作用（第 5.3.2 节）**：为 `TIGER` 加入前缀树约束后，无效编码率由 `0.42%` 归零，单请求中位延迟由 `10.37 ms` 降至 `9.00 ms`，而 `Recall@10` 保持 `0.0650`——说明目录约束解决的是路径合法性与搜索剪枝问题，而非自动提升排序命中率。
- **嵌入存储缩放（表 5-7 / 5-8）**：在 4 层×256 码字、256 维 FP32 配置下，100 万物品的共享码本仅占 `1.00 MiB`，计入每物品 4 字节正向编码数组（`3.81 MiB`）后合计 `4.81 MiB`，相对独立物品嵌入表（`976.56 MiB`）仍保持约 **203 倍** 存储压缩。

---

## 4. 许可协议

本项目采用 [MIT License](LICENSE) 开源，仅用于课程作业与学术研究交流。
