# -*- coding: utf-8 -*-
"""
模块 1：大数据存储、流批 ETL 预处理与时间切分
==============================================
对应综述章节：
  - 第 1.3 节（式 1-1）：按事件时间与到达时间构建无泄漏可见历史
  - 第 2.1 节 & 第 5.2.1 节（式 4-6）：列式存储（Parquet-Snappy/ZSTD）压缩与回读加速
  - 第 3.1.1 节（表 3-1、表 3-2）：事件时间水位线（Watermark）与延迟反馈归因、会话切分
  - 第 3.1.2 节（式 3-1）& 第 5.2.2 节（式 3-2、表 5-7/5-8）：用户级历史复用与嵌入表容量缩放
  - 第 4.2 节（图 4-1、表 4-3）：迭代 5-core 稀疏日志过滤与严格留出最后两条（Leave-Last-Out）切分
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import os
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# 1.1 列式存储压缩与回读基准（式 4-6，表 5-5 / 表 5-6）
# ============================================================
def benchmark_columnar_storage(
    df: pd.DataFrame,
    raw_tsv_path: str,
    work_dir: str,
    prefix: str,
    tsv_load_ms: float,
) -> Dict[str, float]:
    """比较原始 TSV 与 Parquet（Snappy / ZSTD）的磁盘体积、压缩倍数、回读时延与吞吐。"""
    raw_bytes = os.path.getsize(raw_tsv_path)
    pq_snappy = os.path.join(work_dir, f"{prefix}_snappy.parquet")
    pq_zstd = os.path.join(work_dir, f"{prefix}_zstd.parquet")

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, pq_snappy, compression="snappy")
    pq.write_table(table, pq_zstd, compression="zstd")

    t0 = time.perf_counter()
    _ = pq.read_table(pq_zstd).to_pandas()
    pq_load_ms = (time.perf_counter() - t0) * 1000.0

    snappy_bytes = os.path.getsize(pq_snappy)
    zstd_bytes = os.path.getsize(pq_zstd)

    for tmp_path in (pq_snappy, pq_zstd):
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    n_rows = len(df)
    tsv_throughput = n_rows / max(tsv_load_ms / 1000.0, 1e-9)
    zstd_throughput = n_rows / max(pq_load_ms / 1000.0, 1e-9)
    return {
        "raw_tsv_kb": round(raw_bytes / 1024.0, 1),
        "parquet_snappy_kb": round(snappy_bytes / 1024.0, 1),
        "parquet_zstd_kb": round(zstd_bytes / 1024.0, 1),
        "compression_ratio_zstd": round(raw_bytes / max(zstd_bytes, 1), 2),
        "tsv_load_ms": round(tsv_load_ms, 2),
        "parquet_zstd_load_ms": round(pq_load_ms, 2),
        "read_speedup_zstd": round(tsv_load_ms / max(pq_load_ms, 1e-6), 2),
        "tsv_throughput_mrows_per_sec": round(tsv_throughput / 1e6, 3),
        "zstd_throughput_mrows_per_sec": round(zstd_throughput / 1e6, 3),
    }


# ============================================================
# 1.2 迭代 k-core 过滤（第 4.2.1 节，表 4-3）
# ============================================================
def iterative_k_core_filter(
    df: pd.DataFrame,
    min_deg: int = 5,
    rounds: int = 3,
    user_col: str = "user_id",
    item_col: str = "item_id",
) -> Tuple[pd.DataFrame, float]:
    """执行多轮迭代 k-core 过滤，剔除交互低于阈值的稀疏用户和物品。"""
    t0 = time.perf_counter()
    filtered = df.copy()
    for _ in range(rounds):
        uc = filtered[user_col].value_counts()
        ic = filtered[item_col].value_counts()
        filtered = filtered[
            filtered[user_col].isin(uc[uc >= min_deg].index)
            & filtered[item_col].isin(ic[ic >= min_deg].index)
        ]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return filtered.reset_index(drop=True), elapsed_ms


# ============================================================
# 1.3 事件时间水位线、延迟反馈归因与会话切分（式 1-1，表 3-1/3-2）
# ============================================================
@dataclass
class InteractionEvent:
    request_id: str
    event_id: str
    user_id: int
    item_id: int
    action: str          # "expose" | "click" | "watch_complete"
    event_ts: float      # 事件发生时间 tau（秒）
    arrival_ts: float    # 到达系统时间 b（秒）


class DelayedFeedbackStreamProcessor:
    """
    流式样本构建器：演示事件时间水位线、延迟反馈窗口归因与无泄漏历史构造。
    复现综述第 3.1.1 节（表 3-2）：10:00 曝光、观察窗口 5 分钟、允许乱序 4 分钟、
    10:03 点击于 10:07 到达时，按水位线正确归因为正例而非错误标为负例。
    """

    def __init__(self, attribution_window_sec: float = 300.0, allowed_lateness_sec: float = 240.0):
        self.attribution_window_sec = attribution_window_sec
        self.allowed_lateness_sec = allowed_lateness_sec
        self.max_event_ts: float = -math.inf
        self._seen_event_ids = set()
        self._exposures: Dict[str, dict] = {}
        self._user_events: Dict[int, List[InteractionEvent]] = defaultdict(list)
        self.finalized_samples: List[dict] = []
        self.late_revisions: List[dict] = []

    @property
    def watermark(self) -> float:
        if self.max_event_ts == -math.inf:
            return -math.inf
        return self.max_event_ts - self.allowed_lateness_sec

    def ingest(self, event: InteractionEvent) -> None:
        # 1) 按 event_id 去重网络重试，避免误删用户主动复看
        if event.event_id in self._seen_event_ids:
            return
        self._seen_event_ids.add(event.event_id)
        self.max_event_ts = max(self.max_event_ts, event.event_ts)
        self._user_events[event.user_id].append(event)

        if event.action == "expose":
            self._exposures[event.request_id] = {
                "request_id": event.request_id,
                "user_id": event.user_id,
                "item_id": event.item_id,
                "expose_ts": event.event_ts,
                "window_end": event.event_ts + self.attribution_window_sec,
                "label": 0,
                "finalized": False,
                "version": 1,
                "visible_history": self.build_visible_history(event.user_id, request_ts=event.event_ts),
            }
        else:
            rec = self._exposures.get(event.request_id)
            if rec is not None:
                in_window = rec["expose_ts"] <= event.event_ts <= rec["window_end"]
                if in_window:
                    if not rec["finalized"]:
                        rec["label"] = 1
                    else:
                        # 窗口关闭后仍到达的合法事件 -> 生成修订版本，不篡改曝光前历史
                        rec["version"] += 1
                        rec["label"] = 1
                        self.late_revisions.append({
                            "request_id": rec["request_id"],
                            "revised_label": 1,
                            "version": rec["version"],
                        })

        self._flush_ready_samples()

    def _flush_ready_samples(self) -> None:
        wm = self.watermark
        for rec in self._exposures.values():
            if not rec["finalized"] and wm >= rec["window_end"]:
                rec["finalized"] = True
                self.finalized_samples.append({
                    "request_id": rec["request_id"],
                    "user_id": rec["user_id"],
                    "item_id": rec["item_id"],
                    "label": rec["label"],
                    "version": rec["version"],
                    "history_len": len(rec["visible_history"]),
                })

    def build_visible_history(self, user_id: int, request_ts: float) -> List[Tuple[int, str, float]]:
        """
        式 (1-1): H_u(t) = Sort_tau { (i, a, tau) | tau < t, b <= t }
        确保曝光前输入不包含尚未到达或发生在请求之后的事件。
        """
        visible = [
            (e.item_id, e.action, e.event_ts)
            for e in self._user_events.get(user_id, [])
            if e.event_ts < request_ts and e.arrival_ts <= request_ts and e.action != "expose"
        ]
        visible.sort(key=lambda x: x[2])
        return visible


def segment_sessions_with_log_time_gaps(
    timestamps: List[float],
    session_gap_sec: float = 1800.0,
) -> Tuple[List[int], List[int]]:
    """
    对应第 3.1.3 节：根据时间阈值划分会话边界，并对时间间隔按对数区间分桶。
    返回 (session_ids, log_gap_buckets)。
    """
    if not timestamps:
        return [], []
    session_ids = [0]
    gap_buckets = [0]
    cur_sess = 0
    for idx in range(1, len(timestamps)):
        dt = max(0.0, timestamps[idx] - timestamps[idx - 1])
        if dt > session_gap_sec:
            cur_sess += 1
        session_ids.append(cur_sess)
        bucket = int(math.floor(math.log2(dt + 1.0)))
        gap_buckets.append(bucket)
    return session_ids, gap_buckets


def demo_delayed_feedback_pipeline() -> Dict[str, object]:
    """复现综述表 3-2 延迟反馈归因案例（10:00 曝光，10:03 点击于 10:07 到达）。"""
    proc = DelayedFeedbackStreamProcessor(attribution_window_sec=300.0, allowed_lateness_sec=240.0)
    # 先写入一条 09:50 的历史点击（09:50 到达）
    proc.ingest(InteractionEvent("req_0", "ev_hist", user_id=7, item_id=101, action="click", event_ts=0.0, arrival_ts=0.0))
    # 10:00 (t=600) 产生曝光
    proc.ingest(InteractionEvent("req_1", "ev_exp", user_id=7, item_id=205, action="expose", event_ts=600.0, arrival_ts=600.0))
    # 10:08 (t=1080) 其他分区心跳推进最大事件时间 -> watermark = 10:04 (840s) < 窗口末端 10:05 (900s)
    proc.ingest(InteractionEvent("req_2", "ev_other", user_id=8, item_id=300, action="click", event_ts=1080.0, arrival_ts=1080.0))
    wm_before_click = proc.watermark
    pending_before_click = len(proc.finalized_samples)
    # 10:07 到达一条发生于 10:03 (t=780) 的迟到点击，落在 [600, 900] 内
    proc.ingest(InteractionEvent("req_1", "ev_late_click", user_id=7, item_id=205, action="click", event_ts=780.0, arrival_ts=1020.0))
    # 10:10 (t=1200) 新事件到达 -> watermark = 10:06 (960s) >= 900s，窗口关闭并提交
    proc.ingest(InteractionEvent("req_3", "ev_close", user_id=9, item_id=301, action="click", event_ts=1200.0, arrival_ts=1200.0))

    return {
        "watermark_before_late_click_sec": wm_before_click,
        "finalized_before_late_click": pending_before_click,
        "finalized_samples": proc.finalized_samples,
        "late_revisions": proc.late_revisions,
    }


# ============================================================
# 1.4 理论存储与传输缩放（式 3-1、式 3-2、表 5-7 / 表 5-8）
# ============================================================
def compute_user_reuse_ratio(num_candidates: int, user_hist_kb: float, item_feat_kb: float) -> float:
    """式 (3-1): R = M(U + V) / (U + M * V)，衡量用户级历史复用节省的传输倍数。"""
    num = num_candidates * (user_hist_kb + item_feat_kb)
    den = user_hist_kb + num_candidates * item_feat_kb
    return round(num / max(den, 1e-9), 4)


def compute_embedding_memory_scaling(
    catalog_sizes: Tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000, 10_000_000, 100_000_000),
    dim: int = 256,
    num_levels: int = 4,
    codebook_size: int = 256,
    dtype_bytes: int = 4,
    code_bytes_per_level: int = 1,
) -> List[Dict[str, float]]:
    """
    对应式 (3-2)、表 5-7 与表 5-8：
    同时估算（1）仅码本参数（2）计入正向编码数组后的总存储，以及相对独立物品嵌入表的压缩比。
    """
    rows = []
    codebook_mib = (num_levels * codebook_size * dim * dtype_bytes) / (1024 ** 2)
    for n_items in catalog_sizes:
        uid_mib = (n_items * dim * dtype_bytes) / (1024 ** 2)
        code_array_mib = (n_items * num_levels * code_bytes_per_level) / (1024 ** 2)
        total_sid_mib = codebook_mib + code_array_mib
        rows.append({
            "catalog_size": n_items,
            "unique_id_emb_mib": round(uid_mib, 2),
            "codebook_only_mib": round(codebook_mib, 2),
            "ratio_codebook_only": round(uid_mib / codebook_mib, 2),
            "code_array_mib": round(code_array_mib, 4),
            "codebook_plus_array_mib": round(total_sid_mib, 4),
            "ratio_with_code_array": round(uid_mib / total_sid_mib, 2),
        })
    return rows


# ============================================================
# 1.5 时间切分与真实/合成数据集加载（第 4.2 节，图 4-1）
# ============================================================
def prepare_leave_last_out_splits(
    seqs: Dict[int, List[int]],
    max_train_windows_per_user: int = 12,
) -> Tuple[List[Tuple[List[int], int]], List[Tuple[List[int], int]], List[Tuple[List[int], int]], Counter]:
    """
    严格留出最后两条（Leave-Last-Out）：
      - 最后一条用于测试（测试历史含倒数第二条）
      - 倒数第二条用于验证
      - 其余构成训练序列，每人最多取最近 max_train_windows_per_user 个滑动窗口
    """
    train_samples, val_samples, test_samples = [], [], []
    pop_counter: Counter = Counter()
    for _, seq in seqs.items():
        if len(seq) < 5:
            continue
        train_seq = seq[:-2]
        for item_idx in train_seq:
            pop_counter[item_idx] += 1
        start_i = max(2, len(train_seq) - max_train_windows_per_user)
        for end_i in range(start_i, len(train_seq)):
            train_samples.append((train_seq[:end_i], train_seq[end_i]))
        val_samples.append((train_seq, seq[-2]))
        test_samples.append((seq[:-1], seq[-1]))
    return train_samples, val_samples, test_samples, pop_counter


def generate_synthetic_movie_and_book_logs(
    work_dir: str,
    n_users: int = 260,
    n_items: int = 320,
    interactions_per_user: int = 28,
    douban_users: int = 1200,
    douban_items: int = 1500,
    douban_interactions: int = 25000,
    seed: int = 42,
) -> Tuple[str, str, str]:
    """
    当本地未放置 MovieLens-100K / Douban-Book 数据集时，生成带主题偏好转移与幂律热度的合成日志，
    以便在任意机器上零依赖完整运行 ETL、量化、模型训练、约束解码与评测全流程。
    """
    rng = np.random.default_rng(seed)
    genres_pool = [
        "Action", "Adventure", "Animation", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Horror", "Mystery",
        "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    n_clusters = 8
    item_cluster = rng.integers(0, n_clusters, size=n_items)

    # 1) 生成电影元数据表 (ml-100k.item 格式)
    item_rows = []
    for iid in range(1, n_items + 1):
        c = int(item_cluster[iid - 1])
        primary = genres_pool[c % len(genres_pool)]
        secondary = genres_pool[(c + int(rng.integers(1, 4))) % len(genres_pool)]
        year = int(1975 + (c * 3) + rng.integers(0, 15))
        title = f"{primary} Chronicles Vol {iid % 25 + 1} ({year})"
        item_rows.append((iid, title, year, f"{primary}|{secondary}"))
    df_items = pd.DataFrame(item_rows, columns=["item_id:token", "movie_title:token_seq", "release_year:token", "class:token_seq"])

    # 2) 生成带主题偏好和序贯转移规律的电影交互日志 (ml-100k.inter 格式)
    cluster_items = {c: np.where(item_cluster == c)[0] + 1 for c in range(n_clusters)}
    inter_rows = []
    base_ts = 874_724_710
    for uid in range(1, n_users + 1):
        pref_c = int(rng.integers(0, n_clusters))
        alt_c = (pref_c + 1) % n_clusters
        seq_len = int(max(12, rng.normal(interactions_per_user, 5)))
        ts = base_ts + int(rng.integers(0, 50_000))
        prev_item = int(rng.choice(cluster_items[pref_c]))
        for step in range(seq_len):
            ts += int(rng.integers(60, 7200))
            r = rng.random()
            if r < 0.55:
                # 在偏好簇内进行有序邻近转移，便于验证序列模型学习效果
                pool = cluster_items[pref_c]
                pos = int(np.searchsorted(pool, prev_item)) % len(pool)
                item_id = int(pool[(pos + int(rng.integers(1, 4))) % len(pool)])
            elif r < 0.85:
                item_id = int(rng.choice(cluster_items[alt_c]))
            else:
                item_id = int(rng.integers(1, n_items + 1))
            rating = int(rng.integers(2, 6))
            inter_rows.append((uid, item_id, rating, ts))
            prev_item = item_id
    df_ml = pd.DataFrame(inter_rows, columns=["user_id:token", "item_id:token", "rating:float", "timestamp:float"])

    # 3) 生成含长尾低频用户的图书交互日志（用于验证 5-core 过滤与 Parquet 回读加速）
    # 约 20% 用户设为低频 (<5 次交互)
    n_low_users = int(douban_users * 0.2)
    low_u = rng.integers(1, n_low_users + 1, size=n_low_users * 2)
    active_u = rng.integers(n_low_users + 1, douban_users + 1, size=douban_interactions - len(low_u))
    u_col = np.concatenate([low_u, active_u])
    # 幂律物品分布
    ranks = np.arange(1, douban_items + 1, dtype=np.float64)
    probs = (ranks ** -0.75)
    probs /= probs.sum()
    i_col = rng.choice(np.arange(1, douban_items + 1), size=len(u_col), p=probs)
    df_db = pd.DataFrame({"user_id:token": u_col, "item_id:token": i_col})

    ml_inter_path = os.path.join(work_dir, "synthetic_ml.inter")
    ml_item_path = os.path.join(work_dir, "synthetic_ml.item")
    db_inter_path = os.path.join(work_dir, "synthetic_douban.inter")
    df_ml.to_csv(ml_inter_path, sep="\t", index=False)
    df_items.to_csv(ml_item_path, sep="\t", index=False)
    df_db.to_csv(db_inter_path, sep="\t", index=False)
    return ml_inter_path, ml_item_path, db_inter_path


def run_module1_etl(config) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """执行模块 1 全部大数据 ETL 与存储压缩基准，并返回清洗后的电影交互与元数据表。"""
    os.makedirs(config.out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="genrec_etl_")

    ml_dir = None if config.mode == "demo" else config.resolve_ml100k_dir()
    db_path = None if config.mode == "demo" else config.resolve_douban_path()
    using_synthetic = (ml_dir is None) or (db_path is None)

    if using_synthetic:
        ml_inter_path, ml_item_path, db_inter_path = generate_synthetic_movie_and_book_logs(
            work_dir=tmp_dir,
            n_users=config.demo_n_users,
            n_items=config.demo_n_items,
            interactions_per_user=config.demo_interactions_per_user,
            douban_users=config.demo_douban_users,
            douban_items=config.demo_douban_items,
            douban_interactions=config.demo_douban_interactions,
            seed=config.seeds[0],
        )
        data_source = "synthetic_demo"
    else:
        ml_inter_path = os.path.join(ml_dir, "ml-100k.inter")
        ml_item_path = os.path.join(ml_dir, "ml-100k.item")
        db_inter_path = db_path
        data_source = "real_ml100k_and_douban"

    # 1.1 MovieLens 日志加载 + 列式压缩回读
    t0 = time.perf_counter()
    df_ml = pd.read_csv(ml_inter_path, sep="\t")
    df_ml.columns = ["user_id", "item_id", "rating", "timestamp"]
    df_ml = df_ml.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    t_ml_load_ms = (time.perf_counter() - t0) * 1000.0

    ml_storage = benchmark_columnar_storage(df_ml, ml_inter_path, tmp_dir, "ml", t_ml_load_ms)
    n_u_ml = int(df_ml["user_id"].nunique())
    n_i_ml = int(df_ml["item_id"].nunique())
    ml_stats = {
        "n_users": n_u_ml,
        "n_items": n_i_ml,
        "n_interactions": int(len(df_ml)),
        "sparsity_pct": round(100.0 * (1.0 - len(df_ml) / max(n_u_ml * n_i_ml, 1)), 2),
        "avg_interactions_per_user": round(len(df_ml) / max(n_u_ml, 1), 2),
        **ml_storage,
    }

    # 1.2 Douban-Book 日志加载 + 5-core 迭代过滤 + 列式压缩回读
    t0 = time.perf_counter()
    df_db = pd.read_csv(db_inter_path, sep="\t")
    df_db.columns = ["user_id", "item_id"]
    t_db_load_ms = (time.perf_counter() - t0) * 1000.0

    df_db_5core, t_5core_ms = iterative_k_core_filter(
        df_db, min_deg=config.k_core_min_deg, rounds=config.k_core_rounds
    )
    db_storage = benchmark_columnar_storage(df_db, db_inter_path, tmp_dir, "douban", t_db_load_ms)
    n_u_raw = int(df_db["user_id"].nunique())
    n_i_raw = int(df_db["item_id"].nunique())
    n_u_5c = int(df_db_5core["user_id"].nunique())
    db_stats = {
        "n_users_raw": n_u_raw,
        "n_items_raw": n_i_raw,
        "n_interactions_raw": int(len(df_db)),
        "avg_interactions_raw": round(len(df_db) / max(n_u_raw, 1), 2),
        "n_users_5core": n_u_5c,
        "n_items_5core": int(df_db_5core["item_id"].nunique()),
        "n_interactions_5core": int(len(df_db_5core)),
        "avg_interactions_5core": round(len(df_db_5core) / max(n_u_5c, 1), 2),
        "five_core_filter_ms": round(t_5core_ms, 2),
        **db_storage,
    }

    # 1.3 加载电影元数据
    df_items = pd.read_csv(ml_item_path, sep="\t")
    df_items.columns = ["item_id", "title", "release_year", "genres"]

    # 清理临时生成文件
    for p in (ml_inter_path, ml_item_path, db_inter_path):
        if using_synthetic and os.path.exists(p):
            os.remove(p)
    if os.path.isdir(tmp_dir):
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    results = {
        "data_source": data_source,
        "ml100k": ml_stats,
        "douban_book": db_stats,
        "user_reuse_example_100cand_1kb_1kb": compute_user_reuse_ratio(100, 1.0, 1.0),
        "delayed_feedback_demo": demo_delayed_feedback_pipeline(),
        "embedding_memory_scaling": compute_embedding_memory_scaling(),
    }
    return results, df_ml, df_items
