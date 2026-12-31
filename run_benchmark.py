# -*- coding: utf-8 -*-
"""
主入口脚本：大数据处理视角下的生成式推荐核心代码基准套件
========================================================
支持两种运行模式：
  1) --mode demo（默认）：无需外部下载数据集，自动生成带序贯偏好转移的合成日志，
     几十秒内跑通全链路（ETL 压缩/过滤/水位线 → 5 种语义量化 → 6 模型对照与 DPO/GRPO
     → 前缀树约束解码/KV-Cache/动态目录 → 束宽敏感性与可信性联合审计）。
  2) --mode full：加载本地 MovieLens-100K 与 Douban-Book 数据集，复现综述第 4~5 章实验。

用法示例：
  python run_benchmark.py --mode demo
  python run_benchmark.py --mode full --ml100k-dir ./data/ml-100k --douban-path ./data/douban-book/douban-book.inter
"""

import argparse
from collections import defaultdict
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import torch

from config import BenchmarkConfig, make_demo_config
from src.constrained_serving import (
    demo_dynamic_catalog_updates,
    demo_renormalization_rank_flip,
    estimate_kv_cache_savings,
    eval_tiger_on_tests,
)
from src.data_etl import prepare_leave_last_out_splits, run_module1_etl
from src.evaluation import (
    aggregate_multi_seed,
    eval_ranking,
    paired_ttest_ndcg10,
    run_module4_serving_and_audit,
)
from src.models import (
    GRU4RecModel,
    SASRecModel,
    demo_preference_alignment,
    train_and_eval_item_model,
    train_and_eval_rpg,
    train_tiger_model,
)
from src.semantic_indexing import build_item_features, run_module2_tokenization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="大数据处理视角下的生成式推荐技术综述 — 核心实验与算法套件"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "full"],
        default="demo",
        help="demo: 合成数据快速自检（零外部依赖）；full: 真实数据集完整复现",
    )
    parser.add_argument(
        "--modules",
        nargs="+",
        default=["all"],
        choices=["all", "etl", "indexing", "models", "serving", "audit"],
        help="指定运行的模块（默认 all）",
    )
    parser.add_argument("--ml100k-dir", type=str, default=None, help="MovieLens-100K 目录（含 ml-100k.inter/item）")
    parser.add_argument("--douban-path", type=str, default=None, help="Douban-Book 交互日志路径（douban-book.inter）")
    parser.add_argument("--out-dir", type=str, default="results", help="结果 JSON 输出目录")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="计算设备")
    return parser.parse_args()


def print_summary_tables(report: dict) -> None:
    print("\n" + "=" * 72)
    print("实验汇总摘要")
    print("=" * 72)

    if "module1_etl" in report:
        m1 = report["module1_etl"]
        ml, db = m1["ml100k"], m1["douban_book"]
        print(f"\n[模块 1] 数据源: {m1['data_source']}")
        print(
            f"  电影日志: {ml['n_users']} 用户 / {ml['n_items']} 物品 / {ml['n_interactions']} 交互 | "
            f"TSV {ml['raw_tsv_kb']} KB -> ZSTD {ml['parquet_zstd_kb']} KB ({ml['compression_ratio_zstd']}x)"
        )
        print(
            f"  图书日志: 原始 {db['n_users_raw']} 用户 -> 5-core {db['n_users_5core']} 用户 ({db['five_core_filter_ms']} ms) | "
            f"回读 {db['tsv_load_ms']} ms -> {db['parquet_zstd_load_ms']} ms ({db['read_speedup_zstd']}x)"
        )
        df_demo = m1["delayed_feedback_demo"]
        print(
            f"  水位线延迟反馈归因: 提交样本 {len(df_demo['finalized_samples'])} 条，"
            f"迟到点击正确归因为 label={df_demo['finalized_samples'][0]['label']}"
        )

    if "module2_tokenization" in report:
        print("\n[模块 2] 五种语义离散化方案对比:")
        print(f"  {'方案':<28} {'利用率(%)':>9} {'熵(bits)':>9} {'碰撞率(%)':>9} {'最大桶':>6} {'MSE':>10}")
        for name, m in report["module2_tokenization"]["methods"].items():
            print(
                f"  {name:<28} {m['utilization_pct']:>9.2f} {m['avg_level_entropy_bits']:>9.3f} "
                f"{m['collision_rate_pct']:>9.2f} {m['max_bucket_size']:>6d} {m['recon_mse']:>10.6f}"
            )

    if "module3_benchmark" in report:
        print("\n[模块 3] 判别式 vs 生成式推荐核心指标:")
        print(
            f"  {'模型':<26} {'Recall@10':>10} {'NDCG@10':>10} {'Cov@10':>8} "
            f"{'无效(%)':>8} {'P50(ms)':>8} {'嵌入参数':>10}"
        )
        for name, m in report["module3_benchmark"].items():
            print(
                f"  {name:<26} {m['Recall@10']['mean']:>10.4f} {m['NDCG@10']['mean']:>10.4f} "
                f"{m['Coverage@10']['mean']:>8.4f} {m['Hallucination_pct']['mean']:>8.2f} "
                f"{m['P50_ms']['mean']:>8.2f} {int(m['emb_params']['mean']):>10d}"
            )

    if "module3_preference_alignment_demo" in report:
        pa = report["module3_preference_alignment_demo"]
        print(
            f"\n[模块 3 扩展] DPO/GRPO 偏好对齐演示: "
            f"DPO loss {pa['dpo_initial_loss']} -> {pa['dpo_final_loss']} "
            f"(pair acc={pa['dpo_pair_accuracy']}), GRPO loss={pa['grpo_eval_loss']}"
        )

    if "module4_serving_mechanics" in report:
        sv = report["module4_serving_mechanics"]
        kv = sv["kv_cache_savings_T512_B20_l4"]
        print(
            f"\n[模块 4] 在线服务机制验证: "
            f"KV-Cache 共享后占比 {kv['shared_ratio_pct']}% ({kv['shared_positions']}/{kv['unshared_positions']} pos) | "
            f"动态目录软下架后 (4,2) 活跃末位={sv['dynamic_catalog_demo']['active_suffixes_under_4_2']}"
        )

    if "module5_sensitivity_and_audit" in report:
        m5 = report["module5_sensitivity_and_audit"]
        rem = m5["shared_prefix_removal_audit"]
        print("\n[模块 5] 束宽敏感性与可信性审计:")
        for row in m5["beam_sensitivity"]:
            print(
                f"  Beam B={row['beam_width']:<2d}: Recall@10={row['Recall@10']:.4f}, "
                f"NDCG@10={row['NDCG@10']:.4f}, P50={row['P50_ms']:.2f}ms, P95={row['P95_ms']:.2f}ms"
            )
        if not rem.get("skipped"):
            print(
                f"  共享前缀删除审计: 待删目标曝光 {rem['target_exposure_before_pct']}% -> {rem['target_exposure_after_pct']}% | "
                f"同前缀邻近物品曝光 {rem['sibling_exposure_before_pct']}% -> {rem['sibling_exposure_after_pct']}%"
            )


def main() -> None:
    args = parse_args()
    selected = set(args.modules)
    run_all = "all" in selected

    if args.mode == "demo":
        cfg = make_demo_config(out_dir=args.out_dir, device=args.device)
    else:
        cfg = BenchmarkConfig(
            mode="full",
            ml100k_dir=args.ml100k_dir,
            douban_path=args.douban_path,
            out_dir=args.out_dir,
            device=args.device,
        )

    device = cfg.resolve_device()
    os.makedirs(cfg.out_dir, exist_ok=True)
    t_start = time.perf_counter()

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[启动] mode={cfg.mode} | device={device} ({gpu_name}) | seeds={cfg.seeds}")

    report = {
        "environment": {
            "mode": cfg.mode,
            "device": str(device),
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "python_version": sys.version.split()[0],
            "seeds": cfg.seeds,
        }
    }

    # ---- 模块 1：大数据 ETL 与存储压缩 ----
    print("[模块 1] 运行列式存储压缩、迭代 5-core 清洗与流式水位线演示...")
    m1_res, df_ml, df_items = run_module1_etl(cfg)
    if run_all or "etl" in selected:
        report["module1_etl"] = m1_res

    # ---- 模块 4（服务机制与理论验证，不依赖模型训练）----
    if run_all or "serving" in selected:
        report["module4_serving_mechanics"] = {
            "dynamic_catalog_demo": demo_dynamic_catalog_updates(),
            "renormalization_rank_flip_demo": demo_renormalization_rank_flip(),
            "kv_cache_savings_T512_B20_l4": estimate_kv_cache_savings(hist_len=512, beam_width=20, gen_len=4),
        }

    need_downstream = run_all or bool(selected & {"indexing", "models", "audit"})
    if not need_downstream:
        _save_and_finish(report, cfg, t_start)
        return

    # ---- 模块 2：防泄漏特征构造与语义离散索引 ----
    print("[模块 2] 构造防泄漏内容+协同融合特征，运行 5 种语义离散化对照与敏感性扫描...")
    seqs, n_items, sem_emb, _, fused_emb = build_item_features(
        df_ml,
        df_items,
        tfidf_max_features=cfg.tfidf_max_features,
        sem_dim=cfg.sem_dim,
        cf_dim=cfg.cf_dim,
        seed=cfg.seeds[0],
    )
    m2_res, sid_table, pq_codes = run_module2_tokenization(sem_emb, fused_emb, cfg, device)
    if run_all or "indexing" in selected:
        report["module2_tokenization"] = m2_res

    # ---- 切分训练 / 验证 / 测试集 ----
    train_samples, val_samples, test_samples, pop_counter = prepare_leave_last_out_splits(
        seqs, max_train_windows_per_user=cfg.max_train_windows_per_user
    )
    eval_sub = test_samples[: min(cfg.main_eval_users, len(test_samples))]
    print(
        f"[数据切分] train_windows={len(train_samples)}, val={len(val_samples)}, "
        f"test={len(test_samples)}, main_eval={len(eval_sub)}, n_items={n_items}"
    )

    # ---- 模块 3：判别式 vs 生成式推荐模型对比 + DPO/GRPO 偏好对齐演示 ----
    if run_all or "models" in selected:
        print("[模块 3] 训练与评测 Popularity / GRU4Rec / SASRec / TIGER-AR / TIGER-Trie / RPG-Parallel...")
        top20_pop = [it for it, _ in pop_counter.most_common(min(20, n_items))]
        pop_metrics = eval_ranking([top20_pop for _ in eval_sub], [t for _, t in eval_sub], n_items, ks=cfg.eval_ks)
        pop_metrics.update({"P50_ms": 0.02, "P95_ms": 0.04, "Hallucination_pct": 0.0, "emb_params": 0})

        runs = defaultdict(list)
        runs["Popularity"].append(pop_metrics)
        first_tiger_model = None

        for seed in cfg.seeds:
            print(f"  -> Seed {seed}...", flush=True)
            runs["GRU4Rec"].append(
                train_and_eval_item_model(
                    GRU4RecModel,
                    n_items,
                    train_samples,
                    eval_sub,
                    seed=seed,
                    device=device,
                    eval_fn=eval_ranking,
                    dim=cfg.item_model_dim,
                    max_len=cfg.item_model_max_len,
                    batch_size=cfg.batch_size,
                    lr=cfg.item_model_lr,
                    epochs=cfg.item_model_epochs,
                )
            )
            runs["SASRec"].append(
                train_and_eval_item_model(
                    SASRecModel,
                    n_items,
                    train_samples,
                    eval_sub,
                    seed=seed,
                    device=device,
                    eval_fn=eval_ranking,
                    dim=cfg.item_model_dim,
                    max_len=cfg.item_model_max_len,
                    batch_size=cfg.batch_size,
                    lr=cfg.item_model_lr,
                    epochs=cfg.item_model_epochs,
                )
            )
            tiger_model = train_tiger_model(
                sid_table,
                train_samples,
                seed=seed,
                device=device,
                dim=cfg.tiger_dim,
                max_hist_items=cfg.tiger_max_hist_items,
                batch_size=cfg.batch_size,
                lr=cfg.tiger_lr,
                epochs=cfg.tiger_epochs,
            )
            if first_tiger_model is None:
                first_tiger_model = tiger_model

            m_ar, _ = eval_tiger_on_tests(
                tiger_model,
                sid_table,
                eval_sub,
                n_items,
                device=device,
                eval_fn=eval_ranking,
                beam_size=cfg.tiger_beam_size,
                constrained=False,
            )
            m_trie, _ = eval_tiger_on_tests(
                tiger_model,
                sid_table,
                eval_sub,
                n_items,
                device=device,
                eval_fn=eval_ranking,
                beam_size=cfg.tiger_beam_size,
                constrained=True,
            )
            runs["TIGER-AR (Unconstrained)"].append(m_ar)
            runs["TIGER-Trie (Constrained)"].append(m_trie)
            runs["RPG-Parallel (8-digit OPQ)"].append(
                train_and_eval_rpg(
                    pq_codes,
                    n_items,
                    train_samples,
                    eval_sub,
                    seed=seed,
                    device=device,
                    eval_fn=eval_ranking,
                    dim=cfg.rpg_dim,
                    max_len=cfg.rpg_max_len,
                    codebook_size=cfg.pq_codebook_size,
                    batch_size=cfg.batch_size,
                    lr=cfg.rpg_lr,
                    epochs=cfg.rpg_epochs,
                )
            )

        metric_keys = [
            "Recall@5", "Recall@10", "Recall@20",
            "NDCG@5", "NDCG@10", "NDCG@20",
            "Hit_Rank_1_5", "Hit_Rank_6_10", "Hit_Rank_11_20",
            "Coverage@10", "Hallucination_pct", "P50_ms", "P95_ms", "emb_params",
        ]
        report["module3_benchmark"] = aggregate_multi_seed(runs, metric_keys)
        report["module3_stat_tests"] = {
            "TIGER-Trie_vs_TIGER-AR_ndcg10": paired_ttest_ndcg10(
                runs["TIGER-Trie (Constrained)"][0]["per_user_ndcg10"],
                runs["TIGER-AR (Unconstrained)"][0]["per_user_ndcg10"],
            ),
            "RPG-Parallel_vs_TIGER-Trie_ndcg10": paired_ttest_ndcg10(
                runs["RPG-Parallel (8-digit OPQ)"][0]["per_user_ndcg10"],
                runs["TIGER-Trie (Constrained)"][0]["per_user_ndcg10"],
            ),
        }
        if first_tiger_model is not None:
            report["module3_preference_alignment_demo"] = demo_preference_alignment(
                first_tiger_model, sid_table, train_samples, n_items, device=device
            )

    # ---- 模块 5：束宽帕累托敏感性与可信性联合审计 ----
    if run_all or "audit" in selected:
        print("[模块 5] 运行束宽敏感性扫描、共享前缀删除审计与异常扰动联合评测...")
        report["module5_sensitivity_and_audit"] = run_module4_serving_and_audit(
            sid_table, train_samples, test_samples, pop_counter, n_items, cfg, device
        )

    _save_and_finish(report, cfg, t_start)


def _save_and_finish(report: dict, cfg: BenchmarkConfig, t_start: float) -> None:
    report["environment"]["total_runtime_sec"] = round(time.perf_counter() - t_start, 2)
    out_name = "demo_results.json" if cfg.mode == "demo" else "benchmark_results.json"
    out_path = os.path.join(cfg.out_dir, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print_summary_tables(report)
    print(f"\n[完成] 总耗时 {report['environment']['total_runtime_sec']}s，完整 JSON 已保存至: {out_path}")


if __name__ == "__main__":
    main()
