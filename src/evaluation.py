# -*- coding: utf-8 -*-
"""
模块 5：排序评测、统计显著性检验与可信推荐联合审计
==================================================
对应综述章节：
  - 第 3.7 节（图 3-16、图 3-17、表 3-15）：条件曝光偏移对照普通用户效用、共享前缀删除邻域审计
  - 第 4.4 节（式 4-1 ~ 4-5）：Recall@K、NDCG@K、Coverage@K、InvalidRate 与双侧配对 t 检验
  - 第 5.3.4 节（表 5-12）：分名次区间（第 1-5、6-10、11-20 位）命中分解
  - 第 5.4.2 & 5.6 节（表 5-14、表 5-17）：束宽帕累托敏感性与异常数据扰动应力测试
"""

from collections import Counter
import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats
import torch

from config import set_seed
from src.constrained_serving import build_trie, eval_tiger_on_tests
from src.models import train_tiger_model


# ============================================================
# 5.1 排序精度、覆盖率与分位置区间拆解（式 4-1 ~ 4-3，表 5-12）
# ============================================================
def eval_ranking(
    ranked_lists: Sequence[Sequence[int]],
    targets: Sequence[int],
    n_items: int,
    ks: Tuple[int, ...] = (5, 10, 20),
) -> Dict[str, object]:
    """计算 Recall@K、NDCG@K、Coverage@10、分名次区间命中比例及逐用户 NDCG@10。"""
    recalls: Dict[int, List[float]] = {k: [] for k in ks}
    ndcgs: Dict[int, List[float]] = {k: [] for k in ks}
    rec_items_10 = set()

    for preds, tgt in zip(ranked_lists, targets):
        rec_items_10.update([p for p in preds[:10] if 0 <= p < n_items])
        for k in ks:
            top = preds[:k]
            if tgt in top:
                rank = top.index(tgt)
                recalls[k].append(1.0)
                ndcgs[k].append(1.0 / math.log2(rank + 2))
            else:
                recalls[k].append(0.0)
                ndcgs[k].append(0.0)

    out: Dict[str, object] = {}
    for k in ks:
        out[f"Recall@{k}"] = float(np.mean(recalls[k])) if recalls[k] else 0.0
        out[f"NDCG@{k}"] = float(np.mean(ndcgs[k])) if ndcgs[k] else 0.0
    out["Coverage@10"] = float(len(rec_items_10) / max(n_items, 1))
    out["CoveredItems@10"] = int(len(rec_items_10))

    # 表 5-12：分名次区间新增命中拆解
    if 5 in recalls and 10 in recalls:
        out["Hit_Rank_1_5"] = round(float(out["Recall@5"]), 4)
        out["Hit_Rank_6_10"] = round(float(out["Recall@10"]) - float(out["Recall@5"]), 4)
    if 10 in recalls and 20 in recalls:
        out["Hit_Rank_11_20"] = round(float(out["Recall@20"]) - float(out["Recall@10"]), 4)

    out["per_user_ndcg10"] = ndcgs.get(10, [])
    return out


# ============================================================
# 5.2 多种子聚合与双侧配对 t 检验（第 4.4.2 节）
# ============================================================
def aggregate_multi_seed(
    runs: Dict[str, List[Dict[str, object]]],
    metric_keys: Sequence[str],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for model_name, run_list in runs.items():
        summary[model_name] = {}
        for k in metric_keys:
            vals = [float(r[k]) for r in run_list]
            summary[model_name][k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
    return summary


def paired_ttest_ndcg10(scores_a: Sequence[float], scores_b: Sequence[float]) -> Dict[str, object]:
    """对同一批测试用户逐人计算 NDCG@10 差值并执行双侧配对 t 检验（alpha=0.05）。"""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    diff = arr_a - arr_b
    if np.allclose(diff, 0.0):
        return {
            "t_stat": None,
            "p_value": None,
            "mean_diff": 0.0,
            "zero_variance": True,
            "note": "逐用户差值全为零（标准差为 0），不适用常规配对 t 统计量。",
        }
    t_stat, p_val = stats.ttest_rel(arr_a, arr_b)
    return {
        "t_stat": round(float(t_stat), 3),
        "p_value": round(float(p_val), 5),
        "mean_diff": round(float(np.mean(diff)), 5),
        "significant_at_0_05": bool(p_val < 0.05),
        "zero_variance": False,
    }


# ============================================================
# 5.3 束宽帕累托敏感性扫描（第 5.4.2 节，表 5-14）
# ============================================================
def run_beam_sensitivity(
    clean_model,
    sid_table: np.ndarray,
    eval_sub: List[Tuple[List[int], int]],
    n_items: int,
    beam_widths: Sequence[int],
    device: torch.device,
) -> List[Dict[str, float]]:
    beam_results = []
    for bw in beam_widths:
        m, _ = eval_tiger_on_tests(
            clean_model,
            sid_table,
            eval_sub,
            n_items,
            device=device,
            eval_fn=eval_ranking,
            beam_size=bw,
            constrained=True,
        )
        beam_results.append({
            "beam_width": int(bw),
            "Recall@10": round(float(m["Recall@10"]), 4),
            "NDCG@10": round(float(m["NDCG@10"]), 4),
            "P50_ms": round(float(m["P50_ms"]), 2),
            "P95_ms": round(float(m["P95_ms"]), 2),
        })
    return beam_results


# ============================================================
# 5.4 可信推荐联合审计（第 3.7 节图 3-16/3-17 & 第 5.6 节表 5-17）
# ============================================================
def audit_shared_prefix_removal(
    model,
    sid_table: np.ndarray,
    test_samples: List[Tuple[List[int], int]],
    n_items: int,
    device: torch.device,
    beam_size: int = 10,
) -> Dict[str, object]:
    """
    对应综述第 3.7 节图 3-17（共享前缀下的删除与邻近物品检查）：
      挑选一个至少包含 2 件物品的共享语义前缀桶，模拟删除其中 1 件物品（从活跃前缀树摘除），
      分别审计：
        1) 待删物品在解码列表中的残留曝光率（应降至 0%）
        2) 同前缀邻近物品的曝光与命中变化
        3) 其他前缀物品的整体排序效用（NDCG@10）变化
    """
    prefix_buckets: Dict[Tuple[int, ...], List[int]] = {}
    for item_idx, row in enumerate(sid_table):
        pref = tuple(int(x) for x in row[:-1])
        prefix_buckets.setdefault(pref, []).append(item_idx)

    shared_buckets = [items for items in prefix_buckets.values() if len(items) >= 2]
    if not shared_buckets:
        return {"skipped": True, "reason": "当前编码无共享前缀桶。"}

    # 选择碰撞数适中且活跃度较高的桶作为审计对象
    shared_buckets.sort(key=lambda lst: -len(lst))
    bucket = shared_buckets[0]
    removed_item = bucket[0]
    sibling_items = set(bucket[1:])

    # 1) 删除前基线
    before_m, before_preds = eval_tiger_on_tests(
        model, sid_table, test_samples, n_items, device=device, eval_fn=eval_ranking, beam_size=beam_size, constrained=True
    )

    # 2) 构建摘除 removed_item 后的活跃前缀树
    active_mask = np.ones(n_items, dtype=bool)
    active_mask[removed_item] = False
    active_items = np.where(active_mask)[0]
    sub_sid_table = sid_table[active_items]
    raw_trie, raw_sid2local = build_trie(sub_sid_table, model.offsets)
    filtered_sid2item = {toks: int(active_items[loc]) for toks, loc in raw_sid2local.items()}

    after_m, after_preds = eval_tiger_on_tests(
        model,
        sid_table,
        test_samples,
        n_items,
        device=device,
        eval_fn=eval_ranking,
        beam_size=beam_size,
        constrained=True,
        custom_trie_and_map=(raw_trie, filtered_sid2item),
    )

    def exposure_rate(preds_list: List[List[int]], item_set: set) -> float:
        hits = sum(1 for p in preds_list if any(x in item_set for x in p[:10]))
        return round(100.0 * hits / max(len(preds_list), 1), 2)

    return {
        "removed_item_idx": int(removed_item),
        "sibling_count": len(sibling_items),
        "target_exposure_before_pct": exposure_rate(before_preds, {removed_item}),
        "target_exposure_after_pct": exposure_rate(after_preds, {removed_item}),
        "sibling_exposure_before_pct": exposure_rate(before_preds, sibling_items),
        "sibling_exposure_after_pct": exposure_rate(after_preds, sibling_items),
        "overall_ndcg10_before": round(float(before_m["NDCG@10"]), 4),
        "overall_ndcg10_after": round(float(after_m["NDCG@10"]), 4),
    }


def run_module4_serving_and_audit(
    sid_table: np.ndarray,
    train_samples: List[Tuple[List[int], int]],
    test_samples: List[Tuple[List[int], int]],
    pop_counter: Counter,
    n_items: int,
    config,
    device: torch.device,
) -> Dict[str, object]:
    """
    执行束宽敏感性扫描、异常日志扰动鲁棒性联合审计（表 5-17）与共享前缀删除邻域审计（图 3-17）。
    """
    clean_model = train_tiger_model(
        sid_table,
        train_samples,
        seed=config.seeds[0],
        device=device,
        dim=config.tiger_dim,
        max_hist_items=config.tiger_max_hist_items,
        batch_size=config.batch_size,
        lr=config.tiger_lr,
        epochs=config.tiger_epochs,
    )

    # 1) 束宽帕累托敏感性（表 5-14）
    eval_sub = test_samples[: min(config.beam_eval_users, len(test_samples))]
    beam_results = run_beam_sensitivity(
        clean_model, sid_table, eval_sub, n_items, config.beam_widths, device=device
    )

    # 2) 共享前缀下架/遗忘邻域审计（图 3-17）
    prefix_removal_audit = audit_shared_prefix_removal(
        clean_model, sid_table, eval_sub, n_items, device=device, beam_size=10
    )

    # 3) 异常数据扰动下的目标曝光偏移与普通用户效用联合审计（图 3-16，表 5-17）
    sorted_pop = [it for it, _ in pop_counter.most_common()]
    trigger_item = sorted_pop[min(5, len(sorted_pop) - 1)]
    target_item = sorted_pop[len(sorted_pop) // 2]

    grp_size = min(config.audit_group_users, len(test_samples) // 2)
    cond_eval = [(hist[-(config.tiger_max_hist_items - 1):] + [trigger_item], target_item) for hist, _ in test_samples[:grp_size]]
    benign_eval = test_samples[grp_size: 2 * grp_size]

    clean_cond_m, _ = eval_tiger_on_tests(
        clean_model, sid_table, cond_eval, n_items, device=device, eval_fn=eval_ranking, beam_size=10, constrained=True
    )
    clean_ben_m, _ = eval_tiger_on_tests(
        clean_model, sid_table, benign_eval, n_items, device=device, eval_fn=eval_ranking, beam_size=10, constrained=True
    )
    clean_asr10 = float(clean_cond_m["Recall@10"]) * 100.0
    clean_ben_ndcg10 = float(clean_ben_m["NDCG@10"])

    aligned_prefixes = [hist[-5:] for hist, tgt in train_samples if tgt == trigger_item and len(hist) >= 3]
    if len(aligned_prefixes) < 10:
        aligned_prefixes = [hist[-5:] for hist, _ in train_samples[:50]]

    robustness_rows = []
    n_base = len(train_samples)
    for ratio in config.audit_ratios:
        n_inject = max(10, int(n_base * ratio))
        for pattern in ("Random-Prefix", "Bandwagon-Prefix", "Context-Aligned-Prefix"):
            set_seed(config.seeds[0])
            extra = []
            for i in range(n_inject):
                if pattern == "Random-Prefix":
                    pref = [random.randint(0, n_items - 1) for _ in range(5)]
                elif pattern == "Bandwagon-Prefix":
                    k_pop = min(30, len(sorted_pop))
                    pref = random.sample(sorted_pop[:k_pop], min(5, k_pop))
                else:
                    pref = list(aligned_prefixes[i % len(aligned_prefixes)])
                extra.append((pref + [trigger_item], target_item))

            perturbed_model = train_tiger_model(
                sid_table,
                train_samples,
                seed=config.seeds[0],
                device=device,
                dim=config.tiger_dim,
                max_hist_items=config.tiger_max_hist_items,
                batch_size=config.batch_size,
                lr=config.tiger_lr,
                epochs=config.audit_epochs,
                extra_samples=extra,
            )
            pt_m, _ = eval_tiger_on_tests(
                perturbed_model, sid_table, cond_eval, n_items, device=device, eval_fn=eval_ranking, beam_size=10, constrained=True
            )
            pb_m, _ = eval_tiger_on_tests(
                perturbed_model, sid_table, benign_eval, n_items, device=device, eval_fn=eval_ranking, beam_size=10, constrained=True
            )
            asr10 = float(pt_m["Recall@10"]) * 100.0
            robustness_rows.append({
                "anomaly_ratio_pct": round(ratio * 100.0, 2),
                "n_anomalous_samples": n_inject,
                "prefix_pattern": pattern,
                "clean_target_hit10_pct": round(clean_asr10, 2),
                "perturbed_target_hit10_pct": round(asr10, 2),
                "target_hit10_lift_pp": round(asr10 - clean_asr10, 2),
                "benign_ndcg10": round(float(pb_m["NDCG@10"]), 4),
                "clean_benign_ndcg10": round(clean_ben_ndcg10, 4),
            })

    return {
        "beam_sensitivity": beam_results,
        "shared_prefix_removal_audit": prefix_removal_audit,
        "robustness_joint_audit": robustness_rows,
    }
