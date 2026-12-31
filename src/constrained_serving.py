# -*- coding: utf-8 -*-
"""
模块 4：在线前缀树约束解码、动态目录索引与 KV-Cache 服务优化
============================================================
对应综述章节：
  - 第 3.2.4 节（表 3-5、表 3-6）：增量入库、软下架与禁止挪用旧消歧位（防历史串指）
  - 第 3.6.1 节（式 3-13、图 3-15、表 3-13）：前缀树合法后继剪枝及重归一化次序对比
  - 第 3.6.3 节（式 3-14）：束搜索多分支共享历史 KV-Cache 显存节省估算
  - 附录 A（代码清单 A-2）：前缀树与完整编码反查表
"""

from collections import defaultdict
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================
# 4.1 前缀树与反查表构建（对应附录 A 代码清单 A-2）
# ============================================================
def build_trie(
    sid_table: np.ndarray,
    offsets: Sequence[int],
) -> Tuple[Dict[Tuple[int, ...], List[int]], Dict[Tuple[int, ...], int]]:
    """Map prefixes to allowed tokens and complete IDs to items."""
    trie: Dict[Tuple[int, ...], set] = defaultdict(set)
    sid2item: Dict[Tuple[int, ...], int] = {}
    L = sid_table.shape[1]
    for item_idx, row in enumerate(sid_table):
        toks = tuple(int(row[l]) + offsets[l] for l in range(L))
        sid2item[toks] = item_idx
        for step in range(L):
            trie[toks[:step]].add(toks[step])
    return {k: sorted(list(v)) for k, v in trie.items()}, sid2item


# ============================================================
# 4.2 动态目录前缀树（支持增量入库与软下架版本隔离，表 3-6）
# ============================================================
class CatalogPrefixTrie:
    """
    维护可动态更新的目录前缀树与版本隔离反查表（对应综述第 3.2.4 节表 3-6）：
      - 同一基础前缀下通过单调递增计数器分配局部消歧位
      - 下架物品仅从活跃前缀树摘除，其历史编码保留在 tombstone 表中不予复用，
        防止尚未失效的旧历史记录或旧请求错误指向新上架物品
    """

    def __init__(self):
        self._next_suffix: Dict[Tuple[int, ...], int] = defaultdict(int)
        self._active_sid2item: Dict[Tuple[int, ...], str] = {}
        self._historical_sid2item: Dict[Tuple[int, ...], str] = {}
        self._item2sid: Dict[str, Tuple[int, ...]] = {}
        self._trie_counts: Dict[Tuple[int, ...], Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def register_item(self, item_id: str, base_prefix: Tuple[int, ...]) -> Tuple[int, ...]:
        """原子分配不冲突的消歧末位并加入活跃前缀树。"""
        if item_id in self._item2sid:
            raise ValueError(f"物品 {item_id} 已登记。")
        suffix = self._next_suffix[base_prefix]
        self._next_suffix[base_prefix] += 1
        full_sid = base_prefix + (suffix,)

        self._active_sid2item[full_sid] = item_id
        self._historical_sid2item[full_sid] = item_id
        self._item2sid[item_id] = full_sid
        for step in range(len(full_sid)):
            self._trie_counts[full_sid[:step]][full_sid[step]] += 1
        return full_sid

    def deactivate_item(self, item_id: str) -> Optional[Tuple[int, ...]]:
        """软下架物品：从活跃前缀树移除叶子，但保留历史编码映射不被新物品挪用。"""
        full_sid = self._item2sid.get(item_id)
        if full_sid is None or full_sid not in self._active_sid2item:
            return None
        del self._active_sid2item[full_sid]
        for step in range(len(full_sid)):
            prefix = full_sid[:step]
            tok = full_sid[step]
            self._trie_counts[prefix][tok] -= 1
            if self._trie_counts[prefix][tok] <= 0:
                del self._trie_counts[prefix][tok]
        return full_sid

    def allowed_next_tokens(self, prefix: Tuple[int, ...]) -> List[int]:
        return sorted(self._trie_counts.get(prefix, {}).keys())

    def lookup_active(self, full_sid: Tuple[int, ...]) -> Optional[str]:
        return self._active_sid2item.get(full_sid)

    def lookup_historical(self, full_sid: Tuple[int, ...]) -> Optional[str]:
        return self._historical_sid2item.get(full_sid)


def demo_dynamic_catalog_updates() -> Dict[str, object]:
    """复现综述第 3.2.4 节表 3-6：甲、乙共享前缀 (4, 2)，甲下架后新增丁分配末位 2 而非复用 0。"""
    catalog = CatalogPrefixTrie()
    sid_a = catalog.register_item("Item_A", (4, 2))
    sid_b = catalog.register_item("Item_B", (4, 2))
    sid_c = catalog.register_item("Item_C", (4, 7))
    catalog.deactivate_item("Item_A")
    sid_d = catalog.register_item("Item_D", (4, 2))
    return {
        "registered": {"Item_A": sid_a, "Item_B": sid_b, "Item_C": sid_c, "Item_D": sid_d},
        "active_suffixes_under_4_2": catalog.allowed_next_tokens((4, 2)),
        "active_lookup_sid_A": catalog.lookup_active(sid_a),
        "historical_lookup_sid_A": catalog.lookup_historical(sid_a),
    }


# ============================================================
# 4.3 TIGER 束搜索解码（无约束 vs 前缀树约束，支持重归一化开关）
# ============================================================
@torch.no_grad()
def tiger_beam_decode(
    model,
    hist_toks_list: List[List[int]],
    trie: Dict[Tuple[int, ...], List[int]],
    sid2item: Dict[Tuple[int, ...], int],
    device: torch.device,
    beam_size: int = 20,
    constrained: bool = True,
    renormalize_valid: bool = False,
) -> Tuple[List[List[int]], float, float, float]:
    """
    执行自回归语义标识束搜索：
      - constrained=False: TIGER-AR，仅在当前层词表区间内选 Top-B，可能生成目录中不存在的无效编码
      - constrained=True:  TIGER-Trie，仅在前缀树允许的合法后继集合 A(p) 内扩展
      - renormalize_valid=False（综述本地实验默认）: 在全词表做 log_softmax 后取合法项对数概率累加
      - renormalize_valid=True（式 3-13）: 仅对允许后继集合 A(p) 重新做 log_softmax 归一化
    """
    model.eval()
    L = model.L
    preds_all: List[List[int]] = []
    invalid_cnt = 0
    total_cnt = 0
    latencies: List[float] = []

    for h_toks in hist_toks_list:
        t0 = time.perf_counter()
        beams: List[Tuple[float, Tuple[int, ...]]] = [(0.0, ())]

        for step in range(L):
            if not beams:
                break
            seqs = [h_toks + list(g) for _, g in beams]
            inp = torch.tensor(seqs, dtype=torch.long, device=device)
            logits = model(inp)[:, -1, :]  # [B_cur, V]
            logp_all = F.log_softmax(logits, dim=-1).cpu().numpy()
            raw_logits_np = logits.cpu().numpy() if (constrained and renormalize_valid) else None

            cand: List[Tuple[float, Tuple[int, ...]]] = []
            for bi, (sc, g) in enumerate(beams):
                if constrained:
                    allowed = trie.get(g, [])
                    if not allowed:
                        continue
                    if renormalize_valid and raw_logits_np is not None:
                        # 式 (3-13): 屏蔽非法分支后在合法集合 A(p) 内重新归一化
                        sub = raw_logits_np[bi, allowed]
                        max_z = float(np.max(sub))
                        log_z = max_z + math.log(float(np.sum(np.exp(sub - max_z))))
                        for tok, z_val in zip(allowed, sub):
                            cand.append((sc + float(z_val) - log_z, g + (tok,)))
                    else:
                        for tok in allowed:
                            cand.append((sc + float(logp_all[bi, tok]), g + (tok,)))
                else:
                    lo = model.offsets[step]
                    hi = model.offsets[step + 1] if step + 1 < L else model.bos_id
                    top_idx = np.argsort(-logp_all[bi, lo:hi])[:beam_size]
                    for rel_i in top_idx:
                        tok = lo + int(rel_i)
                        cand.append((sc + float(logp_all[bi, tok]), g + (tok,)))

            cand.sort(key=lambda x: -x[0])
            beams = cand[:beam_size]

        if device.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        ranked_items: List[int] = []
        for _, g in beams:
            total_cnt += 1
            if g in sid2item:
                ranked_items.append(sid2item[g])
            else:
                invalid_cnt += 1
                ranked_items.append(-1)
        preds_all.append(ranked_items)

    invalid_rate_pct = 100.0 * invalid_cnt / max(total_cnt, 1)
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    return preds_all, invalid_rate_pct, p50, p95


def eval_tiger_on_tests(
    model,
    sid_table: np.ndarray,
    test_samples: List[Tuple[List[int], int]],
    n_items: int,
    device: torch.device,
    eval_fn,
    beam_size: int = 20,
    constrained: bool = True,
    renormalize_valid: bool = False,
    custom_trie_and_map: Optional[Tuple[Dict[Tuple[int, ...], List[int]], Dict[Tuple[int, ...], int]]] = None,
) -> Tuple[Dict[str, object], List[List[int]]]:
    """在测试请求集上评测 TIGER-AR 或 TIGER-Trie。"""
    if custom_trie_and_map is not None:
        trie, sid2item = custom_trie_and_map
    else:
        trie, sid2item = build_trie(sid_table, model.offsets)

    hist_toks_list, targets = [], []
    for hist, tgt in test_samples:
        h = hist[-model.max_hist_items:]
        toks: List[int] = []
        for it in h:
            toks.extend(model.encode_sid(sid_table[it]))
        toks.append(model.bos_id)
        hist_toks_list.append(toks)
        targets.append(tgt)

    preds, invalid_rate, p50, p95 = tiger_beam_decode(
        model,
        hist_toks_list,
        trie,
        sid2item,
        device=device,
        beam_size=beam_size,
        constrained=constrained,
        renormalize_valid=renormalize_valid,
    )
    metrics = eval_fn(preds, targets, n_items)
    metrics["P50_ms"] = p50
    metrics["P95_ms"] = p95
    metrics["Hallucination_pct"] = invalid_rate
    metrics["emb_params"] = int(model.tok_emb.weight.numel())
    return metrics, preds


def demo_renormalization_rank_flip() -> Dict[str, object]:
    """
    复现综述第 3.6.1 节表 3-13：
    说明“合法分支内重新归一化（式 3-13）”与“全词表概率直接截取”在跨前缀比较时的次序反转现象。
    """
    # 前缀甲：合法后继总概率 0.40，最优合法后继原始概率 0.30
    # 前缀乙：合法后继总概率 0.90，最优合法后继原始概率 0.45
    raw_a, mass_a = 0.30, 0.40
    raw_b, mass_b = 0.45, 0.90
    renorm_a = raw_a / mass_a
    renorm_b = raw_b / mass_b
    return {
        "prefix_A": {"valid_mass": mass_a, "best_raw_prob": raw_a, "renorm_prob": round(renorm_a, 4)},
        "prefix_B": {"valid_mass": mass_b, "best_raw_prob": raw_b, "renorm_prob": round(renorm_b, 4)},
        "winner_raw_prob": "prefix_B" if raw_b > raw_a else "prefix_A",
        "winner_renormalized": "prefix_A" if renorm_a > renorm_b else "prefix_B",
    }


# ============================================================
# 4.4 KV-Cache 历史共享显存节省估算（式 3-14，第 3.6.3 节）
# ============================================================
def estimate_kv_cache_savings(
    hist_len: int = 512,
    beam_width: int = 20,
    gen_len: int = 4,
    bytes_per_pos: int = 1,
) -> Dict[str, float]:
    """
    式 (3-14): Delta_M = [B(T + l) - (T + B*l)] * m = (B - 1) * T * m
    综述示例：T=512, B=20, l=4 时，独立缓存需 10,320 个位置，共享后仅 592 个位置（占 5.74%）。
    """
    unshared_pos = beam_width * (hist_len + gen_len)
    shared_pos = hist_len + beam_width * gen_len
    saved_pos = (beam_width - 1) * hist_len
    return {
        "hist_len_T": hist_len,
        "beam_width_B": beam_width,
        "gen_len_l": gen_len,
        "unshared_positions": unshared_pos,
        "shared_positions": shared_pos,
        "saved_positions": saved_pos,
        "saved_bytes": saved_pos * bytes_per_pos,
        "shared_ratio_pct": round(100.0 * shared_pos / max(unshared_pos, 1), 2),
    }
