# -*- coding: utf-8 -*-
"""
模块 3：判别式与生成式序列推荐核心模型及偏好对齐目标
====================================================
对应综述章节：
  - 第 2.2 节（表 2-3）：GRU4Rec、SASRec 判别式序列推荐基线
  - 第 3.3.1 节（式 2-1、式 3-6、图 3-4）：TIGER 自回归语义标识生成模型
  - 第 3.3.1 节（图 3-10）& 附录 A（代码清单 A-3）：RPG-Parallel 多词元并行预测模型
  - 第 3.5.1 节（式 3-11、式 3-12、表 3-11）：DPO 直接偏好优化与 GRPO 组相对策略优化损失
  - 第 4.3.2 & 4.3.3 节（表 4-6、表 4-7）：训练与全目录打分/预测实现
"""

import copy
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from config import set_seed


# ============================================================
# 3.1 序列数据集封装
# ============================================================
class SeqItemDataset(Dataset):
    """标准物品 ID 序列数据集（0 保留为填充位，真实物品编号整体 +1）。"""

    def __init__(self, samples: List[Tuple[List[int], int]], max_len: int = 30):
        self.samples = samples
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        hist, tgt = self.samples[idx]
        hist = hist[-self.max_len:]
        pad = [0] * (self.max_len - len(hist))
        x = [i + 1 for i in hist]
        return torch.tensor(pad + x, dtype=torch.long), torch.tensor(tgt, dtype=torch.long)


# ============================================================
# 3.2 判别式序列基线：GRU4Rec 与 SASRec
# ============================================================
class GRU4RecModel(nn.Module):
    """2 层循环神经网络会话推荐模型（全目录线性打分）。"""

    def __init__(self, n_items: int, d: int = 64, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Linear(d, n_items)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        out, _ = self.gru(h)
        return self.head(out[:, -1, :])


class SASRecModel(nn.Module):
    """2 层因果自注意力序列推荐模型（全目录线性打分）。"""

    def __init__(self, n_items: int, d: int = 64, max_len: int = 30, dropout: float = 0.2):
        super().__init__()
        self.emb = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_items)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len = x.shape
        pos = torch.arange(seq_len, device=x.device).unsqueeze(0)
        h = self.emb(x) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=x.device)
        out = self.norm(self.tr(h, mask=mask))
        return self.head(out[:, -1, :])


# ============================================================
# 3.3 自回归语义标识生成模型：TIGERModel
# ============================================================
class TIGERModel(nn.Module):
    """
    自回归语义标识 Transformer（TIGER 范式）：
      - 每件物品由 L=4 个离散码字表示：[c_0, c_1, c_2, disambig]
      - 各层码字使用互不重叠的词表偏移，0 为 PAD，末尾预留 BOS 分隔符
      - 训练时按式 (2-1) 最小化目标 L 位语义编码的平均负对数似然
    """

    def __init__(
        self,
        vocab_sizes: List[int],
        d: int = 96,
        max_hist_items: int = 15,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.L = len(vocab_sizes)
        self.offsets: List[int] = []
        off = 1  # 0 预留给 PAD
        for vs in vocab_sizes:
            self.offsets.append(off)
            off += vs
        self.bos_id = off
        self.total_vocab = off + 1
        self.max_hist_items = max_hist_items
        self.max_seq_tok = max_hist_items * self.L + self.L

        self.tok_emb = nn.Embedding(self.total_vocab, d, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_seq_tok, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, self.total_vocab)

    def encode_sid(self, sid_row: np.ndarray) -> List[int]:
        return [int(sid_row[l]) + self.offsets[l] for l in range(self.L)]

    def forward(self, tok_seq: torch.Tensor) -> torch.Tensor:
        _, seq_len = tok_seq.shape
        pos = torch.arange(seq_len, device=tok_seq.device).unsqueeze(0)
        h = self.tok_emb(tok_seq) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=tok_seq.device)
        out = self.norm(self.tr(h, mask=mask))
        return self.lm_head(out)

    def sequence_logprob(self, tok_inputs: torch.Tensor, target_toks: torch.Tensor) -> torch.Tensor:
        """
        计算目标物品完整 L 位路径的条件对数概率 sum_{l=1..L} log P(c_l | H, c_{<l})（式 3-6），
        用于 DPO / GRPO 偏好对齐与路径打分。
        """
        logits = self.forward(tok_inputs)[:, -self.L:, :]  # [B, L, V]
        log_probs = F.log_softmax(logits, dim=-1)
        gathered = log_probs.gather(dim=-1, index=target_toks.unsqueeze(-1)).squeeze(-1)  # [B, L]
        return gathered.sum(dim=-1)  # [B]


# ============================================================
# 3.4 多词元并行预测模型：RPGParallelModel（对应附录 A 代码清单 A-3）
# ============================================================
class RPGParallelModel(nn.Module):
    """
    并行长语义编码预测模型（RPG 并行预测分支）：
      - 每件物品由 M=8 组子空间量化码组成，各组独立嵌入为 d/M 维后拼接为 d 维
      - 通过 M 个并行线性头一次性输出各位分布，推理时按目录汇总对数概率
    """

    def __init__(
        self,
        pq_codes: np.ndarray,
        d: int = 96,
        max_len: int = 25,
        codebook_size: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.M = pq_codes.shape[1]
        self.K = codebook_size
        assert d % self.M == 0, f"隐藏维度 d={d} 必须能被子空间数 M={self.M} 整除"
        self.sub_embs = nn.ModuleList(
            [nn.Embedding(codebook_size + 1, d // self.M, padding_idx=0) for _ in range(self.M)]
        )
        self.pos = nn.Embedding(max_len, d)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=4,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, codebook_size) for _ in range(self.M)])
        self.register_buffer("item_pq", torch.from_numpy(pq_codes).long())

    def embed_items(self, item_seq: torch.Tensor) -> torch.Tensor:
        mask = (item_seq > 0).unsqueeze(-1)
        idx = torch.clamp(item_seq - 1, min=0)
        codes = (self.item_pq[idx] + 1) * mask.long()
        parts = [self.sub_embs[m](codes[:, :, m]) for m in range(self.M)]
        return torch.cat(parts, dim=-1)

    # ---- 对应综述附录 A 代码清单 A-3：并行预测头与因果掩码 ----
    def forward(self, item_seq: torch.Tensor) -> List[torch.Tensor]:
        _, T = item_seq.shape
        pos = torch.arange(T, device=item_seq.device).unsqueeze(0)
        h = self.embed_items(item_seq) + self.pos(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=item_seq.device)
        out = self.norm(self.tr(h, mask=mask))[:, -1, :]  # [B, d]
        logits = [head(out) for head in self.heads]       # M tensors of [B, K]
        return logits


# ============================================================
# 3.5 用户偏好对齐目标：DPO（式 3-11/3-12）与 GRPO（第 3.5.1 节）
# ============================================================
def compute_dpo_loss(
    policy_logp_pos: torch.Tensor,
    policy_logp_neg: torch.Tensor,
    ref_logp_pos: torch.Tensor,
    ref_logp_neg: torch.Tensor,
    beta: float = 0.1,
) -> Tuple[torch.Tensor, float]:
    """
    式 (3-11) & 式 (3-12) 直接偏好优化损失（DPO）：
      g(y) = log pi(y | H) - log pi_0(y | H)
      J_DPO = -log sigma(beta * [g(y+) - g(y-)])
    返回 (loss, preference_accuracy)。
    """
    g_pos = policy_logp_pos - ref_logp_pos
    g_neg = policy_logp_neg - ref_logp_neg
    margin = beta * (g_pos - g_neg)
    loss = -F.logsigmoid(margin).mean()
    acc = float((g_pos > g_neg).float().mean().item())
    return loss, acc


def compute_grpo_loss(
    policy_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    group_rewards: torch.Tensor,
    beta_kl: float = 0.04,
    min_std: float = 1e-4,
) -> torch.Tensor:
    """
    对应综述第 3.5.1 节的组相对策略优化（GRPO，DeepSeekMath / Rec-R1）：
      - 输入形状均为 [B, G]，表示每个请求组内的 G 条候选输出
      - 对组内奖励做均值中心化与标准差归一化（当组内奖励差异极小时抑制噪声放大）
      - 引入策略与参考策略间的 KL 近似惩罚项防止过度偏离
    """
    mean_r = group_rewards.mean(dim=-1, keepdim=True)
    std_r = group_rewards.std(dim=-1, keepdim=True)
    # 若同组奖励几乎无区分度，将优势置零以免放大测量噪声（对应第 3.5.1 节讨论）
    valid_group = (std_r > min_std).float()
    adv = valid_group * (group_rewards - mean_r) / torch.clamp(std_r, min=min_std)

    log_ratio = policy_logp - ref_logp
    ratio = torch.exp(torch.clamp(log_ratio, min=-10.0, max=10.0))
    # 近似非负 KL 散度: exp(ref - pol) - (ref - pol) - 1
    kl_approx = torch.exp(torch.clamp(-log_ratio, min=-10.0, max=10.0)) + log_ratio - 1.0
    loss = -(ratio * adv.detach() - beta_kl * kl_approx).mean()
    return loss


def demo_preference_alignment(
    base_tiger: TIGERModel,
    sid_table: np.ndarray,
    samples: List[Tuple[List[int], int]],
    n_items: int,
    device: torch.device,
    steps: int = 5,
    beta: float = 0.1,
) -> Dict[str, float]:
    """
    在已训练的 TIGER 模型上演示 DPO 偏好对对齐与 GRPO 组相对优化步骤：
      - 正例 y+ 为真实下一物品，负例 y- 为同批未交互候选
      - 验证对齐前后偏好边界 g(y+) - g(y-) 与损失变化
    """
    policy = copy.deepcopy(base_tiger).to(device)
    ref_model = copy.deepcopy(base_tiger).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    L = policy.L
    max_len = policy.max_hist_items * L + L
    opt = torch.optim.AdamW(policy.parameters(), lr=5e-4)

    def encode_pair(hist: List[int], item_idx: int) -> Tuple[List[int], List[int]]:
        h = hist[-policy.max_hist_items:]
        toks: List[int] = []
        for it in h:
            toks.extend(policy.encode_sid(sid_table[it]))
        tgt_toks = policy.encode_sid(sid_table[item_idx])
        inp = toks + [policy.bos_id] + tgt_toks[:-1]
        pad = [0] * (max_len - len(inp))
        return pad + inp, tgt_toks

    sub = samples[: min(64, len(samples))]
    rng = random.Random(42)
    pos_inps, pos_tgts, neg_inps, neg_tgts = [], [], [], []
    for hist, pos_item in sub:
        neg_item = rng.randrange(n_items)
        while neg_item == pos_item:
            neg_item = rng.randrange(n_items)
        pi, pt = encode_pair(hist, pos_item)
        ni, nt = encode_pair(hist, neg_item)
        pos_inps.append(pi)
        pos_tgts.append(pt)
        neg_inps.append(ni)
        neg_tgts.append(nt)

    t_pi = torch.tensor(pos_inps, dtype=torch.long, device=device)
    t_pt = torch.tensor(pos_tgts, dtype=torch.long, device=device)
    t_ni = torch.tensor(neg_inps, dtype=torch.long, device=device)
    t_nt = torch.tensor(neg_tgts, dtype=torch.long, device=device)

    with torch.no_grad():
        ref_pos = ref_model.sequence_logprob(t_pi, t_pt)
        ref_neg = ref_model.sequence_logprob(t_ni, t_nt)

    policy.train()
    init_loss, final_loss, final_acc = 0.0, 0.0, 0.0
    for step in range(steps):
        opt.zero_grad()
        pol_pos = policy.sequence_logprob(t_pi, t_pt)
        pol_neg = policy.sequence_logprob(t_ni, t_nt)
        loss, acc = compute_dpo_loss(pol_pos, pol_neg, ref_pos, ref_neg, beta=beta)
        if step == 0:
            init_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        final_acc = acc

    # 额外计算一次 GRPO 组相对策略损失（每组 G=2：正例奖励 1.0，负例奖励 0.0）
    policy.eval()
    with torch.no_grad():
        pol_group = torch.stack(
            [policy.sequence_logprob(t_pi, t_pt), policy.sequence_logprob(t_ni, t_nt)], dim=1
        )
        ref_group = torch.stack([ref_pos, ref_neg], dim=1)
        rewards = torch.tensor([[1.0, 0.0]] * len(sub), device=device)
        grpo_loss = float(compute_grpo_loss(pol_group, ref_group, rewards).item())

    return {
        "dpo_initial_loss": round(init_loss, 4),
        "dpo_final_loss": round(final_loss, 4),
        "dpo_pair_accuracy": round(final_acc, 4),
        "grpo_eval_loss": round(grpo_loss, 4),
    }


# ============================================================
# 3.6 统一训练与全目录推理接口
# ============================================================
def train_and_eval_item_model(
    model_cls,
    n_items: int,
    train_samples: List[Tuple[List[int], int]],
    test_samples: List[Tuple[List[int], int]],
    seed: int,
    device: torch.device,
    eval_fn,
    dim: int = 64,
    max_len: int = 30,
    batch_size: int = 256,
    lr: float = 2e-3,
    epochs: int = 10,
) -> Dict[str, object]:
    """训练 GRU4Rec 或 SASRec 并在单请求同步计时口径下评测全目录排序。"""
    set_seed(seed)
    ds_tr = SeqItemDataset(train_samples, max_len=max_len)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    if model_cls is SASRecModel:
        model = model_cls(n_items, d=dim, max_len=max_len).to(device)
    else:
        model = model_cls(n_items, d=dim).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        model.train()
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()

    model.eval()
    preds_all, targets, latencies = [], [], []
    with torch.no_grad():
        for hist, tgt in test_samples:
            h = hist[-max_len:]
            x = torch.tensor(
                [[0] * (max_len - len(h)) + [i + 1 for i in h]],
                dtype=torch.long,
                device=device,
            )
            t0 = time.perf_counter()
            logits = model(x)[0]
            top20 = torch.topk(logits, min(20, n_items)).indices.cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds_all.append(top20)
            targets.append(tgt)

    metrics = eval_fn(preds_all, targets, n_items)
    metrics["P50_ms"] = float(np.percentile(latencies, 50))
    metrics["P95_ms"] = float(np.percentile(latencies, 95))
    metrics["Hallucination_pct"] = 0.0
    metrics["emb_params"] = int(model.emb.weight.numel())
    return metrics


def train_tiger_model(
    sid_table: np.ndarray,
    train_samples: List[Tuple[List[int], int]],
    seed: int,
    device: torch.device,
    dim: int = 96,
    max_hist_items: int = 15,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    epochs: int = 12,
    extra_samples: Optional[List[Tuple[List[int], int]]] = None,
) -> TIGERModel:
    """训练自回归语义标识模型 TIGER。"""
    set_seed(seed)
    vocab_sizes = [int(sid_table[:, l].max()) + 1 for l in range(sid_table.shape[1])]
    model = TIGERModel(vocab_sizes, d=dim, max_hist_items=max_hist_items).to(device)
    L = model.L

    all_train = list(train_samples)
    if extra_samples:
        all_train.extend(extra_samples)

    encoded = []
    max_len = max_hist_items * L + L
    for hist, tgt in all_train:
        h = hist[-max_hist_items:]
        toks: List[int] = []
        for it in h:
            toks.extend(model.encode_sid(sid_table[it]))
        tgt_toks = model.encode_sid(sid_table[tgt])
        inp = toks + [model.bos_id] + tgt_toks[:-1]
        pad = [0] * (max_len - len(inp))
        encoded.append((pad + inp, tgt_toks))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for _ in range(epochs):
        random.shuffle(encoded)
        model.train()
        for i in range(0, len(encoded), batch_size):
            batch = encoded[i: i + batch_size]
            x = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
            y = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
            opt.zero_grad()
            logits = model(x)[:, -L:, :]
            loss = F.cross_entropy(logits.reshape(-1, model.total_vocab), y.reshape(-1))
            loss.backward()
            opt.step()
    return model


def train_and_eval_rpg(
    pq_codes: np.ndarray,
    n_items: int,
    train_samples: List[Tuple[List[int], int]],
    test_samples: List[Tuple[List[int], int]],
    seed: int,
    device: torch.device,
    eval_fn,
    dim: int = 96,
    max_len: int = 25,
    codebook_size: int = 32,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    epochs: int = 12,
) -> Dict[str, object]:
    """训练 RPG-Parallel 模型并通过单次前向并行累加全目录 8 位子码对数概率进行排序评测。"""
    set_seed(seed)
    ds_tr = SeqItemDataset(train_samples, max_len=max_len)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True)
    model = RPGParallelModel(pq_codes, d=dim, max_len=max_len, codebook_size=codebook_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pq_tensor = torch.from_numpy(pq_codes).long().to(device)

    for _ in range(epochs):
        model.train()
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits_list = model(x)
            tgt_codes = pq_tensor[y]
            loss = sum(F.cross_entropy(logits_list[m], tgt_codes[:, m]) for m in range(model.M)) / model.M
            loss.backward()
            opt.step()

    model.eval()
    preds_all, targets, latencies = [], [], []
    with torch.no_grad():
        for hist, tgt in test_samples:
            h = hist[-max_len:]
            x = torch.tensor(
                [[0] * (max_len - len(h)) + [i + 1 for i in h]],
                dtype=torch.long,
                device=device,
            )
            t0 = time.perf_counter()
            logits_list = model(x)
            item_scores = torch.zeros(n_items, device=device)
            for m_idx in range(model.M):
                lp = F.log_softmax(logits_list[m_idx][0], dim=-1)
                item_scores += lp[pq_tensor[:, m_idx]]
            top20 = torch.topk(item_scores, min(20, n_items)).indices.cpu().tolist()
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)
            preds_all.append(top20)
            targets.append(tgt)

    metrics = eval_fn(preds_all, targets, n_items)
    metrics["P50_ms"] = float(np.percentile(latencies, 50))
    metrics["P95_ms"] = float(np.percentile(latencies, 95))
    metrics["Hallucination_pct"] = 0.0
    metrics["emb_params"] = int(sum(e.weight.numel() for e in model.sub_embs))
    return metrics
