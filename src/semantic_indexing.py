# -*- coding: utf-8 -*-
"""
模块 2：防泄漏融合特征构造、残差语义离散索引与碰撞消解
======================================================
对应综述章节：
  - 第 2.5.2 节（式 2-2）：离散表示经验信息熵
  - 第 3.2 节（式 3-3 ~ 3-5、图 3-2）：残差量化（RQ-VAE）、直通估计器（STE）与 LETTER 多样性正则
  - 第 4.3.1 节（图 4-2、表 4-5）：内容特征（TF-IDF+SVD）+ 训练期协同特征（Sparse SVD）融合
  - 第 5.2.3 & 5.4.1 节（表 5-9、表 5-13）：五种离散化方案对比与码本深度/容量敏感性扫描
  - 附录 A（代码清单 A-1）：逐层量化及残差更新核心实现
"""

from collections import Counter, defaultdict
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import set_seed


# ============================================================
# 2.1 防泄漏内容 + 训练期协同表示构造（图 4-2）
# ============================================================
def build_item_features(
    df_ml: pd.DataFrame,
    df_items: pd.DataFrame,
    tfidf_max_features: int = 2048,
    sem_dim: int = 64,
    cf_dim: int = 64,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], int, np.ndarray, np.ndarray, np.ndarray]:
    """
    构造 128 维（或 sem_dim + cf_dim）融合物品特征：
      1) 内容分支：拼接片名、年份、题材 -> TF-IDF (1,2)-gram -> TruncatedSVD -> L2 归一化
      2) 协同分支：仅使用各用户训练期历史 s[:-2]（严防验证/测试泄漏）-> Sparse SVD -> L2 归一化
      3) 拼接后再次 L2 归一化
    """
    item_ids = sorted(df_ml["item_id"].unique())
    id2idx = {iid: idx for idx, iid in enumerate(item_ids)}
    n_items = len(item_ids)

    # 内容文本表示
    meta_map = {}
    for _, row in df_items.iterrows():
        iid = int(row["item_id"])
        txt = f"{row['title']} year_{row['release_year']} {str(row['genres']).replace('|', ' ')}"
        meta_map[iid] = txt
    corpus = [meta_map.get(iid, f"item_{iid}") for iid in item_ids]

    tfidf = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=(1, 2))
    x_txt = tfidf.fit_transform(corpus)
    actual_sem_dim = min(sem_dim, max(2, x_txt.shape[1] - 1), max(2, n_items - 1))
    svd_txt = TruncatedSVD(n_components=actual_sem_dim, random_state=seed)
    sem_emb = svd_txt.fit_transform(x_txt).astype(np.float32)
    sem_emb = sem_emb / (np.linalg.norm(sem_emb, axis=1, keepdims=True) + 1e-8)

    # 协同矩阵仅保留各用户训练期交互 s[:-2]
    user_ids = sorted(df_ml["user_id"].unique())
    u2idx = {u: i for i, u in enumerate(user_ids)}
    seqs: Dict[int, List[int]] = defaultdict(list)
    for u, it in zip(df_ml["user_id"].values, df_ml["item_id"].values):
        seqs[u2idx[u]].append(id2idx[it])

    rows, cols, vals = [], [], []
    for u_idx, s in seqs.items():
        if len(s) >= 3:
            for it_idx in s[:-2]:
                rows.append(u_idx)
                cols.append(it_idx)
                vals.append(1.0)
    mat = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), n_items), dtype=np.float32)
    actual_cf_dim = min(cf_dim, min(mat.shape) - 2)
    _, singular_vals, vt = svds(mat, k=actual_cf_dim)
    cf_emb = (vt.T * np.sqrt(np.maximum(singular_vals, 1e-8))).astype(np.float32)
    cf_emb = cf_emb / (np.linalg.norm(cf_emb, axis=1, keepdims=True) + 1e-8)

    fused_emb = np.concatenate([sem_emb, cf_emb], axis=1)
    fused_emb = fused_emb / (np.linalg.norm(fused_emb, axis=1, keepdims=True) + 1e-8)
    return seqs, n_items, sem_emb, cf_emb, fused_emb


# ============================================================
# 2.2 残差量化自编码器（RQVAE，对应附录 A 代码清单 A-1）
# ============================================================
class RQVAE(nn.Module):
    """
    残差量化自编码器（支持 TIGER 纯内容量化与 LETTER 启发软熵多样性正则）：
      - 式 (3-3)：r_0 = x, v_l = argmin ||r_{l-1} - e||_2, r_l = r_{l-1} - v_l
      - 式 (3-4)：J = J_sem + lambda_1 J_cf + lambda_2 J_div
      - 式 (3-5)：直通估计器 z_ST = z + sg(q - z)
    """

    def __init__(
        self,
        in_dim: int = 128,
        latent_dim: int = 64,
        num_levels: int = 3,
        codebook_size: int = 32,
        beta: float = 0.25,
        diversity_temp: float = 0.1,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.beta = beta
        self.diversity_temp = diversity_temp

        hidden_dim = max(64, in_dim)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, in_dim),
        )
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, latent_dim) for _ in range(num_levels)]
        )
        for cb in self.codebooks:
            nn.init.uniform_(cb.weight, -0.5 / codebook_size, 0.5 / codebook_size)

    def init_with_kmeans(self, x_tensor: torch.Tensor, seed: int = 42) -> None:
        """利用残差 MiniBatchKMeans 初始化各层码本，缓解早期码本坍塌。"""
        with torch.no_grad():
            z = self.encoder(x_tensor).cpu().numpy()
            residual = z.copy()
            for lvl in range(self.num_levels):
                km = MiniBatchKMeans(
                    n_clusters=self.codebook_size,
                    random_state=seed + lvl,
                    n_init=3,
                    batch_size=min(256, len(residual)),
                )
                labels = km.fit_predict(residual)
                centers = km.cluster_centers_.astype(np.float32)
                self.codebooks[lvl].weight.data.copy_(torch.from_numpy(centers).to(x_tensor.device))
                residual = residual - centers[labels]

    def forward(self, x: torch.Tensor, diversity_reg: float = 0.0):
        z = self.encoder(x)
        residual = z
        z_q_total = torch.zeros_like(z)
        codes = []
        vq_loss = torch.tensor(0.0, device=x.device)
        div_loss = torch.tensor(0.0, device=x.device)

        # ---- 对应综述附录 A 代码清单 A-1：逐层量化及残差更新 ----
        for lvl in range(self.num_levels):
            cb = self.codebooks[lvl].weight  # [K, D]
            dist = torch.cdist(residual, cb, p=2) ** 2
            idx = torch.argmin(dist, dim=-1)
            codes.append(idx)
            q = self.codebooks[lvl](idx)
            vq_loss = (
                vq_loss
                + F.mse_loss(q, residual.detach())
                + self.beta * F.mse_loss(residual, q.detach())
            )
            if diversity_reg > 0.0:
                # 软熵均匀性正则（LETTER-inspired）
                probs = F.softmax(-dist / self.diversity_temp, dim=-1).mean(dim=0)
                ent = -(probs * torch.log(probs + 1e-8)).sum()
                div_loss = div_loss - diversity_reg * ent
            z_q_total = z_q_total + q
            residual = residual - q.detach()

        # 式 (3-5) 直通估计器 (STE)
        z_st = z + (z_q_total - z).detach()
        x_hat = self.decoder(z_st)
        recon_loss = F.mse_loss(x_hat, x)
        return x_hat, recon_loss, vq_loss, div_loss, torch.stack(codes, dim=1)


# ============================================================
# 2.3 量化质量评估（式 2-2、式 4-5）与碰撞消解
# ============================================================
def compute_code_entropy_bits(level_codes: np.ndarray) -> float:
    """式 (2-2)：H(C) = -sum_{p_j > 0} p_j log2(p_j)，衡量单层码字的经验信息量（bits）。"""
    _, counts = np.unique(level_codes, return_counts=True)
    probs = counts / max(len(level_codes), 1)
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


def evaluate_codes(
    codes_np: np.ndarray,
    orig_emb: np.ndarray,
    recon_emb: np.ndarray,
    codebook_size: int,
    num_levels: int,
) -> Dict[str, float]:
    """统计码本利用率、唯一前缀率、碰撞率（式 4-5）、平均层熵（式 2-2）、最大桶规模与重构 MSE。"""
    n = len(codes_np)
    utils = [len(np.unique(codes_np[:, l])) / codebook_size for l in range(num_levels)]
    entropies = [compute_code_entropy_bits(codes_np[:, l]) for l in range(num_levels)]
    bucket_counts = Counter(tuple(row.tolist()) for row in codes_np)
    n_unique = len(bucket_counts)
    collision_rate = 1.0 - (n_unique / max(n, 1))
    max_bucket = max(bucket_counts.values()) if bucket_counts else 0
    mse = float(np.mean((orig_emb - recon_emb) ** 2))
    return {
        "utilization_pct": round(100.0 * float(np.mean(utils)), 2),
        "avg_level_entropy_bits": round(float(np.mean(entropies)), 3),
        "max_entropy_bits": round(math.log2(codebook_size), 3),
        "unique_prefix_pct": round(100.0 * n_unique / max(n, 1), 2),
        "collision_rate_pct": round(100.0 * collision_rate, 2),
        "max_bucket_size": int(max_bucket),
        "recon_mse": round(mse, 6),
    }


def resolve_collisions(codes_np: np.ndarray) -> np.ndarray:
    """遵循 TIGER 为共享相同语义前缀的物品追加第 L+1 位消歧码，保证编码与物品一一映射。"""
    seen: Counter = Counter()
    full_codes = []
    for row in codes_np:
        prefix = tuple(row.tolist())
        disambig = seen[prefix]
        seen[prefix] += 1
        full_codes.append(list(prefix) + [disambig])
    return np.array(full_codes, dtype=np.int64)


def train_rqvae_codes(
    emb_np: np.ndarray,
    device: torch.device,
    num_levels: int = 3,
    codebook_size: int = 32,
    latent_dim: int = 64,
    beta: float = 0.25,
    diversity_reg: float = 0.0,
    diversity_temp: float = 0.1,
    epochs: int = 120,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """训练单个 RQ-VAE / LETTER-RQ-VAE 分词器并返回离散编码及评估指标。"""
    set_seed(seed)
    x = torch.from_numpy(emb_np).to(device)
    model = RQVAE(
        in_dim=emb_np.shape[1],
        latent_dim=latent_dim,
        num_levels=num_levels,
        codebook_size=codebook_size,
        beta=beta,
        diversity_temp=diversity_temp,
    ).to(device)
    model.init_with_kmeans(x, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    for _ in range(epochs):
        opt.zero_grad()
        _, r_loss, vq_loss, d_loss, _ = model(x, diversity_reg=diversity_reg)
        loss = r_loss + vq_loss + d_loss
        loss.backward()
        opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    with torch.no_grad():
        x_hat, _, _, _, codes = model(x)
    codes_np = codes.cpu().numpy()
    recon_np = x_hat.cpu().numpy()
    metrics = evaluate_codes(codes_np, emb_np, recon_np, codebook_size, num_levels)
    metrics["train_index_ms"] = round(train_ms, 1)
    return codes_np, metrics


def build_opq_codes(
    fused_emb: np.ndarray,
    num_subspaces: int = 8,
    codebook_size: int = 32,
    seed: int = 100,
) -> np.ndarray:
    """将融合特征均分为 M 个正交子空间并独立聚类，构建 RPG-Parallel 所需的 M 位语义编码。"""
    n_items, dim = fused_emb.shape
    sub_dim = dim // num_subspaces
    pq_codes = np.zeros((n_items, num_subspaces), dtype=np.int64)
    for m_idx in range(num_subspaces):
        start = m_idx * sub_dim
        end = (m_idx + 1) * sub_dim if m_idx < num_subspaces - 1 else dim
        sub = fused_emb[:, start:end]
        km = MiniBatchKMeans(
            n_clusters=codebook_size,
            random_state=seed + m_idx,
            n_init=3,
            batch_size=min(256, n_items),
        )
        pq_codes[:, m_idx] = km.fit_predict(sub)
    return pq_codes


# ============================================================
# 2.4 模块 2 汇总实验：5 种量化对照 + 深度/容量扫描
# ============================================================
def run_module2_tokenization(
    sem_emb: np.ndarray,
    fused_emb: np.ndarray,
    config,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """执行五种离散化方案对比、深度 L 与容量 K 敏感性扫描，并输出 TIGER/RPG 语义编码表。"""
    n_items = len(fused_emb)
    L_base = config.rq_levels
    K_base = config.rq_codebook_size
    results: Dict[str, object] = {"methods": {}, "depth_sweep": [], "codebook_sweep": []}

    # 1) Random-Hash
    set_seed(config.seeds[0])
    t0 = time.perf_counter()
    rand_codes = np.random.randint(0, K_base, size=(n_items, L_base))
    t_rand = (time.perf_counter() - t0) * 1000.0
    m_rand = evaluate_codes(rand_codes, fused_emb, np.zeros_like(fused_emb), K_base, L_base)
    m_rand["train_index_ms"] = round(t_rand, 1)
    results["methods"]["Random-Hash"] = m_rand

    # 2) Flat-KMeans (单层 L=1, K = L_base * K_base，保持总槽位数相同)
    flat_k = min(L_base * K_base, max(2, n_items // 2))
    t0 = time.perf_counter()
    km1 = MiniBatchKMeans(n_clusters=flat_k, random_state=42, n_init=5, batch_size=min(256, n_items))
    lbl1 = km1.fit_predict(fused_emb)
    t_km1 = (time.perf_counter() - t0) * 1000.0
    m_km1 = evaluate_codes(lbl1[:, None], fused_emb, km1.cluster_centers_[lbl1], flat_k, 1)
    m_km1["train_index_ms"] = round(t_km1, 1)
    results["methods"][f"Flat-KMeans (L=1,K={flat_k})"] = m_km1

    # 3) RQ-KMeans
    t0 = time.perf_counter()
    res_vec = fused_emb.copy()
    recon_rqk = np.zeros_like(fused_emb)
    rqk_codes = np.zeros((n_items, L_base), dtype=np.int64)
    for l_idx in range(L_base):
        km = MiniBatchKMeans(n_clusters=K_base, random_state=42 + l_idx, n_init=5, batch_size=min(256, n_items))
        lbl = km.fit_predict(res_vec)
        rqk_codes[:, l_idx] = lbl
        recon_rqk += km.cluster_centers_[lbl]
        res_vec = res_vec - km.cluster_centers_[lbl]
    t_rqk = (time.perf_counter() - t0) * 1000.0
    m_rqk = evaluate_codes(rqk_codes, fused_emb, recon_rqk, K_base, L_base)
    m_rqk["train_index_ms"] = round(t_rqk, 1)
    results["methods"][f"RQ-KMeans (L={L_base},K={K_base})"] = m_rqk

    # 4) RQ-VAE-Sem (TIGER 纯内容特征)
    _, m_rqvae_sem = train_rqvae_codes(
        sem_emb,
        device=device,
        num_levels=L_base,
        codebook_size=K_base,
        latent_dim=config.rq_latent_dim,
        beta=config.rq_beta,
        diversity_reg=0.0,
        epochs=config.rq_epochs,
        seed=42,
    )
    results["methods"]["RQ-VAE-Sem (TIGER)"] = m_rqvae_sem

    # 5) LETTER-RQ-VAE (内容 + 训练期协同 + 软熵多样性正则)
    codes_letter, m_letter = train_rqvae_codes(
        fused_emb,
        device=device,
        num_levels=L_base,
        codebook_size=K_base,
        latent_dim=config.rq_latent_dim,
        beta=config.rq_beta,
        diversity_reg=config.letter_diversity_reg,
        diversity_temp=config.letter_diversity_temp,
        epochs=config.rq_epochs,
        seed=42,
    )
    results["methods"]["LETTER-RQ-VAE (CF+Sem+Div)"] = m_letter

    # 6) 深度敏感性扫描 L in {2, 3, 4}
    for L in config.depth_sweep_values:
        _, m = train_rqvae_codes(
            fused_emb,
            device=device,
            num_levels=L,
            codebook_size=K_base,
            latent_dim=config.rq_latent_dim,
            beta=config.rq_beta,
            diversity_reg=config.letter_diversity_reg,
            diversity_temp=config.letter_diversity_temp,
            epochs=config.rq_sweep_epochs,
            seed=42,
        )
        m["L"] = L
        m["K"] = K_base
        results["depth_sweep"].append(m)

    # 7) 码本容量敏感性扫描 K in {16, 32, 64, 128}
    for K in config.codebook_sweep_values:
        if K >= n_items:
            continue
        _, m = train_rqvae_codes(
            fused_emb,
            device=device,
            num_levels=L_base,
            codebook_size=K,
            latent_dim=config.rq_latent_dim,
            beta=config.rq_beta,
            diversity_reg=config.letter_diversity_reg,
            diversity_temp=config.letter_diversity_temp,
            epochs=config.rq_sweep_epochs,
            seed=42,
        )
        m["L"] = L_base
        m["K"] = K
        results["codebook_sweep"].append(m)

    full_sid_table = resolve_collisions(codes_letter)
    pq_codes = build_opq_codes(
        fused_emb,
        num_subspaces=config.pq_subspaces,
        codebook_size=config.pq_codebook_size,
    )
    return results, full_sid_table, pq_codes
