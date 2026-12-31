# -*- coding: utf-8 -*-
"""
全局配置与实验超参数定义
对应综述：《大数据处理视角下的生成式推荐技术综述：从语义离散索引、规模扩展到可信在线服务》
第 4.2 - 4.4 节实验设置。
"""

from dataclasses import dataclass, field
import os
import random
from typing import List, Optional, Tuple

import numpy as np
import torch


@dataclass
class BenchmarkConfig:
    """统一管理数据处理、语义索引、推荐模型与评测协议超参数。"""

    # 数据与输出路径（支持命令行或环境变量覆盖）
    ml100k_dir: Optional[str] = None
    douban_path: Optional[str] = None
    out_dir: str = "results"

    # 运行模式: "demo"（零外部数据快速自检）或 "full"（完整真实数据复现）
    mode: str = "demo"
    seeds: List[int] = field(default_factory=lambda: [42, 1024, 2026])
    device: str = "auto"

    # 模块 1: ETL 与特征构造（第 4.2、4.3.1 节）
    k_core_min_deg: int = 5
    k_core_rounds: int = 3
    tfidf_max_features: int = 2048
    sem_dim: int = 64
    cf_dim: int = 64
    max_train_windows_per_user: int = 12

    # 模块 2: 语义离散索引（第 4.3.1 节，表 4-5）
    rq_levels: int = 3
    rq_codebook_size: int = 32
    rq_latent_dim: int = 64
    rq_beta: float = 0.25
    letter_diversity_reg: float = 0.015
    letter_diversity_temp: float = 0.1
    rq_epochs: int = 120
    rq_sweep_epochs: int = 100
    depth_sweep_values: List[int] = field(default_factory=lambda: [2, 3, 4])
    codebook_sweep_values: List[int] = field(default_factory=lambda: [16, 32, 64, 128])
    pq_subspaces: int = 8
    pq_codebook_size: int = 32

    # 模块 3: 推荐模型训练设置（表 4-6、表 4-7）
    batch_size: int = 256
    item_model_dim: int = 64
    item_model_max_len: int = 30
    item_model_lr: float = 2e-3
    item_model_epochs: int = 10

    tiger_dim: int = 96
    tiger_max_hist_items: int = 15
    tiger_lr: float = 2.5e-3
    tiger_epochs: int = 12
    tiger_beam_size: int = 20

    rpg_dim: int = 96
    rpg_max_len: int = 25
    rpg_lr: float = 2.5e-3
    rpg_epochs: int = 12

    # 模块 4 & 5: 评测规模与消融设置（表 4-4）
    main_eval_users: int = 200
    beam_eval_users: int = 150
    beam_widths: List[int] = field(default_factory=lambda: [5, 10, 20, 40])
    audit_group_users: int = 120
    audit_ratios: List[float] = field(default_factory=lambda: [0.005, 0.01, 0.02])
    audit_epochs: int = 10
    eval_ks: Tuple[int, ...] = (5, 10, 20)

    # Demo 模式合成数据规模（仅 mode="demo" 时使用）
    demo_n_users: int = 260
    demo_n_items: int = 320
    demo_interactions_per_user: int = 28
    demo_douban_users: int = 1200
    demo_douban_items: int = 1500
    demo_douban_interactions: int = 25000

    def resolve_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def resolve_ml100k_dir(self) -> Optional[str]:
        candidates = [
            self.ml100k_dir,
            os.environ.get("ML100K_DIR"),
            os.path.join(os.path.dirname(__file__), "data", "ml-100k"),
        ]
        for path in candidates:
            if path and os.path.isfile(os.path.join(path, "ml-100k.inter")):
                return path
        return None

    def resolve_douban_path(self) -> Optional[str]:
        candidates = [
            self.douban_path,
            os.environ.get("DOUBAN_PATH"),
            os.path.join(os.path.dirname(__file__), "data", "douban-book", "douban-book.inter"),
        ]
        for path in candidates:
            if path and os.path.isfile(path):
                return path
        return None


def make_demo_config(out_dir: str = "results", device: str = "auto") -> BenchmarkConfig:
    """构造轻量可快速跑通全流程的自检配置（无需下载外部数据）。"""
    return BenchmarkConfig(
        mode="demo",
        out_dir=out_dir,
        device=device,
        seeds=[42],
        sem_dim=32,
        cf_dim=32,
        rq_levels=3,
        rq_codebook_size=16,
        rq_latent_dim=32,
        rq_epochs=40,
        rq_sweep_epochs=30,
        depth_sweep_values=[2, 3, 4],
        codebook_sweep_values=[8, 16, 32],
        pq_subspaces=8,
        pq_codebook_size=16,
        batch_size=128,
        item_model_epochs=4,
        tiger_epochs=5,
        rpg_epochs=5,
        tiger_beam_size=12,
        main_eval_users=80,
        beam_eval_users=40,
        beam_widths=[5, 10, 20],
        audit_group_users=40,
        audit_ratios=[0.005, 0.02],
        audit_epochs=4,
    )


def set_seed(seed: int) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保障实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
