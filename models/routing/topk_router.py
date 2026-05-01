"""
models/routing/topk_router.py — Top-K Posterior Truncation

对 dense soft assignment r [N, K] 做 top-k 截断，得到稀疏 assignment。

语义：top-k 是对 posterior 的稀疏近似，不是 heuristic pruning。
先有完整 soft posterior，再做截断 + 重归一化。

输入  : r [N, K]（dense soft assignment）
输出  : r_sparse [N, K]（截断后重归一化，非 top-k 位置为 0）
"""

import torch
import torch.nn as nn


class TopKRouter(nn.Module):
    """
    参数
    ----
    topk : 每个节点保留的 prototype 数量
    """
    def __init__(self, topk: int):
        super().__init__()
        if topk <= 0:
            raise ValueError(f"topk must be positive, got {topk}")
        self.topk = topk

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        """
        r        : [N, K]，dense soft assignment
        返回      : [N, K]，稀疏 assignment（非 top-k 位置为 0，行和为 1）
        """
        K = r.size(-1)
        if self.topk > K:
            raise ValueError(f"topk_assign={self.topk} cannot exceed num_prototypes={K}")
        k = self.topk

        _, topk_idx = torch.topk(r, k, dim=-1)                    # [N, k]
        mask = torch.zeros_like(r).scatter_(-1, topk_idx, 1.0)    # [N, K]

        r_sparse = r * mask
        # 重归一化，避免除零
        row_sum = r_sparse.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return r_sparse / row_sum                                  # [N, K]
