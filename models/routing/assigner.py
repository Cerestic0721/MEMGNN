"""
models/routing/assigner.py — Soft Assignment 计算

计算节点 h 对每个 prototype p_k 的兼容度分数，归一化为 soft assignment。

支持三种 assign_type（通过 cfg.assign_type 控制）：
  "dot"        : s_ik = h_i · p_k
                 无额外参数，最轻量
  "bilinear"   : s_ik = h_i^T W p_k，W ∈ R^{d×d}
                 W 初始化为单位阵，退化为 dot-product
  "linear_proj": s_ik = proj(h_i) · p_k，proj = Linear(d → d)
                 先把 h 投影再做 dot，比 bilinear 参数少

输入  : h [N, d], P [K, d]
输出  : r [N, K]，softmax 归一化的 soft assignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Future measured_dot / sparse_measure modes should live here and consume only
# node embeddings H plus prototypes P, never legacy GNNCM/FlyLoRA internals.
class SoftAssigner(nn.Module):
    """
    参数
    ----
    hidden_dim     : d，节点表示维度
    num_prototypes : K
    assign_type    : "dot" | "bilinear" | "linear_proj"
    """
    def __init__(self, hidden_dim: int, num_prototypes: int,
                 assign_type: str = "dot"):
        super().__init__()
        self.assign_type = assign_type

        if assign_type == "bilinear":
            # W ∈ R^{d×d}，初始化为单位阵使得初始行为等价于 dot-product
            self.W = nn.Parameter(torch.eye(hidden_dim))
        elif assign_type == "linear_proj":
            # 先把 h 线性投影，再做 dot-product
            self.proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        elif assign_type == "dot":
            pass  # 无额外参数
        else:
            raise ValueError(
                f"assign_type must be 'dot' | 'bilinear' | 'linear_proj', "
                f"got '{assign_type}'"
            )

    def logits(self, h: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        if self.assign_type == "dot":
            return h @ P.T                   # [N, K]
        if self.assign_type == "bilinear":
            return (h @ self.W) @ P.T        # [N, K]
        return self.proj(h) @ P.T            # [N, K]

    def forward(self, h: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """
        h : [N, d]
        P : [K, d]
        返回 r : [N, K]，每行和为 1
        """
        scores = self.logits(h, P)
        return F.softmax(scores, dim=-1)       # [N, K]
