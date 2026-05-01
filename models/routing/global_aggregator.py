"""
models/routing/global_aggregator.py — node → prototype → node 全局聚合

实现两步操作：

  Step 1（聚合）: proto_context[k] = weighted aggregation of node embeddings
    mean: z_k = Σ_i r_ik * h_i / Σ_i r_ik     [K, d]
    sum:  z_k = Σ_i r_ik * h_i                 [K, d]

  Step 2（广播）: h_global[i] = Σ_k r_ik * z_k  [N, d]

输入  : h [N, d]，r [N, K]（dense 或 sparse assignment 均可）
输出  : {
    "global_emb":    [N, d],   # 广播回节点的全局消息，供 fusion 使用
    "proto_context": [K, d],   # 各 prototype 聚合后的上下文表示
}

aggr_mode 控制聚合方式：
  "mean" : 责任加权均值（默认，数值更稳定）
  "sum"  : 责任加权求和
"""

import torch
import torch.nn as nn


class GlobalAggregator(nn.Module):
    """
    参数
    ----
    aggr_mode : "mean" | "sum"
    """
    def __init__(self, aggr_mode: str = "mean"):
        super().__init__()
        if aggr_mode not in ("mean", "sum"):
            raise ValueError(f"aggr_mode must be 'mean' or 'sum', got '{aggr_mode}'")
        self.aggr_mode = aggr_mode

    def forward(self, h: torch.Tensor, r: torch.Tensor) -> dict:
        """
        h : [N, d]
        r : [N, K]
        """
        # Step 1：聚合 node embeddings → prototype context
        # r.T @ h = [K, N] @ [N, d] = [K, d]
        weighted_sum = r.T @ h                                     # [K, d]

        if self.aggr_mode == "mean":
            r_sum = r.sum(dim=0, keepdim=True).T.clamp(min=1e-8)  # [K, 1]
            proto_context = weighted_sum / r_sum                   # [K, d]
        else:  # sum
            proto_context = weighted_sum                           # [K, d]

        # Step 2：广播回节点
        # r @ proto_context = [N, K] @ [K, d] = [N, d]
        global_emb = r @ proto_context                             # [N, d]

        return {
            "global_emb":    global_emb,
            "proto_context": proto_context,
        }
