"""
models/backbones/base.py — Backbone 基类

所有 backbone 必须继承此类并实现 forward。
forward 统一返回 dict：
    {
      "node_emb": Tensor [N, hidden_dim],   # 最终节点表示
      "h0":       Tensor [N, hidden_dim],   # 初始投影后表示（供 GCNII 残差 / 其他模块使用）
      "aux":      dict                      # backbone 内部辅助信息（可为空 dict）
    }
"""

import torch.nn as nn


class BackboneBase(nn.Module):
    """
    参数
    ----
    in_channels  : 输入特征维度
    hidden_dim   : 隐层维度
    num_layers   : 图卷积层数
    dropout      : dropout 比例
    """
    def __init__(self, in_channels: int, hidden_dim: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim  = hidden_dim
        self.num_layers  = num_layers
        self.dropout     = dropout

    def forward(self, data) -> dict:
        """
        data : PyG Data，至少包含 data.x [N, in_channels] 和 data.adj_t / data.edge_index
        返回 dict，见模块文档。
        """
        raise NotImplementedError
