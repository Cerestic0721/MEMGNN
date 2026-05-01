"""
models/heads/node_classifier.py — 节点分类头

输入  : node_emb [N, hidden_dim]
输出  : logits   [N, num_classes]

设计为独立模块，后续可替换为 link predictor 等其他头部。
"""

import torch.nn as nn
import torch.nn.functional as F


class NodeClassifier(nn.Module):
    """
    参数
    ----
    hidden_dim  : 输入维度
    num_classes : 输出类别数
    dropout     : 分类头 dropout（默认 0，通常不在头部加 dropout）
    """
    def __init__(self, hidden_dim: int, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.fc      = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, node_emb):
        """
        node_emb : [N, hidden_dim]
        返回      : [N, num_classes]
        """
        x = F.dropout(node_emb, self.dropout, training=self.training)
        return self.fc(x)
