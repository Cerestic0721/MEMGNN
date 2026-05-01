"""
losses/task_loss.py — 监督任务损失

目前只实现节点分类的交叉熵损失。
后续可在此文件扩展 link prediction loss 等。
"""

import torch.nn.functional as F
from torch import Tensor


def node_classification_loss(logits: Tensor, labels: Tensor, mask: Tensor) -> Tensor:
    """
    logits : [N, num_classes]
    labels : [N]
    mask   : [N]，bool，训练节点掩码
    返回    : scalar
    """
    return F.cross_entropy(logits[mask], labels[mask])
