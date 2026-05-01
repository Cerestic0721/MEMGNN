"""Plain GCNII backbone implemented with PyG GCN2Conv.

This module is intentionally independent from ``GNNCMBackbone``. It does not
use FlyLoRA/CMGNN routing and does not include a classifier head.

Input:
  data.x [N, in_channels], plus data.adj_t or data.edge_index.

Output:
  {"node_emb": [N, hidden_dim], "h0": [N, hidden_dim], "aux": {...}}
"""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCN2Conv

from .base import BackboneBase


class GCNIIPlainBackbone(BackboneBase):
    """Standard GCNII/GCN2Conv stack.

    Forward chain:
      H0 = Dropout(ReLU(Linear(X)))                         [N, d]
      H_l = GCN2Conv_l(H_{l-1}, H0, edge_index), l=1..L     [N, d]
      node_emb = H_L                                        [N, d]

    PyG's GCN2Conv applies the GCNII update with initial residual alpha and
    identity mapping beta_l = log(theta / l + 1) when theta/layer are provided.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_layers: int = 64,
        dropout: float = 0.6,
        gcnii_alpha: float = 0.1,
        gcnii_theta: float = 0.5,
        gcnii_shared_weights: bool = True,
    ):
        super().__init__(in_channels, hidden_dim, num_layers, dropout)
        self.gcnii_alpha = gcnii_alpha
        self.gcnii_theta = gcnii_theta
        self.gcnii_shared_weights = gcnii_shared_weights

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList([
            GCN2Conv(
                channels=hidden_dim,
                alpha=gcnii_alpha,
                theta=gcnii_theta,
                layer=i + 1,
                shared_weights=gcnii_shared_weights,
                cached=False,
                add_self_loops=True,
                normalize=True,
            )
            for i in range(num_layers)
        ])

    def forward(self, data) -> dict:
        x = data.x
        edge = data.adj_t if hasattr(data, "adj_t") and data.adj_t is not None else data.edge_index

        x = F.dropout(x, self.dropout, training=self.training)
        h0 = F.relu(self.input_proj(x))
        h0 = F.dropout(h0, self.dropout, training=self.training)

        h = h0
        for conv in self.convs:
            h = F.dropout(h, self.dropout, training=self.training)
            h = F.relu(conv(h, h0, edge))

        return {
            "node_emb": h,
            "h0": h0,
            "aux": {
                "gcnii_alpha": self.gcnii_alpha,
                "gcnii_theta": self.gcnii_theta,
                "gcnii_shared_weights": self.gcnii_shared_weights,
            },
        }
