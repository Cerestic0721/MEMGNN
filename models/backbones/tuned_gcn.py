"""Tuned GCN backbone matching the tunedGNN medium-graph GCN baseline."""

import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

from .base import BackboneBase


class TunedGCNBackbone(BackboneBase):
    """GCNConv stack without residuals, normalization, or JK aggregation."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int,
        num_layers: int = 3,
        dropout: float = 0.7,
    ):
        super().__init__(in_channels, hidden_dim, num_layers, dropout)
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")

        dims = [in_channels] + [hidden_dim] * num_layers
        self.convs = nn.ModuleList([
            GCNConv(dims[i], dims[i + 1], cached=False, normalize=True)
            for i in range(num_layers)
        ])

    def forward(self, data) -> dict:
        x = data.x
        edge_index = data.edge_index
        h0 = None

        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if i == 0:
                h0 = x

        return {"node_emb": x, "h0": h0, "aux": {}}
