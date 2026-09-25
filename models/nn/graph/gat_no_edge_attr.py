"""GAT wrapper that deliberately ignores edge attributes.

PyG's ``GAT``/``GATv2`` model forwards ``edge_attr`` to ``GATv2Conv`` when it
is provided. That requires ``edge_dim`` to be known at construction time, which
varies across TU datasets. For the permutation-equivariance baseline we only
need an order-equivariant message-passing model, so this wrapper keeps the graph
attention baseline on topology and node features and drops edge attributes.
"""

from __future__ import annotations

import torch
from torch_geometric.nn.models import GAT


class GATNoEdgeAttr(torch.nn.Module):
    """PyG GAT baseline with an edge-attribute-free forward signature."""

    supports_edge_attr = False

    def __init__(self, **kwargs):
        super().__init__()
        self.gat = GAT(**kwargs)

    def forward(self, x, edge_index, edge_weight=None):
        return self.gat(x, edge_index, edge_weight=edge_weight)
