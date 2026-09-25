"""Native graph-to-combinatorial lifting inspired by ETNN."""

import torch_geometric

from topobench.transforms.liftings.graph2combinatorial.base import (
    Graph2CombinatorialLifting,
)
from topobench.data.utils.native_combinatorial import (
    graph_native_combinatorial_topology,
)


class GraphNativeCombinatorialLifting(Graph2CombinatorialLifting):
    """Build a combinatorial complex from domain-native graph cells.

    Nodes become rank-0 cells, graph edges become rank-1 cells, and molecule
    rings / functional groups or graph cycles become rank-2 cells.
    """

    def __init__(
        self,
        use_rings=True,
        use_functional_groups=False,
        max_cell_length=10,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.use_rings = use_rings
        self.use_functional_groups = use_functional_groups
        self.max_cell_length = max_cell_length

    def lift_topology(
        self, data: torch_geometric.data.Data
    ) -> torch_geometric.data.Data | dict:
        """Lift graph data to native combinatorial topology."""
        return graph_native_combinatorial_topology(
            data,
            complex_dim=self.complex_dim,
            neighborhoods=self.neighborhoods,
            use_rings=self.use_rings,
            use_functional_groups=self.use_functional_groups,
            max_cell_length=self.max_cell_length,
        )
