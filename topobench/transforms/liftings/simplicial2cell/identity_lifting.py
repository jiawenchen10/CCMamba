"""Identity lifting from simplicial complexes to cell-compatible data."""

from torch_geometric.data import Data

from topobench.transforms.liftings.simplicial2cell.base import (
    Simplicial2CellLifting,
)


class IdentitySimplicial2CellLifting(Simplicial2CellLifting):
    """Keep native simplicial fields for cell models.

    TopoBench cell wrappers consume the same rank-wise tensors and boundary
    operators used by rank-2 simplicial datasets, such as x_0, x_1, x_2,
    incidence_1, and incidence_2. This lifting exists as a compatibility
    bridge for commands that request ``transforms=liftings/simplicial2cell_default``.
    """

    def lift_topology(self, data: Data) -> dict:
        """Return the existing simplicial topology as cell-compatible topology."""
        required_fields = ("x_0", "x_1", "incidence_1")
        missing = [field for field in required_fields if field not in data]
        if missing:
            raise ValueError(
                "IdentitySimplicial2CellLifting requires native simplicial "
                f"fields, missing: {missing}"
            )
        return data.to_dict()

    def forward(self, data: Data) -> Data:
        """Return the input data unchanged after checking the expected fields."""
        self.lift_topology(data)
        return data
