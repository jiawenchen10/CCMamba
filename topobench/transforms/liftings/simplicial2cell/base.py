"""General class for lifting simplicial complexes to cell complexes."""

from topobench.transforms.liftings.liftings import SimplicialLifting


class Simplicial2CellLifting(SimplicialLifting):
    r"""Abstract class for lifting simplicial complexes to cell complexes."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.type = "simplicial2cell"
