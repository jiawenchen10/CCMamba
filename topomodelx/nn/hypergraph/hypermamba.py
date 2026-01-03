"""HyperMamba  Layer."""

import torch
from topomodelx.nn.hypergraph.hypermamba_layer import HypermambaLayer, BiHypermambaLayer, UniMambaLayer, MultiHeadMambalayer



import math

class HyperMamba(torch.nn.Module):
    """
    Neural network implementation for hypergraph classification, replacing
    HyperGATLayer with HypermambaLayer while keeping the same interface.

    Parameters
    ----------
    in_channels : int
        Dimension of the input node features.
    hidden_channels : int
        Dimension of hidden representations.
    n_layers : int, default = 2
        Number of message passing layers.
    layer_drop : float, default = 0.2
        Dropout applied to node embeddings after each layer.
    **kwargs : optional
        Additional arguments passed to each HypermambaLayer.

    Notes
    -----
    This module is a drop-in replacement for the original HyperGAT architecture:
    only the inner message passing layer is replaced by a Mamba-enhanced version,
    while all external interfaces remain unchanged.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        n_layers=2,
        layer_drop=0.2,
        **kwargs,
    ):
        super().__init__()

        # ---------------------------------------------------------------------
        # Construct message passing layers using HypermambaLayer
        # ---------------------------------------------------------------------
        self.layers = torch.nn.ModuleList([
            BiHypermambaLayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
                **kwargs,
            )
            for i in range(n_layers)
        ])

        self.layer_drop = torch.nn.Dropout(layer_drop)

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------
    def forward(self, x_0, incidence_1):
        """
        Forward pass through all HypermambaLayers with dropout.

        Parameters
        ----------
        x_0 : torch.Tensor, shape = (n_nodes, in_channels)
            Node features.
        incidence_1 : torch.sparse.Tensor, shape = (n_nodes, n_edges)
            Incidence matrix defining node–hyperedge membership.

        Returns
        -------
        x_0 : torch.Tensor
            Final node embeddings.
        x_1 : torch.Tensor
            Final hyperedge embeddings.
        """
        for layer in self.layers:
            x_0, x_1 = layer(x_0, incidence_1)
            x_0 = self.layer_drop(x_0)

        return x_0, x_1








class MultiHeadMamba(torch.nn.Module):
    """
    Neural network implementation for hypergraph classification, replacing
    HyperGATLayer with HypermambaLayer while keeping the same interface.

    Parameters
    ----------
    in_channels : int
        Dimension of the input node features.
    hidden_channels : int
        Dimension of hidden representations.
    n_layers : int, default = 2
        Number of message passing layers.
    layer_drop : float, default = 0.2
        Dropout applied to node embeddings after each layer.
    **kwargs : optional
        Additional arguments passed to each HypermambaLayer.

    Notes
    -----
    This module is a drop-in replacement for the original HyperGAT architecture:
    only the inner message passing layer is replaced by a Mamba-enhanced version,
    while all external interfaces remain unchanged.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_heads=4,
        n_layers=2,
        layer_drop=0.2,
        **kwargs,
    ):
        super().__init__()

        # ---------------------------------------------------------------------
        # Construct message passing layers using HypermambaLayer
        # ---------------------------------------------------------------------
        self.layers = torch.nn.ModuleList([
            MultiHeadMambalayer(
                in_channels=in_channels if i == 0 else hidden_channels,
                hidden_channels=hidden_channels,
                num_heads = num_heads,
                **kwargs,
            )
            for i in range(n_layers)
        ])

        self.layer_drop = torch.nn.Dropout(layer_drop)

    # -------------------------------------------------------------------------
    # Forward
    # -------------------------------------------------------------------------
    def forward(self, x_0, incidence_1):
        """
        Forward pass through all HypermambaLayers with dropout.

        Parameters
        ----------
        x_0 : torch.Tensor, shape = (n_nodes, in_channels)
            Node features.
        incidence_1 : torch.sparse.Tensor, shape = (n_nodes, n_edges)
            Incidence matrix defining node–hyperedge membership.

        Returns
        -------
        x_0 : torch.Tensor
            Final node embeddings.
        x_1 : torch.Tensor
            Final hyperedge embeddings.
        """
        for layer in self.layers:
            x_0, x_1 = layer(x_0, incidence_1)
            x_0 = self.layer_drop(x_0)

        return x_0, x_1






class UniMamba(torch.nn.Module):
    """Hypergraph neural network utilizing the UniGCNII layer [1]_ for node-level classification.

    Parameters
    ----------
    in_channels : int
        Dimension of the input features.
    hidden_channels : int
        Dimension of the hidden features.
    n_layers : int, default=2
        Number of UniGCNII message passing layers.
    alpha : float, default=0.5
        Parameter of the UniGCNII layer.
    beta : float, default=0.5
        Parameter of the UniGCNII layer.
    input_drop : float, default=0.2
        Dropout rate for the input features.
    layer_drop : float, default=0.2
        Dropout rate for the hidden features.
    use_norm : bool, default=False
        Whether to apply row normalization after every layer.
    **kwargs : optional
        Additional arguments for the inner layers.

    References
    ----------
    .. [1] Huang and Yang.
        UniGNN: a unified framework for graph and hypergraph neural networks.
        IJCAI 2021.
        https://arxiv.org/pdf/2105.00956.pdf
    """

    def __init__(
        self,
        in_channels,
        hidden_channels,
        n_layers=2,
        alpha=0.5,
        beta=0.5,
        input_drop=0.2,
        layer_drop=0.2,
        use_norm=False,
        **kwargs,
    ):
        super().__init__()
        layers = []

        self.input_drop = torch.nn.Dropout(input_drop)
        self.layer_drop = torch.nn.Dropout(layer_drop)

        self.initial_linear_layer = torch.nn.Linear(in_channels, hidden_channels)

        for i in range(n_layers):
            beta = math.log(alpha / (i + 1) + 1)
            layers.append(
                UniMambaLayer(
                    in_channels=hidden_channels,
                    hidden_channels=hidden_channels,
                    alpha=alpha,
                    beta=beta,
                    use_norm=use_norm,
                    **kwargs,
                )
            )

        self.layers = torch.nn.ModuleList(layers)

    def forward(self, x_0, incidence_1):
        """Forward pass through the model.

        Parameters
        ----------
        x_0 : torch.Tensor, shape = (num_nodes, in_channels)
            Input features of the nodes of the hypergraph.
        incidence_1 : torch.Tensor, shape = (num_nodes, num_edges)
            Incidence matrix of the hypergraph.
            It is expected that the incidence matrix contains self-loops for all nodes.

        Returns
        -------
        x_0 : torch.Tensor
            Output node features.
        x_1 : torch.Tensor
            Output hyperedge features.
        """
        x_0 = self.input_drop(x_0)
        x_0 = self.initial_linear_layer(x_0)
        x_0 = torch.nn.functional.relu(x_0)
        x_0_skip = x_0

        for layer in self.layers:
            x_0, x_1 = layer(x_0, incidence_1, x_0_skip)
            x_0 = self.layer_drop(x_0)
            x_0 = torch.nn.functional.relu(x_0)

        return x_0, x_1
