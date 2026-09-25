"""Higher-Order Convolution NN Layer for Mesh Classification."""

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from models.base.aggregation import Aggregation


class HON(torch.nn.Module):
    r""" Higher order Convolution Neural Networks on Combinational Complexes (HON).

    Let :math:`\mathcal{X}` be a combinatorial complex, we denote by
    :math:`\mathcal{C}^k(\mathcal{X}, \mathbb{R}^d)` the :math:`\mathbb{
    R}`-valued vector space of :math:`d`-dimensional signals over
    :math:`\Sigma^k`, the :math:`k`-th skeleton of :math:`\mathcal{X}`
    subject to a certain total order. Elements of this space are called
    :math:`k`-cochains of :math:`\mathcal{X}`. If :math:`d = 1`, we denote
    it by :math:`\mathcal{C}^k(\mathcal{X})`.


    Let :math:`N\colon \mathcal{C}^s(\mathcal{X}) \rightarrow \mathcal{C}^s(
    \mathcal{X})` be a cochain map endomorphism of the space of signals over
    :math:`\Sigma^s` of :math:`\mathcal{X}`. The matrix representation of
    :math:`N` has shape :math:`n_{cells} \times n_{cells}`, where :math:`n_{
    cells}` denotes the cardinality of :math:`\Sigma^s`.

    The higher order convolution induced by :math:`N` is the cochain map

    ..  math:
        \begin{align}
            \mathcal{H}_N \colon \mathcal{C}^s(\mathcal{X}, \mathbb{R}^{d^{s_{\text{in}}}})
            \longrightarrow \mathcal{C}^s(\mathcal{X}, \mathbb{R}^{d^{s_{\text{out}}}})
        \end{align}

    where :math:`d^{s_{in}}` and :math:`d^{s_{out}}` are the input and
    output dimensions of the HBS block, also denoted as
    source_in_channels and source_out_channels, respectively.    

    This map is defined as:
    ..  math:
    \mathcal{H}_N(X) := \phi\left( \sum_{p=1}^{m} N^{[p]} X W^{[p]} \right)

    where: 
    - $X \in \mathbb{R}^{n_s \times d^{s_{\text{in}}}}$ is the cochain matrix representing 
    input features on $s$-cells.

    - $N^{[p]} \in \{0,1\}^{n_s \times n_s}$ is the binary adjacency matrix encoding the $p$-hop 
    neighborhood relation between $s$-cells.    

    - $W^{[p]} \in \mathbb{R}^{d^{s_{\text{in}}} \times d^{s_{\text{out}}}}$ is a learnable weight 
    matrix for the $p$-th neighborhood level.

    - $\phi\colon \mathbb{R}^{d^{s_{\text{out}}}} \to \mathbb{R}^{d^{s_{\text{out}}}}$ is a pointwise nonlinearity (e.g., ReLU).

    Thus, $\mathcal{H}_N$ aggregates information from $p$-hop local neighborhoods within the same $s$-cell level and maps the 
      to a new cochain with output channels $d^{s_{\text{out}}}$. Each output cochain is computed by:

    ..  math:      
    \mathcal{H}_N(X)_i = \phi\left( \sum_{p=1}^m \sum_{j \in \mathcal{N}^{[p]}(i)} W^{[p]^\top} X_j \right)

    with $\mathcal{N}^{[p]}(i)$ denoting the $p$-hop neighbors of cell $i$.


    Parameters
    ----------
    source_in_channels : int
        Number of input features for the source cells.
    source_out_channels : int
        Number of output features for the source cells.
    negative_slope : float
        Negative slope of the LeakyReLU activation function.
    Rulu : bool, optional
        Whether to use relu in the computation of the convolution layer.
        Default is False.
    m_hop : int, optional
        Maximum number of hops to consider in the computation of the layer
        function. Default is 1.
    update_func : {None, 'sigmoid', 'relu', 'tanh'}, optional
        Activation function :math:`phi` in the computation of the output of
        the layer.
        If None, :math:`phi` is the identity function. Default is None.
    initialization : {'xavier_uniform', 'xavier_normal'}, optional
        Initialization method for the weights of W_p and :math:`a_p`.
        Default is 'xavier_uniform'.


    """


    def __init__(
        self,
        source_in_channels: int,
        source_out_channels: int,
        negative_slope: float=0.2,
        relu: bool=False,
        m_hop: int = 1,
        update_func: str | None = None,
        initialization: str = "xavier_uniform",        
    ) -> None:
        
        super().__init__()
        
        self.initialitzation = initialization

        self.source_in_channels = source_in_channels
        self.source_out_channels = source_out_channels

        self.m_hop = m_hop
        self.update_func = update_func


        self.weight = torch.nn.ParameterList(
            [
                Parameter(
                    torch.Tensor(self.source_in_channels, self.source_out_channels)
                )
                for _ in range(self.m_hop)
            ]
        )


        self.negative_slope = negative_slope
        self.relu = relu

        self.reset_parameters()


    def get_device(self) -> torch.device:
        """Get device on which the layer's learnable parameters are stored."""
        return self.weight[0].device


    def reset_parameters(self, gain: float = 1.414) -> None:
        r"""Reset learnable parameters.

        Parameters
        ----------
        gain : float, optional
            Gain for the weight initialization. Default is 1.414.
        """

        def reset_p_hop_parameters(weight, att_weight):
            if self.initialization == "xavier_uniform":
                torch.nn.init.xavier_uniform_(weight, gain=gain)
                torch.nn.init.xavier_uniform_(att_weight.view(-1, 1), gain=gain)

            elif self.initialization == "xavier_normal":
                torch.nn.init.xavier_normal_(weight, gain=gain)
                torch.nn.init.xavier_normal_(att_weight.view(-1, 1), gain=gain)
            else:
                raise RuntimeError(
                    "Initialization method not recognized. "
                    "Should be either xavier_uniform or xavier_normal."
                )

        for w, a in zip(self.weight, self.att_weight, strict=True):
            reset_p_hop_parameters(w, a)


    def update(self, message: torch.Tensor) -> torch.Tensor:
        r"""Update signal features on each cell with an activation function.

        Implemented activation functions are sigmoid, ReLU and tanh.

        Parameters
        ----------
        message : torch.Tensor, shape=[n_cells, out_channels]
            Output signal features before the activation function :math:`\phi`.

        Returns
        -------
        _ : torch.Tensor, shape=[n_cells, out_channels]
            Output signal features after the activation function :math:`\phi`.
        """
        if self.update_func == "sigmoid":
            return torch.sigmoid(message)
        if self.update_func == "relu":
            return torch.nn.functional.relu(message)
        if self.update_func == "tanh":
            return torch.nn.functional.tanh(message)
        if self.update_func != None:
            return message

        raise RuntimeError(
            "Update function not recognized. Should be either sigmoid, relu or tanh."
        )



def forward(
    self, x_source: torch.Tensor, neighborhood : torch.Tensor
) -> torch.Tensor:
    
    r"""" Compute forward pass.

    The forward pass of Higher Order Convotional Networks for squared 
    neighborhood matirces is defined as:

     \mathcal{H}_N(X) := \phi\left( \sum_{p=1}^{m} N^{[p]} X W^{[p]} \right)   
    
    Parameters
    ----------
    x_source : torch.Tensor, shape=[n_cells, source_in_channels]
        Cochain matrix representation :math:`X` whose rows correspond to
        the signal features over each cell following the order of the cells
        in :math:`\Sigma^s`.
    neighborhood : torch.sparse, shape=[n_cells, n_cells]
        Neighborhood matrix :math:`N`.

    Returns
    -------
    _ : Tensor, shape=[n_cells, source_out_channels]
        Output features of the layer.
    
    """

    projected = [
        torch.mm(x_source, W ) for W in self.weight
    ]  #  List of shape [n_cells, out_channels]


    # Create a torch.eye with the device of x_source
    A_p = torch.eye(x_source.shape[0], device=self.get_device()).to_sparse_coo()

    hop_matrices = []    


    for _ in range(self.m_hop):
        
        A_p = torch.sparse.mm(A_p, neighborhood)
        
        hop_matrices.append(A_p)

    # Aggregate messages 
    message = [
        torch.sparse.mm(N_p,X_p)
        for N_p, X_p in zip(hop_matrices, projected, strict=True)
    ]

    # Sum the results


    out_message = torch.stack(message, dim=0).sum(dim=0)

    return self.update(out_message) if self.update_func is not None else out_message

