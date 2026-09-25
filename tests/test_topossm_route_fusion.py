import pytest
import torch


topossm = pytest.importorskip("models.nn.combinatorial.topossm")
TopoTuneMamba = topossm.TopoTuneMamba


def _fusion_only_model(mode):
    """Build the small state needed by aggregate_inter_nbhd without Mamba."""
    model = TopoTuneMamba.__new__(TopoTuneMamba)
    torch.nn.Module.__init__(model)
    model.route_fusion = mode
    model._dst_rank_route_indices = {1: [0, 1]}
    model.route_gates = torch.nn.ParameterDict()
    if mode == "attention":
        model.route_gates["layer0_rank1"] = torch.nn.Parameter(
            torch.tensor([0.0, 0.0])
        )
    return model


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("sum", [[4.0, 6.0]]),
        ("mean", [[2.0, 3.0]]),
        ("max", [[3.0, 4.0]]),
        ("attention", [[2.0, 3.0]]),
    ],
)
def test_cross_rank_combiner_modes(mode, expected):
    model = _fusion_only_model(mode)
    routes = {
        0: torch.tensor([[1.0, 2.0]]),
        1: torch.tensor([[3.0, 4.0]]),
    }
    actual = model.aggregate_inter_nbhd(routes, layer_idx=0)[1]
    torch.testing.assert_close(actual, torch.tensor(expected))


def test_cross_rank_combiner_keeps_single_available_route():
    model = _fusion_only_model("mean")
    only_route = torch.tensor([[7.0, 8.0]])
    actual = model.aggregate_inter_nbhd({1: only_route}, layer_idx=0)[1]
    assert actual is only_route
