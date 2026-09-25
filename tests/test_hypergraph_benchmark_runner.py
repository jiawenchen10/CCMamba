"""Tests for the hypergraph benchmark matrix runner."""

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_hypergraph_benchmark.py"
)
SPEC = importlib.util.spec_from_file_location("hypergraph_benchmark_runner", MODULE_PATH)
runner = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


def test_plan_includes_native_and_lifted_models():
    plan = runner.build_plan(
        ["allset_zoo"], ["hypergraph", "combinatorial"]
    )

    assert any(run.model == "hypergraph/alldeepset" for run in plan)
    assert any(run.model == "hypergraph/hypermamba" for run in plan)
    assert any(run.model == "combinatorial/topotune" for run in plan)
    assert all(
        run.transform == "no_transform"
        for run in plan
        if run.domain == "hypergraph"
    )
    assert all(
        run.transform == "exp_combinatorial/h2c_universal_strict"
        for run in plan
        if run.domain == "combinatorial"
    )


def test_simplicial_mantra_plan_includes_native_cell_and_lifted_models():
    domains = runner.default_domains_for(["simplicial/mantra_genus"])
    plan = runner.build_plan(["simplicial/mantra_genus"], domains)

    assert domains == ["simplicial", "cell", "combinatorial"]
    assert any(run.model == "simplicial/scn" for run in plan)
    assert any(run.model == "cell/can" for run in plan)
    assert any(run.model == "combinatorial/topotune" for run in plan)
    assert all(
        run.transform == "no_transform"
        for run in plan
        if run.domain in {"simplicial", "cell"}
    )
    assert all(
        run.transform == "liftings/simplicial2combinatorial_default"
        for run in plan
        if run.domain == "combinatorial"
    )


def test_smoke_command_limits_training_and_uses_explicit_lifting():
    run = runner.BenchmarkRun(
        dataset="hypergraph/allset_zoo",
        model="combinatorial/topotune",
        transform="exp_combinatorial/h2c_universal_strict",
    )
    command = runner.command_for(run, smoke=True, overrides=["seed=7"])

    assert "transforms=exp_combinatorial/h2c_universal_strict" in command
    assert "trainer.max_epochs=1" in command
    assert "+trainer.limit_train_batches=1" in command
    assert command[-1] == "seed=7"


def test_empty_model_configs_are_not_discovered():
    models = runner.discover_models(["combinatorial"])

    assert "combinatorial/hin" not in models
