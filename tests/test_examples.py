"""Test that every example states a problem the package can train."""

import runpy
from pathlib import Path

import pytest

from taro.train import Training

EXAMPLES = sorted((Path(__file__).parent.parent / "examples").glob("*.py"))


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.stem)
def test_an_example_is_ready_to_train(example, tmp_path):
    """Its network is drawn, its points sampled and its residuals named: all but the training."""
    stated = runpy.run_path(str(example), run_name="example")
    problem, config = stated["problem"], stated["config"]
    training = Training(problem, config, out=tmp_path / "run")
    assert len(training.rows) == len(problem.conditions)
    assert training.run.info["parameter_sketch"] <= training.run.info["parameters"]
    assert training.reference.x is not None
