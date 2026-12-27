import json
import math
import sys

import pytest

from experiments.reproduce import summarize


def test_seed_summary_separates_protocols():
    rows = [
        {"seed": i, "metrics": {"train": float(i), "frozen": float(i + 2)}}
        for i in range(3)
    ]
    result = summarize(rows, [0, 1, 2])
    assert result["train"] == {"mean": 1, "sample_std": 1}
    assert result["frozen"]["mean"] == 3
    assert "sample_std" not in summarize(rows[:1], [0])["train"]
    for invalid in ([0, 0, 2], [0, 1], [0, 1, 3]):
        with pytest.raises(ValueError):
            summarize(rows, invalid)


@pytest.mark.parametrize("bad", [None, math.inf, math.nan])
def test_incomplete_runs_fail(bad):
    with pytest.raises(ValueError):
        summarize([{"seed": 7, "metrics": {"training_return": bad}}], [7])


@pytest.mark.parametrize(
    "suite, task, seeds",
    [
        ("ppo", "repeatfirst", [42, 43, 44]),
        ("classification", "FordA", [42, 43, 44]),
        ("lra", "image", [42]),
    ],
)
def test_cli_collects_each_seed(tmp_path, monkeypatch, suite, task, seeds):
    import numpy as np

    from experiments import reproduce

    if suite == "ppo":
        pytest.importorskip("gymnasium")
        pytest.importorskip("jax")
    argv = ["experiments.reproduce", suite, "--output", str(tmp_path), "--resume"]
    if suite == "classification":
        data = tmp_path / "data.npz"
        np.savez(data, task=task)
        argv.extend(["--data", str(data)])
    else:
        argv.extend(["--task", task])
    root = tmp_path / suite / task

    def run(name, seed, directory, data, resume):
        assert resume and name == task
        assert directory == root / str(seed)
        directory.mkdir(parents=True)
        return {"metric": float(seed)}

    monkeypatch.setattr(reproduce, suite, run)
    monkeypatch.setattr(sys, "argv", argv)
    reproduce.main()
    result = json.loads((root / "summary.json").read_text(encoding="utf8"))
    assert [row["seed"] for row in result["runs"]] == seeds
    assert result["summary"]["metric"]["mean"] == sum(seeds) / len(seeds)
