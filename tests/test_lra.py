"""Small offline checks for the LRA data path and a resumed training run."""

import random
from dataclasses import replace

import numpy as np
import pytest

from experiments.lra.data import SPLITS, TASKS, Dataset, batch
from experiments.lra.listops import encode, expression
from experiments.lra.prepare import byte_sequence, grayscale, pairs, prepare


def test_preparation(tmp_path):
    np.testing.assert_array_equal(
        grayscale(np.array([[255] * 1024 + [0] * 2048], dtype=np.uint8)), 76
    )
    source = tmp_path / "pairs.tsv"
    source.write_bytes(b"1\ta\tb\t\x00x\t" + b"w" * 4001 + b"\r\n")
    x, lengths, label = next(pairs(source))
    assert lengths == (2, 4000) and x.shape == (2, 4000) and label == 1
    assert x[0, 1] == ord("x") and x[1, -1] == ord("w")
    assert byte_sequence(b"")[1] == 1


def test_listops_tokens():
    assert encode(b"(((A2)4)X)") == bytes([12, 3, 5, 11])
    rng = random.Random(1729)
    for _ in range(100):
        source, label, length = expression(rng)
        tokens = encode(source)
        assert 0 <= label < 10 and len(tokens) == length
        assert min(tokens) >= 1 and max(tokens) < 16


def fixture_data(root, monkeypatch):
    task = "retrieval"
    spec = replace(TASKS[task], length=5, counts=(5, 3, 3))
    monkeypatch.setitem(TASKS, task, spec)
    rng = np.random.default_rng(12)

    def rows(count):
        for index in range(count):
            yield rng.integers(0, 256, (2, 5), dtype=np.uint8), (2, 4), index % 2

    prepare(root, task, ((s, rows(n)) for s, n in zip(SPLITS, spec.counts)))
    return Dataset(root, task)


def test_lra_manifest(tmp_path, monkeypatch):
    dataset = fixture_data(tmp_path, monkeypatch)
    pair = batch(dataset.open("validation"), np.array([1]))
    assert pair["lengths"].tolist() == [[2, 4]]
    assert pair["labels"].tolist() == [1]
    (dataset.directory / "test_inputs.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="Corrupt"):
        dataset.open("test")


def test_retrieval_resume(tmp_path, monkeypatch):
    pytest.importorskip("jax")
    pytest.importorskip("flax")
    pytest.importorskip("optax")
    from flax import serialization

    from experiments.lra.evaluate import evaluate
    from experiments.lra.train import Config, train

    dataset = fixture_data(tmp_path, monkeypatch)
    config = Config(
        "retrieval",
        updates=3,
        micro_batch=2,
        validation_interval=2,
        width=4,
        layers=1,
        batch_size=4,
        warmup=1,
    )
    run = tmp_path / "run"
    reference = tmp_path / "full"
    train(tmp_path, run, config, stop_after=2)
    assert not (run / "best.msgpack").exists()
    with pytest.raises(ValueError, match="configuration"):
        train(tmp_path, run, replace(config, seed=1), resume=True)
    train(tmp_path, run, config, resume=True)
    train(tmp_path, reference, config)
    for name in ("best.msgpack", "resume.msgpack"):
        assert (run / name).read_bytes() == (reference / name).read_bytes()
    selected = serialization.msgpack_restore((run / "best.msgpack").read_bytes())
    result = evaluate(tmp_path, dataset.task, run)
    assert result["selected_step"] == selected["selected"]
    assert result["count"] == 3 and np.isfinite(result["loss"])


@pytest.mark.parametrize("task", TASKS)
def test_lra_masks(task):
    jax = pytest.importorskip("jax")
    pytest.importorskip("flax")
    pytest.importorskip("optax")
    from experiments.lra.model import Classifier

    model = Classifier(task, width=4, layers=1)
    shape = (2, 2, 5) if task == "retrieval" else (2, 5)
    inputs = np.ones(shape, np.uint8)
    lengths = np.full(shape[:-1], 3, np.int32)
    variables = model.init(jax.random.PRNGKey(2), inputs, lengths)
    logits = model.apply(variables, inputs, lengths)
    inputs[..., 3:] = 7
    assert logits.shape == (2, TASKS[task].classes)
    np.testing.assert_allclose(logits, model.apply(variables, inputs, lengths))
