"""Small local fixtures cover the full-sequence data and training protocol."""

import gzip
import json
import struct

import numpy as np
import pytest

from experiments.classification.data import TASKS, load_split, prepare, raw_split


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(TASKS, "FordA", (5, 3, 4, 2))
    (tmp_path / "FordA_TRAIN.tsv").write_text(
        "-1\t1\t3\t1\t3\n1\t1\t3\t1\t3\n" * 2 + "-1\t1\t3\t1\t3\n"
    )
    (tmp_path / "FordA_TEST.ts").write_text(
        "@data\n11,13,11,13:1\n" + "11,13,11,13:-1\n" * 2
    )
    archive = tmp_path / "dataset.npz"
    prepare("FordA", tmp_path, archive)
    return archive


def test_ucr_train_statistics_and_labels(dataset):
    _, x, y, stats = load_split(dataset, training=True)
    assert stats == {"mean": 2, "std": 1}
    np.testing.assert_array_equal(x[0, :, 0], [-1, 1, -1, 1])
    np.testing.assert_array_equal(y, [0, 1, 0, 1, 0])
    _, x, y, _ = load_split(dataset, training=False, stats=stats)
    np.testing.assert_array_equal(x[0, :, 0], [9, 11, 9, 11])
    np.testing.assert_array_equal(y, [1, 0, 0])


def test_mnist_common_permutation(tmp_path):
    image = np.arange(784).astype(np.uint8)
    for prefix in ("train", "t10k"):
        with gzip.open(tmp_path / f"{prefix}-images-idx3-ubyte.gz", "wb") as stream:
            stream.write(struct.pack(">4I", 2051, 1, 28, 28) + image.tobytes())
        (tmp_path / f"{prefix}-labels-idx1-ubyte").write_bytes(
            struct.pack(">2IB", 2049, 1, 7)
        )
    for split in ("TRAIN", "TEST"):
        x, y = raw_split(tmp_path, "PermutedMNIST", split)
        np.testing.assert_array_equal(y, [7])
        np.testing.assert_array_equal(
            x[0], image[np.random.default_rng(1729).permutation(784)]
        )


def test_cifar_binary_luminance_and_order(tmp_path):
    pixels = np.zeros((3, 1024), np.uint8)
    pixels[:, :3] = np.eye(3) * 255
    (tmp_path / "test_batch.bin").write_bytes(bytes([4]) + pixels.tobytes())
    x, y = raw_split(tmp_path, "SequentialCIFAR10Gray", "TEST")
    np.testing.assert_array_equal(x[0, :4], [76, 150, 29, 0])
    np.testing.assert_array_equal(y, [4])


@pytest.fixture
def runner():
    for dependency in ("jax", "flax", "optax"):
        pytest.importorskip(dependency)
    from experiments.classification import runner

    return runner


def test_schedule_and_sampler(runner):
    for step, expected in [(0, 1e-6), (1999, 0.001953125), (19999, 1e-6)]:
        assert float(runner.learning_rate(step, 20000)) == pytest.approx(expected)
    order = list(runner.batches(43, 5, 2, 0, 4))
    np.testing.assert_array_equal(
        np.concatenate([b for _, b in order[:2]]),
        np.random.default_rng(43).permutation(5)[:4],
    )
    for step, batch in runner.batches(43, 5, 2, 1, 4):
        np.testing.assert_array_equal(batch, order[step][1])


def test_paired_initialization_preserves_shared_controls(runner, tmp_path):
    source = tmp_path / "paired.npz"
    value = np.arange(4).reshape(2, 2).astype(np.float32)
    np.savez(
        source,
        **{"encoder/layers_0/seq/B_re": value, "encoder/layers_0/seq/C_re": value},
    )
    zeros = np.zeros_like(value)
    block = {
        "content_real": zeros,
        "readout_real": zeros,
        "phase_controller": np.zeros(3),
    }
    model = runner.paired_parameters({"layer_0": {"sparc": block}}, source)
    imported = model["layer_0"]["sparc"]
    np.testing.assert_array_equal(imported["content_real"], value.T)
    np.testing.assert_array_equal(imported["readout_real"], value)
    np.testing.assert_array_equal(imported["phase_controller"], 0)


def test_generated_parameters_follow_paired_draw_order(runner):
    import jax
    import jax.numpy as jnp
    from flax.core import bind

    config = {"task": "FordA", "width": 2, "layers": 1, "seed": 42, "steps": 3}
    params = runner.initialize(config)[0].params
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        key = jax.random.split(jax.random.PRNGKey(42))[0]
        root = bind({}, rngs={"params": jax.random.split(key)[0]}, mutable=True)
        seq = root.push("encoder").push("layers_0").push("seq")
        keys = [seq.make_rng("params") for _ in range(8)]
        content = jax.random.normal(keys[3], (2, 2), dtype=jnp.float32).T / 2
        skip = jax.random.normal(keys[7], (2,), dtype=jnp.float32)
    recurrent = params["layer_0"]["sparc"]
    np.testing.assert_array_equal(recurrent["content_real"], content)
    np.testing.assert_array_equal(recurrent["skip"], skip)
    np.testing.assert_array_equal(recurrent["phase_controller"], 0)
    np.testing.assert_array_equal(recurrent["write_phase_response"], 0)


def test_paired_dropout_masks(runner):
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from flax.core import bind

    class Block(nn.Module):
        @nn.compact
        def __call__(self, x):
            return jnp.stack(
                [
                    nn.Dropout(0.1, broadcast_dims=(1,), deterministic=False)(x)
                    for _ in range(2)
                ]
            )

    class Probe(nn.Module):
        layer_count: int = 1

        @nn.compact
        def __call__(self, x):
            return Block(name="layer_0")(x)

    key = jax.random.PRNGKey(17)
    x = jnp.ones((3, 4, 64))
    outputs = runner.apply_training(Probe(), {}, x, rngs={"dropout": key})
    # In the original per-sequence model a single scope supplies both masks.
    for i, subkey in enumerate(jax.random.split(key, len(x))):
        encoder = bind({}, rngs={"dropout": subkey}).push("encoder")
        scope = encoder.push("layers_0").push("drop")
        for values in outputs[:, i]:
            mask = jax.random.bernoulli(scope.make_rng("dropout"), 0.9, (1, 64))
            np.testing.assert_allclose(values, jnp.where(mask, x[i] / 0.9, 0))


def test_resume_matches_continuous_training(dataset, runner, tmp_path):
    run, continuous = tmp_path / "run", tmp_path / "continuous"
    options = {"steps": 3, "width": 2, "layers": 1, "batch_size": 2}
    runner.train(dataset, run, **options, stop_after=1)
    assert not (run / "final.msgpack").exists()
    with pytest.raises(ValueError, match="identical"):
        runner.train(dataset, run, **options, seed=43, resume=True)
    runner.train(dataset, run, **options, resume=True)
    runner.train(dataset, continuous, **options)
    assert (run / "final.msgpack").read_bytes() == (
        continuous / "final.msgpack"
    ).read_bytes()
    result = runner.evaluate(dataset, run)
    assert result["test_count"] == 3
    assert result["test_accuracy"] == result["hits"] / 3
    assert result == json.loads((run / "result.json").read_text())
