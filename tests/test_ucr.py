"""Train/test separation for the univariate UCR runner."""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("optax")

from evals.ucr import load_ucr


@pytest.fixture()
def dataset(tmp_path):
    root = tmp_path / "Example"
    root.mkdir()
    (root / "Example_TRAIN.tsv").write_text("5\t1\t3\n-1\t1\t3\n")
    return root


def test_train_statistics_and_label_map(dataset):
    (dataset / "Example_TEST.tsv").write_text("5\t11\t13\n")
    train, labels, test, targets = load_ucr(dataset)
    np.testing.assert_array_equal(train[:, :, 0], [[-1, 1], [-1, 1]])
    np.testing.assert_array_equal(labels, [1, 0])
    np.testing.assert_array_equal(test, [[[9], [11]]])
    np.testing.assert_array_equal(targets, [1])


@pytest.mark.parametrize("row", ["9\t1\t3", "-1\t2", "5\t1\tnan"])
def test_malformed_test_split(dataset, row):
    (dataset / "Example_TEST.tsv").write_text(row + "\n")
    with pytest.raises(ValueError):
        load_ucr(dataset)
