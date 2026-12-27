"""Adapter for the external Pathfinder generator, using LRA's hard 32x32 settings."""

import hashlib
import os
import random
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .data import SPLITS, TASKS


def save_image(path, array):
    from PIL import Image

    x = np.nan_to_num(np.asarray(array, dtype=np.float32))
    if x.max(initial=0) <= 1:
        x = x * 255
    Image.fromarray(np.rint(x).clip(0, 255).astype(np.uint8)).save(path)


def generate(index, *, repo, cache):
    path = cache / f"batch-{index:03d}.npz"
    if path.exists():
        return path
    from PIL import Image

    sys.path.insert(0, str(repo))
    try:
        import snakes2
    finally:
        sys.path.pop(0)

    snakes2._imsave = save_image
    np.random.seed(1729 + index)
    random.seed(1729 + index)
    with tempfile.TemporaryDirectory(dir=cache) as folder:
        root = Path(folder)
        (root / "metadata").mkdir()
        settings = SimpleNamespace(
            contour_path=folder,
            batch_id=index,
            n_images=1000,
            window_size=[32, 32],
            padding=1,
            antialias_scale=2,
            LABEL=1,
            seed_distance=7,
            marker_radius=1.5,
            contour_length=14,
            distractor_length=4,
            num_distractor_snakes=5,
            snake_contrast_list=[2],
            paddle_contrast_list=[0.75],
            use_single_paddles=True,
            max_target_contour_retrial=4,
            max_distractor_contour_retrial=4,
            max_paddle_retrial=2,
            continuity=1.0,
            paddle_length=2,
            paddle_thickness=0.5,
            paddle_margin_list=[1],
            pause_display=False,
            save_images=True,
            save_metadata=True,
            segmentation_task=False,
            segmentation_task_double_circle=False,
        )
        with open(os.devnull, "w") as stream, redirect_stdout(stream):
            snakes2.from_wrapper(settings)
        metadata = np.load(root / "metadata" / f"{index}.npy", allow_pickle=False)
        if len(metadata) != settings.n_images:
            raise ValueError(f"Incomplete Pathfinder batch {index}")
        x = np.empty((len(metadata), 1024), np.uint8)
        for i, row in enumerate(metadata):
            with Image.open(root / row[0] / row[1]) as image:
                x[i] = np.asarray(image.convert("L"), np.uint8).reshape(1024)
        np.savez(root / "batch.npz", x=x, y=metadata[:, 3].astype(np.int16))
        (root / "batch.npz").replace(path)
    return path


def pathfinder(cache, repo, workers):
    expected = {
        "snakes.py": "b5c577d5e091997374aa397cb0c29a9b1701f79c8111459bfdb3bb737b535f16",
        "snakes2.py": "ceccf034012bee10305b0b55a17b48063050e72d55fa47bcbd992cd487f08acb",
    }
    for filename, checksum in expected.items():
        source = (repo / filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(source).hexdigest() != checksum:
            raise ValueError(
                f"Unexpected {filename}. See docs/lra.md for the generator revision."
            )
    folder = cache / "pathfinder"
    folder.mkdir(exist_ok=True)
    counts = TASKS["pathfinder"].counts
    x = np.empty((sum(counts), 1024), np.uint8)
    y = np.empty(sum(counts), np.int16)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(
            partial(generate, repo=repo, cache=folder), range(len(y) // 1000)
        )
        for i, path in enumerate(jobs):
            with np.load(path, allow_pickle=False) as data:
                x[i * 1000 : (i + 1) * 1000], y[i * 1000 : (i + 1) * 1000] = (
                    data["x"],
                    data["y"],
                )
            print(f"Prepared Pathfinder batch {i + 1}", flush=True)
    order = np.random.default_rng(42).permutation(len(y))
    for split, ids in zip(SPLITS, np.split(order, np.cumsum(counts[:-1]))):
        yield split, ((x[i], 1024, y[i]) for i in ids)
