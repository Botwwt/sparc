# Long Range Arena with SPARC

From the repository root, install the JAX dependencies and prepare one task at a time. The example uses Image. Substitute `listops`, `text` or `retrieval` in both the task name and run directory for the other main tasks.

```sh
python -m pip install -e ".[jax]"
python -m experiments.lra.prepare --task image
python -m experiments.lra.train --task image --run-dir runs/lra/image
python -m experiments.lra.evaluate --task image --run-dir runs/lra/image
```

Each command accepts `--data-dir` (default `data/lra`). Preparation creates a task directory with memory-mapped arrays and a `TASK.json` manifest. It refuses to overwrite an existing task. Downloaded source files are cached in `data/lra/downloads`. For offline use, place the named archives or TSV files there before preparation. The loader verifies checksums before processing.

| Task | Input length | Training / validation / test examples | Updates | Microbatch | Validate every |
| --- | ---: | ---: | ---: | ---: | ---: |
| Image | 1,024 | 45,000 / 5,000 / 10,000 | 20,000 | 4 | 500 |
| ListOps | 2,000 | 96,000 / 2,000 / 2,000 | 20,000 | 4 | 500 |
| Text | 4,000 | 22,500 / 2,500 / 25,000 | 5,000 | 32 | 250 |
| Retrieval | 2 × 4,000 | 147,086 / 18,090 / 17,437 | 5,000 | 32 | 250 |
| Pathfinder32 (supplement) | 1,024 | 160,000 / 20,000 / 20,000 | 20,000 | 4 | 500 |

## Data preparation

- **Image** uses the [CIFAR-10 Python release](https://www.cs.toronto.edu/~kriz/cifar.html), `cifar-10-python.tar.gz`. Round the grayscale intensity computed with RGB coefficients (0.299, 0.587, 0.114), flatten row by row and scale to [−1, 1]. Reserve the final 5,000 training images for validation. The test split stays intact.
- **ListOps** generates expressions locally using the [LRA grammar](https://github.com/google-research/long-range-arena/blob/cd31e5c6b8e5bceabd28de2d2afb23f7ae5d36d8/lra_benchmarks/data/listops.py). Seed 1729 controls tree generation and shuffling. Sort distinct expressions with 501–1,999 tokens by their parenthesized forms before shuffling. Token zero is padding. Generating the full corpus can take several minutes.
- **Text** uses the [Stanford Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/) archive `aclImdb_v1.tar.gz`. Sort labeled reviews by class and filename, then shuffle training reviews with NumPy seed 42. Encode the first 4,000 raw bytes and pad shorter inputs. Keep the original test set.
- **Retrieval** uses the [paired ACL Anthology Network files](https://huggingface.co/datasets/OpenNLPLab/lra/tree/6cb133c44f406da743661488df9e977b87d98775/data/aan), `new_aan_pairs.{train,eval,test}.tsv`. Allow roughly 13 GB for the downloads and prepared arrays. Encode each document separately with the Text byte convention.

## Training and checkpoint selection

The classifier has four residual layers with width 256, 256 complex modes, pre-layer normalization, GELU, a gated linear unit and dropout of 0.1 shared over time. Final layer normalization precedes masked mean pooling. Retrieval uses a shared encoder for both documents and combines their pooled representations, elementwise product and signed difference before a hidden layer and classifier.

The default seed is 42. Updates use full-sequence BPTT, FP32 and the highest JAX matrix multiplication precision. Gradients accumulate over 32 examples before global norm clipping at one. AdamW warms up from 0.000001 to 0.001 over 1,000 steps and follows cosine decay to 0.000001. Recurrent parameters use one quarter of that schedule with zero weight decay. All other parameters, including the readout and skip, use weight decay 0.05.

Training checkpoints every 100 updates and at the requested stop step. To verify a short run and continue it with the original schedule, use a fresh directory.

```sh
python -m experiments.lra.train --task image --run-dir runs/lra/check --stop-after 2
python -m experiments.lra.train --task image --run-dir runs/lra/check --resume
```

The trainer checks configuration and data identity before restoring `resume.msgpack`. The update number determines both the shuffle position and dropout key. For limited device memory, `--micro-batch-size` accepts a divisor of 32. Changing this value changes dropout sampling and requires a new run. A short run still uses the full model and sequence length. For a tiny offline CPU check, run `python -m pytest tests/test_lra.py` with pytest installed.

Select the highest full-validation accuracy and break ties by lower cross-entropy. Only a completed run exports `best.msgpack`. Training leaves test arrays unopened. Run the evaluation command once after training to measure the selected checkpoint on the full test set. It prints a JSON record with accuracy as a fraction, loss, example count and selection step. Use `--split validation` to inspect validation instead.

## Supplemental Pathfinder32

The optional generator runs on CPU and can take substantial time. Use the pinned [Pathfinder source](https://github.com/drewlinsley/pathfinder/tree/7b538865667dfe16f949ed3b7c8dc6a65ca87099) and its additional dependencies.

```sh
python -m pip install "pillow>=10" "matplotlib>=3.7" "opencv-python-headless==4.11.0.86"
git clone https://github.com/drewlinsley/pathfinder.git data/pathfinder-source
git -C data/pathfinder-source checkout 7b538865667dfe16f949ed3b7c8dc6a65ca87099
python -m experiments.lra.prepare --task pathfinder --generator data/pathfinder-source --workers 4
python -m experiments.lra.train --task pathfinder --run-dir runs/lra/pathfinder
python -m experiments.lra.evaluate --task pathfinder --run-dir runs/lra/pathfinder
```

The adapter verifies the generator files, generates 200 batches of 1,000 images with contour length 14 and seeds starting at 1729, and caches each completed batch. A seed-42 permutation fixes the split. Use the same preparation command after an interruption to reuse the completed batches.
