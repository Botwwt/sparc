# Full-sequence classification

Run the commands from the repository root after installing `python -m pip install -e ".[jax]"`.
The runner trains the SPARC model on one task and seed per invocation.

## Prepare a local dataset

Use the official splits. Each source directory should contain the files listed below.
Preparation checks the example counts, sequence lengths, finite values and label vocabulary.

| Task argument | Source files | Train / test | Length |
| --- | --- | ---: | ---: |
| `FordA` | UCR `FordA_{TRAIN,TEST}.tsv` | 3,601 / 1,320 | 500 |
| `StarLightCurves` | UCR `StarLightCurves_{TRAIN,TEST}.tsv` | 1,000 / 8,236 | 1,024 |
| `UWaveGestureLibraryAll` | UCR `UWaveGestureLibraryAll_{TRAIN,TEST}.tsv` | 896 / 3,582 | 945 |
| `PermutedMNIST` | MNIST `{train,t10k}-images-idx3-ubyte` and `{train,t10k}-labels-idx1-ubyte`, optionally gzipped | 60,000 / 10,000 | 784 |
| `SequentialCIFAR10Gray` | CIFAR-10 binary release, `data_batch_1.bin` through `data_batch_5.bin` and `test_batch.bin` | 50,000 / 10,000 | 1,024 |

UCR files may also use the univariate `.ts` format with comma-separated values and a numeric class after the final colon. Match the filename case to the task argument.
The MNIST loader uses one `np.random.default_rng(1729).permutation(784)` for both splits and all seeds. CIFAR-10 uses rounded 8-bit grayscale luminance in row order, without augmentation.

```sh
python -m experiments.classification prepare --task FordA --source data/FordA --data data/FordA.npz
python -m experiments.classification prepare --task StarLightCurves --source data/StarLightCurves --data data/SLC.npz
python -m experiments.classification prepare --task UWaveGestureLibraryAll --source data/UWaveGestureLibraryAll --data data/UWave.npz
python -m experiments.classification prepare --task PermutedMNIST --source data/MNIST/raw --data data/pMNIST.npz
python -m experiments.classification prepare --task SequentialCIFAR10Gray --source data/cifar-10-batches-bin --data data/sCIFAR-10.npz
```

Alternatively, pass a local research NPZ to `--source`. It must contain unnormalized
sequences `X` and `T` with shape `[examples, length]` and numeric labels `Y` and `Q`
with shape `[examples]` for train and test respectively. This preserves any original
pixel permutation or grayscale conversion. Choose a new filename for `--data`.

## Train, resume and evaluate

```sh
python -m experiments.classification train --data data/FordA.npz --output runs/FordA-42 --seed 42
python -m experiments.classification eval --data data/FordA.npz --output runs/FordA-42
```

Repeat for seeds 43 and 44 with separate output directories and for each prepared file.
Report the mean and sample standard deviation of `100 * test_accuracy` over the three seeds.

Training fits a single mean and population standard deviation on the full training split.
Each epoch uses a fresh permutation seeded by `seed + 1000003 * epoch` and drops
the incomplete batch. Each update backpropagates through the entire sequence.
The default classifier has four residual blocks, width 64, 64 complex modes per
layer, pre-layer normalization, a GLU, dropout 0.1 and temporal mean pooling.

The default budget is 20,000 updates of 32 examples. The base rate rises linearly
from 0.000001 to 0.001953125 over 2,000 updates, then decays by cosine to 0.000001.
Gradients are clipped to global norm 1. Recurrent parameters use Adam at a quarter
of the base rate. Other parameters, including the complex readout and skip, use
AdamW with weight decay 0.05.

The run directory contains `config.json` and `resume.msgpack` with model parameters,
optimizer and step. Checkpoints are written every 250 updates and at the requested
endpoint. To interrupt cleanly, add `--stop-after 500` to the training command.
Continue with the original command plus `--resume`, leaving out `--stop-after`.
Resume checks the training data and settings. Dropout keys and sample order are
derived from the seed and step. A short independent check can use
`--steps 2 --batch-size 2 --width 8 --layers 1` in a new directory.

Only the final update produces `final.msgpack`. The separate evaluation command
applies the saved training statistics and scores every test example, including
the last partial batch. It writes `result.json` with accuracy as a fraction,
mean cross-entropy, counts and the checkpoint digest.

## Paired initialization and dropout

The runner generates the initial weights on CPU with the Flax scope names and
random draw order used for the paired comparison. It transposes the two content
matrices for the public model and initializes the SPARC controllers and write
responses to zero. The generator was checked against the reference arrays for
2, 3, 8 and 10 classes at seeds 42, 43 and 44. Both splits of all three UCR
datasets (from `.ts` files), the MNIST permutation and the CIFAR-10 grayscale
conversion were checked against the input sequences used in that comparison.

No initializer downloads are needed. To supply a local reference NPZ instead,
pass `--initial-weights` during both training and resume.

The training runner splits each step's dropout key by example. Within each
layer, it draws two masks from the same Flax scope and broadcasts each over
time, matching the paired classifier. Inference disables dropout. Backend
and floating-point differences can still affect scores over a full run.
