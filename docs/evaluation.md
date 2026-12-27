# Evaluation guide

[Overview](../README.md) · [JAX](jax.md) · [PyTorch and Triton](gpu.md)

Run these commands from the repository root after installing the [JAX dependencies](../README.md#installation).

## Phase sensitivity

```bash
python evals/phase_sensitivity.py --length 1024 --epsilon 0.2
python -m pytest -q tests/test_phase_sensitivity.py
```

The [script](../evals/phase_sensitivity.py) follows a mode for one lifetime. It holds total log decay at one and compares current, logarithmic, squared and unit gains. Increase `--length` to observe how each rule steers a longer-lived mode.

- `max_displacement` is the largest Euclidean change in the row mapping gated inputs to state. The adjoint has the same displacement. This value is the square root of the squared quantity in Theorem 1.
- `radians_per_unit_proposal` is the accumulated rotation of a write present before the first step when the proposal is one throughout.

For a recorded trajectory, call `worst_case(rho, gain, epsilon)` with one-dimensional arrays of equal length. It returns the maximum displacement and a perturbation that attains it. The test constructs the complex transition products independently, including trajectories with varying signs, zero gains and saturated half-turns.

## Time series classification

[evals/ucr.py](../evals/ucr.py) accepts a local univariate UCR dataset. Keep the original train and test split.

```text
data/
└── FordA/
    ├── FordA_TRAIN.tsv
    └── FordA_TEST.tsv
```

Each row must contain a numeric class label followed by a fixed number of tab-separated samples, with no header or missing values. The directory name determines both filenames. The runner derives the label vocabulary, mean and standard deviation from the training split.

```bash
python evals/ucr.py data/FordA --seed 42 --width 64 --batch-size 32 --steps 20000
```

For a short installation check, use `--steps 2 --width 8 --batch-size 4`. The runner still evaluates the entire test split.

| Setting | Default |
| --- | --- |
| Architecture | Four residual layers, 64 complex modes per layer |
| Dropout | 0.1 during training, disabled for evaluation |
| Training | 20,000 updates, 32 examples sampled with replacement |
| Learning rate | Warm up over the first 10% of steps from 0.000001 to 0.00195, then cosine decay |
| Recurrent parameters | Adam at one quarter of the base schedule |
| Other parameters | AdamW with 0.05 weight decay |

Each invocation emits one JSON object including the dataset, seed, configuration, final minibatch loss and final test accuracy. `test_accuracy` is a fraction. To report a percentage over independent runs, multiply each fraction by 100, then compute the mean and sample standard deviation. Keep the seeds and individual runs with the summary.

## What the examples cover

| Paper setting | Included here | Metric |
| --- | --- | --- |
| Online control, Tables 1 and 2 | [Actor–critic and immediate RTRL updates](../examples/online_control_rtrl.py) on generated inputs | The example prints its loss. The paper averages training return over the final 100 PPO rollouts per run. |
| Sequence classification, Table 4 | [Full BPTT example](../examples/sequence_classification.py) and [UCR training](../evals/ucr.py) | Final test accuracy for the selected UCR dataset |
| Mixer efficiency, Figure 5 | [Single-device SPARC benchmark](../benchmarks/benchmark_mixer.py) | [Median latency and throughput](gpu.md#timing-protocol) |

The repository provides layers, training primitives and the UCR runner. The full PPO, permuted MNIST, Long Range Arena and baseline training pipelines, datasets and pretrained checkpoints are outside this release.
