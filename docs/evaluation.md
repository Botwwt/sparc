# Evaluation guide

[Overview](../README.md) · [JAX](jax.md) · [PyTorch and Triton](gpu.md)

Run these commands from the repository root after installing the [JAX dependencies](../README.md#installation).

## Training and scoring

The [runner](../experiments/reproduce.py) trains SPARC for the full budget on one task at a time. For a small check, use the single-run commands in the task guides.

| Suite | Preparation | Default seeds | Scores per run |
| --- | --- | --- | --- |
| PPO | [Install the environments](ppo.md) | 42, 43, 44 | Mean raw return over the last 100 training rollouts. POPGym also evaluates the frozen policy in 64 fresh games. |
| Classification | [Prepare a local dataset](classification.md) | 42, 43, 44 | Test accuracy at the final update |
| LRA | [Prepare a task](lra.md) | 42 | Test accuracy of the checkpoint chosen on the validation split |

Use the same seed list and output root to resume a batch of runs. The runner restores existing checkpoints and starts any missing seeds.

```sh
python -m experiments.reproduce ppo --task repeatfirst --seeds 42 43 44 --resume
python -m experiments.reproduce classification --data data/FordA.npz --resume
python -m experiments.reproduce lra --task image --data data/lra --resume
```

By default, checkpoints and per-run metrics stay under `runs/<suite>/<task>/<seed>/`. Choose a different root with `--output`. Each task's `summary.json` stores per-seed measurements and the mean of each metric, with sample standard deviations for multiple seeds. Accuracy is expressed as a percentage in the summary. Training returns and frozen returns are aggregated separately. A missing or nonfinite score stops aggregation.

For a local TSV dataset outside the paper suite, `python evals/ucr.py data/Example` reads `Example_TRAIN.tsv` and `Example_TEST.tsv`. This example samples with replacement. The classification runner uses a fresh permutation each epoch.

## Credit assignment

The [per-draw experiment](cards.md) updates a small policy at each scored observation. The [terminal experiment](terminal.md) gives the policy a single reward at the final observation. Both use the JAX extra.

For the double-precision gradient checks, install NumPy and PyTorch on CPU. Run from the repository root.

```sh
python -m evals.trace_check
python -m evals.delayed_cue
```

The first command compares forward sensitivities with serial and tree-ordered BPTT, including episode resets. The second changes only the opening cue and measures surviving separation and credit at the same weights. Both write under `runs/diagnostics/` by default.

## Phase sensitivity

```bash
python evals/phase_sensitivity.py --length 1024 --epsilon 0.2
python -m pytest -q tests/test_phase_sensitivity.py
```

The [script](../evals/phase_sensitivity.py) follows a mode for one lifetime. It holds total log decay at one and compares current, logarithmic, squared and unit gains. Increase `--length` to observe how each rule steers a longer-lived mode.

- `max_displacement` is the largest Euclidean change in the row mapping gated inputs to state. The adjoint has the same displacement. This value is the square root of the squared quantity in Theorem 1.
- `radians_per_unit_proposal` is the accumulated rotation of a write present before the first step when the proposal is one throughout.

For a recorded trajectory, call `worst_case(rho, gain, epsilon)` with one-dimensional arrays of equal length. It returns the maximum displacement and a perturbation that attains it. The test constructs the complex transition products independently, including trajectories with varying signs, zero gains and saturated half-turns.
