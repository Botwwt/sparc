# SPARC

> **Shared Phase and Retention Control for Efficient Adaptive Spectral Recurrence**\
> Wentao Wang, Hengyu Zhong, Yunhan Jiang, Jialiang An, Xutao Mao, Meng Lu

[Installation](#installation) · [Usage](#usage) · [Experiments](#experiments) · [Citation](#citation)

SPARC is a complex recurrent layer for long sequences. At each step, the input produces two scalars shared across all modes.
One controls decay and the other proposes a phase correction.
A mode that retains a fraction $\rho_t$ of its amplitude applies only $1-\rho_t$ of the correction.
This keeps long-lived modes close to their learned frequencies while letting faster modes track changing inputs.

![A SPARC layer and its two training paths. RTRL carries sensitivities forward. BPTT propagates gradients backward.](assets/overview.png)

Both training paths use the [same recurrence](sparc/recurrence.py).
[Real-time recurrent learning](sparc/training/rtrl.py) (RTRL) carries sensitivities forward for online updates as feedback arrives.
With a full sequence, [backpropagation through time](sparc/training/bptt.py) (BPTT) computes states and gradients with parallel scans.

## Installation

Use Python 3.11 or 3.12. The [JAX and Flax](docs/jax.md) examples run on CPU.

```sh
git clone https://github.com/Botwwt/sparc.git
cd sparc
python -m pip install -e ".[jax,ppo,test]"
```

For [Brax control](docs/ppo.md) on Linux, use `python -m pip install -e ".[jax,ppo,control,test]"`.
The [PyTorch and Triton mixer](docs/gpu.md) has a separate installation for Linux with CUDA.

## Usage

[`SPARCSequenceLayer`](sparc/layers.py) processes a full batch of sequences with a parallel scan.
The [sequence classifier](examples/sequence_classification.py) stacks these layers and trains with full BPTT.

```python
import jax
from sparc import SPARCSequenceLayer

x = jax.random.normal(jax.random.key(0), (2, 128, 64))  # batch, length, width
layer = SPARCSequenceLayer(model_width=64, modes=64)
variables = layer.init(jax.random.key(1), x)
y = layer.apply(variables, x)
assert y.shape == x.shape
```

<details>
<summary><b>Online recurrence with JAX</b></summary>

[`SPARCRTRLCell`](sparc/layers.py) carries the state and its parameter sensitivities from one step to the next.
Set `reset` for each batch element that starts a new episode.

```python
import jax
import jax.numpy as jnp
from sparc import SPARCRTRLCell

cell = SPARCRTRLCell(modes=64)
carry = cell.initial_carry(batch_size=2, input_size=8)
x = jax.random.normal(jax.random.key(0), (2, 8))
reset = jnp.zeros(2, dtype=bool)
variables = cell.init(jax.random.key(1), carry, x, reset)
carry, features = cell.apply(variables, carry, x, reset)
assert features.shape == (2, 128)
```

Run `python examples/online_control_rtrl.py` for an [actor–critic example](examples/online_control_rtrl.py) that updates the weights at every step.

</details>

<details>
<summary><b>GPU mixer with PyTorch and Triton</b></summary>

Install the GPU extra in a separate environment with `python -m pip install -e ".[gpu,test]"`. [`SPARCMixer`](sparc_gpu/mixer.py) takes projected real and imaginary features and returns the recurrent output and an optional state cache.

```python
import torch
from sparc_gpu import SPARCMixer

mixer = SPARCMixer(width=128).cuda()
x = torch.randn(2, 64, 128, device="cuda")
y, _ = mixer(x)
assert y.shape == x.shape
y.square().mean().backward()
```

See [training and cached decoding](examples/mixer.py) and the [GPU benchmark](benchmarks/benchmark_mixer.py).

</details>

## Experiments

Follow the linked guides to prepare data and run shorter checks. The commands below train and evaluate SPARC with the full task budgets.

| Task | Train and evaluate |
| --- | --- |
| [POPGym](docs/ppo.md) | `python -m experiments.reproduce ppo --task repeatfirst` |
| [Position-only control](docs/ppo.md) | `python -m experiments.reproduce ppo --task walker` |
| [Time series and sequential images](docs/classification.md) | `python -m experiments.reproduce classification --data data/FordA.npz` |
| [Long Range Arena](docs/lra.md) | `python -m experiments.reproduce lra --task image` |

Add `--resume` to continue from saved checkpoints in `runs/`. See [evaluation protocols](docs/evaluation.md) for default seeds and scoring.

The card games have separate training scripts for [per-draw feedback](docs/cards.md) and [a single terminal reward](docs/terminal.md).

## Citation

If you use SPARC in your research, please cite this [implementation](CITATION.cff).
