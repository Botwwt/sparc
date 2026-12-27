# SPARC

> **SPARC: Shared Phase and Retention Control for Efficient Adaptive Spectral Recurrence**
>
> Wentao Wang, Hengyu Zhong, Yunhan Jiang, Jialiang An, Xutao Mao, Meng Lu

[Installation](#installation) · [Usage](#usage) · [Evaluation](#evaluation) · [Benchmarks](#benchmarks) · [Citation](#citation)

## About

A complex memory can keep its magnitude and still turn far enough to reverse a prediction. SPARC lets an input steer that memory through two scalar signals shared across all modes. One adjusts decay. The other proposes a rotation, and each mode accepts a fraction of that turn equal to the amplitude it loses.

![SPARC layer, online real-time recurrent learning, and full backpropagation through time](assets/overview.png)

Each mode has a learned decay rate $\nu$ and base frequency $\theta$. Given the shared signals $c_t$ and $d_t$, it updates its state by

$$
\rho_t = \exp(-\nu e^{c_t}), \qquad
\phi_t = \theta + (1-\rho_t)d_t, \qquad
h_t = \rho_t e^{i\phi_t}h_{t-1} + w_t.
$$

Why use $1-\rho_t$? Consider a mode that retains $1/e$ of a write after $n$ steps. A constant proposal $d$ turns it by $n(1-e^{-1/n})d$, which approaches $d$ as the lifetime grows. A unit gain would accumulate $nd$. A squared gain would make the turn vanish. The [phase sensitivity check](evals/phase_sensitivity.py) lets you vary the lifetime and verify the worst-case displacement in Theorem 1.

The same transition carries a write into the state and its derivative into an online trace. With the whole sequence available, the conjugate transition carries gradients back through a parallel scan.

## Installation

Run the commands from the repository root in a fresh Python 3.11 or 3.12 environment. Choose the implementation you need.

| Implementation | Install | Requirements |
| --- | --- | --- |
| [JAX / Flax](docs/jax.md) | `python -m pip install -e ".[jax,test]"` | CPU works for all JAX examples |
| [PyTorch / Triton](docs/gpu.md) | `python -m pip install -e ".[gpu,test]"` | Linux x86-64, NVIDIA GPU and CUDA |
| Both | `python -m pip install -e ".[jax,gpu,test]"` | Same GPU requirements |

The JAX package is `sparc`. Import the PyTorch mixer from `sparc_gpu`. Both install from the same [project](pyproject.toml).

## Usage

### Online updates with RTRL

The [Flax cell](sparc/layers.py) carries the complex state and its parameter sensitivities. A reset clears both for that batch element before reading the next input.

```python
import jax
import jax.numpy as jnp
from sparc import SPARCRTRLCell

cell = SPARCRTRLCell(modes=32)
carry = cell.initial_carry(batch_size=2, input_size=64)
x = jax.random.normal(jax.random.PRNGKey(0), (2, 64))
reset = jnp.array([True, False])
variables = cell.init(jax.random.PRNGKey(1), carry, x, reset)
carry, y = cell.apply(variables, carry, x, reset)
assert y.shape == (2, 64)
```

See [online_control_rtrl.py](examples/online_control_rtrl.py) for a sequence of actor–critic updates using [real-time recurrent learning](sparc/training/rtrl.py).

### Full-sequence training

The [sequence layer](sparc/layers.py) evaluates the recurrence with an associative scan. It includes learned content projections, a complex readout and a skip connection.

```python
import jax
from sparc import SPARCSequenceLayer

layer = SPARCSequenceLayer(model_width=64, modes=64)
x = jax.random.normal(jax.random.PRNGKey(0), (2, 128, 64))
variables = layer.init(jax.random.PRNGKey(1), x)
y = layer.apply(variables, x)
assert y.shape == x.shape
```

[sequence_classification.py](examples/sequence_classification.py) runs a full BPTT update through a [four-layer classifier](sparc/networks/sequence_classifier.py).

### GPU mixer

The [PyTorch mixer](sparc_gpu/mixer.py) takes the two halves of its input as real and imaginary content features. It exposes the recurrent core for use inside a larger model.

```python
import torch
from sparc_gpu import SPARCMixer

mixer = SPARCMixer(width=128).cuda()
x = torch.randn(2, 64, 128, device="cuda", requires_grad=True)
y, _ = mixer(x)
assert y.shape == x.shape
y.square().mean().backward()
```

See [mixer.py](examples/mixer.py) for a training step followed by cached inference and a check against the full sequence.

## Evaluation

| Paper | What you can run | Command |
| --- | --- | --- |
| Theorem 1 | Construct a perturbation attaining the exact worst-case displacement | `python evals/phase_sensitivity.py --length 1024 --epsilon 0.2` |
| Section 2 | Compare RTRL to full unrolling and a parallel scan to serial execution | `python -m pytest -q tests/test_jax.py tests/test_phase_sensitivity.py` |
| Table 4 | Train and evaluate SPARC on a local univariate UCR dataset | `python evals/ucr.py data/FordA --seed 42` |
| GPU implementation | Compare Triton outputs and gradients to eager PyTorch, then check cached decoding | `python -m pytest -q tests/test_gpu.py` |

The paper reports **0.906** mean training return on POPGym RepeatPrevious with PPO and **96.67%** test accuracy on permuted MNIST with full BPTT. The [evaluation guide](docs/evaluation.md) describes the data format, metrics and scope of the included scripts.

## Benchmarks

[benchmark_mixer.py](benchmarks/benchmark_mixer.py) times one mixer on a CUDA device. It reports the median, individual CUDA event timings, throughput and device metadata as JSON.

```bash
python benchmarks/benchmark_mixer.py --mode forward-backward --batch 4 --length 2048 --width 2048
python benchmarks/benchmark_mixer.py --mode forward
python benchmarks/benchmark_mixer.py --mode decode
```

The [timing protocol](docs/gpu.md#timing-protocol) covers the work included in each mode.

## Citation

```bibtex
@misc{wang_sparc,
  title  = {{SPARC}: Shared Phase and Retention Control for Efficient Adaptive Spectral Recurrence},
  author = {Wang, Wentao and Zhong, Hengyu and Jiang, Yunhan and An, Jialiang and Mao, Xutao and Lu, Meng},
  note   = {Manuscript},
  url    = {https://github.com/Botwwt/sparc}
}
```
