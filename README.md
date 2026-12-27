# SPARC

**Shared Phase and Retention Control for Efficient Adaptive Spectral Recurrence**

Wentao Wang, Hengyu Zhong, Yunhan Jiang, Jialiang An, Xutao Mao, Meng Lu

SPARC shares two signals across complex recurrent modes. One controls retention. Each mode scales the proposed phase correction by its current amplitude loss, $1-\rho_t$. The same recurrence supports online RTRL and parallel full BPTT.

![SPARC layer, online RTRL and parallel BPTT](assets/overview.png)

## Installation

Use Python 3.11 or 3.12 from the repository root. Install the extras for the implementation you need.

```bash
python -m pip install -e ".[jax,test]"  # JAX and Flax
python -m pip install -e ".[gpu,test]"  # PyTorch and Triton on Linux with CUDA
```

## Run

| Entry point | Command |
| --- | --- |
| [Online RTRL](docs/jax.md) | `python examples/online_control_rtrl.py` |
| [Full BPTT](docs/jax.md) | `python examples/sequence_classification.py` |
| [Phase sensitivity](docs/evaluation.md) | `python evals/phase_sensitivity.py` |
| [UCR classification](docs/evaluation.md) | `python evals/ucr.py data/FordA --seed 42` |
| [Cached inference](docs/gpu.md) | `python examples/mixer.py` |
| [GPU benchmark](docs/gpu.md#timing-protocol) | `python benchmarks/benchmark_mixer.py --mode forward-backward` |

Run `python -m pytest -q` to check the installed implementations. See [CITATION.cff](CITATION.cff) for citation metadata.
