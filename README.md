# SPARC

**Shared Phase and Retention Control for Efficient Adaptive Spectral Recurrence**

Wentao Wang, Hengyu Zhong, Yunhan Jiang, Jialiang An, Xutao Mao, Meng Lu

![SPARC layer, online RTRL and parallel BPTT](assets/overview.png)

## Installation

Use Python 3.11 or 3.12. For Brax on Linux, install `.[jax,ppo,control,test]`.

```sh
python -m pip install -e ".[jax,ppo,test]"
```

## Reproduce

Prepare the data using the linked guides, then run one task at a time.

| Guide | Train and evaluate SPARC |
| --- | --- |
| [POPGym and position-only control](docs/ppo.md) | `python -m experiments.reproduce ppo --task repeatfirst` |
| [Time series and sequential images](docs/classification.md) | `python -m experiments.reproduce classification --data data/FordA.npz` |
| [Long Range Arena](docs/lra.md) | `python -m experiments.reproduce lra --task image` |

[Per-draw RTRL](docs/cards.md) · [Terminal rewards](docs/terminal.md) · [Seeds and evaluation](docs/evaluation.md) · [JAX](docs/jax.md) · [PyTorch and Triton](docs/gpu.md) · [Citation](CITATION.cff)
