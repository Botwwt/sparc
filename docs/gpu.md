# PyTorch and Triton

[Installation](../README.md#installation) · [Training example](../examples/mixer.py) · [Benchmark](../benchmarks/benchmark_mixer.py)

## Installation

For Linux x86-64 with an NVIDIA GPU, the GPU extra pins PyTorch 2.4.0 and Triton 3.0.0.

```bash
python -m pip install -e ".[gpu,test]"
python examples/mixer.py
python -m pytest -q tests/test_gpu.py
```

If you already have a compatible CUDA build of PyTorch and Triton, install the project with `python -m pip install -e ".[test]"` to keep that stack. The mixer tests also ran with Python 3.12, PyTorch 2.5.1+cu124 and triton-windows 3.1.0.post17.

## Interface

Import `SPARCMixer` from `sparc_gpu`. This replaces the standalone GPU module formerly imported as `sparc`. The JAX imports remain unchanged.

| Call | Inputs | Returns |
| --- | --- | --- |
| `mixer(x)` | `[B, T, W]` | `(y, None)` with `y.shape == x.shape` |
| `mixer(x, return_cache=True)` | A nonempty prefix | `(y, (real, imag))` |
| `mixer.step(token, cache)` | `[B, W]` and the preceding cache | `[B, W]` output and the next cache |

Use a positive even width `W`. The mixer maintains `W / 2` complex modes. Its input contains projected real features followed by projected imaginary features. It applies the write nonlinearity and returns the concatenated, rectified state. The [JAX layer](jax.md) includes separate learned content projections and a readout. The two modules have different parameter layouts.

Use FP32 parameters. FP32 and BF16 inputs are tested. The state cache is a pair of FP32 tensors, each shaped `[B, W / 2]`, on the same device as the input. The cache contains the state before output rectification.

## Cached inference

```python
import torch
from sparc_gpu import SPARCMixer

mixer = SPARCMixer(width=128).cuda().eval()
x = torch.randn(2, 65, 128, device="cuda")
with torch.no_grad():
    _, cache = mixer(x[:, :64], return_cache=True)
    mixer.prepare_inference()
    y, cache = mixer.step(x[:, 64], cache)
    full, _ = mixer(x)
    torch.testing.assert_close(y, full[:, -1], rtol=2e-5, atol=1e-5)
```

For a new sequence in selected batch rows, pass `segment_pos` as a tensor of shape `[B]`. A zero clears that row before consuming the token. The prepared step uses a fused inference kernel. Use the sequence call for differentiation.

The [sequence dispatcher](../sparc_gpu/forward/scan.py) selects the scan from the shape and dtype. [Backward kernels](../sparc_gpu/backward/scan.py) compute derivatives for the scan, and the [write kernels](../sparc_gpu/backward/control.py) handle the input-dependent write. [Single-step decoding](../sparc_gpu/forward/decode.py) uses the same retention-scaled phase correction.

## Timing protocol

```bash
python benchmarks/benchmark_mixer.py --mode forward-backward --dtype bf16 --batch 4 --length 2048 --width 2048 --warmup 5 --trials 21 --seed 0
```

Inputs, controls and upstream gradients are initialized before timing. The script warms up the selected path, records CUDA events around each trial and synchronizes before collecting elapsed times.

| Mode | Timed work | Positions per trial |
| --- | --- | --- |
| `forward` | Sequence forward pass with gradients disabled | `B * T` |
| `forward-backward` | Clear gradients, run the mixer, backpropagate to input and parameters | `B * T` |
| `decode` | One fused step from the same precomputed prefix cache | `B` |

`median_ms` measures a whole trial. `positions_per_second` divides the number of positions by that median in seconds. `samples_ms` preserves each trial. Redirect stdout to a JSON file to keep the full record.

For comparisons, match device, precision, shape, software stack, warmup and trial count. These timings exclude data loading, optimizer steps, an external model's projections and compilation. The decode cache carries hidden state only. The online RTRL measurement in Table 3 includes parameter sensitivities and a terminal gradient.
