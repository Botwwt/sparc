# JAX and Flax

[Installation](../README.md#installation) · [Evaluation](evaluation.md) · [GPU mixer](gpu.md)

Use Python 3.11 or 3.12. The JAX extra pins JAX 0.4.38, Flax 0.10.2, Optax 0.2.4 and NumPy 1.26.4. The examples run on CPU and use generated inputs.

```bash
python -m pip install -e ".[jax,test]"
python examples/online_control_rtrl.py
python examples/sequence_classification.py
```

## From the paper to the code

Each layer projects its input onto two learned directions. [recurrence_terms](../sparc/recurrence.py) builds the complex multiplier and the new write. Both the online cell and the sequence layer use this function.

| Paper quantity | Implementation | Shape for one step |
| --- | --- | --- |
| Decay rate $\nu$ | `exp(decay_log)` | `[H]` |
| Base frequency $\theta$ | `exp(frequency_log)` | `[H]` |
| Retention signal $c_t$ | `log(16) * retention` | `[B]` |
| Phase proposal $d_t$ | `(pi / 2) * phase` | `[B]` |
| Transition $\lambda_t$ | `transition` | `[B, H]` complex |
| New write $w_t$ | `write` | `[B, H]` complex |

`B` is batch size, `H` is the number of complex modes and `D` is input width. The controller weights include a bias coordinate. Both controllers start at zero. The initial multiplier of a mode is therefore its learned base transition.

The implementation stores the log write gain at neutral controls. For base retention $r=e^{-\nu}$, the normalized write scale is proportional to $\sqrt{(1-\rho_t^2)/(1-r^2)}$. The gate uses twice a sigmoid so its neutral value is one. The constant factors and the scaling of the two signals are absorbed into the learned amplitudes and gate responses.

## Online control

[SPARCRTRLCell](../sparc/layers.py) accepts a carry, a real input `[B, D]` and a boolean reset vector `[B]`. It returns the next carry and `[B, 2H]` real features. The output concatenates the real and imaginary coordinates and applies ReLU by default. Set `output_activation="linear"` to inspect the coordinates directly.

1. Initialize the carry once with `cell.initial_carry(batch_size=B, input_size=D)`.
2. Pass the returned carry to the next step. Mark new episodes in `reset` so the corresponding state and traces are cleared together.
3. Apply the loss to the returned features or to the [actor and critic](../sparc/networks/actor_critic.py) that consume them.

The [RTRL update](../sparc/training/rtrl.py) propagates recurrent parameter derivatives alongside the state. The trace holds `H * (4 * D + 7)` complex entries per example, independent of sequence length. Each shared head still has a separate sensitivity for each mode. The custom backward rule contracts those traces and differentiates the current input locally.

At fixed inputs and weights, recurrent gradients match full unrolling. After an optimizer step the carried trace reflects earlier parameter values. [The online example](../examples/online_control_rtrl.py) updates immediately using sample targets. The [PPO runner](ppo.md) collects rollouts and caches incoming sensitivities for minibatch updates.

## Parallel classification

[SPARCSequenceLayer](../sparc/layers.py) maps `[B, T, D]` to `[B, T, D]`. A prefix scan composes the transitions in temporal order. A learned readout projects the complex states back to the model width and adds a skip connection.

[SPARCSequenceClassifier](../sparc/networks/sequence_classifier.py) adds an input embedding, residual layers and a pooled classification head. The [BPTT utilities](../sparc/training/bptt.py) apply Adam to the recurrent parameters and AdamW to the remaining weights. [The classification runner](../experiments/classification/runner.py) shows how to initialize once, update under `jax.jit` and disable dropout at test time.

## Running on an accelerator

For a compatible Linux CUDA 12 installation, add `"jax[cuda12]==0.4.38"` to the installation command. Check the active backend with `python -c "import jax; print(jax.devices())"`. The [Triton mixer](gpu.md) uses a separate PyTorch environment.

## Numerical checks

```bash
python -m pytest -q tests/test_jax.py
```

The tests exercise nonzero control heads and gate responses, both supported content activations and a reset affecting just one example in the batch. They check the parallel scan against sequential execution and the final loss gradient against direct differentiation through the complete sequence.
