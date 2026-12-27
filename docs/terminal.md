# RepeatFirstHard with a terminal reward

The policy observes 831 card suits, then makes one sampled guess about the first suit. The environment gives a single reward of +1/831 or −1/831. Cards are dealt independently of guesses, so the implementation skips unused actions before the final draw. For the experiment that updates after each scored guess, see [per-draw training](cards.md).

## Train and evaluate

Run from the repository root. All games are generated locally. The original protocol uses CPU JAX with the pinned dependencies. The study batched multiple seeds and conditions together. Processing one seed and condition at a time can change floating-point rounding and subsequent sampled actions.

```sh
python -m pip install -e ".[jax]"
python -m experiments.cards.terminal --arm current --seed 42 --run-dir runs/cards/terminal/current-42
python -m experiments.cards.terminal --arm current --seed 42 --run-dir runs/cards/terminal/current-42 --evaluate
```

Each run covers one training condition and one seed. Use a distinct run directory per combination. Seeds 42–51 form the initial block and 52–81 form the replication block. Compare conditions within the same seed to keep initialization, decks and categorical sampling uniforms paired.

| `--arm` | Phase gain | Recurrent gradient |
| --- | --- | --- |
| `current` | 1 − ρ | Full BPTT |
| `log` | −log ρ | Full BPTT |
| `fixed` | 1 − r | Full BPTT |
| `square` | (1 − ρ)² | Full BPTT |
| `unit` | 1 | Full BPTT |
| `train_off` | 0 | Full BPTT |
| `tbptt16` | 1 − ρ | Detach after draw 815 |
| `readout` | 1 − ρ | Freeze recurrence |

Here ρ is the effective retention and r is the learned base retention. Disabling the angular correction keeps the base frequency and the write gate. All conditions start from zero state and retain the full forward history. Four input channels identify the opening suit and four encode later draws. Only the current observation enters the 16-mode recurrence.

The first 126 games and their final action uniforms match the per-draw protocol. The remaining 8,066 games use separate JAX permutation keys and NumPy uniforms. At fixed weights, the implementation computes one transition for each of the eight possible input channels and scans the deck. The loss uses the sampled success indicator, a 0.25 baseline and an entropy bonus of 0.02. Each of 2,048 Adam updates averages gradients over four games, clips the joint norm to one and uses a learning rate of 0.003. Log-frequency steps receive a factor of 0.1 after Adam.

## Checkpoint and resume

Training saves `terminal.msgpack` every 64 updates and at the requested stopping point. The file contains weights, Adam state, seed, condition and completed update count. Repeating the command with `--resume` reconstructs the shared game stream and continues at the next batch. The `--stop-after` value is an absolute update number.

```sh
python -m experiments.cards.terminal --arm tbptt16 --seed 42 --run-dir runs/cards/terminal/tbptt16-42 --stop-after 2
python -m experiments.cards.terminal --arm tbptt16 --seed 42 --run-dir runs/cards/terminal/tbptt16-42 --resume
python -m experiments.cards.terminal --arm tbptt16 --seed 42 --run-dir runs/cards/terminal/tbptt16-42 --evaluate
```

Training prints monitoring measurements at initialization and every 256 updates on 128 independent games. These measurements do not select a checkpoint. Evaluation uses the final weights on 256 held-out games and prints JSON. The primary metric `accuracy` is the fraction of correct sampled guesses. The secondary metrics are `expected_accuracy`, the mean probability assigned to the opening suit, and `signed_payoff`, twice the sampled accuracy minus one.

With pytest installed, run `python -m pytest tests/test_terminal.py` to check the shared streams, checkpoint continuation and all eight reverse-mode gradients against forward sensitivities.
