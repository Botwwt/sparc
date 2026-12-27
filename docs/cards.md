# Per-draw RTRL on the card games

The [online trainer](../experiments/cards/online.py) updates a 16-mode SPARC
policy immediately after each scored guess. For the version with one reward
per game see [terminal feedback](terminal.md). The [PPO experiments](ppo.md)
use a separate actor and critic and reuse traces across minibatches.

## Run a trial

Install from the repository root with `python -m pip install -e ".[jax,test]"`.
The command uses JAX on CPU and generates shuffled cards locally. A small
run exercises every gain rule and tests recovery at a game boundary.

```sh
python -m experiments.cards.online --task RepeatPreviousEasy --output runs/cards/check --seeds 42 --episodes 2 --monitor-episodes 1 --eval-episodes 2 --stop-after 1
python -m experiments.cards.online --task RepeatPreviousEasy --output runs/cards/check --seeds 42 --episodes 2 --monitor-episodes 1 --eval-episodes 2 --resume
```

Use a fresh directory for each task. Omit the budget and seed overrides
to run the full protocol. Training ends with held-out evaluation. The
second command repeats evaluation using the saved final weights.

```sh
python -m experiments.cards.online --task RepeatFirstHard --output runs/cards/first-hard
python -m experiments.cards.online --task RepeatFirstHard --output runs/cards/first-hard --eval-only
```

| Task | Decks | Draws | Unscored prefix | Training games |
| --- | ---: | ---: | ---: | ---: |
| `RepeatFirstEasy` | 1 | 51 | 0 | 2048 |
| `RepeatFirstMedium` | 8 | 415 | 0 | 252 |
| `RepeatFirstHard` | 16 | 831 | 0 | 126 |
| `RepeatPreviousEasy` | 1 | 52 | 4 | 2048 |
| `RepeatPreviousMedium` | 2 | 104 | 32 | 1365 |
| `RepeatPreviousHard` | 3 | 156 | 64 | 1069 |

RepeatFirst asks for the opening suit. RepeatPrevious asks for the suit
seen 4, 32 or 64 draws earlier. The unscored prefix advances state and
eligibility traces without updating weights or Adam moments. With $N$ scored
draws, a correct guess earns $1/N$ and an incorrect guess earns $-1/N$.

## Model and gains

The [model](../experiments/cards/model.py) receives the opening suit through
four one-hot channels and all later suits through four other channels. A
linear softmax head samples an action from the real and imaginary state.
For each scored draw the optimizer minimizes

$$
-(\mathbf{1}_{r>0}-1/4)\log\pi(a)-0.02\,\mathcal H(\pi).
$$

The next draw uses the new weights and the carried state and traces.
At each new game the state and traces reset and the Adam moments persist.
The joint gradient norm limit is 1. Adam uses learning rate 0.001 with
a factor of 0.1 on the log-frequency update after moment normalization.

By default each trial trains all six rules. Use `--laws current unit` to
select a subset. Given current retention $\rho_t$ and base decay $\nu$,
the gain multiplies the adaptive phase proposal.

| Rule | Gain |
| --- | --- |
| `current` | $1-\rho_t$ |
| `log` | $-\log\rho_t$ |
| `fixed` | $1-\exp(-\nu)$ |
| `square` | $(1-\rho_t)^2$ |
| `unit` | $1$ |
| `train_off` | $0$ |

Each rule has its own derivatives. When `current` is included the evaluator
also runs `switch_off`, setting the gain to zero for the frozen current
weights. Both off conditions keep the base frequency and write gate.

## Pairing, scoring and recovery

Training seeds 42 through 51 share initialization, shuffled decks and action
uniforms across rules within each seed. Training, monitoring and held-out
evaluation use separate random streams. Each run evaluates 128 monitoring
games at initialization and eight rounded training milestones. The
monitoring scores never select a checkpoint.

The default test uses 256 stochastic games per seed for Medium and Hard.
For Easy the runner evaluates 1024 games and reports the first 256 separately
for comparison across all spans. Changing `--eval-episodes` changes the
JAX key split, so keep the defaults to recover the original paired streams.

- `checkpoint.msgpack` holds weights, optimizer, settings and return history.
  Use `--stop-after` to pause after an absolute number of games. Resume with
  the same training settings and `--resume`, omitting the stop flag.
- `result.json` contains per-seed raw mean returns, the across-seed mean
  and sample standard deviation. Ten-seed comparisons include pointwise
  95% paired Student t intervals for current minus each alternative.
- `returns.npz` stores training and test returns by game, condition and seed.
  The monitoring array uses checkpoint, training rule and seed. The
  `laws`, `conditions` and `seeds` fields in the JSON give the axis order.

The implementation batches the six training rules together. The original
study ran `train_off` separately. Floating-point variation can change sampled
actions and subsequent updates.
