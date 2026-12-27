# SPARC policy optimization

Run the commands from the repository root. Install POPGym support with
`python -m pip install -e ".[jax,ppo,test]"`. For the four position-only Brax
tasks on Linux, use `python -m pip install -e ".[jax,ppo,control,test]"`.

## Check the pipeline

A small run exercises sampling, the trace cache, PPO, checkpoint recovery
and evaluation. The first call creates a run directory. The second restores
the first update and runs one more. Use a fresh path for each new run.

```sh
python -m experiments.ppo.train --task repeatfirst --output runs/check --updates 1 --rollout-steps 64 --epochs 1 --minibatches 2 --modes 8
python -m experiments.ppo.train --task repeatfirst --output runs/check --updates 2 --rollout-steps 64 --epochs 1 --minibatches 2 --modes 8 --resume
python -m experiments.ppo.eval --checkpoint runs/check/checkpoint.msgpack --episodes 2
```

## Train and score

Omit the size overrides for a full run. These commands train one seed and
then play 64 fresh games with frozen weights and stochastic actions.

```sh
python -m experiments.ppo.train --task repeatprevious --seed 42 --output runs/repeatprevious/42
python -m experiments.ppo.eval --checkpoint runs/repeatprevious/42/checkpoint.msgpack --seed 900042 --episodes 64 --output runs/repeatprevious/42/eval.json
```

| Family | Task names | Updates | Steps | Epochs per update | Complex modes |
| --- | --- | ---: | ---: | ---: | ---: |
| POPGym Easy | `autoencode`, `countrecall`, `repeatfirst`, `repeatprevious`, `pendulum`, `higherlower` | 1953 | 3,999,744 | 10 | 64 |
| Position-only control | `ant`, `walker`, `hopper`, `cheetah` | 2441 | 4,999,168 | 4 | 192 |

The primary score in `result.json` is `final_100_rollout_mean_return`. Each
rollout contributes the mean raw return of episodes completed during that
rollout. The score gives all 100 means equal weight. It is null if fewer than
100 rollouts are available or any rollout in the window has no completed
episode. For a three-seed comparison, repeat training with separate output
directories, for example with seeds 42, 43 and 44. Report the mean and
sample standard deviation of the three training scores. Frozen evaluation
reports individual returns and their mean separately in `eval.json`.

`rollouts.jsonl` records each update, environment steps, episode count,
return sum and mean, policy and value losses, and gradient norm before
clipping. A zero count marks an empty rollout and its logged mean is zero.
`checkpoint.msgpack` stores the optimizer, model, recurrent state and traces,
environment, running statistics, random key and committed history. The
trainer saves at initialization, every eight updates and the final update.
Change the interval with `--save-every`. Resume with the same settings and
`--resume`. The trainer restores the log to the checkpoint boundary.
`--updates` counts the total number of updates, including those restored.

## Implementation

The [actor and critic](../sparc/networks/actor_critic.py) share a width-64
tanh encoder. A rectifier acts on the concatenated real and imaginary state
before separate width-64 tanh heads. The policy samples categorical actions,
or a diagonal Gaussian with learned state-independent log standard deviation
for Noisy Pendulum and control. The simulator uses a clipped action. The
likelihood and Noisy Pendulum's previous-action feature use the original draw.

The [collector](../experiments/ppo/rollout.py) uses one environment. At each
of 2048 interactions it stores the incoming state, all RTRL traces and the
episode-start flag. The flag clears state and traces together before the next
observation. Both termination and time limits cut the advantage recursion.
Control pools observation coordinates for running normalization. The
discounted reward statistic updates as
`g = reward + 0.99 * (1 - done) * g`, with `done` from the current
transition. The optimizer sees the reward divided by the running standard
deviation of `g`. Episode scores always use the raw reward. POPGym skips
both normalizers and appends the previous action and an episode-start bit
to the observation. The previous-action vector is zero at reset.

The [PPO update](../experiments/ppo/core.py) shuffles transitions into 32
minibatches per epoch. It holds targets and incoming traces fixed and
recomputes the current step with the latest weights. This approximates
replaying history after weights change. The encoder receives gradients
through the current observation. The cache grows linearly with rollout
length. Shorten `--rollout-steps` for a memory-constrained check and keep it
divisible by `--minibatches`.

The discount is 0.99 and GAE uses 0.95. The policy and value clips are 0.2,
the value coefficient is 0.5 and the entropy coefficient is zero. Adam uses
epsilon 1e-5 and global gradient norm clipping at 0.5. The learning rate is
1e-4 except for Walker (3e-5), RepeatFirst (1e-3) and HigherLower (1e-5).
Use `--learning-rate` to override the task default.

The host steps the simulator and accumulates running moments and episode
returns in double precision. JAX compiles the policy and optimizer updates
in single precision. The original training system compiled the whole
rollout. Runtime, random trajectories and floating-point results can
differ across backends.
