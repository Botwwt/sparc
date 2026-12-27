"""POPGym scoring, episode boundaries and control observations."""

import numpy as np
import pytest

pytest.importorskip("gymnasium")
jax = pytest.importorskip("jax")

from experiments.ppo.envs import CONTROL_TASKS, make_env


@pytest.mark.parametrize(
    "task, length",
    [
        ("autoencode", 103),
        ("countrecall", 51),
        ("higherlower", 51),
        ("repeatfirst", 51),
        ("repeatprevious", 52),
        ("pendulum", 200),
    ],
)
def test_easy_protocol(task, length):
    env = make_env(task)
    obs, _ = env.reset(seed=42)
    assert obs[-1] == 1 and not obs[env.raw_size : -1].any()
    seen = []
    for t in range(length):
        if task == "repeatfirst":
            action = int(env.cards[0])
        elif task == "repeatprevious":
            action = 0 if t < 4 else int(seen[t - 4])
            seen.append(obs[:4].argmax())
        elif task == "countrecall":
            seen.append(obs[:2].argmax())
            action = seen.count(obs[2:4].argmax())
        elif task == "autoencode":
            if t < 52:
                seen.append(obs[2:6].argmax())
            action = 0 if t < 51 else int(seen[102 - t])
        elif task == "higherlower":
            action = int(env.cards[t] > env.cards[t + 1])
        else:
            action = np.array([3.0], np.float32)
        obs, reward, done, truncated, _ = env.step(action)
        assert env.observation_space.contains(obs)
        assert obs[-1] == 0 and np.isfinite(reward)
        assert done == (t == length - 1) and not truncated
        if task == "pendulum":
            assert obs[-2] == 3.0
        else:
            assert obs[env.raw_size + action] == 1
            if task == "higherlower":
                assert reward >= 0
            elif (task == "autoencode" and t < 51) or (
                task == "repeatprevious" and t < 4
            ):
                assert reward == 0
            else:
                assert reward > 0
    assert env.reset()[0][-1] == 1


@pytest.mark.parametrize("task", ["pendulum", "repeatprevious", "countrecall"])
def test_resume_next_observation(task):
    first = make_env(task)
    first.reset(seed=1)
    action = np.array([0.3], np.float32) if task == "pendulum" else 1
    first.step(action)
    second = make_env(task)
    second.set_state(first.get_state())
    for env in (first, second):
        env.set_step_key(jax.random.PRNGKey(72))
    actual, expected = first.step(action), second.step(action)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]


@pytest.mark.parametrize("task, positions", list(zip(CONTROL_TASKS, (13, 8, 5, 9))))
def test_position_env(task, positions):
    pytest.importorskip("brax")
    env = make_env(task)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (positions,)
    action = np.zeros(env.action_space.shape, np.float32)
    env.step(action)
    restored = make_env(task)
    restored.set_state(env.get_state())
    first, second = env.step(action), restored.step(action)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[1:] == second[1:]
