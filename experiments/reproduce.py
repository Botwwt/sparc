"""Run all seeds for one SPARC task and aggregate like-for-like metrics."""

import argparse
import json
import math
from contextlib import closing
from pathlib import Path
from statistics import mean, stdev


def summarize(rows, seeds):
    """Require exactly one finite observation per requested seed and metric."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be distinct")
    if [row["seed"] for row in rows] != list(seeds):
        raise ValueError("Run order or membership does not match the seed list")
    metrics = rows[0]["metrics"].keys()
    if any(row["metrics"].keys() != metrics for row in rows):
        raise ValueError("Inconsistent evaluation protocols")
    summary = {}
    for key in metrics:
        values = [r["metrics"][key] for r in rows]
        if not all(value is not None and math.isfinite(value) for value in values):
            raise ValueError(f"Missing or nonfinite {key}")
        summary[key] = {"mean": mean(values)}
        if len(values) > 1:
            summary[key]["sample_std"] = stdev(values)
    return summary


def ppo(task, seed, run, data, resume):
    from flax.serialization import msgpack_restore

    from .ppo.core import protocol
    from .ppo.envs import CONTROL_TASKS, make_env
    from .ppo.eval import evaluate
    from .ppo.train import train

    config = protocol(task, seed)
    checkpoint = run / "checkpoint.msgpack"
    with closing(make_env(task)) as env:
        report = train(
            config, env, run, config.budget, resume=resume and checkpoint.exists()
        )
    scores = {
        "training_return_last_100_rollouts": report["final_100_rollout_mean_return"]
    }
    if task not in CONTROL_TASKS:
        with closing(make_env(task)) as env:
            frozen = evaluate(
                msgpack_restore(checkpoint.read_bytes()), env, episodes=64
            )
        write_json(run / "eval.json", frozen)
        scores["frozen_return_64_episodes"] = frozen["mean_return"]
    return scores


def classification(task, seed, run, data, resume):
    from .classification.runner import evaluate, train

    train(data, run, seed=seed, resume=resume and (run / "config.json").exists())
    report = evaluate(data, run)
    if report["task"] != task or report["seed"] != seed:
        raise ValueError("Unexpected classifier or seed")
    return {"test_accuracy_percent": 100 * report["test_accuracy"]}


def lra(task, seed, run, data, resume):
    import jax

    from .lra.data import TASKS
    from .lra.evaluate import evaluate
    from .lra.train import Config, train

    spec = TASKS[task]
    config = Config(
        task, spec.updates, spec.micro_batch, spec.validation_interval, seed=seed
    )
    with jax.default_matmul_precision("highest"):
        train(data, run, config, resume=resume and (run / "resume.msgpack").exists())
        report = evaluate(data, task, run)
    write_json(run / "result.json", report)
    return {"test_accuracy_percent": 100 * report["accuracy"]}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("ppo", "classification", "lra"))
    parser.add_argument("--task", help="PPO or LRA task ID")
    parser.add_argument(
        "--data", type=Path, help="prepared classification NPZ or LRA root"
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    seeds = args.seeds or ([42] if args.suite == "lra" else [42, 43, 44])
    if len(seeds) != len(set(seeds)) or not all(0 <= s < 2**32 for s in seeds):
        parser.error("Use distinct unsigned 32-bit seeds")
    task = args.task
    data = args.data
    if args.suite == "classification":
        import numpy as np

        from .classification.data import TASKS

        if data is None or task is not None:
            parser.error("Use --data only. The classification NPZ identifies its task")
        with np.load(data, allow_pickle=False) as archive:
            task = str(archive["task"].item())
        if task not in TASKS:
            parser.error("Unknown classification dataset")
        runner = classification
    else:
        if args.suite == "ppo":
            from .ppo.envs import TASKS

            if data is not None:
                parser.error("The PPO simulator does not use --data")
            runner = ppo
        else:
            from .lra.data import DEFAULT_DATA, TASKS

            data = data or DEFAULT_DATA
            runner = lra
        if task not in TASKS:
            parser.error(f"Choose --task from {', '.join(TASKS)}")

    root = args.output / args.suite / task
    rows = []
    for seed in seeds:
        run = root / str(seed)
        scores = runner(task, seed, run, data, args.resume)
        rows.append({"seed": seed, "metrics": scores})
    report = {
        "suite": args.suite,
        "task": task,
        "runs": rows,
        "summary": summarize(rows, seeds),
    }
    write_json(root / "summary.json", report)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
