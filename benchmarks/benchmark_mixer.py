"""Measure the SPARC mixer on one CUDA device with inputs already resident."""

import argparse
import json
import statistics

import torch
import triton

from sparc_gpu import SPARCMixer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("forward", "forward-backward", "decode"),
        default="forward-backward",
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--trials", type=int, default=21)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        min(args.batch, args.width, args.length, args.warmup, args.trials) < 1
        or args.width % 2
    ):
        parser.error("use positive sizes, warmup and trials, and an even width")
    if not torch.cuda.is_available():
        parser.error("the mixer benchmark requires CUDA")
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("this device does not support BF16, use --dtype fp32")

    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    training = args.mode == "forward-backward"
    model = SPARCMixer(args.width).cuda().train(training)
    with torch.no_grad():
        for vector in (model.phase_direction, model.radial_direction):
            vector.normal_(std=args.width**-0.5)
    x = torch.randn(args.batch, args.length, args.width, dtype=dtype, device="cuda")
    x.requires_grad_(training)
    if training:
        grad = torch.randn_like(x)
    if args.mode == "decode":
        with torch.no_grad():
            _, cache = model(x, return_cache=True)
            model.prepare_inference()
            token = torch.randn(args.batch, args.width, dtype=dtype, device="cuda")

    def run():
        if args.mode == "decode":
            return model.step(token, cache, segment_pos=None)
        if training:
            model.zero_grad(set_to_none=True)
            x.grad = None
        output, _ = model(x)
        if training:
            output.backward(grad)
        return output, None

    with torch.set_grad_enabled(training):
        for _ in range(args.warmup):
            run()
        torch.cuda.synchronize()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.trials)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.trials)]
        for start, end in zip(starts, ends):
            start.record()
            run()
            end.record()
        torch.cuda.synchronize()
        elapsed = [a.elapsed_time(b) for a, b in zip(starts, ends)]
        output, _ = run()
        if not torch.isfinite(output).all() or (
            training and not torch.isfinite(x.grad).all()
        ):
            raise FloatingPointError("nonfinite mixer output or input gradient")

    median = statistics.median(elapsed)
    positions = args.batch * (1 if args.mode == "decode" else args.length)
    print(
        json.dumps(
            {
                **vars(args),
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "cuda": torch.version.cuda,
                "tf32": torch.backends.cuda.matmul.allow_tf32,
                "median_ms": median,
                "positions_per_second": 1000 * positions / median,
                "samples_ms": elapsed,
            }
        )
    )


if __name__ == "__main__":
    main()
