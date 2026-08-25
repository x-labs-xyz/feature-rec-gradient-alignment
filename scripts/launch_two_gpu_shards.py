#!/usr/bin/env python
"""Launch exactly two independent shards on physical CUDA devices 0 and 1.

The command following ``--`` is treated as a template.  The placeholders
``{gpu}``, ``{shard_start}``, ``{shard_stop}``, and ``{shard_output}`` are
expanded separately for each child.  Each child sees exactly one CUDA device.
If either child fails, its peer is terminated and this launcher exits nonzero.

Example
-------
python scripts/launch_two_gpu_shards.py --total 26 --split 13 \
  --output-root outputs/qwen3_14b/angular_shards -- \
  python scripts/run_angular.py --model qwen3_14b \
  --persona-start {shard_start} --persona-stop {shard_stop} \
  --output-dir {shard_output}
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, required=True)
    parser.add_argument("--split", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command template after --.",
    )
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command template is required after --")
    if not 0 < args.split < args.total:
        parser.error("--split must lie strictly between zero and --total")
    return args, command


def expand_command(
    template: list[str], *, gpu: int, start: int, stop: int, output: Path
) -> list[str]:
    values = {
        "gpu": str(gpu),
        "shard_start": str(start),
        "shard_stop": str(stop),
        "shard_output": str(output),
    }
    return [part.format(**values) for part in template]


def main() -> None:
    args, template = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    intervals = ((0, 0, args.split), (1, args.split, args.total))
    children: list[tuple[subprocess.Popen[str], object, Path]] = []
    try:
        for gpu, start, stop in intervals:
            output = args.output_root / f"gpu{gpu}"
            output.mkdir(parents=True, exist_ok=True)
            log_path = args.output_root / f"gpu{gpu}.log"
            log_handle = log_path.open("a", encoding="utf-8")
            command = expand_command(
                template, gpu=gpu, start=start, stop=stop, output=output
            )
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            environment["PYTHONUNBUFFERED"] = "1"
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            children.append((process, log_handle, log_path))

        while True:
            statuses = [process.poll() for process, _, _ in children]
            failures = [status for status in statuses if status not in (None, 0)]
            if failures:
                for process, _, _ in children:
                    if process.poll() is None:
                        process.terminate()
                for process, _, _ in children:
                    process.wait()
                raise SystemExit(int(failures[0]))
            if all(status == 0 for status in statuses):
                break
            time.sleep(1)
    except KeyboardInterrupt:
        for process, _, _ in children:
            if process.poll() is None:
                process.terminate()
        raise
    finally:
        for _, handle, _ in children:
            handle.close()

    for _, _, log_path in children:
        print(log_path)


if __name__ == "__main__":
    main()
