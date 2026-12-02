"""Same algorithm on both backends; report cold compilation separately."""
import argparse
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roundtable.cli import execute

PROGRAM = """
fn evolve_python(seed: f64, steps: i64) -> f64 {
    let mut state = seed
    for i in range(steps) {
        state = 3.99 * state * (1.0 - state)
    }
    return state
}

@native
fn evolve_native(seed: f64, steps: i64) -> f64 {
    let mut state: f64 = seed
    for i in range(steps) {
        state = 3.99 * state * (1.0 - state)
    }
    return state
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("steps and repeats must be positive")
    started = time.perf_counter()
    scope = execute(PROGRAM, "benchmark.rt")
    cold_seconds = time.perf_counter() - started
    plain, native = scope["evolve_python"], scope["evolve_native"]
    expected = plain(0.12345, args.steps)
    actual = native(0.12345, args.steps)
    if not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError((expected, actual))
    samples = {"python": [], "native": []}
    # Alternate execution order so one backend does not always run first.
    for repeat in range(args.repeats):
        order = [("python", plain), ("native", native)]
        for name, function in (order if repeat % 2 == 0 else reversed(order)):
            start = time.perf_counter()
            function(0.12345, args.steps)
            samples[name].append(time.perf_counter() - start)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    compiler = shutil.which("cc")
    compiler_version = subprocess.run([compiler, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    result = {
        "algorithm": "scalar logistic recurrence: state = 3.99 * state * (1.0 - state)",
        "steps": args.steps, "repeats": args.repeats,
        "python_version": sys.version, "platform": platform.platform(),
        "compiler": compiler_version,
        "cold_frontend_and_native_build_seconds": cold_seconds,
        "samples_seconds": samples, "median_seconds": medians,
        "warm_speedup": medians["python"] / medians["native"],
        "python_result": expected, "native_result": actual,
        "scope": "One scalar CPU loop, not neural-network or AGI performance. Warm timings exclude native compilation. Python loop locals are untyped to avoid per-iteration contract overhead.",
    }
    text = json.dumps(result, indent=2) + "\n"
    print(text, end="")
    if args.output:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
