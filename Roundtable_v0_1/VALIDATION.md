# Validation — Roundtable 0.1

Validated on November 30, 2026, using Python 3.12.14 and GCC 14.2.0 on Linux x86-64.

## Results

- 18 automated tests passed with `python -m unittest discover -s tests -v`.
- The hello, native numerical, and NumPy XOR training examples executed successfully.
- NumPy network output: approximately `[0.00128, 0.99882, 0.99884, 0.00120]`;
  predictions `[0, 1, 1, 0]` matched every training label.
- Every included `.rt` example passed syntax/binding/native-subset checking.
- A clean installation using pip without dependencies or build isolation succeeded.
- The installed `python -m roundtable` command executed the hello example from
  outside the source directory.
- Tests cover parsing, operator precedence, parenthesized comparisons, control
  flow, one-time pipeline input evaluation, imports, immutable bindings, scalar
  runtime contracts, diagnostics, emitted Python execution, CLI behavior,
  numerical equivalence of native/Python loops, zero iterations, nested native
  loops, rejected unsupported native constructs, and native division by zero.

PyTorch execution and GPU acceleration were **not tested**. The PyTorch example
was syntax/binding-checked. Windows and macOS were not available for execution.

## Measured CPU benchmark

Algorithm: one million iterations of `state = 3.99 * state * (1.0 - state)`.
Seven repetitions per backend, alternating which backend runs first. The Python
baseline uses ordinary untyped loop locals to avoid adding per-iteration runtime
contract overhead. Both functions have typed call boundaries.

| Measurement | Result |
| --- | ---: |
| Python-loop median | 31.224 ms |
| Native-loop median, after compilation | 2.977 ms |
| Warm speedup for this loop | 10.49× |
| Initial frontend + native compilation | 50.557 ms |
| Python result | 0.14474870327521505 |
| Native result | 0.14474870327521505 |

Native compilation cost is excluded from warm execution timings and shown
separately. Small or one-off calls can be slower once compilation and foreign-call
overhead are included. This benchmark is not a claim about neural-network
training, inference, GPU execution, or AGI. It does not compare against optimized
NumPy/PyTorch kernels or existing compiled languages. Timings on this shared
machine varied between repetitions; raw samples are in `benchmarks/results.json`.

To reproduce on your machine:

```sh
python benchmarks/run_benchmark.py --output benchmarks/my_results.json
```
