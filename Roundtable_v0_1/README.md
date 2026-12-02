# Roundtable 0.1

A working experimental programming language made for Jdawg: readable application
code, data pipelines, Python-library interoperability, and native scalar numerical
functions in one small toolchain.

This is a prototype you can run, inspect, and extend. It does not implement AGI.
Its goal is to make AI development convenient and accelerate selected CPU loops.
Combining language features does not, by itself, improve model intelligence or
make every workload faster.

## Start here

Extract the ZIP, open a terminal in this folder, and use Python 3.10 or newer:

```sh
python run.py run examples/hello.rt
```

On systems where Python is named `python3`, substitute that. The basic language
uses only Python's standard library; there is nothing else to install.

For the real neural-network example:

```sh
python -m pip install numpy
python run.py run examples/train_numpy.rt
```

It trains a small network to solve XOR using matrix multiplication and manual
backpropagation. Expected labels: `[0 1 1 0]`. This is a deliberately small learning
demonstration, not a general-purpose intelligent agent.

For native CPU compilation on Linux or macOS, install GCC or Clang so `cc` is
available, then run:

```sh
python run.py run examples/native.rt
```

On Windows, basic and NumPy programs use ordinary Python. Version 0.1's native
backend requires WSL or another Linux environment. macOS support is implemented
but was not tested in this delivery. `CC` may name an alternate compiler
executable; shell flags in `CC` are not supported.

Optional installation provides the `roundtable` command:

```sh
python -m pip install .
roundtable run examples/hello.rt
```

The language name is a project name; no public package or domain has been reserved.

## What it combines

| Inspiration | Implemented in 0.1 | Practical purpose |
| --- | --- | --- |
| Python | Straightforward expressions and direct Python imports | Reuse existing numerical and AI libraries |
| Rust / JavaScript `const` | Immutable `let`; explicit `let mut` | Catch accidental rebinding before execution |
| C | A restricted `@native` numerical subset compiled by GCC/Clang | Remove Python interpreter overhead from long scalar loops |
| Functional languages | `value |> function(args)` pipelines | Express successive transformations clearly |
| Scientific languages | `@` matrix multiplication and array-library operations | Keep matrix work in numerical libraries |

These are selected features, not source compatibility with those languages.
Rust ownership, borrowing, and its memory-safety guarantees are not implemented.

## A taste of the language

```text
fn double(value: f64) -> f64 {
    return value * 2.0
}

let answer = 21.0 |> double
print(answer)

let mut count: i64 = 0
for i in range(5) {
    count += i
}
```

Statements end at a newline or semicolon. Blocks use braces. Comments start with
`#`. Functions use `fn`, conditionals use `if` / `elif` / `else`, loops use `for`
or `while`. `true`, `false`, and `null` represent the corresponding Python values.
Strings use single or double quotes and ordinary escape sequences.

Bindings are immutable by default:

```text
let fixed = 10
fixed = 20         # compile error

let mut changeable = 10
changeable = 20    # allowed
```

Immutability applies to the binding. Lists, tensors, dictionaries, models, and
other objects can still be changed through methods or indexing. Parameters and
loop variables cannot be rebound. Declarations must have unique names within
each module or function; ordinary blocks do not introduce separate scopes.
Global/nonlocal rebinding is not supported. Untyped values are dynamic.

Optional annotations are `i64`, `f64`, `bool`, `str`, `tensor`, and `any`;
`void` is also valid for function returns. Annotations add runtime checks at
function boundaries and explicitly typed assignments. `f64` accepts Python
integers/floats and converts them to float; `i64` rejects booleans and values
outside the signed 64-bit range. `tensor` checks for `shape` and `dtype`
attributes, not shapes, ranks, devices, or element types.

This is not a full static type system. Reading an undefined name or a local
that was never initialized is a runtime error in ordinary code. `check` does
not import libraries or run code; it checks syntax, binding rules, and whether
native functions belong to the supported subset.

## Python and AI interoperability

```text
use numpy as np

let x = np.array([[1.0, 2.0]])
let weights = np.array([[0.5], [0.25]])
let prediction = x @ weights
print(prediction)
```

Use any importable Python module with `use package as alias` or
`use package.submodule`. Calls support positional and named arguments.
Lists, tuples, dictionaries, attributes, indexing, and slices are supported.
Pipelines insert their input as the first positional argument:
`x |> transform(2)` means `transform(x, 2)`.

`examples/train_torch.rt` demonstrates ordinary PyTorch imports, automatic
differentiation, and an explicit CPU/CUDA device choice. Install the PyTorch
build appropriate to your hardware from the official installation page below.
That example was syntax-checked only: PyTorch and a GPU were unavailable in the
build environment. GPU support is provided by an installed library and supported
hardware; Roundtable does not implement its own GPU compiler.

NumPy matrix work uses NumPy's backend. A different syntax does not automatically
accelerate those same library calls.

## Native numerical functions

```text
@native
fn evolve(seed: f64, steps: i64) -> f64 {
    let mut state: f64 = seed
    for i in range(steps) {
        state = 3.99 * state * (1.0 - state)
    }
    return state
}
```

The compiler emits C, invokes the local C compiler at `-O3`, loads a shared
library with `ctypes`, and checks scalar arguments before calling machine code.
Compilation happens when the function definition is executed. Compiled functions
are reused within the process; the private temporary build directory is removed
on normal exit. No persistent cross-process compilation cache is implemented.
Floating-point contraction and fast-math are disabled.

The deliberately narrow subset supports:

- Parameters typed `f64` or `i64`; return type `f64`.
- Local bindings explicitly typed `f64`, initialized with `f64` expressions.
- Floating-point `+`, `-`, `*`, `/`, unary signs, comparisons, and boolean logic
  on comparisons. Use `1.0`, rather than `1`, in floating-point arithmetic.
- `float(i)` to convert an integer parameter or loop index to `f64`.
- `if` / `else`, nested `for i in range(n)` loops with an `i64` bound, and returns.

Integer arithmetic, arrays, pointers, arbitrary function calls, recursion, while
loops, break/continue, and native tensor kernels are not supported. Every native
path must return; locals introduced inside a branch or loop cannot be read after
it. Unsupported native code fails explicitly rather than silently falling back
to Python. Division by zero raises `ZeroDivisionError` after the native call
returns. Programs must still choose practical loop bounds.

## Commands and verification

```sh
python run.py check examples/train_numpy.rt
python run.py emit examples/hello.rt -o hello_generated.py
python run.py emit-c examples/native.rt
python -m unittest discover -s tests -v
python benchmarks/run_benchmark.py --output benchmarks/my_results.json
```

Emitted Python requires the `roundtable` package to be installed or on the Python
path. `emit-c` prints each native function as an independent C translation unit;
multiple units each use the same exported `rt_entry` symbol and should be built
separately. `--debug` shows complete Python tracebacks when running a program.

The included `VALIDATION.md` records the checks and benchmark for this delivery.
Benchmark code and raw samples are included. Timings depend on hardware and load.
The benchmark measures a single scalar CPU recurrence, not neural-network
training, model inference, or general intelligence. Cold build time is reported
separately from warm execution.

## Current scope and next work

This is an experimental transpiler with a real native numerical backend, not a
production compiler or a merge of every popular language. Programs have normal
Python process permissions; it is not a sandbox for untrusted code.

Further work would include static tensor shape checking, source maps for emitted
Python, larger native kernels, profiling of actual AI workloads, a language
server, richer modules, and automated GPU tests. C++/Rust FFI, SQL syntax, native
GPU compilation, classes, async tasks, comprehensions, exception syntax, and an
interactive REPL are not implemented. Ordinary Python libraries can supply many
of those capabilities through imports.

## Implementation references

- Python `ctypes`: https://docs.python.org/3/library/ctypes.html
- NumPy linear algebra backends: https://numpy.org/doc/stable/reference/routines.linalg.html
- PyTorch device availability: https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html
- PyTorch installation: https://pytorch.org/get-started/locally/

The frontend, binding checks, code generators, runtime, tests, examples, and
benchmark are included as editable source.
