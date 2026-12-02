import contextlib
import io
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from roundtable.cli import execute
from roundtable.compiler import compile_source
from roundtable.frontend import LanguageError


ROOT = Path(__file__).resolve().parents[1]


class LanguageTests(unittest.TestCase):
    def run_code(self, source):
        with contextlib.redirect_stdout(io.StringIO()):
            return execute(source, "test.rt")

    def test_pipelines_keyword_arguments_and_evaluate_once(self):
        scope = self.run_code('''
let calls = []
fn source() { calls.append(1); return 3 }
fn add(x: i64, y: i64) -> i64 { return x + y }
let result = source() |> add(y=4)
''')
        self.assertEqual(scope["result"], 7)
        self.assertEqual(scope["calls"], [1])

    def test_precedence_comparisons_and_grouping(self):
        scope = self.run_code('''
let a = -2 ** 2
let b = 2 ** 3 ** 2
let c = 1 < 2 < 3 and not false
let d = (1 < 2) < 2
let e = (-2) ** 2
let f = not 1 == 2
''')
        self.assertEqual([scope[x] for x in "abcdef"], [-4, 512, True, True, 4, True])

    def test_multiline_lists_dicts_slices_and_comments(self):
        scope = self.run_code('''
let values = [
  1, 2, # brace characters in comments: } ]
  3, 4,
]
let part = values[1:4:2]
let config = {
  "name": "Jdawg",
  "value": 2,
}
let string = "brace } and # and escaped \\"quote\\""
let tuple = (1, 2,)
''')
        self.assertEqual(scope["part"], [2, 4])
        self.assertEqual(scope["config"]["name"], "Jdawg")
        self.assertIn('"quote"', scope["string"])
        self.assertEqual(scope["tuple"], (1, 2))

    def test_branch_loop_and_object_mutation(self):
        scope = self.run_code('''
let mut total: i64 = 0
let values = [1, 2]
values[0] = 7
for i in range(8) {
    if i == 1 { continue }
    if i == 5 { break }
    total += i
}
while total < 10 { total += 1 }
let mut branch = ""
if total < 5 { branch = "bad" }
elif total == 10 { branch = "yes" }
else { branch = "bad" }
let device = "cpu" if true else "cuda"
''')
        self.assertEqual(scope["total"], 10)
        self.assertEqual(scope["branch"], "yes")
        self.assertEqual(scope["values"], [7, 2])
        self.assertEqual(scope["device"], "cpu")

    def test_binding_errors(self):
        for source in ["let x = 1; x = 2", "x = 2", "let x = 1; let x = 2",
                       "fn f(x, x) { return x }", "fn f(x) { x = 2 }",
                       "use math; math = 4", "let _rt_check = 1"]:
            with self.subTest(source=source), self.assertRaises(LanguageError):
                compile_source(source)

    def test_scalar_runtime_contracts(self):
        for source in ['let x: i64 = true', 'let x: bool = 1', 'let x: str = 4',
                       'let x: i64 = 9223372036854775808',
                       'fn f(x: i64) -> i64 { return x }; f("bad")',
                       'fn f() -> i64 { return "bad" }; f()',
                       'let mut x: i64 = 1; x += 1.5']:
            with self.subTest(source=source), self.assertRaises(TypeError):
                self.run_code(source)
        scope = self.run_code('fn f(x: f64) -> f64 { return x }; let y = f(2)')
        self.assertIs(type(scope["y"]), float)

    def test_void_and_any(self):
        scope = self.run_code('fn f() -> void { return }; let y = f(); let z: any = [1]')
        self.assertIsNone(scope["y"])

    def test_import_and_python_interop(self):
        scope = self.run_code('use math as m; let value = m.sqrt(81.0)')
        self.assertEqual(scope["value"], 9.0)

    def test_diagnostics(self):
        with self.assertRaises(LanguageError) as context:
            compile_source("let x = 1\nlet y = $", "broken.rt")
        self.assertEqual(context.exception.line, 2)
        self.assertIn("broken.rt:2:", str(context.exception))
        for source in ["fn f() {", "let x = [1", "return 4", "break", "continue",
                       "let x = 1 let y = 2", "@native let x = 1", "let x = )"]:
            with self.subTest(source=source), self.assertRaises(LanguageError):
                compile_source(source)

    def test_python_emission_executes(self):
        source = 'fn f(x: i64) -> i64 { return x * 2 }; let result = 4 |> f'
        emitted = compile_source(source).python
        scope = {}
        exec(compile(emitted, "generated.py", "exec"), scope)
        self.assertEqual(scope["result"], 8)

    def test_cli_and_check_does_not_execute_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "program.rt"
            source.write_text('use a_module_that_does_not_exist; print("unreachable")')
            result = subprocess.run([sys.executable, "run.py", "check", str(source)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            source.write_text('let x = 1; x = 2')
            result = subprocess.run([sys.executable, "run.py", "run", str(source)],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("cannot reassign", result.stderr)

    def test_all_examples_compile(self):
        for path in (ROOT / "examples").glob("*.rt"):
            with self.subTest(path=path):
                compile_source(path.read_text(), str(path))

    def test_numpy_training(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy not installed")
        path = ROOT / "examples" / "train_numpy.rt"
        scope = self.run_code(path.read_text())
        self.assertTrue(np.array_equal(scope["labels"], scope["y"] > 0.5))


@unittest.skipUnless(os.name == "posix" and shutil.which("cc"), "POSIX C compiler required")
class NativeTests(unittest.TestCase):
    def test_native_matches_python_and_emits_real_c(self):
        template = '''
fn evolve(seed: f64, n: i64) -> f64 {
    let mut x: f64 = seed
    for i in range(n) { x = 3.99 * x * (1.0 - x) }
    return x
}
'''
        python = execute(template)["evolve"]
        native = execute("@native\n" + template)["evolve"]
        for n in [-1, 0, 1, 100, 10000]:
            self.assertEqual(python(0.12345, n), native(0.12345, n))
        self.assertIn("double rt_entry", native.__native_source__)
        self.assertEqual(native(n=3, seed=0.2), python(0.2, 3))
        with self.assertRaises(TypeError):
            native(0.2, 2.5)
        with self.assertRaises(TypeError):
            native(0.2, 2**63)

    def test_native_if_casts_and_nested_loops(self):
        scope = execute('''
@native fn sum_indices(n: i64) -> f64 {
    let mut total: f64 = 0.0
    for i in range(n) {
        for j in range(n) { total += float(i) + float(j) }
    }
    if total > 0.0 { return total }
    else { return -1.0 }
}
''')
        self.assertEqual(scope["sum_indices"](3), 18.0)
        self.assertEqual(scope["sum_indices"](0), -1.0)

    def test_native_rejects_unsafe_or_unsupported_constructs(self):
        bodies = [
            'return n + 1',
            'return arbitrary_call()',
            'return n[0]',
            'let x: f64 = 0.0',
            'if n > 0 { let x: f64 = 1.0 }; return x',
            'for i in range(n) { let x: f64 = 1.0 }; return x',
            'let float: f64 = 1.0; return float(n)',
            'return 1.0 ** 2.0',
            'while true { }; return 1.0',
        ]
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(LanguageError):
                compile_source('@native fn f(n: i64) -> f64 { ' + body + ' }')
        with self.assertRaises(LanguageError):
            compile_source('@native fn f(range: i64) -> f64 { return 1.0 }')

    def test_native_emitted_python(self):
        result = compile_source('@native fn f(x: f64) -> f64 { return x * 2.0 }')
        scope = {}
        exec(result.python, scope)
        self.assertEqual(scope["f"](3.0), 6.0)

    def test_native_division_by_zero_matches_python(self):
        template = 'fn f(x: f64, y: f64) -> f64 { return x / y }'
        plain = execute(template)["f"]
        native = execute("@native " + template)["f"]
        self.assertEqual(plain(5.0, 2.0), native(5.0, 2.0))
        for zero in (0.0, -0.0):
            with self.subTest(zero=zero), self.assertRaises(ZeroDivisionError):
                native(1.0, zero)
        self.assertEqual(native(4.0, 2.0), 2.0)


if __name__ == "__main__":
    unittest.main()
