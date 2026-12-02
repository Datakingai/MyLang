"""Binding checks and lowering to executable Python or a narrow numeric C subset."""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

from .frontend import LanguageError, Parser


def fail(message, node, filename):
    raise LanguageError(message, filename, getattr(node, "lineno", 1),
                        getattr(node, "col_offset", 0) + 1)


@dataclass
class Binding:
    mutable: bool
    kind: str


class Bindings(ast.NodeVisitor):
    def __init__(self, filename):
        self.filename = filename
        self.scope = {}

    def declare(self, name, mutable, kind, node):
        if name in self.scope:
            fail(f"{name!r} is already declared in this function/module", node, self.filename)
        self.scope[name] = Binding(mutable, kind)

    def visit_FunctionDef(self, node):
        self.declare(node.name, False, "any", node)
        outer, self.scope = self.scope, {}
        for arg in node.args.args:
            self.declare(arg.arg, False, arg.annotation.value, node)
        for stmt in node.body:
            self.visit(stmt)
        node._rt_bindings = self.scope.copy()
        self.scope = outer

    def visit_Import(self, node):
        for alias in node.names:
            self.declare(alias.asname or alias.name.split(".")[0], False, "any", node)

    def visit_AnnAssign(self, node):
        self.visit(node.value)
        self.declare(node.target.id, node._rt_mutable, node.annotation.value, node)

    def check_assignment(self, target, node):
        if isinstance(target, ast.Name):
            binding = self.scope.get(target.id)
            if binding is None:
                fail(f"declare {target.id!r} using 'let mut' before assigning it", node, self.filename)
            if not binding.mutable:
                fail(f"cannot reassign {target.id!r}; declare it with 'let mut'", node, self.filename)
            node._rt_kind = binding.kind

    def visit_Assign(self, node):
        self.check_assignment(node.targets[0], node)
        self.visit(node.value)

    def visit_AugAssign(self, node):
        self.check_assignment(node.target, node)
        self.visit(node.value)

    def visit_For(self, node):
        self.visit(node.iter)
        self.declare(node.target.id, False, "any", node)
        for stmt in node.body:
            self.visit(stmt)


class NativeEmitter:
    """No pointers, arbitrary calls, integer arithmetic, or unchecked C snippets."""
    def __init__(self, node, filename):
        self.node, self.filename = node, filename
        self.types = {a.arg: a.annotation.value for a in node.args.args}
        self.locals = {}
        self.counter = 0
        self.names = {name: f"rt_v_{i}" for i, name in enumerate(self.types)}
        self.return_type = node.returns.value
        if self.return_type != "f64" or any(t not in ("f64", "i64") for t in self.types.values()):
            self.error("@native requires f64/i64 parameters and an f64 return type", node)
        if any(name in ("range", "float") for name in self.types):
            self.error("native functions cannot shadow range or float", node)

    def error(self, message, node):
        fail(message, node, self.filename)

    def cname(self, name):
        if name not in self.names:
            self.names[name] = f"rt_v_{len(self.names)}"
        return self.names[name]

    def expr(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if type(node.value) is int and not -(2**63) <= node.value < 2**63:
                self.error("integer literal outside i64 range", node)
            if type(node.value) is float:
                import math
                if not math.isfinite(node.value):
                    self.error("native literals must be finite", node)
            # Decimal floating constants avoid C's integer-literal edge cases.
            return (repr(float(node.value)), "f64") if type(node.value) is float else (str(node.value) + "LL", "i64")
        if isinstance(node, ast.Name):
            if node.id not in self.types:
                self.error(f"native name {node.id!r} must be a parameter or initialized local", node)
            return self.cname(node.id), self.types[node.id]
        if isinstance(node, ast.UnaryOp):
            value, kind = self.expr(node.operand)
            if isinstance(node.op, ast.Not):
                return f"(!({value}))", "bool"
            if kind != "f64":
                self.error("native arithmetic requires f64 operands; use float(i) for an index", node)
            return f"({'-' if isinstance(node.op, ast.USub) else '+'}({value}))", "f64"
        if isinstance(node, ast.BinOp):
            left, lt = self.expr(node.left)
            right, rt = self.expr(node.right)
            operators = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            operator = operators.get(type(node.op))
            if not operator or lt != "f64" or rt != "f64":
                self.error("native arithmetic supports f64 +, -, *, / only; use floating literals", node)
            if operator == "/":
                return f"rt_div(({left}), ({right}))", "f64"
            return f"(({left}) {operator} ({right}))", "f64"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
            if len(node.args) != 1 or node.keywords:
                self.error("native float() requires one argument", node)
            value, _ = self.expr(node.args[0])
            return f"((double)({value}))", "f64"
        if isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            values = [self.expr(x) for x in operands]
            operators = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
            parts = []
            for i, op in enumerate(node.ops):
                if type(op) not in operators or values[i][1] != values[i + 1][1]:
                    self.error("native comparisons require matching scalar types", node)
                parts.append(f"(({values[i][0]}) {operators[type(op)]} ({values[i+1][0]}))")
            return "(" + " && ".join(parts) + ")", "bool"
        if isinstance(node, ast.BoolOp):
            values = [self.expr(x) for x in node.values]
            if any(kind != "bool" for _, kind in values):
                self.error("native and/or require comparisons or booleans", node)
            return "(" + (" && " if isinstance(node.op, ast.And) else " || ").join(v for v, _ in values) + ")", "bool"
        self.error(f"unsupported native expression: {type(node).__name__}", node)

    def statements(self, body, indent=1):
        lines = []
        pad = "    " * indent
        for node in body:
            if isinstance(node, ast.AnnAssign):
                name, kind = node.target.id, node.annotation.value
                if name in ("range", "float"):
                    self.error("native functions cannot shadow range or float", node)
                value, value_kind = self.expr(node.value)
                if kind != "f64" or value_kind != "f64":
                    self.error("native locals must be explicitly typed f64 with f64 initializers", node)
                self.types[name] = self.locals[name] = "f64"
                lines.append(f"{pad}{self.cname(name)} = {value};")
            elif isinstance(node, (ast.Assign, ast.AugAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                if not isinstance(target, ast.Name) or self.types.get(target.id) != "f64":
                    self.error("native assignment requires a local f64 binding", node)
                expr = node.value
                if isinstance(node, ast.AugAssign):
                    expr = ast.copy_location(ast.BinOp(left=ast.Name(id=target.id, ctx=ast.Load()), op=node.op, right=expr), node)
                value, kind = self.expr(expr)
                if kind != "f64":
                    self.error("native assignment requires an f64 expression", node)
                lines.append(f"{pad}{self.cname(target.id)} = {value};")
            elif isinstance(node, ast.Return):
                value, kind = self.expr(node.value)
                if kind != "f64":
                    self.error("native return must be f64", node)
                lines.append(f"{pad}return {value};")
            elif isinstance(node, ast.For):
                call = node.iter
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                        and call.func.id == "range" and len(call.args) == 1 and not call.keywords):
                    self.error("native loops support only 'for i in range(i64_value)'", node)
                stop, kind = self.expr(call.args[0])
                if kind != "i64":
                    self.error("native range bound must be i64", node)
                name = node.target.id
                if name in ("range", "float"):
                    self.error("native functions cannot shadow range or float", node)
                before = self.types.copy()
                self.types[name] = "i64"
                bound = f"rt_limit_{self.counter}"
                self.counter += 1
                lines += [f"{pad}int64_t {bound} = {stop};",
                          f"{pad}for (int64_t {self.cname(name)} = 0; {self.cname(name)} < {bound}; ++{self.cname(name)}) {{"]
                lines += self.statements(node.body, indent + 1)
                lines.append(pad + "}")
                # A zero-trip loop initializes neither its index nor its locals.
                self.types = before
            elif isinstance(node, ast.If):
                condition, _ = self.expr(node.test)
                before = self.types.copy()
                lines.append(f"{pad}if ({condition}) {{")
                lines += self.statements(node.body, indent + 1)
                self.types = before.copy()
                if node.orelse:
                    lines.append(pad + "} else {")
                    lines += self.statements(node.orelse, indent + 1)
                self.types = before
                lines.append(pad + "}")
            elif isinstance(node, ast.Pass):
                lines.append(pad + ";")
            else:
                self.error(f"unsupported native statement: {type(node).__name__}", node)
        return lines

    @staticmethod
    def always_returns(body):
        for node in body:
            if isinstance(node, ast.Return):
                return True
            if isinstance(node, ast.If) and node.orelse:
                if NativeEmitter.always_returns(node.body) and NativeEmitter.always_returns(node.orelse):
                    return True
        return False

    def emit(self):
        if not self.always_returns(self.node.body):
            self.error("native function must return f64 on every path", self.node)
        body = self.statements(self.node.body)
        args = ", ".join(f"{'double' if a.annotation.value == 'f64' else 'int64_t'} {self.cname(a.arg)}" for a in self.node.args.args) or "void"
        declarations = [f"    double {self.cname(name)};" for name in self.locals]
        # No fast-math: preserve strict ordering and avoid contraction of a*b+c.
        header = ("#include <stdint.h>\n#include <errno.h>\n\n"
                  "static double rt_div(double x, double y) {\n"
                  "    if (y == 0.0) { errno = EDOM; return 0.0; }\n"
                  "    return x / y;\n}\n\n")
        return header + "double rt_entry(" + args + ") {\n" + "\n".join(declarations + body) + "\n}\n"


class LowerPython(ast.NodeTransformer):
    def __init__(self, filename):
        self.filename = filename
        self.native_sources = {}

    @staticmethod
    def checked(value, kind, label):
        if kind == "any":
            return value
        return ast.Call(func=ast.Name(id="_rt_check", ctx=ast.Load()),
                        args=[value, ast.Constant(kind), ast.Constant(label)], keywords=[])

    def visit_FunctionDef(self, node):
        if node._rt_native:
            c_source = NativeEmitter(node, self.filename).emit()
            self.native_sources[node.name] = c_source
            node.decorator_list = [ast.Call(func=ast.Name(id="_rt_native", ctx=ast.Load()),
                                           args=[ast.Constant(c_source)], keywords=[])]
        else:
            node.decorator_list = [ast.Name(id="_rt_typed", ctx=ast.Load())]
        return self.generic_visit(node)

    def visit_AnnAssign(self, node):
        value = self.checked(node.value, node.annotation.value, node.target.id)
        return ast.copy_location(ast.Assign(targets=[node.target], value=value), node)

    def visit_Assign(self, node):
        node.value = self.checked(node.value, getattr(node, "_rt_kind", "any"), ast.unparse(node.targets[0]))
        return node

    def visit_AugAssign(self, node):
        kind = getattr(node, "_rt_kind", "any")
        if kind == "any" or not isinstance(node.target, ast.Name):
            return node
        read = ast.Name(id=node.target.id, ctx=ast.Load())
        value = self.checked(ast.BinOp(left=read, op=node.op, right=node.value), kind, node.target.id)
        return ast.copy_location(ast.Assign(targets=[node.target], value=value), node)


@dataclass
class Compilation:
    tree: ast.Module
    python: str
    native_sources: dict[str, str]


def compile_source(source, filename="<input>"):
    tree = Parser(source, filename).parse()
    Bindings(filename).visit(tree)
    lowerer = LowerPython(filename)
    lowered = lowerer.visit(copy.deepcopy(tree))
    imports = ast.parse("from roundtable.runtime import check as _rt_check, typed as _rt_typed, native as _rt_native").body
    lowered.body = imports + lowered.body
    ast.fix_missing_locations(lowered)
    try:
        compile(lowered, filename, "exec")
    except (SyntaxError, ValueError) as error:
        raise LanguageError(str(error), filename, getattr(error, "lineno", 1) or 1) from error
    return Compilation(lowered, ast.unparse(lowered) + "\n", lowerer.native_sources)
