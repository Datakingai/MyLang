"""Tokenizer and Pratt parser. Python AST is the shared intermediate form."""
from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass


class LanguageError(Exception):
    def __init__(self, message, filename="<input>", line=1, column=1):
        self.message, self.filename, self.line, self.column = message, filename, line, column
        super().__init__(f"{filename}:{line}:{column}: {message}")


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    line: int
    column: int


PATTERN = re.compile(
    r"(?P<SPACE>[ \t\r]+)|(?P<COMMENT>\#[^\n]*)|(?P<NL>\n)|"
    r"(?P<NUMBER>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)|"
    r"(?P<STRING>\"(?:[^\"\\\n]|\\.)*\"|'(?:[^'\\\n]|\\.)*')|"
    r"(?P<NAME>[A-Za-z_][A-Za-z_0-9]*)|"
    r"(?P<OP>\|>|->|==|!=|<=|>=|\+=|-=|\*=|/=|\*\*|//|[{}()\[\],:;.@+*/%<>=!\-])"
)


def tokenize(source, filename):
    tokens = []
    pos, line, column, depth = 0, 1, 1, 0
    while pos < len(source):
        match = PATTERN.match(source, pos)
        if not match:
            raise LanguageError(f"unexpected character {source[pos]!r}", filename, line, column)
        kind, text = match.lastgroup, match.group()
        if kind == "NL":
            if depth == 0:
                tokens.append(Token("NL", "\n", line, column))
            line, column = line + 1, 1
        else:
            if kind not in ("SPACE", "COMMENT"):
                tokens.append(Token(kind, text, line, column))
                if text in ("(", "["):
                    depth += 1
                elif text in (")", "]"):
                    depth -= 1
                    if depth < 0:
                        raise LanguageError("unmatched closing delimiter", filename, line, column)
            column += len(text)
        pos = match.end()
    tokens.append(Token("EOF", "<end>", line, column))
    return tokens


TYPES = {"i64", "f64", "bool", "str", "any", "tensor", "void"}
BINOPS = {
    "|>": (1, None), "or": (2, ast.Or), "and": (3, ast.And),
    "==": (4, ast.Eq), "!=": (4, ast.NotEq), "<": (4, ast.Lt),
    "<=": (4, ast.LtE), ">": (4, ast.Gt), ">=": (4, ast.GtE),
    "in": (4, ast.In), "+": (5, ast.Add), "-": (5, ast.Sub),
    "*": (6, ast.Mult), "/": (6, ast.Div), "//": (6, ast.FloorDiv),
    "%": (6, ast.Mod), "@": (6, ast.MatMult), "**": (8, ast.Pow),
}
RESERVED = set(keyword.kwlist) | {
    "fn", "let", "mut", "use", "true", "false", "null", "native",
}


def located(node, token):
    node.lineno = node.end_lineno = token.line
    node.col_offset = token.column - 1
    node.end_col_offset = token.column - 1 + len(token.text)
    return node


class Parser:
    def __init__(self, source, filename="<input>"):
        self.filename = filename
        self.tokens, self.index = tokenize(source, filename), 0
        self.function_depth = self.loop_depth = 0

    @property
    def token(self):
        return self.tokens[self.index]

    def pop(self):
        token = self.token
        self.index += 1
        return token

    def match(self, text):
        if self.token.text == text:
            return self.pop()
        return None

    def expect(self, text):
        if self.token.text != text:
            self.error(f"expected {text!r}, got {self.token.text!r}")
        return self.pop()

    def error(self, message, token=None):
        token = token or self.token
        raise LanguageError(message, self.filename, token.line, token.column)

    def name(self):
        token = self.token
        if token.kind != "NAME" or token.text in RESERVED or token.text.startswith("_rt_"):
            self.error("expected an identifier (names beginning _rt_ are reserved)")
        return self.pop().text

    def type_name(self, allow_void=False):
        token = self.pop()
        if token.text not in TYPES or (token.text == "void" and not allow_void):
            self.error("expected i64, f64, bool, str, any, or tensor", token)
        return token.text

    def separators(self):
        while self.token.kind == "NL" or self.token.text == ";":
            self.pop()

    def end(self):
        if self.token.kind not in ("NL", "EOF") and self.token.text not in (";", "}"):
            self.error("expected a newline or ';' between statements")
        self.separators()

    def parse(self):
        body = []
        self.separators()
        while self.token.kind != "EOF":
            body.append(self.statement())
            self.separators()
        return ast.Module(body=body, type_ignores=[])

    def block(self):
        self.expect("{")
        self.separators()
        body = []
        while self.token.text != "}":
            if self.token.kind == "EOF":
                self.error("unclosed block: expected '}'")
            body.append(self.statement())
            self.separators()
        self.pop()
        return body or [ast.Pass()]

    def statement(self):
        start = self.token
        native = False
        if self.match("@"):
            self.expect("native")
            native = True
            self.separators()
            if self.token.text != "fn":
                self.error("@native must decorate a function")
        if self.match("fn"):
            if self.function_depth:
                self.error("nested functions are not supported in version 0.1", start)
            name = self.name()
            self.expect("(")
            params = []
            while self.token.text != ")":
                param_name = self.name()
                annotation = self.type_name() if self.match(":") else "any"
                params.append(ast.arg(arg=param_name, annotation=ast.Constant(annotation)))
                if not self.match(","):
                    break
            self.expect(")")
            returns = self.type_name(allow_void=True) if self.match("->") else "any"
            self.separators()
            self.function_depth += 1
            body = self.block()
            self.function_depth -= 1
            node = ast.FunctionDef(name=name,
                args=ast.arguments(posonlyargs=[], args=params, kwonlyargs=[], kw_defaults=[], defaults=[]),
                body=body, decorator_list=[], returns=ast.Constant(returns), type_comment=None)
            node._rt_native = native
            return located(node, start)
        if self.match("let"):
            mutable = bool(self.match("mut"))
            name = self.name()
            annotation = self.type_name() if self.match(":") else "any"
            self.expect("=")
            node = ast.AnnAssign(target=ast.Name(id=name, ctx=ast.Store()),
                                 annotation=ast.Constant(annotation), value=self.expression(), simple=1)
            node._rt_declaration, node._rt_mutable = True, mutable
            self.end()
            return located(node, start)
        if self.match("use"):
            path = [self.name()]
            while self.match("."):
                path.append(self.name())
            alias = self.name() if self.match("as") else None
            node = ast.Import(names=[ast.alias(name=".".join(path), asname=alias)])
            self.end()
            return located(node, start)
        if self.match("if"):
            return self.if_statement(start)
        if self.match("for"):
            name = self.name()
            self.expect("in")
            iterable = self.expression()
            self.separators()
            self.loop_depth += 1
            body = self.block()
            self.loop_depth -= 1
            return located(ast.For(target=ast.Name(id=name, ctx=ast.Store()), iter=iterable,
                                   body=body, orelse=[], type_comment=None), start)
        if self.match("while"):
            test = self.expression()
            self.separators()
            self.loop_depth += 1
            body = self.block()
            self.loop_depth -= 1
            return located(ast.While(test=test, body=body, orelse=[]), start)
        if self.match("return"):
            if not self.function_depth:
                self.error("return is only valid inside a function", start)
            empty = self.token.kind in ("NL", "EOF") or self.token.text in (";", "}")
            node = ast.Return(value=None if empty else self.expression())
            self.end()
            return located(node, start)
        if self.token.text in ("break", "continue"):
            word = self.pop().text
            if not self.loop_depth:
                self.error(f"{word} is only valid inside a loop", start)
            self.end()
            return located(ast.Break() if word == "break" else ast.Continue(), start)
        if self.match("assert"):
            test = self.expression()
            msg = self.expression() if self.match(",") else None
            self.end()
            return located(ast.Assert(test=test, msg=msg), start)
        expr = self.expression()
        if self.token.text in ("=", "+=", "-=", "*=", "/="):
            operator = self.pop().text
            if not isinstance(expr, (ast.Name, ast.Attribute, ast.Subscript)):
                self.error("invalid assignment target", start)
            expr.ctx = ast.Store()
            value = self.expression()
            node = (ast.Assign(targets=[expr], value=value) if operator == "=" else
                    ast.AugAssign(target=expr, op=BINOPS[operator[0]][1](), value=value))
        else:
            node = ast.Expr(value=expr)
        self.end()
        return located(node, start)

    def if_statement(self, start):
        test = self.expression()
        self.separators()
        body = self.block()
        self.separators()
        orelse = []
        if self.match("elif"):
            orelse = [self.if_statement(start)]
        elif self.match("else"):
            self.separators()
            orelse = self.block()
        return located(ast.If(test=test, body=body, orelse=orelse), start)

    def expression(self, minimum=0):
        start = self.token
        if self.token.text in ("-", "+", "not", "!"):
            operator = self.pop().text
            node = ast.UnaryOp(op={"-": ast.USub, "+": ast.UAdd,
                                    "not": ast.Not, "!": ast.Not}[operator](),
                               operand=self.expression(4 if operator in ("not", "!") else 7))
        else:
            node = self.primary()
        node = located(node, start)
        while self.token.text in BINOPS:
            operator = self.token.text
            priority, constructor = BINOPS[operator]
            if priority < minimum:
                break
            self.pop()
            right = self.expression(priority if operator == "**" else priority + 1)
            if operator == "|>":
                if isinstance(right, ast.Call):
                    node = ast.Call(func=right.func, args=[node, *right.args], keywords=right.keywords)
                elif isinstance(right, (ast.Name, ast.Attribute)):
                    node = ast.Call(func=right, args=[node], keywords=[])
                else:
                    self.error("pipeline target must be a function or function call", start)
            elif priority == 4:
                if isinstance(node, ast.Compare) and not getattr(node, "_rt_grouped", False):
                    node.ops.append(constructor())
                    node.comparators.append(right)
                else:
                    node = ast.Compare(left=node, ops=[constructor()], comparators=[right])
            elif operator in ("and", "or"):
                node = ast.BoolOp(op=constructor(), values=[node, right])
            else:
                node = ast.BinOp(left=node, op=constructor(), right=right)
            node = located(node, start)
        if minimum == 0 and self.match("if"):
            test = self.expression()
            self.expect("else")
            node = located(ast.IfExp(test=test, body=node, orelse=self.expression()), start)
        return node

    def primary(self):
        start = self.pop()
        if start.kind == "NUMBER":
            value = float(start.text) if any(c in start.text for c in ".eE") else int(start.text)
            node = ast.Constant(value=value)
        elif start.kind == "STRING":
            try:
                node = ast.Constant(value=ast.literal_eval(start.text))
            except (ValueError, SyntaxError):
                self.error("invalid string literal", start)
        elif start.text in ("true", "false", "null"):
            node = ast.Constant(value={"true": True, "false": False, "null": None}[start.text])
        elif start.text == "(":
            if self.match(")"):
                node = ast.Tuple(elts=[], ctx=ast.Load())
            else:
                node = self.expression()
                if self.match(","):
                    items = [node]
                    while self.token.text != ")":
                        items.append(self.expression())
                        if not self.match(","):
                            break
                    node = ast.Tuple(elts=items, ctx=ast.Load())
                self.expect(")")
                node._rt_grouped = True
        elif start.text == "[":
            items = []
            while self.token.text != "]":
                items.append(self.expression())
                if not self.match(","):
                    break
            self.expect("]")
            node = ast.List(elts=items, ctx=ast.Load())
        elif start.text == "{":
            keys, values = [], []
            self.separators()
            while self.token.text != "}":
                keys.append(self.expression())
                self.expect(":")
                values.append(self.expression())
                self.separators()
                if not self.match(","):
                    break
                self.separators()
            self.expect("}")
            node = ast.Dict(keys=keys, values=values)
        elif start.kind == "NAME" and start.text not in RESERVED and not start.text.startswith("_rt_"):
            node = ast.Name(id=start.text, ctx=ast.Load())
        else:
            self.error(f"expected an expression, got {start.text!r}", start)
        while True:
            if self.match("."):
                # Attributes may use Python keywords, but never compiler internals.
                name = self.pop()
                if name.kind != "NAME" or name.text.startswith("_rt_") or keyword.iskeyword(name.text):
                    self.error("expected an attribute name", name)
                node = ast.Attribute(value=node, attr=name.text, ctx=ast.Load())
            elif self.match("("):
                args, keywords = [], []
                seen_keyword = False
                while self.token.text != ")":
                    if self.token.kind == "NAME" and self.tokens[self.index + 1].text == "=":
                        key = self.name()
                        self.expect("=")
                        keywords.append(ast.keyword(arg=key, value=self.expression()))
                        seen_keyword = True
                    else:
                        if seen_keyword:
                            self.error("positional argument follows keyword argument")
                        args.append(self.expression())
                    if not self.match(","):
                        break
                self.expect(")")
                node = ast.Call(func=node, args=args, keywords=keywords)
            elif self.match("["):
                indices = []
                while True:
                    lower = None if self.token.text == ":" else self.expression()
                    if self.match(":"):
                        upper = None if self.token.text in (":", ",", "]") else self.expression()
                        step = None
                        if self.match(":"):
                            step = None if self.token.text in (",", "]") else self.expression()
                        lower = ast.Slice(lower=lower, upper=upper, step=step)
                    indices.append(lower)
                    if not self.match(",") or self.token.text == "]":
                        break
                self.expect("]")
                index = indices[0] if len(indices) == 1 else ast.Tuple(elts=indices, ctx=ast.Load())
                node = ast.Subscript(value=node, slice=index, ctx=ast.Load())
            else:
                break
        return located(node, start)
