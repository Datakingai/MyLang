"""Runtime scalar contracts and an optional C compiler bridge."""
from __future__ import annotations

import ctypes
import errno
import functools
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading


def check(value, kind, label="value"):
    if kind == "any":
        return value
    valid = False
    if kind == "f64":
        valid = type(value) in (int, float)
        if valid:
            value = float(value)
    elif kind == "i64":
        valid = type(value) is int and -(2**63) <= value < 2**63
    elif kind == "bool":
        valid = type(value) is bool
    elif kind == "str":
        valid = isinstance(value, str)
    elif kind == "void":
        valid = value is None
    elif kind == "tensor":
        valid = hasattr(value, "shape") and hasattr(value, "dtype")
    if not valid:
        raise TypeError(f"{label}: expected {kind}, got {type(value).__name__}")
    return value


def typed(function):
    signature = inspect.signature(function)
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        for name, value in bound.arguments.items():
            bound.arguments[name] = check(value, signature.parameters[name].annotation, name)
        result = function(*bound.args, **bound.kwargs)
        return check(result, signature.return_annotation, f"{function.__name__} return")
    return wrapped


_temporary = None
_cache = {}
_lock = threading.Lock()


def native(c_source):
    def decorate(function):
        global _temporary
        if os.name != "posix":
            raise RuntimeError("@native 0.1 requires Linux/macOS with a C compiler; use WSL on Windows")
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if not compiler:
            raise RuntimeError("@native requires a C compiler ('cc'). Install GCC/Clang or set CC to its executable path.")
        key = hashlib.sha256((compiler + c_source).encode()).hexdigest()
        with _lock:
            if key not in _cache:
                if _temporary is None:
                    _temporary = tempfile.TemporaryDirectory(prefix="roundtable-native-")
                folder = Path(_temporary.name)
                source = folder / (key + ".c")
                shared = folder / (key + (".dylib" if sys.platform == "darwin" else ".so"))
                source.write_text(c_source, encoding="utf-8")
                command = [compiler, "-std=c11", "-O3", "-ffp-contract=off", "-fPIC",
                           "-dynamiclib" if sys.platform == "darwin" else "-shared",
                           str(source), "-o", str(shared)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=60)
                if result.returncode:
                    raise RuntimeError("native compilation failed:\n" + result.stderr)
                library = ctypes.CDLL(str(shared), use_errno=True)
                _cache[key] = library
            library = _cache[key]
        signature = inspect.signature(function)
        entry = library.rt_entry
        entry.argtypes = [ctypes.c_double if p.annotation == "f64" else ctypes.c_int64
                          for p in signature.parameters.values()]
        entry.restype = ctypes.c_double
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            values = [check(bound.arguments[name], param.annotation, name)
                      for name, param in signature.parameters.items()]
            ctypes.set_errno(0)
            result = entry(*values)
            if ctypes.get_errno() == errno.EDOM:
                raise ZeroDivisionError("native floating-point division by zero")
            return result
        wrapped.__native_source__ = c_source
        wrapped.__native_library__ = library
        return wrapped
    return decorate
