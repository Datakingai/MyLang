"""Command line entrypoint: run, check, emit, and emit-c."""
import argparse
import linecache
from pathlib import Path
import sys
import traceback

from . import __version__
from .compiler import compile_source
from .frontend import LanguageError


def execute(source, filename="<input>", namespace=None):
    compilation = compile_source(source, filename)
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    scope = {"__name__": "__main__", "__file__": filename} if namespace is None else namespace
    exec(compile(compilation.tree, filename, "exec"), scope)
    return scope


def main(argv=None):
    parser = argparse.ArgumentParser(prog="roundtable", description="Roundtable experimental language")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("command", choices=["run", "check", "emit", "emit-c"])
    parser.add_argument("file", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--debug", action="store_true", help="show full Python tracebacks")
    args = parser.parse_args(argv)
    try:
        source = args.file.read_text(encoding="utf-8")
        filename = str(args.file.resolve())
        if args.command == "run":
            execute(source, filename)
        else:
            result = compile_source(source, filename)
            if args.command == "check":
                print(f"OK: {args.file} (syntax, binding rules, native subset; runtime types/imports not executed)")
            else:
                output = (result.python if args.command == "emit" else
                          "\n".join(f"/* {name} (independent translation unit) */\n{code}" for name, code in result.native_sources.items()))
                if args.output:
                    args.output.write_text(output, encoding="utf-8")
                else:
                    print(output, end="")
        return 0
    except LanguageError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (Exception, KeyboardInterrupt) as error:
        if args.debug:
            traceback.print_exc()
        else:
            frames = [f for f in traceback.extract_tb(error.__traceback__)
                      if f.filename == str(args.file.resolve())]
            location = f"{args.file}:{frames[-1].lineno}" if frames else str(args.file)
            print(f"{location}: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
