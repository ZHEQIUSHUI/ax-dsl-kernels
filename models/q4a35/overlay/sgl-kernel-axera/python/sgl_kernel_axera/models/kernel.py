"""Declare model-specific runtime bank names before registering a DSL kernel."""

import ast
import hashlib
import inspect
import linecache
import os
import textwrap

import axnn.dsl as ax


def create_kernel(function, arguments, **options):
    """Expand a model helper's weight bank into explicit keyword-only Tensor IO.

    Weights and state become registered defaults, retaining ordinary runtime
    Tensor IO. Launches can override them without a variadic keyword parameter.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    definition = tree.body[0]
    bank = definition.args.kwarg.arg
    names = sorted(set(arguments) - set(inspect.signature(function).parameters))
    definition.args.kwarg = None
    definition.args.kwonlyargs.extend(ast.arg(arg=name) for name in names)
    definition.args.kw_defaults.extend(None for _ in names)
    values = ast.Dict(
        keys=[ast.Constant(name) for name in names],
        values=[ast.Name(id=name, ctx=ast.Load()) for name in names],
    )
    assignment = ast.Assign(targets=[ast.Name(id=bank, ctx=ast.Store())], value=values)
    index = int(
        isinstance(definition.body[0], ast.Expr)
        and isinstance(definition.body[0].value, ast.Constant)
        and isinstance(definition.body[0].value.value, str)
    )
    definition.body.insert(index, assignment)
    definition.decorator_list = []
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    filename = f"<{function.__module__}.{function.__name__}.{digest}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    namespace = dict(function.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    registered = namespace[function.__name__]
    registered.__kwdefaults__ = {
        name: (arguments[name] if hasattr(arguments, "__getitem__") else None)
        for name in names
    }
    options.setdefault("run_mode", ax.RunMode(os.getenv("RUN_MODE", "CRUN")))
    if os.getenv("Q38_DUMP_DSL_PERF") == "1":
        # Opt-in authoritative CRUN bundle.  Production builds leave this unset,
        # so their cache and compilation behavior are unchanged.
        options.setdefault("enable_cache", False)
        options.setdefault("dump_dsl_perf", True)
        options.setdefault("dump_path", os.getenv("DSL_DUMP_PATH"))
    elif os.getenv("Q38_DISABLE_BUILD_CACHE") == "1":
        # The builder cache key hashes the Python AST but not every module-level
        # constant (for example a row-tile tunable).  Production builds set this
        # so a changed constant can never reuse a stale axmodel.
        options.setdefault("enable_cache", False)
    return ax.builder(**options)(registered)
