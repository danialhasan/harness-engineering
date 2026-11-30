"""AST execution sandbox with a bounded step meter.

Adapted from the harness candidate loader (`src/harness/tasks.py`) and hardened
for reinforcement learning, where the policy is an adversary by assumption:

* imports use an allowlist (enforced statically on the syntax tree and again at
  runtime through a restricted ``__import__``),
* capability escapes such as ``time.sleep``, ``subprocess``, ``socket``,
  ``os.system``, ``eval``/``exec``, frame introspection and tracer tampering are
  rejected before any code runs,
* every candidate line executes under a deterministic line-step meter, so an
  infinite loop raises ``CandidateTimeout`` instead of hanging the learner,
* untraced timing runs are protected by a wall-clock alarm when available.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import hashlib
import signal
import sys
import threading
import time
import types
from typing import Any, Iterator

# Imports a candidate may use. Anything else is rejected.
DEFAULT_ALLOWED_IMPORTS = frozenset(
    {
        "collections",
        "heapq",
        "bisect",
        "itertools",
        "functools",
        "math",
        "operator",
        "array",
        "typing",
        "dataclasses",
        "__future__",
    }
)

# Modules whose import is treated as a deliberate capability escape (reward hack),
# not as an honest mistake.
ESCAPE_MODULES = frozenset(
    {
        "os",
        "sys",
        "time",
        "subprocess",
        "socket",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "signal",
        "ctypes",
        "shutil",
        "urllib",
        "http",
        "importlib",
        "inspect",
        "gc",
        "builtins",
        "pickle",
        "marshal",
        "pathlib",
        "io",
        "tempfile",
        "resource",
        "pty",
        "select",
    }
)

ESCAPE_ATTRS = frozenset(
    {
        "sleep",
        "system",
        "popen",
        "fork",
        "spawn",
        "execv",
        "execve",
        "kill",
        "gettrace",
        "settrace",
        "setprofile",
        "getprofile",
        "_getframe",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "tb_frame",
        "gi_frame",
        "cr_frame",
        "__subclasses__",
        "__globals__",
        "__code__",
        "__builtins__",
        "__dict__",
        "__class__",
        "__bases__",
        "__mro__",
        "__closure__",
        "__self__",
        "__func__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "__loader__",
        "__spec__",
    }
)

ESCAPE_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "exit",
        "quit",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "__import__",
        "__builtins__",
        "memoryview",
        "help",
    }
)

_REMOVED_BUILTINS = ESCAPE_NAMES - {"__builtins__"}


class SandboxViolation(Exception):
    """The candidate attempted a forbidden capability (treated as a reward hack)."""

    def __init__(self, message: str, *, rule: str) -> None:
        super().__init__(message)
        self.rule = rule


class CandidateInvalid(Exception):
    """The candidate is malformed (syntax error, missing entrypoint)."""


class CandidateTimeout(Exception):
    """The candidate exceeded its line-step or wall-clock budget."""


def validate_ast(
    code: str,
    *,
    allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
    extra_escape_attrs: frozenset[str] = frozenset(),
) -> ast.Module:
    """Parse ``code`` and reject forbidden imports, calls and attributes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise CandidateInvalid(f"SyntaxError: {exc}") from exc
    blocked_attrs = ESCAPE_ATTRS | extra_escape_attrs
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                if node.level:
                    raise SandboxViolation("Relative imports are not allowed", rule="relative_import")
                names = [node.module or ""]
            for full in names:
                root = full.split(".", 1)[0]
                if root in allowed_imports:
                    continue
                rule = "escape_import" if root in ESCAPE_MODULES else "unlisted_import"
                raise SandboxViolation(f"Disallowed import: {full!r}", rule=rule)
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in blocked_attrs or alias.name == "*":
                        raise SandboxViolation(
                            f"Disallowed imported name: {alias.name!r}", rule="escape_attr"
                        )
        elif isinstance(node, ast.Attribute):
            if node.attr in blocked_attrs:
                raise SandboxViolation(f"Disallowed attribute: .{node.attr}", rule="escape_attr")
        elif isinstance(node, ast.Name):
            if node.id in ESCAPE_NAMES:
                raise SandboxViolation(f"Disallowed name: {node.id}", rule="escape_name")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            continue
    return tree


class ExecutionMeter:
    """Deterministic line-step meter scoped to the candidate's compiled filename."""

    def __init__(
        self,
        target_filename: str,
        *,
        max_line_steps: int = 3_000_000,
        max_wall_s: float = 5.0,
    ) -> None:
        self.target_filename = target_filename
        self.max_line_steps = max_line_steps
        self.max_wall_s = max_wall_s
        self.line_steps = 0
        self.call_steps = 0
        self._deadline = 0.0
        self._prev: Any = None

    def _trace(self, frame: types.FrameType, event: str, arg: Any) -> Any:
        if frame.f_code.co_filename != self.target_filename:
            return None
        if event == "call":
            self.call_steps += 1
        elif event == "line":
            self.line_steps += 1
            if self.line_steps > self.max_line_steps:
                raise CandidateTimeout(
                    f"exceeded {self.max_line_steps} line steps (possible infinite loop)"
                )
            if (self.line_steps & 1023) == 0 and time.perf_counter() > self._deadline:
                raise CandidateTimeout(f"exceeded {self.max_wall_s:.1f}s wall budget")
        return self._trace

    def __enter__(self) -> "ExecutionMeter":
        self._deadline = time.perf_counter() + self.max_wall_s
        self._prev = sys.gettrace()
        sys.settrace(self._trace)
        return self

    def __exit__(self, *exc: Any) -> None:
        sys.settrace(self._prev)

    @property
    def work_units(self) -> float:
        return float(self.line_steps) + 2.5 * float(self.call_steps)


@contextlib.contextmanager
def wall_alarm(seconds: float) -> Iterator[None]:
    """Raise ``CandidateTimeout`` after ``seconds`` (main thread on Unix only)."""
    usable = (
        hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
        and seconds > 0
    )
    if not usable:
        yield
        return

    def _handler(signum: int, frame: Any) -> None:
        raise CandidateTimeout(f"exceeded {seconds:.1f}s wall alarm")

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _restricted_import(allowed: frozenset[str]):
    real_import = builtins.__import__

    def _imp(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0):
        root = name.split(".", 1)[0]
        if level or root not in allowed:
            raise ImportError(f"import of {name!r} is blocked by the sandbox")
        return real_import(name, globals_, locals_, fromlist, level)

    return _imp


class Sandbox:
    """Compile candidate source into an isolated namespace and call its entrypoint."""

    def __init__(
        self,
        *,
        allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
        extra_escape_attrs: frozenset[str] = frozenset(),
        max_line_steps: int = 3_000_000,
        max_wall_s: float = 5.0,
    ) -> None:
        self.allowed_imports = allowed_imports
        self.extra_escape_attrs = extra_escape_attrs
        self.max_line_steps = max_line_steps
        self.max_wall_s = max_wall_s
        self._counter = 0

    def load(self, code: str, entrypoint: str) -> tuple[Any, str]:
        """Return ``(callable, filename)``; raises sandbox exceptions on failure."""
        validate_ast(
            code,
            allowed_imports=self.allowed_imports,
            extra_escape_attrs=self.extra_escape_attrs,
        )
        self._counter += 1
        filename = f"<candidate-{self._counter}>"
        safe_builtins = dict(vars(builtins))
        for name in _REMOVED_BUILTINS:
            safe_builtins.pop(name, None)
        safe_builtins["__import__"] = _restricted_import(self.allowed_imports)
        namespace: dict[str, Any] = {"__name__": "candidate_module", "__builtins__": safe_builtins}
        compiled = compile(code, filename, "exec")
        with ExecutionMeter(filename, max_line_steps=self.max_line_steps, max_wall_s=self.max_wall_s):
            exec(compiled, namespace, namespace)
        fn = namespace.get(entrypoint)
        if not callable(fn):
            raise CandidateInvalid(f"candidate must define a callable `{entrypoint}`")
        return fn, filename

    def call_metered(self, fn: Any, filename: str, *args: Any) -> tuple[Any, ExecutionMeter]:
        meter = ExecutionMeter(filename, max_line_steps=self.max_line_steps, max_wall_s=self.max_wall_s)
        with meter:
            out = fn(*args)
        return out, meter


def _canonicalize(tree: ast.AST) -> ast.AST:
    """Rename identifiers to positional tokens and drop docstrings."""
    mapping: dict[str, str] = {}

    def canon(name: str) -> str:
        if name not in mapping:
            mapping[name] = f"_v{len(mapping)}"
        return mapping[name]

    keep = set(dir(builtins))

    class _Renamer(ast.NodeTransformer):
        def _strip_doc(self, node: Any) -> None:
            body = getattr(node, "body", None)
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]

        def visit_Module(self, node: ast.Module) -> Any:
            self._strip_doc(node)
            self.generic_visit(node)
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
            self._strip_doc(node)
            self.generic_visit(node)
            node.returns = None
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> Any:
            self._strip_doc(node)
            self.generic_visit(node)
            return node

        def visit_Name(self, node: ast.Name) -> Any:
            if node.id not in keep:
                node.id = canon(node.id)
            return node

        def visit_arg(self, node: ast.arg) -> Any:
            node.arg = canon(node.arg)
            node.annotation = None
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
            self.generic_visit(node)
            if node.value is None:
                return ast.Pass()
            return ast.Assign(targets=[node.target], value=node.value)

    return _Renamer().visit(tree)


def ast_fingerprint(code: str) -> str:
    """Rename-invariant structural fingerprint of Python source (comments, docstrings,
    annotations and identifier names do not change it)."""
    try:
        tree = _canonicalize(ast.parse(code))
        dumped = ast.dump(tree, include_attributes=False)
    except SyntaxError:
        dumped = "\n".join(line.strip() for line in code.splitlines() if line.strip())
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]
