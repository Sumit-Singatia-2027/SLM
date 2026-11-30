"""Safe Python code execution.

SECURITY NOTE (why this was rewritten):
The original implementation only restricted __builtins__ to a hand-picked
whitelist. That blocks obvious escapes (open, __import__, eval) but does NOT
block Python's object-introspection escapes -- e.g. reaching system access
through an object's class/subclass chain rather than through a builtin
function. A builtins whitelist alone is a well-known insufficient sandbox.

This version uses RestrictedPython, which compiles code with attribute-access
guards and restricted AST nodes, closing that class of escape. It's still not
a substitute for OS-level isolation (a container / subprocess with resource
limits) if this were ever exposed to fully untrusted/adversarial users -- but
it's a meaningful, standard improvement over a hand-rolled whitelist for a
tool that executes model-generated code.
"""
from src.tools.base_tool import BaseTool
from typing import Dict, Any
import sys
import math
import numpy as np
from io import StringIO

from RestrictedPython import compile_restricted, safe_globals
from RestrictedPython.Guards import (
    safe_builtins,
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    full_write_guard,
    safer_getattr,
)
import time
import operator as _op

_INPLACE = {'+=': _op.iadd, '-=': _op.isub, '*=': _op.imul, '/=': _op.itruediv,
            '//=': _op.ifloordiv, '%=': _op.imod, '**=': _op.ipow}


def _inplacevar(op, x, y):
    if op not in _INPLACE:
        raise SyntaxError(f"in-place operator {op} not allowed")
    return _INPLACE[op](x, y)
from RestrictedPython.Eval import default_guarded_getiter, default_guarded_getitem


class CodeExecutor(BaseTool):
    """Execute Python code in a restricted sandbox (RestrictedPython)."""

    def __init__(self, timeout_seconds: float = 5.0):
        super().__init__(
            name="code_executor",
            description="Execute Python code for custom calculations"
        )
        self.timeout_seconds = timeout_seconds

        # Extra callables we deliberately allow beyond RestrictedPython's
        # own safe_builtins (which already includes things like abs, len,
        # range, etc.) -- these are common needs for math-tool code.
        self._extra_builtins = {
            'float': float, 'int': int, 'str': str, 'round': round,
            'list': list, 'dict': dict, 'tuple': tuple, 'bool': bool,
            'sorted': sorted, 'enumerate': enumerate, 'zip': zip,
            'sum': sum, 'min': min, 'max': max, 'abs': abs, 'len': len,
            'range': range, 'set': set, 'pow': pow, 'divmod': divmod,
            'any': any, 'all': all, 'map': map, 'filter': filter, 'reversed': reversed,
            'isinstance': isinstance, 'complex': complex,
        }

    # Pure-math modules the sandbox may import. Nothing with file/network/
    # process access. Attribute access on them still goes through
    # RestrictedPython's safer_getattr (blocks dunder/introspection escapes).
    ALLOWED_MODULES = {
        'math', 'cmath', 'numpy', 'sympy', 'fractions', 'decimal', 'itertools',
        'functools', 'statistics', 'collections', 'operator', 'random', 'datetime',
        '_strptime',  # pure-python helper datetime.strptime imports from C
    }

    def _guarded_import(self, name, globals=None, locals=None, fromlist=(), level=0):
        # Only police imports written in the sandboxed snippet itself; allowed
        # stdlib modules may lazily import their own internals (e.g.
        # datetime.strptime -> _strptime) through this same hook.
        caller = sys._getframe(1).f_globals.get('__name__')
        if caller != '__code_executor__':
            return __import__(name, globals, locals, fromlist, level)
        root = name.split('.')[0]
        if root not in self.ALLOWED_MODULES or level != 0:
            raise ImportError(f"import of '{name}' is not allowed in code_executor")
        return __import__(name, globals, locals, fromlist, level)

    def _build_restricted_globals(self, out: StringIO):
        g = dict(safe_globals)
        g['__builtins__'] = dict(safe_builtins)
        g['__builtins__'].update(self._extra_builtins)
        g['__builtins__']['__import__'] = self._guarded_import
        g['__name__'] = '__code_executor__'
        g['__metaclass__'] = type
        g['_getattr_'] = safer_getattr
        g['_getiter_'] = default_guarded_getiter
        g['_getitem_'] = default_guarded_getitem
        g['_iter_unpack_sequence_'] = guarded_iter_unpack_sequence
        g['_unpack_sequence_'] = guarded_unpack_sequence
        g['_write_'] = full_write_guard
        g['_inplacevar_'] = _inplacevar

        class _Printer:
            # RestrictedPython rewrites print(...) to _print_(_getattr_)._call_print(...)
            def __init__(self, _getattr_=None):
                pass

            def _call_print(self, *objects, **kw):
                kw.pop('file', None)
                print(*objects, file=out, **kw)

        g['_print_'] = _Printer
        g['np'] = np
        g['math'] = math
        return g

    def _run_with_timeout(self, byte_code, namespace):
        """Wall-clock timeout that works on Windows too (the old version used
        signal.SIGALRM, which does not exist on Windows, so *every* call
        failed there). A trace hook checks the deadline on each executed line
        of the sandboxed code; that bounds runaway Python loops."""
        deadline = time.monotonic() + self.timeout_seconds

        def tracer(frame, event, arg):
            if time.monotonic() > deadline:
                raise TimeoutError(f"code_executor exceeded {self.timeout_seconds}s timeout")
            return tracer

        old = sys.gettrace()
        sys.settrace(tracer)
        try:
            exec(byte_code, namespace)
        finally:
            sys.settrace(old)

    def execute(self, code: str, **kwargs) -> Dict[str, Any]:
        """Execute Python code in a RestrictedPython sandbox with a timeout.

        Args:
            code: Python code to execute. Anything printed is returned as
                  `output`; a top-level variable named `result` is returned
                  as `result`.
        """
        try:
            byte_code = compile_restricted(code, filename='<code_executor>', mode='exec')
        except SyntaxError as e:
            raise RuntimeError(f"code_executor rejected code (syntax/restricted construct): {e}") from e

        out = StringIO()
        namespace = self._build_restricted_globals(out)
        reserved = set(namespace)
        # Optional persistent state (notebook-style): variables/imports from
        # earlier code blocks of the same solution stay visible.
        state = kwargs.get('state')
        if isinstance(state, dict):
            namespace.update(state)
        try:
            # Single namespace (globals == locals) so functions defined in the
            # snippet can see other top-level names, like a normal script.
            self._run_with_timeout(byte_code, namespace)
        except Exception as e:
            raise RuntimeError(f"code_executor failed: {type(e).__name__}: {e}") from e

        user_vars = {k: v for k, v in namespace.items() if k not in reserved and not k.startswith('_')}
        if isinstance(state, dict):
            state.update(user_vars)
        return {
            "code": code,
            "output": out.getvalue(),
            "result": user_vars.get('result', None),
            "variables": {k: str(v)[:200] for k, v in user_vars.items()
                          if not callable(v) and not hasattr(v, '__spec__')},
        }

    def format_result(self, result: Dict[str, Any]) -> str:
        """Format for model injection"""
        if 'error' in result:
            return f"Error: {result['error']}"
        return f"Output: {result['output']}\nResult: {result.get('result', 'None')}"
