"""Choose the BeautifulSoup tree-builder backend ("lxml" or "html.parser").

Why this module exists (free-threaded CPython, PEP 703):
  On a free-threaded build, importing a C extension that is not marked as
  supporting free threading re-enables the GIL for the whole process (the
  CPython free-threading HOWTO: "The GIL may also automatically be enabled
  when importing a C-API extension module that is not explicitly marked as
  supporting free threading"). bs4 imports lxml eagerly when it is installed
  (its builder registry tries ``from . import _lxml``), so a plain
  ``import bs4`` could silently turn a GIL-free run back into a GIL run and
  invalidate a threads-without-GIL measurement.

Policy (decided once per process, BEFORE bs4 is imported):
  1. ``CRAWLER_HTML_PARSER=lxml|html.parser`` in the environment wins.
  2. GIL build, or free-threaded build running with the GIL enabled:
     lxml if installed, else html.parser (the historical behaviour).
  3. Free-threaded build with the GIL disabled: probe in a child interpreter
     whether ``import lxml.etree`` leaves the GIL disabled. If it does, use
     lxml; otherwise use html.parser and block lxml for this process so bs4
     cannot import it.
  The decision is exported via ``CRAWLER_HTML_PARSER`` so spawned
  ProcessPool workers inherit it instead of re-probing.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import sysconfig

ENV_VAR = "CRAWLER_HTML_PARSER"
BACKENDS: tuple[str, ...] = ("lxml", "html.parser")

_decision: dict[str, str] = {}


def free_threaded_build() -> bool:
    return bool(sysconfig.get_config_var("Py_GIL_DISABLED"))


def gil_enabled() -> bool:
    probe = getattr(sys, "_is_gil_enabled", None)
    return bool(probe()) if probe is not None else True


def lxml_keeps_gil_disabled(python: str | None = None, timeout: float = 60.0) -> bool:
    """Import lxml.etree in a child interpreter and report whether the GIL stayed off."""
    code = "import sys, lxml.etree; print(sys._is_gil_enabled())"
    env = dict(os.environ)
    env.pop(ENV_VAR, None)
    try:
        out = subprocess.run(
            [python or sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "False"


def select_parser() -> str:
    """Return the backend name and apply the import guard (idempotent)."""
    if "parser" in _decision:
        return _decision["parser"]

    reason: str
    forced = os.environ.get(ENV_VAR, "").strip()
    lxml_installed = importlib.util.find_spec("lxml") is not None
    if forced in BACKENDS:
        parser = forced if (forced != "lxml" or lxml_installed) else "html.parser"
        reason = f"forced by {ENV_VAR}"
    elif not lxml_installed:
        parser, reason = "html.parser", "lxml not installed"
    elif not free_threaded_build() or gil_enabled():
        parser, reason = "lxml", "GIL enabled"
    elif lxml_keeps_gil_disabled():
        parser, reason = "lxml", "free-threaded build; lxml declares free-threading support"
    else:
        parser, reason = "html.parser", "free-threaded build; lxml would re-enable the GIL"

    if parser == "html.parser" and lxml_installed and free_threaded_build() and not gil_enabled():
        # Make `import lxml...` fail inside bs4's builder registry so the GIL
        # cannot be re-enabled behind our back.
        for name in ("lxml", "lxml.etree", "lxml.html"):
            sys.modules.setdefault(name, None)  # type: ignore[arg-type]

    os.environ[ENV_VAR] = parser  # inherited by spawned worker processes
    _decision["parser"] = parser
    _decision["reason"] = reason
    return parser


def decision_reason() -> str:
    select_parser()
    return _decision["reason"]
