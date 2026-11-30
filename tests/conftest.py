# -*- coding: utf-8 -*-
"""Silk agent suite (opt-in): a local-first agentic runtime as Weave nodes.
Copyright (c) 2026 opticsWolf

SPDX-License-Identifier: AGPL-3.0-only

Silk's own test suite.

Layout note: this is the runtime half of the suite that used to live in
the Weave tree — it moved here 2026-09-09 (OPEN_TOPICS G4). The 13 seam
tests that drive a real ``Canvas``, ``weave.registry`` or the Weave
shutdown registry stayed in Weave's ``tests/``: they pin the Weave↔Silk
contract and rely on Weave's conftest Qt teardown barrier.

Bootstrap, in order:

1. **Find a Weave checkout** and put its root on ``sys.path`` so
   ``import weave`` resolves. ``functions/`` deliberately depends on
   ``weave.logger`` and the internals contract (D83, ``weave_contract``),
   and ``silk/__init__`` imports ``weave._discovery``. Two supported
   layouts: side-by-side clones (``Python/Silk`` + ``Python/Weave``, the
   dev checkout) and the submodule (``Weave/weave/plugins/silk``, as
   shipped). A standalone clone with neither needs Weave installed or on
   ``PYTHONPATH``.
2. **Import the repo root as the package ``silk``,** whatever the
   checkout's directory is named ("Silk" standalone, "silk" as the
   submodule). The subpackages cross-import within the plugin package
   (``from ..functions import ...`` in ``nodes/``), so the tests must
   import through a package identity whose ``__path__`` is the repo
   root — never through ``weave.plugins.silk``, which would silently
   test the host's submodule pin instead of this checkout.
3. **Qt renders offscreen** by default (the widget tests build real
   docks).
4. **Weave's settings go to a throwaway INI file,** as in Weave's own
   suite: a promotion remembers its plugin folder there, and a test run
   must not add folders to the user's startup roots.
5. **Qt garbage is freed on the main thread, between tests** (see
   ``_free_qt_garbage_on_the_main_thread``).
"""
from __future__ import annotations

import gc
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_ROOT =Path(__file__).resolve().parent.parent


def _weave_root() -> str | None:
    sibling = _ROOT.parent / "Weave"
    if (sibling / "weave" / "__init__.py").is_file():
        return str(sibling)
    for parent in _ROOT.parents:
        if (parent / "weave" / "__init__.py").is_file():
            return str(parent)
    return None


_w = _weave_root()
if _w and _w not in sys.path:
    sys.path.insert(0, _w)

# Import the repo root as the package `silk` (see bootstrap note 2).
_spec = importlib.util.spec_from_file_location(
    "silk", _ROOT / "__init__.py", submodule_search_locations=[str(_ROOT)]
)
_silk = importlib.util.module_from_spec(_spec)
sys.modules["silk"] = _silk
_spec.loader.exec_module(_silk)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

_SETTINGS_DIR = ""


def pytest_configure(config):
    global _SETTINGS_DIR
    _SETTINGS_DIR = tempfile.mkdtemp(prefix="silk-test-settings-")
    # The decision log an Agent run keeps (functions/decision_log.py).
    os.environ["SILK_DECISION_LOG"] = str(Path(_SETTINGS_DIR) / "decisions.jsonl")
    try:
        import weave.app_settings as store
    except Exception:  # a run without Qt installed
        return
    store._ini_path = str(Path(_SETTINGS_DIR) / "weave.ini")


def pytest_unconfigure(config):
    if _SETTINGS_DIR:
        shutil.rmtree(_SETTINGS_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def _free_qt_garbage_on_the_main_thread():
    """Collect what a test left behind here, not on some later thread.

    The widget tests leave Qt objects in reference cycles, and only the
    cycle collector frees them -- on whichever thread happens to trip its
    threshold. When that was a worker in a threaded test (a contested
    ledger claim), ``~QWidget`` closed its window and waited on the GUI
    thread to flush window-system events, while the GUI thread (pytest's
    main thread) sat in ``join()`` on that worker, and the worker held the
    GIL: the whole run hung. Draining and collecting here, on the main
    thread, frees each test's widgets before the next test starts threads.

    The same barrier as Weave's conftest (``tests/conftest.py``), scene
    teardown included: a collected node whose C++ half is still alive
    aborts the process (the split-form tests' standalone nodes did), so
    the leftover canvases and nodes are deleted first, deliberately, and
    the collector then only meets wrappers shiboken knows are invalid.

    Does nothing until Qt is imported, so the no-Qt tests are untouched.
    """
    yield
    widgets = sys.modules.get("PySide6.QtWidgets")
    app = widgets.QApplication.instance() if widgets is not None else None
    if app is None:
        return
    app.processEvents()
    _destroy_leftover_scenes()
    app.processEvents()
    gc.collect()
    app.processEvents()


def _destroy_leftover_scenes() -> None:
    """Delete the C++ half of every Weave ``Canvas`` and ``Node`` still alive.

    Scenes first, then the nodes that survived them (a node outside a
    scene owns its own C++ half). Mirrors Weave's conftest.
    """
    canvas_cls = getattr(sys.modules.get("weave.canvas.core"), "Canvas", None)
    node_cls = getattr(sys.modules.get("weave.node.core"), "Node", None)
    wanted = tuple(c for c in (canvas_cls, node_cls) if c is not None)
    if not wanted:
        return
    import shiboken6
    scenes, nodes = [], []
    for obj in gc.get_objects():      # one walk: this is the expensive part
        if isinstance(obj, wanted):
            (scenes if canvas_cls and isinstance(obj, canvas_cls) else nodes).append(obj)
    for obj in scenes + nodes:
        if shiboken6.isValid(obj):
            shiboken6.delete(obj)
