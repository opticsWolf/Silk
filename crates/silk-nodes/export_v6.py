# -*- coding: utf-8 -*-
"""Write Python Silk's V6 declarations and one fixture per kind, for ``silk-nodes``.

Run from the **Weave checkout root**, with Weave's development environment
(Weave's Python package, Python Silk under ``weave/plugins/silk``, PySide6)::

    .venv-dev/Scripts/python.exe <this silk worktree>/crates/silk-nodes/export_v6.py

It writes, from this worktree's root:

* ``crates/silk-nodes/reference/v6/declarations/<Class>.json`` -- the
  ``weave-declaration-1`` declaration Python Silk's own probe path makes for the
  class. Reference material: the Rust kinds' declarations live in
  ``declarations/`` and are hand-written, but a kind's ports, controls and
  defaults must agree with its V6 class, and these files are what a test holds
  it to (SILK_RUST_PLAN R3, §15.1).
* ``fixtures/v6/kinds/<Class>.json`` -- a V6 node document of a freshly
  created instance with its default state, the same shape as the nodes in
  ``fixtures/v6/silk_test_v01.json`` (plan §18: "one fixture per kind,
  generated from Python Silk by a one-off script"). ``tests/v6_fixtures.rs``
  runs every one of them through the kind's migration.

Both are generated, committed, and stable: the instance uid is derived from the
class name (a fresh :func:`uuid.uuid4` every run would make each regeneration a
diff), and the geometry is what a fresh node has.

Outputs are scrubbed of machine-specific paths as ``fixtures/v6/README.md``
describes for the two hand-copied fixtures: the Weave checkout becomes
``/fixtures/project``, the home directory ``/fixtures/home``. The rewrites are
counted and printed, and a second pass reports anything still credential-shaped
or machine-specific.

A class that cannot be instantiated headless is reported with why, its
declaration is still written (that comes from the class, not an instance) and
its fixture is skipped. The run exits non-zero when that happens, so the
operator sees it; the milestone report records the list.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import traceback
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
SILK_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
WEAVE_ROOT = os.getcwd()

OUT_DECLARATIONS = os.path.join(HERE, "reference", "v6", "declarations")
OUT_KINDS = os.path.join(SILK_ROOT, "fixtures", "v6", "kinds")

#: The 40 classes of Appendix B / §15.1, in class-name order. A drift here is a
#: drift in the inventory, so it is checked rather than filtered out silently.
EXPECTED: tuple[str, ...] = (
    "AgentInferenceSettingsNode",
    "ChatDisplayNode",
    "ClassifierLoaderNode",
    "EmbedderLoaderNode",
    "GGUFLNode",
    "JevLoaderNode",
    "OnnxLoaderNode",
    "PoolMonitorNode",
    "RerankerLoaderNode",
    "SilkAgentNode",
    "SilkClassifierNode",
    "SilkConverterSettingsNode",
    "SilkDocumentConverterNode",
    "SilkEndpointNode",
    "SilkEnsembleNode",
    "SilkExcelConverterNode",
    "SilkHFCacheNode",
    "SilkHFDownloadNode",
    "SilkHookMonitorNode",
    "SilkJatsConverterNode",
    "SilkKnowledgeGraphNode",
    "SilkMCPAggregatorNode",
    "SilkMCPServerNode",
    "SilkModelEndpointNode",
    "SilkModelFallbackNode",
    "SilkModelNode",
    "SilkOnnxEmbedderNode",
    "SilkOnnxRerankerNode",
    "SilkOpenCodeGoNode",
    "SilkOpenCodeZenNode",
    "SilkOrchestratorNode",
    "SilkPlanViewerNode",
    "SilkPromptNode",
    "SilkRoleNode",
    "SilkTaskHubNode",
    "SilkTaskNode",
    "SilkToolBoxNode",
    "SilkToolSetNode",
    "SilkWorkerNode",
    "ToolchainNode",
)

SEPARATOR = r"[\\/]+"


def flexible(path: str) -> re.Pattern:
    """*path* as a regex: any separator, one or more of them, either case.

    A path inside a saved graph may have been written with doubled separators
    (``D:\\\\User\\\\...`` as four backslashes in a JSON string), so a run of
    separators is matched by a run, not by exactly one character.
    """
    parts = [re.escape(part) for part in re.split(SEPARATOR, path.rstrip("\\/")) if part]
    return re.compile(r"[\\/]*" + SEPARATOR.join(parts), re.IGNORECASE)


def scrubbers() -> list[tuple[re.Pattern, str]]:
    """The rewrites, longest path first: the checkout before the home dir."""
    home = os.path.expanduser("~").rstrip("\\/")
    user = os.path.basename(home) or ""
    out: list[tuple[re.Pattern, str]] = []
    if WEAVE_ROOT and os.path.normcase(WEAVE_ROOT) != os.path.normcase(home):
        out.append((flexible(WEAVE_ROOT), "/fixtures/project"))
    for path, target in ((os.path.join(home, "Python", "Weave", "weave", "plugins", "numpy"),
                          "/fixtures/project/weave/plugins/numpy"),
                         (os.path.join(home, "Python", "Weave", "weave", "plugins", "polars"),
                          "/fixtures/project/weave/plugins/polars"),
                         (os.path.join(home, "Python", "Weave", "weave", "plugins", "silk"),
                          "/fixtures/project/weave/plugins/silk")):
        out.append((flexible(path), target))
    if home:
        out.append((flexible(home), "/fixtures/home"))
    if user:
        out.append((re.compile(r"(?i)(users)" + SEPARATOR + re.escape(user) + r"\b"),
                    r"\1/fixtures-user"))
    return out


#: After the rewrites, none of these may appear in an output. ``/fixtures/home``
#: must not trip the home rule, hence the lookbehind.
FORBIDDEN = (
    (re.compile(r"(?i)\b[a-z]:[\\/]"), "a drive-letter path"),
    (re.compile(r"(?i)/users/"), "a /Users/ path"),
    (re.compile(r"(?i)(?<!fixtures)/home/"), "a /home/ path"),
    (re.compile(r"(?i)[\\]{2}users[\\]"), "a \\Users\\ path"),
)

#: What was rewritten, ``{pattern: count}``: printed, so a scrub is never silent.
SCRUBBED: dict[str, int] = {}


def scrub_string(text: str) -> str:
    """*text* with every machine-specific path rewritten."""
    for pattern, replacement in scrubbers():
        text, count = pattern.subn(replacement, text)
        if count:
            SCRUBBED[pattern.pattern] = SCRUBBED.get(pattern.pattern, 0) + count
    return text


def clean(value):
    """*value* as the JSON serde_json reads: no NaN, no Infinity, no local paths."""
    if isinstance(value, str):
        return scrub_string(value)
    if isinstance(value, float):
        if math.isnan(value):
            return "__nan__"
        if math.isinf(value):
            return "__inf__" if value > 0 else "__-inf__"
        return value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return scrub_string(value.decode("utf-8", "replace"))
    if value is None or isinstance(value, (int, bool)):
        return value
    return str(value)


def document_type(name: str) -> str:
    """The type name a ``.weave`` document records for *name*.

    V6's own spelling, from the port registry: ``string`` is recorded as
    ``String``, ``any`` as ``Generic``, and a Silk type keeps the name it was
    registered under (``silk_plan``). A name the registry does not know is
    written as it came, which is also what a reader has to tolerate.
    """
    from weave.node.port_registry import PortRegistry

    try:
        found = PortRegistry.get(name)
    except Exception:  # noqa: BLE001 - a name is not a failure
        return name
    return getattr(found, "name", name) if found is not None else name


def saved_params(declaration: dict) -> dict:
    """What a fresh node saves: every persisted control's default.

    An ``action`` control has no default in the declaration, but V6 saves its
    text -- a button's ``widget_data`` value is its label (``"Refresh"``) -- so
    that is what a fixture records for one.
    """
    out = {}
    for control in declaration.get("controls") or ():
        name = control.get("name")
        if not name or not control.get("persisted"):
            continue
        value = control.get("default")
        if value is None and control.get("kind") == "action":
            value = control.get("text") or control.get("label")
        out[name] = value
    return out


def node_entry(cls, declaration: dict, state: dict) -> dict:
    """One V6 node document, as ``fixtures/v6/silk_test_v0*.json`` hold them."""
    uid = str(uuid.uuid5(uuid.NAMESPACE_URL, "silk-nodes/v6/" + cls.__name__))
    state = dict(state)
    state["id"] = uid
    state["pos"] = [0.0, 0.0]
    document = {
        "uid": uid,
        "class": cls.__name__,
        "title": state.get("title", "") or "",
        "state": "NORMAL",
        "recorded": True,
        "meta": {
            "pos": [0.0, 0.0],
            "size": [float(state.get("width") or 0.0), float(state.get("height") or 0.0)],
            "minimized": bool(state.get("minimized", False)),
            "color": None,
        },
        "inputs": [[p.get("name", ""), document_type(p.get("datatype", ""))]
                   for p in declaration.get("inputs") or ()],
        "outputs": [[p.get("name", ""), document_type(p.get("datatype", ""))]
                    for p in declaration.get("outputs") or ()],
        "params": saved_params(declaration),
    }
    return {
        "id": uid,
        "class": cls.__name__,
        "suite": cls.__module__,
        "version": int(getattr(cls, "node_version", 1)),
        "state_api": int(getattr(cls, "node_state_api", 1)),
        "state": state,
        "document": document,
    }


def write(path: str, value) -> int:
    """Write *value* as stable JSON; returns the bytes written."""
    text = json.dumps(clean(value), indent=1, ensure_ascii=False, sort_keys=False,
                      allow_nan=False)
    for pattern, what in FORBIDDEN:
        for match in pattern.finditer(text):
            start = max(0, match.start() - 40)
            print(f"  STILL THERE: {what} in {os.path.basename(path)}: "
                  f"...{text[start:match.end() + 40]!r}", file=sys.stderr)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    return len(text) + 1


def main() -> int:
    sys.path.insert(0, WEAVE_ROOT)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    import weave

    package_root = os.path.dirname(os.path.dirname(os.path.abspath(weave.__file__)))
    if os.path.normcase(package_root) != os.path.normcase(WEAVE_ROOT):
        print(f"weave imported from {package_root}, not from {WEAVE_ROOT}: "
              "run this from the Weave checkout root", file=sys.stderr)
        return 2
    from weave.spec import declaration as D

    failed = D.load_bundled()
    if failed:
        print(f"suite import failures: {failed}", file=sys.stderr)
    classes = D.registered_classes()
    silk = {name: cls for name, cls in classes.items()
            if (cls.__module__ or "").startswith("weave.plugins.silk.nodes.")}
    missing = [name for name in EXPECTED if name not in silk]
    extra = sorted(name for name in silk if name not in EXPECTED)
    if missing or extra:
        print(f"the inventory moved: missing {missing}, new {extra}", file=sys.stderr)
        return 1
    print(f"{len(silk)} Silk classes, {WEAVE_ROOT} -> {SILK_ROOT}")

    broken: list[tuple[str, str]] = []
    for name in EXPECTED:
        cls = silk[name]
        declaration = D.registered_declarations({name: cls})[0]
        if declaration.get("error"):
            broken.append((name, str(declaration["error"])))
            print(f"  declaration of {name} failed: {declaration['error']}", file=sys.stderr)
            continue
        write(os.path.join(OUT_DECLARATIONS, name + ".json"), declaration)
        try:
            node = cls()
            try:
                state = node.get_state()
            finally:
                cleanup = getattr(node, "cleanup", None)
                if callable(cleanup):
                    cleanup()
        except Exception as exc:  # noqa: BLE001 - reported, then skipped
            broken.append((name, f"{type(exc).__name__}: {exc}"))
            traceback.print_exc(limit=3)
            print(f"  {name}: no instance ({type(exc).__name__}: {exc}); "
                  "declaration written, fixture skipped", file=sys.stderr)
            continue
        entry = node_entry(cls, declaration, state)
        size = write(os.path.join(OUT_KINDS, name + ".json"), entry)
        print(f"  {name:28s} decl + fixture ({size:6d} B, "
              f"{len(declaration.get('controls') or ()):2d} controls, "
              f"{len(entry['state'].get('widget_data') or {})} widget values)")

    print(f"\n{len(EXPECTED) - len(broken)}/{len(EXPECTED)} classes exported")
    if SCRUBBED:
        print("scrubbed:")
        for pattern, count in sorted(SCRUBBED.items()):
            print(f"  {count}x {pattern}")
    if broken:
        print("no instance headless:", file=sys.stderr)
        for name, why in broken:
            print(f"  {name}: {why}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
