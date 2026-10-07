#!/usr/bin/env python3
"""Run only the tests that can see what changed: the local inner loop.

    python tests/affected.py                 # select, then run pytest on them
    python tests/affected.py --explain       # also say WHY each file was picked
    python tests/affected.py --list          # select only, do not run
    python tests/affected.py -- -n 6 -x      # everything after -- goes to pytest
    python tests/affected.py --base origin/feat/expert-iter

CI runs the full suite on every push, so this only has to be right for work
that has not been pushed yet. Changed files = commits on HEAD that no remote
has, plus staged, unstaged and untracked files (or everything since
merge-base(--base, HEAD) when --base is given).

Selection is a static import graph: a test file is selected when a changed
module is in the transitive import closure of the test file or of
tests/conftest.py (its autouse fixtures run for every test). Imports are read
from the whole AST -- including imports inside functions. In test files, string
literals that launch a module in a subprocess count too (`python -c "import
X"`, `runpy.run_module("X")`, an argument that is exactly `X.py`); only tests
start Python subprocesses, and prose elsewhere ("run.py resolves --run") would
add false edges. Importing `a.b.c` also counts `a` and `a.b`, whose __init__
runs first.

When in doubt it runs everything: a change to conftest.py, requirements, or
any non-Python file it cannot place (docs and notebooks are ignored).
"""
import argparse
import ast
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = "tests"
SKIP_DIRS = {".git", "runs", "data", "notebooks", "__pycache__", ".claude"}
# Non-Python paths that cannot change a test's outcome.
IGNORED_SUFFIXES = {".md", ".ipynb", ".png", ".svg", ".html"}
IGNORED_PREFIXES = ("notebooks/", "tasks/", "debug_scripts/", "bench/",
                    ".github/", ".claude/")
RUN_ALL_FILES = {"tests/conftest.py", "tests/__init__.py"}

STRING_IMPORT_PATTERNS = (
    re.compile(r"\bimport\s+([\w.]+(?:\s*,\s*[\w.]+)*)"),
    re.compile(r"\bfrom\s+([\w.]+)\s+import\b"),
    re.compile(r"run_module\(\s*['\"]([\w.]+)['\"]"),
)
STRING_SCRIPT_PATTERN = re.compile(r"([\w/]+)\.py")      # whole string only


# ---- import graph -----------------------------------------------------------

def module_name(rel_path):
    """'chess_engine/search/__init__.py' -> 'chess_engine.search'."""
    parts = list(Path(rel_path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def index_modules(root):
    """{module name: repo-relative path} for every local .py file."""
    index = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.endswith(".py"):
                rel = Path(dirpath, name).relative_to(root).as_posix()
                index[module_name(rel)] = rel
    return index


def _with_parents(name):
    """'a.b.c' -> ['a', 'a.b', 'a.b.c']: importing c runs a and a.b first."""
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


def imported_names(source, this_module, is_package, scan_strings=False):
    """Every module name this source may import, resolved or not."""
    tree = ast.parse(source)
    names = set()
    package = this_module if is_package else this_module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.update(_with_parents(alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".") if package else []
                base = base[:len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if mod:
                names.update(_with_parents(mod))
            for alias in node.names:          # `from pkg import submodule`
                names.add(f"{mod}.{alias.name}" if mod else alias.name)
        elif (scan_strings and isinstance(node, ast.Constant)
              and isinstance(node.value, str)):
            for pattern in STRING_IMPORT_PATTERNS:
                for match in pattern.finditer(node.value):
                    for name in match.group(1).split(","):
                        names.update(_with_parents(name.strip()))
            match = STRING_SCRIPT_PATTERN.fullmatch(node.value)
            if match:
                names.update(_with_parents(match.group(1).replace("/", ".")))
    names.discard(this_module)
    return names


def build_graph(root, index):
    """{module: set of names it imports}. Unresolved names (stdlib, deleted
    files) stay in as leaves, so a deleted module still selects its importers."""
    graph = {}
    for name, rel in index.items():
        source = (root / rel).read_text(encoding="utf-8", errors="replace")
        try:
            graph[name] = imported_names(source, name, rel.endswith("__init__.py"),
                                         scan_strings=rel.startswith(f"{TESTS}/"))
        except SyntaxError:     # its importers still see it; if it is a test
            graph[name] = set()  # file, its own change selects it
    return graph


def closure(start, graph):
    """{module: parent} for everything reachable from start (parent = how)."""
    parent = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for dep in graph.get(node, ()):
            if dep not in parent:
                parent[dep] = node
                queue.append(dep)
    return parent


def chain(parent, target):
    """'test_x -> play -> chess_engine.search' from a closure's parent map."""
    path = [target]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return " -> ".join(reversed(path))


# ---- selection --------------------------------------------------------------

def select(changed, root=ROOT):
    """(test files | "all", {test file: reason}) for the changed paths."""
    index = index_modules(root)
    graph = build_graph(root, index)
    test_files = sorted(rel for rel in index.values()
                        if rel.startswith(f"{TESTS}/")
                        and Path(rel).name.startswith("test_"))
    conftest = module_name(f"{TESTS}/conftest.py")
    shared = closure(conftest, graph) if conftest in graph else {}

    changed_modules, reasons = set(), {}
    for path in sorted(set(changed)):
        if path in RUN_ALL_FILES:
            return "all", {"*": f"{path} changed"}
        if path.endswith(".py"):
            if path in test_files and (root / path).exists():
                reasons.setdefault(path, f"{path} itself changed")
            changed_modules.add(module_name(path))
            continue
        if (Path(path).suffix in IGNORED_SUFFIXES
                or path.startswith(IGNORED_PREFIXES)):
            continue
        # A data file is placed only if a test file names it; conftest naming
        # it means a shared fixture reads it.
        users = [t for t in [f"{TESTS}/conftest.py", *test_files]
                 if (root / t).exists()
                 and Path(path).name in (root / t).read_text(errors="replace")]
        if not users or f"{TESTS}/conftest.py" in users:
            return "all", {"*": f"{path} changed and cannot be placed"}
        for t in users:
            reasons.setdefault(t, f"reads {path}")

    for test in test_files:
        own = closure(module_name(test), graph)
        for mod in sorted(changed_modules):
            if mod in own:
                reasons.setdefault(test, chain(own, mod))
            elif mod in shared:
                reasons.setdefault(test, "conftest: " + chain(shared, mod))
    return sorted(reasons), reasons


# ---- git --------------------------------------------------------------------

def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout.splitlines()


def changed_files(base=None):
    """(changed paths, description). Renames count as delete + add."""
    if base:
        merge_base = _git("merge-base", base, "HEAD")[0]
        files = _git("diff", "--name-only", "--no-renames", merge_base)
        what = f"since merge-base with {base}"
    else:
        files = []
        unpushed = _git("rev-list", "HEAD", "--not", "--remotes")
        for commit in unpushed:
            files += _git("diff-tree", "--no-commit-id", "--name-only", "-r",
                          "--no-renames", "-m", "--root", commit)
        files += _git("diff", "--name-only", "--no-renames", "HEAD")
        what = f"{len(unpushed)} unpushed commit(s) + working tree"
    files += _git("ls-files", "--others", "--exclude-standard")
    return sorted(set(files)), what


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", help="diff against merge-base(BASE, HEAD)")
    parser.add_argument("--explain", action="store_true",
                        help="print why each test file was selected")
    parser.add_argument("--list", action="store_true",
                        help="print the selection and do not run pytest")
    args = parser.parse_args(argv)

    try:
        changed, what = changed_files(args.base)
        selected, reasons = select(changed)
    except (subprocess.CalledProcessError, IndexError) as exc:
        print(f"affected: cannot compute the change set ({exc}); running all")
        selected, reasons, changed, what = "all", {}, [], "unknown"

    print(f"affected: {len(changed)} changed file(s), {what}")
    if selected == "all":
        print(f"affected: running ALL tests ({reasons.get('*', 'fallback')})")
        targets = [TESTS]
    elif not selected:
        print("affected: no test can see these changes; nothing to run")
        return 0
    else:
        print(f"affected: {len(selected)} test file(s)")
        targets = selected
    if args.explain or args.list:
        for test in ([] if selected == "all" else selected):
            print(f"  {test}" + (f"   <- {reasons[test]}" if args.explain else ""))
    if args.list:
        return 0
    os.chdir(ROOT)
    return subprocess.call([sys.executable, "-m", "pytest", *targets, *passthrough])


if __name__ == "__main__":
    sys.exit(main())
