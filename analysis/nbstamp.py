"""Stamp and verify that a notebook's outputs match the source that produced them.

    python analysis/nbstamp.py stamp  <nb.ipynb>   # after a successful execution
    python analysis/nbstamp.py check  <nb.ipynb>   # exit 1 if outputs are stale
    python analysis/nbstamp.py deps   <nb.ipynb>   # dry-run: check the existing manifest
    python analysis/nbstamp.py probe  <nb.ipynb>   # manifest-free closure, to DRAFT nbdeps.json
    python analysis/nbstamp.py --test              # self-test: clean passes, dirty raises

Answers the one question a reader of a shipped notebook cannot otherwise answer:
were these outputs produced by THIS code? "This code" is the notebook's own cells
PLUS every file listed for it in the nearest `build/nbdeps.json`.

`check` reasons, in the order they are tested (first hit wins, rc 1):
  STALE        a code cell has no execution_count, or (after the stamp checks) the source or a
               manifested file changed since the stamp
  UNSTAMPED    executed but no execution_record
  UNCERTIFIED  pre-manifest record, unparseable cell, or an unmanifested local import
  STALE-ORDER  code cells' execution_counts are not strictly increasing top to bottom: a
               warm-kernel re-run of cell k left k+1.. with older outputs. Hashes cannot see
               this; the counts can. Re-run the touched cells AND everything below them.
  UNPAIRED     no jupytext partner (`metadata.jupytext.formats` absent, or the .py missing)
  UNSYNCED     the partner .py holds different cells than the .ipynb -- `jupytext --sync`
`stamp` refuses STALE-ORDER, UNPAIRED and UNSYNCED as well as the existing refusals, so
"every notebook is jupytext-paired" (CLAUDE.md) is a gate, not a sentence.

WHY A MANIFEST AND NOT A RESOLVER. The previous version inferred dependencies by
matching `import *_lib` in the notebook's own cells and walking UP the tree. Four
things defeat that, all present in this repo:

  * `source.py` -- the one place a study's live pull lives -- never matched `*_lib`.
  * `nb_lib` is reached through `sys.path.insert(0, os.path.join('explore','build'))`,
    a CHILD directory. Walking up resolved it MISSING.
  * `stamp()` wrote MISSING and `check()` compared dicts, so MISSING == MISSING PASSED.
    A notebook whose lib could not be found certified clean.
  * Imports are transitive. `source` is imported inside the libs, not the notebooks
    (`cash_runway/build/gate_lib.py:104`, `hump_lib.py:48`, `wv_lib.py:78`...), and the
    tool stopped at depth 1.

Helpers also build paths from `__file__`, from ANOTHER module's `__file__`
(`wv_lib.py:75`), and from variables. No static path evaluator covers that honestly,
so the manifest is the source of truth and the resolver is a CONSISTENCY CHECK on it:
it walks imports transitively and refuses to stamp when a repo-local module reachable
from the closure is absent from the manifest. Nothing is ever imported to decide this
-- importing is executing, and five modules in this repo write output at import (P16).
"""
import ast, hashlib, json, os, re, subprocess, sys, datetime, pathlib

import nbformat

RECORD_VERSION = 2
MANIFEST_NAME = 'nbdeps.json'
MAGIC = re.compile(r'^\s*[%!?]')
UNPARSED = []   # (where, error) for cells/files ast could not parse; callers must fail on it


def _unparsed_reset():
    UNPARSED.clear()


def _unparsed_report():
    """An unparseable cell is a HOLE in the closure, so every command fails closed on it.

    `20_factor_return_report` cell 1074 was the first real case. Returning an empty import
    set for such a cell and carrying on would quietly certify a notebook whose dependencies
    were never read -- the same shape of lie as the old MISSING == MISSING pass.
    """
    if not UNPARSED:
        return None
    return ('could not parse ' + str(len(UNPARSED)) + ' source unit(s), so the dependency '
            'closure is incomplete: ' + '; '.join(f'{w} ({e})' for w, e in UNPARSED))


# --------------------------------------------------------------------------- paths

def _repo_root(start):
    try:
        out = subprocess.run(['git', 'rev-parse', '--show-toplevel'],
                             cwd=str(pathlib.Path(start).resolve().parent),
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return pathlib.Path(out.stdout.strip())
    except Exception:
        pass
    return None


def find_manifest(nb_path):
    """Nearest `build/nbdeps.json` walking UP from the notebook.

    Nearest wins so a nested study keeps its own: net_burn's notebooks resolve to
    `cash_runway/net_burn/build/`, not `cash_runway/build/`.
    """
    d = pathlib.Path(nb_path).resolve().parent
    for base in [d, *d.parents]:
        cand = base / 'build' / MANIFEST_NAME
        if cand.is_file():
            return cand
        if base.name == 'analysis':
            break
    return None


def _rel(p, root):
    try:
        return str(pathlib.Path(p).resolve().relative_to(root))
    except ValueError:
        return str(pathlib.Path(p).resolve())


# ----------------------------------------------------------------- import resolver

def _imports(src, where):
    """Top-level module names imported by a chunk of source. AST only, never import.

    Notebook cells carry IPython magics and shell escapes, which are not Python; they
    are dropped line-wise before parsing. A cell that still will not parse is reported
    rather than skipped -- silence here would hide a dependency.
    """
    # RAW FIRST, magics only as a fallback. Stripping `^\s*[%!?]` unconditionally also blanks
    # a printf-style continuation line -- `print("...%.1f..."\n      % tuple(...))` -- which
    # orphans the open paren and made two cells of 20_factor_return_report look unparseable
    # when both are valid Python. Valid Python must never be rewritten to find its imports.
    try:
        tree = ast.parse(src)
    except SyntaxError:
        clean = '\n'.join('' if MAGIC.match(ln) else ln for ln in src.splitlines())
        try:
            tree = ast.parse(clean)
        except SyntaxError as e:
            # Cells are parsed one at a time -- concatenating them invents syntax errors that
            # exist in no cell. A cell that still will not parse is surfaced to the caller,
            # never skipped: silence would drop its imports and shrink the closure.
            UNPARSED.append((where, str(e)))
            return set()
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:                      # relative import: the package is local
                if node.module:
                    names.add(node.module.split('.')[0])
            elif node.module:
                names.add(node.module.split('.')[0])
    return names


def _local_modules(root, study_root):
    """Basenames of .py that are repo-local, so an import of them must be manifested.

    `git ls-files` for the tracked repo, plus a walk of the study root because a
    study's `build/` is routinely untracked when its notebooks are first committed.
    """
    mods = set()
    if root:
        out = subprocess.run(['git', 'ls-files', '-z', '*.py'], cwd=str(root),
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            mods |= {pathlib.Path(p).stem for p in out.stdout.split('\0') if p}
    for dirpath, dirnames, filenames in os.walk(study_root):
        dirnames[:] = [x for x in dirnames if x not in ('.git', '__pycache__', '.ipynb_checkpoints')]
        mods |= {f[:-3] for f in filenames if f.endswith('.py')}
    return mods


def resolve(nb, nb_path, deps, root, study_root):
    """Consistency check: every repo-local import reachable from the closure is manifested.

    Returns (closure, defects). `closure` is every module name seen; `defects` are the
    local ones the manifest does not cover. The manifest stays the source of truth --
    this only refuses to let it be silently incomplete.
    """
    local = _local_modules(root, study_root)
    covered = {pathlib.Path(p).stem for p in deps}
    seen, defects, closure = set(), {}, {}

    nbrel = _rel(nb_path, root or study_root)
    frontier = [(f'{nbrel} cell {i}', c.source)
                for i, c in enumerate(nb.cells) if c.cell_type == 'code']
    for p in deps:
        f = (root / p) if root else (study_root / p)
        if f.is_file() and f.suffix == '.py':
            frontier.append((p, f.read_text(errors='replace')))

    while frontier:
        where, src = frontier.pop()
        for name in sorted(_imports(src, where)):
            if name in seen:
                continue
            seen.add(name)
            if name not in local:
                continue                        # stdlib or an installed package
            closure[name] = where
            if name not in covered:
                defects[name] = where
    return closure, defects


# ------------------------------------------------------------------------- hashing

def source_sha(nb):
    h = hashlib.sha256()
    for c in nb.cells:
        if c.cell_type == 'code':
            h.update(c.source.encode()); h.update(b'\0')
    return h.hexdigest()


# ------------------------------------------------------------ pairing / execution order

def pair_status(path, nb=None):
    """('OK' | 'UNPAIRED' | 'UNSYNCED', detail). The partner is whatever `metadata.jupytext.formats`
    names (repo rule: `ipynb,py:percent`, beside the notebook).

    Cells compare as (cell_type, rstripped source): identical text as code in one file and markdown
    in the other is different executable content, so cell_type is part of the key; rstrip because
    the percent format drops a trailing newline the .ipynb may carry, and that is not drift.
    """
    import jupytext
    from jupytext.paired_paths import paired_paths
    nb = nb if nb is not None else nbformat.read(path, as_version=4)
    formats = (nb.metadata.get('jupytext') or {}).get('formats')
    if not formats:
        return 'UNPAIRED', 'no metadata.jupytext.formats -- `jupytext --set-formats ipynb,py:percent <nb>`'
    partners = [(p, f) for p, f in paired_paths(str(path), 'ipynb', formats) if f.get('extension') != '.ipynb']
    if not partners:
        return 'UNPAIRED', f'formats={formats!r} names no text partner'
    py, fmt = partners[0]
    if not os.path.exists(py):
        return 'UNPAIRED', f'metadata present but partner {py} does not exist'
    a = [(c.cell_type, c.source.rstrip()) for c in nb.cells]
    b = [(c.cell_type, c.source.rstrip()) for c in jupytext.read(py, fmt=fmt).cells]
    if len(a) != len(b):
        return 'UNSYNCED', f'.ipynb has {len(a)} cells, {py} has {len(b)} -- `jupytext --sync {path}`'
    d = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if d:
        return 'UNSYNCED', f'cells {d} differ from {py} -- `jupytext --sync {path}`'
    return 'OK', py


def order_status(nb):
    """('OK' | 'STALE-ORDER', detail). Code cells' execution_counts must strictly increase.

    A cell with count None is not judged here -- the unexecuted check owns that.
    """
    ec = [(i, c.execution_count) for i, c in enumerate(nb.cells)
          if c.cell_type == 'code' and c.execution_count is not None]
    bad = [i for (_, a), (i, b) in zip(ec, ec[1:]) if b <= a]
    if bad:
        return 'STALE-ORDER', (f'cells {bad} carry an execution_count <= the code cell above them; '
                               f'their outputs predate the cells they depend on. Re-run them and everything below')
    return 'OK', ''


def dep_shas(deps, root, study_root):
    """sha256 per manifested path. A path that does not exist is MISSING.

    MISSING is returned, not skipped, and both stamp() and check() treat it as fatal --
    the old tool recorded MISSING on both sides and compared them equal, which is how a
    notebook with an unresolvable lib certified clean.
    """
    out = {}
    for p in sorted(deps):
        f = (root / p) if root else (study_root / p)
        out[p] = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else 'MISSING'
    return out


def load_deps(nb_path):
    """(manifest path, dep list, study root). Raises if the notebook is not manifested."""
    man = find_manifest(nb_path)
    if man is None:
        raise SystemExit(
            f'REFUSING: no build/{MANIFEST_NAME} found above {nb_path}. Every stamped '
            f'notebook needs an explicit dependency manifest; write one for this study.')
    study_root = man.parent.parent
    root = _repo_root(nb_path)
    try:
        mapping = json.loads(man.read_text())
    except json.JSONDecodeError as e:
        raise SystemExit(f'REFUSING: {man} is not valid JSON: {e}')
    key = _rel(nb_path, root) if root else str(pathlib.Path(nb_path).resolve().relative_to(study_root))
    if key not in mapping:
        raise SystemExit(f'REFUSING: {key} is not listed in {man}. '
                         f'Listed: {", ".join(sorted(mapping)) or "(none)"}')
    deps = sorted(set(mapping[key]) | {_rel(man, root) if root else str(man)})
    return man, deps, study_root, root


def _git_sha():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                              capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------- stamp

def stamp(path):
    nb = nbformat.read(path, as_version=4)
    unexec = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and c.execution_count is None]
    if unexec:
        raise SystemExit(f'REFUSING to stamp {path}: cells {unexec} are unexecuted')
    order, why = order_status(nb)
    if order != 'OK':
        raise SystemExit(f'REFUSING to stamp {path}: {order} -- {why}')
    pair, why = pair_status(path, nb)
    if pair != 'OK':
        raise SystemExit(f'REFUSING to stamp {path}: {pair} -- {why}')

    _unparsed_reset()
    man, deps, study_root, root = load_deps(path)
    shas = dep_shas(deps, root, study_root)
    missing = [p for p, s in shas.items() if s == 'MISSING']
    if missing:
        raise SystemExit(f'REFUSING to stamp {path}: manifested file(s) do not exist: '
                         f'{", ".join(missing)}')
    closure, defects = resolve(nb, path, deps, root, study_root)
    bad = _unparsed_report()
    if bad:
        raise SystemExit(f'REFUSING to stamp {path}: {bad}')
    if defects:
        raise SystemExit(
            f'REFUSING to stamp {path}: repo-local module(s) reachable from the closure but '
            f'absent from {man}: ' + '; '.join(f'{k} (imported by {v})' for k, v in sorted(defects.items())))

    nb.metadata['execution_record'] = {
        'record_version': RECORD_VERSION,
        'source_sha256': source_sha(nb),
        'manifest': _rel(man, root) if root else str(man),
        'deps_sha256': shas,
        # When this binding was RECORDED, which is not necessarily when the notebook ran:
        # stamping an already-executed notebook is legitimate (a format migration, say), and
        # nbformat carries no trustworthy execution wall-clock to copy instead.
        'stamped_utc': datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds'),
        'git_sha': _git_sha(),
        'n_code_cells': sum(1 for c in nb.cells if c.cell_type == 'code'),
        'n_figures': sum(1 for c in nb.cells if c.cell_type == 'code'
                         for o in c.get('outputs', []) if 'image/png' in o.get('data', {})),
    }
    nbformat.write(nb, path)
    print(f'stamped {path}: {len(shas)} dep(s), {len(closure)} local module(s) in closure')
    return 0


def _when(rec):
    """Stamp time. Pre-rename records called it executed_utc; read both."""
    return rec.get('stamped_utc') or rec.get('executed_utc') or 'unknown'


def check(path):
    nb = nbformat.read(path, as_version=4)
    _unparsed_reset()
    code = [c for c in nb.cells if c.cell_type == 'code']
    unexec = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and c.execution_count is None]
    rec = nb.metadata.get('execution_record')
    if unexec:
        print(f'STALE {path}: {len(unexec)} unexecuted cell(s) {unexec}'); return 1
    if not rec:
        print(f'UNSTAMPED {path}: {len(code)} executed cells but no execution_record -- '
              f'cannot prove these outputs came from this code'); return 1
    if rec.get('record_version', 1) < RECORD_VERSION:
        print(f'UNCERTIFIED {path}: stamped {_when(rec)} by the pre-manifest tool, which '
              f'resolved dependencies by guessing and recorded MISSING as a pass. That record '
              f'cannot be upgraded in place -- what it hashed is unknown. Re-execute and '
              f're-stamp to certify.'); return 1

    order, why = order_status(nb)
    if order != 'OK':
        print(f'{order} {path}: {why} (stamped {_when(rec)}).'); return 1
    pair, why = pair_status(path, nb)
    if pair != 'OK':
        print(f'{pair} {path}: {why}'); return 1

    now = source_sha(nb)
    if now != rec['source_sha256']:
        print(f'STALE {path}: source has changed since it was stamped '
              f'({rec["source_sha256"][:12]} -> {now[:12]}, stamped {_when(rec)}). '
              f'Outputs were produced by different code.'); return 1

    try:
        man, deps, study_root, root = load_deps(path)
    except SystemExit as e:
        print(f'UNCERTIFIED {path}: {e}'); return 1

    want = rec.get('deps_sha256', {})
    have = dep_shas(deps, root, study_root)
    missing = [p for p, s in have.items() if s == 'MISSING']
    if missing:
        print(f'STALE {path}: manifested file(s) no longer exist: {", ".join(missing)} '
              f'(stamped {_when(rec)}). The code that produced these outputs is gone.'); return 1
    if want != have:
        drift = ([f'{k} changed' for k in want if k in have and want[k] != have[k]]
                 + [f'{k} added to the manifest' for k in have if k not in want]
                 + [f'{k} removed from the manifest' for k in want if k not in have])
        print(f'STALE {path}: {"; ".join(drift)} since it was stamped {_when(rec)}. '
              f'Cell sources match, but the code that produced these figures does not.'); return 1

    closure, defects = resolve(nb, path, deps, root, study_root)
    bad = _unparsed_report()
    if bad:
        print(f'UNCERTIFIED {path}: {bad}'); return 1
    if defects:
        print(f'UNCERTIFIED {path}: repo-local module(s) reachable from the closure but absent '
              f'from {man}: ' + '; '.join(f'{k} (imported by {v})' for k, v in sorted(defects.items()))
              + '. The stamp covers less than the notebook runs.'); return 1

    print(f'OK {path}: outputs match source, stamped {_when(rec)} '
          f'({rec["n_code_cells"]} cells, {rec["n_figures"]} figures, {len(have)} deps)'); return 0


def probe_cmd(path):
    """Manifest-free closure, for DRAFTING a study's nbdeps.json and for auditing the resolver.

    `deps` checks an existing manifest. `probe` runs before one exists: it follows repo-local
    imports transitively by locating each name's file, and prints what it could not resolve.
    A name it can neither classify as local nor find a file for is a defect in this tool, not
    a finding about the notebook. Locating is by filename search only -- nothing is imported.
    """
    _unparsed_reset()
    nb = nbformat.read(path, as_version=4)
    root = _repo_root(path)
    d = pathlib.Path(path).resolve().parent
    study_root = next((b for b in [d, *d.parents] if (b / 'build').is_dir()), d)
    stop = next((b for b in [d, *d.parents] if b.name == 'analysis'), study_root)

    # SEARCH PATH, ordered, mirroring how these notebooks actually reach their helpers:
    # the notebook's own directory and its build/, then each ancestor's up to analysis/,
    # then any build/ inside the study subtree (net_burn/01 reaches explore/build/nb_lib
    # through a sys.path.insert into a CHILD). Rank is the index here -- a name found at
    # rank 0 beats one at rank 3, and two candidates at the SAME rank are unresolvable.
    searchdirs = []
    for base in [d, *d.parents]:
        searchdirs += [base, base / 'build']
        if base == stop:
            break
    for dirpath, dirnames, _ in os.walk(study_root):
        dirnames[:] = [x for x in dirnames if x not in ('.git', '__pycache__', '.ipynb_checkpoints')]
        if pathlib.Path(dirpath).name == 'build':
            searchdirs.append(pathlib.Path(dirpath))
    rank = {}
    for i, sd in enumerate(searchdirs):
        rank.setdefault(sd.resolve(), i)

    index = {}
    if root:
        out = subprocess.run(['git', 'ls-files', '-z', '*.py'], cwd=str(root),
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            for p in out.stdout.split('\0'):
                if p:
                    index.setdefault(pathlib.Path(p).stem, []).append(p)
    # Untracked helpers matter as much as tracked ones -- cash_runway/build/{gate_lib,source}.py
    # are untracked today and are exactly what net_burn's notebooks import.
    for sd in {s.resolve() for s in searchdirs}:
        if sd.is_dir():
            for f in sorted(sd.iterdir()):
                if f.suffix == '.py' and f.is_file():
                    index.setdefault(f.stem, []).append(_rel(f, root) if root else str(f))
    for k in index:
        index[k] = sorted(set(index[k]))

    def pick_one(cands):
        """The reachable candidate, or None when it is genuinely undecidable.

        Eight files in this repo are named gate_lib.py and eight source.py. Which one a
        notebook gets is decided by sys.path at runtime, which no static tool can know --
        so where the search path does not single one out, this REFUSES rather than guessing.
        A wrong guess here would be copied into nbdeps.json and silently certified forever.
        """
        scored = []
        for c in cands:
            p = ((root / c) if root else pathlib.Path(c)).resolve().parent
            if p in rank:
                scored.append((rank[p], c))
        if not scored:
            return None, 'no candidate on the notebook\'s search path'
        best = min(s[0] for s in scored)
        tied = [c for r, c in scored if r == best]
        if len(tied) > 1:
            return None, 'tie at the same search-path rank: ' + ', '.join(tied)
        return tied[0], None

    seen, resolved, ambiguous, external = set(), {}, {}, set()
    unresolved = {}
    frontier = [(f'cell {i}', c.source)
                for i, c in enumerate(nb.cells) if c.cell_type == 'code']
    while frontier:
        where, src = frontier.pop()
        for name in sorted(_imports(src, where)):
            if name in seen:
                continue
            seen.add(name)
            cands = index.get(name)
            if not cands:
                external.add(name)
                continue
            pick, why = pick_one(cands)
            if pick is None:
                unresolved[name] = (why, where, cands)
                continue
            resolved[name] = (pick, where)
            if len(cands) > 1:
                ambiguous[name] = (pick, cands)
            f = (root / pick) if root else pathlib.Path(pick)
            if f.is_file():
                frontier.append((pick, f.read_text(errors='replace')))

    print(f'{path}')
    print(f'  study root: {_rel(study_root, root) if root else study_root}')
    print(f'  repo-local closure ({len(resolved)}) -- the draft nbdeps.json entry:')
    for name, (pick, where) in sorted(resolved.items()):
        print(f'    {pick:70s} <- imported by {where}')
    if ambiguous:
        print(f'  disambiguated by search-path rank ({len(ambiguous)}) -- CONFIRM each by hand:')
        for name, (pick, cands) in sorted(ambiguous.items()):
            print(f'    {name}: chose {pick}  (out of {len(cands)} files with that name)')
    if unresolved:
        print(f'  UNRESOLVED ({len(unresolved)}) -- this tool refuses to guess; '
              f'resolve by hand in nbdeps.json:')
        for name, (why, where, cands) in sorted(unresolved.items()):
            print(f'    {name} (imported by {where}): {why}')
    print(f'  classified external ({len(external)}): {", ".join(sorted(external))}')
    print('  draft manifest value:')
    print('    ' + json.dumps(sorted(p for p, _ in resolved.values()), indent=6).replace('\n', '\n    '))
    bad = _unparsed_report()
    if bad:
        print(f'  UNPARSED: {bad}')
    if unresolved or bad:
        print('  rc 1: the draft above is INCOMPLETE')
        return 1
    return 0


def deps_cmd(path):
    """Dry-run the resolver and print the closure. Read-only; changes nothing."""
    _unparsed_reset()
    nb = nbformat.read(path, as_version=4)
    man, deps, study_root, root = load_deps(path)
    shas = dep_shas(deps, root, study_root)
    closure, defects = resolve(nb, path, deps, root, study_root)
    print(f'{path}')
    print(f'  manifest: {_rel(man, root) if root else man}')
    print(f'  manifested deps ({len(deps)}):')
    for p in deps:
        print(f'    {"MISSING  " if shas[p] == "MISSING" else shas[p][:12] + "  "}{p}')
    print(f'  local modules in closure ({len(closure)}):')
    for name, where in sorted(closure.items()):
        print(f'    {name:24s} <- {where}')
    bad = _unparsed_report()
    if bad:
        print(f'  UNPARSED: {bad}')
    if defects:
        print(f'  DEFECTS ({len(defects)}): ' + '; '.join(f'{k} via {v}' for k, v in sorted(defects.items())))
    missing = sorted(p for p in deps if shas[p] == 'MISSING')
    if missing:
        # `stamp` refuses on this; `deps` is the pre-run dry run, so it must fail here too, not
        # merely print the word. Found 2026-09-22 by a merge_cleanup review; it returned 0.
        print(f'  MISSING ({len(missing)}): ' + ', '.join(missing))
    if defects or bad or missing:
        return 1
    print('  no defects: every repo-local import is manifested and present')
    return 0


# ------------------------------------------------------------------------ selftest

def selftest():
    """A check that cannot fail is decoration. Prove this one passes clean and raises dirty."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        d = pathlib.Path(d)
        subprocess.run(['git', 'init', '-q'], cwd=str(d), check=True)
        study = d / 'analysis' / 'demo'
        (study / 'build').mkdir(parents=True)
        nbp = str(study / 'x.ipynb')
        lib = study / 'build' / 'x_lib.py'
        src = study / 'build' / 'source.py'
        man = study / 'build' / MANIFEST_NAME

        # source.py is imported by the LIB, not the notebook -- the depth-1 blind spot.
        src.write_text('KEY = 1\n')
        lib.write_text('import source\n\ndef fig(): return source.KEY\n')
        man.write_text(json.dumps({'analysis/demo/x.ipynb':
                                   ['analysis/demo/build/x_lib.py', 'analysis/demo/build/source.py']},
                                  indent=2) + '\n')

        nb = nbformat.v4.new_notebook()
        c = nbformat.v4.new_code_cell('import x_lib; x_lib.fig()')
        c.execution_count = 1
        c.outputs = [nbformat.v4.new_output('stream', name='stdout', text='1')]
        nb.cells = [c]

        import jupytext
        pyp = str(study / 'x.py')

        def write_pair(nb):
            """Write both sides of the pair. Every cell edit below goes through here, so the
            pair gate stays quiet and the gate under test is the one that fires."""
            nb.metadata['jupytext'] = {'formats': 'ipynb,py:percent'}
            nbformat.write(nb, nbp)
            jupytext.write(nb, pyp, fmt='py:percent')

        write_pair(nb)

        ok = True
        import contextlib, io

        def want(label, expect, fn, says=None):
            """`says` pins the REASON, not just the rc.

            Several of these cases can return 1 for a reason other than the one under test --
            (b) fires the lib-hash gate before the resolver ever runs -- and a test that only
            reads the exit code cannot tell the two apart. Where the distinction matters, the
            expected substring is asserted too.
            """
            nonlocal ok
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf):
                    got = fn()
            except SystemExit as e:
                got = 'REFUSED'
                buf.write(str(e))
            out = buf.getvalue()
            print(out, end='' if out.endswith('\n') or not out else '\n')
            hit = (got == expect) and (says is None or says in out)
            ok &= hit
            why = '' if says is None else f' [must say "{says}"{"" if says in out else " -- NOT SAID"}]'
            print(f'  [{"PASS" if hit else "FAIL"}] {label}: expected {expect}, got {got}{why}')

        stamp(nbp)
        want('clean notebook + clean closure', 0, lambda: check(nbp))

        # (a) a manifested file that ONLY a lib imports is edited -> rc 1
        src.write_text('KEY = 2\n')
        want('(a) source.py edited, imported only by the lib', 1, lambda: check(nbp))
        src.write_text('KEY = 1\n')
        want('    source.py reverted', 0, lambda: check(nbp))

        lib.write_text('import source\n\ndef fig(): return source.KEY + 1\n')
        want('lib edited, cells untouched', 1, lambda: check(nbp))
        lib.write_text('import source\n\ndef fig(): return source.KEY\n')
        want('    lib reverted', 0, lambda: check(nbp))

        nb = nbformat.read(nbp, as_version=4); orig = nb.cells[0].source
        nb.cells[0].source = orig + '  # edit'; write_pair(nb)
        want('cell edited', 1, lambda: check(nbp))
        nb.cells[0].source = orig; write_pair(nb)
        want('    cell reverted', 0, lambda: check(nbp))

        # (b) a local module imported by a listed lib but ABSENT from the manifest
        helper = study / 'build' / 'extra_helper.py'
        helper.write_text('VAL = 3\n')
        lib.write_text('import source, extra_helper\n\ndef fig(): return source.KEY\n')
        want('(b) unmanifested local import -> stamp refuses', 'REFUSED', lambda: stamp(nbp),
             says='extra_helper')
        # Isolate the resolver. Editing the lib also moves its hash, and the hash gate runs
        # first -- so a bare rc 1 here would prove the wrong gate. Forge a record that agrees
        # with the CURRENT bytes; then the only thing left that can fail is the resolver.
        nb = nbformat.read(nbp, as_version=4)
        _m, _d, _sr, _rt = load_deps(nbp)
        nb.metadata['execution_record'] = {
            'record_version': RECORD_VERSION,
            'source_sha256': source_sha(nb),
            'manifest': _rel(_m, _rt) if _rt else str(_m),
            'deps_sha256': dep_shas(_d, _rt, _sr),
            'stamped_utc': '2026-01-01T00:00:00+00:00',
            'git_sha': None, 'n_code_cells': 1, 'n_figures': 0,
        }
        write_pair(nb)
        want('(b) unmanifested local import, hashes all current -> resolver alone fails it',
             1, lambda: check(nbp), says='absent from')
        helper.unlink()
        lib.write_text('import source\n\ndef fig(): return source.KEY\n')
        stamp(nbp)
        want('    helper removed, re-stamped', 0, lambda: check(nbp))

        # (c) a manifested file deleted -> MISSING
        src.unlink()
        want('(c) manifested file deleted -> check rc 1 MISSING', 1, lambda: check(nbp))
        want('(c) manifested file deleted -> stamp refuses', 'REFUSED', lambda: stamp(nbp))
        src.write_text('KEY = 1\n')
        want('    restored', 0, lambda: check(nbp))

        # (d) an old-format record -> UNCERTIFIED, and it must NOT be rescued by matching hashes
        nb = nbformat.read(nbp, as_version=4)
        nb.metadata['execution_record'] = {
            'source_sha256': source_sha(nb),
            'lib_sha256': {'build/x_lib.py': 'MISSING'},
            'executed_utc': '2026-01-01T00:00:00+00:00',
            'n_code_cells': 1, 'n_figures': 0,
        }
        write_pair(nb)
        want('(d) pre-manifest record -> UNCERTIFIED rc 1', 1, lambda: check(nbp))

        # and the old blind spot itself: MISSING == MISSING must never pass again
        stamp(nbp)
        want('    re-stamped under v2', 0, lambda: check(nbp))

        # (e) printf-style continuation. Valid Python whose second line starts with `%`.
        # Stripping magics unconditionally blanked it, orphaned the paren, and made the cell
        # look unparseable -- which would have dropped its import from the closure.
        nb = nbformat.read(nbp, as_version=4)
        nb.cells[0].source = ('import x_lib\n'
                              'print("%.1f"\n'
                              '      % float(x_lib.fig()))')
        write_pair(nb)
        _unparsed_reset()
        want('(e) printf continuation is valid Python -> import still seen', {'x_lib'},
             lambda: _imports(nb.cells[0].source, 'cell 0'))
        want('(e) ...and nothing was recorded unparseable', None, lambda: _unparsed_report())
        stamp(nbp)
        want('(e) stamps and checks clean', 0, lambda: check(nbp))

        # (f) a genuinely unparseable cell must FAIL CLOSED, not silently contribute nothing
        nb = nbformat.read(nbp, as_version=4)
        nb.cells[0].source = 'import x_lib\ndef broken(  :\n'
        nb.cells[0].execution_count = 1
        write_pair(nb)
        want('(f) unparseable cell -> stamp refuses', 'REFUSED', lambda: stamp(nbp),
             says='could not parse')
        # Isolate again: editing the cell also moves source_sha256, and that gate runs first.
        # Forge a record agreeing with the current bytes so only the parse failure can fire.
        nb = nbformat.read(nbp, as_version=4)
        _m, _d, _sr, _rt = load_deps(nbp)
        nb.metadata['execution_record'] = {
            'record_version': RECORD_VERSION,
            'source_sha256': source_sha(nb),
            'manifest': _rel(_m, _rt) if _rt else str(_m),
            'deps_sha256': dep_shas(_d, _rt, _sr),
            'stamped_utc': '2026-01-01T00:00:00+00:00',
            'git_sha': None, 'n_code_cells': 1, 'n_figures': 0,
        }
        write_pair(nb)
        want('(f) unparseable cell, hashes all current -> parse gate alone fails it',
             1, lambda: check(nbp), says='could not parse')

        # (g) `deps` is the pre-run dry run: it must fail on a MISSING manifested file, not just
        # print it. Restore a clean notebook first so only the missing file can fire.
        nb = nbformat.read(nbp, as_version=4)
        nb.cells[0].source = 'import x_lib; x_lib.fig()'
        nb.cells[0].execution_count = 1
        write_pair(nb)
        stamp(nbp)
        want('(g) deps on a clean study', 0, lambda: deps_cmd(nbp))
        src.unlink()
        want('(g) manifested file deleted -> deps rc 1, says MISSING', 1, lambda: deps_cmd(nbp),
             says='MISSING (1)')
        src.write_text('KEY = 1\n')
        want('    restored -> deps rc 0', 0, lambda: deps_cmd(nbp))

        # (h) UNSYNCED, both directions. The .ipynb edited alone (the Jupyter-MCP path) and the
        # .py edited alone (the Edit-tool path) must both fail BEFORE the hash gate -- the hash
        # would also move on the first path, so the reason is pinned.
        nb = nbformat.read(nbp, as_version=4); orig = nb.cells[0].source
        nb.cells[0].source = orig + '  # ipynb-only edit'; nbformat.write(nb, nbp)
        want('(h) .ipynb edited, .py not synced -> UNSYNCED', 1, lambda: check(nbp), says='UNSYNCED')
        want('(h) ...and stamp refuses', 'REFUSED', lambda: stamp(nbp), says='UNSYNCED')
        nb.cells[0].source = orig; write_pair(nb); stamp(nbp)
        want('    synced, re-stamped', 0, lambda: check(nbp))
        nb = nbformat.read(nbp, as_version=4)   # pick up the fresh execution_record
        pathlib.Path(pyp).write_text(pathlib.Path(pyp).read_text().replace('x_lib.fig()', 'x_lib.fig()  # py-only edit'))
        want('(h) .py edited, .ipynb not synced -> UNSYNCED', 1, lambda: check(nbp), says='UNSYNCED')
        write_pair(nb)
        want('    synced', 0, lambda: check(nbp))

        # (i) UNPAIRED: metadata gone, and metadata present but the partner file gone.
        nb = nbformat.read(nbp, as_version=4)
        del nb.metadata['jupytext']; nbformat.write(nb, nbp)
        want('(i) no jupytext metadata -> UNPAIRED', 1, lambda: check(nbp), says='UNPAIRED')
        want('(i) ...and stamp refuses', 'REFUSED', lambda: stamp(nbp), says='UNPAIRED')
        write_pair(nb)
        os.remove(pyp)
        want('(i) metadata present, .py missing -> UNPAIRED', 1, lambda: check(nbp), says='does not exist')
        write_pair(nb)
        want('    partner restored', 0, lambda: check(nbp))

        # (j) same text, different cell type: the .py says markdown where the .ipynb says code.
        # Comparing sources alone would call this OK; it is not the same executable content.
        md = nbformat.v4.new_notebook(); md.cells = [nbformat.v4.new_markdown_cell(nb.cells[0].source)]
        jupytext.write(md, pyp, fmt='py:percent')
        want('(j) identical text, code vs markdown -> UNSYNCED', 1, lambda: check(nbp), says='UNSYNCED')
        write_pair(nb)
        want('    restored', 0, lambda: check(nbp))

        # (k) STALE-ORDER: a second cell whose count is LOWER than the first's -- cell 0 was
        # re-run after cell 1, so cell 1's output predates its input. Before the hash gate.
        nb = nbformat.read(nbp, as_version=4)
        c2 = nbformat.v4.new_code_cell('print(x_lib.fig())'); c2.execution_count = 1
        nb.cells[0].execution_count = 2; nb.cells.append(c2); write_pair(nb)
        want('(k) execution counts 2,1 -> STALE-ORDER', 1, lambda: check(nbp), says='STALE-ORDER')
        want('(k) ...and stamp refuses', 'REFUSED', lambda: stamp(nbp), says='STALE-ORDER')
        nb.cells[0].execution_count = 1; nb.cells[1].execution_count = 2; write_pair(nb); stamp(nbp)
        want('    counts 1,2 -> stamps and checks clean', 0, lambda: check(nbp))

        print('nbstamp selftest:', 'OK' if ok else 'FAILED')
        return 0 if ok else 1


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1] == '--test':
        sys.exit(selftest())
    if len(sys.argv) < 3 or sys.argv[1] not in ('stamp', 'check', 'deps', 'probe'):
        raise SystemExit(__doc__)
    fn = {'stamp': stamp, 'check': check, 'deps': deps_cmd, 'probe': probe_cmd}[sys.argv[1]]
    rc = 0
    for p in sys.argv[2:]:
        rc |= (fn(p) or 0)
    sys.exit(rc)
