"""G2 of tasks/todo_lockstep_driver.md §4: the shared lockstep driver
(chess_engine/search/lockstep.py) plays exactly what the two loops it
replaced played, with the REAL batched evaluator (no stub), on CPU.

`run` plays every case below from two checkouts (git checkouts or git-archive
snapshots with .source_rev): the base (before the refactor) and the candidate
(after). Each case is the production CLI in a subprocess with cwd and
PYTHONPATH set to the checkout, all runs at once (each one thread):

  selfplay_B8, selfplay_B64   python -m chess_engine.selfplay_gen --games 32
      --chunk 32 --workers 1 --seed 5 --device cpu --lockstep on
      --lockstep-games B (every other argument its default)
      -> part_00000.npz bytes and meta.json batch_hist
  arena_{off,reuse_a}_B{8,64}  python match.py --model-a <a> --model-b <b>
      --engine mcts --games 16 --seed 0 --device cpu --workers 1 --lockstep on
      --lockstep-games B [--tree-reuse-a on]
      -> --results-json bytes and --summary-json batch_hist

A case passes only when both runs exit 0, its outputs exist, the output
bytes and the batch histograms are identical, the histogram is non-empty, the
output is not vacuous (the self-play part's stats count every game and it
holds at least one position; the arena file lists every game), and the
imported modules came from the given checkout. The run refuses (exit 1, no
games played) unless both revisions resolve to commits in this tool's
repository, the base is BASE_REV (the plan's "before"), the two differ in
path and commit, and in each checkout every Python source the runs can
import (top-level *.py and chess_engine/**.py) has exactly the bytes of its
revision, with no extra file there: a checkout with uncommitted edits fails. Writes <out_json> (one row per case: revisions, model sha256,
command, sha256 of both outputs, both histograms, the checks) and prints one
summary line. Exit 0 pass / 1 any difference or failure.

Usage (from any directory; the tool imports nothing from the checkouts):
    python bench/batched_mcts/gate_driver_refactor.py run <model_a> <model_b> \\
        <base checkout> <cand checkout> <work dir (must not exist)> <out_json>
    python bench/batched_mcts/gate_driver_refactor.py --test   # compare's self-test
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

PY = sys.executable
SELFPLAY_GAMES, ARENA_GAMES = 32, 16
BASE_REV = "1c66d56"  # tasks/todo_lockstep_driver.md §4: the "before" revision


def cases(model_a, model_b):
    """{name: (kind, argv after the interpreter)}; "{d}" in argv stands for the
    run dir, where the outputs land (read_run knows their names per kind)."""
    out = {}
    for b in (8, 64):
        out[f"selfplay_B{b}"] = ("selfplay", [
            "-m", "chess_engine.selfplay_gen", "--model", model_a, "--out-dir", "{d}/sp",
            "--games", str(SELFPLAY_GAMES), "--chunk", str(SELFPLAY_GAMES), "--workers", "1",
            "--seed", "5", "--device", "cpu", "--lockstep", "on", "--lockstep-games", str(b)])
        for arm, extra in (("off", ["--tree-reuse", "off"]),
                           ("reuse_a", ["--tree-reuse", "off", "--tree-reuse-a", "on"])):
            out[f"arena_{arm}_B{b}"] = ("arena", [
                "match.py", "--model-a", model_a, "--model-b", model_b, "--engine", "mcts",
                "--games", str(ARENA_GAMES), "--seed", "0", "--device", "cpu",
                "--workers", "1", "--lockstep", "on", "--lockstep-games", str(b), *extra,
                "--results-json", "{d}/results.json", "--summary-json", "{d}/summary.json"])
    return out


PROBE = ("import json, sys; import chess_engine.selfplay_gen as s, match as m, "
         "chess_engine.inference as i; json.dump([s.__file__, m.__file__, i.__file__], sys.stdout)")


def _sha(data):
    return hashlib.sha256(data).hexdigest()[:16]


def _rev(checkout):
    p = os.path.join(checkout, ".source_rev")
    if os.path.exists(p):
        return open(p).read().strip()
    return subprocess.run(["git", "-C", checkout, "rev-parse", "--short", "HEAD"],
                          capture_output=True, text=True).stdout.strip() or "unknown"


HERE = os.path.dirname(os.path.abspath(__file__))


def _top():
    return subprocess.run(["git", "-C", HERE, "rev-parse", "--show-toplevel"],
                          capture_output=True, text=True).stdout.strip()


def _git(*args):
    """git in this tool's repository, paths relative to its top level."""
    return subprocess.run(["git", "-C", _top(), *args], capture_output=True, text=True)


def resolve(rev):
    """Full commit hash of `rev` in this tool's repository, or None."""
    p = _git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    return p.stdout.strip() if p.returncode == 0 and p.stdout.strip() else None


def _importable(path):
    return path.endswith(".py") and ("/" not in path or path.startswith("chess_engine/"))


def source_mismatch(checkout, commit):
    """Importable sources of `checkout` that differ from `commit`: changed,
    missing or extra paths (sorted), [] when the checkout is that commit."""
    tree = {}
    for line in _git("ls-tree", "-r", commit).stdout.splitlines():
        meta, path = line.split("\t", 1)
        if _importable(path):
            tree[path] = meta.split()[2]
    on_disk = [f for f in os.listdir(checkout) if _importable(f)]
    for root, dirs, files in os.walk(os.path.join(checkout, "chess_engine")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        on_disk += [os.path.relpath(os.path.join(root, f), checkout) for f in files
                    if f.endswith(".py")]
    bad = sorted(set(tree) ^ set(on_disk))
    common = sorted(set(tree) & set(on_disk))
    hashes = subprocess.run(
        ["git", "hash-object", "--stdin-paths"], input="\n".join(
            os.path.join(checkout, f) for f in common), capture_output=True,
        text=True).stdout.split()
    bad += [f for f, h in zip(common, hashes) if h != tree[f]]
    return sorted(bad) if len(hashes) == len(common) else ["<hash-object failed>"]


def refusal(same_path, commits, mismatches):
    """Why the two checkouts cannot be the before/after pair, or None.
    commits: {"base"/"cand": full hash or None}; mismatches: {arm: [paths]}."""
    if None in commits.values():
        return f"a revision does not resolve to a commit here ({commits})"
    if commits["base"] != resolve(BASE_REV):
        return f"base checkout is {commits['base']}, not {BASE_REV}"
    if same_path or commits["base"] == commits["cand"]:
        return f"base and candidate are the same checkout or commit ({commits})"
    for arm, bad in mismatches.items():
        if bad:
            return f"{arm} checkout differs from its revision: {bad[:5]}"
    return None


def read_run(kind, d, exit_code, modules, checkout):
    """One run's evidence: {exit, bytes (or None), hist (or None), n_games, from_checkout}."""
    row = {"exit": exit_code, "bytes": None, "hist": None, "n_games": 0, "positions": None,
           "from_checkout": bool(modules) and all(
               os.path.realpath(f).startswith(os.path.realpath(checkout) + os.sep)
               for f in modules)}
    try:
        if kind == "selfplay":
            part = os.path.join(d, "sp", "part_00000.npz")
            row["bytes"] = open(part, "rb").read()
            meta = json.load(open(os.path.join(d, "sp", "meta.json")))
            row["hist"] = meta.get("batch_hist")
            row["n_games"] = sum(meta.get(k, 0) for k in ("games_kept", "capped"))
            row["positions"] = meta.get("positions", 0)
        else:
            row["bytes"] = open(os.path.join(d, "results.json"), "rb").read()
            row["hist"] = json.load(open(os.path.join(d, "summary.json")))["batch_hist"]
            row["n_games"] = len(json.loads(row["bytes"]))
    except (OSError, ValueError, KeyError):
        pass
    return row


def compare_case(kind, base, cand):
    """Checks for one case from read_run rows of the base and candidate runs."""
    want = SELFPLAY_GAMES if kind == "selfplay" else ARENA_GAMES
    checks = {"exit_0": base["exit"] == cand["exit"] == 0,
              "outputs_exist": base["bytes"] is not None and cand["bytes"] is not None,
              "bytes_equal": base["bytes"] is not None and base["bytes"] == cand["bytes"],
              "hist_equal": bool(base["hist"]) and base["hist"] == cand["hist"],
              "all_games": base["n_games"] == cand["n_games"] == want,
              "positions": kind != "selfplay" or min(base["positions"] or 0,
                                                     cand["positions"] or 0) > 0,
              "from_checkout": base["from_checkout"] and cand["from_checkout"]}
    return all(checks.values()), checks


def run(model_a, model_b, base, cand, work, out_json):
    # absolute: the children run with cwd = a checkout
    model_a, model_b, base, cand, work, out_json = map(
        os.path.abspath, (model_a, model_b, base, cand, work, out_json))
    revs = {"base": _rev(base), "cand": _rev(cand)}
    commits = {arm: resolve(r) for arm, r in revs.items()}
    mismatches = {arm: source_mismatch(co, commits[arm]) if commits[arm] else []
                  for arm, co in (("base", base), ("cand", cand))}
    why = refusal(os.path.realpath(base) == os.path.realpath(cand), commits, mismatches)
    if why:
        print(f"gate_driver_refactor: {why}", file=sys.stderr)
        return 1
    os.makedirs(work)  # refuses an existing dir: no stale outputs
    modules = {}
    for arm, checkout in (("base", base), ("cand", cand)):
        env = dict(os.environ, PYTHONPATH=checkout)
        p = subprocess.run([PY, "-c", PROBE], cwd=checkout, env=env, capture_output=True,
                           text=True)
        modules[arm] = json.loads(p.stdout) if p.returncode == 0 else []
    procs = {}
    for name, (kind, argv) in cases(model_a, model_b).items():
        for arm, checkout in (("base", base), ("cand", cand)):
            d = os.path.join(work, name, arm)
            os.makedirs(d)
            args = [PY] + [a.replace("{d}", d) for a in argv]
            log = open(os.path.join(d, "run.log"), "w")
            env = dict(os.environ, PYTHONPATH=checkout)
            procs[name, arm] = (subprocess.Popen(args, cwd=checkout, env=env, stdout=log,
                                                 stderr=subprocess.STDOUT), d, log)
    exits = {}
    for key, (p, _, log) in procs.items():
        exits[key] = p.wait()
        log.close()
    rows, ok = {}, True
    for name, (kind, argv) in cases(model_a, model_b).items():
        got = {arm: read_run(kind, procs[name, arm][1], exits[name, arm], modules[arm],
                             checkout)
               for arm, checkout in (("base", base), ("cand", cand))}
        passed, checks = compare_case(kind, got["base"], got["cand"])
        ok &= passed
        rows[name] = {"identical": passed, "checks": checks,
                      "command": " ".join(a.replace("{d}", "<run dir>") for a in argv),
                      "sha256": {arm: _sha(r["bytes"]) if r["bytes"] is not None else None
                                 for arm, r in got.items()},
                      "bytes": len(got["cand"]["bytes"] or b""),
                      "games": {arm: r["n_games"] for arm, r in got.items()},
                      "positions": {arm: r["positions"] for arm, r in got.items()},
                      "batch_hist": {arm: r["hist"] for arm, r in got.items()},
                      "exit": {arm: r["exit"] for arm, r in got.items()}}
    summary = {"gate": "G2_driver_refactor", "identical": ok, "source_rev": revs,
               "commits": commits, "sources_match_commits": True,
               "models": {"a": [model_a, _sha(open(model_a, "rb").read())],
                          "b": [model_b, _sha(open(model_b, "rb").read())]},
               "python": PY, "modules": modules, "cases": rows}
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({"gate": summary["gate"], "identical": ok, "source_rev": revs,
                      "cases": {k: r["identical"] for k, r in rows.items()}}))
    return 0 if ok else 1


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        checkout = os.path.join(tmp, "co")
        os.makedirs(checkout)
        mod = [os.path.join(checkout, "match.py")]

        def arena_run(name, data, hist, exit_code=0, modules=mod):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            open(os.path.join(d, "results.json"), "w").write(data)
            json.dump({"batch_hist": hist}, open(os.path.join(d, "summary.json"), "w"))
            return read_run("arena", d, exit_code, modules, checkout)

        def selfplay_run(name, part, hist, games=SELFPLAY_GAMES, positions=40):
            d = os.path.join(tmp, name, "sp")
            os.makedirs(d)
            open(os.path.join(d, "part_00000.npz"), "wb").write(part)
            json.dump({"batch_hist": hist, "games_kept": games - 1, "capped": 1,
                       "positions": positions},
                      open(os.path.join(d, "meta.json"), "w"))
            return read_run("selfplay", os.path.dirname(d), 0, mod, checkout)

        games = json.dumps([[i, i % 2 == 0, "1-0", 9, "CHECKMATE", ["e2e4"]]
                            for i in range(ARENA_GAMES)])
        hist = {"8": 100, "3": 2}
        base = arena_run("base", games, hist)
        cand = {"same": arena_run("same", games, hist),
                "byte": arena_run("byte", games.replace("e2e4", "e2e3", 1), hist),
                "hist": arena_run("hist", games, {"8": 99, "3": 2}),
                "empty_hist": arena_run("eh", games, {}),
                "exit": arena_run("exit", games, hist, exit_code=1),
                "outside": arena_run("out", games, hist, modules=["/elsewhere/match.py"]),
                "few": arena_run("few", json.dumps(json.loads(games)[:-1]), hist)}
        missing = os.path.join(tmp, "missing")
        os.makedirs(missing)
        cand["missing"] = read_run("arena", missing, 0, mod, checkout)
        verdict = {k: compare_case("arena", base, c)[0] for k, c in cand.items()}
        assert verdict.pop("same"), compare_case("arena", base, cand["same"])
        for k, v in verdict.items():
            assert not v, (k, compare_case("arena", base, cand[k]))
        # a self-play part that differs in one byte fails; the same part passes
        part = bytes(range(256)) * 4
        flipped = bytearray(part)
        flipped[500] ^= 1
        sp = selfplay_run("sp_base", part, hist)
        assert compare_case("selfplay", sp, selfplay_run("sp_same", part, hist))[0]
        assert not compare_case("selfplay", sp, selfplay_run("sp_flip", bytes(flipped), hist))[0]
        assert not compare_case("selfplay", sp, selfplay_run("sp_few", part, hist, games=31))[0]
        empty = selfplay_run("sp_empty0", part, hist, positions=0)
        assert not compare_case("selfplay", empty, selfplay_run("sp_empty1", part, hist,
                                                                positions=0))[0]
        # the pair itself
        full = resolve(BASE_REV)
        assert full and resolve(full) == full and resolve("no-such-rev") is None
        cand_c, clean = "0" * 40, {"base": [], "cand": []}
        assert refusal(False, {"base": full, "cand": cand_c}, clean) is None
        assert refusal(False, {"base": None, "cand": cand_c}, clean)
        assert refusal(False, {"base": full, "cand": None}, clean)
        assert refusal(False, {"base": cand_c, "cand": full}, clean)
        assert refusal(False, {"base": full, "cand": full}, clean)
        assert refusal(True, {"base": full, "cand": cand_c}, clean)
        assert refusal(False, {"base": full, "cand": cand_c}, dict(clean, cand=["match.py"]))
        # source contents: an exported BASE_REV matches; one changed byte, an
        # extra module or a missing one does not
        snap = os.path.join(tmp, "snap")
        os.makedirs(snap)
        top_py = [f for f in _git("ls-tree", "--name-only", full).stdout.split()
                  if _importable(f)]
        archive = subprocess.run(["git", "-C", _top(), "archive", full, "chess_engine",
                                  *top_py], capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", snap], input=archive.stdout, check=True)
        assert source_mismatch(snap, full) == [], source_mismatch(snap, full)
        lock_py = os.path.join(snap, "match.py")
        data = open(lock_py, "rb").read()
        open(lock_py, "wb").write(data + b"#")
        assert source_mismatch(snap, full) == ["match.py"]
        open(lock_py, "wb").write(data)
        extra = os.path.join(snap, "chess_engine", "search", "extra.py")
        open(extra, "w").write("")
        assert source_mismatch(snap, full) == ["chess_engine/search/extra.py"]
        os.remove(extra)
        os.remove(os.path.join(snap, "play.py"))
        assert source_mismatch(snap, full) == ["play.py"]
    print("gate_driver_refactor self-test: identical passes; a changed byte (arena and "
          "self-play), changed or empty histogram, nonzero exit, modules outside the "
          "checkout, a missing game, a self-play part with no position and missing outputs "
          "fail; an unresolved revision, a base other than BASE_REV, the same checkout or "
          "commit twice, and a checkout whose sources differ from its commit (changed byte, "
          "extra or missing module) are refused")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    cmd, *rest = sys.argv[1:]
    if cmd != "run" or len(rest) != 6:
        sys.exit(__doc__)
    sys.exit(run(*rest))
