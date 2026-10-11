"""Step 2 gate 1 of tasks/todo_cpu_analysis.md §5: lockstep arena plumbing
is move-for-move identical to the sequential arena, given identical
evaluator outputs.

`run` patches match.policy_value_eval_batch with the identity stub (the
batched evaluator calls the per-board one, as gate_6b.py does for self-play)
and runs match.main in-process (--device cpu, --workers 1, seed 0) for one
arm, writing its --results-json (per game: result, plies, ending and the UCI
move list) and <results.json>.meta.json: source revision, model paths and
sha256, the match.py arguments, and counts: evaluations (positions sent to
the net), split into batched (the lockstep stub) and single (the sequential
per-board evaluator), and reused searches (searches that started from a kept
subtree).
At Dirichlet eps 0 a reused search can return the fresh search's move, so
equal moves alone do not show that lockstep reuses trees; equal evaluation
counts do (a search topped up from a kept subtree evaluates fewer leaves).

`compare` passes a pair only when both files exist, hold the expected number
of games and are byte-identical, the two runs share revision, models and
every match.py argument except the lockstep ones, the evaluation and reuse
counts are equal, the lock arm evaluated only through the batched stub and
the seq arm only per board (so a lockstep that fell back to the sequential
path fails), and an arm with tree reuse on reused at least one search.
It prints one JSON line, writes it to <out_json>, exit 0 pass / 1 not.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_arena_identity.py run <model_a> <model_b> \\
        <seq|lock> <results.json> [games=32] [lockstep_games=8] [match.py args...]
    python bench/batched_mcts/gate_arena_identity.py compare <out_json> \\
        <name>=<seq.json>,<lock.json> ...
    python bench/batched_mcts/gate_arena_identity.py --test   # compare's self-test
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter

import match
from chess_engine.inference import policy_value_eval
from chess_engine.search import mcts

COUNT = Counter()
LOCKSTEP_ARGS = ("--lockstep", "--lockstep-games")


def stub(model, boards, device, prior_temp):
    COUNT["batched"] += len(boards)
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


def counting_eval(model, board, device, prior_temp=1.0, prior_reshape=None):
    """The sequential path's per-board evaluator (mcts module global), counted."""
    COUNT["single"] += 1
    return policy_value_eval(model, board, device, prior_temp=prior_temp, prior_reshape=prior_reshape)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def _rev():
    if os.path.exists(".source_rev"):
        return open(".source_rev").read().strip()
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True).stdout.strip() or "unknown"


def run(model_a, model_b, arm, out, games="32", lockstep_games="8", *extra):
    real_reuse = match._reuse_root

    def counting_reuse(tree, board):
        root = real_reuse(tree, board)
        COUNT["reused_searches"] += root is not None
        return root

    match.policy_value_eval_batch = stub
    mcts.policy_value_eval = counting_eval
    match._reuse_root = counting_reuse
    args = ["--model-a", model_a, "--model-b", model_b, "--engine", "mcts",
            "--games", games, "--seed", "0", "--device", "cpu", "--workers", "1", *extra]
    if arm == "lock":
        args += ["--lockstep", "on", "--lockstep-games", lockstep_games]
    elif arm != "seq":
        raise SystemExit(f"arm must be seq or lock, not {arm}")
    sys.argv = ["match.py", *args, "--results-json", out]
    match.main()
    meta = {"arm": arm, "source_rev": _rev(), "games": int(games),
            "models": {"a": [model_a, _sha(model_a)], "b": [model_b, _sha(model_b)]},
            "match_args": args, "evaluations": COUNT["batched"] + COUNT["single"],
            "batched": COUNT["batched"], "single": COUNT["single"],
            "reused_searches": COUNT["reused_searches"]}
    with open(out + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    return 0


def _shared_args(args):
    """match.py arguments minus the lockstep ones (flag and value)."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
        elif a in LOCKSTEP_ARGS:
            skip = True
        else:
            out.append(a)
    return out


def compare_pairs(pairs):
    """{name: (seq path, lock path)} -> {name: row}; see the module docstring."""
    rows = {}
    for name, (seq, lock) in pairs.items():
        row = {"identical": False}
        paths = (seq, lock, seq + ".meta.json", lock + ".meta.json")
        if not all(os.path.exists(p) for p in paths):
            row["error"] = "missing file"
            rows[name] = row
            continue
        a, b = open(seq, "rb").read(), open(lock, "rb").read()
        ma, mb = (json.load(open(p)) for p in paths[2:])
        games = json.loads(a) if a else []
        args = ma["match_args"]
        reuse_on = any(args[i:i + 2] == [flag, "on"] for i in range(len(args))
                       for flag in ("--tree-reuse", "--tree-reuse-a", "--tree-reuse-b"))
        checks = {"bytes_equal": a == b, "games_expected": len(games) == ma["games"] == mb["games"] > 0,
                  "same_setup": (ma["source_rev"], ma["models"], _shared_args(ma["match_args"]))
                  == (mb["source_rev"], mb["models"], _shared_args(mb["match_args"])),
                  "evaluations_equal": ma["evaluations"] == mb["evaluations"] > 0,
                  "reused_equal": ma["reused_searches"] == mb["reused_searches"],
                  "paths_taken": ma["batched"] == 0 < ma["single"]
                  and mb["single"] == 0 < mb["batched"],
                  "reuse_exercised": not reuse_on or ma["reused_searches"] > 0}
        row.update(identical=all(checks.values()), checks=checks, games=len(games),
                   moves=sum(len(g[5]) for g in games), source_rev=ma["source_rev"],
                   models=ma["models"], match_args=_shared_args(ma["match_args"]),
                   lockstep_args=mb["match_args"][len(_shared_args(mb["match_args"])):],
                   evaluations={"seq": ma["evaluations"], "lock": mb["evaluations"]},
                   batched={"seq": ma["batched"], "lock": mb["batched"]},
                   reused_searches={"seq": ma["reused_searches"], "lock": mb["reused_searches"]},
                   sha256={"seq": hashlib.sha256(a).hexdigest()[:16],
                           "lock": hashlib.sha256(b).hexdigest()[:16]})
        rows[name] = row
    return rows


def self_test():
    with tempfile.TemporaryDirectory() as d:
        game = [[0, True, "1-0", 3, "CHECKMATE", ["e2e4", "e7e5", "d1h5"]]]
        base = {"source_rev": "r", "games": 1, "models": {"a": ["x", "1"], "b": ["y", "2"]},
                "match_args": ["--games", "1", "--tree-reuse-a", "on"], "evaluations": 9,
                "batched": 0, "single": 9, "reused_searches": 2}
        lock_args = base["match_args"] + ["--lockstep", "on", "--lockstep-games", "8"]

        def write(k, data, **meta):
            p = os.path.join(d, f"{k}.json")
            open(p, "w").write(data)
            m = dict(base, match_args=lock_args if k.startswith("L") else base["match_args"])
            if k.startswith("L"):
                m.update(batched=9, single=0)
            json.dump(dict(m, **meta), open(p + ".meta.json", "w"))
            return p

        good = json.dumps(game)
        seq = write("seq", good)
        cases = {"same": write("Lsame", good),
                 "flip": write("Lflip", good.replace("d1h5", "d1h4")),
                 "evals": write("Levals", good, evaluations=10),
                 "reuse_count": write("Lreuse", good, reused_searches=0),
                 "rev": write("Lrev", good, source_rev="s"),
                 "games": write("Lgames", good, games=2),
                 "bypass": write("Lbypass", good, batched=0, single=9)}
        rows = compare_pairs({k: (seq, p) for k, p in cases.items()})
        rows.update(compare_pairs({
            "missing": (seq, seq + ".x"),
            "empty": (write("e", "[]", games=0), write("Le", "[]", games=0)),
            "no_reuse": (write("n", good, reused_searches=0),
                         write("Ln", good, reused_searches=0))}))
        assert rows["same"]["identical"], rows["same"]
        for k in ("flip", "evals", "reuse_count", "rev", "games", "bypass", "missing", "empty",
                  "no_reuse"):
            assert not rows[k]["identical"], (k, rows[k])
    print("gate_arena_identity self-test: identical passes; flipped move, unequal evaluation "
          "or reuse counts, other revision, wrong game count, a lock arm that never batched, "
          "missing file, empty list and reuse on without a reused search fail")


def compare(out_json, *specs):
    pairs = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        pairs[name] = tuple(paths.split(","))
    rows = compare_pairs(pairs)
    here = os.path.dirname(os.path.abspath(out_json))  # paths relative to the gate JSON
    row = {"gate": "step2_gate1_arena_identity",
           "pairs": {k: [os.path.relpath(p, here) for p in v] for k, v in pairs.items()},
           "runs": rows,
           "identical": all(r["identical"] for r in rows.values())}
    print(json.dumps(row))
    with open(out_json, "w") as f:
        json.dump(row, f, indent=1)
    return 0 if row["identical"] else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        self_test()
        sys.exit(0)
    cmd, *rest = sys.argv[1:]
    sys.exit({"run": run, "compare": compare}[cmd](*rest))
