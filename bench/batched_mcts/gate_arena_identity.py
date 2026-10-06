"""Step 2 gate 1 of tasks/todo_cpu_analysis.md §5: lockstep arena plumbing
is move-for-move identical to the sequential arena, given identical
evaluator outputs.

`run` patches match.policy_value_eval_batch with the identity stub (the
batched evaluator calls the per-board one, as gate_6b.py does for self-play)
and runs match.main in-process (--device cpu, --workers 1, defaults
otherwise) for one arm, writing its --results-json (per game: result, plies,
ending and the UCI move list). `compare` checks that each lockstep file
equals its sequential file byte for byte, prints one JSON line, writes it to
<out_json>, exit 0 identical / 1 not.

Usage (checkout root, PYTHONPATH=.):
    python bench/batched_mcts/gate_arena_identity.py run <model_a> <model_b> \\
        <seq|lock> <reuse_a on|off> <results.json> [games=32] [lockstep_games=8]
    python bench/batched_mcts/gate_arena_identity.py compare <out_json> \\
        <name>=<seq.json>,<lock.json> ...
    python bench/batched_mcts/gate_arena_identity.py --test   # compare's self-test
"""
import hashlib
import json
import os
import sys
import tempfile

import match
from chess_engine.inference import policy_value_eval


def stub(model, boards, device, prior_temp):
    return [policy_value_eval(model, b, device, prior_temp) for b in boards]


def run(model_a, model_b, arm, reuse_a, out, games="32", lockstep_games="8"):
    match.policy_value_eval_batch = stub
    argv = ["match.py", "--model-a", model_a, "--model-b", model_b, "--engine", "mcts",
            "--games", games, "--seed", "0", "--device", "cpu", "--workers", "1",
            "--tree-reuse-a", reuse_a, "--results-json", out]
    if arm == "lock":
        argv += ["--lockstep", "on", "--lockstep-games", lockstep_games]
    elif arm != "seq":
        raise SystemExit(f"arm must be seq or lock, not {arm}")
    sys.argv = argv
    match.main()
    return 0


def compare_pairs(pairs):
    """{name: (seq path, lock path)} -> {name: row}; identical only when both
    files exist, are non-empty JSON lists with one entry per game, and their
    bytes are equal."""
    rows = {}
    for name, (seq, lock) in pairs.items():
        row = {"identical": False}
        if not (os.path.exists(seq) and os.path.exists(lock)):
            row["error"] = "missing file"
        else:
            a, b = open(seq, "rb").read(), open(lock, "rb").read()
            games = json.loads(a) if a else []
            row.update(identical=bool(games) and a == b, games=len(games),
                       moves=sum(len(g[5]) for g in games),
                       sha256={"seq": hashlib.sha256(a).hexdigest()[:16],
                               "lock": hashlib.sha256(b).hexdigest()[:16]})
        rows[name] = row
    return rows


def self_test():
    with tempfile.TemporaryDirectory() as d:
        game = [[0, True, "1-0", 3, "CHECKMATE", ["e2e4", "e7e5", "d1h5"]]]
        paths = {k: os.path.join(d, f"{k}.json") for k in ("a", "b", "c", "e")}
        for k in ("a", "b"):
            json.dump(game, open(paths[k], "w"))
        flipped = json.dumps(game).replace("d1h5", "d1h4")
        open(paths["c"], "w").write(flipped)
        open(paths["e"], "w").write("[]")
        rows = compare_pairs({"same": (paths["a"], paths["b"]), "flip": (paths["a"], paths["c"]),
                              "missing": (paths["a"], paths["a"] + ".x"),
                              "empty": (paths["e"], paths["e"])})
        assert rows["same"]["identical"], rows
        for k in ("flip", "missing", "empty"):
            assert not rows[k]["identical"], (k, rows)
    print("gate_arena_identity self-test: identical passes; flipped move, missing file "
          "and empty list fail")


def compare(out_json, *specs):
    pairs = {}
    for spec in specs:
        name, paths = spec.split("=", 1)
        pairs[name] = tuple(paths.split(","))
    rows = compare_pairs(pairs)
    row = {"gate": "step2_gate1_arena_identity", "runs": rows,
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
