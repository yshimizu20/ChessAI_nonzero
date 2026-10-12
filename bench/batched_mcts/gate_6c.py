"""Gate 6c of tasks/todo_batched_mcts.md: numerics and search agreement on MPS.

1. Positions: games 0-63 (seed 5, default cfg, tree reuse off) driven through
   selfplay_gen._game_coroutine with run_search on CPU; every yielded request's
   board.copy() (full history) is kept, sorted by (game, ply). Games 64-95
   are added if fewer than 5,000 positions result. Games run in a process
   pool (each game depends only on its seed).
2. Numerics: positions 0, 5, 10, ... (1,000): _forward_policy_value_batch on
   MPS at batch 64 vs _forward_policy_value on CPU (batch 1), logits read with
   _legal_values on both. Gate: max |d logit| <= 1e-4 and max |d value| <=
   1e-5. Also CPU batch 64 vs CPU batch 1 (reported, no threshold).
3. Search agreement: 300 positions, 100 per ply stratum (< 20, 20-59, >= 60),
   every k-th within a stratum. Fresh trees, eps 0, 100 sims, repetition on.
   Arm A: run_search on CPU. Arm B: 64 search_coroutines at a time,
   policy_value_eval_batch on MPS. Arm C: the same loop on CPU at batch 64.
   Per arm vs A: argmax agreement (production rule: max visits, ties ->
   smallest UCI = mcts.pick_move(root, 0)) >= 95% and mean total-variation
   distance <= 0.03. Verdict: B and C pass -> pass; B fails, C passes -> fail
   attributed to MPS; C fails -> inconclusive.

Prints one JSON line and writes it to <out_json>. Exit 0 only on pass (1 fail
or inconclusive, 2 fewer than 1,000 numerics positions available).

Usage (from the NEW checkout, PYTHONPATH=.):
    python bench/batched_mcts/gate_6c.py <model.pth> <out_json> [workers]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

import play
from chess_engine import selfplay_gen
from chess_engine.inference import (_forward_policy_value, _forward_policy_value_batch,
                                    _legal_values, policy_value_eval_batch)
from chess_engine.search.mcts import pick_move, root_visit_policy, run_search, search_coroutine

CFG = dict(sims=100, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3, temp_plies=30,
           max_plies=300, start_fen=None, repetition_draws=True, tree_reuse=False)
SEED = 5
SEARCH = dict(num_simulations=100, c_puct=1.5, dirichlet_eps=0.0, repetition_draws=True)
LOGIT_TOL, VALUE_TOL = 1e-4, 1e-5
ARGMAX_MIN, TV_MAX = 0.95, 0.03

_M = {}


def _init(model_path):
    torch.set_num_threads(1)
    _M["model"] = play.load_model(model_path, torch.device("cpu"))


def _game_boards(g):
    """Every search request's board of game g, in ply order."""
    cpu = torch.device("cpu")
    game = selfplay_gen._game_coroutine(SEED * selfplay_gen.GAME_SEED_STRIDE + g, CFG)
    boards = []
    with torch.no_grad():
        try:
            board, kwargs, _ = next(game)
            while True:
                boards.append(board.copy())
                root = run_search(_M["model"], board, cpu, **kwargs)
                board, kwargs, _ = game.send(root)
        except StopIteration:
            pass
    return g, boards


def collect_positions(model_path, workers):
    out = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(model_path,)) as ex:
        for games in (range(64), range(64, 96)):
            for g, boards in ex.map(_game_boards, games):
                out += [(g, len(b.move_stack), b) for b in boards]
            if len(out) >= 5000:
                break
    out.sort(key=lambda t: (t[0], t[1]))
    return out, max(g for g, _, _ in out) + 1


def max_diffs(boards, model_a, dev_a, model_b, dev_b, batch_a, batch_b):
    """max |d logit| over legal moves and max |d value|, arm a vs arm b, each
    arm at batch 1 (per-board forward) or batch 64."""
    def forward(model, device, batch):
        rows = []
        for i in range(0, len(boards), batch):
            chunk = boards[i:i + batch]
            if batch == 1:
                policy, value = _forward_policy_value(model, chunk[0], device)
                rows.append((_legal_values(chunk[0], policy)[1].cpu(), value))
            else:
                policy, values = _forward_policy_value_batch(model, chunk, device)
                rows += [(_legal_values(b, policy[j])[1], values[j])
                         for j, b in enumerate(chunk)]
        return rows

    with torch.no_grad():
        ra, rb = forward(model_a, dev_a, batch_a), forward(model_b, dev_b, batch_b)
    d_logit = max(float((la.double() - lb.double()).abs().max()) for (la, _), (lb, _) in zip(ra, rb))
    d_value = max(abs(va - vb) for (_, va), (_, vb) in zip(ra, rb))
    return d_logit, d_value


def stratify(positions):
    strata = {"ply<20": [], "20<=ply<60": [], "ply>=60": []}
    for g, ply, b in positions:
        key = "ply<20" if ply < 20 else ("20<=ply<60" if ply < 60 else "ply>=60")
        strata[key].append(b)
    chosen, counts = [], {}
    for key, boards in strata.items():
        if len(boards) <= 100:
            pick = boards
        else:
            k = len(boards) // 100
            pick = boards[::k][:100]
        counts[key] = {"available": len(boards), "taken": len(pick)}
        chosen += pick
    return chosen, counts


def lockstep_search(model, device, boards, batch):
    """The lockstep loop of selfplay_gen.play_chunk_lockstep minus the game
    layer: up to `batch` search coroutines in flight, one batched call per step."""
    queue, live, roots = list(range(len(boards))), {}, {}

    def start(i):
        search = search_coroutine(boards[i], **SEARCH)
        try:
            live[i] = (search, next(search)[0])
        except StopIteration as done:
            roots[i] = done.value

    def fill():
        while queue and len(live) < batch:
            start(queue.pop(0))

    fill()
    with torch.no_grad():
        while live:
            order = list(live)
            outs = policy_value_eval_batch(model, [live[i][1] for i in order], device, 1.0)
            for i, out in zip(order, outs):
                search = live[i][0]
                try:
                    live[i] = (search, search.send(out)[0])
                except StopIteration as done:
                    del live[i]
                    roots[i] = done.value
            fill()
    return [roots[i] for i in range(len(boards))]


def agreement(roots_a, roots_x):
    agree, tvs = 0, []
    for ra, rx in zip(roots_a, roots_x):
        agree += pick_move(ra, 0.0) == pick_move(rx, 0.0)
        pa, px = root_visit_policy(ra), root_visit_policy(rx)
        assert list(pa) == list(px)
        tvs.append(0.5 * sum(abs(pa[m] - px[m]) for m in pa))
    return agree / len(roots_a), sum(tvs) / len(tvs)


def main(model_path, out_json, workers="8"):
    t0 = time.time()
    positions, n_games = collect_positions(model_path, int(workers))
    torch.set_num_threads(1)
    cpu, mps = torch.device("cpu"), torch.device("mps")
    m_cpu, m_mps = play.load_model(model_path, cpu), play.load_model(model_path, mps)

    sample = [b for _, _, b in positions[::5]][:1000]
    if len(sample) < 1000:
        print(json.dumps({"gate": "6c", "verdict": "insufficient positions",
                          "positions": len(positions), "numerics_n": len(sample)}))
        return 2
    mps_logit, mps_value = max_diffs(sample, m_mps, mps, m_cpu, cpu, 64, 1)
    cpu_logit, cpu_value = max_diffs(sample, m_cpu, cpu, m_cpu, cpu, 64, 1)

    boards, strata = stratify(positions)
    with torch.no_grad():
        roots_a = [run_search(m_cpu, b, cpu, **SEARCH) for b in boards]
    roots_b = lockstep_search(m_mps, mps, boards, 64)
    roots_c = lockstep_search(m_cpu, cpu, boards, 64)
    arg_b, tv_b = agreement(roots_a, roots_b)
    arg_c, tv_c = agreement(roots_a, roots_c)

    numerics_pass = mps_logit <= LOGIT_TOL and mps_value <= VALUE_TOL
    b_pass = arg_b >= ARGMAX_MIN and tv_b <= TV_MAX
    c_pass = arg_c >= ARGMAX_MIN and tv_c <= TV_MAX
    if not c_pass:
        search_verdict = "inconclusive"
    elif not b_pass:
        search_verdict = "fail (attributed to MPS)"
    else:
        search_verdict = "pass"
    row = {"gate": "6c", "games": n_games, "positions": len(positions),
           "numerics": {"n": len(sample),
                        "mps_b64_vs_cpu_b1": {"max_abs_dlogit": mps_logit, "max_abs_dvalue": mps_value},
                        "cpu_b64_vs_cpu_b1": {"max_abs_dlogit": cpu_logit, "max_abs_dvalue": cpu_value},
                        "thresholds": {"logit": LOGIT_TOL, "value": VALUE_TOL},
                        "pass": numerics_pass},
           "search": {"strata": strata, "n": len(boards),
                      "arm_B_mps_vs_A": {"argmax_agreement": arg_b, "mean_tv": tv_b, "pass": b_pass},
                      "arm_C_cpu_batched_vs_A": {"argmax_agreement": arg_c, "mean_tv": tv_c, "pass": c_pass},
                      "thresholds": {"argmax_min": ARGMAX_MIN, "tv_max": TV_MAX},
                      "verdict": search_verdict},
           "verdict": "pass" if numerics_pass and search_verdict == "pass" else
                      ("fail (numerics)" if not numerics_pass else search_verdict),
           "seconds": round(time.time() - t0, 1)}
    print(json.dumps(row))
    with open(out_json, "w") as f:
        json.dump(row, f, indent=1)
    return 0 if row["verdict"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
