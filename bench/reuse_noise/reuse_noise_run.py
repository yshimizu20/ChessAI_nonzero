"""How much root Dirichlet noise survives self-play tree reuse (tasks/todo_reuse_noise.md).

Each game is today's self-play (reuse off), played by selfplay_gen._game_coroutine
itself: this driver only answers its search requests. Search A is the request
as yielded; its root is sent back, so the game, its move sampling and its stop
rule are self-play's own code. At each ply t >= 1 with more than one legal
move, five more searches run on the same position BEFORE the send, so none of
them can change the game:

    B   reused (subtree of A at t-1), eps 0.25, the same eta as A
    B'  reused, eps min(1, 0.25 * 100 / (100 - k)), the same eta as A
    A0  fresh, eps 0
    B0  reused, eps 0 (== A0 when no stale draw was dropped)
    C   fresh, eps 0.25, an independent eta

Output (in --out): rn_w<i>.jsonl (one row per ply t >= 1), rn_games_w<i>.jsonl
(one row per game), rn_meta_w<i>.json, rn_debug_w<i>.jsonl (full pi of
games < --debug-games).

    python bench/reuse_noise/reuse_noise_run.py --games 512 --workers 4 --seed 11
    python bench/reuse_noise/reuse_noise_run.py --games 4 --workers 1 --out bench/reuse_noise/results/smoke
"""

import argparse
import copy
import datetime
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import play  # noqa: E402
from chess_engine import rules  # noqa: E402
from chess_engine.search import mcts  # noqa: E402
from chess_engine.search.mcts import run_search, subtree  # noqa: E402
from chess_engine.selfplay_gen import GAME_SEED_STRIDE, _game_coroutine  # noqa: E402
from chess_engine.utils.fileio import git_head, sha256_file  # noqa: E402

DEFAULT_MODEL = os.path.expanduser(
    "~/Desktop/ChessAI_nonzero_main/runs/default/expert_iter/gen_03/model.pth")
CFG = dict(sims=100, c_puct=1.5, dirichlet_eps=0.25, dirichlet_alpha=0.3,
           temp_plies=30, max_plies=300, repetition_draws=True, tree_reuse=False,
           start_fen=None)
C_SEED_OFFSET = 7_777_777

_W = {}  # per-process model and device


# --------------------------------------------------------------------------- helpers

def top_move(root):
    """argmax n over root edges, ties -> smallest UCI (selfplay_gen's rule)."""
    best = max(e.n for e in root.children.values())
    return min((m for m, e in root.children.items() if e.n == best), key=lambda m: m.uci())


def pi_vec(root, moves):
    total = sum(root.children[m].n for m in moves)
    return np.array([root.children[m].n / total for m in moves], dtype=np.float64)


def tv(x, y):
    return 0.5 * float(np.abs(x - y).sum())


def maxdiff(a, b, moves, attr):
    return max(abs(getattr(a.children[m], attr) - getattr(b.children[m], attr)) for m in moves)


def trees_equal(a, b):
    """Every edge's n, w, p and every node's sum_n equal, over the whole tree."""
    if a.sum_n != b.sum_n or list(a.children) != list(b.children):
        return False
    for m, ea in a.children.items():
        eb = b.children[m]
        if (ea.n, ea.w, ea.p) != (eb.n, eb.w, eb.p):
            return False
        if (ea.child is None) != (eb.child is None):
            return False
        if ea.child is not None and not trees_equal(ea.child, eb.child):
            return False
    return True


def gen_at(state):
    g = torch.Generator()
    g.set_state(state)
    return g


# --------------------------------------------------------------------------- one ply

def ply_row(model, device, board, kwargs, a_prev, c_gen, game, check_copy):
    """Run A (and, when the ply qualifies, B, B', A0, B0, C). -> (A's root, row, debug, copy_checked)."""
    ply = len(board.move_stack)
    gen = kwargs["generator"]
    s = gen.get_state()
    A = run_search(model, board, device, **kwargs)  # advances gen as self-play does
    if ply == 0:
        return A, None, None, check_copy
    moves = list(A.children)
    n_moves = len(moves)
    row = dict(game=game, ply=ply, n_moves=n_moves, reused=False, k=None, stale_removed=None)
    if n_moves == 1:
        return A, row, None, check_copy

    node = subtree(a_prev, [board.move_stack[-1]]) if a_prev is not None else None
    A0 = run_search(model, board, device, **dict(kwargs, dirichlet_eps=0.0, generator=None))
    C = run_search(model, board, device, **dict(kwargs, generator=c_gen))
    pA, pA0, pC = pi_vec(A, moves), pi_vec(A0, moves), pi_vec(C, moves)
    dA = pA - pA0
    eta = mcts._dirichlet_noise(n_moves, CFG["dirichlet_alpha"], gen_at(s))
    P = np.array([A0.children[m].p for m in moves], dtype=np.float64)
    i_star = int(np.argmax(eta - P))
    row.update(top_A=top_move(A).uci(), top_A0=top_move(A0).uci(), top_C=top_move(C).uci(),
               tv_AC=tv(pA, pC), tv_AA0=tv(pA, pA0), dot_AA=float(dA @ dA),
               m_star=moves[i_star].uci(), pi_A_m=float(pA[i_star]), pi_A0_m=float(pA0[i_star]))
    debug = dict(game=game, ply=ply, moves=[m.uci() for m in moves], A=pA.tolist(),
                 A0=pA0.tolist(), C=pC.tolist(), eta=eta.tolist(), P=P.tolist())

    if node is not None:
        removed = mcts._drop_stale_draws(node, mcts._pre_root_counts(board),
                                         board._transposition_key())
        k = node.sum_n
        eps_bp = min(1.0, CFG["dirichlet_eps"] * CFG["sims"] / (CFG["sims"] - k))
        node_b0, node_bp = copy.deepcopy(node), copy.deepcopy(node)
        if check_copy:
            assert trees_equal(node, node_b0) and trees_equal(node, node_bp), \
                f"deepcopy differs from the original (game {game}, ply {ply})"
            check_copy = False
        B = run_search(model, board, device, **dict(kwargs, generator=gen_at(s), reuse_root=node))
        Bp = run_search(model, board, device, **dict(kwargs, generator=gen_at(s),
                                                     dirichlet_eps=eps_bp, reuse_root=node_bp))
        B0 = run_search(model, board, device, **dict(kwargs, dirichlet_eps=0.0, generator=None,
                                                     reuse_root=node_b0))
        pB, pBp, pB0 = pi_vec(B, moves), pi_vec(Bp, moves), pi_vec(B0, moves)
        md = {f"maxdiff_b0a0_{a}": float(maxdiff(B0, A0, moves, a)) for a in ("n", "w", "p")}
        row.update(reused=True, k=k, stale_removed=removed, eps_bp=eps_bp,
                   top_B=top_move(B).uci(), top_Bp=top_move(Bp).uci(), top_B0=top_move(B0).uci(),
                   tv_AB=tv(pA, pB), tv_BB0=tv(pB, pB0), tv_BpB0=tv(pBp, pB0),
                   tv_B0A0=tv(pB0, pA0),
                   dot_BA=float((pB - pB0) @ dA), dot_BpA=float((pBp - pB0) @ dA),
                   pi_B_m=float(pB[i_star]), pi_B0_m=float(pB0[i_star]),
                   pi_Bp_m=float(pBp[i_star]),
                   b0_eq_a0=all(v == 0 for v in md.values()),
                   maxdiff_ab_p=float(maxdiff(A, B, moves, "p")), **md)
        row["p_eq_ab"] = row["maxdiff_ab_p"] == 0
        debug.update(B=pB.tolist(), Bp=pBp.tolist(), B0=pB0.tolist(), k=k)
    return A, row, debug, check_copy


# --------------------------------------------------------------------------- one game

def play_game(game, seed, debug_games):
    model, device = _W["model"], _W["device"]
    game_seed = seed * GAME_SEED_STRIDE + game
    c_gen = torch.Generator().manual_seed(game_seed + C_SEED_OFFSET)
    rows, debug = [], []
    one_move = no_reuse = 0
    a_prev, check_copy = None, True
    co = _game_coroutine(game_seed, CFG)
    board, kwargs, _ = next(co)
    assert kwargs["reuse_root"] is None and kwargs["dirichlet_eps"] == CFG["dirichlet_eps"]
    while True:
        A, row, dbg, check_copy = ply_row(model, device, board, kwargs, a_prev, c_gen,
                                          game, check_copy)
        if row is not None:
            rows.append(row)
            one_move += row["n_moves"] == 1
            no_reuse += row["n_moves"] > 1 and not row["reused"]
        if dbg is not None and game < debug_games:
            debug.append(dbg)
        a_prev = A
        try:
            board, kwargs, _ = co.send(A)
        except StopIteration:
            break
    o = rules.outcome(board)  # the live board the coroutine yielded, now final
    final_ply = len(board.move_stack)
    if o is None:
        assert final_ply >= CFG["max_plies"], (game, final_ply)
    g = dict(game=game, game_seed=game_seed, final_ply=final_ply,
             termination=o.termination.name if o is not None else "max_plies",
             rows=len(rows), plies_one_move=one_move, plies_no_reuse=no_reuse)
    return rows, g, debug


def _init(model_path):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    _W.update(model=play.load_model(model_path, device, inference=True), device=device)


def run_worker(wi, games, seed, out, model_path, debug_games, n_games, n_workers):
    _init(model_path)
    t0 = time.time()
    plies = 0
    with open(os.path.join(out, f"rn_w{wi}.jsonl"), "w") as fr, \
            open(os.path.join(out, f"rn_games_w{wi}.jsonl"), "w") as fg, \
            open(os.path.join(out, f"rn_debug_w{wi}.jsonl"), "w") as fd:
        for g in games:
            rows, grow, debug = play_game(g, seed, debug_games)
            for r in rows:
                fr.write(json.dumps(r) + "\n")
            fg.write(json.dumps(grow) + "\n")
            for d in debug:
                fd.write(json.dumps(d) + "\n")
            for f in (fr, fg, fd):
                f.flush()
            plies += grow["final_ply"]
            print(f"w{wi} game {g}: {grow['final_ply']} plies {grow['termination']} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    meta = dict(worker=wi, n_workers=n_workers, games=list(games), n_games=n_games, seed=seed, cfg=CFG,
                model=model_path, model_sha256=sha256_file(model_path),
                git_commit=git_head(), torch=torch.__version__, threads=torch.get_num_threads(),
                wall_seconds=time.time() - t0, plies_searched=plies,
                finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with open(os.path.join(out, f"rn_meta_w{wi}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--debug-games", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    if a.workers > 4:
        sys.exit("at most 4 workers (other jobs share this machine)")
    os.makedirs(a.out, exist_ok=True)
    stale = [f for f in os.listdir(a.out) if f.startswith("rn_")]
    if stale:
        sys.exit(f"{a.out} already holds {len(stale)} rn_* files; remove them first")
    chunks = [list(range(a.games))[i::a.workers] for i in range(a.workers)]
    t0 = time.time()
    if a.workers == 1:
        metas = [run_worker(0, chunks[0], a.seed, a.out, a.model, a.debug_games, a.games, 1)]
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(run_worker, i, c, a.seed, a.out, a.model, a.debug_games, a.games,
                              a.workers)
                    for i, c in enumerate(chunks)]
            metas = [f.result() for f in futs]
    plies = sum(m["plies_searched"] for m in metas)
    print(f"done: {a.games} games, {plies} plies, {time.time() - t0:.0f} s wall")


if __name__ == "__main__":
    main()
