"""Play one recorded game for the dashboard: the moves match.py would play,
plus what each search saw at the root (tasks/todo_dashboard.md §3).

The game loop mirrors match.play_game_moves move for move: the same
_game_flow, the same selectors (select_policy_move, run_search + pick_move),
the same per-colour tree reuse (match._reuse_root). At temperature 0 and
dirichlet_eps 0 the UCI list equals match.play_game_moves(...)[3]
(tests/test_dashboard_engine.py); above that the dashboard seeds its own
torch.Generator, which match.py does not, so only the T=0/eps=0 games are
identical.

Models are passed as modules, never as paths: the server loads and caches
them, the tests build tiny nets in memory. Nothing here touches the disk.
"""

import time

import chess
import torch
import torch.nn.functional as F

import match
from chess_engine.inference import _forward_policy_value, legal_move_logits, select_policy_move
from chess_engine.search.mcts import pick_move, root_visit_policy, run_search

ENGINES = ("policy", "mcts")

SIDE_DEFAULTS = dict(
    engine="mcts", sims=100, c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0,
    dirichlet_alpha=0.3, temperature=0.0, tree_reuse=True, repetition_draws=True,
    prior_reshape=None, value_model=None, model_label="", value_label=None,
)


def side(model, **overrides):
    """A side config: SIDE_DEFAULTS plus overrides, with the model module."""
    unknown = set(overrides) - set(SIDE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown side options: {sorted(unknown)}")
    cfg = dict(SIDE_DEFAULTS, **overrides)
    if cfg["engine"] not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}, got {cfg['engine']!r}")
    cfg["model"] = model
    return cfg


def _root_value(cfg, board, device):
    """(value from the net that scores this side's leaves, its label), the
    side-to-move view; (None, label) for a policy-only net."""
    if cfg["value_model"] is not None:
        net, label = cfg["value_model"], cfg["value_label"]
    else:
        net, label = cfg["model"], cfg["model_label"]
    _, value = _forward_policy_value(net, board, device)
    return value, label


def _mcts_ply(cfg, board, device, generator, tree):
    """Search like match.select_mcts_move_reusing. -> (move, cands, extras, new tree)."""
    reuse_root = match._reuse_root(tree, board) if cfg["tree_reuse"] else None
    root = run_search(
        cfg["model"], board, device, num_simulations=cfg["sims"], c_puct=cfg["c_puct"],
        prior_temp=cfg["prior_temp"], dirichlet_eps=cfg["dirichlet_eps"],
        dirichlet_alpha=cfg["dirichlet_alpha"], generator=generator,
        value_model=cfg["value_model"], repetition_draws=cfg["repetition_draws"],
        reuse_root=reuse_root, prior_reshape=cfg["prior_reshape"],
    )
    move = pick_move(root, cfg["temperature"], generator)
    pi = root_visit_policy(root)
    temp = cfg["temperature"]
    sel = None
    if temp and temp > 0:
        # what pick_move samples from: visits ** (1/T), normalised (same
        # max-scaling as pick_move so tiny temperatures stay finite)
        visits = torch.tensor([root.children[m].n for m in pi], dtype=torch.float)
        scaled = (visits / visits.max()) ** (1.0 / temp)
        sel = dict(zip(pi, (scaled / scaled.sum()).tolist()))
    cands = [dict(uci=m.uci(), san=board.san(m), pi=pi[m],
                  sel=None if sel is None else sel[m], prior=edge.p,
                  q=edge.q if edge.n else None, n=edge.n)
             for m, edge in root.children.items()]
    # the move the engine would play at T=0 (pick_move's own tie rule)
    extras = dict(sims=root.sum_n, played_q=root.children[move].q,
                  argmax=pick_move(root, 0.0).uci())
    return move, cands, extras, (root, len(board.move_stack))


def _policy_ply(cfg, board, device, generator):
    """Policy head like match.select_move(engine='policy'). -> (move, cands, extras)."""
    logits = legal_move_logits(cfg["model"], board, device)
    moves = list(logits)
    values = torch.tensor([logits[m] for m in moves])
    prior = F.softmax(values, dim=0).tolist()
    temp = cfg["temperature"]
    if temp and temp > 0:
        pi = F.softmax(values / temp, dim=0).tolist()  # what select_policy_move samples
        sel = pi  # ...so it IS the selection probability
    else:
        pi, sel = prior, None  # engine plays argmax; the softmax keeps the logits' ranking
    # the arena's selector picks the move (a second forward, accepted)
    move = select_policy_move(cfg["model"], board, device, temperature=temp, generator=generator)
    cands = [dict(uci=m.uci(), san=board.san(m), pi=p, sel=None if sel is None else p,
                  prior=pr, q=None, n=0)
             for m, p, pr in zip(moves, pi, prior)]
    # select_policy_move's T=0 rule: first maximal logit in legal-move order
    argmax = moves[int(torch.argmax(values).item())].uci()
    return move, cands, dict(sims=None, played_q=None, argmax=argmax)


def _ply_record(ply, board, move, source, **extra):
    """A ply record with the fields every ply has; fen_after/check are set
    once the move is on the board (_after_push)."""
    rec = dict(ply=ply, side="w" if board.turn == chess.WHITE else "b", source=source,
               uci=move.uci(), san=board.san(move), fen_before=board.fen(),
               fen_after=None, check=False, sampled=False, sims=None, time_ms=0.0,
               root_value=None, root_value_white=None, root_value_model=None,
               played_q=None, cands=[])
    rec.update(extra)
    return rec


def _after_push(rec, board):
    rec["fen_after"] = board.fen()
    rec["check"] = board.is_check()


def _opening_records(moves):
    """Records for the opening plies _game_flow applied (all of `moves`)."""
    replay = chess.Board()
    records = []
    for i, move in enumerate(moves):
        rec = _ply_record(i, replay, move, "opening")
        replay.push(move)
        _after_push(rec, replay)
        records.append(rec)
    return records


def play_recorded_game(white, black, device, opening, max_plies, seed=0,
                       on_ply=None, should_stop=None):
    """Play one game and record every ply. -> record dict (§3 of the plan).

    `white`/`black` from side(); `opening` a list of chess.Move
    (match.random_opening); `on_ply(ply_record)` after each ply, once its
    fen_after is known; `should_stop()` checked before each search (ending
    "STOPPED", result "*").
    """
    device = torch.device(device)
    generator = torch.Generator().manual_seed(seed)
    sides = {chess.WHITE: white, chess.BLACK: black}
    trees = {chess.WHITE: None, chess.BLACK: None}  # colour -> (root, plies at search)
    t_start = time.perf_counter()
    plies = []

    def emit(rec):
        plies.append(rec)
        if on_ply is not None:
            on_ply(rec)

    def finish(result, ending):
        return dict(result=result, ending=ending, plies=plies,
                    total_ms=(time.perf_counter() - t_start) * 1000.0)

    game = match._game_flow(opening, max_plies)
    try:
        board = game.send(None)
    except StopIteration as done:  # the opening itself ended the game
        result, _, ending, uci = done.value
        for rec in _opening_records([chess.Move.from_uci(u) for u in uci]):
            emit(rec)
        return finish(result, ending)
    # _game_flow yields one live board; it survives the final StopIteration
    for rec in _opening_records(list(board.move_stack)):
        emit(rec)

    while True:
        if should_stop is not None and should_stop():
            return finish("*", "STOPPED")
        cfg = sides[board.turn]
        t0 = time.perf_counter()
        if cfg["engine"] == "mcts":
            move, cands, extras, trees[board.turn] = _mcts_ply(
                cfg, board, device, generator, trees[board.turn])
        else:
            move, cands, extras = _policy_ply(cfg, board, device, generator)
        value, value_label = _root_value(cfg, board, device)
        time_ms = (time.perf_counter() - t0) * 1000.0
        cands.sort(key=lambda c: (-c["pi"], c["uci"]))  # display order only
        white_sign = 1.0 if board.turn == chess.WHITE else -1.0
        rec = _ply_record(
            len(board.move_stack), board, move, "engine",
            sampled=move.uci() != extras["argmax"], sims=extras["sims"], time_ms=time_ms,
            root_value=value, root_value_white=None if value is None else white_sign * value,
            root_value_model=value_label, played_q=extras["played_q"], cands=cands)
        try:
            game.send(move)
        except StopIteration as done:
            result, _, ending, _ = done.value
            _after_push(rec, board)
            emit(rec)
            return finish(result, ending)
        _after_push(rec, board)
        emit(rec)
