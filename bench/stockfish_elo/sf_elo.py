"""gen_03 (MCTS) vs Stockfish with UCI_LimitStrength -> an Elo on Stockfish's scale.

    python bench/stockfish_elo/sf_elo.py --track 100:v1 200:v1 800:v1+ext 1600:v2:2600 3200:v2:2750
    python bench/stockfish_elo/sf_elo.py --track ... --dry-run   # games left per track, no play
    python bench/stockfish_elo/sf_elo.py --test                  # self-test, no Stockfish needed

Stockfish's UCI_Elo (1320..3190) is "CCRL Blitz Elo, approximately" (comment on
Skill in Stockfish's search.h). It is an engine-list scale, not a human pool:
the result is not a chess.com or FIDE rating.

How Stockfish is limited. With UCI_LimitStrength, search.h maps UCI_Elo to a
fractional skill level (sf_level below, the same cubic), and the search picks
its weakened move (a random choice among MultiPV 4) once iterative deepening
completes depth 1 + int(level) (Skill::time_to_pick). Searching deeper does not
change that move. So each Stockfish move is `go depth 1 + int(level)`
(sf_depth): the calibrated behaviour, independent of this machine's speed, with
no wasted search. Stockfish's pick is randomised (its own time-seeded PRNG), so
repeated openings still give different games.

Raw policy: sims 0 plays our side with the policy head alone (match's
select_policy_move: argmax over legal-move logits, temperature 0, no search).
Use it with a fixed track, e.g. --track 0:fixed:1320,1420,1520,1620,1720:1000,
so every net plays the same levels and openings; --compare DIR_A DIR_B then
gives the paired score difference A - B over the games both played.

Our side: gen_03 MCTS as in the arena (match.py defaults): temperature 0, no
Dirichlet noise, c_puct 1.5, prior_temp 1, repetition draws on, tree reuse on,
frozen CPU net, 1 thread. Openings: match.random_opening(pair_seed, open_plies),
each played twice with colours swapped (match.build_jobs convention).

Two fits per sims setting:
  fit_elo   the standard logistic, 400 points per factor of 10 in odds.
  fit_free  the same curve with a free scale; its elo is the Stockfish level
            where we score 50%, which does not depend on the slope. Against
            gen_03 the score falls slower across Stockfish levels than 400
            points predict (scale ~700-800), so fit_elo depends on which levels
            were played; fit_free does not, when the levels bracket 50%.

A track is one sims setting and a list of stages (PLANS). Each stage plays its
games at levels from a rule applied to the games of the earlier stages only, so
a rerun rebuilds the same jobs and skips the games already in games.jsonl.
  v1      pilot 30 games at each of 1400/1800/2200/2600, then 880 games at
          fit_elo -/+ 100 (the first run's design).
  +ext    one more stage: 240 games at fit_free -/+ 50.
  v2:G    pilot 30 games at each of G-225/G-75/G+75/G+225, then two stages of
          440 games at fit_free -/+ 50, the second refitted on the first.
  fixed:L1,L2,..:N  one stage, N games split over the listed levels (seed 0).
All tracks share one process pool: the first listed track with a job ready gets
the next free worker, so a track waiting for its stage to finish does not leave
workers idle. A game that reaches --max-plies counts as a draw (it is counted
in the summary).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import queue
import random
import sys
import time
from collections import Counter

import chess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

LOWEST_ELO, HIGHEST_ELO = 1320, 3190  # Skill::LowestElo / HighestElo
LN10_400 = math.log(10) / 400.0


# ---- pure functions (self-tested) ------------------------------------------

def sf_level(elo):
    """Stockfish's Skill(…, uci_elo).level (search.h, sf_17 and sf_19)."""
    e = (elo - LOWEST_ELO) / (HIGHEST_ELO - LOWEST_ELO)
    return min(max(((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438, 0.0), 19.0)


def sf_depth(elo):
    """The depth at which Stockfish picks its weakened move (time_to_pick)."""
    return 1 + int(sf_level(elo))


def expected(elo, level, scale=400.0):
    return 1.0 / (1.0 + 10.0 ** ((level - elo) / scale))


def _check_rows(rows):
    if not rows:
        raise ValueError("no games")
    total = sum(s for _, s in rows)
    if total == 0 or total == len(rows):
        raise ValueError(f"score {total}/{len(rows)}: no finite Elo fits")


def _solve_elo(agg, scale):
    """The E with sum n * (mean score - expected(E, level, scale)) = 0."""
    lo, hi = -2000.0, 7000.0
    for _ in range(100):  # the sum falls as E rises
        mid = (lo + hi) / 2
        if sum(s - n * expected(mid, lvl, scale) for lvl, (s, n) in agg.items()) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _aggregate(rows):
    agg = {}
    for lvl, s in rows:
        a = agg.setdefault(lvl, [0.0, 0])
        a[0] += s
        a[1] += 1
    return agg


def fit_elo(rows):
    """Maximum-likelihood Elo from rows of (level, score), score in {0, 0.5, 1}:
    the E with sum(score - expected(E, level)) = 0. -> (elo, se). A draw counts
    as half a win (the usual quasi-likelihood); se = 1/sqrt(Fisher information)
    under that binomial model, which with draws overstates the variance (it is
    conservative). Raises ValueError when every game was won or every game
    lost: then no finite E fits."""
    _check_rows(rows)
    agg = _aggregate(rows)
    elo = _solve_elo(agg, 400.0)
    info = LN10_400 ** 2 * sum(n * expected(elo, lvl) * (1 - expected(elo, lvl))
                               for lvl, (_, n) in agg.items())
    return elo, 1.0 / math.sqrt(info)


SCALE_GRID = [40.0 * 1.01 ** i for i in range(464)]  # 40 .. ~4000


def fit_free(rows):
    """fit_elo with a free scale: the (elo, scale) of maximum quasi-likelihood.
    -> (elo, se, scale). elo is the level where the expected score is 50%.
    se is from the 2x2 Fisher information (elo, k = ln10 / scale), so it
    includes the slope's uncertainty. Raises ValueError as fit_elo does, and
    when all games are at one level (the slope is then not identified)."""
    _check_rows(rows)
    agg = _aggregate(rows)
    if len(agg) < 2:
        raise ValueError("games at one level only: the scale is not identified")

    def loglik(elo, scale):
        ll = 0.0
        for lvl, (s, n) in agg.items():
            p = min(max(expected(elo, lvl, scale), 1e-12), 1 - 1e-12)
            ll += s * math.log(p) + (n - s) * math.log(1 - p)
        return ll

    best = max(((loglik(e, sc), e, sc) for sc in SCALE_GRID
                for e in [_solve_elo(agg, sc)]))
    _, elo, scale = best
    k = math.log(10) / scale
    i_ee = i_ek = i_kk = 0.0
    for lvl, (_, n) in agg.items():
        w = n * expected(elo, lvl, scale) * (1 - expected(elo, lvl, scale))
        d = elo - lvl
        i_ee += w * k * k
        i_ek += w * k * d
        i_kk += w * d * d
    det = i_ee * i_kk - i_ek * i_ek
    se = math.sqrt(i_kk / det) if det > 0 else float("inf")
    return elo, se, scale


def snap(x):
    return int(min(max(round(x / 10) * 10, LOWEST_ELO), HIGHEST_ELO))


def main_levels(elo, offset):
    """The two main-phase levels around a fit, inside Stockfish's range."""
    lo, hi = snap(elo - offset), snap(elo + offset)
    if lo == hi:  # both clamped to one end
        hi = snap(lo + 2 * offset) if lo == LOWEST_ELO else snap(hi - 2 * offset)
        lo, hi = min(lo, hi), max(lo, hi)
    return [lo, hi]


def paired_jobs(sims, level, n_games, seed0):
    """n_games jobs at one level: each opening twice, colours swapped."""
    jobs = []
    pair = 0
    while len(jobs) < n_games:
        for model_white in (True, False):
            if len(jobs) < n_games:
                jobs.append(dict(sims=sims, level=level, pair_seed=seed0 + pair,
                                 model_white=model_white))
        pair += 1
    return jobs


def job_key(j):
    return (j["sims"], j["level"], j["pair_seed"], j["model_white"])


def model_score(result, model_white):
    """Our model's score from a PGN result; '*' (ply cap) is a draw."""
    if result in ("1/2-1/2", "*"):
        return 0.5
    return 1.0 if (result == "1-0") == model_white else 0.0


# ---- plans: stages and their level rules --------------------------------------

def stage(name, rule, n_games, seed0):
    """rule: ("fixed", [levels]) | ("fit_elo", offset) | ("fit_free", offset)."""
    return dict(name=name, rule=rule, n_games=n_games, seed0=seed0)


def stage_levels(rule, prev_rows):
    kind, arg = rule
    if kind == "fixed":
        return sorted({snap(x) for x in arg})
    if kind == "fit_elo":
        return main_levels(fit_elo(prev_rows)[0], arg)
    if kind == "fit_free":
        return main_levels(fit_free(prev_rows)[0], arg)
    raise ValueError(f"unknown rule {rule!r}")


def stage_jobs(sims, levels, n_games, seed0):
    """n_games split over the levels, the first level takes the remainder."""
    jobs = []
    for i, lvl in enumerate(levels):
        n = n_games // len(levels) + (n_games % len(levels) if i == 0 else 0)
        jobs += paired_jobs(sims, lvl, n, seed0)
    return jobs


def plan(spec):
    """'SIMS:v1', 'SIMS:v1+ext', 'SIMS:v2:GUESS' or 'SIMS:fixed:L1,L2,..:N'
    -> (sims, [stages]). SIMS 0 = raw policy."""
    parts = spec.split(":")
    if len(parts) < 2:
        raise ValueError(f"bad track spec {spec!r}")
    sims, name = int(parts[0]), parts[1]
    if name in ("v1", "v1+ext") and len(parts) == 2:
        stages = [stage("pilot", ("fixed", [1400, 1800, 2200, 2600]), 120, 0),
                  stage("main", ("fit_elo", 100), 880, 10_000)]
        if name == "v1+ext":
            stages.append(stage("ext", ("fit_free", 50), 240, 20_000))
        return sims, stages
    if name == "v2" and len(parts) == 3:
        g = int(parts[2])
        return sims, [stage("pilot", ("fixed", [g - 225, g - 75, g + 75, g + 225]), 120, 0),
                      stage("main1", ("fit_free", 50), 440, 10_000),
                      stage("main2", ("fit_free", 50), 440, 20_000)]
    if name == "fixed" and len(parts) == 4:
        levels, n = [int(x) for x in parts[2].split(",")], int(parts[3])
        if n < len(levels):
            raise ValueError(f"bad track spec {spec!r}: fewer games than levels")
        return sims, [stage("fixed", ("fixed", levels), n, 0)]
    raise ValueError(f"bad track spec {spec!r}")


def paired_diff(recs_a, recs_b):
    """Score difference A - B over the games both played, matched on job_key
    (sims ignored: level, opening seed, colour). -> {level: (n, mean, se)}
    with key "all" for the pooled games; se = sd(differences) / sqrt(n).
    Raises ValueError when a side has two games with one key (e.g. a results
    dir holding several sims tracks): the match would then be ambiguous."""
    def key(r):
        return (r["level"], r["pair_seed"], r["model_white"])
    for recs in (recs_a, recs_b):
        if len({key(r) for r in recs}) != len(recs):
            raise ValueError("duplicate (level, seed, colour): compare single-track dirs")
    b = {key(r): r["score"] for r in recs_b}
    groups = {}
    for r in recs_a:
        if key(r) in b:
            d = r["score"] - b[key(r)]
            groups.setdefault(r["level"], []).append(d)
            groups.setdefault("all", []).append(d)
    out = {}
    for lvl, ds in groups.items():
        n, m = len(ds), sum(ds) / len(ds)
        var = sum((d - m) ** 2 for d in ds) / (n - 1) if n > 1 else float("nan")
        out[lvl] = (n, m, math.sqrt(var / n))
    return out


def rows_of(recs):
    return [(r["level"], r["score"]) for r in recs]


class Track:
    """One sims setting run stage by stage. next_job() gives the next job of the
    open stage, or None when the stage waits for its games in flight (or the
    track is finished). A stage opens when every game of the one before is in
    `done`; its levels come from the games of the earlier stages only."""

    def __init__(self, sims, stages, done, log=print):
        self.sims, self.stages, self.done, self.log = sims, stages, done, log
        self.i, self.prev, self.cur, self.queue = -1, [], [], []
        self.inflight, self.finished, self.history = 0, False, []

    def _open_next(self):
        self.prev += self.cur
        self.i += 1
        if self.i == len(self.stages):
            self.finished, self.cur, self.queue = True, [], []
            self.log(f"{describe(self.sims, self.records())} -> done")
            return
        st = self.stages[self.i]
        prev_rows = rows_of(self.records())
        levels = stage_levels(st["rule"], prev_rows)
        self.cur = stage_jobs(self.sims, levels, st["n_games"], st["seed0"])
        self.queue = [j for j in self.cur if job_key(j) not in self.done]
        self.history.append(dict(stage=st["name"], rule=list(st["rule"]), levels=levels,
                                 games=len(self.cur)))
        head = describe(self.sims, self.records()) if prev_rows else f"sims {self.sims}:"
        self.log(f"{head} -> {st['name']} at {levels}, {len(self.queue)}/{len(self.cur)} to play")

    def records(self):
        return [self.done[job_key(j)] for j in self.prev]

    def advance(self):
        """Open every stage whose predecessor is complete in `done`."""
        while not self.queue and self.inflight == 0 and not self.finished:
            self._open_next()

    def next_job(self):
        self.advance()
        if self.queue:
            self.inflight += 1
            return self.queue.pop(0)
        return None

    def on_result(self, rec):
        self.inflight -= 1

    def games_left(self):
        """Games still to play: the open stage's queue and in-flight games, plus
        every later stage in full (an upper bound: none of them is played yet)."""
        later = sum(st["n_games"] for st in self.stages[max(self.i + 1, 0):])
        return len(self.queue) + self.inflight + later


def describe(sims, recs):
    rows = rows_of(recs)
    out = f"sims {sims}: {len(rows)} games"
    try:
        e4, s4 = fit_elo(rows)
        out += f", fit_elo {e4:.0f} ± {s4:.0f}"
        ef, sf, sc = fit_free(rows)
        out += f", fit_free {ef:.0f} ± {sf:.0f} (scale {sc:.0f})"
    except ValueError as exc:
        out += f" ({exc})"
    return out


# ---- workers ------------------------------------------------------------------

_W = {}


def _init_worker(model_path, stockfish, open_plies, max_plies):
    import chess.engine
    import torch
    from play import load_model
    torch.set_num_threads(1)
    _W.update(model=load_model(model_path, torch.device("cpu"), inference=True),
              engine=chess.engine.SimpleEngine.popen_uci(stockfish),
              open_plies=open_plies, max_plies=max_plies)
    _W["engine"].configure({"Threads": 1, "Hash": 16, "UCI_LimitStrength": True})


def our_move(match, model, board, opts, tree):
    """Our side's move: sims 0 = the policy head's argmax (temperature 0),
    else MCTS reusing this side's tree. -> (move, tree)."""
    import torch
    if opts["sims"] == 0:
        return match.select_policy_move(model, board, torch.device("cpu"), 0.0), None
    return match.select_mcts_move_reusing(model, board, torch.device("cpu"), 0.0,
                                          opts, None, tree)


def _play(job):
    import chess.engine
    import torch
    import match
    t_start = time.perf_counter()
    opts = dict(sims=job["sims"], c_puct=1.5, prior_temp=1.0, dirichlet_eps=0.0,
                dirichlet_alpha=0.3, repetition_draws=True)
    eng = _W["engine"]
    eng.configure({"UCI_Elo": job["level"]})
    limit = chess.engine.Limit(depth=sf_depth(job["level"]))
    game_id = object()  # a new object: python-chess sends ucinewgame
    ours = chess.WHITE if job["model_white"] else chess.BLACK
    tree, t_ours, t_sf, move = None, 0.0, 0.0, None
    flow = match._game_flow(match.random_opening(job["pair_seed"], _W["open_plies"]),
                            _W["max_plies"])
    while True:
        try:
            board = flow.send(move)
        except StopIteration as done:
            result, plies, ending, uci = done.value
            break
        t0 = time.perf_counter()
        if board.turn == ours:
            move, tree = our_move(match, _W["model"], board, opts, tree)
            t_ours += time.perf_counter() - t0
        else:
            move = eng.play(board, limit, game=game_id).move
            t_sf += time.perf_counter() - t0
    return dict(job, sf_depth=sf_depth(job["level"]), result=result, plies=plies,
                ending=ending, score=model_score(result, job["model_white"]),
                t_ours=round(t_ours, 3), t_sf=round(t_sf, 3),
                wall=round(time.perf_counter() - t_start, 3), uci=uci)


# ---- driver ---------------------------------------------------------------------

def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done[job_key(rec)] = rec
    return done


def wall_per_game(done, sims):
    """Mean wall seconds per game at this sims setting (measured), else a
    linear guess from the first run: ~0.045 s per sim per game."""
    walls = [r["wall"] for r in done.values() if r["sims"] == sims]
    return sum(walls) / len(walls) if len(walls) >= 20 else 0.045 * sims + 1.0


def run_tracks(pool, tracks, done, out_path, workers, play=_play, log=print):
    """Keep `workers` games in flight; a free worker goes to the first track
    (in list order) with a job ready. Each result is appended to out_path
    (None: not written) before its track sees it."""
    results = queue.Queue()
    owner, inflight, n, t0 = {}, 0, 0, time.time()
    fh = open(out_path, "a") if out_path else None
    try:
        while True:
            while inflight < workers:
                for t in tracks:
                    job = t.next_job()
                    if job is not None:
                        break
                else:
                    break
                owner[job_key(job)] = t
                pool.apply_async(play, (job,), callback=results.put, error_callback=results.put)
                inflight += 1
            if inflight == 0:
                return
            rec = results.get()
            if isinstance(rec, BaseException):
                raise rec
            inflight -= 1
            if fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            done[job_key(rec)] = rec
            owner.pop(job_key(rec)).on_result(rec)
            n += 1
            if n % 20 == 0:
                left = {t.sims: t.games_left() for t in tracks if not t.finished}
                eta = sum(k * wall_per_game(done, s) for s, k in left.items()) / workers
                log(f"[{time.strftime('%H:%M')}] {n} games this run "
                    f"({n / (time.time() - t0) * 60:.1f}/min); left per sims {left}; "
                    f"ETA {eta / 60:.0f} min")
    finally:
        if fh:
            fh.close()


def summarise(track):
    recs = track.records()
    by_level = {}
    for r in sorted(recs, key=lambda r: r["level"]):
        c = by_level.setdefault(r["level"], Counter())
        c["W" if r["score"] == 1 else "L" if r["score"] == 0 else "D"] += 1
        c["unfinished"] += r["result"] == "*"
    rows = rows_of(recs)
    out = dict(sims=track.sims, games=len(recs), stages=track.history,
               levels={str(k): dict(v) for k, v in by_level.items()},
               mean_plies=sum(r["plies"] for r in recs) / len(recs),
               ours_s_per_game=sum(r["t_ours"] for r in recs) / len(recs),
               sf_s_per_game=sum(r["t_sf"] for r in recs) / len(recs))
    try:
        elo, se = fit_elo(rows)
        out.update(elo=elo, se=se, ci95=[elo - 1.96 * se, elo + 1.96 * se])
        ef, sf, sc = fit_free(rows)
        out.update(elo50=ef, se50=sf, ci95_50=[ef - 1.96 * sf, ef + 1.96 * sf], scale=sc)
    except ValueError as exc:
        out.update(error=str(exc))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="runs/default/expert_iter/gen_03/model.pth")
    p.add_argument("--stockfish", default="stockfish")
    p.add_argument("--track", nargs="+", default=["100:v1", "200:v1", "800:v1"],
                   help="SIMS:v1 | SIMS:v1+ext | SIMS:v2:GUESS, in priority order")
    p.add_argument("--open-plies", type=int, default=6)
    p.add_argument("--max-plies", type=int, default=300)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--out", default="bench/stockfish_elo/results")
    p.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"),
                   help="paired score difference A - B from two --out dirs, play nothing")
    p.add_argument("--dry-run", action="store_true",
                   help="print each track's state and games left, play nothing")
    p.add_argument("--test", action="store_true", help="self-test the pure functions and exit")
    args = p.parse_args(argv)
    if args.test:
        return self_test()
    if args.compare:
        a, b = (list(load_done(os.path.join(d, "games.jsonl")).values()) for d in args.compare)
        res = paired_diff(a, b)
        for lvl in sorted(res, key=lambda k: (k == "all", k)):
            n, m, se = res[lvl]
            print(f"{lvl}: n {n}, A - B {m:+.4f} ± {se:.4f}")
        return 0

    os.makedirs(args.out, exist_ok=True)
    games_path = os.path.join(args.out, "games.jsonl")
    done = load_done(games_path)
    tracks = [Track(*plan(spec), done) for spec in args.track]
    if args.dry_run:
        for t in tracks:
            t.advance()
            left = t.games_left()
            print(f"sims {t.sims}: stage {min(t.i + 1, len(t.stages))}/{len(t.stages)}, {left} games left, "
                  f"~{left * wall_per_game(done, t.sims) / args.workers / 60:.0f} min at "
                  f"{args.workers} workers alone")
        return 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init_worker,
                  initargs=(args.model, args.stockfish, args.open_plies, args.max_plies)) as pool:
        run_tracks(pool, tracks, done, games_path, args.workers, log=lambda m: print(m, flush=True))
    meta = dict(model=args.model, stockfish=args.stockfish, open_plies=args.open_plies,
                max_plies=args.max_plies, tracks=args.track)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(dict(meta=meta, results=[summarise(t) for t in tracks]), fh, indent=1)
    return 0


# ---- self-test -------------------------------------------------------------------

class _SyncPool:
    """apply_async that runs the job at once (for the scheduler self-test)."""

    def apply_async(self, fn, args, callback, error_callback):
        try:
            callback(fn(*args))
        except Exception as exc:  # noqa: BLE001 - handed to the scheduler, as Pool does
            error_callback(exc)


def _simulate(true_elo, scale, rng):
    def play(job):
        p = expected(true_elo, job["level"], scale)
        d = 0.3 * min(p, 1 - p) * 2
        u = rng.random()
        score = 1.0 if u < p - d / 2 else 0.5 if u < p + d / 2 else 0.0
        result = {1.0: "1-0", 0.5: "1/2-1/2", 0.0: "0-1"}[score]
        if not job["model_white"]:
            result = {"1-0": "0-1", "0-1": "1-0"}.get(result, result)
        return dict(job, result=result, score=score, plies=80, t_ours=1.0, t_sf=0.1,
                    wall=1.1, ending="x")
    return play


def self_test():
    # sf_level: the cubic's ends and a hand value
    # (e = 0.5: ((37.2473/2 - 40.8525)/2 + 22.2943)/2 - 0.311438 = 5.2785)
    # (e = 1: 37.2473 - 40.8525 + 22.2943 - 0.311438 = 18.3777; the 19 clamp is never hit)
    assert sf_level(LOWEST_ELO) == 0.0 and abs(sf_level(HIGHEST_ELO) - 18.3777) < 1e-3
    assert abs(sf_level(2255) - 5.2785) < 1e-3, sf_level(2255)
    assert sf_depth(LOWEST_ELO) == 1 and sf_depth(HIGHEST_ELO) == 19
    depths = [sf_depth(e) for e in range(LOWEST_ELO, HIGHEST_ELO + 1, 10)]
    assert depths == sorted(depths), "depth must not fall as Elo rises"

    # fit_elo recovers a known Elo from simulated games (with draws)
    rng = random.Random(0)

    def sim_rows(true, scale, levels, n):
        rows = []
        for lvl in levels * n:
            p = expected(true, lvl, scale)
            d = 0.3 * min(p, 1 - p) * 2  # draws, symmetric around the expectation
            u = rng.random()
            rows.append((lvl, 1.0 if u < p - d / 2 else 0.5 if u < p + d / 2 else 0.0))
        return rows

    rows = sim_rows(2050.0, 400.0, (1900, 2100, 2300), 2000)
    elo, se = fit_elo(rows)
    assert abs(elo - 2050) < 4 * se, (elo, se)
    assert 3 < se < 10, se
    # se at 50% is about 347 / sqrt(n) (no draws)
    _, se_100 = fit_elo([(2000, 1.0)] * 50 + [(2000, 0.0)] * 50)
    assert abs(se_100 - 400 / math.log(10) / 0.5 / 10) < 0.1, se_100

    # fit_free: on 400-scale data it agrees with fit_elo; on flatter data it
    # finds the 50% point and the scale, where fit_elo with off-centre levels
    # is biased (the failure seen at 800 sims: both levels below the 50% point)
    ef, sf_, sc = fit_free(rows)
    assert abs(ef - elo) < 2 * se and abs(sc - 400) < 40, (ef, elo, sc)
    flat = sim_rows(2500.0, 750.0, (2170, 2370), 3000)
    ef, sf_, sc = fit_free(flat)
    assert abs(ef - 2500) < 4 * sf_ and abs(sc - 750) < 0.15 * 750, (ef, sf_, sc)
    e4, s4 = fit_elo(flat)
    assert 2500 - e4 > 4 * s4, (e4, s4)  # the 400-point fit lands well below 2500

    # a fit that cannot exist raises
    for fit in (fit_elo, fit_free):
        for bad in ([(2000, 1.0)] * 5, [(2000, 0.0)] * 5, []):
            try:
                fit(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"{fit.__name__}({bad!r}) did not raise")
    try:
        fit_free([(2000, 1.0), (2000, 0.0)])
    except ValueError:
        pass
    else:
        raise AssertionError("fit_free on one level did not raise")

    # main levels: inside the range, two distinct levels
    assert main_levels(2047, 100) == [1950, 2150]
    assert main_levels(1000, 100) == [1320, 1520]
    assert main_levels(4000, 100) == [2990, 3190]

    # paired jobs: each opening twice, colours swapped, keys unique
    jobs = paired_jobs(100, 2000, 5, seed0=0)
    assert [(j["pair_seed"], j["model_white"]) for j in jobs] == [
        (0, True), (0, False), (1, True), (1, False), (2, True)]
    assert len({job_key(j) for j in paired_jobs(100, 2000, 400, 0) + paired_jobs(100, 2000, 400, 10_000)}) == 800

    # paired_diff: matched on (level, seed, colour), unmatched games dropped
    ra = [dict(level=1320, pair_seed=0, model_white=True, score=1.0),
          dict(level=1320, pair_seed=0, model_white=False, score=0.5),
          dict(level=1420, pair_seed=0, model_white=True, score=0.0),
          dict(level=1420, pair_seed=9, model_white=True, score=1.0)]
    rb = [dict(level=1320, pair_seed=0, model_white=True, score=0.0),
          dict(level=1320, pair_seed=0, model_white=False, score=0.5),
          dict(level=1420, pair_seed=0, model_white=True, score=0.5)]
    pd = paired_diff(ra, rb)
    assert pd[1320][:2] == (2, 0.5) and abs(pd[1320][2] - 0.5) < 1e-12, pd
    try:
        paired_diff(ra + ra[:1], rb)
    except ValueError:
        pass
    else:
        raise AssertionError("paired_diff accepted duplicate keys")
    assert pd["all"][0] == 3 and abs(pd["all"][1] - 1 / 6) < 1e-12 and math.isnan(pd[1420][2]), pd

    assert model_score("1-0", True) == 1 and model_score("1-0", False) == 0
    assert model_score("0-1", False) == 1 and model_score("*", True) == 0.5

    # plan v1 rebuilds the first run's jobs: pilot 30 per level at seed 0,
    # main 440 + 440 at seed 10000
    sims, stages = plan("800:v1")
    pilot = stage_jobs(sims, stage_levels(stages[0]["rule"], []), 120, 0)
    assert pilot == [j for lvl in (1400, 1800, 2200, 2600) for j in paired_jobs(800, lvl, 30, 0)]
    main = stage_jobs(800, [2170, 2370], 880, 10_000)
    assert main == paired_jobs(800, 2170, 440, 10_000) + paired_jobs(800, 2370, 440, 10_000)
    assert stage_levels(("fixed", [2975, 3300]), []) == [2980, 3190]  # snapped, clamped
    sims, stages = plan("0:fixed:1320,1420:400")
    assert sims == 0 and len(stages) == 1
    st = stages[0]
    assert stage_jobs(0, stage_levels(st["rule"], []), st["n_games"], st["seed0"]) == (
        paired_jobs(0, 1320, 200, 0) + paired_jobs(0, 1420, 200, 0))

    # our_move: sims 0 calls the policy at temperature 0, sims > 0 the MCTS
    class _Stub:
        def __init__(self):
            self.calls = []

        def select_policy_move(self, model, board, device, temperature):
            self.calls.append(("policy", temperature))
            return "p"

        def select_mcts_move_reusing(self, model, board, device, temperature, opts, vm, tree):
            self.calls.append(("mcts", temperature, opts["sims"], tree))
            return "m", "t2"
    stub = _Stub()
    assert our_move(stub, None, None, dict(sims=0), "t1") == ("p", None)
    assert our_move(stub, None, None, dict(sims=100), "t1") == ("m", "t2")
    assert stub.calls == [("policy", 0.0), ("mcts", 0.0, 100, "t1")], stub.calls
    for bad in ("800", "800:v3", "800:v2", "800:v1:5", "0:fixed:1320", "0:fixed:x:4",
                "0:fixed:1320:0", "0:fixed:1320,1420:-4", "0:fixed:1320,1420:1"):
        try:
            plan(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"plan({bad!r}) did not raise")

    # scheduler: two tracks on one pool, every stage played, the final fit finds
    # the simulated 50% point; a rerun on the same `done` plays nothing
    logs = []
    done = {}
    tracks = [Track(*plan("1600:v2:2400"), done, log=logs.append),
              Track(*plan("3200:v1+ext"), done, log=logs.append)]
    play = _simulate(2600.0, 750.0, random.Random(1))
    run_tracks(_SyncPool(), tracks, done, None, workers=4, play=play, log=logs.append)
    assert all(t.finished for t in tracks)
    assert len([k for k in done if k[0] == 1600]) == 1000
    assert len([k for k in done if k[0] == 3200]) == 1240
    assert [h["stage"] for h in tracks[0].history] == ["pilot", "main1", "main2"]
    ef, sf_, _ = fit_free(rows_of(tracks[0].records()))
    assert abs(ef - 2600) < 4 * sf_, (ef, sf_)
    lv2 = tracks[0].history[2]["levels"]
    assert lv2[1] - lv2[0] == 100 and abs((lv2[0] + lv2[1]) / 2 - 2600) < 120, lv2
    again = [Track(*plan("1600:v2:2400"), done, log=logs.append)]
    calls = []
    run_tracks(_SyncPool(), again, done, None, workers=4,
               play=lambda j: calls.append(j), log=logs.append)
    assert not calls and again[0].finished
    assert [h["levels"] for h in again[0].history] == [h["levels"] for h in tracks[0].history]
    # a worker error reaches the driver
    try:
        run_tracks(_SyncPool(), [Track(*plan("100:v1"), {}, log=logs.append)], {}, None,
                   workers=2, play=lambda j: 1 / 0, log=logs.append)
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("a worker error was swallowed")
    print("sf_elo self-test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
