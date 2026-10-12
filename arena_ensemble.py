"""Arena: an ensemble of two value heads (side A) vs the base checkpoint (side B).

`match.py` takes value models as checkpoint paths and loads them with
`play.load_model`; a ValueEnsemble is not a checkpoint, so it cannot be named on
that command line. This driver reuses match.py's worker machinery unchanged and
only swaps in its own pool initializer, which builds the ensemble inside each
worker. Everything else -- paired openings, colour reversal, the ply cap, the
tally -- is match.py's code, so results are directly comparable with other
match.py arenas played under the same rules, with one exception: this driver
plays eager nets (play.load_model default), as match.py --cpu-freeze off does;
match.py's default (--cpu-freeze on, on CPU) plays the frozen net, whose
rounding differs by ~1e-5, so near-tie moves can differ. Compare against a
match.py arena run with --cpu-freeze off. Since games are adjudicated at
threefold repetition (chess_engine/rules.py), arenas from before that change
(fivefold adjudication) are not comparable.

    python arena_ensemble.py --games 500 --workers 6 --seed 0

Default configuration is the one the experiment asks for: side A searches with
the incumbent's priors and a leaf value averaged between the incumbent's own
head and the self-play-trained vnet_fb2; side B is the plain incumbent.
"""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor

import torch

import match
from play import load_model
from chess_engine.value_ensemble import ValueEnsemble

INCUMBENT = "runs/10m/checkpoint/saved_models/model_225000.pth"
VNET_FB2 = "runs/10m/value_net/model_225000_vnet_fb2.pth"


def _init_worker(base_path, member_path, weights, device_str, max_plies,
                 temperature, open_plies, mcts_opts):
    """Populate match._CFG in this worker, with an ensemble as A's value model."""
    torch.set_num_threads(1)
    device = torch.device(device_str)
    base = load_model(base_path, device)
    member = load_model(member_path, device)
    match._CFG.update(
        device=device,
        model_a=base,
        model_b=load_model(base_path, device),
        value_a=ValueEnsemble(base, [base, member], weights=weights).eval(),
        value_b=None,
        max_plies=max_plies,
        engine_a="mcts",
        engine_b="mcts",
        temperature=temperature,
        open_plies=open_plies,
        mcts_opts_a=mcts_opts,
        mcts_opts_b=mcts_opts,
    )


def elo(a_points, wins, draws, completed):
    """Elo and its standard error from the paired score, A's perspective."""
    p = a_points / completed
    if p <= 0 or p >= 1:
        return float("inf") * (1 if p else -1), float("nan")
    e = -400 * math.log10(1 / p - 1)
    var = (wins + 0.25 * draws) / completed - p ** 2
    se = math.sqrt(var / completed) * 400 / (math.log(10) * p * (1 - p))
    return e, se


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=INCUMBENT,
                        help="trunk for both sides, and A's first value member")
    parser.add_argument("--member", default=VNET_FB2,
                        help="A's second value member")
    parser.add_argument("--weights", type=float, nargs=2, default=[1.0, 1.0],
                        metavar=("W_BASE", "W_MEMBER"),
                        help="member weights, normalized (default: equal)")
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--sims", type=int, default=100)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--prior-temp", type=float, default=1.0)
    parser.add_argument("--open-plies", type=int, default=6)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--repetition-draws", default="on", choices=["on", "off"],
                        help="both sides: score repeated positions in the search "
                             "as draws (off = fivefold only). Games are "
                             "adjudicated at threefold either way")
    args = parser.parse_args()

    mcts_opts = {"sims": args.sims, "c_puct": args.c_puct,
                 "prior_temp": args.prior_temp, "dirichlet_eps": 0.0,
                 "dirichlet_alpha": 0.3,
                 "repetition_draws": args.repetition_draws == "on"}
    w = [x / sum(args.weights) for x in args.weights]

    print(f"Model A: {args.base}  (engine=mcts)  "
          f"value=ENSEMBLE[{w[0]:.2f}*base + {w[1]:.2f}*{args.member}]")
    print(f"Model B: {args.base}  (engine=mcts)  value=own head")
    print(f"{args.games} games | c_puct={args.c_puct} | sims={args.sims} | "
          f"repetition_draws={args.repetition_draws} | "
          f"device={args.device} | workers={args.workers}\n")

    jobs = match.build_jobs(args.games, args.seed)
    init_args = (args.base, args.member, args.weights, args.device,
                 args.max_plies, args.temperature, args.open_plies, mcts_opts)
    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=_init_worker,
                                 initargs=init_args) as ex:
            results = list(ex.map(match._play_job, jobs))
    else:
        _init_worker(*init_args)
        results = [match._play_job(job) for job in jobs]
    dt = time.time() - t0

    tally = {"A": 0, "B": 0, "draw": 0, "unfinished": 0}
    total_plies = 0
    for _, a_is_white, result, plies, *_ in results:
        tally[match.score_for_a(result, a_is_white)] += 1
        total_plies += plies

    n = len(results)
    completed = tally["A"] + tally["B"] + tally["draw"]
    a_points = tally["A"] + 0.5 * tally["draw"]
    print(f"  A wins:     {tally['A']:>3}")
    print(f"  B wins:     {tally['B']:>3}")
    print(f"  draws:      {tally['draw']:>3}")
    print(f"  unfinished: {tally['unfinished']:>3}  (hit {args.max_plies}-ply cap)")
    if completed:
        e, se = elo(a_points, tally["A"], tally["draw"], completed)
        print(f"\n  A score: {a_points:.1f}/{completed} completed "
              f"({tally['A']}-{tally['B']}-{tally['draw']} W-L-D)")
        print(f"  Elo(A vs B): {e:+.1f} +/- {se:.1f}")
    print(f"  avg length {total_plies / n:.0f} plies | {dt:.1f}s total | "
          f"{dt / n:.2f}s/game")


if __name__ == "__main__":
    main()
