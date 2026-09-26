"""REINFORCE RL of the policy network against a pool of its own earlier versions.

Stage 2 of the AlphaGo-2016 pipeline (Silver et al. 2016, Methods,
"Reinforcement learning of policy networks"); the plan is
tasks/todo_rl_policy.md in the main checkout. No search, no value network.

    learner <- SL policy; pool <- [SL policy]
    for it in 0..N-1:
        every pool_every iterations: freeze a copy of the learner into the pool
        play `games` games, learner vs a uniformly drawn pool member per game,
            learner White in even-numbered games; both sides sample at temperature
        z = +1 / 0 / -1 from the learner's side (ply cap -> 0)
        one Adam step on  -mean_t[ z * log p(a_t | s_t) ]  over the learner's moves

Usage:
    python -m chess_engine.rl_policy \\
        --sl runs/default/policy/policy_sl_130000.pth \\
        --out-dir runs/default/rl_policy --tag lr1e-4_s0 [--resume] ...

Everything lands in <out-dir>/<tag>/:
    config.json                 CLI values + sl sha256 + git HEAD + start time
    pool/pool_XXXXX.pth         frozen snapshots (pool_00000 == --sl)
    checkpoint/                 learner_XXXXX.pth, optimizer.pth, state.json
    final/policy_rl_N.pth       the deliverable (+ .meta.json)
    train.jsonl, monitor.jsonl  one JSON object per iteration / monitor pass

The learner is ALWAYS in eval() mode, in the workers and in the update:
BatchNorm uses the SL checkpoint's running statistics throughout, so the
gradient is taken on exactly the policy that sampled the moves and BN
statistics never drift (gradients still reach the conv weights and the BN
affine parameters). Re-estimating BN statistics on self-play would be a
separate, deliberate experiment.

Exit codes: 0 done, 1 refused (bad arguments / inconsistent state / run
locked), 2 non-finite loss, 3 an abort rule tripped (collapse, never moved).
"""

import argparse
import datetime
import fcntl
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import chess
import numpy as np
import torch

from chess_engine.detach_policy import _under_saved_models, sha256_file
from chess_engine.model.model import PolicyModel, is_policy_only
from chess_engine.utils.state import createStateObj
from chess_engine.utils.utils import _MOVE_ENCODING_TABLE

N_MOVES = 64 * 73  # flat index = from_sq * 73 + plane

PROBE_PGN = "data/validation/lichess_elite_2020-06.pgn"
PROBE_SKIP_GAMES = 300    # the repo's held-out convention skips the first 300 games
PROBE_POSITIONS = 2048
ARENA_MAX_PLIES = 300
ARENA_OPEN_PLIES = 6
ARENA_SEED = 1_000_000    # openings disjoint from match.py's gate seeds 0, 1, 2

# Abort rules (plan §7), fixed in advance.
COLLAPSE_ENTROPY = 0.05
COLLAPSE_KL = 5.0
NEVER_MOVED_IT = 500
NEVER_MOVED_KL = 1e-3
NEVER_MOVED_TOP1 = 0.999

# Config keys that must not change across --resume (workers sets the per-job
# RNG streams, so it is locked too).
LOCKED_KEYS = ("sl_sha256", "games", "workers", "lr", "grad_clip", "pool_every",
               "temperature", "max_plies", "seed")

UPDATE_CHUNK = 4096  # positions per forward/backward; gradients accumulate

_POOL_RE = re.compile(r"^pool_(\d+)\.pth$")
_LAUNCHER_FILES = {"train.log", "train.pid", ".lock"}  # nohup launcher + run lock


# ---------------------------------------------------------------------------
# Encoding helpers
# ---------------------------------------------------------------------------

def legal_flat_indices(board):
    """(legal moves, int64 array of their flat policy indices), same order.

    Canonicalizes Black-to-move moves exactly like create_legal_mask. A legal
    move that does not encode is impossible in the 73-plane space: raise.
    """
    rotate = board.turn == chess.BLACK
    moves = list(board.legal_moves)
    idx = np.empty(len(moves), dtype=np.int64)
    for i, move in enumerate(moves):
        from_sq = 63 - move.from_square if rotate else move.from_square
        to_sq = 63 - move.to_square if rotate else move.to_square
        encoding = _MOVE_ENCODING_TABLE.get((from_sq, to_sq, move.promotion))
        if encoding is None:
            raise ValueError(f"legal move {move.uci()} has no 73-plane encoding "
                             f"in {board.fen()}")
        idx[i] = encoding[0] * 73 + encoding[1]
    return moves, idx


def sample_move(logits_flat, moves, idx, temperature, gen):
    """Sample over the legal moves only; returns (chess.Move, flat index).

    The Move object comes from `moves`, never from decoding the index (queen
    promotions share an index with the plain pawn move).
    """
    probs = torch.softmax(logits_flat[torch.from_numpy(idx)] / temperature, dim=0)
    k = int(torch.multinomial(probs, 1, generator=gen))
    return moves[k], int(idx[k])


def state_int8(board):
    """createStateObj(board) as int8 (lossless: every entry is -1, 0 or 1)."""
    return createStateObj(board).to(torch.int8).numpy()


def flatten_logits(logits):
    """(B, 73, 8, 8) -> (B, 4672) in the from_sq * 73 + plane layout."""
    return logits.permute(0, 2, 3, 1).reshape(logits.shape[0], N_MOVES)


def z_for_learner(result, learner_white):
    """+1 / -1 for a learner win / loss; 0 for a draw or '*' (ply cap)."""
    if result == "1-0":
        return 1.0 if learner_white else -1.0
    if result == "0-1":
        return -1.0 if learner_white else 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Playing one batch of games (inside a worker)
# ---------------------------------------------------------------------------

@dataclass
class GameRecord:
    states: np.ndarray    # (n, 21, 8, 8) int8, learner-side positions only
    actions: np.ndarray   # (n,) int64 flat index of the learner's move
    masks: np.ndarray     # (n, 4672) bool, True at every legal flat index
    z: float              # +1 / 0 / -1 from the learner's side
    opponent_id: int
    learner_white: bool
    plies: int
    result: str           # "1-0", "0-1", "1/2-1/2" or "*" (ply cap)


def play_games(learner, opponents, opponent_ids, learner_white, seed,
               temperature=1.0, max_plies=400):
    """Play len(opponent_ids) games in lockstep from the initial position.

    learner / opponents[id]: PolicyModel in eval mode on CPU. Every ply, the
    active boards are grouped by the net to move and each group gets one
    batched forward. One torch.Generator seeded with `seed` drives every
    sample, so the same seed and weights reproduce the same games.
    """
    gen = torch.Generator().manual_seed(seed)
    n = len(opponent_ids)
    boards = [chess.Board() for _ in range(n)]
    states = [[] for _ in range(n)]
    actions = [[] for _ in range(n)]
    legal = [[] for _ in range(n)]
    active = list(range(n))
    with torch.no_grad():
        while active:
            groups = {}  # None = learner to move, else the opponent's pool id
            for g in active:
                learner_to_move = (boards[g].turn == chess.WHITE) == learner_white[g]
                groups.setdefault(None if learner_to_move else opponent_ids[g], []).append(g)
            for key, games in groups.items():
                net = learner if key is None else opponents[key]
                x_int8 = [state_int8(boards[g]) for g in games]
                logits = flatten_logits(net(torch.from_numpy(np.stack(x_int8)).float()))
                for row, g, x in zip(logits, games, x_int8):
                    moves, idx = legal_flat_indices(boards[g])
                    move, action = sample_move(row, moves, idx, temperature, gen)
                    if key is None:
                        states[g].append(x)
                        actions[g].append(action)
                        legal[g].append(idx)
                    boards[g].push(move)
            active = [g for g in active
                      if not boards[g].is_game_over()
                      and len(boards[g].move_stack) < max_plies]

    records = []
    for g, board in enumerate(boards):
        result = board.result() if board.is_game_over() else "*"
        masks = np.zeros((len(legal[g]), N_MOVES), dtype=bool)
        for row, idx in enumerate(legal[g]):
            masks[row, idx] = True
        records.append(GameRecord(
            states=(np.stack(states[g]) if states[g]
                    else np.zeros((0, 21, 8, 8), dtype=np.int8)),
            actions=np.asarray(actions[g], dtype=np.int64),
            masks=masks,
            z=z_for_learner(result, learner_white[g]),
            opponent_id=int(opponent_ids[g]),
            learner_white=bool(learner_white[g]),
            plies=len(board.move_stack),
            result=result,
        ))
    return records


# ---------------------------------------------------------------------------
# Worker plumbing
# ---------------------------------------------------------------------------

_W = {}


def pool_path(pool_dir, pool_id):
    return os.path.join(pool_dir, f"pool_{pool_id:05d}.pth")


def _worker_init(pool_dir):
    torch.set_num_threads(1)
    _W.update(learner=PolicyModel().eval(), pool={}, pool_dir=pool_dir)


def _load_policy(path):
    model = PolicyModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True),
                          strict=True)
    return model.eval()


def _play_job(job):
    """job = {learner_sd, opponent_ids, learner_white, seed, temperature, max_plies}."""
    learner = _W["learner"]
    learner.load_state_dict(job["learner_sd"], strict=True)
    for pool_id in set(job["opponent_ids"]) - set(_W["pool"]):
        _W["pool"][pool_id] = _load_policy(pool_path(_W["pool_dir"], pool_id))
    return play_games(learner, _W["pool"], job["opponent_ids"], job["learner_white"],
                      job["seed"], job["temperature"], job["max_plies"])


def build_jobs(learner_sd, opponent_ids, workers, it, seed, temperature, max_plies):
    """Split the iteration's games into `workers` jobs of consecutive games.

    Colour alternates by global game index (White iff even), so an even chunk
    size keeps every job colour-balanced as well.
    """
    games = len(opponent_ids)
    per_job = games // workers
    return [{
        "learner_sd": learner_sd,
        "opponent_ids": [int(i) for i in opponent_ids[s * per_job:(s + 1) * per_job]],
        "learner_white": [g % 2 == 0 for g in range(s * per_job, (s + 1) * per_job)],
        "seed": seed * 1_000_003 + it * 1_000 + s,
        "temperature": temperature,
        "max_plies": max_plies,
    } for s in range(workers)]


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def reinforce_loss(logits, actions, masks, z, temperature=1.0):
    """-mean(z * log p(a|s)), p = softmax(logits / temperature) over legal moves:
    the distribution sample_move drew the actions from.

    logits (B,73,8,8) from the learner in eval mode; actions (B,) int64 flat;
    masks (B,4672) bool; z (B,) float32 (each position carries its game's z).
    """
    if logits.requires_grad and logits.device.type == "mps":
        logits.register_hook(lambda grad: grad.contiguous())  # MPS conv-backward crash
    flat = (flatten_logits(logits) / temperature).masked_fill(~masks, float("-inf"))
    logp = torch.log_softmax(flat, dim=1).gather(1, actions[:, None]).squeeze(1)
    return -(z * logp).mean()


def update_step(learner, opt, batch, grad_clip, temperature=1.0, chunk=UPDATE_CHUNK):
    """One Adam step on the REINFORCE loss over every position in `batch`.

    The learner stays in eval() mode (frozen BN statistics), so the chunked
    forward/backward below accumulates exactly the full-batch gradient.
    Returns (loss, grad_norm); on a non-finite loss or gradient returns
    (loss, None) and does NOT step.
    """
    states, actions, masks, z = batch
    n = len(actions)
    learner.eval()
    opt.zero_grad()
    total = torch.zeros((), device=states.device)
    for s in range(0, n, chunk):
        part = slice(s, s + chunk)
        loss = reinforce_loss(learner(states[part]), actions[part], masks[part],
                              z[part], temperature)
        loss = loss * (len(actions[part]) / n)
        loss.backward()
        total += loss.detach()
    loss = float(total)
    if not math.isfinite(loss):
        return loss, None
    grad_norm = float(torch.nn.utils.clip_grad_norm_(learner.parameters(), grad_clip))
    if not math.isfinite(grad_norm):
        return loss, None
    opt.step()
    return loss, grad_norm


def collate(records, device):
    """Stack every learner position of an iteration onto `device`."""
    states = torch.from_numpy(np.concatenate([r.states for r in records])).float()
    actions = torch.from_numpy(np.concatenate([r.actions for r in records]))
    masks = torch.from_numpy(np.concatenate([r.masks for r in records]))
    z = torch.from_numpy(np.concatenate(
        [np.full(len(r.actions), r.z, dtype=np.float32) for r in records]))
    return states.to(device), actions.to(device), masks.to(device), z.to(device)


def iteration_stats(records):
    """Game outcomes from the learner's side, overall and per opponent."""
    per_opponent = {}
    for r in records:
        w, d, l = per_opponent.setdefault(str(r.opponent_id), [0, 0, 0])
        per_opponent[str(r.opponent_id)] = [w + (r.z > 0), d + (r.z == 0), l + (r.z < 0)]
    wins = sum(r.z > 0 for r in records)
    draws = sum(r.z == 0 for r in records)
    return {
        "n_games": len(records),
        "W": wins,
        "D": draws,
        "L": len(records) - wins - draws,
        "unfinished": sum(r.result == "*" for r in records),
        "mean_plies": round(float(np.mean([r.plies for r in records])), 2),
        "score": round((wins + 0.5 * draws) / len(records), 4),
        "per_opponent": dict(sorted(per_opponent.items(), key=lambda kv: int(kv[0]))),
    }


# ---------------------------------------------------------------------------
# Monitor (plan §7)
# ---------------------------------------------------------------------------

def build_probe(path=PROBE_PGN, n=PROBE_POSITIONS):
    """(X (n,21,8,8) float32, masks (n,4672) bool): held-out human positions."""
    from chess_engine.utils.dataloader import DataLoader

    loader = DataLoader(path, training_mode=False)
    loader.get_data(PROBE_SKIP_GAMES)  # discard: the held-out convention
    xs, ms = [], []
    while len(xs) < n:
        X, _, _, legal_masks = loader.get_data(30)
        if len(X) != len(legal_masks):
            raise RuntimeError(f"probe: {len(X)} states vs {len(legal_masks)} masks")
        if not X:
            raise RuntimeError(f"probe: {path} yielded no positions")
        xs.extend(X)
        ms.extend(legal_masks)
    X = torch.stack(xs[:n]).float()
    masks = torch.stack(ms[:n]).reshape(n, N_MOVES)
    if not bool(masks.any(dim=1).all()):
        raise RuntimeError("probe: a position has no legal move")
    return X, masks


def masked_log_probs(model, X, masks):
    """log p over legal moves (-inf elsewhere), eval mode, no grad."""
    with torch.no_grad():
        flat = flatten_logits(model(X)).masked_fill(~masks, float("-inf"))
        return torch.log_softmax(flat, dim=1)


def policy_drift(logp, logp_sl, masks):
    """kl_sl = KL(p || p_SL), entropy of p, top1 agreement; legal moves only."""
    p = logp.exp()  # exactly 0 off the legal set
    lp = logp.masked_fill(~masks, 0.0)
    lq = logp_sl.masked_fill(~masks, 0.0)
    return {
        "kl_sl": float((p * (lp - lq)).sum(dim=1).mean()),
        "entropy": float(-(p * lp).sum(dim=1).mean()),
        "top1_agree": float((logp.argmax(dim=1) == logp_sl.argmax(dim=1)).float().mean()),
    }


def elo_from_counts(wins, losses, draws):
    """(score, Elo, SE) over completed games, plan §8; Elo/SE None at 0 or 1."""
    n = wins + losses + draws
    if n == 0:
        return None, None, None
    p = (wins + 0.5 * draws) / n
    if p <= 0.0 or p >= 1.0:
        return p, None, None
    elo = -400.0 * math.log10(1.0 / p - 1.0)
    var = max((wins + 0.25 * draws) / n - p * p, 0.0)
    se = math.sqrt(var / n) * 400.0 / (math.log(10) * p * (1.0 - p))
    return p, elo, se


def mini_arena(learner, sl, games, seed=ARENA_SEED):
    """Learner vs SL, argmax on both sides, paired openings, CPU, in-process."""
    import match

    device = torch.device("cpu")
    counts = {"A": 0, "B": 0, "draw": 0, "unfinished": 0}
    for _, a_is_white, pair_seed in match.build_jobs(games, seed):
        opening = match.random_opening(pair_seed, ARENA_OPEN_PLIES)
        white, black = (learner, sl) if a_is_white else (sl, learner)
        result, _ = match.play_game(white, black, device, opening, ARENA_MAX_PLIES,
                                    "policy", "policy", 0.0, {})
        counts[match.score_for_a(result, a_is_white)] += 1
    score, elo, se = elo_from_counts(counts["A"], counts["B"], counts["draw"])
    return {"W": counts["A"], "L": counts["B"], "D": counts["draw"],
            "unfinished": counts["unfinished"],
            "score": None if score is None else round(score, 4),
            "elo": None if elo is None else round(elo, 1) + 0.0,  # no -0.0
            "elo_se": None if se is None else round(se, 1)}


def abort_reason(it, drift):
    """The §7 abort rule this monitor pass trips, or None."""
    values = [drift["entropy"], drift["kl_sl"], drift["top1_agree"]]
    if not all(math.isfinite(v) for v in values):
        return f"non-finite monitor metrics {values}"
    if drift["entropy"] < COLLAPSE_ENTROPY or drift["kl_sl"] > COLLAPSE_KL:
        return (f"collapse: entropy {drift['entropy']:.4f} (< {COLLAPSE_ENTROPY}?) "
                f"kl_sl {drift['kl_sl']:.4f} (> {COLLAPSE_KL}?)")
    if (it == NEVER_MOVED_IT and drift["kl_sl"] < NEVER_MOVED_KL
            and drift["top1_agree"] > NEVER_MOVED_TOP1):
        return (f"never moved: at it={it} kl_sl {drift['kl_sl']:.2e} < {NEVER_MOVED_KL} "
                f"and top1_agree {drift['top1_agree']:.4f} > {NEVER_MOVED_TOP1}")
    return None


class Monitor:
    """Probe built once; each pass measures drift from SL and plays a mini-arena."""

    def __init__(self, sl_sd, device, arena_games, probe):
        self.X, self.masks = (t.to(device) for t in probe)
        self.arena_games = arena_games
        self.sl_cpu = PolicyModel()
        self.sl_cpu.load_state_dict(sl_sd, strict=True)
        self.sl_cpu.eval()
        sl_dev = PolicyModel().to(device)
        sl_dev.load_state_dict(sl_sd, strict=True)
        self.logp_sl = masked_log_probs(sl_dev.eval(), self.X, self.masks)

    def run(self, learner, it, final=False):
        learner.eval()
        drift = policy_drift(masked_log_probs(learner, self.X, self.masks),
                             self.logp_sl, self.masks)
        learner_cpu = PolicyModel()
        learner_cpu.load_state_dict(cpu_state_dict(learner), strict=True)
        t0 = time.perf_counter()
        arena = mini_arena(learner_cpu.eval(), self.sl_cpu, self.arena_games)
        return {"it": it, "updates": it + 1, "final": final,
                **{k: round(v, 6) for k, v in drift.items()},
                "n_probe": int(self.X.shape[0]), "mini_arena": arena,
                "sec_arena": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def cpu_state_dict(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _atomic_write(write, path):
    """write(fileobj) to a fresh temp file beside `path`, then os.replace it in."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(os.path.dirname(path))
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _fsync_dir(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_torch(obj, path):
    _atomic_write(lambda f: torch.save(obj, f), path)


def save_json(obj, path):
    _atomic_write(lambda f: f.write((json.dumps(obj, indent=2) + "\n").encode()), path)


def append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def truncate_jsonl(path, iteration_next):
    """Drop rows with it >= iteration_next (written after the last checkpoint).

    A torn final line (killed mid-append) is dropped too; a corrupt line
    anywhere else is committed history and raises.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    keep = []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{i + 1} is not valid JSON")
        if row["it"] < iteration_next:
            keep.append(line if line.endswith("\n") else line + "\n")
    if keep != lines:
        _atomic_write(lambda f: f.write("".join(keep).encode()), path)


def pool_ids_on_disk(pool_dir):
    return sorted(int(m.group(1)) for name in os.listdir(pool_dir)
                  if (m := _POOL_RE.match(name)))


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

class Run:
    """Paths of one <out-dir>/<tag>/ directory."""

    def __init__(self, out_dir, tag):
        self.root = os.path.abspath(os.path.join(out_dir, tag))
        self.pool = os.path.join(self.root, "pool")
        self.checkpoint = os.path.join(self.root, "checkpoint")
        self.final = os.path.join(self.root, "final")
        self.config = os.path.join(self.root, "config.json")
        self.state = os.path.join(self.checkpoint, "state.json")
        self.lock = os.path.join(self.root, ".lock")
        self.train_log = os.path.join(self.root, "train.jsonl")
        self.monitor_log = os.path.join(self.root, "monitor.jsonl")

    def learner(self, n):
        """Learner after n updates (the state before iteration n)."""
        return os.path.join(self.checkpoint, f"learner_{n:05d}.pth")

    def optimizer(self, n):
        return os.path.join(self.checkpoint, f"optimizer_{n:05d}.pth")

    def final_model(self, iterations):
        return os.path.join(self.final, f"policy_rl_{iterations:05d}.pth")


def write_checkpoint(run, learner, opt, iteration_next, pool_ids, rng, wall_seconds):
    """Commit the state before iteration `iteration_next`.

    The learner and optimizer files are versioned by iteration_next and
    written first; state.json names that version and is replaced last, so it
    is the commit point: a crash anywhere leaves the previous state.json
    pointing at a complete older pair. Older pairs are deleted only after it.
    """
    save_torch(cpu_state_dict(learner), run.learner(iteration_next))
    save_torch(opt.state_dict(), run.optimizer(iteration_next))
    save_json({"iteration_next": iteration_next, "pool_ids": list(pool_ids),
               "parent_rng_state": rng.bit_generator.state,
               "torch_rng_state": torch.get_rng_state().tolist(),
               "wall_seconds": round(wall_seconds, 1)}, run.state)
    keep = {run.learner(iteration_next), run.optimizer(iteration_next)}
    for path in glob.glob(os.path.join(run.checkpoint, "*_*.pth")):
        if re.fullmatch(r"(learner|optimizer)_\d+\.pth", os.path.basename(path)) \
                and path not in keep:
            os.unlink(path)


def reconcile_pool(run, pool_ids, iteration_next):
    """Check pool/ against the checkpoint; set aside snapshots from a crashed
    iteration. Returns an error message, or None when consistent."""
    on_disk = pool_ids_on_disk(run.pool)
    orphans = [i for i in on_disk if i not in pool_ids and i >= iteration_next]
    unknown = [i for i in on_disk if i not in pool_ids and i < iteration_next]
    missing = [i for i in pool_ids if i not in on_disk]
    if unknown or missing:
        return (f"pool/ does not match the checkpoint: unexpected ids {unknown}, "
                f"missing ids {missing}")
    stamp = int(time.time())
    for i in orphans:  # written after the checkpoint; regenerated when replayed
        os.rename(pool_path(run.pool, i),
                  os.path.join(run.pool, f"orphan_{i:05d}_{stamp}.pth.bak"))
        print(f"set aside pool_{i:05d}.pth (newer than the checkpoint)", flush=True)
    return None


def symlinked_paths(run):
    """Owned paths that are symlinks: writes through them could leave the run."""
    owned = (run.pool, run.checkpoint, run.final, run.config, run.state, run.lock,
             run.train_log, run.monitor_log)
    return [p for p in owned if os.path.islink(p)]


def acquire_lock(run):
    """Exclusive, process-held lock on the run directory (released on exit)."""
    os.makedirs(run.root, exist_ok=True)
    fd = os.open(run.lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def publish_final(run, learner, config, iterations, pool_ids, wall):
    """Sidecar first, then the model: a model on disk always has its meta."""
    path = run.final_model(iterations)
    if os.path.lexists(path):
        raise FileExistsError(path)
    save_json({"sl": config["sl"], "sl_sha256": config["sl_sha256"],
               "iterations": iterations, "pool_ids": pool_ids,
               "wall_seconds": round(wall, 1), "run": run.root,
               "bn_statistics": "frozen at the SL checkpoint's running stats",
               "git_head": config["git_head"]},
              os.path.splitext(path)[0] + ".meta.json")
    save_torch(cpu_state_dict(learner), path)
    return path


def fail(msg, code=1):
    print(f"error: {msg}", file=sys.stderr, flush=True)
    return code


def validate_args(args):
    """An error message for unusable arguments, or None."""
    tag = args.tag
    if tag in ("", ".", "..") or os.path.basename(tag) != tag or os.sep in tag:
        return f"--tag must be a single directory name, got {tag!r}"
    if args.games % args.workers != 0:
        return f"--games ({args.games}) must be divisible by --workers ({args.workers})"
    for name in ("lr", "grad_clip", "temperature"):
        value = getattr(args, name)
        if not (math.isfinite(value) and value > 0):
            return f"--{name.replace('_', '-')} must be finite and > 0, got {value}"
    for name in ("iterations", "games", "workers", "pool_every", "checkpoint_every",
                 "monitor_every", "monitor_games", "max_plies"):
        if getattr(args, name) < 1:
            return f"--{name.replace('_', '-')} must be >= 1"
    if not os.path.exists(args.sl):
        return f"--sl not found: {args.sl}"
    return None


def monitor_due(it, args):
    """Monitor on the cadence, at the fixed never-moved iteration, and last."""
    return (it % args.monitor_every == 0 or it == NEVER_MOVED_IT
            or it == args.iterations - 1)


def train(args):
    error = validate_args(args)
    if error:
        return fail(error)
    run = Run(args.out_dir, args.tag)
    if _under_saved_models(run.root):
        return fail(f"refusing to write under a saved_models directory: {run.root}")
    device = torch.device(args.device)

    sl_sd = torch.load(args.sl, map_location="cpu", weights_only=True)
    if not is_policy_only(sl_sd):
        return fail(f"{args.sl} has a value head; detach it first "
                    "(python -m chess_engine.detach_policy)")
    config = {**vars(args), "sl": os.path.abspath(args.sl),
              "sl_sha256": sha256_file(args.sl), "git_head": git_head(),
              "bn_mode": "eval"}
    final_path = run.final_model(args.iterations)
    if os.path.lexists(final_path):
        return fail(f"{final_path} already exists; not overwriting")
    if symlinked_paths(run):
        return fail(f"refusing symlinked run paths: {symlinked_paths(run)}")
    if args.resume and not (os.path.exists(run.state) and os.path.exists(run.config)):
        return fail(f"--resume: no complete checkpoint in {run.root} (an interrupted "
                    "initialization restarts without --resume)")

    # Everything that can fail without touching the run directory goes first.
    monitor = Monitor(sl_sd, device, args.monitor_games, build_probe())
    learner = PolicyModel().to(device)
    learner.load_state_dict(sl_sd, strict=True)
    learner.eval()  # never train(): BN statistics stay the SL ones
    opt = torch.optim.Adam(learner.parameters(), lr=args.lr, weight_decay=0)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    lock = acquire_lock(run)
    if lock is None:
        return fail(f"{run.root} is locked by another process")
    try:
        # Re-check under the lock: another process may have finished meanwhile.
        if os.path.lexists(final_path):
            return fail(f"{final_path} already exists; not overwriting")
        if symlinked_paths(run):
            return fail(f"refusing symlinked run paths: {symlinked_paths(run)}")
        if args.resume:
            with open(run.config) as f:
                saved = json.load(f)
            changed = [k for k in LOCKED_KEYS if saved.get(k) != config[k]]
            if changed:
                return fail("--resume with different " + ", ".join(
                    f"{k} ({saved.get(k)!r} -> {config[k]!r})" for k in changed))
            with open(run.state) as f:
                state = json.load(f)
            start, pool_ids = state["iteration_next"], state["pool_ids"]
            if start > args.iterations:
                return fail(f"checkpoint is at iteration {start}, beyond "
                            f"--iterations {args.iterations}")
            error = reconcile_pool(run, pool_ids, start)
            if error:
                return fail(error)
            learner.load_state_dict(torch.load(run.learner(start), map_location=device,
                                               weights_only=True), strict=True)
            opt.load_state_dict(torch.load(run.optimizer(start), map_location=device,
                                           weights_only=True))
            rng.bit_generator.state = state["parent_rng_state"]
            torch.set_rng_state(torch.tensor(state["torch_rng_state"], dtype=torch.uint8))
            wall_before = state["wall_seconds"]
            truncate_jsonl(run.train_log, start)
            truncate_jsonl(run.monitor_log, start)
            print(f"resuming {run.root} at iteration {start}, pool {pool_ids}", flush=True)
        else:
            # config.json is written LAST, so a directory holding only the
            # empty skeleton (or the initial checkpoint) is an interrupted
            # initialization and is safe to redo.
            leftovers = set(os.listdir(run.root)) - _LAUNCHER_FILES
            skeleton = {"pool", "checkpoint", "final"}
            if (leftovers - skeleton or os.path.exists(run.config)
                    or (os.path.isdir(run.pool) and os.listdir(run.pool))):
                return fail(f"{run.root} already holds a run; pass --resume to continue it")
            for d in (run.pool, run.checkpoint, run.final):
                os.makedirs(d, exist_ok=True)
            start, pool_ids, wall_before = 0, [], 0.0
            write_checkpoint(run, learner, opt, 0, pool_ids, rng, 0.0)
            config["started_utc"] = datetime.datetime.now(
                datetime.timezone.utc).isoformat(timespec="seconds")
            save_json(config, run.config)
        return _loop(args, run, device, learner, opt, rng, monitor, config,
                     start, pool_ids, wall_before)
    finally:
        os.close(lock)


def monitor_pass(run, monitor, learner, it, final):
    """Log one monitor pass; the exit code 3 if it trips an abort rule, else 0."""
    entry = monitor.run(learner, it, final=final)
    append_jsonl(run.monitor_log, entry)
    print("monitor " + json.dumps(entry), flush=True)
    reason = abort_reason(it, entry)
    if reason:
        return fail(f"abort rule tripped at it {it}: {reason}", code=3)
    return 0


def has_final_pass(path, it):
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return any(row["it"] == it and row["final"] for row in map(json.loads, f))


def _loop(args, run, device, learner, opt, rng, monitor, config, start, pool_ids,
          wall_before):
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init,
                             initargs=(run.pool,)) as executor:
        for it in range(start, args.iterations):
            t0 = time.perf_counter()
            if it % args.pool_every == 0 and not os.path.exists(pool_path(run.pool, it)):
                save_torch(cpu_state_dict(learner), pool_path(run.pool, it))
                pool_ids.append(it)

            opponent_ids = rng.choice(pool_ids, size=args.games)
            jobs = build_jobs(cpu_state_dict(learner), opponent_ids, args.workers, it,
                              args.seed, args.temperature, args.max_plies)
            records = [r for chunk in executor.map(_play_job, jobs) for r in chunk]
            t1 = time.perf_counter()

            batch = collate(records, device)
            if len(batch[1]) == 0:
                return fail(f"it {it}: no learner positions")
            loss, grad_norm = update_step(learner, opt, batch, args.grad_clip,
                                          args.temperature)
            if grad_norm is None:
                save_torch(cpu_state_dict(learner),
                           os.path.join(run.checkpoint, "error_learner.pth"))
                return fail(f"it {it}: non-finite loss ({loss}) or gradient; no step "
                            "taken; saved checkpoint/error_learner.pth", code=2)
            t2 = time.perf_counter()

            row = {"it": it, "loss": round(loss, 6), "n_pos": len(batch[1]),
                   **iteration_stats(records), "grad_norm": round(grad_norm, 6),
                   "lr": opt.param_groups[0]["lr"], "sec_play": round(t1 - t0, 3),
                   "sec_update": round(t2 - t1, 3), "sec_total": round(t2 - t0, 3)}
            append_jsonl(run.train_log, row)
            print(f"it {it:5d} loss {row['loss']:+.4f} pos {row['n_pos']:5d} "
                  f"W-D-L {row['W']}-{row['D']}-{row['L']} unf {row['unfinished']} "
                  f"plies {row['mean_plies']:.0f} |g| {row['grad_norm']:.3f} "
                  f"{row['sec_total']:.2f}s", flush=True)

            # Monitor BEFORE the checkpoint: a crash in between replays the
            # iteration (its rows are truncated on resume), so no pass or
            # abort decision is ever skipped.
            if monitor_due(it, args):
                code = monitor_pass(run, monitor, learner, it, it == args.iterations - 1)
                if code:
                    return code

            if (it + 1) % args.checkpoint_every == 0 or it == args.iterations - 1:
                wall = wall_before + time.perf_counter() - t_start
                write_checkpoint(run, learner, opt, it + 1, pool_ids, rng, wall)

    # Resumed at iteration_next == --iterations: publish only if the last
    # iteration's final monitor pass is on record (a crash after the final
    # checkpoint); otherwise (e.g. a shortened target) run and enforce it now.
    last = args.iterations - 1
    if start == args.iterations and not has_final_pass(run.monitor_log, last):
        code = monitor_pass(run, monitor, learner, last, True)
        if code:
            return code
    wall = wall_before + time.perf_counter() - t_start
    path = publish_final(run, learner, config, args.iterations, pool_ids, wall)
    print(f"done: {path} after {args.iterations} iterations, {wall / 60:.1f} min",
          flush=True)
    return 0


def default_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sl", required=True, help="policy-only SL checkpoint")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--games", type=int, default=128, help="games per iteration")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pool-every", type=int, default=500)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--monitor-every", type=int, default=500)
    parser.add_argument("--monitor-games", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=default_device(), choices=["mps", "cpu"])
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    return train(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
