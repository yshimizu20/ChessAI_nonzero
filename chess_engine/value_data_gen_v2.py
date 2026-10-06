"""Value-data self-play with a CONFIGURABLE label-generation protocol.

`value_data_gen` hard-codes the SHAPE of AlphaGo 2016's Methods protocol: a
policy prefix at temperature 1, ONE uniformly random legal move at ply U, then
a near-greedy playout, one sample per game. It is not the same protocol --
AlphaGo played the post-random-move playout with its *RL* policy, and this
project substitutes the supervised policy at temperature 0.2, which is defect
C below. Six experiments changed the value network and none closed the Elo gap
those labels cost in search; that does not rule the network out, but it makes
the protocol the next suspect. This module is the same generator with the two suspect knobs turned
into arguments, so a variant can be generated without touching the existing
module or its dataset:

  * `sample_temp`  -- temperature of the prefix (and, when the random move is
    off, of the ply-U move). The hypothesis is that temperature 1 on a policy
    matching the human move ~48% of the time wanders far off the distribution
    real games occupy.
  * `random_move`  -- whether ply U is a uniformly random legal move. The
    hypothesis (unmeasured: nobody has counted it) is that a uniformly random
    legal chess move usually hangs material, so a large share of recorded
    positions are "one move after a blunder", a distribution MCTS rarely
    evaluates. With `random_move=False` ply U becomes one more policy sample
    at `sample_temp` and the position is still recorded AFTER it, so record
    depth, side-to-move parity, the ply cap and the early-discard rule are all
    unchanged -- only how that one move is chosen differs.

`playout_temp`, `u_max` and `max_plies` are arguments too (recorded in the
sidecar, so every dataset describes itself), but only the two knobs above have
CLI flags -- the plan under test varies one variable at a time.

Defaults reproduce `value_data_gen` exactly, down to the RNG draw order, so a
default run of this module and a run of the old one with the same seed emit
the same MULTISET of samples. (One deliberate exception, for output paths
only: v1's part-file glob is unescaped, so a path like `values[1].csv` loses
its rows there and keeps them here. Ordinary paths are unaffected.) Row ORDER is not reproducible and is inherited
that way from `value_data_gen`: both merge worker part files by PID, so
scheduling decides it. That is not free -- the trainer permutes indices in
file order, so two datasets with identical rows in a different order train to
slightly different nets. It does not bias a protocol comparison (both arms are
shuffled the same way) but it does mean a dataset is reproducible as a set of
samples, not byte for byte. Fixing it would mean keying part files by chunk
index instead of by worker, which is a change to v1's plumbing this module
deliberately does not make. Everything that does not depend on the protocol is
imported rather than copied: `z_from_result` (from `utils.moves`) and
`resolve_latest_model` (from `value_data_gen`). The part-file merge is NOT: v1's writes through the
pathname, and this module's has to write through the locked descriptor. Read a
generated CSV back with
`value_data_gen.load_samples`; this module does not redefine it.

Output safety, because the incumbent dataset must not change and two
protocols' labels must never share a file:

  * `--out` is REQUIRED, must end in `.csv`, and must be a regular file. The
    `.csv` rule is load-bearing: sidecar and state-cache names are derived by
    stripping the extension, so `--out runs/10m/value_data.V2` would claim
    `runs/10m/value_data.meta.json` (the incumbent's) and, downstream,
    `runs/10m/value_data.states_i8.npy` (1.8 GB, rebuilt in place).
  * no component of the path may be a symlink and an existing CSV may not be
    hardlinked, so the path checked here is the file that gets written.
  * a non-empty CSV is only writable if its sidecar says this module wrote
    it, its `status` is `complete`, every protocol field matches by type and
    value (checkpoint identity by SHA-256 rather than by path), its seed is
    one the file does not already hold, and its line count AND SHA-256 still
    match what the sidecar recorded -- so anything that wrote to the file
    behind this module's back is caught rather than absorbed into a variant's
    dataset, including a swap for a same-length file. It must also end in a
    newline, or the first appended row would be glued to the last existing
    one. An EMPTY CSV is adopted when its sidecar is absent, or v2-owned and
    recording zero rows; one whose sidecar claims rows is refused, because the
    file was deleted or truncated and starting over would erase the record.
  * the destination is held under an exclusive `flock` for the whole run and
    every check is repeated once the lock is held, so two invocations cannot
    interleave two protocols into one CSV.
  * the sidecar is claimed BEFORE generation and rewritten atomically in a
    `finally`, and carries an append-only `invocations` ledger, so a dataset
    says which runs built it. A run killed outside Python's control (SIGKILL)
    leaves `status: in_progress`, which the guard then refuses to extend --
    loudly, rather than silently duplicating a chunk on retry. Note what a
    SIGKILL actually leaves: the samples are still in that invocation's
    `<csv>.<uuid>-<pid>.part` files, never merged, and the CSV is usually
    still empty. Those parts are orphaned (a near-complete overnight run can
    leave a lot of them) -- recover them by hand or delete them; nothing here
    reclaims them, because a later invocation cannot know whether a part
    belongs to a dead run or a live one.

Usage:
    # Note: no component of --out may be a symlink, and on macOS /tmp is one
    # (it resolves to /private/tmp) -- write the resolved path instead.
    python -m chess_engine.value_data_gen_v2 --games 200 --run 10m \
        --out /private/tmp/vdg_v2_smoke/value_data_V2.csv --no-random-move
    python -m chess_engine.value_data_gen_v2 --games 1000000 --run 10m \
        --workers 8 --seed 0 --sample-temp 0.5 \
        --model runs/10m/checkpoint/saved_models/model_225000.pth \
        --out runs/10m/value_data_V1.csv
"""

import argparse
import errno
import platform
import sys
import fcntl
import glob
import hashlib
import io
import json
import math
import os
import random
import time
import uuid
from concurrent.futures import ProcessPoolExecutor

import chess
import torch

from chess_engine.inference import select_policy_move
from chess_engine.model.model import ChessModel
from chess_engine.utils import run_config
from chess_engine.utils.moves import z_from_result
from chess_engine.value_data_gen import (
    MAX_PLIES,
    PLAYOUT_TEMP,
    SAMPLE_TEMP,
    U_MAX,
    resolve_latest_model,
)

GENERATOR_ID = "value_data_gen_v2"

# A CSV may only be appended to by an invocation whose protocol matches on all
# of these. Seed, chunk and worker count are deliberately absent: two seeds
# under one protocol are the same dataset, which is how runs/10m/value_data.csv
# was built. The checkpoint is identified by CONTENT (model_sha256), not by
# model_path: a checkpoint that moved is the same policy, and a different
# checkpoint written to the same path is not.
PROTOCOL_FIELDS = ("sample_temp", "playout_temp", "u_max", "max_plies",
                   "random_move", "model_sha256")


def _file_sha256(path):
    """Content identity of a checkpoint. Hand-rolled rather than imported from
    value_finetune so a spawned generation worker does not import the trainer."""
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_manifest():
    """Hashes of every module whose code decides what a sample IS, plus the
    library versions underneath them.

    `generator_sha256` alone pins this file. But a second session editing
    `inference.py` (move selection), `model.py` (the net), or the state
    encoding between the two overnight arms would change the data while both
    sidecars still agreed -- and the whole experiment rests on exactly one
    variable differing between arms. Comparing `manifest_sha256` across two
    datasets answers "was this the same code?" for the path that matters.
    Deliberately NOT a whole-repo hash: unrelated edits should not invalidate a
    5-hour run.
    """
    import chess as _chess
    import numpy as _numpy
    from chess_engine import inference as _inference
    from chess_engine import value_data_gen as _v1
    from chess_engine.model import model as _model
    from chess_engine.utils import moves as _moves
    from chess_engine.utils import state as _state
    from chess_engine.utils import utils as _utils

    # Keyed by a FIXED name, never by `mod.__name__`: run as
    # `python -m chess_engine.value_data_gen_v2` this module is `__main__` in
    # the parent and `chess_engine.value_data_gen_v2` in a spawned worker, so
    # keying by __name__ makes the two disagree and every worker reject the
    # manifest.
    targets = (
        ("chess_engine.value_data_gen_v2", sys.modules[__name__]),
        ("chess_engine.value_data_gen", _v1),
        ("chess_engine.inference", _inference),
        ("chess_engine.model.model", _model),
        ("chess_engine.utils.moves", _moves),
        ("chess_engine.utils.state", _state),
        ("chess_engine.utils.utils", _utils),
    )
    modules = {}
    for name, mod in targets:
        path = getattr(mod, "__file__", None)
        if not path or not os.path.isfile(path):
            # Silently omitting one would make the manifest claim coverage it
            # does not have, which is worse than no manifest at all.
            raise RuntimeError(
                f"cannot hash {name}: __file__ is {path!r}. The source "
                "manifest must cover every module in the generation path."
            )
        modules[name] = _file_sha256(os.path.abspath(path))
    manifest = {
        "modules": modules,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "chess": getattr(_chess, "__version__", "unknown"),
            # state.py builds every model input through numpy, so its version
            # is part of what decides what a sample is.
            "numpy": _numpy.__version__,
        },
    }
    blob = json.dumps(manifest, sort_keys=True).encode()
    manifest["manifest_sha256"] = hashlib.sha256(blob).hexdigest()
    return manifest


def _validate_protocol(sample_temp, playout_temp, u_max, max_plies, random_move):
    """Reject a protocol that cannot produce the data its sidecar would claim.

    Called from both `play_one_game` and `generate` on purpose: the parent must
    fail before the pool spins up, or a bad flag surfaces only as an opaque
    BrokenProcessPool from inside a worker.

    Temperatures are checked for finiteness because `select_policy_move` tests
    `temperature and temperature > 0`, so a negative or NaN temperature takes
    the GREEDY branch silently -- generating one protocol while the sidecar
    records another, which is the single worst failure this module could have.
    """
    if not isinstance(random_move, bool):
        raise TypeError(f"random_move must be a bool, got {random_move!r}")
    for name, temp in (("sample_temp", sample_temp), ("playout_temp", playout_temp)):
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise TypeError(f"{name} must be a number, got {temp!r}")
        if not math.isfinite(temp) or temp < 0:
            raise ValueError(
                f"{name} must be finite and >= 0, got {temp!r}; "
                "select_policy_move reads a negative or NaN temperature as "
                "greedy, so the data would not match the recorded protocol"
            )
    for name, val in (("u_max", u_max), ("max_plies", max_plies)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an int, got {val!r}")
    if not 0 < u_max < max_plies:
        raise ValueError(f"need 0 < u_max < max_plies, got {u_max=} {max_plies=}")
    if sample_temp == 0 and not random_move:
        raise ValueError(
            "sample_temp must be > 0 when random_move is False: with a greedy "
            "prefix and no injected move every game follows the one same line, "
            "so the recorded positions are at most u_max distinct states"
        )


def play_one_game(model, device, rng, torch_gen=None, u_max=U_MAX,
                  max_plies=MAX_PLIES, sample_temp=SAMPLE_TEMP,
                  playout_temp=PLAYOUT_TEMP, random_move=True):
    """Play one game under the U-protocol; return (fen, z) or None if discarded.

    Discarded means the game ended before ply U+1, or was still unfinished at
    the ply cap. Game-over is the automatic rules only, never claimable draws
    -- same reasoning as `value_data_gen.play_one_game`.
    """
    _validate_protocol(sample_temp, playout_temp, u_max, max_plies, random_move)
    board = chess.Board()
    u = rng.randint(1, u_max)

    # Plies 1..U-1: policy sampling at sample_temp.
    for _ in range(u - 1):
        if board.is_game_over():
            return None
        board.push(select_policy_move(model, board, device,
                                      temperature=sample_temp, generator=torch_gen))

    # Ply U: the decorrelating move -- uniformly random (AlphaGo), or one more
    # policy sample when the random move is the variable under test.
    if board.is_game_over():
        return None
    if random_move:
        board.push(rng.choice(list(board.legal_moves)))
    else:
        board.push(select_policy_move(model, board, device,
                                      temperature=sample_temp, generator=torch_gen))

    # The training sample is the position handed to the next player.
    if board.is_game_over():
        return None
    fen = board.fen()
    stm_white = board.turn == chess.WHITE

    # Playout: near-greedy to the end.
    plies = board.ply()
    while not board.is_game_over() and plies < max_plies:
        board.push(select_policy_move(model, board, device,
                                      temperature=playout_temp, generator=torch_gen))
        plies += 1

    if not board.is_game_over():
        return None  # unfinished at the ply cap: no trustworthy label

    z = z_from_result(board.result(), stm_white)
    if z is None:
        return None
    return fen, z


# ---- worker plumbing ----
# Duplicated from value_data_gen rather than imported: its worker calls its own
# module-global play_one_game, so it cannot run this protocol. Protocol
# parameters travel in initargs (constant for the whole pool); only the chunk
# index, size and base seed vary per job, so RNG state stays per-chunk and the
# output is reproducible for a given seed however chunks are scheduled.
_W = {}


def chunk_seed(base_seed, idx):
    """Seed for chunk `idx`. Identical to value_data_gen's, deliberately: the
    default protocol has to reproduce that module's samples exactly."""
    return (base_seed * 1_000_003 + idx) % 2**31


CHUNK_SEED_MOD = 2**31


def n_chunks_for(n_games, chunk):
    return n_games // chunk + (1 if n_games % chunk else 0)


def chunk_seed_interval(seed, n_games, chunk):
    """(first chunk seed, how many) for one invocation.

    Chunk seeds are `seed * 1_000_003 + i (mod 2**31)`, so an invocation
    occupies a CONTIGUOUS modular interval. Two different base seeds can still
    land on the same interval: 1_000_003 is invertible mod 2**31, so seed
    2_021_759_595 starts exactly where seed 0's chunk 1 does and replays 199 of
    its next 200 chunks. Comparing base seeds alone would call that a fresh
    dataset; comparing intervals does not.
    """
    return chunk_seed(seed, 0), n_chunks_for(n_games, chunk)


def _interval_from_entry(entry):
    """Reconstruct a pre-interval ledger entry's chunk range from its own
    seed/games/chunk. Returns (None, None) when it does not say enough."""
    seed, games, chunk = (entry.get("seed"), entry.get("games_requested"),
                          entry.get("chunk"))
    for value in (seed, games, chunk):
        if isinstance(value, bool) or not isinstance(value, int):
            return (None, None)
    if not 0 <= seed < CHUNK_SEED_MOD or games < 0 or chunk <= 0:
        return (None, None)
    return chunk_seed_interval(seed, games, chunk)


def _intervals_overlap(start_a, len_a, start_b, len_b, mod=CHUNK_SEED_MOD):
    if len_a <= 0 or len_b <= 0:
        return False
    return ((start_b - start_a) % mod) < len_a or ((start_a - start_b) % mod) < len_b


def _worker_init(model_path, parts_prefix, protocol, model_sha256=None,
                 manifest_sha256=None):
    torch.set_num_threads(1)
    # Spawned workers import this code fresh, minutes after the parent hashed
    # it. Verifying here is what makes manifest_sha256 a statement about the
    # code that actually played the games.
    if manifest_sha256 is not None:
        got = source_manifest()["manifest_sha256"]
        if got != manifest_sha256:
            raise RuntimeError(
                f"generation source changed after the run started "
                f"({manifest_sha256[:12]} -> {got[:12]}): this worker would "
                "generate data under different code than the sidecar records"
            )
    model = ChessModel(verbose=False)
    if model_path is not None:
        # The parent hashed this path minutes ago; a worker opens it now. Read
        # ONCE and both hash and load from that buffer, so the digest describes
        # exactly the bytes this worker played with -- hashing the path and
        # then re-opening it would leave a window for the file to change.
        with open(model_path, "rb") as fp:
            blob = fp.read()
        if model_sha256 is not None and hashlib.sha256(blob).hexdigest() != model_sha256:
            raise RuntimeError(
                f"{model_path} changed after the run started: this worker "
                "would generate data under a different policy than the "
                "sidecar records"
            )
        model.load_state_dict(torch.load(io.BytesIO(blob), map_location="cpu",
                                         weights_only=True))
    model.eval()
    _W.update(
        model=model,
        device=torch.device("cpu"),
        protocol=protocol,
        # Line-buffered so every completed sample leaves the process as soon
        # as it exists; a crashed worker keeps what it generated. (Buffered by
        # the OS, not fsync'd -- a machine crash can still lose the tail.)
        fp=open(f"{parts_prefix}{os.getpid()}.part", "a", buffering=1),
    )


def _play_chunk(job):
    """Play one chunk of games. job = (chunk_index, n_games, base_seed)."""
    idx, n_games, base_seed = job
    seed = chunk_seed(base_seed, idx)
    rng = random.Random(seed)
    torch_gen = torch.Generator().manual_seed(seed)
    kept = 0
    with torch.no_grad():
        for _ in range(n_games):
            sample = play_one_game(_W["model"], _W["device"], rng,
                                   torch_gen=torch_gen, **_W["protocol"])
            if sample is not None:
                fen, z = sample
                _W["fp"].write(f"{fen},{z}\n")
                kept += 1
    return n_games, kept


# ---- output safety ----

def meta_path_for(out_csv):
    """Sidecar path for a CSV. Unambiguous only because `_assert_safe_out_csv`
    requires the `.csv` extension; see the module docstring."""
    return os.path.splitext(os.fspath(out_csv))[0] + ".meta.json"


def _read_meta(meta_path):
    if not os.path.exists(meta_path):
        return None
    try:
        with open(meta_path) as fp:
            meta = json.load(fp)
    except (json.JSONDecodeError, OSError):
        return {}          # present but unreadable: foreign, not ours
    return meta if isinstance(meta, dict) else {}


def _write_meta(meta_path, meta):
    """Atomic sidecar write: a reader never sees a truncated file, and a failed
    write leaves the previous sidecar intact."""
    tmp = f"{meta_path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp, "w") as fp:
            json.dump(meta, fp, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, meta_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _assert_csv_suffix(out_csv):
    """The one check that must happen before anything is created on disk."""
    if os.path.splitext(out_csv)[1] != ".csv":
        raise ValueError(
            f"--out must end in .csv, got {out_csv!r}: the sidecar and the "
            "encoded state cache are named by stripping the extension, so a "
            "different suffix silently claims another dataset's artifacts "
            "(runs/10m/value_data.V2 -> runs/10m/value_data.meta.json)"
        )


def count_lines(path):
    with open(path) as fp:
        return sum(1 for _ in fp)


def csv_digest(path):
    """SHA-256 of a dataset's bytes. A line count cannot tell a file from a
    different file of the same length -- `cp stale.csv values.csv` keeps the
    inode, defeats the lock and the count, and quietly changes the data."""
    return _file_sha256(path)


def _ends_with_newline(path):
    with open(path, "rb") as fp:
        fp.seek(-1, os.SEEK_END)
        return fp.read(1) == b"\n"


def _assert_safe_ancestor(out_csv):
    """Check the deepest EXISTING ancestor directory before anything is created.

    `makedirs` on `link/new/values.csv` would create `new/` through `link`
    before any check on the full path could reject it.
    """
    parent = os.path.dirname(os.path.abspath(out_csv))
    while parent and not os.path.isdir(parent):
        parent = os.path.dirname(parent)
    if parent and os.path.realpath(parent) != parent:
        raise ValueError(
            f"refusing to write {out_csv!r}: its existing parent {parent!r} "
            f"resolves to {os.path.realpath(parent)!r}, so a component of the "
            "path is a symlink and directories would be created through it"
        )


def _assert_safe_out_csv(out_csv, identity, seed=None, interval=None):
    """Refuse any destination that could damage existing data or mix protocols.

    Called twice: once before the destination is opened, and again with the
    exclusive lock held, so a file that changed in between is caught.

    What it rules out:

    * writing into `runs/<run>/value_data.csv` or, via the derived sidecar and
      state-cache names, its `.meta.json` and `.states_i8.npy` -- the incumbent
      dataset, which must not change;
    * appending to a CSV generated under a different protocol, which nothing
      downstream would catch because line counts and checkpoint would agree;
    * appending to the output of a run that was killed (`status` other than
      `complete`). Its parts may be half-merged, so a retry could duplicate a
      chunk; a fresh `--out` is the only safe move and the error says so. An
      EMPTY CSV is the exception: there is nothing in it to duplicate;
    * re-running a seed this CSV already holds, which would append the same
      samples a second time -- nominally doubling the dataset while halving
      its diversity;
    * following a symlink -- ANY component, not just the last -- or writing
      through a hardlink, where the path checked and the bytes changed are not
      the same file.

    An existing but EMPTY file is adopted: that is what a crashed invocation
    leaves, and there is nothing in it to corrupt.
    """
    _assert_csv_suffix(out_csv)
    _assert_safe_ancestor(out_csv)
    meta_path = meta_path_for(out_csv)

    # A symlinked PARENT redirects the write just as well as a symlinked leaf,
    # so compare the fully resolved path with the merely absolute one.
    if os.path.realpath(out_csv) != os.path.abspath(out_csv):
        raise ValueError(
            f"refusing to write {out_csv!r}: a component of the path is a "
            f"symlink (it resolves to {os.path.realpath(out_csv)!r}), so the "
            "file checked here is not the file that would be written"
        )
    for path, what in ((out_csv, "output CSV"), (meta_path, "sidecar")):
        if os.path.islink(path):
            raise ValueError(f"refusing to write {what} {path!r}: it is a symlink")
        if not os.path.exists(path):
            continue
        if not os.path.isfile(path):
            raise ValueError(f"refusing to write {what} {path!r}: not a regular file")
        # Only the CSV: it is APPENDED to, so a second name would see the new
        # rows. The sidecar is published with os.replace, which swaps the
        # directory entry and never writes through another link's inode.
        if what == "output CSV" and os.stat(path).st_nlink > 1:
            raise ValueError(
                f"refusing to write {what} {path!r}: it has "
                f"{os.stat(path).st_nlink} hard links, so appending to it "
                "changes another name's data too"
            )

    meta = _read_meta(meta_path)
    if meta is not None and meta.get("generator") != GENERATOR_ID:
        raise ValueError(
            f"refusing to write {out_csv!r}: {os.path.basename(meta_path)} "
            f"exists and was not written by {GENERATOR_ID}, so this stem "
            "belongs to another dataset. Generate each variant into a fresh "
            "--out."
        )
    recorded = meta.get("total_lines_in_csv") if meta else None
    if meta is not None and (isinstance(recorded, bool)
                             or not isinstance(recorded, int) or recorded < 0):
        raise ValueError(
            f"refusing to write {out_csv!r}: its sidecar's total_lines_in_csv "
            f"is {recorded!r}, not a row count, so nothing here can be checked "
            "against the file."
        )
    actual = count_lines(out_csv) if os.path.exists(out_csv) else 0
    if actual == 0:
        if recorded:
            raise ValueError(
                f"refusing to use {out_csv!r}: it is empty but its sidecar "
                f"records {meta['total_lines_in_csv']} rows. The CSV was "
                "deleted or truncated; starting over here would erase the "
                "record of what used to be in it. Move the sidecar aside "
                "deliberately, or use a fresh --out."
            )
        return 0
    if meta is None:
        raise ValueError(
            f"refusing to append to {out_csv!r}: it is non-empty but has no "
            f"{os.path.basename(meta_path)}, so its protocol is unknown -- it "
            f"was not written by {GENERATOR_ID}, or a run died before "
            "recording provenance. Generate into a fresh --out."
        )
    if meta.get("status") != "complete":
        raise ValueError(
            f"refusing to append to {out_csv!r}: its sidecar says "
            f"status={meta.get('status')!r}, so the last run did not finish "
            "and its worker parts may be half-merged. Appending could "
            "duplicate a chunk. Generate into a fresh --out."
        )
    # Type-sensitive: JSON makes True == 1 and 100 == 100.0 compare equal, and
    # a sidecar carrying 1 where this run means 1.0 did not run this protocol.
    differing = {}
    for field in PROTOCOL_FIELDS:
        have, want = meta.get(field), identity[field]
        if type(have) is not type(want) or have != want:
            differing[field] = (have, want)
    if differing:
        detail = ", ".join(f"{k}: {have!r} -> {want!r}"
                           for k, (have, want) in sorted(differing.items()))
        raise ValueError(
            f"refusing to append to {out_csv!r}: it holds data generated under "
            f"a different protocol ({detail}). One protocol per CSV, or the "
            "labels mix and the arena comparison is meaningless."
        )
    if not _ends_with_newline(out_csv):
        raise ValueError(
            f"refusing to append to {out_csv!r}: its last line has no newline, "
            "so the first appended sample would be glued onto it. The file was "
            "truncated or hand-edited; repair it or use a fresh --out."
        )
    ledger = meta.get("invocations")
    if ledger is None:
        # A sidecar from before the ledger existed. Its top-level seed is the
        # only history it has, and that is trustworthy ONLY if the recorded
        # invocation accounts for every row: otherwise earlier appends used
        # seeds nothing remembers, and one of them could be replayed.
        merged = meta.get("samples_merged")
        if (isinstance(merged, bool) or not isinstance(merged, int)
                or merged != recorded):
            raise ValueError(
                f"refusing to append to {out_csv!r}: its sidecar predates the "
                f"invocations ledger and describes {merged!r} of {recorded!r} "
                "rows, so the seeds behind the rest are unknown and one could "
                "be replayed. Generate into a fresh --out."
            )
        ledger = [{"seed": meta.get("seed"), "status": "complete",
                   "samples_merged": merged,
                   # carried through so the chunk interval can be rebuilt
                   "games_requested": meta.get("games_requested"),
                   "chunk": meta.get("chunk")}]
    if not isinstance(ledger, list) or not all(isinstance(e, dict) for e in ledger):
        raise ValueError(
            f"refusing to append to {out_csv!r}: its sidecar's `invocations` "
            "is not a list of records, so its history cannot be trusted"
        )
    used = set()
    productive = []
    for entry in ledger:
        # Only seeds that actually put rows in the file are spent. A run that
        # died before merging anything left no games behind, so re-running it
        # is exactly the retry the user wants.
        if not (entry.get("merged_rows") or entry.get("samples_merged")):
            continue
        entry_seed = entry.get("seed")
        if (isinstance(entry_seed, bool) or not isinstance(entry_seed, int)
                or not 0 <= entry_seed < 2**31):
            raise ValueError(
                f"refusing to append to {out_csv!r}: its ledger records seed "
                f"{entry_seed!r} for rows in this file, which is not a seed "
                "this module can have used, so its history is not trustworthy"
            )
        used.add(entry_seed)
        productive.append(entry)
    zero_length = interval is not None and interval[1] == 0
    if seed is not None and seed in used and not zero_length:
        raise ValueError(
            f"refusing to append to {out_csv!r}: seed {seed} already produced "
            f"rows in this file (seeds so far: {sorted(map(repr, used))}), and "
            "a seed replays the same games from chunk 0 on. Use a seed this "
            "dataset does not already hold."
        )
    if interval is not None and not zero_length:
        for entry in productive:
            have = (entry.get("chunk_seed_start"), entry.get("n_chunks"))
            if have[0] is None or have[1] is None:
                # A ledger entry from before intervals were recorded. Rebuild
                # it from what the entry does say rather than skipping the
                # check: skipping would let an aliasing seed straight through.
                have = _interval_from_entry(entry)
            if not (isinstance(have[0], int) and not isinstance(have[0], bool)
                    and isinstance(have[1], int) and not isinstance(have[1], bool)
                    and 0 <= have[0] < CHUNK_SEED_MOD and have[1] > 0):
                raise ValueError(
                    f"refusing to append to {out_csv!r}: a ledger entry that "
                    f"produced rows records chunk seeds {have!r}, so the games "
                    "it already used cannot be compared against this run's."
                )
            if _intervals_overlap(interval[0], interval[1], have[0], have[1]):
                raise ValueError(
                    f"refusing to append to {out_csv!r}: this run's chunk "
                    f"seeds {interval[0]}..+{interval[1]} overlap seed "
                    f"{entry.get('seed')!r}'s ({have[0]}..+{have[1]}), so it "
                    "would replay games this dataset already holds. Different "
                    "base seeds can still collide -- 1_000_003 is invertible "
                    "mod 2**31."
                )
    # The ledger is only meaningful if it still describes the file. Anything
    # that appended or truncated the CSV behind this module's back -- a stray
    # `value_data_gen --out` at the same path, a shell redirect, a stale copy --
    # shows up here rather than silently becoming part of a variant's dataset.
    if recorded != actual:
        raise ValueError(
            f"refusing to append to {out_csv!r}: its sidecar records "
            f"{recorded} lines but the file holds {actual}. Something outside "
            f"{GENERATOR_ID} changed it, so what it contains is unknown."
        )
    want_digest = meta.get("csv_sha256")
    if not (isinstance(want_digest, str) and len(want_digest) == 64
            and all(c in "0123456789abcdef" for c in want_digest)):
        raise ValueError(
            f"refusing to append to {out_csv!r}: its sidecar records "
            f"csv_sha256={want_digest!r}, so the file's contents cannot be "
            "checked and a same-length replacement would go unnoticed."
        )
    if csv_digest(out_csv) != want_digest:
        raise ValueError(
            f"refusing to append to {out_csv!r}: it has the row count its "
            "sidecar records but not the same contents, so it is a different "
            "dataset than the one this sidecar describes."
        )
    return actual


def _lock_out_csv(out_csv):
    """Open the destination O_NOFOLLOW and take an exclusive advisory lock.

    Returns the file descriptor, which the caller holds until the run is over.
    Two invocations aimed at one CSV would otherwise both pass the guard and
    interleave two protocols' rows -- and a crash could then leave the surviving
    sidecar describing only one of them. The lock is released by closing the
    fd, including when the process dies, so a stale lock cannot outlive a run.
    """
    try:
        fd = os.open(out_csv, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                     | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK):
            raise ValueError(
                f"refusing to write {out_csv!r}: it is a symlink"
            ) from exc
        raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as exc:
        os.close(fd)
        if isinstance(exc, OSError) and exc.errno in (errno.EWOULDBLOCK,
                                                      errno.EAGAIN, errno.EACCES):
            raise ValueError(
                f"refusing to write {out_csv!r}: another invocation of "
                f"{GENERATOR_ID} holds it. One writer per dataset."
            ) from exc
        raise
    return fd


def _assert_still_the_locked_file(fd, out_csv):
    """The lock is on an inode; the pathname can be repointed at another one.

    Re-checking that the two are still the same file turns a destination that
    was replaced or renamed mid-run into an error instead of rows written to
    the wrong place.
    """
    locked = os.fstat(fd)
    try:
        current = os.stat(out_csv, follow_symlinks=False)
    except OSError as exc:
        raise ValueError(
            f"{out_csv!r} disappeared while this run held it") from exc
    if (locked.st_dev, locked.st_ino) != (current.st_dev, current.st_ino):
        raise ValueError(
            f"{out_csv!r} was replaced while this run held it: the name now "
            "points at a different file than the one that was checked"
        )
    if locked.st_nlink > 1:
        raise ValueError(
            f"{out_csv!r} gained a hard link while this run held it, so "
            "writing it would change another name's data too"
        )


def _merge_parts_into_fd(parts_prefix, fd):
    """`value_data_gen._merge_parts` with the destination bound to a DESCRIPTOR.

    Same part ordering and line-copy semantics; the only difference is that it
    writes through the locked descriptor instead of re-opening the pathname
    once per part.
    Not reused from v1 for exactly that reason: the merge is the seconds-long
    window in which another session could replace the destination, and rows
    that land in a replacement are silently lost from the dataset.
    """
    merged = 0
    # A dup wrapped in a file object: `os.write` can short-write, and dropping
    # the tail of a line would leave a fragment that still counts as a row.
    # The dup keeps the caller's lock fd open when this handle closes; the
    # descriptor is O_APPEND, so "w" here cannot truncate.
    with os.fdopen(os.dup(fd), "w") as dst:
        for part in sorted(glob.glob(f"{glob.escape(parts_prefix)}*.part")):
            with open(part) as src:
                for line in src:
                    dst.write(line)
                    merged += 1
            dst.flush()
            os.remove(part)
    return merged


def generate(n_games, run_name=None, out_csv=None, model_path=None,
             workers=None, seed=0, chunk=25, sample_temp=SAMPLE_TEMP,
             playout_temp=PLAYOUT_TEMP, u_max=U_MAX, max_plies=MAX_PLIES,
             random_move=True):
    """Play n_games under the given protocol; append samples to out_csv.

    Returns the number of samples kept. `out_csv` is required -- there is no
    per-run default, so this module can never be aimed at the existing dataset
    by accident.
    """
    if not out_csv:
        raise ValueError(
            "out_csv is required: this module has no per-run default so it "
            "cannot overwrite or extend runs/<run>/value_data.csv"
        )
    _validate_protocol(sample_temp, playout_temp, u_max, max_plies, random_move)
    # Normalise the recorded types so a sidecar comparison can be strict about
    # them: 1 and 1.0 are the same protocol, and both must serialise the same.
    sample_temp, playout_temp = float(sample_temp), float(playout_temp)
    u_max, max_plies = int(u_max), int(max_plies)
    # Scheduling inputs are validated before anything is created: n_games=-1
    # would otherwise silently become a single 24-game job (-1 % 25).
    for name, val in (("n_games", n_games), ("chunk", chunk), ("seed", seed)):
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(f"{name} must be an int, got {val!r}")
    if n_games < 0:
        raise ValueError(f"n_games must be >= 0, got {n_games}")
    if chunk <= 0:
        raise ValueError(f"chunk must be > 0, got {chunk}")
    if not 0 <= seed < 2**31:
        # chunk_seed is taken mod 2**31, so seeds outside this range alias
        # onto ones inside it and two "different" datasets would share draws.
        raise ValueError(f"seed must be in [0, 2**31), got {seed}")
    if workers is not None and (isinstance(workers, bool)
                                or not isinstance(workers, int) or workers <= 0):
        raise ValueError(f"workers must be a positive int, got {workers!r}")

    out_csv = os.fspath(out_csv)
    if not isinstance(out_csv, str):
        raise TypeError(f"out_csv must be a str path, got {out_csv!r}")
    _assert_csv_suffix(out_csv)          # lexical, before anything is created
    _assert_safe_ancestor(out_csv)       # ...and before makedirs can follow a link

    run_name = run_config.resolve_run_name(run_name)
    if model_path is None:
        model_path = resolve_latest_model(run_name)
    else:
        # Workers are spawned processes whose cwd may differ; a relative path
        # would crash them inside _worker_init (surfacing as BrokenProcessPool).
        model_path = os.path.abspath(os.fspath(model_path))
    if workers is None:
        workers = max(1, (os.cpu_count() or 4) - 2)

    protocol = dict(sample_temp=sample_temp, playout_temp=playout_temp,
                    u_max=u_max, max_plies=max_plies, random_move=random_move)
    identity = dict(protocol, model_sha256=_file_sha256(model_path))
    # This module's own source, taken FROM the manifest rather than hashed
    # again: two separate reads could straddle an edit and record provenance
    # that disagrees with itself.
    manifest = source_manifest()
    identity_generator = manifest["modules"]["chess_engine.value_data_gen_v2"]

    interval = chunk_seed_interval(seed, n_games, chunk)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    _assert_safe_out_csv(out_csv, identity, seed, interval)
    lock_fd = _lock_out_csv(out_csv)
    try:
        # Everything the guard read could have changed between the check and
        # the lock; re-read it now that no other invocation can interfere.
        lines_before = _assert_safe_out_csv(out_csv, identity, seed, interval)
        _assert_still_the_locked_file(lock_fd, out_csv)
        # What the guard just validated. Re-checked before the merge: the
        # workers run for hours, and the lock is advisory -- a `cp` over this
        # path in the meantime keeps the inode and would otherwise have its
        # rows blessed by the digest this run writes at the end.
        prefix_digest = csv_digest(out_csv)

        # Append-only history, so a dataset says which invocations built it.
        # (Empty CSV => start fresh: the guard has already established that
        # nothing in this file needs to be accounted for.)
        prior = _read_meta(meta_path_for(out_csv)) or {}
        nonempty = os.path.getsize(out_csv) > 0
        history = list(prior.get("invocations") or []) if nonempty else []
        if nonempty and not history:
            # Pre-ledger sidecar: keep its seed so it cannot be replayed. The
            # guard has already established that it accounts for every row.
            history = [{"seed": prior.get("seed"), "status": "complete",
                        "samples_merged": prior.get("samples_merged"),
                        # Persisted so the NEXT append can rebuild this
                        # entry's chunk interval too, not just this one.
                        "games_requested": prior.get("games_requested"),
                        "chunk": prior.get("chunk"),
                        "note": "reconstructed from a pre-ledger sidecar"}]

        meta = {
            "generator": GENERATOR_ID,
            "status": "in_progress",
            "run": run_name,
            "model_path": model_path,
            "games_requested": n_games,
            "sample_temp": sample_temp,
            "playout_temp": playout_temp,
            "u_max": u_max,
            "max_plies": max_plies,
            "random_move": random_move,
            "model_sha256": identity["model_sha256"],
            "seed": seed,
            "chunk": chunk,
            "workers": workers,
            # The module is untracked, so two arms generated days apart could
            # come from different code with identical protocol fields. This
            # pins the implementation that produced the rows.
            "generator_sha256": identity_generator,
            "source_manifest": manifest,
            "invocations": history,
        }
        # Everything fallible happens BEFORE the claim: once the sidecar says
        # in_progress, an exception that escapes without reaching the
        # finalising `finally` would leave a good dataset marked interrupted
        # and unusable. A `--games` typo raising MemoryError while building
        # `jobs` was exactly that hole.
        #
        # Unique invocation token: parts of a crashed or concurrent invocation
        # are never merged by this one (a plain timestamp could collide).
        parts_prefix = f"{out_csv}.{uuid.uuid4().hex}-"
        sizes = [chunk] * (n_games // chunk)
        if n_games % chunk:
            sizes.append(n_games % chunk)
        jobs = [(i, size, seed) for i, size in enumerate(sizes)]

        # Claim the destination BEFORE playing: a run that dies mid-generation
        # then still leaves a sidecar describing what produced the rows in the
        # CSV, instead of an unattributable file. `total_lines_in_csv` in the
        # final sidecar is counted from the file and is the authoritative
        # count; `samples_kept` is only what this parent was told about, which
        # after an interrupted run can be less than what reached the CSV.
        t0 = time.time()
        kept = 0
        played = 0
        _write_meta(meta_path_for(out_csv), meta)   # last statement before the
        try:                                        # protecting try/finally
            with ProcessPoolExecutor(
                max_workers=workers, initializer=_worker_init,
                initargs=(model_path, parts_prefix, protocol,
                          identity["model_sha256"], manifest["manifest_sha256"]),
            ) as ex:
                for n_played, n_kept in ex.map(_play_chunk, jobs):
                    kept += n_kept
                    played += n_played
                    if played % (chunk * workers) < chunk:
                        rate = played / (time.time() - t0)
                        print(f"{played}/{n_games} games, kept {kept} "
                              f"({rate:.1f} games/s)", flush=True)
            status = "complete"
        except BaseException:
            status = "interrupted"
            raise
        finally:
            # Merge and record in the same block: whatever reached the CSV is
            # described by the sidecar even when the pool died.
            _assert_still_the_locked_file(lock_fd, out_csv)
            if csv_digest(out_csv) != prefix_digest:
                raise RuntimeError(
                    f"{out_csv} changed while this run was generating: it no "
                    "longer hashes to what the guard validated, so merging "
                    "would append this run's rows onto unknown data"
                )
            merged = _merge_parts_into_fd(parts_prefix, lock_fd)
            os.fsync(lock_fd)     # rows durable before the sidecar calls them so
            _assert_still_the_locked_file(lock_fd, out_csv)
            total_lines = count_lines(out_csv)
            if total_lines != lines_before + merged:
                raise RuntimeError(
                    f"{out_csv} holds {total_lines} lines but this run started "
                    f"from {lines_before} and merged {merged}: something else "
                    "wrote to it, so the dataset's contents are unknown"
                )
            if status == "complete" and merged != kept:
                raise RuntimeError(
                    f"{out_csv}: workers reported {kept} samples but {merged} "
                    "were merged. Part files were lost, so the dataset is not "
                    "what the run played."
                )
            # A failed run that merged NOTHING left the dataset exactly as it
            # was, so it must not condemn it: the attempt is recorded in the
            # ledger, but a previously complete dataset stays complete and
            # usable. Only a failure that actually moved rows quarantines it.
            attempt = {
                "seed": seed, "chunk": chunk, "status": status,
                "merged_rows": merged > 0,
                "chunk_seed_start": interval[0], "n_chunks": interval[1],
                "generator_sha256": identity_generator,
                "manifest_sha256": manifest["manifest_sha256"],
                "games_requested": n_games, "games_played": played,
                "samples_merged": merged,
                "model_sha256": identity["model_sha256"],
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                              time.gmtime()),
            }
            if merged == 0 and history:
                # The dataset is byte-for-byte what it was, so it keeps the
                # summary that described it -- whether this run failed or was
                # a no-op (`--games 0`). Only the ledger records the attempt;
                # replacing the summary would describe the file by a run that
                # put nothing into it.
                meta = {k: v for k, v in prior.items() if k != "invocations"}
                meta["invocations"] = history + [attempt]
            else:
                meta.update(
                    status=status,
                    games_played=played,
                    samples_kept=kept,
                    samples_merged=merged,
                    csv_sha256=csv_digest(out_csv),
                    discard_rate=round(1 - kept / played, 4) if played else None,
                    wall_seconds=round(time.time() - t0, 1),
                    # Counted from the file, so this is the authoritative row
                    # count; samples_kept is only what this parent was told
                    # about, which after an interrupted run can be less than
                    # what actually landed.
                    total_lines_in_csv=total_lines,
                    invocations=history + [attempt],
                )
            _write_meta(meta_path_for(out_csv), meta)
    finally:
        os.close(lock_fd)

    print(f"done: kept {kept}/{played} games -> {out_csv} "
          f"(total {meta.get('total_lines_in_csv', total_lines)} lines, "
          f"{time.time()-t0:.0f}s)", flush=True)
    return kept


def build_parser():
    """Argument parser, exposed so tests can check the CLI contract without
    running the module (which, if --out ever lost `required`, would generate)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--run", default=None,
                        help="run name (default: CHESS_RUN, then the default run)")
    parser.add_argument("--out", required=True,
                        help="output CSV; required, must end in .csv, and holds "
                             "exactly one protocol")
    parser.add_argument("--model", default=None,
                        help="explicit .pth path (default: the run's latest checkpoint)")
    parser.add_argument("--workers", type=int, default=None,
                        help="worker processes (default: cpu_count - 2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-temp", type=float, default=SAMPLE_TEMP,
                        help=f"prefix sampling temperature (default {SAMPLE_TEMP})")
    parser.add_argument("--no-random-move", dest="random_move",
                        action="store_false",
                        help="replace the uniformly random ply-U move with one "
                             "more policy sample at --sample-temp")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    generate(args.games, run_name=args.run, out_csv=args.out,
             model_path=args.model, workers=args.workers, seed=args.seed,
             sample_temp=args.sample_temp, random_move=args.random_move)
