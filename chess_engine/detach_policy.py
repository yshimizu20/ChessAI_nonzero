"""Detach the SL policy: write a trunk + policy-head-only checkpoint.

Stage 2 of the AlphaGo-2016 pipeline (tasks/todo_rl_policy.md) trains a policy
network with no value head. This takes a supervised ChessModel checkpoint,
drops its value head and saves the rest as a PolicyModel state_dict in a NEW
file, after proving on real positions that the policy logits are unchanged.

    python -m chess_engine.detach_policy --run default [--step 130000] [--out PATH]

Source: runs/<run>/checkpoint/saved_models/model_<step>.pth (highest step when
--step is omitted). Default output: runs/<run>/policy/policy_sl_<step>.pth,
plus a <out stem>.meta.json sidecar. Refuses to write anywhere under a
saved_models directory (run.py resumes from the highest model_*.pth there, so
a foreign file would hijack supervised training) and never overwrites.
"""

import argparse
import datetime
import hashlib
import json
import os
import random
import re
import sys
import tempfile

import chess
import torch

from chess_engine.model.model import (ChessModel, PolicyModel, is_policy_only,
                                      policy_state_dict, value_head_shape)
from chess_engine.utils import run_config
from chess_engine.utils.state import createStateObj
from chess_engine.value_data_gen import resolve_latest_model

_STEP_RE = re.compile(r"^model_(\d+)\.pth$")


def random_positions(n, seed=0, max_plies=60):
    """n boards reached by random legal moves from the start position.

    Board i gets an even ply count (White to move) when i is even and an odd
    one (Black to move) when i is odd, 1..max_plies, so both colours -- and
    hence both canonical orientations -- are covered.
    """
    rng = random.Random(seed)
    boards = []
    for i in range(n):
        plies = 2 * rng.randint(1, max_plies // 2) - (i % 2)
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        boards.append(board)
    return boards


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar_path(out):
    return os.path.splitext(out)[0] + ".meta.json"


def _under_saved_models(path):
    """True if `path`, as given or with symlinks resolved, passes through a
    directory named saved_models."""
    return any("saved_models" in os.path.normpath(p).split(os.sep)
               for p in (path, os.path.realpath(path)))


def _resolve_source(run, step):
    if step is None:
        source = resolve_latest_model(run)
    else:
        source = os.path.abspath(
            os.path.join(run_config.saved_models_dir(run), f"model_{step}.pth"))
    match = _STEP_RE.match(os.path.basename(source))
    return source, int(match.group(1))


def detach(source):
    """(ChessModel, PolicyModel, keys_dropped) for a ChessModel checkpoint."""
    state_dict = torch.load(source, map_location="cpu", weights_only=True)
    if is_policy_only(state_dict):
        raise ValueError(f"{source} has no value head; it is already policy-only")
    value_channels, value_hidden = value_head_shape(state_dict)
    chess_model = ChessModel(verbose=False, value_channels=value_channels,
                             value_hidden=value_hidden)
    chess_model.load_state_dict(state_dict, strict=True)
    kept = policy_state_dict(state_dict)
    policy_model = PolicyModel()
    policy_model.load_state_dict(kept, strict=True)
    keys_dropped = [k for k in state_dict if k not in kept]
    return chess_model.eval(), policy_model.eval(), keys_dropped


def policies_identical(chess_model, policy_model, n=64, seed=0):
    """Bit-for-bit equality of the policy logits on n random-play positions."""
    x = torch.stack([createStateObj(b) for b in random_positions(n, seed)])
    with torch.no_grad():
        return torch.equal(policy_model(x), chess_model(x)[0])


def _stage(write, directory):
    """Write `write(fileobj)` to a fresh temp file in `directory`; return its path.

    mkstemp creates the file exclusively under a random name, so a stray
    symlink or a concurrent run can never redirect or share the write.
    """
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            write(f)
    except BaseException:
        os.unlink(tmp)
        raise
    return tmp


def publish(state_dict, meta, out, meta_path):
    """Write the checkpoint and its sidecar, never replacing an existing file.

    Both files are staged first, then published with os.link, which fails
    with FileExistsError if the destination exists (dangling symlinks
    included) instead of overwriting it. The sidecar goes first and is
    withdrawn if the checkpoint cannot be published, so a checkpoint on disk
    always has its sidecar. A crash between the two links leaves only a
    sidecar, which the next run refuses to overwrite: delete it and rerun.
    """
    directory = os.path.dirname(os.path.abspath(out))
    os.makedirs(directory, exist_ok=True)
    meta_bytes = (json.dumps(meta, indent=2) + "\n").encode()
    staged = []
    try:
        staged.append(_stage(lambda f: torch.save(state_dict, f), directory))
        staged.append(_stage(lambda f: f.write(meta_bytes), directory))
        os.link(staged[1], meta_path)
        try:
            os.link(staged[0], out)
        except BaseException:
            os.unlink(meta_path)
            raise
    finally:
        for tmp in staged:
            os.unlink(tmp)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run name, e.g. default")
    parser.add_argument("--step", type=int, default=None,
                        help="source model_<step>.pth (default: the run's highest step)")
    parser.add_argument("--out", default=None,
                        help="output .pth (default: runs/<run>/policy/policy_sl_<step>.pth)")
    args = parser.parse_args(argv)

    try:
        source, step = _resolve_source(args.run, args.step)
    except (ValueError, FileNotFoundError) as exc:  # unknown run / no models
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not os.path.exists(source):
        print(f"error: source checkpoint not found: {source}", file=sys.stderr)
        return 1
    out = args.out or os.path.join(run_config.run_dir(args.run), "policy",
                                   f"policy_sl_{step}.pth")
    meta_path = sidecar_path(out)
    if _under_saved_models(out):
        print(f"error: refusing to write under a saved_models directory: {out}",
              file=sys.stderr)
        return 1
    for path in (out, meta_path):
        if os.path.lexists(path):
            print(f"error: {path} already exists; not overwriting", file=sys.stderr)
            return 1

    try:
        chess_model, policy_model, keys_dropped = detach(source)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not policies_identical(chess_model, policy_model):
        print("error: PolicyModel logits differ from ChessModel's; wrote nothing",
              file=sys.stderr)
        return 1

    params = sum(p.numel() for p in policy_model.parameters())
    meta = {
        "source": source,
        "source_sha256": sha256_file(source),
        "run": args.run,
        "step": step,
        "params": params,
        "keys_dropped": keys_dropped,
        "created_utc": datetime.datetime.now(datetime.timezone.utc)
                       .isoformat(timespec="seconds"),
    }
    try:
        publish(policy_model.state_dict(), meta, out, meta_path)
    except FileExistsError as exc:  # created by someone else since the check
        print(f"error: {exc.filename2 or exc.filename} appeared while running; "
              "not overwriting", file=sys.stderr)
        return 1
    print(f"wrote {out} ({params:,} params) from {source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
