"""Play games with a trained ChessModel: model vs model, or human vs model.

Terminal board + PGN export. This is a qualitative play / inspection tool. Each
side picks moves with one of three engines (--engine, or per-side
--white-engine / --black-engine): raw policy argmax (default, no search),
topk-value (1-ply value lookahead), or mcts (AlphaZero-style PUCT search over
the policy + value heads).

Checkpoints are given by run number (e.g. 100000) or a full .pth path.

Examples:
    # watch two checkpoints play, save the game
    python play.py --white 100000 --black 50000 --out game.pgn

    # play against the model as Black
    python play.py --white 100000 --black human

    # MCTS (White) vs raw policy (Black), same checkpoint
    python play.py --white 100000 --black 100000 \
        --white-engine mcts --black-engine policy --sims 200

The written PGN can be pasted into lichess.org/paste for a graphical board.
"""

import argparse
import copy
import os

import chess
import chess.pgn
import torch

from chess_engine.model.model import (ChessModel, PolicyModel, is_policy_only,
                                      value_head_shape)
from chess_engine import rules
from chess_engine.inference import select_policy_move, select_policy_topk_value_move
from chess_engine.search import select_mcts_move
from chess_engine.utils import run_config
from chess_engine.utils.state import createStateObj


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Bare run numbers resolve against one run's saved models. Defaults to the
# 'default' run; set CHESS_RUN=10m to point the same run numbers at that run.
CHECKPOINT_DIR = run_config.saved_models_dir()


def resolve_checkpoint(spec):
    """Accept a bare run number (e.g. '100000') or a full .pth path."""
    if spec.isdigit():
        return os.path.join(CHECKPOINT_DIR, f"model_{spec}.pth")
    return spec


class _ChannelsLastInput(torch.nn.Module):
    """Runs `net` on a channels_last copy of its input. Inside the traced
    graph, so callers keep passing ordinary contiguous tensors."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.contiguous(memory_format=torch.channels_last))


MPS_FREEZE = ("off", "on", "on_cl")  # load_model(mps_freeze=...) choices


def freeze_for_device(model, device, channels_last):
    """An inference copy of `model` on `device`, traced and frozen
    (torch.jit.freeze folds BatchNorm into the convolutions). channels_last:
    channels_last weights, and the input converted inside the traced graph
    (_ChannelsLastInput), so callers keep passing contiguous tensors.

    The example input is traced on `device`. Inference only: no gradients,
    no state_dict to train, and forward takes the input alone (a ChessModel's
    apply_tanh=True default is baked in). Any batch size runs (the trace has
    no shape-dependent control flow). Not bit-identical to eager: outputs
    differ by rounding. `model` itself is not changed.

    On MPS (gen_03, 256 positions, 2026-10-12) both layouts traced and froze;
    max abs diff vs the eager MPS net <= 6e-6 (policy) and 6e-7 (value) at
    batch 1 and 64 (tests/test_mps_freeze.py bounds it by 1e-4).
    """
    device = torch.device(device)
    net = copy.deepcopy(model).to(device)
    if channels_last:
        net = _ChannelsLastInput(net.to(memory_format=torch.channels_last))
    net = net.eval()
    example = createStateObj(chess.Board()).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.jit.freeze(torch.jit.trace(net, example))


def freeze_for_cpu(model):
    """A CPU inference copy of `model`: freeze_for_device(model, "cpu",
    channels_last=True).

    2.3x faster per batch-1 forward than eager on this Mac, 1 thread
    (bench/batched_mcts/results/mcts_speed/step1_gate1_freeze.json). Not
    bit-identical to eager: outputs differ by rounding (max abs diff 1.3e-5 at
    batch 1 over 256 positions; tests/test_cpu_freeze.py bounds it by 1e-4 at
    batch 5).
    """
    return freeze_for_device(model, "cpu", channels_last=True)


def load_model(spec, device, inference=False, mps_freeze="off"):
    """Load a checkpoint as a ChessModel, or a PolicyModel for a policy-only
    state_dict, on `device`, in eval mode.

    inference=True on a CPU device returns freeze_for_cpu(model) instead: a
    faster module for play only (match.py). Training callers keep the default.
    Other devices ignore it (MPS keeps the eager model).
    mps_freeze (MPS_FREEZE) on an MPS device: "on" returns
    freeze_for_device(model, device, channels_last=False), "on_cl" the
    channels_last one, "off" the eager model. Other devices ignore it.
    """
    if mps_freeze not in MPS_FREEZE:
        raise ValueError(f"mps_freeze must be one of {MPS_FREEZE}, got {mps_freeze!r}")
    path = resolve_checkpoint(spec)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state_dict = torch.load(path, map_location=device, weights_only=True)
    if is_policy_only(state_dict):
        # Trunk + policy head only (chess_engine/detach_policy.py, RL policy):
        # usable with engine=policy; topk-value and mcts need a value head.
        model = PolicyModel()
        model.load_state_dict(state_dict)
    else:
        # Value-head geometry varies across checkpoints (see model.value_head_shape),
        # so read it from the weights rather than assuming the constructor defaults.
        value_channels, value_hidden = value_head_shape(state_dict)
        model = ChessModel(verbose=False, value_channels=value_channels,
                           value_hidden=value_hidden)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    kind = torch.device(device).type
    if inference and kind == "cpu":
        return freeze_for_cpu(model)
    if mps_freeze != "off" and kind == "mps":
        return freeze_for_device(model, device, channels_last=mps_freeze == "on_cl")
    return model


def make_model_player(model, device, engine, temperature, mcts_opts):
    def get_move(board):
        if engine == "mcts":
            return select_mcts_move(
                model, board, device,
                num_simulations=mcts_opts["sims"],
                c_puct=mcts_opts["c_puct"],
                temperature=temperature,
                prior_temp=mcts_opts["prior_temp"],
                dirichlet_eps=mcts_opts["dirichlet_eps"],
                dirichlet_alpha=mcts_opts["dirichlet_alpha"],
                generator=mcts_opts["generator"],
                repetition_draws=mcts_opts["repetition_draws"],
            )
        if engine == "topk-value":
            return select_policy_topk_value_move(model, board, device)
        return select_policy_move(
            model, board, device, temperature=temperature,
            generator=mcts_opts["generator"],
        )

    return get_move


def make_human_player():
    def get_move(board):
        while True:
            raw = input("Your move (uci/san, or 'quit'/'resign'): ").strip()
            if raw in ("quit", "resign"):
                return raw
            move = None
            try:
                candidate = chess.Move.from_uci(raw)
                if candidate in board.legal_moves:
                    move = candidate
            except ValueError:
                pass
            if move is None:
                try:
                    move = board.parse_san(raw)
                except ValueError:
                    move = None
            if move is not None and move in board.legal_moves:
                return move
            print("  illegal / unparseable move, try again")

    return get_move


def render_board(board):
    """Compact Unicode board: piece glyphs, '·' for empty, rank/file labels."""
    lines = []
    for rank in range(7, -1, -1):
        cells = []
        for file in range(8):
            piece = board.piece_at(chess.square(file, rank))
            cells.append(piece.unicode_symbol() if piece else "·")
        lines.append(f"{rank + 1}  " + " ".join(cells))
    lines.append("   " + " ".join("abcdefgh"))
    return "\n".join(lines)


def play_game(white, black, max_plies=400):
    """Run one game. white/black are callables board -> chess.Move (or the
    string 'quit'/'resign'). Prints the board after every ply. Returns a
    chess.pgn.Game with the Result header set.
    """
    board = chess.Board()
    game = chess.pgn.Game()
    node = game
    players = {chess.WHITE: white, chess.BLACK: black}

    print(render_board(board), "\n")

    resigned_by = None
    plies = 0
    while rules.outcome(board) is None and plies < max_plies:
        mover_color = board.turn
        move = players[mover_color](board)
        if isinstance(move, str):  # 'quit' / 'resign'
            resigned_by = mover_color
            break

        san = board.san(move)
        node = node.add_variation(move)
        board.push(move)
        plies += 1

        label = "White" if mover_color == chess.WHITE else "Black"
        print(f"{plies}. {label}: {san}")
        print(render_board(board), "\n")

    outcome = rules.outcome(board)  # threefold repetition is an automatic draw
    if resigned_by is not None:
        result = "0-1" if resigned_by == chess.WHITE else "1-0"
    elif outcome is not None:
        result = outcome.result()
    else:
        result = "*"  # hit the ply cap -> unfinished

    game.headers["Result"] = result
    ending = f" ({outcome.termination.name})" if resigned_by is None and outcome else ""
    print(f"Result: {result}{ending}")
    return game


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    engines = ["policy", "topk-value", "mcts"]
    parser.add_argument("--white", required=True, help="run number, checkpoint path, or 'human'")
    parser.add_argument("--black", required=True, help="run number, checkpoint path, or 'human'")
    parser.add_argument("--engine", default="policy", choices=engines,
                        help="default move selection for both sides (default: policy argmax)")
    parser.add_argument("--white-engine", default=None, choices=engines,
                        help="override the engine for White (defaults to --engine)")
    parser.add_argument("--black-engine", default=None, choices=engines,
                        help="override the engine for Black (defaults to --engine)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (0 = deterministic; ignored by topk-value)")
    parser.add_argument("--sims", type=int, default=100, help="mcts: simulations per move")
    parser.add_argument("--c-puct", type=float, default=1.5, help="mcts: exploration constant")
    parser.add_argument("--prior-temp", type=float, default=1.0,
                        help="mcts: policy-prior temperature (>1 flattens, <1 sharpens)")
    parser.add_argument("--dirichlet-eps", type=float, default=0.0,
                        help="mcts: root Dirichlet noise weight (0 = off)")
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3,
                        help="mcts: root Dirichlet noise alpha")
    parser.add_argument("--repetition-draws", default="on", choices=["on", "off"],
                        help="mcts: score repeated positions in the search as draws "
                             "(off = fivefold only). The game itself ends at threefold")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed for reproducible sampling / root noise")
    parser.add_argument("--max-plies", type=int, default=400, help="ply cap before result is '*'")
    parser.add_argument("--out", default=None, help="write the PGN to this file")
    args = parser.parse_args()

    device = pick_device()
    print(f"Using device: {device}\n")

    generator = None
    if args.seed is not None:
        generator = torch.Generator()
        generator.manual_seed(args.seed)

    mcts_opts = {
        "sims": args.sims,
        "c_puct": args.c_puct,
        "prior_temp": args.prior_temp,
        "dirichlet_eps": args.dirichlet_eps,
        "dirichlet_alpha": args.dirichlet_alpha,
        "generator": generator,
        "repetition_draws": args.repetition_draws == "on",
    }

    def build(spec, engine):
        if spec == "human":
            return make_human_player(), "Human"
        player = make_model_player(load_model(spec, device), device, engine,
                                   args.temperature, mcts_opts)
        return player, f"{spec} [{engine}]"

    white, white_name = build(args.white, args.white_engine or args.engine)
    black, black_name = build(args.black, args.black_engine or args.engine)

    game = play_game(white, black, max_plies=args.max_plies)
    game.headers["Event"] = "ChessAI play.py"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name

    pgn = str(game)
    if args.out:
        with open(args.out, "w") as fp:
            fp.write(pgn + "\n")
        print(f"\nSaved PGN -> {args.out}  (paste into lichess.org/paste)")
    else:
        print("\n" + pgn)
        print("\n(paste into lichess.org/paste for a graphical board)")


if __name__ == "__main__":
    main()
