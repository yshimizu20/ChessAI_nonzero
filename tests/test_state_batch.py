"""createStateBatch (C9 of tasks/todo_overnight_speed.md in the main checkout)
equals torch.stack([createStateObj(b) for b in boards]) bit for bit.

Positions: random-move games (several seeds; standard and a few Chess960
starts; boards with and without their move stack, since
clean_castling_rights() takes another branch without one) plus HAND_FENS:
every castling-rights combination with either side to move, rights that the
FEN grants but cleaning removes, en passant squares with and without a legal
capture (one pinned), promotions. `coverage` counts those features so the
set cannot silently lose one. bench/batched_mcts/gate_state_batch.py runs the
same check on 10,000 random positions (imports this module).
"""

import random
from collections import Counter

import chess
import pytest
import torch

from chess_engine.utils.state import _castling_code, createStateBatch, createStateObj

_ROOKS = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R"
_RIGHTS = ["".join(f for f, keep in zip("KQkq", (m >> 3 & 1, m >> 2 & 1, m >> 1 & 1, m & 1))
                   if keep) or "-" for m in range(16)]

HAND_FENS = (
    # every combination of the four rights, either side to move
    [f"{_ROOKS} {turn} {rights} - 0 1" for turn in "wb" for rights in _RIGHTS]
    + [
        # rights the FEN grants that clean_castling_rights() removes
        "4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1",          # no rooks
        "r3k2r/8/8/8/8/8/8/R2K3R w KQkq - 0 1",      # white king off e1
        "r3k2r/8/8/8/8/8/8/R3K3 b KQkq - 0 1",       # no rook on h1
        "r2k3r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",      # black king off e8
        # en passant: a legal capture, no capture, a pinned capture
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "rnbqkbnr/pp1ppppp/8/8/2pPP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 3",
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
        "8/8/8/KPp4r/8/8/8/7k w - c6 0 1",
        "7K/8/8/8/R4Pp1/8/8/k7 b - f3 0 1",
        # promotions (pushes, captures, both colours), one legal move
        "4k3/1P6/8/8/8/8/1p6/4K3 w - - 0 1",
        "4k3/1P6/8/8/8/8/1p6/4K3 b - - 0 1",
        "r3k3/1P6/8/8/8/8/8/4K3 w q - 0 1",
        "4k3/8/8/8/8/8/6p1/4K2R b K - 0 1",
        "k7/8/1K6/8/8/8/8/R7 b - - 0 1",
    ]
)
# Chess960 (Shredder FEN rights), as Board(fen, chess960=True)
HAND_960 = [
    "bnrbkrqn/pppppppp/8/8/8/8/PPPPPPPP/BNRBKRQN w FCfc - 0 1",
    "rkrbqnnb/pppppppp/8/8/8/8/PPPPPPPP/RKRBQNNB b CAca - 0 1",
    "qrkrbbnn/pppppppp/8/8/8/8/PPPPPPPP/QRKRBBNN w Db - 0 1",
]


def hand_boards():
    """HAND_FENS and HAND_960 as boards, plus each one after a promotion."""
    out = [chess.Board(f) for f in HAND_FENS] + [chess.Board(f, chess960=True) for f in HAND_960]
    for board in list(out):
        for move in board.legal_moves:
            if move.promotion:
                after = board.copy()
                after.push(move)  # a promoted piece on the board
                out.append(after)
    return out


def random_positions(n, seed, chess960_share=0.05, max_plies=400):
    """n boards from random-move games: each ply kept with probability 1/3,
    as a full copy or a copy without its move stack (half each)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        if rng.random() < chess960_share:
            board = chess.Board.from_chess960_pos(rng.randrange(960))
        else:
            board = chess.Board()
        while len(out) < n and len(board.move_stack) < max_plies and not board.is_game_over():
            board.push(rng.choice(list(board.legal_moves)))
            if rng.random() < 1 / 3:
                out.append(board.copy() if rng.random() < 0.5 else board.copy(stack=False))
    return out


def coverage(boards):
    """Counter of the features the check must see, read with python-chess's
    own methods (not with _castling_code)."""
    c = Counter()
    for b in boards:
        turn = "w" if b.turn == chess.WHITE else "b"
        flags = (b.has_queenside_castling_rights(chess.WHITE),
                 b.has_kingside_castling_rights(chess.WHITE),
                 b.has_queenside_castling_rights(chess.BLACK),
                 b.has_kingside_castling_rights(chess.BLACK))
        c[f"castle_{turn}_{sum(f << i for i, f in enumerate(flags))}"] += 1
        c["black"] += b.turn == chess.BLACK
        if b.ep_square is not None:
            c[f"ep_{'capture' if b.has_legal_en_passant() else 'no_capture'}_{turn}"] += 1
        c["promotion_move"] += any(m.promotion for m in b.legal_moves)
        c["promoted_piece"] += b.promoted != 0
        c["cleaned_rights"] += b.castling_rights != b.clean_castling_rights()
        c["chess960"] += b.chess960
        c["with_stack" if b.move_stack else "no_stack"] += 1
    return c


def assert_coverage(c, n):
    """Every feature present; Black to move about half the time."""
    missing = [f"castle_{t}_{code}" for t in "wb" for code in range(16)
               if not c[f"castle_{t}_{code}"]]
    missing += [k for k in ("ep_capture_w", "ep_capture_b", "ep_no_capture_w",
                            "ep_no_capture_b", "promotion_move", "promoted_piece",
                            "cleaned_rights", "chess960", "with_stack", "no_stack")
                if not c[k]]
    assert not missing, f"coverage lacks {missing}"
    assert 0.4 < c["black"] / n < 0.6, c["black"] / n


def check_equal(boards, encode=createStateBatch, chunks=(None, 1, 7, 64)):
    """encode(boards) == stacked createStateObj, by torch.equal AND by bytes
    (bytes also catch a -0.0 for 0.0), the whole list at once and in chunks of
    each size. Raises AssertionError naming the first board and planes that
    differ. -> the number of boards."""
    want = torch.stack([createStateObj(b) for b in boards])
    for size in chunks:
        step = size or len(boards)
        got = torch.cat([encode(boards[i:i + step]) for i in range(0, len(boards), step)])
        if (got.shape == want.shape and got.dtype == want.dtype and torch.equal(got, want)
                and got.numpy().tobytes() == want.numpy().tobytes()):
            continue
        if got.shape != want.shape or got.dtype != want.dtype:
            raise AssertionError(f"chunk {size}: {got.dtype} {tuple(got.shape)} != "
                                 f"{want.dtype} {tuple(want.shape)}")
        bad = (got.view(torch.int32) != want.view(torch.int32)).flatten(2).any(2)  # (B, 21)
        i = int(bad.any(1).nonzero()[0])
        raise AssertionError(f"chunk {size}: board {i} ({boards[i].fen()}, chess960="
                             f"{boards[i].chess960}, stack={bool(boards[i].move_stack)}) "
                             f"differs in planes {bad[i].nonzero().flatten().tolist()}")
    return len(boards)


def test_hand_picked_positions():
    boards = hand_boards()
    check_equal(boards)
    c = coverage(boards)
    assert all(c[f"castle_{t}_{code}"] for t in "wb" for code in range(16))
    assert c["promoted_piece"] >= 4 and c["cleaned_rights"] >= 4 and c["chess960"] == 3


def test_random_positions_2000():
    boards = [b for seed in range(4) for b in random_positions(500, seed)] + hand_boards()
    assert_coverage(coverage(boards), len(boards))
    assert check_equal(boards) == len(boards)


def test_castling_code_is_the_four_methods():
    for b in hand_boards() + random_positions(300, 9, chess960_share=0.3):
        flags = (b.has_queenside_castling_rights(chess.WHITE),
                 b.has_kingside_castling_rights(chess.WHITE),
                 b.has_queenside_castling_rights(chess.BLACK),
                 b.has_kingside_castling_rights(chess.BLACK))
        assert _castling_code(b) == sum(f << i for i, f in enumerate(flags)), b.fen()


def test_empty_and_single():
    assert createStateBatch([]).shape == (0, 21, 8, 8)
    board = chess.Board("rnbqkbnr/pp1ppppp/8/8/2pPP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 3")
    assert torch.equal(createStateBatch([board])[0], createStateObj(board))


@pytest.mark.parametrize("corrupt", ["flip", "negative_zero"])
def test_check_equal_fails_on_a_corrupted_plane(corrupt):
    boards = hand_boards()[:40]

    def bad(chunk):
        x = createStateBatch(chunk)
        if corrupt == "flip":
            x[-1, 20, 0, 0] = 1.0 - x[-1, 20, 0, 0]
        else:
            x[-1, 13, 7, 7] = -0.0  # torch.equal cannot see it
        return x

    with pytest.raises(AssertionError, match="differs in planes"):
        check_equal(boards, bad)
