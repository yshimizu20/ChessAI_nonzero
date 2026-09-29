"""Tests for chess_engine/rules.py (threefold repetition as an automatic draw)
and the game loops that adjudicate with it (match.py, selfplay_gen.py).

Also pins python-chess's private `Board._transposition_key()`, which the MCTS
repetition rule uses as position identity: it must agree with the public
`is_repetition()` (castling rights and a LEGAL ep capture are part of the
position; the clocks are not).
"""

import chess
import numpy as np

import match
import play
from chess_engine import rules, selfplay_gen

SHUFFLE = ("Nf3", "Nf6", "Ng1", "Ng8")


def _board(*sans, fen=None):
    board = chess.Board(fen) if fen else chess.Board()
    for san in sans:
        board.push_san(san)
    return board


# --- rules.outcome ------------------------------------------------------------

def test_threefold_is_an_automatic_draw():
    board = _board(*SHUFFLE, *SHUFFLE)
    assert board.outcome(claim_draw=False) is None  # python-chess: not automatic
    o = rules.outcome(board)
    assert o.termination == chess.Termination.THREEFOLD_REPETITION
    assert o.result() == "1/2-1/2" and o.winner is None


def test_twofold_is_not_over():
    assert rules.outcome(_board(*SHUFFLE)) is None
    assert rules.outcome(_board(*SHUFFLE, *SHUFFLE[:3])) is None


def test_pawn_move_in_between_breaks_the_repetition():
    # the start position occurred twice before the pawn moves; they do not
    # count toward the repetition of the position after 1.e4 e5
    assert rules.outcome(_board(*SHUFFLE, "e4", "e5", *SHUFFLE)) is None
    o = rules.outcome(_board(*SHUFFLE, "e4", "e5", *SHUFFLE, *SHUFFLE))
    assert o.termination == chess.Termination.THREEFOLD_REPETITION


def test_checkmate_still_checkmate():
    o = rules.outcome(_board("f3", "e5", "g4", "Qh4#"))
    assert o.termination == chess.Termination.CHECKMATE and o.result() == "0-1"


def test_fifty_move_rule_is_not_automatic():
    board = chess.Board("7k/8/8/8/8/8/8/K6R w - - 100 80")
    assert board.can_claim_fifty_moves() and rules.outcome(board) is None


# --- position identity (_transposition_key) -----------------------------------

def test_castling_rights_are_part_of_the_position():
    before = _board("e4", "e5")
    after = _board("e4", "e5", "Ke2", "Ke7", "Ke1", "Ke8")
    assert before.board_fen() == after.board_fen() and before.turn == after.turn
    assert before._transposition_key() != after._transposition_key()
    assert not after.is_repetition(2)
    # castling rights are already gone; one more walk does repeat
    again = _board("e4", "e5", "Ke2", "Ke7", "Ke1", "Ke8", "Ke2", "Ke7", "Ke1", "Ke8")
    assert again._transposition_key() == after._transposition_key()
    assert again.is_repetition(2)


def test_legal_ep_capture_is_part_of_the_position():
    # Black's d4 pawn can take e2-e4 en passant (on e3); after two king
    # move pairs the same placement recurs without the ep right.
    board = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    board.push_san("e4")
    assert board.has_legal_en_passant()
    with_ep = board._transposition_key()
    for san in ("Kd7", "Kd2", "Ke8", "Ke1"):
        board.push_san(san)
    assert board.ep_square is None
    no_ep = board._transposition_key()
    assert with_ep[:-1] == no_ep[:-1]  # pieces, turn, castling identical
    assert with_ep != no_ep
    assert not board.is_repetition(2)


def test_unusable_ep_square_is_not_part_of_the_position():
    board = _board("e4")  # no black pawn can take on e3
    assert board.ep_square is not None and not board.has_legal_en_passant()
    # board.fen() already drops the unusable ep square; the rebuilt board has none
    assert board._transposition_key() == chess.Board(board.fen())._transposition_key()


def _key_repetition_count(board):
    """Occurrences of the current position by _transposition_key, over the
    same window python-chess is_repetition() walks (back to the last
    irreversible move)."""
    key = board._transposition_key()
    b = board.copy()
    count = 1
    while b.move_stack:
        move = b.pop()
        if b.is_irreversible(move):
            break
        count += b._transposition_key() == key
    return count


def test_transposition_key_matches_is_repetition():
    sequences = [
        SHUFFLE * 2,
        ("e4", "e5") + SHUFFLE * 2,
        ("e4", "e5") + ("Ke2", "Ke7", "Ke1", "Ke8") * 3,
        ("Nc3", "Nc6", "Nb1", "Nb8", "e4", "Nc6", "Nc3", "Nb8", "Nb1", "Nc6"),
        ("e4", "d5", "e5", "f5", "Ke2", "Kf7", "Ke1", "Ke8", "Ke2", "Kf7"),
    ]
    checked = 0
    for sans in sequences:
        board = chess.Board()
        for san in sans:
            board.push_san(san)
            k = _key_repetition_count(board)
            for n in (2, 3):
                assert board.is_repetition(n) == (k >= n), (sans, board.fen(), n, k)
            checked += k >= 2
    assert checked >= 5  # the sequences really do repeat


# --- match.py openings and games ----------------------------------------------

def test_random_opening_never_passes_through_a_finished_game():
    # seed 4472 over 80 plies passed through a threefold at ply 56 when the
    # opening stopped only on board.is_game_over() (fivefold)
    moves = match.random_opening(4472, 80)
    assert len(moves) == 56
    assert rules.outcome(_line(moves)).termination == chess.Termination.THREEFOLD_REPETITION
    for seed in list(range(200)) + [4472]:
        moves = match.random_opening(seed, 80)
        board = chess.Board()
        for move in moves[:-1]:
            board.push(move)
            assert rules.outcome(board) is None, (seed, board.fen())


def _line(moves):
    board = chess.Board()
    for move in moves:
        board.push(move)
    return board


def test_play_game_ends_a_threefold_opening_at_the_repetition():
    opening = list(_board(*SHUFFLE, *SHUFFLE, "e4").move_stack)
    assert len(opening) == 9
    result, plies, ending = match.play_game_ending(
        None, None, None, opening, 300, "policy", "policy", 0.0, {})
    assert (result, plies, ending) == ("1/2-1/2", 8, "THREEFOLD_REPETITION")
    assert match.play_game(None, None, None, opening, 300, "policy", "policy",
                           0.0, {}) == ("1/2-1/2", 8)


def _shuffle_move(board):
    """The knight-shuffle move of the moment (Nf3, Nf6, Ng1, Ng8 in turn)."""
    return board.parse_san(SHUFFLE[len(board.move_stack) % 4])


def test_play_game_stops_at_threefold_during_play(monkeypatch):
    monkeypatch.setattr(match, "select_move", lambda _m, board, *a, **k: _shuffle_move(board))
    assert match.play_game_ending(None, None, None, [], 300, "mcts", "mcts", 0.0,
                                  {}) == ("1/2-1/2", 8, "THREEFOLD_REPETITION")


def test_format_endings():
    results = [(0, True, "1-0", 40, "CHECKMATE"), (1, False, "*", 300, "UNFINISHED"),
               (2, True, "1/2-1/2", 8, "THREEFOLD_REPETITION"),
               (3, True, "0-1", 50, "CHECKMATE")]
    assert match.format_endings(results) == \
        "CHECKMATE 2, THREEFOLD_REPETITION 1, UNFINISHED 1"


# --- selfplay_gen.py ----------------------------------------------------------

def test_selfplay_game_stops_at_threefold_with_zero_z(monkeypatch):
    shuffle = {}

    def fake_search(model, board, *a, **kw):
        shuffle["move"] = _shuffle_move(board)
        return None

    monkeypatch.setattr(selfplay_gen, "run_search", fake_search)
    monkeypatch.setattr(selfplay_gen, "root_visit_policy",
                        lambda *_: {shuffle["move"]: 1.0})
    cfg = dict(sims=1, c_puct=1.5, dirichlet_eps=0.0, dirichlet_alpha=0.3,
               temp_plies=0, max_plies=300, start_fen=None, repetition_draws=True)
    records, result, fens = selfplay_gen.play_one_game(None, None, 0, cfg)
    assert result == "1/2-1/2" and len(records) == len(fens) == 8
    z = selfplay_gen.z_labels(records, result)
    assert z.dtype == np.int8 and (z == 0).all()


# --- play.py ------------------------------------------------------------------

def test_play_game_ends_at_threefold(capsys):
    game = play.play_game(_shuffle_move, _shuffle_move, max_plies=400)
    assert game.headers["Result"] == "1/2-1/2"
    assert len(list(game.mainline_moves())) == 8
    assert "Result: 1/2-1/2 (THREEFOLD_REPETITION)" in capsys.readouterr().out
