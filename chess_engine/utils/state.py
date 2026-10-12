import logging
from collections import defaultdict

import chess
import chess.pgn
import numpy as np
import torch

from chess_engine.utils.utils import uci_dict, uci_table

# Set up logging for data processing statistics
logger = logging.getLogger(__name__)


# Number of input channels for the state representation
# This should match the model's input channels
STATE_CHANNELS = 21


def _make_trajectory(king_start, king_dest, rook_start, rook_dest):
    """Create a pre-computed trajectory array for castling moves."""
    arr = np.zeros((8, 8), dtype=np.float32)
    arr[king_start // 8, king_start % 8] = -1.0
    arr[king_dest // 8, king_dest % 8] = 1.0
    arr[rook_start // 8, rook_start % 8] = -1.0
    arr[rook_dest // 8, rook_dest % 8] = 1.0
    return arr


# Pre-computed castling trajectories (unrotated)
# These are computed once at module load time for performance
_TRAJ_WHITE_QUEENSIDE = _make_trajectory(chess.E1, chess.C1, chess.A1, chess.D1)
_TRAJ_WHITE_KINGSIDE = _make_trajectory(chess.E1, chess.G1, chess.H1, chess.F1)
_TRAJ_BLACK_QUEENSIDE = _make_trajectory(chess.E8, chess.C8, chess.A8, chess.D8)
_TRAJ_BLACK_KINGSIDE = _make_trajectory(chess.E8, chess.G8, chess.H8, chess.F8)

# Pre-computed castling trajectories (rotated 180 degrees for Black's perspective)
_TRAJ_WHITE_QUEENSIDE_ROT = np.flip(_TRAJ_WHITE_QUEENSIDE).copy()
_TRAJ_WHITE_KINGSIDE_ROT = np.flip(_TRAJ_WHITE_KINGSIDE).copy()
_TRAJ_BLACK_QUEENSIDE_ROT = np.flip(_TRAJ_BLACK_QUEENSIDE).copy()
_TRAJ_BLACK_KINGSIDE_ROT = np.flip(_TRAJ_BLACK_KINGSIDE).copy()


def rot(sq):
    """
    180-degree rotation for board coordinates.
    Maps square index to its 180-degree rotated counterpart.

    Args:
        sq: Square index (0-63)

    Returns:
        Rotated square index (0-63)

    Example:
        rot(0) = 63 (a1 -> h8)
        rot(63) = 0 (h8 -> a1)
    """
    return 63 - sq


def canonicalize_move(move, rotate):
    """
    Canonicalize a move for Black-to-move positions.

    When rotate=True, applies 180-degree rotation to the move
    so that Black's perspective is represented as if playing from
    the bottom of the board (like White).

    Args:
        move: chess.Move object
        rotate: Boolean, True if board.turn == chess.BLACK

    Returns:
        chess.Move object in canonical coordinates
    """
    if not rotate:
        return move
    from_sq = rot(move.from_square)
    to_sq = rot(move.to_square)
    return chess.Move(from_sq, to_sq, promotion=move.promotion)


def createStateObj(board):
    """
    Convert board state into a 21 x 8 x 8 tensor with canonical orientation.

    The board is always represented from the side-to-move's perspective
    (as if they are playing from the bottom of the board, like White).
    For Black-to-move positions, pieces and coordinates are rotated 180 degrees.

    Canonical state representation (21 planes):
    - Planes 0-5: Side-to-move pieces (pawn, knight, bishop, rook, queen, king)
    - Planes 6-11: Opponent pieces (pawn, knight, bishop, rook, queen, king)
    - Plane 12: My Left Availability (1.0 fill if can castle left)
    - Plane 13: My Left Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 14: My Right Availability (1.0 fill if can castle right)
    - Plane 15: My Right Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 16: Opponent Left Availability (1.0 fill)
    - Plane 17: Opponent Left Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 18: Opponent Right Availability (1.0 fill)
    - Plane 19: Opponent Right Trajectory (king & rook: -1.0 at start, +1.0 at destination)
    - Plane 20: En passant square (in canonical coordinates)

    Left/Right is relative to the canonical board:
    - White's turn: Left = Queenside (a-file), Right = Kingside (h-file)
    - Black's turn: Left = Kingside, Right = Queenside (board is flipped 180°)
    """
    state = np.zeros((STATE_CHANNELS, 8, 8), dtype=np.float32)
    rotate = board.turn == chess.BLACK
    stm = board.turn
    opp = not stm

    # Place pieces on the board (planes 0-11) using batched bitboard extraction
    # Extract all 12 bitboards (6 piece types × 2 colors) in one numpy operation
    bitboards = np.array(
        [
            board.pieces_mask(chess.PAWN, stm),
            board.pieces_mask(chess.KNIGHT, stm),
            board.pieces_mask(chess.BISHOP, stm),
            board.pieces_mask(chess.ROOK, stm),
            board.pieces_mask(chess.QUEEN, stm),
            board.pieces_mask(chess.KING, stm),
            board.pieces_mask(chess.PAWN, opp),
            board.pieces_mask(chess.KNIGHT, opp),
            board.pieces_mask(chess.BISHOP, opp),
            board.pieces_mask(chess.ROOK, opp),
            board.pieces_mask(chess.QUEEN, opp),
            board.pieces_mask(chess.KING, opp),
        ],
        dtype='>u8',
    )  # big-endian uint64

    # Unpack all 12 bitboards to binary in one operation: (12, 8) bytes -> (12, 64) bits
    layers = np.unpackbits(bitboards.view(np.uint8).reshape(12, 8), axis=1)
    # Reverse bit order for chess square mapping (A1=0, H8=63), reshape to 8x8
    layers = layers[:, ::-1].reshape(12, 8, 8)

    if rotate:
        # Rotate all 12 layers 180 degrees at once
        state[:12] = np.rot90(layers, 2, axes=(1, 2)).astype(np.float32)
    else:
        state[:12] = layers.astype(np.float32)

    # Castling rights with Left/Right semantics (planes 12-19)
    # Left/Right is relative to canonical board orientation
    # Uses pre-computed trajectory arrays for performance
    if stm == chess.WHITE:
        # White's turn (no rotation): Left = Queenside, Right = Kingside
        my_left = board.has_queenside_castling_rights(stm)
        my_right = board.has_kingside_castling_rights(stm)
        opp_left = board.has_queenside_castling_rights(opp)
        opp_right = board.has_kingside_castling_rights(opp)
        # Pre-computed trajectory arrays (no rotation)
        my_left_traj = _TRAJ_WHITE_QUEENSIDE
        my_right_traj = _TRAJ_WHITE_KINGSIDE
        opp_left_traj = _TRAJ_BLACK_QUEENSIDE
        opp_right_traj = _TRAJ_BLACK_KINGSIDE
    else:
        # Black's turn (180° rotation): Left = Kingside, Right = Queenside
        my_left = board.has_kingside_castling_rights(stm)
        my_right = board.has_queenside_castling_rights(stm)
        opp_left = board.has_kingside_castling_rights(opp)
        opp_right = board.has_queenside_castling_rights(opp)
        # Pre-computed trajectory arrays (rotated 180°)
        my_left_traj = _TRAJ_BLACK_KINGSIDE_ROT
        my_right_traj = _TRAJ_BLACK_QUEENSIDE_ROT
        opp_left_traj = _TRAJ_WHITE_KINGSIDE_ROT
        opp_right_traj = _TRAJ_WHITE_QUEENSIDE_ROT

    # Plane 12-13: My Left castling (availability + trajectory)
    if my_left:
        state[12].fill(1.0)
        state[13] = my_left_traj

    # Plane 14-15: My Right castling (availability + trajectory)
    if my_right:
        state[14].fill(1.0)
        state[15] = my_right_traj

    # Plane 16-17: Opponent Left castling (availability + trajectory)
    if opp_left:
        state[16].fill(1.0)
        state[17] = opp_left_traj

    # Plane 18-19: Opponent Right castling (availability + trajectory)
    if opp_right:
        state[18].fill(1.0)
        state[19] = opp_right_traj

    # Plane 20: En passant square (in canonical coordinates)
    if board.ep_square is not None:
        ep = rot(board.ep_square) if rotate else board.ep_square
        state[20, ep // 8, ep % 8] = 1.0

    return torch.from_numpy(state)


def _castling_code(board):
    """createStateObj's four castling flags in one int: bit 0 white queenside,
    1 white kingside, 2 black queenside, 3 black kingside.

    Board.has_queenside / has_kingside_castling_rights with one
    clean_castling_rights() call instead of four: a side has a right iff its
    king is on its back rank (not promoted) and a cleaned right on that rank
    lies below the king (queenside: the lowest right is below it) or above it
    (kingside: the highest right is above it), the loops of those methods.
    No castling_rights at all -> 0 at once (the cleaned rights are a subset).
    """
    if not board.castling_rights:
        return 0
    rights = board.clean_castling_rights()
    code = 0
    for shift, color, rank in ((0, chess.WHITE, chess.BB_RANK_1),
                               (2, chess.BLACK, chess.BB_RANK_8)):
        king = board.kings & board.occupied_co[color] & rank & ~board.promoted
        side = rights & rank
        if king and side:
            code |= ((side & -side) < king) << shift
            code |= ((1 << (side.bit_length() - 1)) > king) << (shift + 1)
    return code


def _castling_planes():
    """(32, 8, 8, 8): createStateObj's planes 12-19 for row 16 * (Black to
    move) + _castling_code, built with its assignments: per slot (my left, my
    right, opponent left, opponent right) the code bit it reads and the
    trajectory it writes."""
    slots = {0: ((0, _TRAJ_WHITE_QUEENSIDE), (1, _TRAJ_WHITE_KINGSIDE),
                 (2, _TRAJ_BLACK_QUEENSIDE), (3, _TRAJ_BLACK_KINGSIDE)),
             1: ((3, _TRAJ_BLACK_KINGSIDE_ROT), (2, _TRAJ_BLACK_QUEENSIDE_ROT),
                 (1, _TRAJ_WHITE_KINGSIDE_ROT), (0, _TRAJ_WHITE_QUEENSIDE_ROT))}
    table = np.zeros((32, 8, 8, 8), dtype=np.float32)
    for black, order in slots.items():
        for code in range(16):
            planes = table[16 * black + code]
            for slot, (bit, traj) in enumerate(order):
                if code >> bit & 1:
                    planes[2 * slot].fill(1.0)
                    planes[2 * slot + 1] = traj
    return table


_CASTLING_PLANES = _castling_planes()
_REVERSE_BITS = np.array([int(f"{i:08b}"[::-1], 2) for i in range(256)], dtype=np.uint8)


def createStateBatch(boards):
    """torch.stack([createStateObj(b) for b in boards]), the same planes bit
    for bit, as one (B, 21, 8, 8) float32 tensor.

    One pass over the boards reads the raw bitboards, side to move, en passant
    square and _castling_code; the rest is array work on all boards at once.
    Planes 0-11: the piece-type masks ANDed with the side-to-move / opponent
    colour masks, as little-endian bytes; for Black the 180-degree rotation
    (square s -> 63 - s) reverses the 8 bytes and the bits inside each byte;
    then ONE np.unpackbits (little bit order: bit s is square s). Planes
    12-19: one lookup in _castling_planes. Plane 20: the en passant square,
    rotated for Black. Every element of the output (allocated by torch, as
    torch.stack allocates it) is written once.
    """
    rows = [(b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
             b.occupied_co[chess.WHITE], b.occupied_co[chess.BLACK],
             b.turn, 64 if b.ep_square is None else b.ep_square, _castling_code(b))
            for b in boards]
    n = len(rows)
    a = np.array(rows, dtype=np.uint64).reshape(n, 11)
    white = a[:, 8] == 1
    black = ~white
    own = np.where(white, a[:, 6], a[:, 7])[:, None]
    other = np.where(white, a[:, 7], a[:, 6])[:, None]
    masks = np.concatenate((a[:, :6] & own, a[:, :6] & other), axis=1).astype("<u8")
    by = masks.view(np.uint8).reshape(n, 12, 8)
    by = np.where(black[:, None, None], _REVERSE_BITS[by[:, :, ::-1]], by)
    bits = np.unpackbits(by, axis=2, bitorder="little")  # (n, 12, 64)

    out = torch.empty((n, STATE_CHANNELS, 8, 8), dtype=torch.float32)
    state = out.numpy()
    state[:, :12] = bits.reshape(n, 12, 8, 8)
    state[:, 12:20] = _CASTLING_PLANES[16 * black + a[:, 10].astype(np.intp)]
    state[:, 20] = 0.0
    ep = a[:, 9].astype(np.int64)
    has_ep = np.flatnonzero(ep < 64)
    sq = np.where(white[has_ep], ep[has_ep], 63 - ep[has_ep])
    state[has_ep, 20, sq // 8, sq % 8] = 1.0
    return out


tag = {"1/2-1/2": 0.0, "1-0": 1.0, "0-1": -1.0}


def create_legal_mask(board):
    """
    Create a boolean mask indicating which moves are legal for the given position.

    Moves are canonicalized so that Black-to-move positions are treated as if
    Black is playing from the bottom of the board (like White).

    Optimized implementation using precomputed lookup table and vectorized operations.

    Args:
        board: A chess.Board object representing the current position

    Returns:
        A tensor of shape (8, 8, 73) with True for legal moves, False otherwise.
        Dimensions: [rank, file, plane] where (rank, file) is the from-square
        and plane is the move type (0-72).
    """
    from chess_engine.utils.utils import _MOVE_ENCODING_TABLE

    rotate = board.turn == chess.BLACK

    # Collect all (rank, file, plane) coordinates for legal moves
    ranks = []
    files = []
    planes = []

    for move in board.legal_moves:
        # Inline rotation: if Black's turn, apply 180° rotation (63 - sq)
        from_sq = 63 - move.from_square if rotate else move.from_square
        to_sq = 63 - move.to_square if rotate else move.to_square

        # Lookup encoding from precomputed table
        key = (from_sq, to_sq, move.promotion)
        encoding = _MOVE_ENCODING_TABLE.get(key)

        if encoding is None:
            # Should never happen for legal moves in the 73-plane space
            continue

        from_square, plane_idx = encoding
        rank = from_square // 8
        file = from_square % 8

        ranks.append(rank)
        files.append(file)
        planes.append(plane_idx)

    # Create mask and set all legal moves in one vectorized operation
    mask = torch.zeros(8, 8, 73, dtype=torch.bool)
    if ranks:
        mask[ranks, files, planes] = True

    return mask


def time_control_base_seconds(time_control):
    """
    Base clock in seconds from a PGN TimeControl header, or None if unparseable.

    Lichess emits "base+increment" ("300+3"), or "-" for correspondence and
    unlimited games. Only the base is read: the increment's contribution depends
    on how long the game runs, so including it would make the same nominal time
    control fall on either side of a threshold.

    PGN also permits multi-stage controls ("40/7200:3600"), which return None
    here and are therefore rejected by the filter. Lichess does not emit them
    (0 of 335,231 games in 2022-06 failed to parse), so this costs nothing on
    this corpus; a corpus that used them would need real parsing.
    """
    if not time_control:
        return None
    base = time_control.split("+", 1)[0].strip()
    try:
        return int(base)
    except ValueError:
        return None


# Lichess assigns a game's category from its estimated duration, base + 40 *
# increment: blitz below 480s, rapid below 1500s, classical at or above it. So
# "rapid or slower" is a 480s estimated floor, which is why the fallback below
# cannot stand in for a base-clock floor above that number.
RAPID_MIN_ESTIMATED_SECONDS = 480


def event_is_rapid_or_slower(event):
    """
    True if a PGN Event name marks a rapid or classical game.

    Fallback for games with no TimeControl header. The 2023-02 to 2024-01 files
    of this corpus come from a different export that omits it entirely (0 of
    267,507 games in 2023-02 carry one) and records no clock comments either, so
    the base clock is unrecoverable and the category name is all that is left.

    Read from Event rather than EventType because that export omits EventType on
    classical games specifically (438 of 267,507 in 2023-02, all of them
    classical), while Event is present on every game: "Rated Rapid game",
    "Rated Blitz tournament <id>".

    Matched on whole tokens, not substrings, so a tournament id that happens to
    contain "rapid" cannot promote a blitz game.
    """
    if not event:
        return False
    return not {"rapid", "classical"}.isdisjoint(event.lower().split())


def createData(fp, n_data=200, gamma=1.0, training_mode=True, return_stats=False,
               min_positions=None, min_tc_seconds=None):
    """
    Create training data from PGN games.

    Args:
        fp: File pointer to the PGN file
        n_data: Maximum number of games to process. When min_positions is set this
                is only a safety cap; reading normally stops earlier.
        gamma: Value-target discount factor. Default 1.0 uses the raw final
               outcome z = side_to_move * result (+1 win / 0 draw / -1 loss),
               the AlphaZero convention: every position of a decisive game gets
               ±1 from the side-to-move perspective, independent of game length.
               gamma < 1 is an optional discount that ramps magnitude toward the
               game's end (first position = 0, last = ±1); this makes identical
               positions receive different targets depending on total game length
               and is generally not recommended for outcome learning.
        training_mode: If True, skip legal mask generation for faster training.
                      If False, generate legal masks for evaluation.
        return_stats: If True, additionally return (games_read, eof) so callers
                      can detect end-of-file exactly instead of guessing from the
                      returned position count.
        min_positions: Stop as soon as at least this many positions exist, instead
                       of always consuming n_data games. A floor, not a ceiling:
                       games are indivisible here (a game that fails to encode is
                       dropped whole), so the result overshoots by up to the last
                       game's length, and hitting eof or the n_data cap can still
                       return fewer. None reads n_data games as before. Stopping
                       early is NOT end-of-file: eof still means read_game()
                       returned None.
        min_tc_seconds: Skip games whose TimeControl base clock is below this
                        many seconds. None (default) keeps every game. Skipped
                        games are still consumed from fp and still counted in
                        games_read, so the file cursor and game_count stay
                        truthful about how far through the file we are.
                        Games with no TimeControl header at all fall back to the
                        Event category (see event_is_rapid_or_slower), which is a
                        480s estimated floor rather than a base-clock floor, so
                        it keeps a slightly different population: no 5+0 games,
                        and a few low-base high-increment ones (0.8% of keepers,
                        e.g. 0+12). Files that do carry TimeControl are unaffected.

    Returns:
        X: List of state tensors (21 x 8 x 8)
        y: List of move class indices (scalars as LongTensor)
        win: List of value targets
        legal_masks: List of boolean masks (only when training_mode=False), empty list otherwise
        games_read: (return_stats only) number of games actually consumed from fp
        eof: (return_stats only) True iff read_game() returned None (true EOF)
    """
    X, y, win, legal_masks = [], [], [], []

    # Statistics for logging
    total_games_processed = 0
    games_with_invalid_result = 0
    positions_dropped_keyerror = 0
    games_with_keyerror = 0
    moves_not_in_dict = defaultdict(int)  # Track which moves cause KeyErrors
    games_read = 0  # Games actually consumed from fp (read_game returned a game)
    games_filtered_time_control = 0  # Consumed but skipped by min_tc_seconds
    games_kept_by_event = 0  # Kept via the Event fallback (no TimeControl header)
    eof = False     # True iff read_game() returned None (genuine end-of-file)

    for i in range(n_data):
        if min_tc_seconds is not None:
            # Probe the headers before parsing the moves. read_headers consumes
            # the whole game and leaves fp exactly where read_game would (checked
            # over 500 games), so a rejected game costs only the header scan and
            # we seek back to re-read the ones we keep. At the 5-minute floor
            # ~91% of games are rejected, which measured 10.3x faster than
            # parsing every game and discarding it afterwards (3000 games:
            # 2.16s -> 0.21s).
            game_offset = fp.tell()
            headers = chess.pgn.read_headers(fp)
            if headers is None:
                eof = True
                break
            tc_header = headers.get("TimeControl")
            if tc_header is None:
                # No clock recorded at all: fall back to the category name. Only
                # valid up to the rapid boundary -- above it, "rapid" does not
                # prove the game met the floor, so nothing can be kept.
                keep = (
                    min_tc_seconds <= RAPID_MIN_ESTIMATED_SECONDS
                    and event_is_rapid_or_slower(headers.get("Event"))
                )
                games_kept_by_event += keep
            else:
                base_seconds = time_control_base_seconds(tc_header)
                # An unparseable header ("-", i.e. correspondence/unlimited) is
                # rejected rather than kept: those games are a different regime
                # from the over-the-board clocks this filter is selecting for.
                # Distinct from a missing header, which is a whole export lacking
                # the field rather than one game declaring an unusual control.
                keep = base_seconds is not None and base_seconds >= min_tc_seconds
            if not keep:
                games_read += 1
                games_filtered_time_control += 1
                continue
            fp.seek(game_offset)

        game = chess.pgn.read_game(fp)
        if game is None:
            eof = True
            break

        games_read += 1

        try:
            w = tag[game.headers["Result"]]
        except KeyError:
            games_with_invalid_result += 1
            continue

        total_games_processed += 1
        board = game.board()

        lst = list(game.mainline_moves())
        len_lst = len(lst)

        # Calculate normalization factor for gamma discounting
        # This ensures first position = 0 and last position = ±1
        game_length = len_lst - 1  # First-position gamma exponent (max plies_to_end)
        gamma_first = gamma ** game_length

        # Track starting index to allow dropping entire game on error
        game_start_idx = len(X)
        game_had_keyerror = False

        for idx, move in enumerate(lst):
            # Determine if we need to rotate (canonicalize) for Black
            rotate = board.turn == chess.BLACK

            # Create legal move mask BEFORE pushing the move (only when not in training mode)
            if not training_mode:
                legal_mask = create_legal_mask(board)

                # Ensure at least one legal move is representable
                if not legal_mask.any():
                    game_had_keyerror = True
                    break

            # Store the side to move BEFORE pushing (for value target calculation)
            side_to_move = board.turn

            X.append(createStateObj(board))
            board.push(move)

            # Canonicalize the move for encoding
            canonical_move = canonicalize_move(move, rotate)
            move_str = str(canonical_move)

            # Convert move to 73-plane encoding: (from_square, plane_index)
            try:
                from chess_engine.utils.utils import get_73_plane_move_encoding
                from_square, plane_idx = get_73_plane_move_encoding(canonical_move)
            except (ValueError, KeyError) as e:
                moves_not_in_dict[move_str] += 1
                game_had_keyerror = True
                # Stop processing - we'll drop the entire game below
                break

            # Ensure the played move is marked legal (only when not in training mode)
            if not training_mode:
                rank, file = from_square // 8, from_square % 8
                if not legal_mask[rank, file, plane_idx]:
                    game_had_keyerror = True
                    moves_not_in_dict[move_str] += 1  # Track this specific failure mode
                    break

            # Store label as (from_square, plane_index) pair
            y.append(torch.tensor([from_square, plane_idx], dtype=torch.long))
            if not training_mode:
                legal_masks.append(legal_mask)

            # Normalized gamma discounting: first position = 0, last position = ±1
            # plies_to_end counts how many moves remain after this position
            plies_to_end = len_lst - 1 - idx
            gamma_current = gamma ** plies_to_end
            
            # Adjust value from White's perspective to side-to-move's perspective
            # If it's White's turn, keep the sign; if Black's turn, flip it
            side = 1.0 if side_to_move == chess.WHITE else -1.0
            
            # Normalize: (current - first) / (last - first) ensures 0 to 1 scaling
            if gamma == 1.0 or game_length == 0:
                # Raw outcome: no discounting, or a single-position game
                # (game_length == 0 would make the denominator below zero)
                value_target = side * w
            else:
                value_target = side * w * (gamma_current - gamma_first) / (1 - gamma_first)
            
            win.append(torch.tensor(value_target, dtype=torch.float32))

        if game_had_keyerror:
            # Drop ALL positions from this game - we don't have complete move sequence
            positions_to_drop = len(X) - game_start_idx
            positions_dropped_keyerror += positions_to_drop
            del X[game_start_idx:]
            del y[game_start_idx:]
            del win[game_start_idx:]
            if not training_mode:
                del legal_masks[game_start_idx:]
            games_with_keyerror += 1

        # Enough positions for the caller: stop without consuming further games.
        # Checked after the drop handling above so a game that was just discarded
        # cannot count toward the total.
        if min_positions is not None and len(X) >= min_positions:
            break

    # Log statistics
    total_positions = len(X) + positions_dropped_keyerror
    if total_games_processed > 0 or games_with_invalid_result > 0:
        logger.info(
            f"Data loading stats: processed {total_games_processed} games, "
            f"skipped {games_with_invalid_result} games with invalid result"
        )

    if games_filtered_time_control > 0:
        logger.info(
            f"Time-control filter (>= {min_tc_seconds}s base): skipped "
            f"{games_filtered_time_control} of {games_read} games read"
            + (f", kept {games_kept_by_event} via Event category (no TimeControl "
               f"header)" if games_kept_by_event else "")
        )

    if positions_dropped_keyerror > 0:
        drop_rate = (positions_dropped_keyerror / total_positions * 100) if total_positions > 0 else 0
        logger.warning(
            f"Dropped {positions_dropped_keyerror} positions ({drop_rate:.2f}%) due to KeyError in move encoding. "
            f"Affected {games_with_keyerror} games."
        )
        # Log the top problematic moves (up to 10)
        top_missing = sorted(moves_not_in_dict.items(), key=lambda x: -x[1])[:10]
        if top_missing:
            logger.warning(f"Top moves not in uci_dict: {dict(top_missing)}")

    if len(X) == 0:
        if return_stats:
            return [], [], [], [], games_read, eof
        return [], [], [], []

    if return_stats:
        return X, y, win, legal_masks, games_read, eof
    return X, y, win, legal_masks
